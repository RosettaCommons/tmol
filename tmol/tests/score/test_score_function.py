import torch
from tmol._load_ext import _load_bridge
import gc
import os
import subprocess
import sys
import threading
import weakref
import attr
import pytest

import tmol
from tests.scientific.pose import pdb_fragment
from tmol.score import (
    RefEnergyTerm,
    _non_memoized_beta2016,
    _score_function as score_function_module,
)
from tmol import (
    ScoreFunction,
    ScoreType,
    PackedBlockTypes,
    PoseStackBuilder,
    pose_stack_from_file,
    beta2016_score_function,
)
from tmol.score._score_function import (
    BlockPairScoringModule,
    RotamerScoringModule,
    WholePoseScoringModule,
)
from tmol.score.common._scoring_module import (
    ZeroTermPoseScoringModule,
    _coordinate_independent_score,
)


def _separate_unweighted_scores(scorer, coords):
    """Evaluate the original term modules without shared/fused execution."""
    return torch.cat([term(coords) for term in scorer.term_modules], dim=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_hbond_and_lk_ball_calls_match_rendered_terms(
    ubq_pdb, default_database, torch_device, dtype
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 10)
    score = ScoreFunction(default_database, device=torch_device)
    score.set_weight(ScoreType.hbond, 1)
    score.set_weight(ScoreType.lk_ball, 1)
    score.pre_work_initialization(pose)
    pbt = pose.packed_block_types
    coords = pose.coords.to(dtype)
    for term in score.all_terms():
        module = term.render_whole_pose_scoring_module(pose)
        common = (coords.reshape(-1, 3), *module.common_parameters)
        args = (pose, pbt.hbpbt_params)
        call = term.get_pose_score_term_function()
        if term.class_name() == "LKBall":
            args = (*args, pbt.lk_ball_params)
        expected = module(coords)
        for attrs in (args, term.get_score_term_attributes(pose)):
            scores, _ = call(*common, *attrs, False, module._empty_block_neighbors)
            torch.testing.assert_close(scores, expected)


def test_custom_hbond_pose_call_is_preserved(ubq_pdb, default_database, torch_device):
    from tmol.score import HBondEnergyTerm

    class Shifted(HBondEnergyTerm):
        def pose_score_hbond(self, *args):
            scores, grad = super().pose_score_hbond(*args)
            return scores + 7, grad

    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 10)
    original = HBondEnergyTerm(default_database, device=torch_device)
    shifted = Shifted(default_database, device=torch_device)
    for term in (original, shifted):
        term.setup_packed_block_types(pose.packed_block_types)
        term.setup_poses(pose)
    expected = original.render_whole_pose_scoring_module(pose)(pose.coords)
    actual = shifted.render_whole_pose_scoring_module(pose)(pose.coords)
    torch.testing.assert_close(actual, expected + 7)


def test_rendered_pair_tables_are_independent(ubq_pdb, default_database, torch_device):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 10)
    score = ScoreFunction(default_database, device=torch_device)
    for channel in (
        ScoreType.fa_ljatr,
        ScoreType.fa_elec,
        ScoreType.hbond,
        ScoreType.lk_ball,
    ):
        score.set_weight(channel, 1)
    score.pre_work_initialization(pose)
    for term in score.all_terms():
        a = term.render_whole_pose_scoring_module(pose)
        b = term.render_whole_pose_scoring_module(pose)
        for x, y in zip(a.term_parameters, b.term_parameters, strict=True):
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                torch.testing.assert_close(x, y, equal_nan=True)
                assert not x.is_set_to(y)


def test_shared_block_neighbors_preserve_scores_and_gradients(ubq_pdb, torch_device):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    scorer = sfxn.render_whole_pose_scoring_module(pose)

    legacy_coords = pose.coords.detach().clone().requires_grad_(True)
    legacy_scores = _separate_unweighted_scores(scorer, legacy_coords)
    (legacy_grad,) = torch.autograd.grad(legacy_scores.sum(), legacy_coords)

    shared_coords = pose.coords.detach().clone().requires_grad_(True)
    shared_neighbors = scorer._build_shared_block_neighbors(shared_coords)
    assert shared_neighbors is not None
    assert shared_neighbors.dtype == torch.int32
    assert shared_neighbors.ndim == 1
    assert 0 <= int(shared_neighbors[0]) < shared_neighbors.numel()
    shared_scores = scorer.unweighted_scores(shared_coords)
    (shared_grad,) = torch.autograd.grad(shared_scores.sum(), shared_coords)

    torch.testing.assert_close(shared_scores, legacy_scores, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(shared_grad, legacy_grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "dtype,weighted",
    [(torch.float32, False), (torch.float32, True), (torch.float64, True)],
)
def test_fused_compact_specialization_preserves_subsets(
    ubq_pdb, torch_device, dtype, weighted
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA compact interaction specialization")
    single = pdb_fragment(tmol, ubq_pdb, torch_device)
    short = pdb_fragment(tmol, ubq_pdb, torch_device, 10)
    pose = PoseStackBuilder.from_poses([single, short] * 32, device=torch_device)
    scorer = _non_memoized_beta2016(torch_device).render_whole_pose_scoring_module(pose)
    term = scorer._execution_modules[scorer._fused_ljlk_elec_module_index]
    assert term.n_valid_rots == 32 * (single.max_n_blocks + short.max_n_blocks)
    assert term.n_valid_rots < pose.block_type_ind.numel()
    coords = pose.coords.to(dtype).detach().requires_grad_(True)
    neighbors = scorer._build_shared_block_neighbors(coords)
    assert neighbors.numel() - 1 >= 32768
    subset = neighbors[1 : int(neighbors[0]) + 1 : 4].clone().flip(0)
    neighbors[0] = subset.numel()
    neighbors[1 : subset.numel() + 1] = subset
    compact = neighbors[: subset.numel() + 1].clone()
    assert compact.numel() - 1 < 32768
    score_weights = torch.tensor(
        [0.7, -0.2, 0.0, 1.3], device=torch_device, dtype=dtype
    )

    def evaluate(neighbor_list, gradient):
        coords.requires_grad_(gradient)
        with torch.set_grad_enabled(gradient):
            scores = (
                term(coords, neighbor_list, score_weights)
                if weighted
                else term(coords, neighbor_list)
            )
            if not gradient:
                return scores, None
            upstream = torch.linspace(
                -1, 2, scores.numel(), device=torch_device, dtype=dtype
            ).reshape_as(scores)
            (grad,) = torch.autograd.grad(scores, coords, upstream)
            return scores, grad

    tolerance = 1e-10 if dtype == torch.float64 else 1e-5
    for gradient in (False, True):
        expected, expected_grad = evaluate(compact, gradient)
        actual, actual_grad = evaluate(neighbors, gradient)
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        if gradient:
            torch.testing.assert_close(
                actual_grad, expected_grad, atol=tolerance, rtol=tolerance
            )


@pytest.mark.parametrize(
    "dtype,reverse_neighbors,strided_neighbors",
    [
        (torch.float32, False, False),
        (torch.float32, True, False),
        (torch.float32, False, True),
        (torch.float64, True, True),
    ],
)
def test_cpu_compact_neighbors_preserve_pose_accumulation_order(
    ubq_pdb, request, dtype, reverse_neighbors, strided_neighbors
):
    device = torch.device("cpu")
    short = pdb_fragment(tmol, ubq_pdb, device, 3)
    longer = pdb_fragment(tmol, ubq_pdb, device, 5)
    pose = PoseStackBuilder.from_poses([short, longer, longer, short], device=device)
    scorer = _non_memoized_beta2016(device).render_whole_pose_scoring_module(pose)
    original_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(original_threads))

    def evaluate(threads):
        torch.set_num_threads(threads)
        coords = pose.coords.to(dtype=dtype).detach().requires_grad_(True)
        neighbors = scorer._build_shared_block_neighbors(coords)
        if reverse_neighbors:
            count = int(neighbors[0])
            neighbors[1 : count + 1] = neighbors[1 : count + 1].flip(0)
        if strided_neighbors:
            storage = neighbors.new_empty(neighbors.numel() * 2)
            storage[::2] = neighbors
            neighbors = storage[::2]
        scores = torch.cat(
            [
                term(coords, neighbors)
                for term in scorer.term_modules
                if getattr(term, "block_neighbor_cutoff", None) is not None
            ]
        )
        # Distinct signs and zero upstream weights expose writes to another
        # pose's gradient, including the padded poses at either end.
        upstream = torch.tensor([0.5, -2.0, 0.0, 3.0], dtype=dtype).expand_as(scores)
        (gradient,) = torch.autograd.grad(scores, coords, upstream)
        return scores, gradient

    serial = evaluate(1)
    parallel = evaluate(4)
    torch.testing.assert_close(parallel, serial, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("term_name", ["LKBall", "HBond"])
def test_compact_specialization_preserves_subsets(
    ubq_pdb, torch_device, dtype, term_name
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA compact interaction specialization")
    single_pose = pdb_fragment(tmol, ubq_pdb, torch_device)
    short_pose = pdb_fragment(tmol, ubq_pdb, torch_device, 10)
    repeats = 8 if term_name == "LKBall" else 32
    pose = PoseStackBuilder.from_poses(
        [single_pose, short_pose] * repeats, device=torch_device
    )
    scorer = _non_memoized_beta2016(torch_device).render_whole_pose_scoring_module(pose)
    term = next(t for t in scorer.term_modules if t.classname == term_name)
    coords = pose.coords.to(dtype).detach().requires_grad_(True)
    neighbors = scorer._build_shared_block_neighbors(coords)
    assert neighbors.numel() - 1 >= 32768
    if term_name == "LKBall":
        assert pose._lk_ball_allow_split_backward
    else:
        assert pose._hbond_allow_split_pairs

    # Identical custom subsets with different spare capacity exercise both
    # dispatch paths, without permitting either path to rebuild the list.
    subset = neighbors[1 : int(neighbors[0]) + 1 : 4].flip(0).clone()
    neighbors[0] = subset.numel()
    neighbors[1 : subset.numel() + 1] = subset
    compact = neighbors[: subset.numel() + 1].clone()
    assert compact.numel() - 1 < 32768
    expected = term(coords, compact)
    weights = torch.linspace(
        -1, 2, expected.numel(), device=torch_device, dtype=dtype
    ).reshape_as(expected)
    (expected_grad,) = torch.autograd.grad(expected, coords, weights)
    actual = term(coords, neighbors)
    (actual_grad,) = torch.autograd.grad(actual, coords, weights)
    tolerance = 1e-10 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(
        actual_grad, expected_grad, atol=tolerance, rtol=tolerance
    )


def test_shared_block_neighbors_follow_active_terms(
    ubq_pdb, default_database, torch_device
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)

    one_pair_term = sfxn.render_whole_pose_scoring_module(pose)
    assert len(one_pair_term._shared_neighbor_term_indices) == 1
    assert one_pair_term._build_shared_block_neighbors(pose.coords) is None
    assert all(
        term.classname != "LJLK+Elec" for term in one_pair_term._execution_modules
    )

    sfxn.set_weight(ScoreType.fa_elec, 1.0)
    two_pair_terms = sfxn.render_whole_pose_scoring_module(pose)
    assert len(two_pair_terms._shared_neighbor_term_indices) == 2
    assert two_pair_terms._build_shared_block_neighbors(pose.coords) is not None
    assert two_pair_terms._execution_modules[0].classname == "LJLK+Elec"

    sfxn.set_weight(ScoreType.fa_elec, 0.0)
    one_pair_term_again = sfxn.render_whole_pose_scoring_module(pose)
    assert len(one_pair_term_again._shared_neighbor_term_indices) == 1
    assert one_pair_term_again._build_shared_block_neighbors(pose.coords) is None
    assert all(
        term.classname != "LJLK+Elec" for term in one_pair_term_again._execution_modules
    )


def test_fused_pair_respects_hooks_added_after_rendering(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_ljatr, 0.5)
    sfxn.set_weight(ScoreType.fa_elec, 0.75)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    coords = pose.coords.detach().requires_grad_()
    before = scorer(coords)

    def shift(module, inputs, output):
        return output + 7 + inputs[0][:, 0, 0]

    for term, weight in zip(scorer.term_modules, (0.5, 0.75), strict=True):
        with term.register_forward_hook(shift):
            with pytest.raises(ValueError, match="hooks"):
                scorer._graph_capturable_module(coords)
            expected = before + weight * (7 + coords[:, 0, 0])
            actual = scorer(coords)
            lanes = scorer(coords, sum_terms=False)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(lanes.sum(0), expected, atol=2e-5, rtol=2e-5)
            (grad,) = torch.autograd.grad(
                (actual - expected).sum(), coords, retain_graph=True
            )
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=3e-5, rtol=0)
    torch.testing.assert_close(scorer(coords), before)


def test_custom_kernel_keeps_its_gradient_and_stays_on_host(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    from tmol.score import ElecEnergyTerm
    from tmol.score._mps_offload import OffloadPlan, WHOLE_POSE_SCORE_TYPES

    class Custom(ElecEnergyTerm):
        def get_pose_score_term_function(self):
            native = super().get_pose_score_term_function()

            def shifted(coords, *args):
                energy, deriv = native(coords, *args)
                return energy + 7 + coords[0, 0], deriv

            return shifted

    class CustomScore(ScoreFunction):
        def _create_term_for_score_type(self, st):
            if st == ScoreType.fa_elec:
                return Custom(self.param_db, device=self.device)
            return super()._create_term_for_score_type(st)

    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    coords = pose.coords.double().requires_grad_()
    original = ScoreFunction(default_database, device=torch_device)
    custom = CustomScore(default_database, device=torch_device)
    for score in (original, custom):
        score.set_weight(ScoreType.fa_ljatr, 0.5)
        score.set_weight(ScoreType.fa_elec, 0.75)
    plan = OffloadPlan.for_terms(custom.all_terms(), WHOLE_POSE_SCORE_TYPES)
    assert plan.host_indices == (1,)
    expected = original.render_whole_pose_scoring_module(pose)(coords)
    expected = expected + 0.75 * (7 + coords[:, 0, 0])
    actual = custom.render_whole_pose_scoring_module(pose)(coords)
    torch.testing.assert_close(actual, expected)
    (diff,) = torch.autograd.grad((actual - expected).sum(), coords)
    torch.testing.assert_close(diff, torch.zeros_like(diff))


def test_fused_ljlk_elec_preserves_term_lanes_weights_and_gradients(
    ubq_pdb, torch_device
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)

    sfxn = beta2016_score_function(device=torch_device)
    fused = sfxn.render_whole_pose_scoring_module(pose)

    assert [term.classname for term in fused.term_modules][:2] == ["LJLK", "Elec"]
    assert fused._execution_modules[0].classname == "LJLK+Elec"

    separate_coords = pose.coords.detach().clone().requires_grad_(True)
    fused_coords = pose.coords.detach().clone().requires_grad_(True)
    separate_lanes = _separate_unweighted_scores(fused, separate_coords)
    fused_lanes = fused(fused_coords, sum_terms=False, apply_weights=False)
    torch.testing.assert_close(fused_lanes, separate_lanes, atol=2e-5, rtol=2e-5)

    (separate_gradient,) = torch.autograd.grad(separate_lanes.sum(), separate_coords)
    (fused_gradient,) = torch.autograd.grad(fused_lanes.sum(), fused_coords)
    torch.testing.assert_close(fused_gradient, separate_gradient, atol=3e-5, rtol=3e-5)

    # Runtime weight edits remain independent because fusion emits the same
    # canonical score lanes. In particular, electrostatics can be disabled
    # without changing the execution object's public representation.
    with torch.no_grad():
        fused.weights[ScoreType.fa_ljatr.value] = 0.25
        fused.weights[ScoreType.fa_ljrep.value] = -0.5
        fused.weights[ScoreType.fa_lk.value] = 1.25
        fused.weights[ScoreType.fa_elec.value] = 0.0
    weighted_lanes = fused(pose.coords, sum_terms=False, apply_weights=True)
    # The weighted kernel accumulates in a different float32 order than
    # weighting the unweighted lanes afterwards; match the lane tolerance above.
    torch.testing.assert_close(
        weighted_lanes, fused_lanes.detach() * fused.weights, atol=2e-5, rtol=2e-5
    )
    torch.testing.assert_close(
        fused(pose.coords), weighted_lanes.sum(dim=0), atol=2e-5, rtol=2e-5
    )

    # Compact weighted fusion intentionally has no weight backward. If callers
    # make the score-function weights trainable, retain the canonical lanes so
    # PyTorch can differentiate the ordinary elementwise weighting operation.
    fused.weights.requires_grad_(True)
    fused(pose.coords.detach()).sum().backward()
    assert fused.weights.grad is not None
    assert torch.isfinite(fused.weights.grad).all()
    assert torch.count_nonzero(fused.weights.grad[:4]) != 0
    captured = fused._graph_capturable_module(pose.coords)
    (grad,) = torch.autograd.grad(captured(pose.coords).sum(), fused.weights)
    torch.testing.assert_close(grad, fused.weights.grad, atol=2e-5, rtol=2e-5)


def test_cpu_fused_shard_planner_preserves_fallbacks(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    if torch_device.type != "cpu":
        pytest.skip("CPU execution-planner check")
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    fused = beta2016_score_function(
        device=torch_device, param_db=default_database
    ).render_whole_pose_scoring_module(pose)
    assert fused._execution_modules[0].classname == "LJLK+Elec"
    assert fused._cpu_pair_shards == 2
    assert fused._can_use_weighted_fused_default(pose.coords.detach())
    assert fused._can_use_weighted_fused_default(
        pose.coords.detach().requires_grad_(True)
    ) == (score_function_module.sys.platform != "darwin")

    monkeypatch.setattr(torch, "get_num_threads", lambda: 16)
    wide = beta2016_score_function(
        device=torch_device, param_db=default_database
    ).render_whole_pose_scoring_module(pose)
    assert wide._cpu_pair_shards == 8
    assert not wide._can_use_weighted_fused_default(pose.coords.detach())
    assert wide._can_use_weighted_fused_default(
        pose.coords.detach().requires_grad_(True)
    ) == (score_function_module.sys.platform != "darwin")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)

    separate_coords = pose.coords.detach().clone().requires_grad_(True)
    fused_coords = pose.coords.detach().clone().requires_grad_(True)
    separate_lanes = _separate_unweighted_scores(fused, separate_coords)
    separate_score = (separate_lanes * fused.weights).sum(dim=0)
    fused_score = fused(fused_coords)
    (separate_grad,) = torch.autograd.grad(separate_score.sum(), separate_coords)
    (fused_grad,) = torch.autograd.grad(fused_score.sum(), fused_coords)
    torch.testing.assert_close(fused_score, separate_score, atol=2e-3, rtol=3e-5)
    torch.testing.assert_close(fused_grad, separate_grad, atol=5e-5, rtol=5e-5)
    repeated = fused(fused_coords)
    (repeated_grad,) = torch.autograd.grad(repeated.sum(), fused_coords)
    torch.testing.assert_close(repeated, fused_score, atol=0, rtol=0)
    torch.testing.assert_close(repeated_grad, fused_grad, atol=0, rtol=0)

    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    two_threads = beta2016_score_function(
        device=torch_device, param_db=default_database
    ).render_whole_pose_scoring_module(pose)
    assert two_threads._execution_modules[0].classname == "LJLK+Elec"
    assert two_threads._cpu_pair_shards == 2

    # Multithreaded batches fuse too, and score as the separate terms do.
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    pose_batch = PoseStackBuilder.from_poses([pose, pose], device=torch_device)
    batched = beta2016_score_function(
        device=torch_device, param_db=default_database
    ).render_whole_pose_scoring_module(pose_batch)
    assert batched._execution_modules[0].classname == "LJLK+Elec"
    batched_coords = pose_batch.coords.detach().clone().requires_grad_(True)
    separate_coords = pose_batch.coords.detach().clone().requires_grad_(True)
    batched_score = batched(batched_coords)
    separate_score = (
        _separate_unweighted_scores(batched, separate_coords) * batched.weights
    ).sum(dim=0)
    (batched_grad,) = torch.autograd.grad(batched_score.sum(), batched_coords)
    (separate_grad,) = torch.autograd.grad(separate_score.sum(), separate_coords)
    torch.testing.assert_close(batched_score, separate_score, atol=2e-3, rtol=3e-5)
    torch.testing.assert_close(batched_grad, separate_grad, atol=5e-5, rtol=5e-5)


def test_cpu_sharding_covers_every_pair_list_term(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    if torch_device.type != "cpu":
        pytest.skip("CPU execution-planner check")
    pose = pdb_fragment(tmol, ubq_pdb, torch_device)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    scorer = beta2016_score_function(
        device=torch_device, param_db=default_database
    ).render_whole_pose_scoring_module(pose)
    sharded = {
        scorer._execution_modules[index].classname
        for index in scorer._cpu_sharded_term_indices
    }
    unsharded = score_function_module._UNSHARDED_PAIR_TERMS
    assert {"LJLK+Elec", "HBond", "LKBall"} - unsharded <= sharded
    assert not sharded & unsharded

    sharded_coords = pose.coords.detach().clone().requires_grad_(True)
    separate_coords = pose.coords.detach().clone().requires_grad_(True)
    sharded_score = scorer(sharded_coords)
    separate_score = (
        _separate_unweighted_scores(scorer, separate_coords) * scorer.weights
    ).sum(dim=0)
    (sharded_grad,) = torch.autograd.grad(sharded_score.sum(), sharded_coords)
    (separate_grad,) = torch.autograd.grad(separate_score.sum(), separate_coords)
    torch.testing.assert_close(sharded_score, separate_score, atol=2e-3, rtol=3e-5)
    torch.testing.assert_close(sharded_grad, separate_grad, atol=5e-5, rtol=5e-5)


def test_cpu_score_workers_share_the_thread_budget():
    if "parallel backend: OpenMP" not in torch.__config__.parallel_info():
        pytest.skip("torch is not using an OpenMP runtime")
    assert score_function_module._openmp_runtime() is not None
    budget = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        executor = score_function_module._cpu_score_term_executor(2)
        worker_threads = set(executor.map(lambda _: torch.get_num_threads(), range(8)))
        # macOS workers keep the whole budget; elsewhere each gets its share.
        expected = 2 if score_function_module._CAP_CPU_SCORE_WORKER_THREADS else 4
        assert worker_threads == {expected}
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(budget)


_BOUND_WORKER_AFFINITY_SCRIPT = """
import os
cpus = os.sched_getaffinity(0)
import torch
import tmol.score._score_function as sf
assert os.sched_getaffinity(0) < cpus, "OpenMP binding did not pin the main thread"
torch.set_num_threads(4)
x = torch.randn(1_000_000)


def run_openmp_region(_):
    (x * 2).sum()
    return torch.get_num_threads(), os.sched_getaffinity(0)


for share_threads in (True, False):
    executor = sf._cpu_score_term_executor(2, share_threads=share_threads)
    workers = list(executor.map(run_openmp_region, range(8)))
    assert all(worker == (1, cpus) for worker in workers), (share_threads, workers)
"""


def test_cpu_score_workers_escape_openmp_binding():
    if not hasattr(os, "sched_setaffinity"):
        pytest.skip("thread affinity is not settable on this platform")
    if "parallel backend: OpenMP" not in torch.__config__.parallel_info():
        pytest.skip("torch is not using an OpenMP runtime")
    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("binding is only observable with two or more CPUs")
    env = dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="cores")
    env.pop("OMP_NUM_THREADS", None)
    result = subprocess.run(
        [sys.executable, "-c", _BOUND_WORKER_AFFINITY_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_weighted_fused_score_adaptive_dispatch():
    cpu = torch.zeros((1, 10, 3))
    assert score_function_module._use_weighted_fused_score(cpu)


def test_weighted_fused_score_cuda_adaptive_dispatch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    device = torch.device("cuda")

    assert not score_function_module._use_weighted_fused_score(
        torch.zeros((1, 14_999, 3), device=device)
    )
    assert score_function_module._use_weighted_fused_score(
        torch.zeros((1, 15_000, 3), device=device)
    )
    assert not score_function_module._use_weighted_fused_score(
        torch.zeros((32, 1_999, 3), device=device)
    )
    assert score_function_module._use_weighted_fused_score(
        torch.zeros((32, 2_000, 3), device=device)
    )
    assert not score_function_module._use_weighted_fused_score(
        torch.zeros((29, 730, 3), device=device), needs_gradient=True
    )
    assert score_function_module._use_weighted_fused_score(
        torch.zeros((30, 730, 3), device=device), needs_gradient=True
    )


@pytest.mark.parametrize(
    "shape, message",
    [
        ((1, 65_536), "at most 65,535 blocks"),
        ((2, 46_341), "exceeds int32 capacity"),
    ],
)
def test_compact_block_neighbor_capacity_checks(shape, message):
    empty_float = torch.empty((0, 3), dtype=torch.float32)
    empty_int = torch.empty((0,), dtype=torch.int32)
    first_rot_block_type = torch.empty(shape, dtype=torch.int32)

    with pytest.raises(RuntimeError, match=message):
        _load_bridge().build_compact_block_neighbors(
            empty_float,
            [
                empty_int,
                first_rot_block_type,
                empty_int,
                empty_int,
                empty_int,
                empty_int,
                torch.empty((0, 0), dtype=torch.int32),
            ],
            6.0,
        )


def test_large_cpu_spatial_neighbor_build_is_deterministic(
    systems_bysize, default_database, torch_device
):
    if torch_device.type != "cpu":
        pytest.skip("CPU compact-list determinism check")
    pose = pose_stack_from_file(
        systems_bysize[300],
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    scorer = beta2016_score_function(
        device=torch_device, param_db=default_database
    ).render_whole_pose_scoring_module(pose)
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        serial = scorer._build_shared_block_neighbors(pose.coords)
        torch.set_num_threads(4)
        parallel_first = scorer._build_shared_block_neighbors(pose.coords)
        parallel_second = scorer._build_shared_block_neighbors(pose.coords)
    finally:
        torch.set_num_threads(original_threads)

    assert serial is not None
    n_neighbors = int(serial[0])
    assert serial.numel() == n_neighbors + 1
    assert torch.equal(parallel_first, serial)
    assert torch.equal(parallel_second, serial)

    legacy_scores = _separate_unweighted_scores(scorer, pose.coords)
    compact_scores = scorer.unweighted_scores(pose.coords)
    torch.testing.assert_close(compact_scores, legacy_scores, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("inference_indices", [False, True])
def test_block_pair_gradients_after_inference_setup(
    default_database, torch_device, inference_indices
):
    pose = tmol.extended_pose_stack_from_sequences("LSVA", device=torch_device)
    other = tmol.extended_pose_stack_from_sequences("ISVA", device=torch_device)
    score = ScoreFunction(default_database, device=torch_device)
    score.set_weight(ScoreType.fa_elec, 1.0)
    render = score.render_block_pair_scoring_module
    with torch.inference_mode():
        source = pose.clone() if inference_indices else pose.replace()
        scorer = render(source)
        scorer(pose.coords)
        if inference_indices:
            source.block_type_ind.copy_(other.block_type_ind)

    def evaluate(module):
        coords = pose.coords.detach().requires_grad_()
        values = module(coords)
        return values, torch.autograd.grad(values.sum(), coords)[0]

    torch.testing.assert_close(evaluate(scorer), evaluate(render(pose)))


@pytest.mark.parametrize("evaluate", [torch.no_grad, torch.inference_mode])
def test_weight_updates_after_inference(default_database, torch_device, evaluate):
    with evaluate():
        score = ScoreFunction(default_database, device=torch_device)
        score.set_weight(ScoreType.fa_ljatr, 1.0)
        score.weights_tensor()

    weight = torch.tensor(2.0, device=torch_device, requires_grad=True)
    score.set_weight(ScoreType.fa_ljrep, weight)
    with evaluate():
        assert not score.weights_tensor().requires_grad
    for _ in range(2):
        weights = score.weights_tensor()
        assert weights.tolist() == [1.0, 2.0, 0.0]
        (grad,) = torch.autograd.grad(weights.sum(), weight)
        assert grad.item() == 1.0

    score.set_weight(ScoreType.fa_ljrep, 3.0)
    assert not score.weights_tensor().requires_grad
    assert score.weights_tensor().tolist() == [1.0, 3.0, 0.0]


@pytest.mark.parametrize("apply_weights", [True, False])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_block_pair_score_interactions_matches_full_matrix(
    ubq_pdb, default_database, torch_device, apply_weights, requires_grad
):
    """Sparse interaction scoring matches indexing the full block-pair tensor."""
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 6)
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    scorer = sfxn.render_block_pair_scoring_module(pose)
    pairs = torch.tensor(
        [[0, 1], [1, 3], [2, 5]], dtype=torch.int64, device=torch_device
    )

    coords_ref = pose.coords.detach().clone().requires_grad_(requires_grad)
    coords_sub = pose.coords.detach().clone().requires_grad_(requires_grad)

    full = scorer(coords_ref, sum_terms=False, apply_weights=apply_weights)
    expected = full[..., pairs[:, 0], pairs[:, 1]].sum(dim=2)
    actual = scorer.score_interactions(
        coords_sub, pairs, sum_terms=False, apply_weights=apply_weights
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    # Also verify the active-lane sparse interaction fast path matches exactly.
    from tmol.score._score_function import ZeroTermPoseScoringModule

    lanes = [
        i
        for i, owner in enumerate(
            t for t in scorer.term_modules for _ in range(t.n_score_types)
        )
        if not isinstance(owner, ZeroTermPoseScoringModule)
    ]
    scorer._interaction_lanes = torch.tensor(lanes, device=torch_device)
    coords_fast = pose.coords.detach().clone().requires_grad_(requires_grad)
    fast = scorer.score_interactions(
        coords_fast, pairs, sum_terms=False, apply_weights=apply_weights
    )
    torch.testing.assert_close(fast, expected, atol=1e-5, rtol=1e-5)

    if requires_grad:
        (g_ref,) = torch.autograd.grad(expected.sum(), coords_ref)
        (g_sub,) = torch.autograd.grad(actual.sum(), coords_sub)
        (g_fast,) = torch.autograd.grad(fast.sum(), coords_fast)
        torch.testing.assert_close(g_sub, g_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_fast, g_ref, atol=1e-5, rtol=1e-5)

    summed = scorer.score_interactions(
        pose.coords, pairs, sum_terms=True, apply_weights=apply_weights
    )
    torch.testing.assert_close(summed, expected.sum(dim=0), atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="shape"):
        scorer.score_interactions(
            pose.coords, torch.zeros((3,), dtype=torch.int64, device=torch_device)
        )
    with pytest.raises(TypeError, match="integer dtype"):
        scorer.score_interactions(pose.coords, pairs.to(torch.float32))


def test_score_function_resolves_unindexed_cuda(default_database, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("Requires CUDA")

    sfxn = ScoreFunction(default_database, device=torch.device("cuda"))

    assert sfxn.device == torch_device
    assert sfxn._weights.device == torch_device


@pytest.mark.parametrize("device_index", [0, 1])
def test_cuda_term_gradients_accept_strided_lane_weights(ubq_pdb, device_index):
    if torch.cuda.device_count() <= device_index:
        pytest.skip("Requested CUDA device is unavailable")
    original_device = torch.cuda.current_device()
    torch_device = torch.device("cuda", device_index)
    with torch.cuda.device(torch_device):
        one = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
        pose = PoseStackBuilder.from_poses([one, one], device=torch_device)
        scorer = _non_memoized_beta2016(torch_device).render_whole_pose_scoring_module(
            pose
        )
        default_stream = torch.cuda.default_stream(torch_device)
        other_stream = torch.cuda.Stream(device=torch_device)
        other_stream.wait_stream(default_stream)
        layouts = ((1, default_stream), (2, other_stream), (3, other_stream))
        tested_widths = set()

        for term in scorer.term_modules:
            reference_coords = pose.coords.detach().clone().requires_grad_(True)
            reference_scores = term(reference_coords)
            if not reference_scores.requires_grad:
                continue
            values = torch.linspace(
                -1,
                1,
                reference_scores.numel(),
                device=torch_device,
                dtype=reference_scores.dtype,
            ).view_as(reference_scores)
            (expected,) = torch.autograd.grad(
                reference_scores, reference_coords, values, allow_unused=True
            )
            if expected is None:
                continue

            for stride, stream in layouts:
                with torch.cuda.stream(stream):
                    coords = pose.coords.detach().clone().requires_grad_(True)
                    scores = term(coords)
                    backing = values.new_empty(values.numel() * stride)
                    backing[::stride] = values.flatten()
                    upstream = backing[::stride].view_as(scores)
                    (actual,) = torch.autograd.grad(
                        scores, coords, upstream, allow_unused=True
                    )
                stream.synchronize()
                assert actual is not None
                torch.testing.assert_close(actual, expected, rtol=5e-5, atol=5e-5)

            tested_widths.add(reference_scores.shape[0])

        assert tested_widths == {1, 2, 3, 4, 5}
    assert torch.cuda.current_device() == original_device


def test_packed_block_setup_is_reused_and_cross_score_function_safe(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.ref, 1.0)
    term = sfxn.all_terms()[0]
    original = term.setup_block_type
    set_up = set()

    # Record which block types are set up, not how often: a term's
    # setup_packed_block_types may re-read its own cached per-block
    # annotation, and whether that cache is already warm depends on which
    # tests ran first.
    def recorded(block_type):
        set_up.add(id(block_type))
        return original(block_type)

    monkeypatch.setattr(term, "setup_block_type", recorded)
    all_block_types = {id(bt) for bt in pose.packed_block_types.active_block_types}

    sfxn.pre_work_initialization(pose)
    assert set_up == all_block_types

    set_up.clear()
    sfxn.pre_work_initialization(pose)
    assert set_up == set()

    # Packed block types are shared. Another score function may replace
    # option-dependent annotations, so its setup must invalidate this cache.
    other = ScoreFunction(default_database, device=torch_device)
    other.set_weight(ScoreType.ref, 1.0)
    other.pre_work_initialization(pose)
    sfxn.pre_work_initialization(pose)
    assert set_up == all_block_types


def test_packed_block_setup_reuses_annotations_for_identical_types(
    ubq_pdb, default_database, torch_device
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    original_pbt = pose.packed_block_types
    packed_block_types = [
        PackedBlockTypes.from_restype_list(
            original_pbt.chem_db,
            original_pbt.restype_set,
            list(original_pbt.active_block_types),
            device=torch_device,
        )
        for _ in range(2)
    ]
    packed_block_types[0].unrelated_annotation = object()
    poses = [attr.evolve(pose, packed_block_types=pbt) for pbt in packed_block_types]
    score_function = ScoreFunction(default_database, device=torch_device)
    score_function.set_weight(ScoreType.ref, 1.0)

    score_function.pre_work_initialization(poses[0])
    first_weights = packed_block_types[0].ref_weights
    score_function.pre_work_initialization(poses[1])

    assert packed_block_types[1].ref_weights is first_weights
    assert (
        packed_block_types[1]._ref_annotation is packed_block_types[0]._ref_annotation
    )
    assert not hasattr(packed_block_types[1], "unrelated_annotation")

    reversed_pbt = PackedBlockTypes.from_restype_list(
        original_pbt.chem_db,
        original_pbt.restype_set,
        list(reversed(original_pbt.active_block_types)),
        device=torch_device,
    )
    reversed_pose = attr.evolve(pose, packed_block_types=reversed_pbt)
    score_function.pre_work_initialization(reversed_pose)
    assert reversed_pbt.ref_weights is not first_weights


def test_packed_block_annotation_reuse_survives_option_changes(
    ubq_pdb, default_database, torch_device
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    original_pbt = pose.packed_block_types

    def equivalent_pose():
        pbt = PackedBlockTypes.from_restype_list(
            original_pbt.chem_db,
            original_pbt.restype_set,
            list(original_pbt.active_block_types),
            device=torch_device,
        )
        return attr.evolve(pose, packed_block_types=pbt)

    score_function = ScoreFunction(default_database, device=torch_device)
    score_function.set_weight(ScoreType.ref, 1.0)
    first_pose = equivalent_pose()
    score_function.pre_work_initialization(first_pose)

    override = dict(default_database.scoring.ref.weights)
    override[original_pbt.active_block_types[0].base_name] = 123.0
    score_function.set_option("ref_weights", override)
    score_function.pre_work_initialization(first_pose)
    overridden_weights = first_pose.packed_block_types.ref_weights

    second_pose = equivalent_pose()
    score_function.pre_work_initialization(second_pose)
    assert second_pose.packed_block_types.ref_weights is overridden_weights


def test_no_grad_scoring_detaches_coordinates():
    class RecordingTerm(torch.nn.Module):
        def forward(self, coords):
            self.input_requires_grad = coords.requires_grad
            return coords.sum().reshape(1, 1)

    term = RecordingTerm()
    scorer = WholePoseScoringModule(torch.ones(1), [term])
    coords = torch.ones(1, requires_grad=True)

    scorer(coords)
    assert term.input_requires_grad

    with torch.no_grad():
        scorer(coords)
    assert not term.input_requires_grad


def test_coordinate_independent_score_preserves_its_own_gradient():
    coords = torch.ones(3, requires_grad=True)
    score = torch.ones(2, requires_grad=True)

    coords_grad, score_grad = torch.autograd.grad(
        _coordinate_independent_score(coords, score).sum(),
        (coords, score),
        allow_unused=True,
    )

    assert coords_grad is None
    torch.testing.assert_close(score_grad, torch.ones_like(score))


def test_cpu_whole_pose_terms_run_concurrently_and_preserve_modes(monkeypatch):
    monkeypatch.setattr(
        score_function_module,
        "_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS",
        0,
    )

    class RecordingTerm(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale
            self.calls = []

        def forward(self, coords):
            self.calls.append(
                (
                    threading.get_ident(),
                    torch.is_grad_enabled(),
                    torch.is_inference_mode_enabled(),
                )
            )
            return (self.scale * coords.square().sum()).reshape(1, 1)

    class ConstantTerm(RecordingTerm):
        def forward(self, coords):
            self.calls.append(
                (
                    threading.get_ident(),
                    torch.is_grad_enabled(),
                    torch.is_inference_mode_enabled(),
                )
            )
            return torch.ones((1, 1), dtype=coords.dtype, device=coords.device)

    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    terms = [RecordingTerm(scale) for scale in (1.0, 2.0, 3.0, 4.0)] + [
        ConstantTerm(0.0)
    ]
    scorer = WholePoseScoringModule(torch.ones(5), terms)
    coords = torch.arange(3.0, requires_grad=True)

    score = scorer(coords)
    score.backward(retain_graph=True)

    torch.testing.assert_close(score, torch.tensor([51.0]))
    torch.testing.assert_close(coords.grad, 20 * coords.detach())
    coords.grad = None
    score.backward()
    torch.testing.assert_close(coords.grad, 20 * coords.detach())
    assert all(
        call[0] != threading.get_ident() for term in terms for call in term.calls
    )
    assert all(call[1:] == (True, False) for term in terms for call in term.calls)

    for term in terms:
        term.calls.clear()
    with torch.inference_mode():
        scorer(coords)
    assert all(call[1:] == (False, True) for term in terms for call in term.calls)

    for term in terms:
        term.calls.clear()
    scorer._cpu_term_workers = 0
    scorer(coords)
    assert all(
        call[0] == threading.get_ident() for term in terms for call in term.calls
    )


def test_cpu_whole_pose_preserves_trainable_term_gradients(monkeypatch):
    class TrainableTerm(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(scale))

        def forward(self, coords):
            return (self.scale * coords.square().sum()).reshape(1, 1)

    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    terms = [TrainableTerm(2.0), TrainableTerm(3.0)]
    scorer = WholePoseScoringModule(torch.ones(2), terms)
    coords = torch.arange(3.0, requires_grad=True)

    scorer(coords).backward()

    torch.testing.assert_close(coords.grad, 10 * coords.detach())
    for term in terms:
        torch.testing.assert_close(term.scale.grad, coords.detach().square().sum())


def test_trainable_reference_after_double_precision_inference(monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    pose = tmol.extended_pose_stack_from_sequences("LSVA", device="cpu")
    sfxn = beta2016_score_function(device=pose.device)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    coords = pose.coords.double().requires_grad_()
    with torch.inference_mode():
        initial = scorer(coords)

    ref = next(t for t in scorer.term_modules if t.classname == "Ref")
    parameter = ref.term_parameters[1].requires_grad_()
    (grad,) = torch.autograd.grad(scorer(coords).sum(), parameter)
    torch.testing.assert_close(grad, torch.ones_like(parameter))
    with torch.no_grad():
        parameter.add_(2)
        torch.testing.assert_close(scorer(coords), initial + 2)
    parameter.requires_grad_(False)
    torch.testing.assert_close(scorer(coords), initial + 2)


def test_native_plan_detects_edits_to_strided_coords(monkeypatch, default_database):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    pose = tmol.extended_pose_stack_from_sequences("LSVA", device="cpu")
    score = ScoreFunction(default_database, device=pose.device)
    score.set_weight(ScoreType.hbond, 1)
    scorer = score.render_whole_pose_scoring_module(pose)
    x = pose.coords.transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()
    assert not x.is_contiguous()
    total = scorer(x).sum()
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace"):
        total.backward()


@pytest.mark.parametrize(
    "end,mode",
    [(10, "full"), (76, "full"), (76, "frozen"), (76, "bonded")],
)
def test_cpu_plan_shards_preserve_scores_and_gradients(
    ubq_pdb, default_database, request, monkeypatch, end, mode
):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    device = torch.device("cpu")
    pose = pose_stack_from_file(
        ubq_pdb, device=device, residue_end=end, optimize_hydrogens=False
    )
    movable = None
    if mode == "bonded":
        score = ScoreFunction(default_database, device=device)
        for term in (ScoreType.cart_lengths, ScoreType.dunbrack_rot, ScoreType.rama):
            score.set_weight(term, 1.0)
    else:
        score = beta2016_score_function(device=device, param_db=default_database)
        if mode == "frozen":
            movable = torch.zeros_like(pose.block_type_ind, dtype=torch.bool)
    scorer = score.render_whole_pose_scoring_module(pose, movable_blocks=movable)
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))

    def evaluate():
        return scorer(pose.coords), *scorer.value_and_grad(pose.coords)

    torch.set_num_threads(1)
    serial = evaluate()
    torch.set_num_threads(4)
    parallel = evaluate()
    # The task order may change, but the reduction order must stay fixed.
    torch.testing.assert_close(evaluate(), parallel, atol=0, rtol=0)
    torch.testing.assert_close(parallel, serial, atol=3e-5, rtol=3e-5)


def test_cpu_parallel_whole_pose_gradient_matches_serial_order(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    if torch_device.type != "cpu":
        pytest.skip("CPU term-parallel scoring test")

    monkeypatch.setattr(
        score_function_module,
        "_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS",
        0,
    )

    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 10)
    scorer = beta2016_score_function(
        device=torch_device, param_db=default_database
    ).render_whole_pose_scoring_module(pose)

    def score_and_gradient():
        coords = pose.coords.detach().clone().requires_grad_(True)
        score = scorer(coords)
        (gradient,) = torch.autograd.grad(score.sum(), coords)
        return score, gradient

    parallel_score, parallel_gradient = score_and_gradient()
    scorer._cpu_term_workers = 0
    serial_score, serial_gradient = score_and_gradient()

    # Parallel and serial scoring sum the term totals, and independent shard
    # graphs reach the leaf accumulator, in different orders; the resulting
    # difference is limited to float32 roundoff.
    torch.testing.assert_close(parallel_score, serial_score, atol=5e-6, rtol=1e-6)
    torch.testing.assert_close(parallel_gradient, serial_gradient, atol=5e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "backward_threshold", [0, 10_000], ids=["parallel", "single-call"]
)
def test_cpu_parallel_whole_pose_supports_second_coordinate_derivatives(
    monkeypatch: pytest.MonkeyPatch, backward_threshold: int
) -> None:
    class QuadraticTerm(torch.nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = scale

        def forward(self, coords: torch.Tensor) -> torch.Tensor:
            return (self.scale * coords.square().sum()).reshape(1, 1)

    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(
        score_function_module,
        "_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS",
        backward_threshold,
    )
    scorer = WholePoseScoringModule(
        torch.ones(4), [QuadraticTerm(scale) for scale in (1.0, 2.0, 3.0, 4.0)]
    )
    coords = torch.arange(3.0, requires_grad=True)

    score = scorer(coords).sum()
    (gradient,) = torch.autograd.grad(score, coords, create_graph=True)
    (second_derivative,) = torch.autograd.grad(gradient.sum(), coords)

    torch.testing.assert_close(gradient, 20 * coords.detach())
    torch.testing.assert_close(second_derivative, torch.full_like(coords, 20))


def test_rotamer_scores_call_hooked_terms():
    class Term(torch.nn.Module):
        n_poses = n_rots = n_score_types = 1
        packing_score_iterator = None

        def forward(self, coords):
            return coords.view(1, 1), torch.zeros((3, 1), dtype=torch.int32)

    term = Term()
    scorer = RotamerScoringModule(torch.tensor([1.0, 2.0]), [Term(), term])
    coords = torch.tensor([3.0], requires_grad=True)
    with term.register_forward_hook(lambda m, args, out: (2 * out[0], out[1])):
        score = scorer(coords).to_dense().sum()
        assert score.item() == 15
        assert torch.autograd.grad(score, coords)[0].item() == 5
        with torch.no_grad():
            assert scorer.forward_sparse_entries(coords)[1].sum() == 15
            pages = scorer._iter_weighted_sparse_entries(
                coords, retain_shared_dispatch=False
            )
            assert sum(v.sum() for _, _, v in pages) == 15
    assert scorer(coords).to_dense().sum() == 9


def test_rotamer_scorer_combines_identical_sparse_layouts(
    torch_device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        score_function_module, "_CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES", 0
    )

    class SparseTerm(torch.nn.Module):
        def __init__(self, scores: torch.Tensor, indices: torch.Tensor) -> None:
            super().__init__()
            self.scores = scores
            self.indices = indices
            self.n_poses = 1
            self.n_rots = 3

        def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.scores * coords, self.indices

    shared = torch.tensor(
        [[0, 0], [0, 1], [1, 0]], dtype=torch.int32, device=torch_device
    )
    distinct = torch.tensor(
        [[0, 0], [0, 2], [2, 1]], dtype=torch.int32, device=torch_device
    )
    terms = [
        SparseTerm(torch.tensor([[1.0, 2.0]], device=torch_device), shared),
        SparseTerm(torch.tensor([[3.0, 4.0]], device=torch_device), shared.clone()),
        SparseTerm(torch.tensor([[5.0, 6.0]], device=torch_device), distinct),
    ]
    scorer = RotamerScoringModule(
        torch.tensor([1.0, 2.0, 4.0], device=torch_device), terms
    )
    coords = torch.ones((), device=torch_device, requires_grad=True)

    scores = scorer(coords)
    dense_scores = scores.to_dense()

    assert scores._nnz() == 4
    torch.testing.assert_close(
        dense_scores,
        torch.tensor(
            [[[0.0, 7.0, 20.0], [10.0, 0.0, 0.0], [0.0, 24.0, 0.0]]],
            device=torch_device,
        ),
    )
    dense_scores.sum().backward()
    torch.testing.assert_close(coords.grad, torch.tensor(61.0, device=torch_device))


def test_rotamer_weighted_reduction_preserves_layout_values_and_gradients(
    torch_device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        score_function_module, "_CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES", 0
    )

    class SparseTerm(torch.nn.Module):
        def __init__(self, scores: torch.Tensor, indices: torch.Tensor) -> None:
            super().__init__()
            self.scores = scores
            self.indices = indices
            self.n_score_types = scores.shape[0]
            self.n_poses = 1
            self.n_rots = 3

        def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.scores * coords, self.indices

    shared = torch.tensor(
        [[0, 0, 0], [0, 0, 1], [0, 1, 2]],
        dtype=torch.int32,
        device=torch_device,
    )
    distinct = torch.tensor(
        [[0, 0], [1, 2], [0, 1]], dtype=torch.int32, device=torch_device
    )
    score_lanes = [
        torch.tensor(
            [[1.0, 2.0, 3.0], [4.0, -1.0, 2.0], [0.5, 1.5, -2.0]],
            device=torch_device,
        ),
        torch.tensor([[7.0, 8.0, 9.0], [-3.0, 2.0, 1.0]], device=torch_device),
        torch.tensor([[2.0, 5.0], [4.0, -6.0]], device=torch_device),
    ]
    weights = torch.tensor([0.0, 2.0, -1.0, 0.0, 4.0, -3.0, 0.5], device=torch_device)
    scorer = RotamerScoringModule(
        weights,
        [
            SparseTerm(score_lanes[0], shared),
            SparseTerm(score_lanes[1], shared.clone()),
            SparseTerm(score_lanes[2], distinct),
        ],
    )
    scorer.weights.requires_grad_(True)
    coords = torch.tensor(1.25, device=torch_device, requires_grad=True)

    indices, values = scorer.forward_sparse_entries(coords)

    reference_weights = weights.detach().clone().requires_grad_(True)
    reference_coords = coords.detach().clone().requires_grad_(True)
    first = (reference_weights[:3, None] * score_lanes[0] * reference_coords).sum(dim=0)
    second = (reference_weights[3:5, None] * score_lanes[1] * reference_coords).sum(
        dim=0
    )
    third = (reference_weights[5:, None] * score_lanes[2] * reference_coords).sum(dim=0)
    reference_values = torch.cat((first + second, third))
    upstream = torch.linspace(0.25, 1.25, values.numel(), device=torch_device)
    actual_grads = torch.autograd.grad(
        (values * upstream).sum(), (coords, scorer.weights)
    )
    reference_grads = torch.autograd.grad(
        (reference_values * upstream).sum(),
        (reference_coords, reference_weights),
    )

    assert torch.equal(indices, torch.cat((shared, distinct), dim=1))
    torch.testing.assert_close(values, reference_values)
    torch.testing.assert_close(actual_grads[0], reference_grads[0])
    torch.testing.assert_close(actual_grads[1].reshape(-1), reference_grads[1])


def test_weighted_score_sum_has_output_sized_cuda_peak_growth(
    torch_device: torch.device,
) -> None:
    if torch_device.type != "cuda":
        pytest.skip("CUDA allocation accounting test")

    weights = torch.tensor([0.0, 2.0, -1.0, 0.5], device=torch_device)
    measurements = []
    for n_entries in (1024 * 1024, 4 * 1024 * 1024):
        scores = torch.ones((4, n_entries), device=torch_device)
        # Exclude lazy setup; uncached BLAS workspace can still be allocated
        # on every call, independently of the number of score entries.
        score_function_module._weighted_score_sum(weights, scores)
        torch.cuda.synchronize(torch_device)
        torch.cuda.reset_peak_memory_stats(torch_device)
        baseline = torch.cuda.memory_allocated(torch_device)

        result = score_function_module._weighted_score_sum(weights, scores)
        torch.cuda.synchronize(torch_device)
        peak_delta = torch.cuda.max_memory_allocated(torch_device) - baseline
        measurements.append((peak_delta, result.nbytes))
        torch.testing.assert_close(result, torch.full_like(result, 1.5))
        del result, scores

    # Fixed workspace cancels; a materialized four-lane product does not.
    peak_growth = measurements[1][0] - measurements[0][0]
    output_growth = measurements[1][1] - measurements[0][1]
    assert peak_growth <= output_growth + 8 * 1024 * 1024


def test_rotamer_scorer_raw_entries_keep_int32_and_uncoalesced_duplicates() -> None:
    class SparseTerm(torch.nn.Module):
        n_poses = 1
        n_rots = 2

        def __init__(self, indices: list[tuple[int, int]], values: list[float]) -> None:
            super().__init__()
            self.indices = torch.tensor(
                [[0] * len(indices), *zip(*indices)], dtype=torch.int32
            )
            self.values = torch.tensor([values])

        def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.values * coords, self.indices

    scorer = RotamerScoringModule(
        torch.tensor([2.0, 3.0]),
        [SparseTerm([(0, 0), (0, 1)], [4.0, 5.0]), SparseTerm([(0, 1)], [7.0])],
    )

    indices, values = scorer.forward_sparse_entries(torch.ones(()))

    assert indices.dtype == torch.int32
    assert indices.shape == (3, 3)
    assert torch.equal(indices[:, 1], indices[:, 2])
    torch.testing.assert_close(values, torch.tensor([8.0, 10.0, 21.0]))


def test_cpu_rotamer_scorer_coalesces_subset_layouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(score_function_module, "_CPU_ROTAMER_SORTED_LAYOUT_MIN_NNZ", 0)

    class SparseTerm(torch.nn.Module):
        def __init__(self, scores: torch.Tensor, indices: torch.Tensor) -> None:
            super().__init__()
            self.scores = scores
            self.indices = indices
            self.n_poses = 1
            self.n_rots = 3

        def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.scores * coords, self.indices

    complete = torch.tensor([[0, 0, 0], [2, 0, 1], [2, 0, 1]], dtype=torch.int32)
    subset = complete[:, [0, 2]]
    scorer = RotamerScoringModule(
        torch.tensor([1.0, 2.0]),
        [
            SparseTerm(torch.tensor([[1.0, 2.0, 3.0]]), complete),
            SparseTerm(torch.tensor([[4.0, 5.0]]), subset),
        ],
    )
    coords = torch.ones((), requires_grad=True)

    scores = scorer(coords)

    assert scores.is_coalesced()
    torch.testing.assert_close(
        scores.to_dense(),
        torch.tensor([[[2.0, 0.0, 0.0], [0.0, 13.0, 0.0], [0.0, 0.0, 9.0]]]),
    )
    scores.values().sum().backward()
    torch.testing.assert_close(coords.grad, torch.tensor(24.0))


def test_rotamer_scorer_reuses_only_exact_cutoff_dispatch_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        score_function_module, "_cpu_score_term_worker_count", lambda *_: 1
    )
    indices = torch.tensor([[0], [0], [0]], dtype=torch.int32)

    class Producer(torch.nn.Module):
        n_poses = 1
        n_rots = 1
        block_neighbor_cutoff = 6.0
        rotamer_dispatch_key = "sphere_overlap"

        def forward(self, coords):
            return coords.reshape(1, 1), indices

    class Consumer(torch.nn.Module):
        n_poses = 1
        n_rots = 1
        accepts_shared_dispatch = True
        rotamer_dispatch_key = "sphere_overlap"

        def __init__(self, cutoff):
            super().__init__()
            self.block_neighbor_cutoff = cutoff
            self.received = None

        def forward(self, coords, shared_dispatch=None):
            self.received = shared_dispatch
            return coords.reshape(1, 1), (
                indices.clone() if shared_dispatch is None else shared_dispatch
            )

    matching = Consumer(6.0)
    changed = Consumer(6.5)
    scorer = RotamerScoringModule(torch.ones(3), [Producer(), matching, changed])

    scores = scorer(torch.ones(()))

    assert matching.received is indices
    assert changed.received is None
    torch.testing.assert_close(scores.to_dense(), torch.tensor([[[3.0]]]))


def test_rotamer_superset_dispatch_policy() -> None:
    compatible = score_function_module._rotamer_dispatch_cutoff_compatible

    assert compatible("cpu", 6.0, 6.0)
    assert not compatible("cpu", 6.0, 5.5)
    assert compatible("cuda", 6.0, 5.5)
    assert not compatible("cuda", 5.5, 6.0)


def test_cpu_rotamer_terms_run_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    barrier = threading.Barrier(2, timeout=2)

    class SparseTerm(torch.nn.Module):
        n_poses = 1
        n_rots = 1

        def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            barrier.wait()
            scores = coords.reshape(1, 1)
            indices = torch.zeros((3, 1), dtype=torch.int32)
            return scores, indices

    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    scorer = RotamerScoringModule(torch.ones(2), [SparseTerm(), SparseTerm()])

    scores = scorer(torch.ones(()))

    torch.testing.assert_close(scores.to_dense(), torch.tensor([[[2.0]]]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nonbonded_nonfinite_coords_and_waters_preserve_parity(
    ubq_pdb, default_database, torch_device: torch.device, dtype: torch.dtype
) -> None:
    from tmol.score._standard_terms import (
        LKBallEnergyTerm,
        _lk_ball_args,
        _water_inputs,
    )

    op = _load_bridge()
    groups = (
        (
            "ljlk_elec",
            (
                ScoreType.fa_ljatr,
                ScoreType.fa_ljrep,
                ScoreType.fa_lk,
                ScoreType.fa_elec,
            ),
        ),
        (
            "lk_ball",
            (
                ScoreType.lk_ball,
                ScoreType.lk_ball_iso,
                ScoreType.lk_bridge,
                ScoreType.lk_bridge_uncpl,
            ),
        ),
    )

    def eval_whole_pose(
        device: torch.device, score_types: tuple[ScoreType, ...], mode: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pose = pose_stack_from_file(
            ubq_pdb, device=device, residue_end=6, optimize_hydrogens=False
        )
        sfxn = ScoreFunction(default_database, device=device)
        for score_type in score_types:
            sfxn.set_weight(score_type, 1.0)
        scorer = sfxn.render_whole_pose_scoring_module(pose)
        coords = pose.coords.detach().clone().to(dtype)
        if mode == "nan":
            coords[0, 4, 0] = float("nan")
        else:
            coords[0, 4, 0] = float("inf")
            coords[0, 24, 0] = float("inf")
        energy, grad = scorer.value_and_grad(coords, use_graph=False)
        return energy.detach().cpu(), grad.detach().cpu()

    for name, score_types in groups:
        for mode in ("nan", "same_sign_inf"):
            energy, grad = eval_whole_pose(torch_device, score_types, mode)
            ref_energy, ref_grad = eval_whole_pose(
                torch.device("cpu"), score_types, mode
            )
            if mode == "nan" or name == "ljlk_elec":
                assert bool(energy.isnan().any())
            assert bool((~grad.isfinite()).any())
            assert torch.equal(energy.isnan(), ref_energy.isnan())
            assert torch.equal(grad.isfinite(), ref_grad.isfinite())
            assert torch.equal(grad.isnan(), ref_grad.isnan())

    def eval_lk_ball_direct(
        device: torch.device, mode: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pose = pose_stack_from_file(
            ubq_pdb, device=device, residue_end=6, optimize_hydrogens=False
        )
        sfxn = ScoreFunction(default_database, device=device)
        for score_type in groups[1][1]:
            sfxn.set_weight(score_type, 1.0)
        term = sfxn.render_whole_pose_scoring_module(pose).term_modules[0]
        coords = pose.coords.detach().clone().to(dtype)
        common_base = (coords.reshape(-1, 3), *term.common_parameters)
        params = [
            p.to(dtype) if isinstance(p, torch.Tensor) and p.is_floating_point() else p
            for p in term.term_parameters
        ]
        wargs = _water_inputs(common_base, params, params[29])
        with torch.no_grad():
            waters = op.water_gen(common_base[0], wargs).clone()
        has_w0 = waters[:, 0, 0].isfinite()
        if mode == "inf_water":
            waters[has_w0, 2, :] = 0.0
            waters[has_w0, 2, 0] = float("inf")
        else:
            coords[0, 0, 0] = float("inf")
            coords[0, 6, 0] = float("inf")
        coords.requires_grad_(True)
        waters.requires_grad_(True)
        common = (coords.reshape(-1, 3), *term.common_parameters)
        lk_scores, _ = LKBallEnergyTerm._score_ops.pose(
            *_lk_ball_args(common, params, False),
            term._empty_block_neighbors,
            waters=waters,
            water_meta=(),
            split_pairs=params[30],
        )
        dx, dw = torch.autograd.grad(lk_scores.sum(), (coords, waters))
        return lk_scores.detach().cpu(), dx.detach().cpu(), dw.detach().cpu()

    for mode in ("inf_water", "same_sign_inf"):
        lk_scores, dx, dw = eval_lk_ball_direct(torch_device, mode)
        ref_scores, ref_dx, ref_dw = eval_lk_ball_direct(torch.device("cpu"), mode)
        assert bool(lk_scores.isfinite().all())
        assert int((~dx.isfinite()).sum()) > 0
        if mode == "inf_water":
            assert int((~dw.isfinite()).sum()) > 0
        assert torch.equal(lk_scores.isnan(), ref_scores.isnan())
        assert torch.equal(dx.isfinite(), ref_dx.isfinite())
        assert torch.equal(dx.isnan(), ref_dx.isnan())
        assert torch.equal(dw.isfinite(), ref_dw.isfinite())


def test_cuda_graphed_protein_score_matches_eager(ubq_pdb, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    pose_stack = pdb_fragment(tmol, ubq_pdb, torch_device, 10)
    # Reweighting the graph below must not alter later tests' beta2016 scores.
    sfxn = _non_memoized_beta2016(torch_device)
    # Capture the first scorer before an eager call can warm its native plan.
    gc.collect()
    graphed = sfxn.render_whole_pose_scoring_module(pose_stack, cuda_graph=True)

    eager = sfxn.render_whole_pose_scoring_module(pose_stack)

    eager_coords = pose_stack.coords.detach().clone().requires_grad_(True)
    expected_score = eager(eager_coords)
    (expected_grad,) = torch.autograd.grad(expected_score.sum(), eager_coords)
    expected_terms = eager(pose_stack.coords, sum_terms=False, apply_weights=False)

    assert graphed._cuda_forward_graph_uses_fused_execution
    assert graphed._cuda_forward_graph_uses_weighted_fusion
    graph_coords = pose_stack.coords.detach().clone().requires_grad_(True)
    graph_score = graphed(graph_coords)
    (graph_grad,) = torch.autograd.grad(graph_score.sum(), graph_coords)

    torch.testing.assert_close(graph_score, expected_score, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(graph_grad, expected_grad, rtol=1e-4, atol=1e-3)

    # A later replay must not mutate a score retained by an optimizer.
    retained_graph_score = graph_score.detach().clone()
    replay_coords = pose_stack.coords.detach().clone().requires_grad_(True)
    graphed(replay_coords)
    torch.testing.assert_close(graph_score, retained_graph_score)
    # Non-default reductions intentionally retain their normal eager semantics.
    torch.testing.assert_close(
        graphed(pose_stack.coords, sum_terms=False, apply_weights=False),
        expected_terms,
    )

    # Captured graphs read the scorer's weight buffer at replay time.  Keep
    # every canonical lane independently editable even when the internal
    # execution planner groups compatible terms into one traversal.
    with torch.no_grad():
        eager.weights.copy_(
            torch.linspace(
                0.0,
                1.0,
                eager.weights.numel(),
                device=eager.weights.device,
                dtype=eager.weights.dtype,
            ).reshape_as(eager.weights)
        )
        graphed.weights.copy_(eager.weights)
    reweighted_coords = pose_stack.coords.detach().clone().requires_grad_(True)
    expected_reweighted = eager(reweighted_coords)
    (expected_reweighted_grad,) = torch.autograd.grad(
        expected_reweighted.sum(), reweighted_coords
    )
    graph_reweighted_coords = pose_stack.coords.detach().clone().requires_grad_(True)
    graph_reweighted = graphed(graph_reweighted_coords)
    (graph_reweighted_grad,) = torch.autograd.grad(
        graph_reweighted.sum(), graph_reweighted_coords
    )
    torch.testing.assert_close(
        graph_reweighted, expected_reweighted, rtol=1e-5, atol=1e-3
    )
    torch.testing.assert_close(
        graph_reweighted_grad,
        expected_reweighted_grad,
        rtol=1e-4,
        atol=1e-3,
    )

    changed_coords = pose_stack.coords.detach().clone()
    changed_coords[0, 0, 0] += 0.1
    torch.testing.assert_close(
        graphed(changed_coords), eager(changed_coords), rtol=1e-5, atol=1e-3
    )

    with pytest.raises(ValueError, match="must have shape"):
        graphed(changed_coords[0])
    with pytest.raises(TypeError, match="must have dtype"):
        graphed(changed_coords.to(torch.float64))
    with pytest.raises(ValueError, match="must be on"):
        graphed(changed_coords.cpu())

    # A pending backward owns the capture, never the enclosing scorer.
    pending = graphed(graph_coords)
    scorer = weakref.ref(graphed)
    del graphed
    assert scorer() is None
    (grad,) = torch.autograd.grad(pending.sum(), graph_coords)
    torch.testing.assert_close(grad, expected_reweighted_grad, rtol=1e-4, atol=1e-3)


def test_large_cuda_pose_score_matches_serial_terms_on_caller_stream(
    systems_bysize, torch_device
):
    if torch_device.type != "cuda":
        pytest.skip("Requires CUDA")

    pose = pose_stack_from_file(
        systems_bysize[600],
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    scorer = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    coords = pose.coords.detach().clone()
    caller_stream = torch.cuda.Stream()

    with torch.inference_mode(), torch.cuda.stream(caller_stream):
        # Queue an input change on the caller stream. The term streams must
        # observe it, and the returned score must be safe to consume there.
        coords[0, 0, 0] += 0.125
        serial_terms = torch.cat([term(coords) for term in scorer.term_modules], dim=0)
        expected = (serial_terms * scorer.weights).sum(dim=0)
        actual = scorer(coords)

    caller_stream.synchronize()
    assert scorer._whole_pose_plan is not None or scorer._cuda_term_streams is not None
    # Independent term reductions use atomics, so their final addition order
    # differs across streams and launches.
    torch.testing.assert_close(actual, expected, rtol=5e-5, atol=1e-2)

    scorer.enable_cuda_graphs(coords, mode="forward")
    assert scorer._whole_pose_plan is not None or scorer._cuda_term_streams is not None
    torch.testing.assert_close(scorer(coords), expected, rtol=5e-5, atol=1e-2)

    with torch.inference_mode(), torch.cuda.stream(caller_stream):
        coords[0, 0, 1] -= 0.25
        serial_terms = torch.cat([term(coords) for term in scorer.term_modules], dim=0)
        stream_expected = (serial_terms * scorer.weights).sum(dim=0)
        stream_actual = scorer(coords).clone()

    caller_stream.synchronize()
    torch.testing.assert_close(stream_actual, stream_expected, rtol=5e-5, atol=1e-2)


def test_large_cuda_compact_scores_match_block_pair_reference(
    systems_bysize, default_database, torch_device
):
    if torch_device.type != "cuda":
        pytest.skip("Requires CUDA")

    single_pose = pose_stack_from_file(
        systems_bysize[300],
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    # Eight 300-residue poses cross both compact-dispatch thresholds and the
    # higher threshold for differentiable cross-term stream overlap.
    pose = PoseStackBuilder.from_poses([single_pose] * 8, device=torch_device)
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    whole_scorer = sfxn.render_whole_pose_scoring_module(pose)
    block_scorer = sfxn.render_block_pair_scoring_module(pose)

    with torch.inference_mode():
        compact = whole_scorer(pose.coords, sum_terms=False, apply_weights=False)
        block_pairs = block_scorer(pose.coords, sum_terms=False, apply_weights=False)

    torch.testing.assert_close(
        compact, block_pairs.sum(dim=(2, 3)), rtol=1e-5, atol=3e-3
    )

    caller_stream = torch.cuda.Stream()
    with torch.cuda.stream(caller_stream):
        whole_coords = pose.coords.detach().clone().requires_grad_(True)
        whole_score = whole_scorer(whole_coords).sum()
        whole_grad = torch.autograd.grad(whole_score, whole_coords)[0]
    caller_stream.synchronize()
    block_coords = pose.coords.detach().clone().requires_grad_(True)
    block_score = block_scorer(block_coords).sum()
    block_grad = torch.autograd.grad(block_score, block_coords)[0]

    torch.testing.assert_close(whole_score, block_score, rtol=1e-5, atol=1e-2)
    torch.testing.assert_close(whole_grad, block_grad, rtol=2e-3, atol=2e-3)

    # Compact weighted fusion is profitable inside capture even above the
    # eager forward threshold. Both graph paths must preserve the
    # device-resident compact neighbor count.
    whole_scorer.enable_cuda_graphs(whole_coords, mode="both")
    assert whole_scorer._cuda_forward_graph_uses_fused_execution
    assert whole_scorer._cuda_forward_graph_uses_weighted_fusion
    graph_coords = pose.coords.detach().clone().requires_grad_(True)
    graph_score = whole_scorer(graph_coords).sum()
    graph_grad = torch.autograd.grad(graph_score, graph_coords)[0]
    torch.testing.assert_close(graph_score, whole_score, rtol=1e-5, atol=1e-2)
    torch.testing.assert_close(graph_grad, whole_grad, rtol=2e-3, atol=2e-3)


def test_block_pair_reduction_includes_hooked_zero_terms():
    class Term(torch.nn.Module):
        def forward(self, coords):
            return coords.view(1, 1, 1, 1)

    coords = torch.tensor([3.0], requires_grad=True)
    zero = ZeroTermPoseScoringModule("zero", 1, 1, coords.device, 1)
    scorer = BlockPairScoringModule(torch.tensor([1.0, 2.0]), [Term(), zero])
    with zero.register_forward_hook(lambda m, args, out: out + 2 * args[0]):
        score = scorer(coords)
        torch.testing.assert_close(score, scorer(coords, sum_terms=False).sum(0))
        assert score.item() == 15
        assert torch.autograd.grad(score.sum(), coords)[0].item() == 5


def test_block_pair_scoring_supports_only_invariant_zero_terms(torch_device):
    scorer = BlockPairScoringModule(
        torch.ones(2, device=torch_device),
        [ZeroTermPoseScoringModule("zero", 2, 3, torch_device, 4)],
    )
    coords = torch.zeros((3, 1, 3), device=torch_device, requires_grad=True)

    scores = scorer(coords)

    assert scores.shape == (3, 4, 4)
    assert torch.count_nonzero(scores) == 0
    scores.sum().backward()


def test_cpu_block_pair_terms_parallelize_only_forward(monkeypatch):
    barrier = threading.Barrier(2, timeout=2)

    class RecordingTerm(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale
            self.parallel = True
            self.thread_ids = []

        def forward(self, coords):
            self.thread_ids.append(threading.get_ident())
            if self.parallel:
                barrier.wait()
            return (self.scale * coords.sum()).expand(1, 1, 2, 2)

    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    terms = [RecordingTerm(1.0), RecordingTerm(2.0)]
    scorer = BlockPairScoringModule(
        torch.tensor([1.0, 7.0, 1.0]),
        [
            terms[0],
            ZeroTermPoseScoringModule("zero", 1, 1, torch.device("cpu"), 2),
            terms[1],
        ],
    )

    with torch.no_grad():
        scores = scorer(torch.ones((1, 1, 3)))

    torch.testing.assert_close(scores, torch.full((1, 2, 2), 9.0))
    assert all(term.thread_ids[0] != threading.get_ident() for term in terms)

    for term in terms:
        term.thread_ids.clear()
    with torch.no_grad():
        unweighted = scorer(torch.ones((1, 1, 3)), sum_terms=False, apply_weights=False)

    torch.testing.assert_close(unweighted[:, 0, 0, 0], torch.tensor([3.0, 0.0, 6.0]))
    assert all(term.thread_ids[0] != threading.get_ident() for term in terms)

    coords = torch.ones((1, 1, 3), requires_grad=True)
    for term in terms:
        term.parallel = False
        term.thread_ids.clear()
    scorer(coords).sum().backward()

    torch.testing.assert_close(coords.grad, torch.full_like(coords, 12.0))
    assert all(term.thread_ids == [threading.get_ident()] for term in terms)


@pytest.mark.parametrize("topology_only", [False, True])
def test_packing_releases_previous_page_before_allocating_next(
    monkeypatch, topology_only
):
    import weakref

    class Term(torch.nn.Module):
        def __init__(self, name, width, cutoff):
            super().__init__()
            self.classname = name
            self.n_score_types = width
            self.block_neighbor_cutoff = cutoff
            self.rotamer_dispatch_key = "sphere_overlap"
            self.n_poses = 1
            self.n_rots = 4

    ljlk = Term("LJLK", 3, 6.0)
    elec = Term("Elec", 1, 5.5)
    fused = score_function_module._FusedLJLKAndElecRotamerModule(ljlk, elec)
    scorer = RotamerScoringModule(torch.ones(4), [ljlk, elec])
    scorer._fused_ljlk_elec = fused
    scorer._fused_ljlk_elec_index = 0
    scorer._fused_ljlk_elec_weight_offset = 0
    monkeypatch.setattr(fused, "_native_arguments", lambda _: ())
    monkeypatch.setattr(score_function_module, "_PACK_FUSED_ROTAMER_SCORE_WINDOW", 2)
    live_layouts = []
    live_scores = []

    def dispatches(_):
        for _ in range(3):
            assert all(ref() is None for ref in live_layouts)
            assert all(ref() is None for ref in live_scores)
            indices = torch.zeros((3, 4), dtype=torch.int32)
            live_layouts.append(weakref.ref(indices))
            yield indices
            del indices

    def score(*args):
        assert not topology_only
        assert all(ref() is None for ref in live_scores)
        indices = args[-1]
        scores = torch.ones((1, indices.shape[1]))
        live_scores.append(weakref.ref(scores))
        return scores, indices, torch.empty(0)

    monkeypatch.setattr(fused, "iter_packing_dispatches", dispatches)
    monkeypatch.setattr(_load_bridge(), "ljlk_elec_weighted_rotamer_scores", score)
    n_pages = 0
    with torch.no_grad():
        for _, indices, values in scorer._iter_weighted_sparse_entries(
            torch.zeros((1, 3)),
            retain_shared_dispatch=False,
            topology_only=topology_only,
        ):
            assert indices.shape == (3, 2)
            assert values.numel() == (0 if topology_only else 2)
            n_pages += 1
            del indices, values
    assert n_pages == 6
    assert all(ref() is None for ref in live_layouts + live_scores)


@pytest.mark.parametrize("topology_only", [False, True])
def test_packing_releases_term_iterator_pages(topology_only):
    import weakref

    live_pages = []

    class Term(torch.nn.Module):
        n_score_types = 1
        packing_score_iterator = True

        def iter_packing_entries(self, coords, *, topology_only):
            for _ in range(3):
                assert all(ref() is None for ref in live_pages)
                indices = torch.zeros((3, 2), dtype=torch.int32)
                scores = None if topology_only else torch.ones((1, 2))
                live_pages.append(weakref.ref(indices))
                if scores is not None:
                    live_pages.append(weakref.ref(scores))
                yield scores, indices
                del scores, indices

    scorer = RotamerScoringModule(torch.ones(1), [Term()])
    n_pages = 0
    for _, indices, values in scorer._iter_weighted_sparse_entries(
        torch.zeros((1, 3)),
        retain_shared_dispatch=False,
        topology_only=topology_only,
    ):
        assert values.numel() == (0 if topology_only else 2)
        n_pages += 1
        del indices, values
    assert n_pages == 3
    assert all(ref() is None for ref in live_pages)


@pytest.mark.parametrize("layout", ["dense", "strided", "negative"])
def test_whole_pose_gradient_accumulation(ubq_pdb, torch_device, layout):
    poses = [pdb_fragment(tmol, ubq_pdb, torch_device, n) for n in (4, 6)]
    pose = PoseStackBuilder.from_poses(poses, device=torch_device)
    scorer = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    if scorer._native_score_capture is None:
        pytest.skip("Requires stable native operators")
    coords = pose.coords.detach().clone()
    if layout == "strided":
        coords = torch.stack((coords, coords), dim=1)[:, 0]
    coords.requires_grad_()
    if layout == "negative":
        coords = torch._neg_view(coords)
    # Explicitly exercise the aggregate path even where CPU execution policy
    # selects threaded terms or weighted pair fusion instead.
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        actual = scorer._score_with_gradients(coords)
        expected = (scorer.unweighted_scores(coords) * scorer.weights).sum(0)
        actual.mul_(1.25)
        expected.mul_(1.25)
        upstream = torch.tensor([0.25, -0.75], device=torch_device, requires_grad=True)
        ga = torch.autograd.grad(
            actual, coords, upstream, create_graph=True, retain_graph=True
        )[0]
        ge = torch.autograd.grad(expected, coords, upstream, create_graph=True)[0]
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-5)
        torch.testing.assert_close(ga, ge, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(
            torch.autograd.grad(ga.sum(), upstream)[0],
            torch.autograd.grad(ge.sum(), upstream)[0],
            atol=1e-3,
            rtol=1e-4,
        )
        # The ordinary backward uses the single CUDA reduction kernel.
        ordinary = torch.autograd.grad(actual, coords, upstream.detach())[0]
        torch.testing.assert_close(ordinary, ge, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("term_name", ["CartBonded", "HBond", "Disulfide"])
def test_whole_pose_accumulation_preserves_term_hooks(
    ubq_pdb, torch_device, monkeypatch, term_name
):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    scorer = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    if scorer._native_score_capture is None:
        pytest.skip("Requires stable native operators")
    term = next(t for t in scorer._execution_modules if t.classname == term_name)
    if term_name != "Disulfide":  # This pose has no disulfide bonds.
        assert score_function_module._can_capture_score_term(term)
    coords = pose.coords.detach().clone().requires_grad_()
    nested = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    # Hooks may transform inputs/outputs and evaluate another rendered scorer.
    with term.register_forward_pre_hook(lambda module, args: (args[0] * 1.001,)):
        with term.register_forward_hook(
            lambda module, args, output: output.square()
            + nested._score_with_gradients(args[0])
        ):
            assert not score_function_module._can_capture_score_term(term)
            actual = scorer._score_with_gradients(coords)
            expected = (scorer.unweighted_scores(coords) * scorer.weights).sum(0)
            torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-5)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), coords)[0],
                torch.autograd.grad(expected.sum(), coords)[0],
                atol=1e-3,
                rtol=1e-4,
            )

    # Native term parameters are held in lists, not registered module fields.
    # Enabling gradients after rendering must still select ordinary autograd.
    ref = next(t for t in scorer.term_modules if t.classname == "Ref")
    pose_ref = ref.term_parameters[1].requires_grad_()
    actual = scorer(coords)
    expected = (scorer.unweighted_scores(coords) * scorer.weights).sum(0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), pose_ref)[0],
        torch.autograd.grad(expected.sum(), pose_ref)[0],
    )


def test_default_float64_keeps_weights_and_ljlk_global_params_float32(
    ubq_pdb, default_database, torch_device
):
    from tmol.pack import PreparedOptHTask

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        pose = pose_stack_from_file(
            ubq_pdb, residue_end=10, optimize_hydrogens=False, device=torch_device
        )
        sfxn = _non_memoized_beta2016(torch_device, param_db=default_database)
        assert sfxn._weights.dtype == torch.float32

        lk_ball_term = next(
            term
            for term in sfxn.all_terms()
            if type(term).__name__ == "LKBallEnergyTerm"
        )
        for field in attr.fields(type(lk_ball_term.ljlk_param_resolver.global_params)):
            tensor = getattr(lk_ball_term.ljlk_param_resolver.global_params, field.name)
            assert tensor.dtype == torch.float32, field.name

        dslf_term = next(
            term
            for term in sfxn.all_terms()
            if type(term).__name__ == "DisulfideEnergyTerm"
        )
        for field in attr.fields(type(dslf_term.global_params)):
            tensor = getattr(dslf_term.global_params, field.name)
            assert tensor.dtype == torch.float32, field.name

        scorer = sfxn.render_whole_pose_scoring_module(pose)
        coords = pose.coords.detach().clone().requires_grad_(True)
        energy = scorer(coords)
        (grad,) = torch.autograd.grad(energy.sum(), coords)
        assert energy.dtype == torch.float32
        assert grad.dtype == torch.float32
        assert torch.isfinite(energy).all()
        assert torch.isfinite(grad).all()

        bp = sfxn.render_block_pair_scoring_module(pose)
        bp_energy = bp(pose.coords)
        assert bp_energy.dtype == torch.float32
        assert torch.isfinite(bp_energy).all()

        packed = tmol.pack_rotamers(pose, sfxn, PreparedOptHTask(pose), seed=1)
        assert torch.isfinite(packed.coords).all()
    finally:
        torch.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("kind", ["whole_pose", "frozen_context", "block_pair"])
def test_scoring_modules_validate_coords_shape_dtype_and_device(
    ubq_pdb, torch_device, kind
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    sfxn = beta2016_score_function(device=torch_device)
    if kind == "whole_pose":
        scorer = sfxn.render_whole_pose_scoring_module(pose)
    elif kind == "frozen_context":
        mask = torch.zeros(
            pose.block_type_ind.shape, dtype=torch.bool, device=torch_device
        )
        mask[:, 1] = True
        scorer = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mask)
    else:
        scorer = sfxn.render_block_pair_scoring_module(pose)

    coords = pose.coords
    bad_shapes = [
        coords.reshape(-1, 3),
        coords.repeat(2, 1, 1),
        coords[:, :-1, :],
        coords[..., :2],
    ]
    for bad in bad_shapes:
        with pytest.raises(
            ValueError, match="expected floating coordinates with shape"
        ):
            scorer(bad)
        with pytest.raises(
            ValueError, match="expected floating coordinates with shape"
        ):
            scorer.unweighted_scores(bad)

    for bad in (
        coords.to(torch.int32),
        torch.zeros_like(coords, dtype=torch.bool),
        coords.to(torch.float16),
        coords.to(torch.bfloat16),
    ):
        with pytest.raises(
            ValueError, match="expected floating coordinates with shape"
        ):
            scorer(bad)

    for bad in ([], coords.tolist()):
        with pytest.raises(TypeError, match="expected torch.Tensor coordinates"):
            scorer(bad)
        with pytest.raises(TypeError, match="expected torch.Tensor coordinates"):
            scorer.unweighted_scores(bad)

    wrong_device = torch.empty(coords.shape, dtype=coords.dtype, device="meta")
    with pytest.raises(ValueError, match="expected coordinates on device"):
        scorer(wrong_device)

    if kind in ("whole_pose", "frozen_context"):
        with pytest.raises(
            ValueError, match="expected floating coordinates with shape"
        ):
            scorer.value_and_grad(coords[:, :-1, :])
        with pytest.raises(TypeError, match="expected torch.Tensor coordinates"):
            scorer.value_and_grad([])
        if torch_device.type == "cuda":
            for mode in ("forward", "forward_backward"):
                graphed = sfxn.render_whole_pose_scoring_module(
                    pose,
                    cuda_graph=mode,
                    movable_blocks=mask if kind == "frozen_context" else None,
                )
                with pytest.raises(
                    TypeError, match="expected torch.Tensor coordinates"
                ):
                    graphed([])
                with torch.no_grad():
                    with pytest.raises(
                        TypeError, match="expected torch.Tensor coordinates"
                    ):
                        graphed([])
                with pytest.raises(
                    TypeError, match="expected torch.Tensor coordinates"
                ):
                    graphed.value_and_grad([])
                for bad_dt in (torch.float16, torch.bfloat16):
                    bad = coords.to(bad_dt).requires_grad_(mode == "forward_backward")
                    with pytest.raises(
                        TypeError, match="CUDA graph coordinates must have dtype"
                    ):
                        graphed(bad)
    else:
        pairs = torch.tensor([[0, 1]], dtype=torch.int64, device=torch_device)
        with pytest.raises(
            ValueError, match="expected floating coordinates with shape"
        ):
            scorer.score_interactions(coords[:, :-1, :], pairs)


def test_missing_ligand_param_db_keyerror_includes_hint(
    ubq_pdb, default_database, torch_device
):
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 3)
    sfxn = ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)
    term = sfxn.all_terms()[0]

    def fail_setup(_pose_stack):
        raise KeyError("LIG_ATOM_TYPE")

    term.setup_poses = fail_setup
    with pytest.raises(KeyError) as exc_info:
        sfxn.render_whole_pose_scoring_module(pose)
    msg = str(exc_info.value)
    assert "LIG_ATOM_TYPE" in msg
    assert "param_db=context.parameter_database" in msg

    def fail_with_hint(_pose_stack):
        raise KeyError("already mentions param_db=custom")

    term.setup_poses = fail_with_hint
    with pytest.raises(KeyError) as exc_info2:
        sfxn.render_whole_pose_scoring_module(pose)
    assert exc_info2.value.args == ("already mentions param_db=custom",)


def test_ref_only_score_function_autograd_and_cart_min(default_database, torch_device):
    pose = tmol.extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    sf_ref = ScoreFunction(param_db=default_database, device=torch_device)
    sf_ref.set_weight(ScoreType.ref, 1.0)

    wp = sf_ref.render_whole_pose_scoring_module(pose)
    coords = pose.coords.detach().clone().requires_grad_(True)
    score = wp(coords)
    (grad,) = torch.autograd.grad(score.sum(), coords)
    assert grad.shape == coords.shape and grad.dtype == coords.dtype
    torch.testing.assert_close(grad, torch.zeros_like(coords))

    bp = sf_ref.render_block_pair_scoring_module(pose)
    coords_bp = pose.coords.detach().clone().requires_grad_(True)
    (grad_bp,) = torch.autograd.grad(bp(coords_bp).sum(), coords_bp)
    torch.testing.assert_close(grad_bp, torch.zeros_like(coords_bp))

    relaxed = tmol.run_cart_min(pose, sf_ref, optimizer_kwargs={"max_iter": 3})
    torch.testing.assert_close(relaxed.coords, pose.coords)


def test_beta2016_score_function_returns_isolated_clones(ubq_pdb, torch_device):
    sfxn1 = beta2016_score_function(device=torch_device)
    sfxn2 = beta2016_score_function(device=torch_device)
    assert sfxn1 is not sfxn2
    orig_rep = float(sfxn1.get_weight(ScoreType.fa_ljrep))
    assert orig_rep > 0.0
    assert float(sfxn1.get_weight(ScoreType.constraint)) == 0.0

    sfxn1.set_weight(ScoreType.fa_ljrep, 0.0)
    sfxn1.set_weight(ScoreType.constraint, 1.0)

    sfxn3 = beta2016_score_function(device=torch_device)
    assert sfxn3 is not sfxn1
    assert float(sfxn2.get_weight(ScoreType.fa_ljrep)) == pytest.approx(orig_rep)
    assert float(sfxn2.get_weight(ScoreType.constraint)) == 0.0
    assert float(sfxn3.get_weight(ScoreType.fa_ljrep)) == pytest.approx(orig_rep)
    assert float(sfxn3.get_weight(ScoreType.constraint)) == 0.0

    # Calling beta2016_score_function inside inference_mode must still return a
    # normal mutable ScoreFunction usable outside inference_mode.
    with torch.inference_mode():
        sfxn_inf = beta2016_score_function(device=torch_device)
    sfxn_inf.set_weight(ScoreType.fa_ljatr, 2.0)
    assert float(sfxn_inf.get_weight(ScoreType.fa_ljatr)) == pytest.approx(2.0)
    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    coords = pose.coords.detach().clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(
        sfxn_inf.render_whole_pose_scoring_module(pose)(coords).sum(), coords
    )
    assert torch.isfinite(grad).all()

    # Mutating RefEnergyTerm.ref_weights on one clone must not leak to siblings,
    # the default parameter database, or shared render-cache entries.
    sfxn_mut = beta2016_score_function(device=torch_device)
    sfxn_ref = beta2016_score_function(device=torch_device)
    ref_mut = next(t for t in sfxn_mut.all_terms() if isinstance(t, RefEnergyTerm))
    ref_clean = next(t for t in sfxn_ref.all_terms() if isinstance(t, RefEnergyTerm))
    assert ref_mut.ref_weights is not ref_clean.ref_weights
    assert ref_mut.ref_weights is not sfxn_ref.param_db.scoring.ref.weights
    e_base = sfxn_ref.render_whole_pose_scoring_module(pose)(pose.coords)
    orig_met = ref_mut.ref_weights["MET"]
    ref_mut.ref_weights["MET"] = orig_met + 10.0
    assert ref_clean.ref_weights["MET"] == orig_met
    assert sfxn_ref.param_db.scoring.ref.weights["MET"] == orig_met
    e_mut = sfxn_mut.render_whole_pose_scoring_module(pose)(pose.coords)
    torch.testing.assert_close(
        e_mut, e_base + 10.0 * sfxn_mut.get_weight(ScoreType.ref)
    )
    torch.testing.assert_close(
        sfxn_ref.render_whole_pose_scoring_module(pose)(pose.coords),
        e_base,
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        beta2016_score_function(device=torch_device).render_whole_pose_scoring_module(
            pose
        )(pose.coords),
        e_base,
        atol=0.0,
        rtol=0.0,
    )


@pytest.mark.parametrize("first_is_edited", [True, False])
def test_direct_term_options_mutation_isolated_across_render_orders(
    ubq_pdb, default_database, torch_device, first_is_edited
):
    from tmol.score import _memoized_beta2016

    pose = pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=5, optimize_hydrogens=False
    )
    coords = pose.coords * 0.78

    hard_sf = beta2016_score_function(param_db=default_database, device=torch_device)
    soft_sf = beta2016_score_function(param_db=default_database, device=torch_device)
    soft_sf.set_option("soft_rep", True)
    hard_ref = hard_sf.render_whole_pose_scoring_module(pose)(coords)
    soft_ref = soft_sf.render_whole_pose_scoring_module(pose)(coords)
    assert abs(float(soft_ref) - float(hard_ref)) > 1.0

    _memoized_beta2016.cache_clear()
    edited = beta2016_score_function(device=torch_device)
    clean = beta2016_score_function(device=torch_device)
    edited.term_options["soft_rep"] = True
    if first_is_edited:
        e_edited = edited.render_whole_pose_scoring_module(pose)(coords)
        e_clean = clean.render_whole_pose_scoring_module(pose)(coords)
    else:
        e_clean = clean.render_whole_pose_scoring_module(pose)(coords)
        e_edited = edited.render_whole_pose_scoring_module(pose)(coords)
    e_fresh = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)(coords)

    torch.testing.assert_close(e_edited, soft_ref)
    torch.testing.assert_close(e_clean, hard_ref)
    torch.testing.assert_close(e_fresh, hard_ref)

    cloned_soft = edited.clone()
    edited.term_options.clear()
    torch.testing.assert_close(
        edited.render_whole_pose_scoring_module(pose)(coords), hard_ref
    )
    torch.testing.assert_close(
        cloned_soft.render_whole_pose_scoring_module(pose)(coords), soft_ref
    )


def test_rendered_lj_table_mutation_isolated_across_factory_calls(
    ubq_pdb, torch_device
):
    from tmol.score import _memoized_beta2016

    pose = pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=5, optimize_hydrogens=False
    )
    _memoized_beta2016.cache_clear()
    sf_a = beta2016_score_function(device=torch_device)
    sf_b = beta2016_score_function(device=torch_device)
    mod_a = sf_a.render_whole_pose_scoring_module(pose)
    mod_b = sf_b.render_whole_pose_scoring_module(pose)

    lj_idx = sf_a.all_score_types().index(ScoreType.fa_ljatr)
    lj_a = next(t for t in mod_a.term_modules if t.classname == "LJLK")
    lj_b = next(t for t in mod_b.term_modules if t.classname == "LJLK")
    table_idx = next(
        i
        for i, p in enumerate(lj_a.term_parameters)
        if torch.is_tensor(p)
        and p.is_floating_point()
        and p.ndim == 2
        and p.size(0) > 1
    )
    wa, wb = lj_a.term_parameters[table_idx], lj_b.term_parameters[table_idx]
    assert wa.data_ptr() != wb.data_ptr()

    coords64 = pose.coords.double()
    orig64 = mod_b(coords64, False, False)[lj_idx].clone()
    _ = mod_a(coords64, False, False)[lj_idx]
    v_before = wb._version
    with torch.no_grad():
        wa[:, 1].zero_()

    assert wb._version == v_before
    torch.testing.assert_close(
        mod_a(pose.coords, False, False)[lj_idx], torch.zeros_like(orig64.float())
    )
    torch.testing.assert_close(
        mod_a(coords64, False, False)[lj_idx], torch.zeros_like(orig64)
    )
    torch.testing.assert_close(mod_b(coords64, False, False)[lj_idx], orig64)
    torch.testing.assert_close(
        mod_b(pose.coords, False, False)[lj_idx], orig64.float(), atol=1e-4, rtol=1e-4
    )
    fresh = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    torch.testing.assert_close(fresh(coords64, False, False)[lj_idx], orig64)

    # Shared large parameter tables keep isolated requires_grad flags.
    dun_a = next(t for t in mod_a.term_modules if t.classname == "Dunbrack")
    dun_b = next(t for t in mod_b.term_modules if t.classname == "Dunbrack")
    dp_a = next(
        p
        for p in dun_a.term_parameters
        if isinstance(p, torch.nn.Parameter) and p.is_floating_point()
    )
    dp_b = next(
        p
        for p in dun_b.term_parameters
        if isinstance(p, torch.nn.Parameter) and p.is_floating_point()
    )
    dp_a.requires_grad_(True)
    assert not dp_b.requires_grad


def test_score_function_clone_preserves_slotted_and_unhashable_custom_terms(
    ubq_pdb, default_database, torch_device
):
    from tmol.score import HBondEnergyTerm

    class SlottedHBond(HBondEnergyTerm):
        __slots__ = ("scale",)

        def __init__(self, param_db, device, scale=2.0):
            super().__init__(param_db, device=device)
            self.scale = scale

    class ByValueHBond(HBondEnergyTerm):
        __hash__ = None

        def __init__(self, param_db, device, scale=2.0):
            super().__init__(param_db, device=device)
            self.scale = scale

        def __eq__(self, other):
            return type(self) is type(other) and self.scale == other.scale

    pose = pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=5, optimize_hydrogens=False
    )
    for cls in (SlottedHBond, ByValueHBond):

        class CustomScoreFunction(ScoreFunction):
            def _create_term_for_score_type(self, st):
                return cls(self.param_db, device=self.device, scale=2.5)

        sf = CustomScoreFunction(default_database, device=torch_device)
        sf.set_weight(ScoreType.hbond, 1.0)
        cloned = sf.clone()
        cloned_term = cloned.all_terms()[0]
        assert isinstance(cloned_term, cls)
        assert cloned_term.scale == 2.5
        score = cloned.render_whole_pose_scoring_module(pose)(pose.coords)
        assert torch.isfinite(score).all()
