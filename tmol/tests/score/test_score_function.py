from contextlib import contextmanager
import gc
import os
import subprocess
import sys
import threading
import weakref

import attr
import pytest
import torch
from torch.testing import assert_close

import tmol
from tests.scientific.pose import pdb_fragment
from tmol import PoseStackBuilder, ScoreFunction, ScoreType
from tmol._load_ext import _load_bridge
from tmol.pack import PreparedOptHTask
from tmol.score import HBondEnergyTerm, _score_function as sf_mod
from tmol.score._mps_offload import WHOLE_POSE_SCORE_TYPES, OffloadPlan
from tmol.score._standard_terms import LKBallEnergyTerm, _lk_ball_args, _water_inputs
from tmol.score.common._scoring_module import (
    ZeroTermPoseScoringModule,
    _coordinate_independent_score,
)


def _separate_unweighted_scores(scorer, coords):
    return torch.cat([term(coords) for term in scorer.term_modules], dim=0)


def _leaf(coords, *, requires_grad=True):
    return coords.detach().clone().requires_grad_(requires_grad)


def _grad(output, inputs, *args, **kwargs):
    return torch.autograd.grad(output, inputs, *args, **kwargs)[0]


def _sum_grad(output, inputs, **kwargs):
    return _grad(output.sum(), inputs, **kwargs)


def _score_and_grad(fn, coords, *, sum_score=False, clone=True):
    c = _leaf(coords) if clone else coords.detach().requires_grad_(True)
    score = fn(c).sum() if sum_score else fn(c)
    return score, _sum_grad(score, c)


def _assert_raises_cases(fn, cases):
    for exc, msg, bad in cases:
        with pytest.raises(exc, match=msg):
            fn(bad)


def _ubq(ubq_pdb, device, end=None):
    return pdb_fragment(tmol, ubq_pdb, device, end)


def _tensor(values, device="cpu", dtype=None):
    return torch.tensor(values, dtype=dtype, device=device)


def _linspace_like(tensor, start, end):
    return torch.linspace(
        start, end, tensor.numel(), device=tensor.device, dtype=tensor.dtype
    ).reshape_as(tensor)


def _assert_sg_close(actual, expected, *, s_tol=(1e-5, 1e-3), g_tol=(1e-4, 1e-3)):
    assert_close(actual[0], expected[0], rtol=s_tol[0], atol=s_tol[1])
    assert_close(actual[1], expected[1], rtol=g_tol[0], atol=g_tol[1])


def _weighted_from_unweighted(scorer, coords):
    return (scorer.unweighted_scores(coords) * scorer.weights).sum(0)


def _require_openmp():
    if "parallel backend: OpenMP" not in torch.__config__.parallel_info():
        pytest.skip("torch is not using an OpenMP runtime")


def _run_python(code, **kwargs):
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, **kwargs
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@contextmanager
def _restore_threads():
    original = torch.get_num_threads()
    try:
        yield
    finally:
        torch.set_num_threads(original)


def _seq_pose(seq, device="cpu"):
    return tmol.extended_pose_stack_from_sequences(seq, device=device)


def _stack(poses, device):
    return PoseStackBuilder.from_poses(poses, device=device)


def _evolve_pbt(pose, device, block_types=None):
    pbt = pose.packed_block_types
    bts = list(pbt.active_block_types if block_types is None else block_types)
    cloned = tmol.PackedBlockTypes.from_restype_list(
        pbt.chem_db, pbt.restype_set, bts, device=device
    )
    return attr.evolve(pose, packed_block_types=cloned)


def _require_device(device, kind, reason):
    if device.type != kind:
        pytest.skip(reason)


def _score_function(param_db, device, *weights, cls=ScoreFunction):
    sfxn = cls(param_db, device=device)
    for entry in weights:
        st, w = entry if isinstance(entry, tuple) else (entry, 1.0)
        sfxn.set_weight(ScoreType[st] if isinstance(st, str) else st, w)
    return sfxn


def _beta2016(device, param_db=None, *, memoized=True):
    fn = tmol.beta2016_score_function if memoized else tmol.score._non_memoized_beta2016
    return (
        fn(device=device) if param_db is None else fn(device=device, param_db=param_db)
    )


def _render(sfxn, pose, **kw):
    return sfxn.render_whole_pose_scoring_module(pose, **kw)


def _render_beta2016(pose, *, device=None, param_db=None, memoized=True, **kw):
    sf = _beta2016(
        pose.device if device is None else device, param_db, memoized=memoized
    )
    return _render(sf, pose, **kw)


def _score_whole_pose(sfxn, pose, coords=None):
    return _render(sfxn, pose)(pose.coords if coords is None else coords)


def _load_pose(path, device, **kwargs):
    return tmol.pose_stack_from_file(
        path, device=device, optimize_hydrogens=False, **kwargs
    )


def _load_sized(systems_bysize, size, device):
    return _load_pose(
        systems_bysize[size], device, missing_density_distance_threshold=0.0
    )


def _term_by_name(modules, name):
    return next(t for t in modules if t.classname == name)


def _assert_matches_separate_weighted(scorer, coords, *, separate_first=False):
    def sep(c):
        return (_separate_unweighted_scores(scorer, c) * scorer.weights).sum(dim=0)

    fns = (sep, scorer) if separate_first else (scorer, sep)
    c0, c1 = _leaf(coords), _leaf(coords)
    s0, s1 = fns[0](c0), fns[1](c1)
    g0, g1 = _sum_grad(s0, c0), _sum_grad(s1, c1)
    actual, sep_out = (
        ((c1, s1, g1), (s0, g0)) if separate_first else ((c0, s0, g0), (s1, g1))
    )
    _assert_sg_close(actual[1:], sep_out, s_tol=(3e-5, 2e-3), g_tol=(5e-5, 5e-5))
    return actual


class _QuadraticTerm(torch.nn.Module):
    def __init__(self, scale, *, trainable=False, constant=False, record=False):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(scale)) if trainable else scale
        self.constant, self.record, self.calls = constant, record, []

    def forward(self, coords):
        if self.record:
            info = (
                threading.get_ident(),
                torch.is_grad_enabled(),
                torch.is_inference_mode_enabled(),
            )
            self.calls.append(info)
        if self.constant:
            return torch.ones((1, 1), dtype=coords.dtype, device=coords.device)
        return (self.scale * coords.square().sum()).reshape(1, 1)


def _rot_scorer(weights, terms, device="cpu"):
    w = weights if torch.is_tensor(weights) else _tensor(weights, device)
    return sf_mod.RotamerScoringModule(w, terms)


def _bp_scorer(weights, terms, device="cpu"):
    w = weights if torch.is_tensor(weights) else _tensor(weights, device)
    return sf_mod.BlockPairScoringModule(w, terms)


def _quad_scorer(scales, *, extra=(), **kw):
    terms = [_QuadraticTerm(s, **kw) for s in scales] + list(extra)
    return sf_mod.WholePoseScoringModule(torch.ones(len(terms)), terms), terms


class _SparseTerm(torch.nn.Module):
    def __init__(
        self,
        scores=None,
        indices=None,
        *,
        n_poses=1,
        n_rots=3,
        include_n_score_types=False,
        barrier=None,
        **attrs,
    ):
        super().__init__()
        self.scores, self.indices, self.n_poses = scores, indices, n_poses
        self.n_rots, self.barrier = n_rots, barrier
        if include_n_score_types:
            self.n_score_types = scores.shape[0]
        self.__dict__.update(attrs)

    def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.barrier is not None:
            self.barrier.wait()
        vals = coords.reshape(1, 1) if self.scores is None else self.scores * coords
        idx = (
            torch.zeros((3, 1), dtype=torch.int32)
            if self.indices is None
            else self.indices
        )
        return vals, idx


def _consume_packing_pages(scorer, topology_only, *, expected_shape=None):
    n_pages = 0
    pages = scorer._iter_weighted_sparse_entries(
        torch.zeros((1, 3)), retain_shared_dispatch=False, topology_only=topology_only
    )
    for _, indices, values in pages:
        if expected_shape is not None:
            assert indices.shape == expected_shape
        assert values.numel() == (0 if topology_only else 2)
        n_pages += 1
        del indices, values
    return n_pages


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_hbond_and_lk_ball_calls_match_rendered_terms(
    ubq_pdb, default_database, torch_device, dtype
):
    pose = _ubq(ubq_pdb, torch_device, 10)
    score = _score_function(default_database, torch_device, "hbond", "lk_ball")
    score.pre_work_initialization(pose)
    pbt, coords = pose.packed_block_types, pose.coords.to(dtype)
    for term in score.all_terms():
        mod = _render(term, pose)
        common = (coords.reshape(-1, 3), *mod.common_parameters)
        args = (pose, pbt.hbpbt_params)
        if term.class_name() == "LKBall":
            args = (*args, pbt.lk_ball_params)
        call, expected = term.get_pose_score_term_function(), mod(coords)
        for attrs in (args, term.get_score_term_attributes(pose)):
            scores, _ = call(*common, *attrs, False, mod._empty_block_neighbors)
            assert_close(scores, expected)


def test_custom_hbond_pose_call_is_preserved(ubq_pdb, default_database, torch_device):
    class Shifted(HBondEnergyTerm):
        def pose_score_hbond(self, *args):
            scores, grad = super().pose_score_hbond(*args)
            return scores + 7, grad

    pose = _ubq(ubq_pdb, torch_device, 10)
    terms = [
        cls(default_database, device=torch_device) for cls in (HBondEnergyTerm, Shifted)
    ]
    for term in terms:
        term.setup_packed_block_types(pose.packed_block_types)
        term.setup_poses(pose)
    expected, actual = (_render(t, pose)(pose.coords) for t in terms)
    assert_close(actual, expected + 7)


def test_rendered_pair_tables_are_independent(ubq_pdb, default_database, torch_device):
    pose = _ubq(ubq_pdb, torch_device, 10)
    score = _score_function(
        default_database, torch_device, "fa_ljatr", "fa_elec", "hbond", "lk_ball"
    )
    score.pre_work_initialization(pose)
    for term in score.all_terms():
        a, b = _render(term, pose), _render(term, pose)
        for x, y in zip(a.term_parameters, b.term_parameters, strict=True):
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                assert_close(x, y, equal_nan=True)
                assert not x.is_set_to(y)


def test_shared_block_neighbors_preserve_scores_and_gradients(ubq_pdb, torch_device):
    pose = _ubq(ubq_pdb, torch_device)
    scorer = _render_beta2016(pose, device=torch_device)
    legacy = _score_and_grad(
        lambda c: _separate_unweighted_scores(scorer, c), pose.coords
    )
    c = _leaf(pose.coords)
    nbrs = scorer._build_shared_block_neighbors(c)
    assert nbrs is not None and nbrs.dtype == torch.int32 and nbrs.ndim == 1
    assert 0 <= int(nbrs[0]) < nbrs.numel()
    scores = scorer.unweighted_scores(c)
    assert_close((scores, _sum_grad(scores, c)), legacy, atol=1e-5, rtol=1e-5)


def _check_compact_specialization_subsets(
    ubq_pdb, torch_device, term_name, dtype, *, weighted=False
):
    _require_device(torch_device, "cuda", "CUDA compact interaction specialization")
    repeats = 8 if term_name == "LKBall" else 32
    single, short = _ubq(ubq_pdb, torch_device), _ubq(ubq_pdb, torch_device, 10)
    pose = _stack([single, short] * repeats, torch_device)
    scorer = _render_beta2016(pose, device=torch_device, memoized=False)
    coords = pose.coords.to(dtype).detach().requires_grad_(True)
    neighbors = scorer._build_shared_block_neighbors(coords)
    assert neighbors.numel() - 1 >= 32768
    subset = neighbors[1 : int(neighbors[0]) + 1 : 4].flip(0).clone()
    neighbors[0], neighbors[1 : subset.numel() + 1] = subset.numel(), subset
    compact = neighbors[: subset.numel() + 1].clone()
    assert compact.numel() - 1 < 32768
    tol = 1e-10 if dtype == torch.float64 else 1e-5
    if term_name == "fused":
        term = scorer._execution_modules[scorer._fused_ljlk_elec_module_index]
        assert term.n_valid_rots == 32 * (single.max_n_blocks + short.max_n_blocks)
        assert term.n_valid_rots < pose.block_type_ind.numel()
        w = (_tensor([0.7, -0.2, 0.0, 1.3], torch_device, dtype),) if weighted else ()
        grad_modes = (False, True)
    else:
        term = _term_by_name(scorer.term_modules, term_name)
        flag = (
            "_lk_ball_allow_split_backward"
            if term_name == "LKBall"
            else "_hbond_allow_split_pairs"
        )
        assert getattr(pose, flag)
        w, grad_modes = (), (True,)

    for grad in grad_modes:
        coords.requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            exp = term(coords, compact, *w)
            exp_g = _grad(exp, coords, _linspace_like(exp, -1, 2)) if grad else None
            act = term(coords, neighbors, *w)
            act_g = _grad(act, coords, _linspace_like(act, -1, 2)) if grad else None
        assert_close(act, exp, atol=tol, rtol=tol)
        if grad:
            assert_close(act_g, exp_g, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "dtype,weighted",
    [(torch.float32, False), (torch.float32, True), (torch.float64, True)],
)
def test_fused_compact_specialization_preserves_subsets(
    ubq_pdb, torch_device, dtype, weighted
):
    _check_compact_specialization_subsets(
        ubq_pdb, torch_device, "fused", dtype, weighted=weighted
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
    ubq_pdb, dtype, reverse_neighbors, strided_neighbors
):
    device = torch.device("cpu")
    short, longer = _ubq(ubq_pdb, device, 3), _ubq(ubq_pdb, device, 5)
    pose = _stack([short, longer, longer, short], device)
    scorer = _render_beta2016(pose, device=device, memoized=False)
    pair_terms = [
        t
        for t in scorer.term_modules
        if getattr(t, "block_neighbor_cutoff", None) is not None
    ]

    def evaluate(threads):
        torch.set_num_threads(threads)
        coords = pose.coords.to(dtype=dtype).detach().requires_grad_(True)
        nbrs = scorer._build_shared_block_neighbors(coords)
        if reverse_neighbors:
            count = int(nbrs[0])
            nbrs[1 : count + 1] = nbrs[1 : count + 1].flip(0)
        if strided_neighbors:
            storage = nbrs.new_empty(nbrs.numel() * 2)
            storage[::2] = nbrs
            nbrs = storage[::2]
        scores = torch.cat([term(coords, nbrs) for term in pair_terms])
        upstream = torch.tensor([0.5, -2.0, 0.0, 3.0], dtype=dtype).expand_as(scores)
        return scores, _grad(scores, coords, upstream)

    with _restore_threads():
        serial, parallel = evaluate(1), evaluate(4)
    assert_close(parallel, serial, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("term_name", ["LKBall", "HBond"])
def test_compact_specialization_preserves_subsets(
    ubq_pdb, torch_device, dtype, term_name
):
    _check_compact_specialization_subsets(ubq_pdb, torch_device, term_name, dtype)


def test_shared_block_neighbors_follow_active_terms(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    sfxn = _score_function(default_database, torch_device, "fa_ljatr")
    for elec_weight, expected_count, expect_fused in (
        (None, 1, False),
        (1.0, 2, True),
        (0.0, 1, False),
    ):
        if elec_weight is not None:
            sfxn.set_weight(ScoreType.fa_elec, elec_weight)
        scorer = _render(sfxn, pose)
        assert len(scorer._shared_neighbor_term_indices) == expected_count
        nbrs = scorer._build_shared_block_neighbors(pose.coords)
        if expect_fused:
            assert (
                nbrs is not None
                and scorer._execution_modules[0].classname == "LJLK+Elec"
            )
        else:
            assert nbrs is None
            assert all(t.classname != "LJLK+Elec" for t in scorer._execution_modules)


def test_fused_pair_respects_hooks_added_after_rendering(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    pose = _ubq(ubq_pdb, torch_device, 4)
    sf = _score_function(
        default_database, torch_device, ("fa_ljatr", 0.5), ("fa_elec", 0.75)
    )
    scorer = _render(sf, pose)
    coords = pose.coords.detach().requires_grad_()
    before, tol = scorer(coords), dict(atol=2e-5, rtol=2e-5)

    def shift(module, inputs, output):
        return output + 7 + inputs[0][:, 0, 0]

    for term, weight in zip(scorer.term_modules, (0.5, 0.75), strict=True):
        with term.register_forward_hook(shift):
            with pytest.raises(ValueError, match="hooks"):
                scorer._graph_capturable_module(coords)
            expected = before + weight * (7 + coords[:, 0, 0])
            actual, lanes = scorer(coords), scorer(coords, sum_terms=False)
            assert_close(actual, expected, **tol)
            assert_close(lanes.sum(0), expected, **tol)
            grad = _sum_grad(actual - expected, coords, retain_graph=True)
            assert_close(grad, torch.zeros_like(grad), atol=3e-5, rtol=0)
    assert_close(scorer(coords), before)


def test_custom_kernel_keeps_its_gradient_and_stays_on_host(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    class Custom(tmol.score.ElecEnergyTerm):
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
    pose = _ubq(ubq_pdb, torch_device, 4)
    coords = pose.coords.double().requires_grad_()
    weights = (("fa_ljatr", 0.5), ("fa_elec", 0.75))
    original = _score_function(default_database, torch_device, *weights)
    custom = _score_function(default_database, torch_device, *weights, cls=CustomScore)
    assert OffloadPlan.for_terms(
        custom.all_terms(), WHOLE_POSE_SCORE_TYPES
    ).host_indices == (1,)
    expected = _score_whole_pose(original, pose, coords) + 0.75 * (7 + coords[:, 0, 0])
    actual = _score_whole_pose(custom, pose, coords)
    assert_close(actual, expected)
    diff = _sum_grad(actual - expected, coords)
    assert_close(diff, torch.zeros_like(diff))


def test_fused_ljlk_elec_preserves_term_lanes_weights_and_gradients(
    ubq_pdb, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    fused = _render_beta2016(pose, device=torch_device)
    assert [t.classname for t in fused.term_modules][:2] == ["LJLK", "Elec"]
    assert fused._execution_modules[0].classname == "LJLK+Elec"
    tol = dict(atol=2e-5, rtol=2e-5)
    sep_coords, fused_coords = _leaf(pose.coords), _leaf(pose.coords)
    sep_lanes = _separate_unweighted_scores(fused, sep_coords)
    lanes = fused(fused_coords, sum_terms=False, apply_weights=False)
    assert_close(lanes, sep_lanes, **tol)
    sep_grad = _sum_grad(sep_lanes, sep_coords)
    grad = _sum_grad(lanes, fused_coords)
    assert_close(grad, sep_grad, atol=3e-5, rtol=3e-5)
    with torch.no_grad():
        for name, val in {
            "fa_ljatr": 0.25,
            "fa_ljrep": -0.5,
            "fa_lk": 1.25,
            "fa_elec": 0.0,
        }.items():
            fused.weights[ScoreType[name].value] = val
    w_lanes = fused(pose.coords, sum_terms=False, apply_weights=True)
    assert_close(w_lanes, lanes.detach() * fused.weights, **tol)
    assert_close(fused(pose.coords), w_lanes.sum(dim=0), **tol)
    fused.weights.requires_grad_(True)
    fused(pose.coords.detach()).sum().backward()
    assert fused.weights.grad is not None and torch.isfinite(fused.weights.grad).all()
    assert torch.count_nonzero(fused.weights.grad[:4]) != 0
    captured = fused._graph_capturable_module(pose.coords)
    assert_close(
        _sum_grad(captured(pose.coords), fused.weights), fused.weights.grad, **tol
    )


def test_cpu_fused_shard_planner_preserves_fallbacks(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    _require_device(torch_device, "cpu", "CPU execution-planner check")
    pose = _ubq(ubq_pdb, torch_device, 4)
    not_darwin = sf_mod.sys.platform != "darwin"

    def render(p, threads):
        monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
        return _render_beta2016(p, device=torch_device, param_db=default_database)

    rendered = {}
    for threads, shards, exp_ng in ((4, 2, True), (16, 8, False), (2, 2, None)):
        mod = render(pose, threads)
        assert mod._execution_modules[0].classname == "LJLK+Elec"
        assert mod._cpu_pair_shards == shards
        if exp_ng is not None:
            can_fuse = mod._can_use_weighted_fused_default
            assert can_fuse(pose.coords.detach()) is exp_ng
            assert can_fuse(pose.coords.detach().requires_grad_(True)) == not_darwin
        rendered[threads] = mod

    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    fused = rendered[4]
    fc, fs, fg = _assert_matches_separate_weighted(
        fused, pose.coords, separate_first=True
    )
    rep = fused(fc)
    assert_close((rep, _sum_grad(rep, fc)), (fs, fg), atol=0, rtol=0)

    batch = _stack([pose, pose], torch_device)
    batched = render(batch, 4)
    assert batched._execution_modules[0].classname == "LJLK+Elec"
    _assert_matches_separate_weighted(batched, batch.coords)


def test_cpu_sharding_covers_every_pair_list_term(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    _require_device(torch_device, "cpu", "CPU execution-planner check")
    pose = _ubq(ubq_pdb, torch_device)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    scorer = _render_beta2016(pose, device=torch_device, param_db=default_database)
    sharded = {
        scorer._execution_modules[i].classname for i in scorer._cpu_sharded_term_indices
    }
    unsharded = sf_mod._UNSHARDED_PAIR_TERMS
    assert {"LJLK+Elec", "HBond", "LKBall"} - unsharded <= sharded
    assert not sharded & unsharded
    _assert_matches_separate_weighted(scorer, pose.coords)


def test_cpu_score_workers_share_the_thread_budget():
    _require_openmp()
    assert sf_mod._openmp_runtime() is not None
    with _restore_threads():
        torch.set_num_threads(4)
        executor = sf_mod._cpu_score_term_executor(2)
        worker_threads = set(executor.map(lambda _: torch.get_num_threads(), range(8)))
        expected = 2 if sf_mod._CAP_CPU_SCORE_WORKER_THREADS else 4
        assert worker_threads == {expected} and torch.get_num_threads() == 4


_BOUND_WORKER_AFFINITY_SCRIPT = """import os
cpus = os.sched_getaffinity(0)
import torch, tmol.score._score_function as sf
assert os.sched_getaffinity(0) < cpus, "OpenMP binding did not pin the main thread"
torch.set_num_threads(4)
x = torch.randn(1_000_000)
def run_openmp_region(_):
    (x * 2).sum()
    return torch.get_num_threads(), os.sched_getaffinity(0)
for share_threads in (True, False):
    workers = list(sf._cpu_score_term_executor(2, share_threads=share_threads).map(run_openmp_region, range(8)))
    assert all(worker == (1, cpus) for worker in workers), (share_threads, workers)
"""


def test_cpu_score_workers_escape_openmp_binding():
    if not hasattr(os, "sched_setaffinity"):
        pytest.skip("thread affinity is not settable on this platform")
    _require_openmp()
    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("binding is only observable with two or more CPUs")
    env = dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="cores")
    env.pop("OMP_NUM_THREADS", None)
    _run_python(_BOUND_WORKER_AFFINITY_SCRIPT, env=env)


def test_weighted_fused_score_adaptive_dispatch():
    assert sf_mod._use_weighted_fused_score(torch.zeros((1, 10, 3)))


def test_weighted_fused_score_cuda_adaptive_dispatch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    dev = torch.device("cuda")
    for shape, needs_grad, expected in (
        ((1, 14_999, 3), None, False),
        ((1, 15_000, 3), None, True),
        ((32, 1_999, 3), None, False),
        ((32, 2_000, 3), None, True),
        ((29, 730, 3), True, False),
        ((30, 730, 3), True, True),
    ):
        kw = {} if needs_grad is None else {"needs_gradient": needs_grad}
        assert (
            sf_mod._use_weighted_fused_score(torch.zeros(shape, device=dev), **kw)
            is expected
        )


@pytest.mark.parametrize(
    "shape, message",
    [((1, 65_536), "at most 65,535 blocks"), ((2, 46_341), "exceeds int32 capacity")],
)
def test_compact_block_neighbor_capacity_checks(shape, message):
    ef = torch.empty((0, 3), dtype=torch.float32)
    ei = torch.empty((0,), dtype=torch.int32)
    args = [
        ei,
        torch.empty(shape, dtype=torch.int32),
        *([ei] * 4),
        torch.empty((0, 0), dtype=torch.int32),
    ]
    with pytest.raises(RuntimeError, match=message):
        _load_bridge().build_compact_block_neighbors(ef, args, 6.0)


def test_large_cpu_spatial_neighbor_build_is_deterministic(
    systems_bysize, default_database, torch_device
):
    _require_device(torch_device, "cpu", "CPU compact-list determinism check")
    pose = _load_sized(systems_bysize, 300, torch_device)
    scorer = _render_beta2016(pose, device=torch_device, param_db=default_database)
    with _restore_threads():
        torch.set_num_threads(1)
        serial = scorer._build_shared_block_neighbors(pose.coords)
        torch.set_num_threads(4)
        p1 = scorer._build_shared_block_neighbors(pose.coords)
        p2 = scorer._build_shared_block_neighbors(pose.coords)
    assert serial is not None and serial.numel() == int(serial[0]) + 1
    assert torch.equal(p1, serial) and torch.equal(p2, serial)
    expected = _separate_unweighted_scores(scorer, pose.coords)
    assert_close(scorer.unweighted_scores(pose.coords), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("inference_indices", [False, True])
def test_block_pair_gradients_after_inference_setup(
    default_database, torch_device, inference_indices
):
    pose, other = (_seq_pose(s, torch_device) for s in ("LSVA", "ISVA"))
    render = _score_function(
        default_database, torch_device, "fa_elec"
    ).render_block_pair_scoring_module
    with torch.inference_mode():
        source = pose.clone() if inference_indices else pose.replace()
        scorer = render(source)
        scorer(pose.coords)
        if inference_indices:
            source.block_type_ind.copy_(other.block_type_ind)
    assert_close(
        _score_and_grad(scorer, pose.coords, clone=False),
        _score_and_grad(render(pose), pose.coords, clone=False),
    )


@pytest.mark.parametrize("evaluate", [torch.no_grad, torch.inference_mode])
def test_weight_updates_after_inference(default_database, torch_device, evaluate):
    with evaluate():
        score = _score_function(default_database, torch_device, "fa_ljatr")
        score.weights_tensor()
    weight = torch.tensor(2.0, device=torch_device, requires_grad=True)
    score.set_weight(ScoreType.fa_ljrep, weight)
    with evaluate():
        assert not score.weights_tensor().requires_grad
    for _ in range(2):
        weights = score.weights_tensor()
        assert weights.tolist() == [1.0, 2.0, 0.0]
        assert _sum_grad(weights, weight).item() == 1.0
    score.set_weight(ScoreType.fa_ljrep, 3.0)
    assert not score.weights_tensor().requires_grad
    assert score.weights_tensor().tolist() == [1.0, 3.0, 0.0]


@pytest.mark.parametrize("apply_weights", [True, False])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_block_pair_score_interactions_matches_full_matrix(
    ubq_pdb, default_database, torch_device, apply_weights, requires_grad
):
    pose = _ubq(ubq_pdb, torch_device, 6)
    scorer = _beta2016(torch_device, default_database).render_block_pair_scoring_module(
        pose
    )
    pairs = _tensor([[0, 1], [1, 3], [2, 5]], torch_device, torch.int64)
    kw, tol = dict(sum_terms=False, apply_weights=apply_weights), dict(
        atol=1e-5, rtol=1e-5
    )

    coords_ref = _leaf(pose.coords, requires_grad=requires_grad)
    coords_sub = _leaf(pose.coords, requires_grad=requires_grad)
    expected = scorer(coords_ref, **kw)[..., pairs[:, 0], pairs[:, 1]].sum(dim=2)
    actual = scorer.score_interactions(coords_sub, pairs, **kw)
    assert_close(actual, expected, **tol)
    owners = (t for t in scorer.term_modules for _ in range(t.n_score_types))
    lanes = [
        i for i, o in enumerate(owners) if not isinstance(o, ZeroTermPoseScoringModule)
    ]
    scorer._interaction_lanes = torch.tensor(lanes, device=torch_device)
    coords_fast = _leaf(pose.coords, requires_grad=requires_grad)
    fast = scorer.score_interactions(coords_fast, pairs, **kw)
    assert_close(fast, expected, **tol)
    if requires_grad:
        g_ref = _sum_grad(expected, coords_ref)
        g_sub = _sum_grad(actual, coords_sub)
        g_fast = _sum_grad(fast, coords_fast)
        assert_close(g_sub, g_ref, **tol)
        assert_close(g_fast, g_ref, **tol)
    summed = scorer.score_interactions(
        pose.coords, pairs, sum_terms=True, apply_weights=apply_weights
    )
    assert_close(summed, expected.sum(dim=0), **tol)
    z3 = torch.zeros((3,), dtype=torch.int64, device=torch_device)
    _assert_raises_cases(
        lambda bad: scorer.score_interactions(pose.coords, bad),
        ((ValueError, "shape", z3), (TypeError, "integer dtype", pairs.float())),
    )


def test_score_function_resolves_unindexed_cuda(default_database, torch_device):
    _require_device(torch_device, "cuda", "Requires CUDA")
    sfxn = ScoreFunction(default_database, device=torch.device("cuda"))
    assert sfxn.device == torch_device and sfxn._weights.device == torch_device


@pytest.mark.parametrize("device_index", [0, 1])
def test_cuda_term_gradients_accept_strided_lane_weights(ubq_pdb, device_index):
    if torch.cuda.device_count() <= device_index:
        pytest.skip("Requested CUDA device is unavailable")
    orig_dev, dev = torch.cuda.current_device(), torch.device("cuda", device_index)
    with torch.cuda.device(dev):
        one = _ubq(ubq_pdb, dev, 4)
        pose = _stack([one, one], dev)
        scorer = _render_beta2016(pose, device=dev, memoized=False)
        s0, s1 = torch.cuda.default_stream(dev), torch.cuda.Stream(device=dev)
        s1.wait_stream(s0)
        tested = set()
        for term in scorer.term_modules:
            ref_c = _leaf(pose.coords)
            ref_s = term(ref_c)
            if not ref_s.requires_grad:
                continue
            vals = _linspace_like(ref_s, -1, 1)
            expected = _grad(ref_s, ref_c, vals, allow_unused=True)
            if expected is None:
                continue
            for stride, stream in ((1, s0), (2, s1), (3, s1)):
                with torch.cuda.stream(stream):
                    c = _leaf(pose.coords)
                    backing = vals.new_empty(vals.numel() * stride)
                    backing[::stride] = vals.flatten()
                    actual = _grad(
                        term(c), c, backing[::stride].view_as(ref_s), allow_unused=True
                    )
                stream.synchronize()
                assert actual is not None
                assert_close(actual, expected, rtol=5e-5, atol=5e-5)
            tested.add(ref_s.shape[0])
        assert tested == {1, 2, 3, 4, 5}
    assert torch.cuda.current_device() == orig_dev


def test_packed_block_setup_is_reused_and_cross_score_function_safe(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    sfxn = _score_function(default_database, torch_device, "ref")
    term = sfxn.all_terms()[0]
    original, set_up = term.setup_block_type, set()

    def recorded(block_type):
        set_up.add(id(block_type))
        return original(block_type)

    monkeypatch.setattr(term, "setup_block_type", recorded)
    all_bts = {id(bt) for bt in pose.packed_block_types.active_block_types}
    sfxn.pre_work_initialization(pose)
    assert set_up == all_bts
    set_up.clear()
    sfxn.pre_work_initialization(pose)
    assert set_up == set()
    _score_function(default_database, torch_device, "ref").pre_work_initialization(pose)
    sfxn.pre_work_initialization(pose)
    assert set_up == all_bts


def test_packed_block_setup_reuses_annotations_for_identical_types(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    poses = [_evolve_pbt(pose, torch_device) for _ in range(2)]
    pbts = [p.packed_block_types for p in poses]
    pbts[0].unrelated_annotation = object()
    sf = _score_function(default_database, torch_device, "ref")
    sf.pre_work_initialization(poses[0])
    first_weights = pbts[0].ref_weights
    sf.pre_work_initialization(poses[1])
    assert pbts[1].ref_weights is first_weights
    assert pbts[1]._ref_annotation is pbts[0]._ref_annotation
    assert not hasattr(pbts[1], "unrelated_annotation")
    rev = _evolve_pbt(
        pose, torch_device, reversed(pose.packed_block_types.active_block_types)
    )
    sf.pre_work_initialization(rev)
    assert rev.packed_block_types.ref_weights is not first_weights


def test_packed_block_annotation_reuse_survives_option_changes(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    sf = _score_function(default_database, torch_device, "ref")
    p1 = _evolve_pbt(pose, torch_device)
    sf.pre_work_initialization(p1)
    override = dict(default_database.scoring.ref.weights)
    override[pose.packed_block_types.active_block_types[0].base_name] = 123.0
    sf.set_option("ref_weights", override)
    sf.pre_work_initialization(p1)
    overridden = p1.packed_block_types.ref_weights
    p2 = _evolve_pbt(pose, torch_device)
    sf.pre_work_initialization(p2)
    assert p2.packed_block_types.ref_weights is overridden


def test_no_grad_scoring_detaches_coordinates():
    class RecordingTerm(torch.nn.Module):
        def forward(self, coords):
            self.input_requires_grad = coords.requires_grad
            return coords.sum().reshape(1, 1)

    term = RecordingTerm()
    scorer = sf_mod.WholePoseScoringModule(torch.ones(1), [term])
    coords = torch.ones(1, requires_grad=True)
    scorer(coords)
    assert term.input_requires_grad
    with torch.no_grad():
        scorer(coords)
    assert not term.input_requires_grad


def test_coordinate_independent_score_preserves_its_own_gradient():
    coords = torch.ones(3, requires_grad=True)
    score = torch.ones(2, requires_grad=True)
    cg, sg = torch.autograd.grad(
        _coordinate_independent_score(coords, score).sum(),
        (coords, score),
        allow_unused=True,
    )
    assert cg is None
    assert_close(sg, torch.ones_like(score))


def test_cpu_whole_pose_terms_run_concurrently_and_preserve_modes(monkeypatch):
    monkeypatch.setattr(sf_mod, "_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS", 0)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    scorer, terms = _quad_scorer(
        (1.0, 2.0, 3.0, 4.0),
        extra=(_QuadraticTerm(0.0, constant=True, record=True),),
        record=True,
    )
    coords = torch.arange(3.0, requires_grad=True)
    score = scorer(coords)
    score.backward(retain_graph=True)
    assert_close(score, torch.tensor([51.0]))
    assert_close(coords.grad, 20 * coords.detach())
    coords.grad = None
    score.backward()
    assert_close(coords.grad, 20 * coords.detach())

    def check_calls(pred):
        assert all(pred(c) for t in terms for c in t.calls)
        for t in terms:
            t.calls.clear()

    main_tid = threading.get_ident()
    check_calls(lambda c: c[0] != main_tid and c[1:] == (True, False))
    with torch.inference_mode():
        scorer(coords)
    check_calls(lambda c: c[1:] == (False, True))
    scorer._cpu_term_workers = 0
    scorer(coords)
    check_calls(lambda c: c[0] == main_tid)


def test_cpu_whole_pose_preserves_trainable_term_gradients(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    scorer, terms = _quad_scorer((2.0, 3.0), trainable=True)
    coords = torch.arange(3.0, requires_grad=True)
    scorer(coords).backward()
    assert_close(coords.grad, 10 * coords.detach())
    for term in terms:
        assert_close(term.scale.grad, coords.detach().square().sum())


def test_trainable_reference_after_double_precision_inference(monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    pose = _seq_pose("LSVA")
    scorer = _render_beta2016(pose)
    coords = pose.coords.double().requires_grad_()
    with torch.inference_mode():
        initial = scorer(coords)
    param = (
        _term_by_name(scorer.term_modules, "Ref").term_parameters[1].requires_grad_()
    )
    assert_close(_sum_grad(scorer(coords), param), torch.ones_like(param))
    with torch.no_grad():
        param.add_(2)
        assert_close(scorer(coords), initial + 2)
    param.requires_grad_(False)
    assert_close(scorer(coords), initial + 2)


def test_native_plan_detects_edits_to_strided_coords(monkeypatch, default_database):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    pose = _seq_pose("LSVA")
    scorer = _render(_score_function(default_database, pose.device, "hbond"), pose)
    x = pose.coords.transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()
    assert not x.is_contiguous()
    total = scorer(x).sum()
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace"):
        total.backward()


@pytest.mark.parametrize(
    "end,mode", [(10, "full"), (76, "full"), (76, "frozen"), (76, "bonded")]
)
def test_cpu_plan_shards_preserve_scores_and_gradients(
    ubq_pdb, default_database, monkeypatch, end, mode
):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    dev = torch.device("cpu")
    pose = _load_pose(ubq_pdb, dev, residue_end=end)
    movable = None
    if mode == "bonded":
        score = _score_function(
            default_database, dev, "cart_lengths", "dunbrack_rot", "rama"
        )
    else:
        score = _beta2016(dev, default_database)
        if mode == "frozen":
            movable = torch.zeros_like(pose.block_type_ind, dtype=torch.bool)
    scorer = _render(score, pose, movable_blocks=movable)

    def evaluate():
        return scorer(pose.coords), *scorer.value_and_grad(pose.coords)

    with _restore_threads():
        torch.set_num_threads(1)
        serial = evaluate()
        torch.set_num_threads(4)
        parallel = evaluate()
        assert_close(evaluate(), parallel, atol=0, rtol=0)
    assert_close(parallel, serial, atol=3e-5, rtol=3e-5)


def test_cpu_parallel_whole_pose_gradient_matches_serial_order(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    _require_device(torch_device, "cpu", "CPU term-parallel scoring test")
    monkeypatch.setattr(sf_mod, "_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS", 0)
    pose = _ubq(ubq_pdb, torch_device, 10)
    scorer = _render_beta2016(pose, device=torch_device, param_db=default_database)
    parallel = _score_and_grad(scorer, pose.coords)
    scorer._cpu_term_workers = 0
    assert_close(parallel, _score_and_grad(scorer, pose.coords), atol=5e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "backward_threshold", [0, 10_000], ids=["parallel", "single-call"]
)
def test_cpu_parallel_whole_pose_supports_second_coordinate_derivatives(
    monkeypatch, backward_threshold
):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(
        sf_mod, "_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS", backward_threshold
    )
    scorer, _ = _quad_scorer((1.0, 2.0, 3.0, 4.0))
    coords = torch.arange(3.0, requires_grad=True)
    gradient = _sum_grad(scorer(coords), coords, create_graph=True)
    assert_close(gradient, 20 * coords.detach())
    assert_close(_sum_grad(gradient, coords), torch.full_like(coords, 20))


def test_rotamer_scores_call_hooked_terms():
    kw = dict(n_rots=1, n_score_types=1, packing_score_iterator=None)
    term = _SparseTerm(**kw)
    scorer = _rot_scorer([1.0, 2.0], [_SparseTerm(**kw), term])
    coords = torch.tensor([3.0], requires_grad=True)
    with term.register_forward_hook(lambda m, args, out: (2 * out[0], out[1])):
        score = scorer(coords).to_dense().sum()
        assert score.item() == 15 and _grad(score, coords).item() == 5
        with torch.no_grad():
            assert scorer.forward_sparse_entries(coords)[1].sum() == 15
            pages = scorer._iter_weighted_sparse_entries(
                coords, retain_shared_dispatch=False
            )
            assert sum(v.sum() for _, _, v in pages) == 15
    assert scorer(coords).to_dense().sum() == 9


def test_rotamer_scorer_combines_identical_sparse_layouts(torch_device, monkeypatch):
    monkeypatch.setattr(sf_mod, "_CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES", 0)
    dev = torch_device
    shared = _tensor([[0, 0], [0, 1], [1, 0]], dev, torch.int32)
    distinct = _tensor([[0, 0], [0, 2], [2, 1]], dev, torch.int32)
    terms = [
        _SparseTerm(_tensor(v, dev), idx)
        for v, idx in (
            ([[1.0, 2.0]], shared),
            ([[3.0, 4.0]], shared.clone()),
            ([[5.0, 6.0]], distinct),
        )
    ]
    scorer = _rot_scorer([1.0, 2.0, 4.0], terms, dev)
    coords = torch.ones((), device=dev, requires_grad=True)
    scores = scorer(coords)
    dense = scores.to_dense()
    assert scores._nnz() == 4
    assert_close(
        dense, _tensor([[[0.0, 7.0, 20.0], [10.0, 0.0, 0.0], [0.0, 24.0, 0.0]]], dev)
    )
    dense.sum().backward()
    assert_close(coords.grad, _tensor(61.0, dev))


def test_rotamer_weighted_reduction_preserves_layout_values_and_gradients(
    torch_device, monkeypatch
):
    monkeypatch.setattr(sf_mod, "_CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES", 0)
    dev = torch_device
    shared = _tensor([[0, 0, 0], [0, 0, 1], [0, 1, 2]], dev, torch.int32)
    distinct = _tensor([[0, 0], [1, 2], [0, 1]], dev, torch.int32)
    lanes = [
        _tensor(v, dev)
        for v in (
            [[1.0, 2.0, 3.0], [4.0, -1.0, 2.0], [0.5, 1.5, -2.0]],
            [[7.0, 8.0, 9.0], [-3.0, 2.0, 1.0]],
            [[2.0, 5.0], [4.0, -6.0]],
        )
    ]
    w = _tensor([0.0, 2.0, -1.0, 0.0, 4.0, -3.0, 0.5], dev)
    terms = [
        _SparseTerm(lane, idx, include_n_score_types=True)
        for lane, idx in zip(lanes, (shared, shared.clone(), distinct))
    ]
    scorer = _rot_scorer(w, terms)
    scorer.weights.requires_grad_(True)
    coords = torch.tensor(1.25, device=dev, requires_grad=True)
    indices, values = scorer.forward_sparse_entries(coords)
    rw, rc = _leaf(w), _leaf(coords)
    ref_v = torch.cat(
        (
            (rw[:3, None] * lanes[0] * rc).sum(0)
            + (rw[3:5, None] * lanes[1] * rc).sum(0),
            (rw[5:, None] * lanes[2] * rc).sum(0),
        )
    )
    up = _linspace_like(values, 0.25, 1.25)
    ag = torch.autograd.grad((values * up).sum(), (coords, scorer.weights))
    rg = torch.autograd.grad((ref_v * up).sum(), (rc, rw))
    assert torch.equal(indices, torch.cat((shared, distinct), dim=1))
    assert_close((values, ag[0], ag[1].reshape(-1)), (ref_v, *rg))


def test_weighted_score_sum_has_output_sized_cuda_peak_growth(torch_device):
    _require_device(torch_device, "cuda", "CUDA allocation accounting test")
    weights = torch.tensor([0.0, 2.0, -1.0, 0.5], device=torch_device)
    ms = []
    for n in (1024 * 1024, 4 * 1024 * 1024):
        scores = torch.ones((4, n), device=torch_device)
        sf_mod._weighted_score_sum(weights, scores)
        torch.cuda.synchronize(torch_device)
        torch.cuda.reset_peak_memory_stats(torch_device)
        base = torch.cuda.memory_allocated(torch_device)
        res = sf_mod._weighted_score_sum(weights, scores)
        torch.cuda.synchronize(torch_device)
        ms.append((torch.cuda.max_memory_allocated(torch_device) - base, res.nbytes))
        assert_close(res, torch.full_like(res, 1.5))
        del res, scores
    assert (ms[1][0] - ms[0][0]) <= (ms[1][1] - ms[0][1]) + 8 * 1024 * 1024


def test_rotamer_scorer_raw_entries_keep_int32_and_uncoalesced_duplicates():
    def make_term(pairs, vals):
        idx = torch.tensor([[0] * len(pairs), *zip(*pairs)], dtype=torch.int32)
        return _SparseTerm(torch.tensor([vals]), idx, n_rots=2)

    terms = [make_term([(0, 0), (0, 1)], [4.0, 5.0]), make_term([(0, 1)], [7.0])]
    scorer = _rot_scorer([2.0, 3.0], terms)
    indices, values = scorer.forward_sparse_entries(torch.ones(()))
    assert indices.dtype == torch.int32 and indices.shape == (3, 3)
    assert torch.equal(indices[:, 1], indices[:, 2])
    assert_close(values, torch.tensor([8.0, 10.0, 21.0]))


def test_cpu_rotamer_scorer_coalesces_subset_layouts(monkeypatch):
    monkeypatch.setattr(sf_mod, "_CPU_ROTAMER_SORTED_LAYOUT_MIN_NNZ", 0)
    complete = torch.tensor([[0, 0, 0], [2, 0, 1], [2, 0, 1]], dtype=torch.int32)
    terms = [
        _SparseTerm(torch.tensor([[1.0, 2.0, 3.0]]), complete),
        _SparseTerm(torch.tensor([[4.0, 5.0]]), complete[:, [0, 2]]),
    ]
    scorer = _rot_scorer([1.0, 2.0], terms)
    coords = torch.ones((), requires_grad=True)
    scores = scorer(coords)
    assert scores.is_coalesced()
    assert_close(
        scores.to_dense(),
        torch.tensor([[[2.0, 0.0, 0.0], [0.0, 13.0, 0.0], [0.0, 0.0, 9.0]]]),
    )
    scores.values().sum().backward()
    assert_close(coords.grad, torch.tensor(24.0))


def test_rotamer_scorer_reuses_only_exact_cutoff_dispatch_on_cpu(monkeypatch):
    monkeypatch.setattr(sf_mod, "_cpu_score_term_worker_count", lambda *_: 1)
    indices = torch.tensor([[0], [0], [0]], dtype=torch.int32)
    producer = _SparseTerm(
        indices=indices,
        n_rots=1,
        block_neighbor_cutoff=6.0,
        rotamer_dispatch_key="sphere_overlap",
    )

    class Consumer(torch.nn.Module):
        n_poses = n_rots = 1
        accepts_shared_dispatch, rotamer_dispatch_key, received = (
            True,
            "sphere_overlap",
            None,
        )

        def __init__(self, cutoff):
            super().__init__()
            self.block_neighbor_cutoff = cutoff

        def forward(self, coords, shared_dispatch=None):
            self.received = shared_dispatch
            return coords.reshape(1, 1), (
                indices.clone() if shared_dispatch is None else shared_dispatch
            )

    matching, changed = Consumer(6.0), Consumer(6.5)
    scorer = _rot_scorer(torch.ones(3), [producer, matching, changed])
    scores = scorer(torch.ones(()))
    assert matching.received is indices and changed.received is None
    assert_close(scores.to_dense(), torch.tensor([[[3.0]]]))


def test_rotamer_superset_dispatch_policy():
    compatible = sf_mod._rotamer_dispatch_cutoff_compatible
    assert compatible("cpu", 6.0, 6.0) and not compatible("cpu", 6.0, 5.5)
    assert compatible("cuda", 6.0, 5.5) and not compatible("cuda", 5.5, 6.0)


def test_cpu_rotamer_terms_run_concurrently(monkeypatch):
    barrier = threading.Barrier(2, timeout=2)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    terms = [_SparseTerm(n_rots=1, barrier=barrier) for _ in range(2)]
    scorer = _rot_scorer(torch.ones(2), terms)
    assert_close(scorer(torch.ones(())).to_dense(), torch.tensor([[[2.0]]]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nonbonded_nonfinite_coords_and_waters_preserve_parity(
    ubq_pdb, default_database, torch_device, dtype
):
    op = _load_bridge()
    groups = (
        ("ljlk_elec", ("fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec")),
        ("lk_ball", ("lk_ball", "lk_ball_iso", "lk_bridge", "lk_bridge_uncpl")),
    )

    def _setup(dev, score_types):
        pose = _load_pose(ubq_pdb, dev, residue_end=6)
        sf = _score_function(default_database, dev, *score_types)
        return _render(sf, pose), pose.coords.detach().clone().to(dtype)

    def eval_whole_pose(dev, score_types, mode):
        scorer, coords = _setup(dev, score_types)
        coords[0, 4 if mode == "nan" else [4, 24], 0] = float(
            "nan" if mode == "nan" else "inf"
        )
        e, g = scorer.value_and_grad(coords, use_graph=False)
        return e.detach().cpu(), g.detach().cpu()

    def _mask_eq(a, b, *, finite=True, nan=True):
        assert (not finite or torch.equal(a.isfinite(), b.isfinite())) and (
            not nan or torch.equal(a.isnan(), b.isnan())
        )

    for name, score_types in groups:
        for mode in ("nan", "same_sign_inf"):
            energy, grad = eval_whole_pose(torch_device, score_types, mode)
            ref_e, ref_g = eval_whole_pose(torch.device("cpu"), score_types, mode)
            assert (mode != "nan" and name != "ljlk_elec") or bool(energy.isnan().any())
            assert bool((~grad.isfinite()).any())
            _mask_eq(energy, ref_e, finite=False)
            _mask_eq(grad, ref_g)

    def eval_lk_ball_direct(dev, mode):
        scorer, coords = _setup(dev, groups[1][1])
        term = scorer.term_modules[0]
        base = (coords.reshape(-1, 3), *term.common_parameters)
        params = [
            p.to(dtype) if isinstance(p, torch.Tensor) and p.is_floating_point() else p
            for p in term.term_parameters
        ]
        with torch.no_grad():
            waters = op.water_gen(
                base[0], _water_inputs(base, params, params[29])
            ).clone()
        if mode == "inf_water":
            has_w0 = waters[:, 0, 0].isfinite()
            waters[has_w0, 2, :], waters[has_w0, 2, 0] = 0.0, float("inf")
        else:
            coords[0, [0, 6], 0] = float("inf")
        coords.requires_grad_(True)
        waters.requires_grad_(True)
        args = _lk_ball_args(
            (coords.reshape(-1, 3), *term.common_parameters), params, False
        )
        lk, _ = LKBallEnergyTerm._score_ops.pose(
            *args,
            term._empty_block_neighbors,
            waters=waters,
            water_meta=(),
            split_pairs=params[30],
        )
        dx, dw = torch.autograd.grad(lk.sum(), (coords, waters))
        return tuple(t.detach().cpu() for t in (lk, dx, dw))

    for mode in ("inf_water", "same_sign_inf"):
        lk, dx, dw = eval_lk_ball_direct(torch_device, mode)
        ref_lk, ref_dx, ref_dw = eval_lk_ball_direct(torch.device("cpu"), mode)
        assert bool(lk.isfinite().all()) and int((~dx.isfinite()).sum()) > 0
        assert mode != "inf_water" or int((~dw.isfinite()).sum()) > 0
        _mask_eq(lk, ref_lk, finite=False)
        _mask_eq(dx, ref_dx)
        _mask_eq(dw, ref_dw, nan=False)


def test_cuda_graphed_protein_score_matches_eager(ubq_pdb, torch_device):
    _require_device(torch_device, "cuda", "CUDA graph test")
    pose = _ubq(ubq_pdb, torch_device, 10)
    sfxn = _beta2016(torch_device, memoized=False)
    gc.collect()
    graphed, eager = _render(sfxn, pose, cuda_graph=True), _render(sfxn, pose)
    c, lanes_kw = pose.coords, dict(sum_terms=False, apply_weights=False)
    expected, expected_terms = _score_and_grad(eager, c), eager(c, **lanes_kw)
    assert graphed._cuda_forward_graph_uses_fused_execution
    assert graphed._cuda_forward_graph_uses_weighted_fusion
    gc_in = _leaf(c)
    g_score = graphed(gc_in)
    _assert_sg_close((g_score, _sum_grad(g_score, gc_in)), expected)
    retained = g_score.detach().clone()
    graphed(_leaf(c))
    assert_close(g_score, retained)
    assert_close(graphed(c, **lanes_kw), expected_terms)
    with torch.no_grad():
        eager.weights.copy_(_linspace_like(eager.weights, 0.0, 1.0))
        graphed.weights.copy_(eager.weights)
    exp_rw = _score_and_grad(eager, c)
    _assert_sg_close(_score_and_grad(graphed, c), exp_rw)
    moved = c.detach().clone()
    moved[0, 0, 0] += 0.1
    assert_close(graphed(moved), eager(moved), rtol=1e-5, atol=1e-3)
    bad = (
        (ValueError, "must have shape", moved[0]),
        (TypeError, "must have dtype", moved.double()),
        (ValueError, "must be on", moved.cpu()),
    )
    _assert_raises_cases(graphed, bad)
    pending, scorer_ref = graphed(gc_in), weakref.ref(graphed)
    del graphed
    assert scorer_ref() is None
    assert_close(_sum_grad(pending, gc_in), exp_rw[1], rtol=1e-4, atol=1e-3)


def test_large_cuda_pose_score_matches_serial_terms_on_caller_stream(
    systems_bysize, torch_device
):
    _require_device(torch_device, "cuda", "Requires CUDA")
    pose = _load_sized(systems_bysize, 600, torch_device)
    scorer = _render_beta2016(pose, device=torch_device)
    coords, stream, tol = (
        pose.coords.detach().clone(),
        torch.cuda.Stream(),
        dict(rtol=5e-5, atol=1e-2),
    )

    def _run_on_stream(axis, delta, *, clone=False):
        with torch.inference_mode(), torch.cuda.stream(stream):
            coords[0, 0, axis] += delta
            exp = (_separate_unweighted_scores(scorer, coords) * scorer.weights).sum(
                dim=0
            )
            act = scorer(coords).clone() if clone else scorer(coords)
        stream.synchronize()
        assert_close(act, exp, **tol)
        return exp

    expected = _run_on_stream(0, 0.125)
    assert scorer._whole_pose_plan is not None or scorer._cuda_term_streams is not None
    scorer.enable_cuda_graphs(coords, mode="forward")
    assert scorer._whole_pose_plan is not None or scorer._cuda_term_streams is not None
    assert_close(scorer(coords), expected, **tol)
    _run_on_stream(1, -0.25, clone=True)


def test_large_cuda_compact_scores_match_block_pair_reference(
    systems_bysize, default_database, torch_device
):
    _require_device(torch_device, "cuda", "Requires CUDA")
    single = _load_sized(systems_bysize, 300, torch_device)
    pose = _stack([single] * 8, torch_device)
    sfxn = _beta2016(torch_device, default_database)
    whole_sc, block_sc = _render(sfxn, pose), sfxn.render_block_pair_scoring_module(
        pose
    )
    kw = dict(sum_terms=False, apply_weights=False)
    with torch.inference_mode():
        compact, block_pairs = whole_sc(pose.coords, **kw), block_sc(pose.coords, **kw)
    assert_close(compact, block_pairs.sum(dim=(2, 3)), rtol=1e-5, atol=3e-3)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        whole = _score_and_grad(whole_sc, pose.coords, sum_score=True)
    stream.synchronize()
    block = _score_and_grad(block_sc, pose.coords, sum_score=True)
    tol = dict(s_tol=(1e-5, 1e-2), g_tol=(2e-3, 2e-3))
    _assert_sg_close(whole, block, **tol)
    whole_sc.enable_cuda_graphs(_leaf(pose.coords), mode="both")
    assert whole_sc._cuda_forward_graph_uses_fused_execution
    assert whole_sc._cuda_forward_graph_uses_weighted_fusion
    _assert_sg_close(
        _score_and_grad(whole_sc, pose.coords, sum_score=True), whole, **tol
    )


def test_block_pair_reduction_includes_hooked_zero_terms():
    class Term(torch.nn.Module):
        def forward(self, coords):
            return coords.view(1, 1, 1, 1)

    coords = torch.tensor([3.0], requires_grad=True)
    zero = ZeroTermPoseScoringModule("zero", 1, 1, coords.device, 1)
    scorer = _bp_scorer([1.0, 2.0], [Term(), zero])
    with zero.register_forward_hook(lambda m, args, out: out + 2 * args[0]):
        score = scorer(coords)
        assert_close(score, scorer(coords, sum_terms=False).sum(0))
        assert score.item() == 15 and _sum_grad(score, coords).item() == 5


def test_block_pair_scoring_supports_only_invariant_zero_terms(torch_device):
    zero = ZeroTermPoseScoringModule("zero", 2, 3, torch_device, 4)
    scorer = _bp_scorer(torch.ones(2, device=torch_device), [zero])
    coords = torch.zeros((3, 1, 3), device=torch_device, requires_grad=True)
    scores = scorer(coords)
    assert scores.shape == (3, 4, 4) and torch.count_nonzero(scores) == 0
    scores.sum().backward()


def test_cpu_block_pair_terms_parallelize_only_forward(monkeypatch):
    barrier = threading.Barrier(2, timeout=2)

    class RecordingTerm(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale, self.parallel, self.thread_ids = scale, True, []

        def forward(self, coords):
            self.thread_ids.append(threading.get_ident())
            if self.parallel:
                barrier.wait()
            return (self.scale * coords.sum()).expand(1, 1, 2, 2)

    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    terms = [RecordingTerm(1.0), RecordingTerm(2.0)]
    zero = ZeroTermPoseScoringModule("zero", 1, 1, torch.device("cpu"), 2)
    scorer = _bp_scorer([1.0, 7.0, 1.0], [terms[0], zero, terms[1]])
    raw_kw = {"sum_terms": False, "apply_weights": False}
    for kw, post, expected in (
        ({}, lambda s: s, torch.full((1, 2, 2), 9.0)),
        (raw_kw, lambda s: s[:, 0, 0, 0], torch.tensor([3.0, 0.0, 6.0])),
    ):
        for t in terms:
            t.thread_ids.clear()
        with torch.no_grad():
            out = scorer(torch.ones((1, 1, 3)), **kw)
        assert_close(post(out), expected)
        assert all(t.thread_ids[0] != threading.get_ident() for t in terms)
    coords = torch.ones((1, 1, 3), requires_grad=True)
    for t in terms:
        t.parallel = False
        t.thread_ids.clear()
    scorer(coords).sum().backward()
    assert_close(coords.grad, torch.full_like(coords, 12.0))
    assert all(t.thread_ids == [threading.get_ident()] for t in terms)


@pytest.mark.parametrize("topology_only", [False, True])
def test_packing_releases_previous_page_before_allocating_next(
    monkeypatch, topology_only
):
    kw = dict(n_rots=4, rotamer_dispatch_key="sphere_overlap")
    ljlk = _SparseTerm(
        classname="LJLK", n_score_types=3, block_neighbor_cutoff=6.0, **kw
    )
    elec = _SparseTerm(
        classname="Elec", n_score_types=1, block_neighbor_cutoff=5.5, **kw
    )
    fused = sf_mod._FusedLJLKAndElecRotamerModule(ljlk, elec)
    scorer = _rot_scorer(torch.ones(4), [ljlk, elec])
    scorer._fused_ljlk_elec = fused
    scorer._fused_ljlk_elec_index = scorer._fused_ljlk_elec_weight_offset = 0
    monkeypatch.setattr(fused, "_native_arguments", lambda _: ())
    monkeypatch.setattr(sf_mod, "_PACK_FUSED_ROTAMER_SCORE_WINDOW", 2)
    live_layouts, live_scores = [], []

    def dispatches(_):
        for _ in range(3):
            assert all(ref() is None for ref in live_layouts + live_scores)
            indices = torch.zeros((3, 4), dtype=torch.int32)
            live_layouts.append(weakref.ref(indices))
            yield indices
            del indices

    def score(*args):
        assert not topology_only and all(ref() is None for ref in live_scores)
        indices = args[-1]
        scores = torch.ones((1, indices.shape[1]))
        live_scores.append(weakref.ref(scores))
        return scores, indices, torch.empty(0)

    monkeypatch.setattr(fused, "iter_packing_dispatches", dispatches)
    monkeypatch.setattr(_load_bridge(), "ljlk_elec_weighted_rotamer_scores", score)
    with torch.no_grad():
        n_pages = _consume_packing_pages(scorer, topology_only, expected_shape=(3, 2))
    assert n_pages == 6 and all(ref() is None for ref in live_layouts + live_scores)


@pytest.mark.parametrize("topology_only", [False, True])
def test_packing_releases_term_iterator_pages(topology_only):
    live_pages = []

    class Term(torch.nn.Module):
        n_score_types, packing_score_iterator = 1, True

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

    scorer = _rot_scorer(torch.ones(1), [Term()])
    assert _consume_packing_pages(scorer, topology_only) == 3
    assert all(ref() is None for ref in live_pages)


@pytest.mark.parametrize("layout", ["dense", "strided", "negative"])
def test_whole_pose_gradient_accumulation(ubq_pdb, torch_device, layout):
    pose = _stack([_ubq(ubq_pdb, torch_device, n) for n in (4, 6)], torch_device)
    scorer = _render_beta2016(pose, device=torch_device)
    if scorer._native_score_capture is None:
        pytest.skip("Requires stable native operators")
    coords = pose.coords.detach().clone()
    if layout == "strided":
        coords = torch.stack((coords, coords), dim=1)[:, 0]
    coords.requires_grad_()
    if layout == "negative":
        coords = torch._neg_view(coords)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        actual, expected = scorer._score_with_gradients(
            coords
        ), _weighted_from_unweighted(scorer, coords)
        actual.mul_(1.25)
        expected.mul_(1.25)
        upstream = torch.tensor([0.25, -0.75], device=torch_device, requires_grad=True)
        ga = _grad(actual, coords, upstream, create_graph=True, retain_graph=True)
        ge = _grad(expected, coords, upstream, create_graph=True)
        _assert_sg_close((actual, ga), (expected, ge))
        assert_close(
            _grad(ga.sum(), upstream), _grad(ge.sum(), upstream), atol=1e-3, rtol=1e-4
        )
        assert_close(_grad(actual, coords, upstream.detach()), ge, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("term_name", ["CartBonded", "HBond", "Disulfide"])
def test_whole_pose_accumulation_preserves_term_hooks(
    ubq_pdb, torch_device, monkeypatch, term_name
):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    pose = _ubq(ubq_pdb, torch_device, 4)
    scorer = _render_beta2016(pose, device=torch_device)
    if scorer._native_score_capture is None:
        pytest.skip("Requires stable native operators")
    term = _term_by_name(scorer._execution_modules, term_name)
    if term_name != "Disulfide":
        assert sf_mod._can_capture_score_term(term)
    coords, nested = _leaf(pose.coords), _render_beta2016(pose, device=torch_device)
    pre = term.register_forward_pre_hook(lambda m, args: (args[0] * 1.001,))
    post = term.register_forward_hook(
        lambda m, args, out: out.square() + nested._score_with_gradients(args[0])
    )
    with pre, post:
        assert not sf_mod._can_capture_score_term(term)
        actual = scorer._score_with_gradients(coords)
        expected = _weighted_from_unweighted(scorer, coords)
        assert_close(actual, expected)
        assert_close(_sum_grad(actual, coords), _sum_grad(expected, coords))
    pose_ref = (
        _term_by_name(scorer.term_modules, "Ref").term_parameters[1].requires_grad_()
    )
    actual, expected = scorer(coords), _weighted_from_unweighted(scorer, coords)
    assert_close(_sum_grad(actual, pose_ref), _sum_grad(expected, pose_ref))


def test_default_float64_keeps_weights_and_ljlk_global_params_float32(
    ubq_pdb, default_database, torch_device
):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        pose = _load_pose(ubq_pdb, torch_device, residue_end=10)
        sfxn = _beta2016(torch_device, default_database, memoized=False)
        assert sfxn._weights.dtype == torch.float32
        by_cls = {type(t).__name__: t for t in sfxn.all_terms()}
        for gp in (
            by_cls["LKBallEnergyTerm"].ljlk_param_resolver.global_params,
            by_cls["DisulfideEnergyTerm"].global_params,
        ):
            for field in attr.fields(type(gp)):
                assert getattr(gp, field.name).dtype == torch.float32, field.name
        energy, grad = _score_and_grad(_render(sfxn, pose), pose.coords)
        assert energy.dtype == torch.float32 and grad.dtype == torch.float32
        assert torch.isfinite(energy).all() and torch.isfinite(grad).all()
        bp_e = sfxn.render_block_pair_scoring_module(pose)(pose.coords)
        assert bp_e.dtype == torch.float32 and torch.isfinite(bp_e).all()
        assert torch.isfinite(
            tmol.pack_rotamers(pose, sfxn, PreparedOptHTask(pose), seed=1).coords
        ).all()
    finally:
        torch.set_default_dtype(prev)


@pytest.mark.parametrize("kind", ["whole_pose", "frozen_context", "block_pair"])
def test_scoring_modules_validate_coords_shape_dtype_and_device(
    ubq_pdb, torch_device, kind
):
    pose, sfxn, mask = _ubq(ubq_pdb, torch_device, 4), _beta2016(torch_device), None
    if kind == "block_pair":
        scorer = sfxn.render_block_pair_scoring_module(pose)
    else:
        if kind == "frozen_context":
            mask = torch.zeros_like(pose.block_type_ind, dtype=torch.bool)
            mask[:, 1] = True
        scorer = _render(sfxn, pose, movable_blocks=mask)
    c = pose.coords
    s_msg = "expected floating coordinates with shape"
    t_msg = "expected torch.Tensor coordinates"
    bad_shapes = (c.reshape(-1, 3), c.repeat(2, 1, 1), c[:, :-1, :], c[..., :2])
    bad_dtypes = (
        c.int(),
        torch.zeros_like(c, dtype=torch.bool),
        c.half(),
        c.bfloat16(),
    )
    both = (scorer, scorer.unweighted_scores)
    meta = torch.empty(c.shape, dtype=c.dtype, device="meta")
    for exc, msg, fns, inputs in (
        (ValueError, s_msg, both, bad_shapes),
        (ValueError, s_msg, (scorer,), bad_dtypes),
        (TypeError, t_msg, both, ([], c.tolist())),
        (ValueError, "expected coordinates on device", (scorer,), (meta,)),
    ):
        for fn in fns:
            _assert_raises_cases(fn, ((exc, msg, bad) for bad in inputs))
    if kind == "block_pair":
        pairs = _tensor([[0, 1]], torch_device, torch.int64)
        with pytest.raises(ValueError, match=s_msg):
            scorer.score_interactions(c[:, :-1, :], pairs)
        return
    _assert_raises_cases(
        scorer.value_and_grad,
        ((ValueError, s_msg, c[:, :-1, :]), (TypeError, t_msg, [])),
    )
    if torch_device.type == "cuda":
        for mode in ("forward", "forward_backward"):
            gr = _render(sfxn, pose, cuda_graph=mode, movable_blocks=mask)
            for fn in (gr, gr.value_and_grad):
                with pytest.raises(TypeError, match=t_msg):
                    fn([])
            with torch.no_grad(), pytest.raises(TypeError, match=t_msg):
                gr([])
            for dt in (torch.float16, torch.bfloat16):
                bad = c.to(dt).requires_grad_(mode == "forward_backward")
                with pytest.raises(
                    TypeError, match="CUDA graph coordinates must have dtype"
                ):
                    gr(bad)


def test_missing_ligand_param_db_keyerror_includes_hint(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 3)
    sfxn = _score_function(default_database, torch_device, "fa_ljatr")
    term = sfxn.all_terms()[0]

    def _raise(key):
        term.setup_poses = lambda _p: (_ for _ in ()).throw(KeyError(key))
        with pytest.raises(KeyError) as info:
            _render(sfxn, pose)
        return info.value

    err = _raise("LIG_ATOM_TYPE")
    assert "LIG_ATOM_TYPE" in str(err) and "param_db=context.parameter_database" in str(
        err
    )
    assert _raise("already mentions param_db=custom").args == (
        "already mentions param_db=custom",
    )


def test_ref_only_score_function_autograd_and_cart_min(default_database, torch_device):
    pose = _seq_pose(["ACDE"], torch_device)
    sf_ref = _score_function(default_database, torch_device, "ref")
    for scorer in (
        _render(sf_ref, pose),
        sf_ref.render_block_pair_scoring_module(pose),
    ):
        _, grad = _score_and_grad(scorer, pose.coords)
        assert grad.shape == pose.coords.shape and grad.dtype == pose.coords.dtype
        assert_close(grad, torch.zeros_like(pose.coords))
    assert_close(
        tmol.run_cart_min(pose, sf_ref, optimizer_kwargs={"max_iter": 3}).coords,
        pose.coords,
    )


def test_beta2016_score_function_returns_isolated_clones(ubq_pdb, torch_device):
    sf1, sf2 = _beta2016(torch_device), _beta2016(torch_device)
    assert sf1 is not sf2
    orig_rep = float(sf1.get_weight(ScoreType.fa_ljrep))
    assert orig_rep > 0.0 and float(sf1.get_weight(ScoreType.constraint)) == 0.0
    sf1.set_weight(ScoreType.fa_ljrep, 0.0)
    sf1.set_weight(ScoreType.constraint, 1.0)
    sf3 = _beta2016(torch_device)
    assert sf3 is not sf1
    for sf in (sf2, sf3):
        assert float(sf.get_weight(ScoreType.fa_ljrep)) == pytest.approx(orig_rep)
        assert float(sf.get_weight(ScoreType.constraint)) == 0.0
    with torch.inference_mode():
        sf_inf = _beta2016(torch_device)
    sf_inf.set_weight(ScoreType.fa_ljatr, 2.0)
    assert float(sf_inf.get_weight(ScoreType.fa_ljatr)) == pytest.approx(2.0)
    pose = _ubq(ubq_pdb, torch_device, 4)
    assert torch.isfinite(_score_and_grad(_render(sf_inf, pose), pose.coords)[1]).all()
    sf_mut, sf_ref = _beta2016(torch_device), _beta2016(torch_device)
    ref_mut, ref_clean = (
        next(t for t in sf.all_terms() if isinstance(t, tmol.score.RefEnergyTerm))
        for sf in (sf_mut, sf_ref)
    )
    assert ref_mut.ref_weights is not ref_clean.ref_weights
    assert ref_mut.ref_weights is not sf_ref.param_db.scoring.ref.weights
    e_base, orig_met = _score_whole_pose(sf_ref, pose), ref_mut.ref_weights["MET"]
    ref_mut.ref_weights["MET"] = orig_met + 10.0
    assert ref_clean.ref_weights["MET"] == orig_met
    assert sf_ref.param_db.scoring.ref.weights["MET"] == orig_met
    assert_close(
        _score_whole_pose(sf_mut, pose),
        e_base + 10.0 * sf_mut.get_weight(ScoreType.ref),
    )
    for sf in (sf_ref, _beta2016(torch_device)):
        assert_close(_score_whole_pose(sf, pose), e_base, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("first_is_edited", [True, False])
def test_direct_term_options_mutation_isolated_across_render_orders(
    ubq_pdb, default_database, torch_device, first_is_edited
):
    pose = _load_pose(ubq_pdb, torch_device, residue_end=5)
    coords = pose.coords * 0.78
    hard_sf, soft_sf = (_beta2016(torch_device, default_database) for _ in range(2))
    soft_sf.set_option("soft_rep", True)
    hard_ref, soft_ref = (
        _score_whole_pose(sf, pose, coords) for sf in (hard_sf, soft_sf)
    )
    assert abs(float(soft_ref) - float(hard_ref)) > 1.0
    tmol.score._memoized_beta2016.cache_clear()
    edited, clean = _beta2016(torch_device), _beta2016(torch_device)
    edited.term_options["soft_rep"] = True
    order = (edited, clean) if first_is_edited else (clean, edited)
    scores = {sf: _score_whole_pose(sf, pose, coords) for sf in order}
    assert_close(scores[edited], soft_ref)
    assert_close(scores[clean], hard_ref)
    assert_close(_render_beta2016(pose, device=torch_device)(coords), hard_ref)
    cloned_soft = edited.clone()
    edited.term_options.clear()
    assert_close(_score_whole_pose(edited, pose, coords), hard_ref)
    assert_close(_score_whole_pose(cloned_soft, pose, coords), soft_ref)


def test_rendered_lj_table_mutation_isolated_across_factory_calls(
    ubq_pdb, torch_device
):
    pose = _load_pose(ubq_pdb, torch_device, residue_end=5)
    tmol.score._memoized_beta2016.cache_clear()
    sf_a, sf_b = _beta2016(torch_device), _beta2016(torch_device)
    mod_a, mod_b = (_render(sf, pose) for sf in (sf_a, sf_b))
    lj_idx = sf_a.all_score_types().index(ScoreType.fa_ljatr)

    def find_pair(name, pred):
        return tuple(
            next(
                p
                for p in _term_by_name(m.term_modules, name).term_parameters
                if pred(p)
            )
            for m in (mod_a, mod_b)
        )

    wa, wb = find_pair(
        "LJLK",
        lambda a: torch.is_tensor(a)
        and a.is_floating_point()
        and a.ndim == 2
        and a.size(0) > 1,
    )
    assert wa.data_ptr() != wb.data_ptr()

    def lj_val(mod, c):
        return mod(c, False, False)[lj_idx]

    c64 = pose.coords.double()
    orig64 = lj_val(mod_b, c64).clone()
    _ = lj_val(mod_a, c64)
    v_before = wb._version
    with torch.no_grad():
        wa[:, 1].zero_()
    assert wb._version == v_before
    for mod, c, want, kw in (
        (mod_a, pose.coords, torch.zeros_like(orig64.float()), {}),
        (mod_a, c64, torch.zeros_like(orig64), {}),
        (mod_b, c64, orig64, {}),
        (mod_b, pose.coords, orig64.float(), {"atol": 1e-4, "rtol": 1e-4}),
    ):
        assert_close(lj_val(mod, c), want, **kw)
    assert_close(lj_val(_render_beta2016(pose, device=torch_device), c64), orig64)
    dp_a, dp_b = find_pair(
        "Dunbrack",
        lambda a: isinstance(a, torch.nn.Parameter) and a.is_floating_point(),
    )
    dp_a.requires_grad_(True)
    assert not dp_b.requires_grad


def test_score_function_clone_preserves_slotted_and_unhashable_custom_terms(
    ubq_pdb, default_database, torch_device
):
    class SlottedHBond(HBondEnergyTerm):
        __slots__ = ("scale",)

        def __init__(self, db, device, scale=2.0):
            super().__init__(db, device=device)
            self.scale = scale

    class ByValueHBond(HBondEnergyTerm):
        __hash__ = None

        def __init__(self, db, device, scale=2.0):
            super().__init__(db, device=device)
            self.scale = scale

        def __eq__(self, other):
            return type(self) is type(other) and self.scale == other.scale

    pose = _load_pose(ubq_pdb, torch_device, residue_end=5)
    for cls in (SlottedHBond, ByValueHBond):

        class CustomSF(ScoreFunction):
            def _create_term_for_score_type(self, st):
                return cls(self.param_db, device=self.device, scale=2.5)

        cloned = _score_function(
            default_database, torch_device, "hbond", cls=CustomSF
        ).clone()
        term = cloned.all_terms()[0]
        assert isinstance(term, cls) and term.scale == 2.5
        assert torch.isfinite(_score_whole_pose(cloned, pose)).all()


def test_invalid_coordinates_never_reach_native_scoring():
    code = (
        "import pytest, torch, tmol\n"
        "pose = tmol.extended_pose_stack_from_sequences('AG', device=torch.device('cpu'))\n"
        "sfxn = tmol.beta2016_score_function(device=pose.device)\n"
        "for sc in (sfxn.render_whole_pose_scoring_module(pose), "
        "sfxn.render_block_pair_scoring_module(pose)):\n"
        "    for bad in (pose.coords[:, :5], pose.coords.int(), pose.coords.to('meta')):\n"
        "        with pytest.raises(ValueError, match='coordinates'): sc(bad)\n"
    )
    _run_python(code, check=False, timeout=60)
