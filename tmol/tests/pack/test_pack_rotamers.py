"""Torch-specific sparse layout, gradient, and dispatch contracts."""

from types import SimpleNamespace

import pytest
import torch

from tests.scientific.pack import get_packer_sfxn, setup_pose_stack_and_task
from tests.scientific.pose import pdb_fragment
import tmol
from tmol import beta2016_score_function
from tmol._load_ext import _load_bridge
from tmol.pack import SetPackerTask, build_rotamers
from tmol.pack.compiled._compiled import _build_interaction_graph
from tmol_core.pack.correlation import interaction_graph_inputs
from tmol_core.pack.streaming import packing_pose_chunk_size


def _term(scorer, classname):
    return next(m for m in scorer.term_modules if m.classname == classname)


def _score_and_grad(scorer, base_coords, upstream=None):
    coords = base_coords.detach().clone().requires_grad_(True)
    scores = scorer(coords).coalesce()
    loss = (
        scores.values().sum()
        if upstream is None
        else (scores.values() * upstream).sum()
    )
    (grad,) = torch.autograd.grad(loss, coords)
    return scores, grad


@pytest.fixture
def rotamer_scorer(default_database, ubq_pdb, dun_sampler, torch_device):
    def build(*sizes, score=None):
        poses = [pdb_fragment(tmol, ubq_pdb, torch_device, n) for n in sizes]
        pose, task = setup_pose_stack_and_task(poses, torch_device, dun_sampler)
        pose, rotamers = build_rotamers(
            pose, SetPackerTask.from_packer_task(task), pose.packed_block_types.chem_db
        )
        if score is None:
            score = get_packer_sfxn(default_database, torch_device)
        return rotamers, score.render_rotamer_scoring_module(pose, rotamers)

    return build


@pytest.mark.parametrize("bump_check", [False, True])
def test_raw_rotamer_entries_match_coalesced_interaction_graph(
    rotamer_scorer, torch_device, bump_check
):
    if torch_device.type != "cuda":
        pytest.skip("raw duplicate accumulation requires CUDA atomics")
    rotamers, scorer = rotamer_scorer(20, 20)
    layout = interaction_graph_inputs(rotamers)

    def graph(indices, values):
        return _build_interaction_graph(bump_check, 16, layout, indices, values)

    coo = scorer(rotamers.coords).coalesce()
    coalesced = graph(coo.indices().to(torch.int32), coo.values())
    raw = graph(*scorer.forward_sparse_entries(rotamers.coords))
    for i, (expected, actual) in enumerate(zip(coalesced, raw, strict=True)):
        tol = {"atol": 1e-3, "rtol": 1e-5} if i in (10, 15) else {}
        torch.testing.assert_close(actual, expected, **tol)


def test_packing_chunk_size_counts_cached_allocator_memory(monkeypatch):
    monkeypatch.delenv("TMOL_PACK_MAX_POSES_PER_CHUNK", raising=False)
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 * gib, 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 100 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 4 * gib)
    pose_stack = SimpleNamespace(
        n_poses=12, max_n_blocks=800, device=torch.device("cuda")
    )
    assert packing_pose_chunk_size(pose_stack) == 10


def test_rotamer_waters_follow_parameter_edits(rotamer_scorer, monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    rotamers, scorer = rotamer_scorer(10)
    term = _term(scorer, "LKBall")
    x = rotamers.coords.detach()
    before, _ = term(x)
    term.term_parameters[16][0, 0].mul_(0.9)
    after, _ = term(x)
    fresh, _ = term(x.clone())
    assert not torch.allclose(before, fresh)
    torch.testing.assert_close(after, fresh)


def test_shared_rotamer_dispatch_matches_independent_lk_ball_layout(
    rotamer_scorer, torch_device
):
    rotamer_set, scorer = rotamer_scorer(10)
    shared, shared_grad = _score_and_grad(scorer, rotamer_set.coords)
    lk_ball = _term(scorer, "LKBall")
    shared_cutoff = lk_ball.block_neighbor_cutoff
    lk_ball.block_neighbor_cutoff += 0.5
    fallback, fallback_grad = _score_and_grad(scorer, rotamer_set.coords)

    torch.testing.assert_close(shared.to_dense(), fallback.to_dense())
    if torch_device.type == "cuda":
        repeat_errors = []
        for cutoff, expected, initial_grad in (
            (shared_cutoff, shared, shared_grad),
            (shared_cutoff + 0.5, fallback, fallback_grad),
        ):
            lk_ball.block_neighbor_cutoff = cutoff
            gradients = [initial_grad]
            for _ in range(3):
                scores, grad = _score_and_grad(scorer, rotamer_set.coords)
                torch.testing.assert_close(expected.to_dense(), scores.to_dense())
                gradients.append(grad)
            samples = torch.stack(gradients)
            repeat_errors.append((samples.amax(0) - samples.amin(0)).amax())
        repeat_error = torch.maximum(*repeat_errors)
        shared_error = torch.max(torch.abs(shared_grad - fallback_grad))
        gradient_scale = torch.maximum(
            torch.max(torch.abs(shared_grad)), torch.max(torch.abs(fallback_grad))
        )
        roundoff_error = 8 * torch.finfo(shared_grad.dtype).eps * gradient_scale
        assert shared_error <= torch.maximum(2 * repeat_error + 1e-6, roundoff_error)
    else:
        torch.testing.assert_close(shared_grad, fallback_grad)


def test_shared_rotamer_dispatch_matches_independent_hbond_layout(
    rotamer_scorer, torch_device
):
    rotamer_set, scorer = rotamer_scorer(10)
    ljlk, hbond = _term(scorer, "LJLK"), _term(scorer, "HBond")

    def dense_hbond(coords, shared_indices=None):
        if shared_indices is None:
            scores, indices = hbond.forward(coords)
        else:
            scores, indices = hbond.forward(coords, shared_indices)
            assert indices.is_set_to(shared_indices)
        return (
            torch.sparse_coo_tensor(
                indices.to(torch.int64),
                scores[0],
                (hbond.n_poses, hbond.n_rots, hbond.n_rots),
                check_invariants=False,
            )
            .coalesce()
            .to_dense()
        )

    coords = rotamer_set.coords.detach()
    empty = torch.empty((3, 0), dtype=torch.int32, device=torch_device)
    scores, indices = hbond.forward(coords, empty)
    assert scores.shape == (1, 0) and indices.shape == (3, 0)
    with pytest.raises(RuntimeError, match="shape"):
        hbond.forward(coords, empty[:2])
    with pytest.raises(RuntimeError, match="dtype int32"):
        hbond.forward(coords, empty.long())

    _, shared_indices = ljlk.forward(coords)
    torch.testing.assert_close(dense_hbond(coords, shared_indices), dense_hbond(coords))

    def _double_val_grad(shared_idx):
        c = coords.double().clone().requires_grad_(True)
        out = dense_hbond(c, shared_idx)
        (grad,) = torch.autograd.grad(out.sum(), c)
        return out, grad

    shared, shared_grad = _double_val_grad(shared_indices)
    independent, independent_grad = _double_val_grad(None)
    torch.testing.assert_close(shared, independent)
    torch.testing.assert_close(shared_grad, independent_grad, atol=1e-6, rtol=0)

    if torch_device.type == "cuda":
        dispatch_key = hbond.rotamer_dispatch_key
        with torch.no_grad():
            hbond.rotamer_dispatch_key = None
            ind_idx, *_ = scorer._weighted_entries_by_layout(rotamer_set.coords)
            hbond.rotamer_dispatch_key = dispatch_key
            sh_idx, *_ = scorer._weighted_entries_by_layout(rotamer_set.coords)
        assert sum(x.shape[1] for x in sh_idx) < sum(x.shape[1] for x in ind_idx)


def test_weighted_fused_ljlk_elec_rotamer_scores_match_fallback(
    rotamer_scorer, torch_device, monkeypatch
):
    from tmol.score import _score_function

    rotamer_set, scorer = rotamer_scorer(10)
    fused_group = scorer._fused_ljlk_elec
    assert fused_group is not None
    if torch_device.type == "cpu":
        scorer._cpu_term_workers = 1

    def _eval_separate():
        scorer._fused_ljlk_elec = None
        try:
            return scorer(rotamer_set.coords).coalesce()
        finally:
            scorer._fused_ljlk_elec = fused_group

    def _assert_coo_close(actual, expected):
        assert torch.equal(actual.indices(), expected.indices())
        torch.testing.assert_close(
            actual.values(), expected.values(), atol=2e-3, rtol=2e-5
        )

    with torch.no_grad():
        fused = scorer(rotamer_set.coords).coalesce()
        separate = _eval_separate()
    _assert_coo_close(fused, separate)

    calls = []
    observe = lambda term, _args, _res: calls.append(term)  # noqa: E731
    with torch.no_grad(), fused_group.elec_module.register_forward_hook(observe):
        observed = scorer(rotamer_set.coords).coalesce()
    assert calls == [fused_group.elec_module]
    torch.testing.assert_close(observed, separate)

    calls.clear()
    lk_ball = _term(scorer, "LKBall")
    with torch.no_grad(), lk_ball.register_forward_hook(observe):
        terms = [
            term
            for term, _, _ in scorer._iter_weighted_sparse_entries(rotamer_set.coords)
        ]
    assert calls == [lk_ball] and fused_group in terms

    w0 = scorer._fused_ljlk_elec_weight_offset
    fused_weights = scorer.weights[w0 : w0 + 4, 0, 0, 0]
    padded = torch.tensor(
        [[0, 0], [-1, 0], [0, -1]], dtype=torch.int32, device=torch_device
    )
    coords = rotamer_set.coords.detach().requires_grad_(True)

    def check_padding(scores, indices):
        torch.testing.assert_close(indices, padded)
        assert torch.count_nonzero(scores) == 0
        (grad,) = torch.autograd.grad(scores.sum(), coords)
        assert torch.count_nonzero(grad) == 0

    check_padding(
        *_score_function._FusedLJLKAndElecRotamerFunction.apply(
            *fused_group._native_arguments(coords), fused_weights, padded
        )
    )
    for term in scorer.term_modules:
        if getattr(term, "accepts_shared_dispatch", False):
            check_padding(*term.forward(coords, padded))

    with torch.no_grad():
        full_values, full_indices = fused_group(rotamer_set.coords, fused_weights)
        if torch_device.type == "cpu":
            order = full_indices[2].argsort(stable=True)
            reordered, _ = _score_function._FusedLJLKAndElecRotamerFunction.apply(
                *fused_group._native_arguments(rotamer_set.coords),
                fused_weights,
                full_indices[:, order].contiguous(),
            )
            assert torch.equal(reordered, full_values[:, order])
        monkeypatch.setattr(_score_function, "_PACK_ROTAMER_BLOCK_PAIR_WINDOW", 11)
        packing_dispatch = torch.cat(
            list(fused_group.iter_packing_dispatches(rotamer_set.coords)), dim=1
        )
        monkeypatch.setattr(_score_function, "_PACK_FUSED_ROTAMER_SCORE_WINDOW", 7)
        windows = list(
            fused_group.iter_packing_entries(
                rotamer_set.coords, fused_weights, topology_only=False
            )
        )
        topology_windows = list(
            fused_group.iter_packing_entries(
                rotamer_set.coords, fused_weights, topology_only=True
            )
        )
        packing_entries = list(
            scorer._iter_weighted_sparse_entries(
                rotamer_set.coords, retain_shared_dispatch=False
            )
        )
    assert torch.equal(packing_dispatch, full_indices) and len(windows) > 1
    assert torch.equal(torch.cat([i for i, _ in windows], dim=1), full_indices)
    assert torch.equal(torch.cat([v for _, v in windows]), full_values[0])
    assert torch.equal(torch.cat([i for i, _ in topology_windows], dim=1), full_indices)
    assert all(v.numel() == 0 for _, v in topology_windows)
    packing_scores = torch.sparse_coo_tensor(
        torch.cat([i for _, i, _ in packing_entries], dim=1).to(torch.int64),
        torch.cat([v for _, _, v in packing_entries]),
        size=(fused_group.n_poses, fused_group.n_rots, fused_group.n_rots),
    ).coalesce()
    _assert_coo_close(packing_scores, fused)

    original_weights = scorer.weights[w0 : w0 + 4, 0, 0, 0].clone()
    with torch.no_grad():
        scorer.weights[w0 : w0 + 4, 0, 0, 0] *= torch.tensor(
            [0.5, 1.25, 0.75, 0.0], device=torch_device
        )
        reweighted_fused = scorer(rotamer_set.coords).coalesce()
        reweighted_separate = _eval_separate()
    _assert_coo_close(reweighted_fused, reweighted_separate)

    original_forward = fused_group.forward
    if torch_device.type == "cpu":
        fused_calls = []
        fused_group.forward = lambda *args: (
            fused_calls.append(None),
            original_forward(*args),
        )[1]
        scorer._cpu_term_workers = 4
        with torch.no_grad():
            parallel_scores = scorer(rotamer_set.coords).coalesce()
        assert len(fused_calls) == 1
        _assert_coo_close(parallel_scores, reweighted_fused)
        scorer._cpu_term_workers = 1
        fused_group.forward = original_forward

    with torch.no_grad():
        scorer.weights[w0 : w0 + 4, 0, 0, 0].copy_(original_weights)

    original_cutoff = fused_group.ljlk_module.block_neighbor_cutoff
    fused_group.ljlk_module.block_neighbor_cutoff = original_cutoff + 0.25
    fused_group.forward = lambda *_: pytest.fail(
        "fusion used after changing a live dispatch cutoff"
    )
    with torch.no_grad():
        assert scorer(rotamer_set.coords).coalesce()._nnz() != 0
    fused_group.ljlk_module.block_neighbor_cutoff = original_cutoff

    fused_group.forward = original_forward
    upstream = torch.linspace(0.25, 1.25, fused.values().numel(), device=torch_device)
    fused_diff, fused_grad = _score_and_grad(scorer, rotamer_set.coords, upstream)
    scorer._fused_ljlk_elec = None
    sep_diff, sep_grad = _score_and_grad(scorer, rotamer_set.coords, upstream)
    scorer._fused_ljlk_elec = fused_group
    _assert_coo_close(fused_diff, sep_diff)
    torch.testing.assert_close(fused_grad, sep_grad, atol=2e-3, rtol=5e-5)

    fused_group.forward = lambda *_: pytest.fail(
        "weighted fusion used with trainable score weights"
    )
    scorer.weights.requires_grad_(True)
    scorer(rotamer_set.coords.detach()).coalesce().values().sum().backward()
    assert scorer.weights.grad is not None and torch.isfinite(scorer.weights.grad).all()
    assert torch.count_nonzero(scorer.weights.grad[:4]) != 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bonded_packing_topology_without_scores(rotamer_scorer, torch_device, dtype):
    rotamers, scorer = rotamer_scorer(
        4, 7, score=beta2016_score_function(device=torch_device)
    )
    expected_terms = {"CartBonded", "GenBonded", "BackboneTorsion", "Dunbrack"}
    tested = set()
    grad_tol = (
        {"rtol": 1e-5, "atol": 1e-4}
        if torch_device.type == "cuda" and dtype == torch.float32
        else {}
    )
    for term in scorer.term_modules:
        if term.classname not in expected_terms:
            continue
        tested.add(term.classname)
        coords = rotamers.coords.to(dtype).detach().requires_grad_(True)
        exp_scores, exp_indices = term.forward(coords)
        [(scores, indices)] = term.iter_packing_entries(coords, topology_only=False)
        assert torch.equal(indices, exp_indices)
        torch.testing.assert_close(scores, exp_scores)
        exp_grad = torch.autograd.grad(exp_scores.sum(), coords)[0]
        act_grad = torch.autograd.grad(scores.sum(), coords)[0]
        torch.testing.assert_close(act_grad, exp_grad, **grad_tol)

        invalid = torch.full_like(coords, float("nan"), requires_grad=True)
        [(empty, topology)] = term.iter_packing_entries(invalid, topology_only=True)
        assert empty.numel() == 0 and not empty.requires_grad
        assert torch.equal(topology, exp_indices)
    assert tested == expected_terms


def test_packing_pages_shared_lk_ball_dispatch(
    rotamer_scorer, torch_device, monkeypatch
):
    from tmol.score import _score_function

    if torch_device.type != "cuda":
        pytest.skip("sharing the fused dispatch across terms is a CUDA-only path")

    rotamer_set, scorer = rotamer_scorer(10)
    lk_ball = _term(scorer, "LKBall")
    w0 = sum(
        t.n_score_types
        for t in scorer.term_modules[: scorer.term_modules.index(lk_ball)]
    )
    weights = scorer.weights[w0 : w0 + lk_ball.n_score_types, 0, 0, 0]

    with torch.no_grad():
        dispatch = torch.cat(
            list(scorer._fused_ljlk_elec.iter_packing_dispatches(rotamer_set.coords)),
            dim=1,
        )
        full_scores, full_indices = lk_ball.forward(rotamer_set.coords, dispatch)
        expected_values = torch.sum(weights[:, None] * full_scores, dim=0)

        monkeypatch.setattr(_score_function, "_PACK_FUSED_ROTAMER_SCORE_WINDOW", 7)
        pages = [
            (indices, values)
            for term, indices, values in scorer._iter_weighted_sparse_entries(
                rotamer_set.coords, retain_shared_dispatch=False
            )
            if term is lk_ball
        ]
        monkeypatch.setattr(
            lk_ball,
            "forward",
            lambda *_: pytest.fail("topology pass computed LK-ball energies"),
        )
        topology_pages = list(
            scorer._iter_weighted_sparse_entries(
                rotamer_set.coords, retain_shared_dispatch=False, topology_only=True
            )
        )

    assert len(pages) > 1
    assert torch.equal(torch.cat([i for i, _ in pages], dim=1), full_indices)
    torch.testing.assert_close(torch.cat([v for _, v in pages]), expected_values)
    assert all(t is not lk_ball for t, _, _ in topology_pages)
    fused_indices = [i for t, i, _ in topology_pages if t is scorer._fused_ljlk_elec]
    assert torch.equal(torch.cat(fused_indices, dim=1), full_indices)
    assert all(v.numel() == 0 for _, _, v in topology_pages)


def test_fused_ljlk_elec_empty_table_gradient(monkeypatch):
    from tmol.score import _score_function

    calls = []

    def empty_scores(coords, _tensors, _max_dis, _weights, output_gradients, dispatch):
        calls.append((output_gradients.shape, dispatch.shape))
        indices = torch.empty((3, 0), dtype=torch.int32, device=coords.device)
        grads = (
            torch.zeros_like(coords)
            if dispatch.shape[0] == 3
            else coords.new_empty((0, 3))
        )
        return coords.new_empty((1, 0)), indices, grads

    monkeypatch.setattr(
        _load_bridge(), "ljlk_elec_weighted_rotamer_scores", empty_scores
    )
    coords = torch.empty((0, 3), requires_grad=True)
    scores, _ = _score_function._FusedLJLKAndElecRotamerFunction.apply(
        coords, [], 6.0, torch.ones(4), torch.empty((0, 0), dtype=torch.int32)
    )
    scores.sum().backward()
    assert coords.grad.shape == coords.shape
    assert calls == [
        (torch.Size([0]), torch.Size([0, 0])),
        (torch.Size([0]), torch.Size([3, 0])),
    ]


def test_pack_rotamers_empty_pose_stack(torch_device):
    pose = tmol.extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    empty = pose[0:0]
    sfxn = beta2016_score_function(device=torch_device)
    task = tmol.PackerTask(empty, tmol.PackerPalette())
    packed = tmol.pack_rotamers(empty, sfxn, task, seed=0)
    assert packed.n_poses == 0 and packed.coords.shape == empty.coords.shape
    with pytest.raises(ValueError):
        tmol.pack_rotamers(empty, sfxn, task, n_anneal_trajectories=0)
