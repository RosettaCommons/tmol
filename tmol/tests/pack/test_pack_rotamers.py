"""Torch-specific sparse layout, gradient, and dispatch contracts."""

from types import SimpleNamespace

import pytest
import torch
from tmol._load_ext import _load_bridge

import tmol
from tests.scientific.pack import get_packer_sfxn, setup_pose_stack_and_task
from tests.scientific.pose import pdb_fragment
from tmol import beta2016_score_function
from tmol.pack import SetPackerTask, build_rotamers
from tmol.pack.compiled._compiled import _build_interaction_graph
from tmol_core.pack.correlation import interaction_graph_inputs
from tmol_core.pack.streaming import packing_pose_chunk_size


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
    # Only the one- and two-body energy arrays are subject to reduction noise.
    for i, (expected, actual) in enumerate(zip(coalesced, raw, strict=True)):
        if i in (10, 15):
            torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-5)
        else:
            torch.testing.assert_close(actual, expected)


def test_packing_chunk_size_counts_cached_allocator_memory(monkeypatch):
    monkeypatch.delenv("TMOL_PACK_MAX_POSES_PER_CHUNK", raising=False)
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 * gib, 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 100 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 4 * gib)
    pose_stack = SimpleNamespace(
        n_poses=12, max_n_blocks=800, device=torch.device("cuda")
    )
    # 0.25 * (4 + 96) GiB over 800 blocks * 2 MiB per block
    assert packing_pose_chunk_size(pose_stack) == 10


def test_rotamer_waters_follow_parameter_edits(rotamer_scorer, monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    rotamers, scorer = rotamer_scorer(10)
    term = next(m for m in scorer.term_modules if m.classname == "LKBall")
    x = rotamers.coords.detach()
    before, _ = term(x)
    # Keep the same coordinates and change the water distance.
    term.term_parameters[16][0, 0].mul_(0.9)
    after, _ = term(x)
    fresh, _ = term(x.clone())
    assert not torch.allclose(before, fresh)
    torch.testing.assert_close(after, fresh)


def test_shared_rotamer_dispatch_matches_independent_lk_ball_layout(
    rotamer_scorer, torch_device
):
    rotamer_set, scorer = rotamer_scorer(10)
    shared_coords = rotamer_set.coords.detach().clone().requires_grad_(True)
    shared = scorer(shared_coords).coalesce()
    (shared_grad,) = torch.autograd.grad(shared.values().sum(), shared_coords)

    lk_ball = next(term for term in scorer.term_modules if term.classname == "LKBall")
    shared_cutoff = lk_ball.block_neighbor_cutoff
    lk_ball.block_neighbor_cutoff += 0.5
    fallback_coords = rotamer_set.coords.detach().clone().requires_grad_(True)
    fallback = scorer(fallback_coords).coalesce()
    (fallback_grad,) = torch.autograd.grad(fallback.values().sum(), fallback_coords)

    torch.testing.assert_close(shared.to_dense(), fallback.to_dense())
    if torch_device.type == "cuda":
        # Atomic reductions vary within either layout. A single repeat can
        # underestimate that variation, so measure each layout's range over
        # four samples while retaining the same envelope and rounding floor.
        repeat_errors = []
        for cutoff, expected, initial_grad in (
            (shared_cutoff, shared, shared_grad),
            (shared_cutoff + 0.5, fallback, fallback_grad),
        ):
            lk_ball.block_neighbor_cutoff = cutoff
            gradients = [initial_grad]
            for _ in range(3):
                coords = rotamer_set.coords.detach().clone().requires_grad_(True)
                scores = scorer(coords).coalesce()
                (grad,) = torch.autograd.grad(scores.values().sum(), coords)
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
    ljlk = next(term for term in scorer.term_modules if term.classname == "LJLK")
    hbond = next(term for term in scorer.term_modules if term.classname == "HBond")

    def dense_hbond(coords, shared_indices=None):
        if shared_indices is None:
            scores, indices = hbond.forward(coords)
        else:
            scores, indices = hbond.forward(coords, shared_indices)
            assert indices.is_set_to(shared_indices)
        sparse = torch.sparse_coo_tensor(
            indices.to(torch.int64),
            scores[0],
            (hbond.n_poses, hbond.n_rots, hbond.n_rots),
            check_invariants=False,
        )
        return sparse.coalesce().to_dense()

    coords = rotamer_set.coords.detach()
    # [3, 0] explicitly selects no pairs. Only [0, 0] requests a fresh search.
    empty = torch.empty((3, 0), dtype=torch.int32, device=torch_device)
    scores, indices = hbond.forward(coords, empty)
    assert scores.shape == (1, 0)
    assert indices.shape == (3, 0)
    with pytest.raises(RuntimeError, match="shape"):
        hbond.forward(coords, empty[:2])
    with pytest.raises(RuntimeError, match="dtype int32"):
        hbond.forward(coords, empty.long())

    _, shared_indices = ljlk.forward(coords)
    torch.testing.assert_close(dense_hbond(coords, shared_indices), dense_hbond(coords))

    # Keep float32 scoring coverage above; compare derivatives in double so
    # CUDA atomic summation order cannot masquerade as a dispatch discrepancy.
    shared_coords = coords.double().clone().requires_grad_(True)
    shared = dense_hbond(shared_coords, shared_indices)
    (shared_grad,) = torch.autograd.grad(shared.sum(), shared_coords)

    independent_coords = coords.double().clone().requires_grad_(True)
    independent = dense_hbond(independent_coords)
    (independent_grad,) = torch.autograd.grad(independent.sum(), independent_coords)

    torch.testing.assert_close(shared, independent)
    torch.testing.assert_close(shared_grad, independent_grad, atol=1e-6, rtol=0)

    if torch_device.type == "cuda":
        dispatch_key = hbond.rotamer_dispatch_key
        with torch.no_grad():
            hbond.rotamer_dispatch_key = None
            independent_indices, *_ = scorer._weighted_entries_by_layout(
                rotamer_set.coords
            )
            hbond.rotamer_dispatch_key = dispatch_key
            shared_indices, *_ = scorer._weighted_entries_by_layout(rotamer_set.coords)
        assert sum(layout.shape[1] for layout in shared_indices) < sum(
            layout.shape[1] for layout in independent_indices
        )


def test_weighted_fused_ljlk_elec_rotamer_scores_match_fallback(
    rotamer_scorer, torch_device, monkeypatch
):
    from tmol.score import _score_function

    rotamer_set, scorer = rotamer_scorer(10)
    assert scorer._fused_ljlk_elec is not None
    if torch_device.type == "cpu":
        scorer._cpu_term_workers = 1

    with torch.no_grad():
        fused = scorer(rotamer_set.coords).coalesce()
        fused_group = scorer._fused_ljlk_elec
        scorer._fused_ljlk_elec = None
        separate = scorer(rotamer_set.coords).coalesce()
        scorer._fused_ljlk_elec = fused_group

    assert torch.equal(fused.indices(), separate.indices())
    torch.testing.assert_close(fused.values(), separate.values(), atol=2e-3, rtol=2e-5)

    # A hook belongs to the original term even when fusion is available.
    calls = []

    def observe(term, args, result):
        calls.append(term)

    with torch.no_grad(), fused_group.elec_module.register_forward_hook(observe):
        observed = scorer(rotamer_set.coords).coalesce()
    assert calls == [fused_group.elec_module]
    torch.testing.assert_close(observed, separate)

    # A hook on a different term must still run without splitting this pair.
    calls.clear()
    lk_ball = next(m for m in scorer.term_modules if m.classname == "LKBall")
    with torch.no_grad(), lk_ball.register_forward_hook(observe):
        terms = [
            term
            for term, _, _ in scorer._iter_weighted_sparse_entries(rotamer_set.coords)
        ]
    assert calls == [lk_ball]
    assert fused_group in terms

    weight_begin = scorer._fused_ljlk_elec_weight_offset
    fused_weights = scorer.weights[weight_begin : weight_begin + 4, 0, 0, 0]

    # A padded column has no contribution in either direction. Exercise both
    # positions because neither negative index may be used to look up a block.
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
            # Break up runs that share a first rotamer. Atom reuse must
            # preserve every score regardless of candidate order.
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
                rotamer_set.coords,
                fused_weights,
                topology_only=False,
            )
        )
        topology_windows = list(
            fused_group.iter_packing_entries(
                rotamer_set.coords,
                fused_weights,
                topology_only=True,
            )
        )
    assert torch.equal(packing_dispatch, full_indices)
    assert len(windows) > 1
    assert torch.equal(
        torch.cat([indices for indices, _ in windows], dim=1), full_indices
    )
    assert torch.equal(torch.cat([values for _, values in windows]), full_values[0])
    assert torch.equal(
        torch.cat([indices for indices, _ in topology_windows], dim=1), full_indices
    )
    assert all(values.numel() == 0 for _, values in topology_windows)
    with torch.no_grad():
        packing_entries = list(
            scorer._iter_weighted_sparse_entries(
                rotamer_set.coords, retain_shared_dispatch=False
            )
        )
    packing_scores = torch.sparse_coo_tensor(
        torch.cat([indices for _, indices, _ in packing_entries], dim=1).to(
            torch.int64
        ),
        torch.cat([values for _, _, values in packing_entries]),
        size=(fused_group.n_poses, fused_group.n_rots, fused_group.n_rots),
    ).coalesce()
    assert torch.equal(packing_scores.indices(), fused.indices())
    torch.testing.assert_close(
        packing_scores.values(), fused.values(), atol=2e-3, rtol=2e-5
    )

    # Weights are read at every call instead of being specialized into the
    # rendered module.
    original_fused_weights = scorer.weights[
        weight_begin : weight_begin + 4, 0, 0, 0
    ].clone()
    with torch.no_grad():
        scorer.weights[weight_begin : weight_begin + 4, 0, 0, 0] *= torch.tensor(
            [0.5, 1.25, 0.75, 0.0], device=torch_device
        )
        reweighted_fused = scorer(rotamer_set.coords).coalesce()
        scorer._fused_ljlk_elec = None
        reweighted_separate = scorer(rotamer_set.coords).coalesce()
        scorer._fused_ljlk_elec = fused_group
    assert torch.equal(reweighted_fused.indices(), reweighted_separate.indices())
    torch.testing.assert_close(
        reweighted_fused.values(),
        reweighted_separate.values(),
        atol=2e-3,
        rtol=2e-5,
    )

    # Fusion remains the measured fast path when the term pool has four CPU
    # workers; each native operator can still use ATen's inner CPU parallelism.
    original_forward = fused_group.forward
    if torch_device.type == "cpu":
        fused_calls = []

        def record_fused_call(*args):
            fused_calls.append(None)
            return original_forward(*args)

        fused_group.forward = record_fused_call
        scorer._cpu_term_workers = 4
        with torch.no_grad():
            parallel_scores = scorer(rotamer_set.coords).coalesce()
        assert len(fused_calls) == 1
        assert torch.equal(parallel_scores.indices(), reweighted_fused.indices())
        torch.testing.assert_close(
            parallel_scores.values(), reweighted_fused.values(), atol=2e-3, rtol=2e-5
        )
        scorer._cpu_term_workers = 1
        fused_group.forward = original_forward

    with torch.no_grad():
        scorer.weights[weight_begin : weight_begin + 4, 0, 0, 0].copy_(
            original_fused_weights
        )

    # A caller that changes either dispatch cutoff must use the canonical
    # operators, since the fused traversal assumes the default compatible pair.
    original_cutoff = fused_group.ljlk_module.block_neighbor_cutoff
    fused_group.ljlk_module.block_neighbor_cutoff = original_cutoff + 0.25
    fused_group.forward = lambda *_: pytest.fail(
        "fusion used after changing a live dispatch cutoff"
    )
    with torch.no_grad():
        changed_cutoff = scorer(rotamer_set.coords).coalesce()
    assert changed_cutoff._nnz() != 0
    fused_group.ljlk_module.block_neighbor_cutoff = original_cutoff

    # Coordinate derivatives use one fused recomputation with the live output
    # gradient for every sparse entry.
    fused_group.forward = original_forward
    fused_coords = rotamer_set.coords.detach().clone().requires_grad_(True)
    fused_differentiable = scorer(fused_coords).coalesce()
    upstream = torch.linspace(
        0.25,
        1.25,
        fused_differentiable.values().numel(),
        device=torch_device,
    )
    (fused_gradient,) = torch.autograd.grad(
        (fused_differentiable.values() * upstream).sum(), fused_coords
    )
    scorer._fused_ljlk_elec = None
    separate_coords = rotamer_set.coords.detach().clone().requires_grad_(True)
    separate_differentiable = scorer(separate_coords).coalesce()
    (separate_gradient,) = torch.autograd.grad(
        (separate_differentiable.values() * upstream).sum(), separate_coords
    )
    scorer._fused_ljlk_elec = fused_group
    assert torch.equal(
        fused_differentiable.indices(), separate_differentiable.indices()
    )
    torch.testing.assert_close(
        fused_differentiable.values(),
        separate_differentiable.values(),
        atol=2e-3,
        rtol=2e-5,
    )
    torch.testing.assert_close(fused_gradient, separate_gradient, atol=2e-3, rtol=5e-5)

    # Trainable score weights retain the canonical operators so their four
    # independent parameter gradients remain available.
    fused_group.forward = lambda *_: pytest.fail(
        "weighted fusion used with trainable score weights"
    )
    scorer.weights.requires_grad_(True)
    weight_differentiable = scorer(rotamer_set.coords.detach()).coalesce()
    weight_differentiable.values().sum().backward()
    assert scorer.weights.grad is not None
    assert torch.isfinite(scorer.weights.grad).all()
    assert torch.count_nonzero(scorer.weights.grad[:4]) != 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bonded_packing_topology_without_scores(rotamer_scorer, torch_device, dtype):
    rotamers, scorer = rotamer_scorer(
        4, 7, score=beta2016_score_function(device=torch_device)
    )
    tested = set()
    for term in scorer.term_modules:
        if term.classname not in {
            "CartBonded",
            "GenBonded",
            "BackboneTorsion",
            "Dunbrack",
        }:
            continue
        tested.add(term.classname)
        coords = rotamers.coords.to(dtype).detach().requires_grad_(True)
        expected_scores, expected_indices = term.forward(coords)
        [(scores, indices)] = term.iter_packing_entries(coords, topology_only=False)
        assert torch.equal(indices, expected_indices)
        torch.testing.assert_close(scores, expected_scores)
        expected_grad = torch.autograd.grad(expected_scores.sum(), coords)[0]
        actual_grad = torch.autograd.grad(scores.sum(), coords)[0]
        # CUDA atomics vary slightly even between calls to the same float32 op.
        grad_tolerance = (
            {"rtol": 1e-5, "atol": 1e-4}
            if torch_device.type == "cuda" and dtype == torch.float32
            else {}
        )
        torch.testing.assert_close(actual_grad, expected_grad, **grad_tolerance)

        # Connectivity is coordinate-independent, even for tracked inputs.
        invalid_coords = torch.full_like(coords, float("nan"), requires_grad=True)
        [(empty, topology)] = term.iter_packing_entries(
            invalid_coords, topology_only=True
        )
        assert empty.numel() == 0
        assert not empty.requires_grad
        assert torch.equal(topology, expected_indices)
    assert tested == {"CartBonded", "GenBonded", "BackboneTorsion", "Dunbrack"}


def test_packing_pages_shared_lk_ball_dispatch(
    rotamer_scorer, torch_device, monkeypatch
):
    from tmol.score import _score_function

    if torch_device.type != "cuda":
        pytest.skip("sharing the fused dispatch across terms is a CUDA-only path")

    rotamer_set, scorer = rotamer_scorer(10)
    lk_ball = next(term for term in scorer.term_modules if term.classname == "LKBall")
    lk_ball_index = scorer.term_modules.index(lk_ball)
    weight_offset = sum(
        term.n_score_types for term in scorer.term_modules[:lk_ball_index]
    )
    weights = scorer.weights[
        weight_offset : weight_offset + lk_ball.n_score_types, 0, 0, 0
    ]

    with torch.no_grad():
        # The canonical dispatch is only ever produced in bounded pages; join
        # them here to build the full-dispatch reference this test compares to.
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
        topology_pages = [
            (term, indices, values)
            for term, indices, values in scorer._iter_weighted_sparse_entries(
                rotamer_set.coords,
                retain_shared_dispatch=False,
                topology_only=True,
            )
        ]

    assert len(pages) > 1
    assert torch.equal(
        torch.cat([indices for indices, _ in pages], dim=1), full_indices
    )
    torch.testing.assert_close(
        torch.cat([values for _, values in pages]), expected_values
    )
    assert all(term is not lk_ball for term, _, _ in topology_pages)
    fused_indices = [
        indices
        for term, indices, _ in topology_pages
        if term is scorer._fused_ljlk_elec
    ]
    assert torch.equal(torch.cat(fused_indices, dim=1), full_indices)
    assert all(values.numel() == 0 for _, _, values in topology_pages)


def test_fused_ljlk_elec_empty_table_gradient(monkeypatch):
    from tmol.score import _score_function

    calls = []

    def empty_scores(coords, _tensors, _max_dis, _weights, output_gradients, dispatch):
        calls.append((output_gradients.shape, dispatch.shape))
        indices = torch.empty((3, 0), dtype=torch.int32, device=coords.device)
        coord_gradients = (
            torch.zeros_like(coords)
            if dispatch.shape[0] == 3
            else coords.new_empty((0, 3))
        )
        return coords.new_empty((1, 0)), indices, coord_gradients

    monkeypatch.setattr(
        _load_bridge(), "ljlk_elec_weighted_rotamer_scores", empty_scores
    )
    coords = torch.empty((0, 3), requires_grad=True)
    weights = torch.ones(4)
    empty_dispatch = torch.empty((0, 0), dtype=torch.int32)
    scores, _ = _score_function._FusedLJLKAndElecRotamerFunction.apply(
        coords, [], 6.0, weights, empty_dispatch
    )
    scores.sum().backward()

    assert coords.grad.shape == coords.shape
    assert calls == [
        (torch.Size([0]), torch.Size([0, 0])),
        (torch.Size([0]), torch.Size([3, 0])),
    ]


def test_pack_rotamers_empty_pose_stack(torch_device):
    from tmol import (
        PackerPalette,
        PackerTask,
        extended_pose_stack_from_sequences,
        pack_rotamers,
    )

    pose = extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    empty = pose[0:0]
    sfxn = beta2016_score_function(device=torch_device)
    task = PackerTask(empty, PackerPalette())
    packed = pack_rotamers(empty, sfxn, task, seed=0)
    assert packed.n_poses == 0
    assert packed.coords.shape == empty.coords.shape
    with pytest.raises(ValueError):
        pack_rotamers(empty, sfxn, task, n_anneal_trajectories=0)
