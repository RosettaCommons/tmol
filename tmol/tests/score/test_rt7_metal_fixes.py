"""Regression tests for shared kernels and Metal dispatch contracts."""

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.benchmark.utils.common import set_torch_threads

import tmol
from tests.scientific.pack import sparse_annealer_graph
from tmol._load_ext import _load_bridge
from tmol.database import ParameterDatabase
from tmol.pack import IncludeCurrentSampler, SetPackerTask, build_rotamers
from tmol.pack.compiled._compiled import _annealing_inputs
from tmol.score import _mps_offload as mps
from tmol.score._score_function import (
    WholePoseScoringModule,
    _ljlk_elec_native_arguments,
)
from tmol.score.gridscore import GridScorer
from tmol.score.gridscore import scorer as grid_scorer_module
from tmol.score.gridscore.grid import LK_BALL_SCORE_TYPES, GridGeometry, GridSet
from tmol.score.gridscore.live_lk_ball import LiveLKBallData
from tmol.score.gridscore.potentials.compiled import (
    grid_score_atoms,
    grid_score_atoms_energy,
)
from tmol.tests.score.test_whole_pose_plan_modalities import (
    _harmonic_constraint_set,
    _harmonic_ubq,
    _score_fn,
)
from tmol_core.scoring.native import write_header


def test_metal_registry_is_only_in_consuming_shader_dependencies(tmp_path):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("requires a host C++ preprocessor")
    root = Path(tmol.__file__).resolve().parents[1]
    write_header(tmp_path)
    users = set()
    for shader in (root / "tmol/backends/metal").rglob("*.metal.in"):
        deps = subprocess.check_output(
            [
                cxx,
                "-MM",
                "-x",
                "c++",
                "-std=c++17",
                "-D__METAL_VERSION__=320",
                "-Icmake/mslstub",
                f"-I{tmp_path}",
                "-I.",
                "-Itmol/extern",
                shader,
            ],
            cwd=root,
        )
        if b"tmol/native_scores.hh" in deps:
            users.add(shader.name.removesuffix("_mps_kernels.metal.in"))
    assert users == {"atom_pair", "hbond", "lk_ball"}


@pytest.mark.parametrize("heavy", [255, 256, 257])
def test_water_donor_index_spans_tiles(heavy):
    # The sole hydrogen is in tile 1, well outside its heavy atom's tile.
    hydrogen, slot, n = 32, 3, heavy + 1
    n_tiles = (n + 31) // 32

    def ints(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    n_don = ints(1, n_tiles)
    n_don[0, 1] = 1
    table = ints(1, n_tiles, 32)
    donors, ordinals = table.clone(), table.clone()
    donors[0, 1, 0] = heavy
    ordinals[0, 1, 0] = slot
    zero, block = ints(1), ints(1, 1)
    rotamer = [zero, block, block, zero, zero, zero, block, block]
    topology = [
        ints(1, 1, 1, 2),
        torch.full_like(zero, n),
        block,
        zero,
        ints(1, 1, 3),
        ints(1, n, 2),
        ints(1, n),
    ]
    tiles = [n_don, ints(1, n_tiles), table, donors, ordinals, table, table, table]
    geometry = [torch.tensor([[2.0, 0.0, 0.0, 0.0]]), *[torch.empty(0)] * 3]
    xyz = torch.zeros((n, 3))
    xyz[heavy, 0] = xyz[hydrogen, 0] = xyz[hydrogen, 1] = 1.0
    water = _load_bridge().water_gen(
        xyz.requires_grad_(), rotamer + topology + tiles + geometry
    )
    expected = torch.full_like(water, float("nan"))
    expected[heavy, slot] = torch.tensor([1.0, 2.0, 0.0])
    torch.testing.assert_close(water, expected, equal_nan=True)

    (grad,) = torch.autograd.grad(
        water[heavy, slot], xyz, torch.tensor([3.0, 5.0, 7.0])
    )
    expected_grad = torch.zeros_like(xyz)
    expected_grad[heavy] = torch.tensor([-3.0, 5.0, -7.0])
    expected_grad[hydrogen] = torch.tensor([6.0, 0.0, 14.0])
    torch.testing.assert_close(grad, expected_grad)


@pytest.fixture(scope="module", params=["cpu", "mps"])
def single_rotamer_terms(request):
    metal = request.param == "mps"
    if metal and not torch.backends.mps.is_available():
        pytest.skip("requires an Apple GPU")
    # Exactly one entry fits even a single-column pose-total allocation.
    pose = tmol.extended_pose_stack_from_sequences("D", device="cpu")
    task = tmol.PackerTask(pose, tmol.PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    pose, rotamers = build_rotamers(
        pose, SetPackerTask.from_packer_task(task), pose.packed_block_types.chem_db
    )
    score = tmol.ScoreFunction(ParameterDatabase.get_default(), device=pose.device)
    for channel in ("fa_ljrep", "fa_elec", "hbond", "lk_ball"):
        score.set_weight(tmol.ScoreType[channel], 1.0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TMOL_MPS_OFFLOAD", "1" if metal else "0")
        if metal and not mps.mps_offload_enabled():
            pytest.skip("requires Metal scoring")
        scorer = score.render_rotamer_scoring_module(
            pose, rotamers, _allow_mps_offload=metal
        )
    if metal:
        scorer = scorer.gpu
    return rotamers.coords.detach().to(request.param), {
        m.classname: m for m in scorer.term_modules
    }


@pytest.mark.parametrize("name,lanes", [("LJLK", 3), ("Elec", 1), ("HBond", 1)])
def test_rotamer_total_mode_rejected(single_rotamer_terms, name, lanes):
    coords, terms = single_rotamer_terms
    term = terms[name]
    scores, indices = term(coords)
    assert term.n_poses == term.n_rots == 1
    assert scores.shape == (lanes, 1) and indices.shape == (3, 1)
    assert torch.equal(indices, torch.zeros_like(indices))
    tail = term._static_tail_for_coords(coords)
    shared = (indices,) if term.accepts_shared_dispatch else ()
    with pytest.raises(RuntimeError, match="per-entry"):
        term.term_score_poses(coords, *tail[:-1], False, *shared)


def test_lk_ball_rotamer_total_mode_still_reduces_entries(single_rotamer_terms):
    coords, terms = single_rotamer_terms
    term = terms["LKBall"]
    _, indices = term(coords)
    page = indices.repeat(1, 2)
    pairs, _ = term(coords, page)
    tail = term._static_tail_for_coords(coords)
    total, _ = term.term_score_poses(coords, *tail[:-1], False, page)
    assert pairs.shape == (4, 2) and total.shape == (4, 1)
    assert torch.count_nonzero(pairs) > 0
    torch.testing.assert_close(total, pairs.sum(1, keepdim=True))


def test_weighted_fused_rotamer_has_only_per_entry_output(single_rotamer_terms):
    coords, terms = single_rotamer_terms
    ljlk, elec = terms["LJLK"], terms["Elec"]
    lj, indices = ljlk(coords)
    el, _ = elec(coords, indices)
    weights = coords.new_tensor([0.5, 0.25, -0.5, 2.0])
    energies = weights @ torch.cat((lj, el))
    op = _load_bridge().ljlk_elec_weighted_rotamer_scores
    flat, tensors = _ljlk_elec_native_arguments(ljlk, elec, coords)
    args = (flat, tensors, ljlk.block_neighbor_cutoff, weights, weights.new_empty(0))
    for n in (0, 1):
        page = indices[:, :n]
        scores, actual, _ = op(*args, page)
        torch.testing.assert_close(actual, page)
        torch.testing.assert_close(scores, energies[None, :n])
    # The fused schema only exposes the per-entry form.
    with pytest.raises(RuntimeError, match="expected at most"):
        op(*args, indices, False)


def _cpu_split(default_database, monkeypatch, mixed, *extra_terms, pose=None):
    """Run real score terms on CPU while exercising the float32 split dispatch."""
    cpu = torch.device("cpu")
    monkeypatch.setattr(mps, "_MPS", cpu)
    monkeypatch.setattr(mps, "_commit_mps", lambda: None)
    if pose is None:
        pose = _harmonic_ubq(cpu)
    sf = _score_fn(default_database, cpu, (tmol.ScoreType.fa_elec, 1.0), *extra_terms)
    if mixed:
        sf.set_weight(tmol.ScoreType.constraint, 1.0)
    full = sf.render_whole_pose_scoring_module(pose, _allow_mps_offload=False)
    plan = mps.OffloadPlan.for_terms(sf.all_terms(), mps.WHOLE_POSE_SCORE_TYPES)

    def part(indices, lanes):
        mods = [full.term_modules[i] for i in indices]
        return WholePoseScoringModule(full.weights[lanes, 0], mods)

    host = part(plan.host_indices, plan.host_lanes) if mixed else None
    gpu = part(plan.gpu_indices, plan.gpu_lanes)
    gpu._native_whole_pose_plan_op = None  # Metal does not use the CPU plan.
    return mps.OffloadedWholePoseScoringModule(plan, full, host, gpu), pose


def _ordinary_split_result(split, coords):
    x = coords.detach().requires_grad_()
    energy = split(x)
    return energy.detach(), torch.autograd.grad(energy.sum(), x)[0]


@pytest.mark.parametrize("method", ["__call__", "unweighted_scores"])
def test_split_score_validates_before_dispatch(default_database, monkeypatch, method):
    split, pose = _cpu_split(default_database, monkeypatch, mixed=False)
    with FakeTensorMode():
        wrong_device = torch.empty(pose.coords.shape, device="mps")
    # A live hook must not mask a coordinate validation error on fallback.
    with split.gpu.term_modules[0].register_forward_hook(lambda *_: None):
        for bad, error in (
            ([], TypeError),
            (pose.coords.to("meta"), ValueError),
            (wrong_device, ValueError),
            (pose.coords.long(), ValueError),
        ):
            with pytest.raises(error) as expected:
                getattr(split._cpu, method)(bad)
            with pytest.raises(error) as actual:
                getattr(split, method)(bad)
            assert str(actual.value) == str(expected.value)


def test_split_float64_gradient_tuple(default_database, monkeypatch):
    split, pose = _cpu_split(
        default_database, monkeypatch, False, (tmol.ScoreType.fa_ljrep, 1.0)
    )
    coords = pose.coords.double()
    result = split.value_and_grad(coords)
    assert isinstance(result, tuple)
    torch.testing.assert_close(result, split._cpu.value_and_grad(coords))


def test_rotamer_layouts_pack_strided_coords(monkeypatch):
    coords = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    gpu = Mock(
        term_modules=[SimpleNamespace(n_poses=1, n_rots=1)], weights=torch.ones(1)
    )
    gpu._weighted_entries_by_layout.return_value = [], [], None, None
    split = mps.OffloadedRotamerScoringModule(
        SimpleNamespace(gpu_indices=(0,)), gpu, None, gpu
    )
    monkeypatch.setattr(mps, "_MPS", torch.device("cpu"))
    monkeypatch.setattr(mps, "_commit_mps", lambda: None)
    split.forward_sparse_entries(coords)
    (received,) = gpu._weighted_entries_by_layout.call_args.args
    assert received.is_contiguous()
    torch.testing.assert_close(received, coords)


@pytest.mark.parametrize("mixed", [False, True], ids=["gpu_only", "mixed"])
@pytest.mark.parametrize("mode", ["normal", "inference", "train_weights"])
def test_split_direct_validates_before_dispatch(
    default_database, monkeypatch, mixed, mode
):
    split, pose = _cpu_split(default_database, monkeypatch, mixed)
    coords = pose.coords
    split.weights.requires_grad_(mode == "train_weights")
    with torch.inference_mode(mode == "inference"):
        for bad, error in (
            ([], TypeError),
            (coords[0], ValueError),
            (coords.long(), ValueError),
            (coords.to("meta"), ValueError),
        ):
            with pytest.raises(error) as expected:
                split._cpu.value_and_grad(bad)
            with pytest.raises(error) as actual:
                split.value_and_grad(bad)
            assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("mixed", [False, True], ids=["gpu_only", "mixed"])
@set_torch_threads(1)
def test_split_noncontiguous_coords(default_database, monkeypatch, mixed):
    pose = tmol.extended_pose_stack_from_sequences("ACD", device="cpu")
    pose = pose.replace(constraint_set=_harmonic_constraint_set(pose.device))
    # The CPU reference plan fuses LJLK and Elec, and needs both terms.
    split, _ = _cpu_split(
        default_database, monkeypatch, mixed, (tmol.ScoreType.fa_ljrep, 1.0), pose=pose
    )
    nc = pose.coords.transpose(1, 2).contiguous().transpose(1, 2)
    assert not nc.is_contiguous()
    full = split._cpu
    if mixed:
        spy = Mock(wraps=split.host.unweighted_scores)
        monkeypatch.setattr(split.host, "unweighted_scores", spy)
        torch.testing.assert_close(
            split.unweighted_scores(nc), full.unweighted_scores(pose.coords)
        )
        (received,) = spy.call_args.args
        assert received.is_contiguous()
    torch.testing.assert_close(split(nc), full(nc), atol=0, rtol=0)
    # Strides must not change results. The fused CPU plan sums gradients
    # in a different order from the split terms.
    direct = split.value_and_grad(nc)
    ordinary = _ordinary_split_result(split, nc)
    torch.testing.assert_close(
        direct, split.value_and_grad(pose.coords), atol=0, rtol=0
    )
    torch.testing.assert_close(
        ordinary, _ordinary_split_result(split, pose.coords), atol=0, rtol=0
    )
    torch.testing.assert_close(direct, full.value_and_grad(nc))
    torch.testing.assert_close(ordinary, _ordinary_split_result(full, nc))


@pytest.mark.parametrize("replace", [False, True], ids=["inplace", "replacement"])
def test_split_direct_declines_live_constraints(default_database, monkeypatch, replace):
    split, pose = _cpu_split(default_database, monkeypatch, mixed=True)
    coords, cs = pose.coords, pose.get_constraint_set()
    before = _ordinary_split_result(split, coords)
    torch.testing.assert_close(split.value_and_grad(coords), before)
    if replace:
        object.__setattr__(cs, "constraint_params", cs.constraint_params + 1)
    else:
        cs.constraint_params.add_(1)
    after = _ordinary_split_result(split, coords)
    assert all(not torch.allclose(a, b) for a, b in zip(before, after, strict=True))
    assert split.host.value_and_grad(coords) is None
    # A caller retries through ordinary autograd on None. Run user hooks once.
    calls = []
    with split.gpu.term_modules[0].register_forward_hook(lambda *_: calls.append(1)):
        assert split.value_and_grad(coords) is None
        torch.testing.assert_close(_ordinary_split_result(split, coords), after)
    assert calls == [1]


@pytest.mark.parametrize("mixed", [False, True], ids=["gpu_only", "mixed"])
def test_split_direct_grad_modes(default_database, monkeypatch, mixed):
    split, pose = _cpu_split(default_database, monkeypatch, mixed)
    coords = pose.coords
    expected = _ordinary_split_result(split, coords)
    torch.testing.assert_close(split.value_and_grad(coords), expected)
    split.weights.mul_(2)
    # A local no_grad context must still allow explicit coordinate gradients.
    with torch.no_grad():
        result = split.value_and_grad(coords, copy_grad=False)
    torch.testing.assert_close(result, tuple(2 * t for t in expected))
    with torch.inference_mode():
        assert split.value_and_grad(coords) is None


def test_split_direct_live_hooks(default_database, monkeypatch):
    split, pose = _cpu_split(default_database, monkeypatch, mixed=True)
    coords = pose.coords

    def hook(module, inputs, output):
        return 2 * output

    with split.gpu.term_modules[0].register_forward_hook(hook):
        expected = _ordinary_split_result(split, coords)
        torch.testing.assert_close(split.value_and_grad(coords), expected)
        with pytest.raises(ValueError, match="Metal score hooks"):
            split.value_and_grad(coords.double())
    with split.host.term_modules[0].register_forward_hook(hook):
        assert split.value_and_grad(coords) is None
    split.weights.requires_grad_()
    assert split.value_and_grad(coords) is None


def test_split_direct_host_declines_after_gpu_call(default_database, monkeypatch):
    split, pose = _cpu_split(default_database, monkeypatch, mixed=True)
    cs = pose.get_constraint_set()
    assert split.host.value_and_grad(pose.coords) is not None

    def replace_constraint(module, inputs, output):
        object.__setattr__(cs, "constraint_params", cs.constraint_params + 1)

    with split.gpu.term_modules[0].register_forward_hook(replace_constraint):
        assert split.value_and_grad(pose.coords) is None
    assert split.host.value_and_grad(pose.coords) is None


def _annealer_source() -> str:
    return (
        Path(tmol.__file__).parent / "backends/metal/pack/compiled/annealer.mps.impl.hh"
    ).read_text()


def test_metal_readback_respects_slice_boundaries() -> None:
    source = _annealer_source().split("auto run_round =", 1)[1]
    source = source.split("auto run_and_seed", 1)[0]
    assert (
        "scores_t.tensor.to(cpu_device)" not in source
    ), "both score planes downloaded"
    terminal = source.index("if (ctx.step_end == steps)")
    assert ".to(cpu_device)" not in source[:terminal], "score download on partial slice"
    assert "select(0, 0)" in source[terminal:], "resume-only score plane downloaded"
    partial = source.split("ctx.step_begin = ctx.step_end", 1)[0]
    assert "neighbor_row_offsets.narrow(0, 0, 1).to(cpu_device)" in partial


def test_metal_winner_does_not_download_assignment_workspace() -> None:
    assert "best_t.tensor.to(cpu_device)" not in _annealer_source()


@pytest.fixture
def metal_device(monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "1")
    if not mps.mps_offload_enabled():
        pytest.skip("needs an Apple GPU and a Metal-enabled build")
    return torch.device("mps")


def test_metal_ragged_assignment(metal_device) -> None:
    # Three logical widths, nonuniform partial chunks, one completely empty pose.
    graph, expected = sparse_annealer_graph(
        [[5, 3, 2], [2, 0, 0], [0, 0, 0]],
        [(0, 0, 1), (0, 1, 2)],
        torch.device("cpu"),
        2,
    )
    maximum, arrays = _annealing_inputs(graph)
    # These unused fields must not participate in the count/offset checks.
    arrays[3][1, 1:] = -1
    arrays[4][1, 1:] = -1
    scores, assignments = _load_bridge().pack_anneal(
        maximum, 2, 5, [t.to(metal_device) for t in arrays]
    )
    assert torch.equal(scores.cpu()[:, 0], torch.tensor(expected))
    assert torch.equal(assignments.cpu(), torch.zeros((3, 1, 3), dtype=torch.int32))


@pytest.mark.parametrize("flat", [True, False], ids=["all_ties", "unique_optimum"])
def test_metal_stale_maximum_and_sliced_quench(metal_device, flat) -> None:
    # Pose zero has the same RNG streams in both batches. Adding empty poses
    # lowers the watchdog slice budget from 16384 to 1638 in the quench.
    def run(n_poses, hint):
        counts = [[1024, 1024]] + [[0, 0]] * (n_poses - 1)
        graph, _ = sparse_annealer_graph(counts, [], torch.device("cpu"), 16)
        _, arrays = _annealing_inputs(graph)
        arrays[10].zero_()
        if not flat:
            arrays[10][[377, 1024 + 723]] = -1
        args = [t.to(metal_device) for t in arrays]
        torch.manual_seed(359)
        scores, assignments = _load_bridge().pack_anneal(hint, 16, 16, args)
        return scores.cpu()[0], assignments.cpu()[0], torch.get_rng_state()

    reference = run(1, 2048)
    assert reference[0].item() == (0 if flat else -2)
    if not flat:
        assert reference[1].tolist() == [[377, 723]]
    for n_poses, maximum in ((1, 1), (128, 2048)):
        for actual, target in zip(run(n_poses, maximum), reference, strict=True):
            assert torch.equal(actual, target)


@pytest.mark.parametrize("bad", ["extra_row", "missing_reverse", "empty_reverse_row"])
def test_metal_annealer_rejects_invalid_csr_before_seeding(metal_device, bad) -> None:
    # Use only *in-allocation* reverse insertion positions, even on the old
    # adapter. Every block has two rotamers. All chunks are absent (-1), so
    # even the incorrect old lookup can neither overrun a table nor write one.
    graph, _ = sparse_annealer_graph([[2, 2, 2, 2]], [], torch.device("cpu"), 2)
    maximum, arrays = _annealing_inputs(graph)
    arrays = list(arrays)
    rows, blocks = {
        "extra_row": ([0] * 6, []),
        "missing_reverse": ([0, 1, 2, 3, 3], [1, 2, 1]),
        "empty_reverse_row": ([0, 1, 1, 2, 3], [1, 3, 2]),
    }[bad]
    arrays[6] = torch.tensor(rows, dtype=torch.int64)
    arrays[7] = torch.tensor(blocks, dtype=torch.int32)
    arrays[8] = torch.arange(len(blocks), dtype=torch.int64)
    arrays[9] = torch.full((len(blocks),), -1, dtype=torch.int64)
    args = [t.to(metal_device) for t in arrays]
    rng = torch.get_rng_state()
    with pytest.raises((ValueError, RuntimeError), match="Metal annealer CSR"):
        _load_bridge().pack_anneal(maximum, 2, 4, args)
    assert torch.equal(torch.get_rng_state(), rng)


def _rt7_grid(dtype=torch.float32):
    axis = torch.arange(4, dtype=dtype)
    ramp = (axis[:, None, None] + 2 * axis[None, :, None] - axis[None, None, :])[None]
    origin = axis.new_zeros(3)
    zeros = torch.zeros_like(ramp)
    rep = torch.full_like(ramp, 0.9)
    return GridSet(
        GridGeometry(origin, (4, 4, 4), 1.0, origin.clone(), 0.0),
        ("C",),
        torch.tensor([0]),
        ramp,
        rep,
        zeros,
        ramp[0].clone(),
        fa_atr_coeffs=ramp,
        fa_rep_coeffs=rep,
        fa_sol_coeffs=zeros,
        fa_elec_coeffs=ramp[0].clone(),
    )


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("types", [(0,), (0, 0), (0, -1), (-1, 0), (-1, -1)])
def test_grid_slot_gradient_is_derivative_of_sum(types, device, monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "1")
    if device == "mps" and not mps.mps_offload_enabled():
        pytest.skip("requires Metal grid scoring")
    grid = _rt7_grid(torch.float64)
    coords = torch.tensor([[[1.2, 1.4, 1.6], [0.0, 0.0, 0.0]]], dtype=torch.float64)
    idx = torch.zeros(len(types), dtype=torch.int64)
    args = (
        idx,
        torch.tensor([types]),
        coords.new_ones(1, len(types)),
        grid.fa_atr_coeffs,
        grid.fa_rep_coeffs,
        grid.fa_sol_coeffs,
        grid.fa_elec_coeffs[None],
        grid.fa_atr_coeffs[:0],
        grid.geometry.origin,
        1.0,
        coords.new_tensor([1.0, 0.0, 0.0, 0.5]),
        50.0,
    )
    if device == "mps":

        def move(t):
            if isinstance(t, torch.Tensor):
                return (t.float() if t.is_floating_point() else t).to(device)
            return t

        native_args = tuple(move(t) for t in (coords, *args))
    else:
        native_args = (coords, *args)
    values, grad = grid_score_atoms(*native_args)
    energy_only = grid_score_atoms_energy(*native_args)
    grad = grad.cpu().double()
    torch.testing.assert_close(values.cpu(), energy_only.cpu())
    tol = 1e-8 if device == "cpu" else 1e-5
    for axis in range(3):
        step = torch.zeros_like(coords)
        step[0, 0, axis] = 1e-5
        diff = (
            grid_score_atoms_energy(coords + step, *args).sum()
            - grid_score_atoms_energy(coords - step, *args).sum()
        ) / 2e-5
        torch.testing.assert_close(grad[0, 0, axis], diff, atol=tol, rtol=tol)
    assert not grad[0, 1].count_nonzero()


@pytest.fixture
def rt7_mock_mps_grid(monkeypatch):
    # Give the offload lane its own storage while exercising real CPU grid ops.
    uploads = []
    tensor_to = torch.Tensor.to

    def copy_to(t, *args, **kwargs):
        device = kwargs.get("device", args[0] if args else None)
        if (
            isinstance(device, (str, torch.device))
            and torch.device(device).type == "mps"
        ):
            uploads.append(t.dtype)
            return t.clone()
        return tensor_to(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", copy_to)
    monkeypatch.setattr(mps, "mps_offload_enabled", lambda: True)
    monkeypatch.setattr(mps, "_commit_mps", lambda: None)
    return uploads


def test_grid_offload_live_uploads(rt7_mock_mps_grid, monkeypatch):
    grids = _rt7_grid()
    index = torch.tensor([0, 1])
    charges = torch.tensor([1.0, -0.5])
    coords = torch.tensor([[[1.5, 1.25, 1.5], [2.0, 1.8, 1.25]]]).repeat(2, 1, 1)
    kwargs = dict(device="cpu", dtype=torch.float32, grid_atoms=index)
    off = GridScorer(grids, ["C", "C"], charges, **kwargs)
    strict = GridScorer(
        grids,
        ["C", "C"],
        charges,
        score_function=tmol.beta2016_score_function(device="cpu", offload=False),
        **kwargs,
    )
    assert strict._mps is None
    monkeypatch.setattr(mps, "mps_offload_enabled", lambda: False)
    host = GridScorer(grids, ["C", "C"], charges, **kwargs)
    assert off._mps is not None and host._mps is None

    def compare():
        got, want = off.value_and_grad(coords), host.value_and_grad(coords)
        torch.testing.assert_close(got, want)

    compare()
    count = len(rt7_mock_mps_grid)
    compare()
    assert len(rt7_mock_mps_grid) == count
    index.copy_(index.flip(0))
    compare()
    for field in ("fa_atr_coeffs", "fa_sol_coeffs", "fa_rep_coeffs", "fa_elec_coeffs"):
        getattr(off.grids, field).mul_(0.875).add_(0.01)
        compare()
    # set_ changes storage on the same tensor. Replacing the field can also
    # install a different tensor with the same version counter as the old one.
    off.grids.fa_elec_coeffs.set_(torch.ones_like(off.grids.fa_elec_coeffs))
    compare()
    for val in (0.25, 0.75):
        off.grids = host.grids = replace(
            off.grids, fa_elec_coeffs=torch.full_like(off.grids.fa_elec_coeffs, val)
        )
        compare()
    off.grids.geometry.origin[0].add_(0.2)
    compare()
    for scorer in (off, host):
        scorer.set_rep_scale(0.375)
        scorer.set_pose_atom_state(
            torch.zeros(2, 2, dtype=torch.int64),
            torch.tensor([[1.0, -0.5], [0.2, 0.1]]),
            torch.tensor([[True, False], [False, True]]),
        )
    compare()
    for scorer in (off, host):
        scorer.set_pose_atom_state(None)
    compare()
    with torch.inference_mode():
        coeff = torch.ones_like(off.grids.fa_elec_coeffs)
        off.grids = host.grids = replace(off.grids, fa_elec_coeffs=coeff)
        compare()
        coeff.mul_(2)
        compare()


def test_grid_offload_inference_cache(rt7_mock_mps_grid):
    sc = GridScorer(
        _rt7_grid(), ["C"], torch.ones(1), device="cpu", dtype=torch.float32
    )
    src = sc.grids.fa_atr_coeffs
    with torch.inference_mode():
        copy = sc._mps_copy(3, src)
    assert sc._mps_copy(3, src) is copy
    assert not copy.is_inference()


def test_grid_float64_stays_on_host(rt7_mock_mps_grid):
    grids = _rt7_grid(torch.float64)
    # These two channels nearly cancel. Casting either grid to float32 loses
    # the small variation before the fused double-precision contraction.
    grids.fa_atr_coeffs.add_(2**26)
    grids.fa_elec_coeffs.fill_(-(2**26))
    charges = torch.ones(1)
    coords = torch.tensor([[[1.125, 1.25, 1.5]]])
    ref, sc = (
        GridScorer(
            grids, ["C"], charges, dtype=d, grid_dtype=torch.float64, device="cpu"
        )
        for d in (torch.float64, torch.float32)
    )
    for scorer in (ref, sc):
        assert scorer._mps is None
        assert scorer.grids.fa_atr_coeffs.dtype == torch.float64
        scorer._weights.fill_(1.0)
    e, g = ref.value_and_grad(coords.double())
    torch.testing.assert_close(
        sc.value_and_grad(coords), (e.float(), g.float()), atol=0, rtol=0
    )
    torch.testing.assert_close(sc(coords), e.float(), atol=0, rtol=0)
    torch.testing.assert_close(
        sc.grid_channels(coords), ref.grid_channels(coords.double()).float()
    )
    (g_autograd,) = torch.autograd.grad(sc(coords.requires_grad_()).sum(), coords)
    torch.testing.assert_close(g_autograd, g.float(), atol=0, rtol=0)
    assert not rt7_mock_mps_grid


def test_grid_offload_energy_calls_only_energy_op(rt7_mock_mps_grid, monkeypatch):
    sc = GridScorer(
        _rt7_grid(), ["C"], torch.ones(1), device="cpu", dtype=torch.float32
    )
    coords = torch.tensor([[[1.2, 1.4, 1.6]]])
    values, _ = sc.value_and_grad(coords)

    def unexpected_grad(*args):
        pytest.fail("energy-only grid scoring requested a gradient")

    monkeypatch.setattr(grid_scorer_module, "grid_score_atoms", unexpected_grad)
    monkeypatch.setattr(
        grid_scorer_module, "_ATOM_OPS", (grid_score_atoms_energy, unexpected_grad)
    )
    torch.testing.assert_close(sc(coords), values)


def test_grid_double_storage_water_scoring_and_live_heavy_upload(rt7_mock_mps_grid):
    # Minimal gridded water topology: one donor on atom 0, hydrogen on atom 1.
    # Only the five table fields are consumed; live receptor scoring is disabled.
    grid = _rt7_grid(torch.float64)
    coords = torch.tensor([[[0.1, 1.0, 1.0], [1.1, 1.0, 1.0]]])
    charges = torch.ones(2)
    tables = SimpleNamespace(
        n_ligand_atoms=2, _water_fields=LiveLKBallData._water_fields
    )
    tables.ligand_polar_atoms = torch.tensor([[0]])
    tables.ligand_water_kinds = torch.tensor([[[1, 0, 0, 0]]])
    tables.ligand_water_atoms = torch.tensor([[[[0, 1, -1]] * 4]])
    tables.ligand_water_is_ring = torch.zeros_like(tables.ligand_water_kinds)
    tables.to = lambda device, dtype: SimpleNamespace(
        **vars(tables),
        ligand_water_params=torch.zeros(1, 1, 4, 3, dtype=dtype, device=device),
    )
    sfxn = tmol.beta2016_score_function(device="cpu")
    grid = replace(
        grid,
        lk_ball=grid.fa_atr,
        lk_ball_water=grid.fa_sol,
        lk_bridge=grid.fa_sol,
        lk_ball_coeffs=grid.fa_atr_coeffs.clone(),
        lk_ball_water_coeffs=grid.fa_atr_coeffs.clone(),
        lk_bridge_coeffs=grid.fa_sol_coeffs,
        lk_ball_enabled=True,
        lk_ball_weights=torch.stack([sfxn.get_weight(t) for t in LK_BALL_SCORE_TYPES]),
    )

    def scorer(dt, gd):
        return GridScorer(
            grid,
            ["C", "C"],
            charges,
            score_function=sfxn,
            live_lk_ball=tables,
            lk_ball_grid=True,
            dtype=dt,
            grid_dtype=gd,
            device="cpu",
        )

    ref = scorer(torch.float64, torch.float64)
    mixed = scorer(torch.float32, torch.float64)
    expected = ref.value_and_grad(coords.double())
    torch.testing.assert_close(
        mixed.value_and_grad(coords), tuple(t.float() for t in expected)
    )
    torch.testing.assert_close(mixed(coords), expected[0].float())
    off = scorer(torch.float32, torch.float32)
    e = off(coords)
    off.grids = replace(off.grids, lk_ball_coeffs=off.grids.lk_ball_coeffs + 2)
    torch.testing.assert_close(off(coords), e + 4)
