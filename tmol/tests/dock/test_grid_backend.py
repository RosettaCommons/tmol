"""Docking gates for the rigid-receptor grid and live-term backend."""

from __future__ import annotations

import gc
import math
import re
from types import SimpleNamespace
import weakref

import attr
import pytest
import torch
from torch.testing import assert_close

from tmol import PoseStackBuilder
from tmol.dock import ExactBackend, GASchedule, GridBackend, run_docking
import tmol.dock.ga as ga_module
from tmol.dock.ga import LigandGeneLayout
from tmol.dock.ligand_dofs import build_ligand_docking_dofs
import tmol.dock.scoring_backend as scoring_backend_module
from tmol.dock.scoring_backend import ScoringBackend
from tmol.pose import repeat_pose_stack, select_blocks
from tmol.score import ScoreFunction
from tmol.score.gridscore._common import pack_variant_tables, variant_rows
from tmol.score.gridscore._movable import movable_pose_stack, resolve_ligand_block
from tmol.score.gridscore.grid import GridSet
from tmol.tests.ligand.complexes import find_ligand_block, load_target_pose

CUDA_AVAILABLE = torch.cuda.is_available()


def _exact_close(actual, expected, atol=0.0):
    assert_close(actual, expected, rtol=0.0, atol=atol)


def _assert_tensors_equal(actuals, expecteds):
    for a, e in zip(actuals, expecteds, strict=True):
        assert torch.equal(a, e)


def _ligand_coords(backend, pose_stack, ligand_block):
    atom_indices = backend._ligand_atom_indices(pose_stack, ligand_block)
    pose_indices = torch.arange(
        pose_stack.n_poses, dtype=torch.int64, device=pose_stack.coords.device
    )
    return pose_stack.coords[pose_indices[:, None], atom_indices]


def _get_minimizer(backend, pose, dofs=None, block=0):
    if dofs is None:
        dofs = build_ligand_docking_dofs(pose, block)
    _, minimizer = backend._objective_and_minimizer_for(
        pose, dofs, pose.coords.dtype, None
    )
    return minimizer


def _clone_grid_backend(
    case, ligand_block, kin_dtype, *, lk_ball_grid=None, param_db=None
):
    b = case.backend
    return GridBackend(
        b.grids,
        ligand_block,
        b.ligand_atom_types,
        b.ligand_charges,
        param_db=case.param_db if param_db is None else param_db,
        kin_dtype=kin_dtype,
        live_hbond=b.live_hbond,
        live_ligand_intra=b.live_ligand_intra,
        live_lk_ball=b.live_lk_ball,
        lk_ball_grid=b.lk_ball_grid if lk_ball_grid is None else lk_ball_grid,
    )


def _central_diff(x, eval_fn, step=1.0e-6):
    flat = x.detach().reshape(-1)
    assert flat.numel() > 0
    finite = torch.empty_like(flat)
    for col in range(flat.numel()):
        plus, minus = flat.clone(), flat.clone()
        plus[col] += step
        minus[col] -= step
        finite[col] = (
            eval_fn(plus.reshape_as(x), col) - eval_fn(minus.reshape_as(x), col)
        ) / (2.0 * step)
    return finite.reshape_as(x)


def _fresh_backend(case, ligand_block):
    backend = case.backend.for_ligand_block(ligand_block)
    backend._scorers = {}
    backend._minimizers = {}
    return backend


def _set_two_pose_atom_state(backend, pose, *, charge_bump=0.0, sync_scorer=False):
    scorer = backend._scorer(pose.device, pose.coords.dtype)
    types = scorer._type_table.repeat(2, 1)
    charges = scorer._charge_table.repeat(2, 1)
    if charge_bump:
        charges[1] += charge_bump
    backend._pose_atom_state = (
        types,
        charges,
        torch.ones_like(types, dtype=torch.bool),
    )
    if sync_scorer:
        scorer._set_tables(types, charges)


def _propose_genes(case, mutate, *, pose_first=False):
    genes = case.layout.genes_from_pose_stack(case.population)
    mutate(genes)
    if pose_first:
        pose = case.layout.pose_stack_from_genes(genes)
        return case.layout.raw_dofs_from_genes(genes), pose
    raw_dofs = case.layout.raw_dofs_from_genes(genes)
    return raw_dofs, case.layout.pose_stack_from_genes(genes)


def _run_cdk2_ga(
    reference,
    backend,
    *,
    generations=2,
    npool=4,
    maxiter=5,
    **kwargs,
):
    schedule = GASchedule(
        generations=generations,
        npool=npool,
        rmsdthreshold=0.0,
        pmut=0.2,
        maxiter=maxiter,
    )
    return run_docking(
        reference,
        backend,
        schedule=schedule,
        seed=20260822,
        **kwargs,
    )


def _scorer_and_coords(backend, pose, *, repeat=1):
    scorer = backend._scorer(pose.device, pose.coords.dtype)
    coords = scorer.live_ligand_intra.ligand_pose_stack.coords
    if repeat > 1:
        coords = coords.repeat(repeat, 1, 1)
    return scorer, coords


def _target_grid_backend(*, device=None, voxel_spacing=0.6, **kwargs):
    pose, db = load_target_pose() if device is None else load_target_pose(device=device)
    ligand = find_ligand_block(pose)
    backend = GridBackend.from_pose_stack(
        pose, ligand, db, voxel_spacing=voxel_spacing, **kwargs
    )
    return pose, db, ligand, backend


def _forbid(monkeypatch, obj, attr_name, msg):
    monkeypatch.setattr(obj, attr_name, lambda *a, **kw: pytest.fail(msg))


def _case_pose_and_db(case, device_name):
    if device_name == "cpu":
        return case.reference, case.param_db
    return load_target_pose(device=torch.device(device_name))


@pytest.fixture(params=["full_complex", "ligand_only"])
def grid_pose_case(cpu_grid_case, request):
    case = cpu_grid_case
    if request.param == "full_complex":
        return case
    population = movable_pose_stack(case.population, case.ligand_block)
    docking_dofs = build_ligand_docking_dofs(population, 0)
    return SimpleNamespace(
        backend=case.backend.for_ligand_block(0),
        population=population,
        ligand_block=0,
        docking_dofs=docking_dofs,
        layout=LigandGeneLayout.from_pose_stack(population, docking_dofs),
    )


def test_exact_live_lk_ball_differs_from_gridded_backend(cpu_grid_case):
    c = cpu_grid_case
    exact = GridBackend.from_pose_stack(
        c.reference,
        c.ligand_block,
        c.param_db,
        kin_dtype=torch.float64,
        lk_ball_grid=False,
    )
    assert exact.grids.lk_ball is None
    assert torch.any(exact.score(c.population) != c.backend.score(c.population))


def test_grid_backend_gridded_term_gradients_match_autograd_and_finite_difference(
    cpu_grid_case,
):
    case = cpu_grid_case
    coordinates = _ligand_coords(case.backend, case.population, case.ligand_block)
    differentiable = coordinates.clone().requires_grad_(True)
    autograd_energy = case.backend._score_ligand_coordinates(differentiable)
    autograd_energy.sum().backward()
    direct_energy, direct_gradient = (
        case.backend._score_ligand_coordinates_with_gradients(coordinates)
    )
    _exact_close(direct_energy, autograd_energy.detach(), 2.0e-12)
    _exact_close(direct_gradient, differentiable.grad, 2.0e-12)

    finite = _central_diff(
        coordinates[:1], lambda c, _: case.backend._score_ligand_coordinates(c)[0]
    )
    assert_close(direct_gradient[:1], finite, rtol=2.0e-5, atol=2.0e-5)


class _FullComplexGridBackend(ScoringBackend):
    """Legacy full-complex adapter used as the M6 numerical oracle."""

    def __init__(self, backend):
        self.backend = backend
        attrs = (
            "ligand_block",
            "sidechain_blocks",
            "set_ligand_variants",
            "apply_pose_variants",
            "set_metal_term",
            "rep_scale",
        )
        for name in attrs:
            setattr(self, name, getattr(backend, name))

    def score(self, pose_stack):
        return self.backend.score(pose_stack)

    def minimize(self, pose_stack, docking_dofs, **kwargs):
        return self.backend.minimize(pose_stack, docking_dofs, **kwargs)


def _assert_ligand_only_grid_ga_matches_full_complex(reference, backend, atol):
    full = _run_cdk2_ga(
        reference, _FullComplexGridBackend(backend), initialization="jitter"
    ).ga_result
    lig = _run_cdk2_ga(reference, backend, initialization="jitter").ga_result
    for actual, expected in (
        (lig.best_energy_history, full.best_energy_history),
        (lig.best_genes, full.best_genes),
        (lig.best_pose_stack.coords, full.best_pose_stack.coords),
    ):
        assert actual.numel() > 0
        _exact_close(actual, expected, atol)
    assert lig.pool.pose_stack.max_n_blocks == 1
    assert lig.pool.pose_stack.max_n_pose_atoms == len(backend.ligand_atom_types)
    assert lig.best_pose_stack.max_n_blocks == reference.max_n_blocks


def _check_ligand_only_grid_ga_cdk2(cpu_grid_case, device_name, kin_dtype, atol):
    reference, _ = _case_pose_and_db(cpu_grid_case, device_name)
    ligand_block = (
        cpu_grid_case.ligand_block
        if device_name == "cpu"
        else find_ligand_block(reference)
    )
    for lk_ball_grid in (True, False):
        backend = _clone_grid_backend(
            cpu_grid_case, ligand_block, kin_dtype, lk_ball_grid=lk_ball_grid
        )
        _assert_ligand_only_grid_ga_matches_full_complex(reference, backend, atol)


@pytest.mark.slow
def test_ligand_only_grid_ga_matches_full_complex_cdk2_fp64(cpu_grid_case):
    _check_ligand_only_grid_ga_cdk2(cpu_grid_case, "cpu", torch.float64, 1.0e-9)


@pytest.mark.slow
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires a CUDA device")
def test_ligand_only_grid_ga_matches_full_complex_cdk2_fp32(cpu_grid_case):
    # Tolerance 5e-3 covers fp32 kinforest reassociation + water log-sum-exp;
    # the fp64 gate above checks exact equivalence.
    _check_ligand_only_grid_ga_cdk2(cpu_grid_case, "cuda", torch.float32, 5.0e-3)


def test_lightweight_grid_dof_gradient_matches_finite_difference(grid_pose_case):
    case = grid_pose_case
    delta = [
        [0.11, -0.07, 0.05, 0.03, -0.02, 0.04],
        [-0.09, 0.08, -0.04, -0.02, 0.05, -0.03],
    ]
    raw_dofs, proposed = _propose_genes(
        case, lambda g: g[:2, :6].add_(torch.tensor(delta, dtype=g.dtype))
    )
    objective = scoring_backend_module._LightweightGridObjective(
        case.backend, proposed, case.docking_dofs, torch.float64, raw_dofs
    )
    ligand_node_count = 1 + proposed.n_poses * len(case.backend.ligand_atom_types)
    if proposed.max_n_blocks == 1:
        assert objective.forest.id.numel() == ligand_node_count
    else:
        assert objective.forest.id.numel() > ligand_node_count
    masked = objective.initial_masked_dofs.clone().requires_grad_(True)
    energies, analytic = objective.energy_and_gradient(masked)
    finite = _central_diff(
        masked,
        lambda m, col: objective.energy_and_gradient(m)[0][
            int(objective.segment_ids[col])
        ],
    )
    assert_close(analytic, finite, rtol=2.0e-5, atol=2.0e-5)
    assert energies.grad_fn is None and analytic.grad_fn is None


@pytest.mark.slow
def test_lightweight_grid_iteration_prefixes_are_monotone(cpu_grid_case):
    case = cpu_grid_case
    raw_dofs, pose_stack = _propose_genes(
        case,
        lambda g: g[:, :3].add_(torch.tensor([0.25, -0.15, 0.1], dtype=g.dtype)),
        pose_first=True,
    )
    energies = [case.backend.score(pose_stack)]
    for maxiter in range(1, 5):
        result = case.backend.minimize(
            pose_stack, case.docking_dofs, maxiter=maxiter, initial_raw_dofs=raw_dofs
        )
        energies.append(case.backend.score(result.pose_stack))
    history = torch.stack(energies)
    _exact_close(torch.minimum(history[1:], history[:-1]), history[1:], 1.0e-10)


@pytest.mark.slow
def test_grid_minimize_and_full_ga_cdk2_correctness(cpu_grid_case):
    case = cpu_grid_case
    raw_dofs, proposed = _propose_genes(
        case,
        lambda g: g[1, :2].add_(g.new_tensor([0.2, -0.1])),
        pose_first=True,
    )
    before = case.backend.score(proposed)
    minimized = case.backend.minimize(
        proposed, case.docking_dofs, maxiter=5, initial_raw_dofs=raw_dofs
    )
    after = case.backend.score(minimized.pose_stack)
    _exact_close(torch.minimum(after, before), after, 1.0e-8)

    result = _run_cdk2_ga(
        case.reference, case.backend, initialization="jitter"
    ).ga_result
    history = result.best_energy_history
    assert torch.all(history[1:] <= history[:-1] + 1.0e-8)
    assert torch.any(history[1:] < history[0] - 1.0e-8)
    assert torch.isfinite(result.pool.pose_stack.coords).all()

    native = _ligand_coords(case.backend, case.reference, case.ligand_block)[0]
    best = _ligand_coords(case.backend, result.best_pose_stack, case.ligand_block)[0]
    assert float(torch.sqrt(torch.mean(torch.sum((best - native) ** 2, dim=1)))) < 2.0


@pytest.mark.parametrize("explicit_bounds", [False, True])
def test_random_initial_placement_is_seeded_and_bounded(cpu_grid_case, explicit_bounds):
    case = cpu_grid_case
    population = repeat_pose_stack(case.reference, 16)
    docking_dofs = build_ligand_docking_dofs(population, case.ligand_block)
    layout = LigandGeneLayout.from_pose_stack(population, docking_dofs)
    heavy = layout.ligand_heavy_coords(population)[0]
    placement = ga_module.RandomPlacement()
    if explicit_bounds:
        centroid = heavy.mean(dim=0)
        bounds = torch.stack((centroid - 1.0, centroid + 1.0))
    else:
        pad = placement.pocket_padding_angstrom
        bounds = torch.stack((heavy.amin(dim=0) - pad, heavy.amax(dim=0) + pad))

    def initialize():
        return ga_module._random_initial_genes(
            layout,
            pocket_bounds=bounds if explicit_bounds else None,
            placement=placement,
            generator=torch.Generator().manual_seed(91),
        )

    genes = initialize()
    _exact_close(genes, initialize())
    assert torch.all(genes[:, 6:] > -math.pi) and torch.all(genes[:, 6:] <= math.pi)
    placed_centroids = layout.ligand_heavy_coords(
        layout.pose_stack_from_genes(genes)
    ).mean(dim=1)
    assert torch.all(placed_centroids >= bounds[0] - 1.0e-9)
    assert torch.all(placed_centroids <= bounds[1] + 1.0e-9)


@pytest.mark.parametrize("backend_kind", ["exact", "grid"])
@pytest.mark.parametrize(
    "device_name",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not CUDA_AVAILABLE, reason="requires a CUDA device"
            ),
        ),
    ],
)
def test_run_docking_returns_ranked_single_cdk2_output(
    cpu_grid_case, backend_kind, device_name
):
    dtype = torch.float64 if device_name == "cpu" else torch.float32
    reference, param_db = _case_pose_and_db(cpu_grid_case, device_name)
    ligand_block = find_ligand_block(reference)
    backend = (
        ExactBackend(ligand_block, param_db=param_db, kin_dtype=dtype)
        if backend_kind == "exact"
        else _clone_grid_backend(cpu_grid_case, ligand_block, dtype, param_db=param_db)
    )
    res = _run_cdk2_ga(reference, backend, generations=1, npool=2, maxiter=1)

    pool, best = res.ga_result.pool.pose_stack, res.best_pose_stack
    assert best.n_poses == 1
    assert pool.n_poses == 2
    assert res.best_energies.shape == (1,)
    assert res.best_genes.shape == (1, 8)
    assert res.ranked_energies.shape == (1, 2)
    assert res.ranked_genes.shape == (1, 2, 8)
    assert res.best_genes.device.type == device_name
    assert res.best_genes.dtype == dtype
    for t in (res.ranked_genes, res.ranked_energies, best.coords):
        assert torch.isfinite(t).all()
    assert torch.all(res.ranked_energies[:, 1:] >= res.ranked_energies[:, :-1])
    _exact_close(res.best_energies, res.ranked_energies[:, 0])
    _exact_close(res.best_genes, res.ranked_genes[:, 0])

    best_pool_coords = pool.coords[torch.argsort(res.ga_result.pool.energies)[:1]]
    search_block = 0 if backend_kind == "grid" else ligand_block
    if backend_kind == "grid":
        assert pool.max_n_blocks == 1
        assert best_pool_coords.shape[1] == len(backend.ligand_atom_types)
    arange = torch.arange(
        reference.block_type(0, ligand_block).n_atoms, device=reference.device
    )
    source = int(pool.block_coord_offset64[0, search_block]) + arange
    ligand_indices = int(reference.block_coord_offset64[0, ligand_block]) + arange
    expected_coords = reference.coords.clone()
    expected_coords[:, ligand_indices] = best_pool_coords[:, source]
    assert best.max_n_blocks == reference.max_n_blocks
    assert best.pdb_info is reference.pdb_info
    assert best.constraint_set is reference.constraint_set
    _exact_close(best.coords, expected_coords)


def test_ligand_is_found_by_name_block_or_atom_mask():
    reference, _ = load_target_pose()
    block = find_ligand_block(reference)
    name3 = reference.block_type(0, block).name3
    offset = int(reference.block_coord_offset64[0, block])
    atoms = torch.zeros(reference.coords.shape[1], dtype=torch.bool)
    atoms[offset : offset + reference.block_type(0, block).n_atoms] = True

    for ligand in (name3, block, atoms):
        assert resolve_ligand_block(reference, ligand) == block
    partial = atoms.clone()
    partial[offset] = False
    for msg, bad in (
        ("selects", "NOPE"),
        ("selects", reference.max_n_blocks + 5),
        ("selects", ~atoms),
        ("selects", torch.zeros_like(atoms)),
        ("all atoms of its block", partial),
        ("one entry per atom", torch.zeros(3, dtype=torch.bool)),
    ):
        with pytest.raises(ValueError, match=msg):
            resolve_ligand_block(reference, bad)


def test_shared_pocket_grids_match_per_ligand_grids():
    reference, param_db = load_target_pose()
    block = find_ligand_block(reference)
    alone = GridBackend.from_pose_stack(reference, block, param_db)
    pocket = GridBackend.pocket_grids(
        reference, block, param_db, atom_types=("CH1", "OH", *alone.ligand_atom_types)
    )
    fresh, fresh_db = load_target_pose()
    assert fresh.packed_block_types is not reference.packed_block_types
    assert not hasattr(fresh.packed_block_types, "elec_partial_charge")
    shared = GridBackend.from_pose_stack(fresh, block, fresh_db, grids=pocket)
    assert set(alone.grids.atom_type_names) < set(pocket.atom_type_names)
    assert_close(shared.score(fresh), alone.score(reference), rtol=1e-10, atol=1e-10)
    assert shared._scorer("cpu", torch.float64).grids is pocket.on(
        device="cpu", dtype=torch.float64
    )
    narrow = GridBackend.pocket_grids(reference, block, param_db, atom_types=("CH1",))
    with pytest.raises(ValueError, match="lack the ligand atom types"):
        GridBackend.from_pose_stack(reference, block, param_db, grids=narrow)


def test_default_pocket_grid_palette_includes_metal_bound_types(
    cdk2_pose_and_db, monkeypatch
):
    reference, param_db = cdk2_pose_and_db
    block = find_ligand_block(reference)
    ligand_types = {atom.atom_type for atom in reference.block_type(0, block).atoms}
    assert "Ont" not in ligand_types
    for attr_name, fn in (
        ("ligand_metal_atom_types", lambda *_: ("Ont",)),
        ("build_grid", lambda pose, atom_types, *a, **kw: atom_types),
    ):
        monkeypatch.setattr(scoring_backend_module, attr_name, fn)
    palette = GridBackend.pocket_grids(reference, block, param_db, device="cpu")
    assert set(palette) == ligand_types | {"Ont"}


def test_grid_minimize_lowers_every_energy_and_returns_consistent_genes(grid_pose_case):
    case = grid_pose_case

    def perturb(genes):
        genes[:, :6] += torch.tensor(
            [0.2, -0.1, 0.15, 0.08, -0.06, 0.04], dtype=genes.dtype
        )
        genes[:, 6:] += 0.2

    raw_dofs, proposed = _propose_genes(case, perturb)
    result = case.backend.minimize(
        proposed, case.docking_dofs, maxiter=30, initial_raw_dofs=raw_dofs
    )
    before, after = case.backend.score(proposed), case.backend.score(result.pose_stack)
    assert torch.all(after <= before + 1.0e-6) and torch.any(after < before - 1.0e-3)
    _exact_close(
        case.layout.pose_stack_from_genes(result.genes).coords,
        result.pose_stack.coords,
        1.0e-9,
    )


@pytest.mark.parametrize("per_pose_tables", [False, True])
def test_armijo_batch_matches_separate_trials(cpu_grid_case, per_pose_tables):
    case = cpu_grid_case
    pose = movable_pose_stack(case.population, case.ligand_block)
    pose.coords = pose.coords.clone()
    pose.coords[1, 0, 0] += 0.125
    backend = _fresh_backend(case, 0)
    if per_pose_tables:
        _set_two_pose_atom_state(backend, pose, charge_bump=0.5)
    dofs = build_ligand_docking_dofs(pose, 0)
    objective, minimizer = backend._objective_and_minimizer_for(
        pose, dofs, pose.coords.dtype, None
    )
    assert minimizer.pose_major == (not per_pose_tables)
    rows = [0, 1, 0, 1] if per_pose_tables else [0, 0, 1, 1]
    _exact_close(minimizer.objective.pose_stack.coords, pose.coords[rows])
    x = objective.initial_masked_dofs.reshape(2, -1)
    # Simulate reuse with changed bond lengths that are not minimized.
    objective.full_dofs[1:, 0].add_(0.01)
    minimizer.minimize(objective.full_dofs, x, 0)
    trials = torch.stack((x, x + 0.017), dim=1)
    energies, gradients = minimizer.lbfgs.evaluate(trials)
    for t in range(2):
        e, g = objective.energy_and_gradient(trials[:, t].reshape(-1))
        _exact_close(energies[:, t], e, 1e-12)
        _exact_close(gradients[:, t], g.reshape_as(x), 1e-12)
    stepped_x, stepped_f = minimizer.minimize(objective.full_dofs, x.clone(), 2)
    assert torch.isfinite(stepped_x).all() and torch.isfinite(stepped_f).all()


def test_minimizer_cache_invalidates_on_variant_and_block_type_changes(
    cpu_grid_case, torch_device
):
    case = cpu_grid_case

    def stack(poses):
        return PoseStackBuilder.from_poses(poses, device=torch_device)

    pose_single = stack([select_blocks(case.reference, [case.ligand_block])])
    backend = _fresh_backend(case, 0)
    dofs = build_ligand_docking_dofs(pose_single, 0)
    m1 = _get_minimizer(backend, pose_single, dofs)
    assert m1.pose_major
    _set_two_pose_atom_state(backend, pose_single, sync_scorer=True)
    m2 = _get_minimizer(backend, pose_single, dofs)
    assert m2 is not m1 and not m2.pose_major

    backend = _fresh_backend(case, 1)
    backend._pose_atom_state = None
    pose_a, pose_b = (
        select_blocks(case.reference, [i, case.ligand_block]) for i in (0, 2)
    )
    pose_uniform, pose_mixed = stack([pose_a, pose_a]), stack([pose_a, pose_b])
    m_uniform = _get_minimizer(backend, pose_uniform, block=1)
    assert m_uniform.pose_major
    bt = pose_mixed.block_type_ind
    assert not torch.equal(bt, bt[:1].expand_as(bt))
    m_mixed = _get_minimizer(backend, pose_mixed, block=1)
    assert m_mixed is not m_uniform and not m_mixed.pose_major


def test_grid_backend_reuse_after_block_reordering(cpu_grid_case, torch_device):
    case = cpu_grid_case
    pose = select_blocks(case.reference, [0, case.ligand_block, 2])
    chains = torch.arange(3)[None, :]
    pose = PoseStackBuilder.from_poses(
        [attr.evolve(pose, chain_id=chains.int(), chain_id64=chains)],
        device=torch_device,
    )
    backend = case.backend.for_ligand_block(1)
    expected = backend.score(pose)
    reordered = select_blocks(pose, [2, 1, 0])
    assert reordered.packed_block_types is pose.packed_block_types
    assert reordered.coords.shape == pose.coords.shape
    assert reordered.block_coord_offset64[0, 1] != pose.block_coord_offset64[0, 1]
    _exact_close(backend.score(reordered), expected, 1e-10)

    old_dofs = build_ligand_docking_dofs(pose, 1)
    new_dofs = build_ligand_docking_dofs(reordered, 1)
    backend.minimize(pose, old_dofs, maxiter=1)
    reused = backend.minimize(reordered, new_dofs, maxiter=1)

    old_minimizers = [weakref.ref(v[1]) for v in backend._minimizers.values()]
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        backend._minimizers.clear()
        assert all(ref() is None for ref in old_minimizers)
        fresh = backend.minimize(reordered, new_dofs, maxiter=1)
    finally:
        if gc_enabled:
            gc.enable()
    _exact_close(reused.pose_stack.coords, fresh.pose_stack.coords, 1e-10)
    _exact_close(reused.energies, fresh.energies, 1e-10)


def test_custom_weights_reach_live_intra_and_unversioned_lk_weights(tmp_path):
    pose, db, ligand, backend = _target_grid_backend()
    zero = ScoreFunction(db, device=pose.device)
    custom = GridBackend.from_pose_stack(
        pose, ligand, db, grids=backend.grids, score_function=zero, lk_ball_grid=False
    )
    assert custom.score(pose).item() == 0.0
    scorer, coords = _scorer_and_coords(custom, pose)
    assert torch.count_nonzero(scorer.value_and_grad(coords)[1]) == 0
    filename = tmp_path / "legacy.pt"
    backend.grids.save(filename)
    state = torch.load(filename, weights_only=True)
    assert state["lk_ball_enabled"]
    del state["lk_ball_weights"]
    torch.save(state, filename)
    reused = GridBackend.from_pose_stack(
        pose, ligand, db, grids=GridSet.load(filename), lk_ball_grid=True
    )
    with pytest.raises(ValueError, match="construction weights are missing"):
        reused.score(pose)


def test_value_only_grid_score_skips_ligand_backward(monkeypatch):
    pose, _, _, backend = _target_grid_backend()
    scorer, x = _scorer_and_coords(backend, pose, repeat=2)
    expected, grad = scorer.value_and_grad(x)
    _forbid(
        monkeypatch,
        torch.autograd,
        "grad",
        "value-only evaluation requested a ligand backward pass",
    )
    with torch.no_grad():
        _exact_close(scorer(x), expected)
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("sidechains", [(), (7,)])
def test_inference_first_grid_score_can_be_reused_for_gradients(sidechains):
    pose, db = load_target_pose()
    with torch.inference_mode():
        backend = GridBackend.from_pose_stack(
            pose,
            find_ligand_block(pose),
            db,
            flexible_residues=sidechains,
            voxel_spacing=0.6,
        )
        scorer, x = _scorer_and_coords(backend, pose, repeat=2)
        energy = scorer(x)
        expected, grad = scorer.value_and_grad(x)
    leaf = x.clone().requires_grad_()
    value = scorer(leaf)
    _exact_close(energy, expected)
    _exact_close(value, expected)
    assert_close(torch.autograd.grad(value.sum(), leaf)[0], grad)


def test_grid_backend_minimize_reuses_cached_objective_without_kinematics_rebuild(
    torch_device, monkeypatch
):
    pose, _, _, backend = _target_grid_backend(device=torch_device)
    search_pose, search_backend, _ = backend.search_view(pose)
    dofs = build_ligand_docking_dofs(search_pose, search_backend.ligand_block)

    first = search_backend.minimize(search_pose, dofs, maxiter=2)
    shifted = attr.evolve(search_pose, coords=search_pose.coords + 0.05)
    _forbid(
        monkeypatch,
        scoring_backend_module,
        "PoseStackKinematicsModule",
        "PoseStackKinematicsModule should not be rebuilt on cache hit",
    )
    second = search_backend.minimize(shifted, dofs, maxiter=2)
    assert (
        torch.isfinite(first.energies).all() and torch.isfinite(second.energies).all()
    )
    assert not torch.equal(first.pose_stack.coords, second.pose_stack.coords)


def _variant_backend(n_variants: int, device: torch.device) -> GridBackend:
    """A GridBackend holding only the per-block-type variant atom tables."""
    backend = object.__new__(GridBackend)
    backend.ligand_block = 1
    backend.movable_n_atoms = 5
    backend.live_hbond = backend.live_lk_ball = None
    backend._scorers = {}
    backend._pose_atom_state = backend._pose_intra_state = None
    backend._packed_ligand_variants = backend._ligand_variant_rows_cache = None
    backend.ligand_variants = {
        bt: scoring_backend_module.LigandVariantAtoms(
            local_atom=torch.tensor([0, bt, -1], device=device),
            grid_index=torch.arange(4, device=device) + bt,
            charges=torch.linspace(-1, 1, 4, device=device) * bt,
            grid_present=torch.arange(4, device=device) != bt % 4,
        )
        for bt in (2, 5, 7)[:n_variants]
    }
    return backend


def _variant_pose_stack(ligand_types, device):
    return SimpleNamespace(
        block_type_ind64=torch.tensor(
            [[0, t, 1] for t in ligand_types], dtype=torch.int64, device=device
        ),
        inter_residue_connections64=torch.zeros(
            (len(ligand_types), 3, 2, 2), dtype=torch.int64, device=device
        ),
        n_poses=len(ligand_types),
        device=device,
    )


@pytest.mark.parametrize(
    "n_variants, ligand_types, unknown",
    [
        (3, [5, 2, 7, 5], None),
        (2, [2, 2, 2], None),
        (1, [2], None),
        (3, [5, 3, 9], [3, 9]),
        (2, [2, -1], [-1]),
        (0, [4, 4], None),
    ],
)
def test_apply_pose_variants_gathers_per_pose_tables(
    n_variants, ligand_types, unknown, torch_device
):
    backend = _variant_backend(n_variants, torch_device)
    pose_stack = _variant_pose_stack(ligand_types, torch_device)
    expected_block_types = pose_stack.block_type_ind64.clone()
    if unknown is not None:
        message = f"ligand block types {unknown} have no variant atoms"
        for call in (backend.apply_pose_variants, backend.ligand_local_atom_map):
            with pytest.raises(ValueError, match=re.escape(message)):
                call(pose_stack)
        return

    for repeat in range(2):
        backend.apply_pose_variants(pose_stack)
        if not n_variants:
            assert backend._pose_atom_state is None
            assert backend._pose_intra_state is None
            assert backend.ligand_local_atom_map(pose_stack) is None
            return
        rows = [backend.ligand_variants[t] for t in ligand_types]
        expected_atoms = tuple(
            torch.stack([getattr(r, name) for r in rows])
            for name in ("grid_index", "charges", "grid_present")
        )
        local = torch.stack([r.local_atom for r in rows])
        if repeat == 0:
            addresses = [t.data_ptr() for t in backend._pose_atom_state]
        # Captured scorers read these by address, so a repeat rewrites them.
        assert [t.data_ptr() for t in backend._pose_atom_state] == addresses
        _assert_tensors_equal(backend._pose_atom_state, expected_atoms)
        assert torch.equal(backend.ligand_local_atom_map(pose_stack), local)
        bt, connections, index, present = backend._pose_intra_state
        assert torch.equal(connections, pose_stack.inter_residue_connections64)
        assert torch.equal(bt, expected_block_types)
        assert torch.equal(index[:, :3], local.clamp(min=0))
        assert torch.equal(
            index[:, 3:],
            torch.tensor([3, 4], device=torch_device).expand(len(rows), -1),
        )
        assert torch.equal(present[:, :3], local >= 0) and bool(present[:, 3:].all())


def test_apply_pose_variants_follows_replaced_variants_and_types(torch_device):
    backend = _variant_backend(2, torch_device)
    pose_stack = _variant_pose_stack([5], torch_device)
    backend.apply_pose_variants(pose_stack)
    replacement = _variant_backend(3, torch_device).ligand_variants
    backend.ligand_variants.clear()
    backend.ligand_variants[5] = replacement[7]
    backend.apply_pose_variants(pose_stack)
    assert torch.equal(backend._pose_atom_state[0][0], replacement[7].grid_index)
    pose_stack.block_type_ind64[0, 1] = 6
    with pytest.raises(ValueError, match=re.escape("ligand block types [6]")):
        backend.ligand_local_atom_map(pose_stack)


def test_pack_variant_tables_restacks_in_place_edits_and_rejects_bad_keys():
    rows = {2: (torch.tensor([1, 2]),), 5: (torch.tensor([3, 4]),)}
    packed = pack_variant_tables(rows)
    assert pack_variant_tables(rows, packed) is packed
    rows[5][0].add_(10)
    restacked = pack_variant_tables(rows, packed)
    assert restacked is not packed
    assert torch.equal(restacked.columns[0][1], torch.tensor([13, 14]))
    for bad in ({}, {-1: (torch.tensor([1]),)}):
        with pytest.raises(ValueError, match="variant"):
            pack_variant_tables(bad)
    with pytest.raises(TypeError, match="integer tensor"):
        variant_rows(packed, torch.tensor([2.0]), "rows")
    assert torch.equal(
        variant_rows(packed, torch.tensor([5, 2], dtype=torch.int32), "rows"),
        torch.tensor([1, 0]),
    )


def test_apply_pose_variants_accepts_inference_mode_block_types(torch_device):
    backend, expected = (_variant_backend(3, torch_device) for _ in range(2))
    expected.ligand_variants = backend.ligand_variants
    with torch.inference_mode():
        inference = _variant_pose_stack([7, 2, 7], torch_device)
    backend.apply_pose_variants(inference)
    expected.apply_pose_variants(_variant_pose_stack([7, 2, 7], torch_device))
    _assert_tensors_equal(backend._pose_atom_state, expected._pose_atom_state)
    assert backend._ligand_variant_rows_cache is None
    assert torch.equal(
        backend.ligand_local_atom_map(inference),
        expected.ligand_local_atom_map(inference),
    )


@pytest.mark.parametrize("grid_device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("default_device", ["cpu", "cuda:0"])
def test_grid_backend_respects_host_allocations_under_default_device(
    cpu_grid_case, default_device, grid_device
):
    if not CUDA_AVAILABLE and ("cuda" in default_device or "cuda" in grid_device):
        pytest.skip("CUDA is unavailable")
    c = cpu_grid_case
    expected = c.backend.score(c.reference)
    stack_fn = torch.overrides._get_current_function_mode_stack
    before_stack = list(stack_fn())
    with torch.device(default_device):
        backend = GridBackend.from_pose_stack(
            c.reference,
            c.ligand_block,
            c.param_db,
            kin_dtype=torch.float64,
            grid_device=grid_device,
            lk_ball_grid=True,
        )
        energy = backend.score(c.reference)
    assert list(stack_fn()) == before_stack
    assert_close(energy, expected, rtol=1e-5, atol=1e-5)
