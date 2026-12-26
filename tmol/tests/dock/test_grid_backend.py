"""Docking gates for the rigid-receptor grid and live-term backend."""

from __future__ import annotations

import math
import re
from types import SimpleNamespace

import pytest
import torch

import tmol.dock.ga as ga_module
import tmol.dock.scoring_backend as scoring_backend_module
from tmol.dock import ExactBackend, GASchedule, GridBackend, run_docking
from tmol.dock.ga import LigandGeneLayout
from tmol.dock.scoring_backend import ScoringBackend
from tmol.dock.ligand_dofs import build_ligand_docking_dofs
from tmol_core.pose.pose_stack import PoseStack
from tmol.pose import repeat_pose_stack
from tmol.score.gridscore._common import pack_variant_tables, variant_rows
from tmol.score.gridscore._movable import (
    resolve_ligand_block,
    movable_pose_stack,
)
from tmol.tests.ligand.complexes import (
    find_ligand_block,
    load_target_pose,
)

CUDA_AVAILABLE = torch.cuda.is_available()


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
    case = cpu_grid_case
    exact = GridBackend.from_pose_stack(
        case.reference,
        case.ligand_block,
        case.param_db,
        kin_dtype=torch.float64,
        lk_ball_grid=False,
    )
    assert exact.grids.lk_ball is None
    assert torch.any(
        exact.score(case.population) != case.backend.score(case.population)
    )


def test_grid_backend_gridded_term_gradients_match_autograd_and_finite_difference(
    cpu_grid_case,
):
    case = cpu_grid_case
    atom_indices = case.backend._ligand_atom_indices(case.population, case.ligand_block)
    pose_indices = torch.arange(case.population.n_poses, dtype=torch.int64)
    coordinates = case.population.coords[pose_indices[:, None], atom_indices]
    differentiable = coordinates.clone().requires_grad_(True)
    autograd_energy = case.backend._score_ligand_coordinates(differentiable)
    autograd_energy.sum().backward()
    direct_energy, direct_gradient = (
        case.backend._score_ligand_coordinates_with_gradients(coordinates)
    )
    torch.testing.assert_close(
        direct_energy, autograd_energy.detach(), rtol=0.0, atol=2.0e-12
    )
    torch.testing.assert_close(
        direct_gradient, differentiable.grad, rtol=0.0, atol=2.0e-12
    )

    step = 1.0e-6
    one_pose = coordinates[:1]
    finite = torch.empty_like(one_pose)
    for column in range(one_pose.numel()):
        plus = one_pose.clone().reshape(-1)
        minus = one_pose.clone().reshape(-1)
        plus[column] += step
        minus[column] -= step
        finite.reshape(-1)[column] = (
            case.backend._score_ligand_coordinates(plus.reshape_as(one_pose))[0]
            - case.backend._score_ligand_coordinates(minus.reshape_as(one_pose))[0]
        ) / (2.0 * step)
    finite_error = torch.max(torch.abs(direct_gradient[:1] - finite))
    print(f"gridded LK-ball Cartesian gradient max error={float(finite_error):.3e}")
    torch.testing.assert_close(direct_gradient[:1], finite, rtol=2.0e-5, atol=2.0e-5)


class _FullComplexGridBackend(ScoringBackend):
    """Legacy full-complex adapter used as the M6 numerical oracle.

    Keeps the base ``search_view`` (the uncompacted complex) so the GA searches
    the full complex, while scoring with the wrapped grid backend.
    """

    def __init__(self, backend):
        self.backend = backend
        self.ligand_block = backend.ligand_block
        self.sidechain_blocks = backend.sidechain_blocks

    def set_ligand_variants(self, variants, pose_stack):
        self.backend.set_ligand_variants(variants, pose_stack)

    def apply_pose_variants(self, pose_stack):
        self.backend.apply_pose_variants(pose_stack)

    def set_metal_term(self, pose_stack, weight):
        self.backend.set_metal_term(pose_stack, weight)

    def rep_scale(self, scale):
        return self.backend.rep_scale(scale)

    def score(self, pose_stack):
        return self.backend.score(pose_stack)

    def minimize(self, pose_stack, docking_dofs, **kwargs):
        return self.backend.minimize(pose_stack, docking_dofs, **kwargs)


def _assert_ligand_only_grid_ga_matches_full_complex(
    reference, ligand_block, backend, atol
):
    schedule = GASchedule(
        generations=2,
        npool=4,
        rmsdthreshold=0.0,
        pmut=0.2,
        maxiter=5,
    )
    full_complex = run_docking(
        reference,
        _FullComplexGridBackend(backend),
        schedule=schedule,
        seed=20260822,
        initialization="jitter",
    ).ga_result
    ligand_only = run_docking(
        reference, backend, schedule=schedule, seed=20260822, initialization="jitter"
    ).ga_result

    history_err = float(
        torch.max(
            torch.abs(
                ligand_only.best_energy_history - full_complex.best_energy_history
            )
        )
    )
    gene_err = float(
        torch.max(torch.abs(ligand_only.best_genes - full_complex.best_genes))
    )
    coord_err = float(
        torch.max(
            torch.abs(
                ligand_only.best_pose_stack.coords - full_complex.best_pose_stack.coords
            )
        )
    )
    print(
        "ligand-only vs full-complex grid GA "
        f"(lk_ball_grid={backend.lk_ball_grid}, {ligand_only.best_genes.dtype}): "
        f"max |dHistory|={history_err:.3e} max |dGene|={gene_err:.3e} "
        f"max |dCoord|={coord_err:.3e} A (atol={atol:.1e})"
    )
    torch.testing.assert_close(
        ligand_only.best_energy_history,
        full_complex.best_energy_history,
        rtol=0.0,
        atol=atol,
    )
    torch.testing.assert_close(
        ligand_only.best_genes,
        full_complex.best_genes,
        rtol=0.0,
        atol=atol,
    )
    torch.testing.assert_close(
        ligand_only.best_pose_stack.coords,
        full_complex.best_pose_stack.coords,
        rtol=0.0,
        atol=atol,
    )
    assert ligand_only.pool.pose_stack.max_n_blocks == 1
    assert ligand_only.pool.pose_stack.max_n_pose_atoms == len(
        backend.ligand_atom_types
    )
    assert ligand_only.best_pose_stack.max_n_blocks == reference.max_n_blocks


@pytest.mark.slow
def test_ligand_only_grid_ga_matches_full_complex_cdk2_fp64(cpu_grid_case):
    # Definitive equivalence gate. In double precision the ligand-only and
    # full-complex representations run the identical ligand kinematics + grid
    # scoring and this reproduces the full GA trajectory to machine precision
    # (measured max |dHistory|=|dGene|=|dCoord|=0 in job 16255846).
    case = cpu_grid_case
    for lk_ball_grid in (True, False):
        backend = GridBackend(
            case.backend.grids,
            case.ligand_block,
            case.backend.ligand_atom_types,
            case.backend.ligand_charges,
            param_db=case.param_db,
            kin_dtype=torch.float64,
            live_hbond=case.backend.live_hbond,
            live_ligand_intra=case.backend.live_ligand_intra,
            live_lk_ball=case.backend.live_lk_ball,
            lk_ball_grid=lk_ball_grid,
        )
        _assert_ligand_only_grid_ga_matches_full_complex(
            case.reference, case.ligand_block, backend, 1.0e-9
        )


@pytest.mark.slow
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires a CUDA device")
def test_ligand_only_grid_ga_matches_full_complex_cdk2_fp32(cpu_grid_case):
    # Single precision cannot reproduce the fp64 bit-equivalence above (that test
    # measures max |dCoord|=0 for both lk_ball modes): the two representations
    # fold the ligand through different kinforest node orderings, so fp32
    # reassociation alone perturbs coordinates. With gridded lk_ball the water
    # softmax/softmin (log-sum-exp) amplifies that reassociation to ~3.3e-3 A
    # (measured max |dCoord|=3.29e-3, |dGene|=1.36e-3, |dHistory|=3.49e-4 in job
    # 16257651; the live path is ~5e-4 A) -- still negligible versus any
    # docking-relevant scale. The tolerance reflects that measured fp32
    # reassociation with margin; the fp64 test above is the actual
    # mathematical-equivalence gate. A GA selection flip would diverge by O(0.1-1
    # A) and still fail this bound loudly.
    case = cpu_grid_case
    reference, _ = load_target_pose(device=torch.device("cuda"))
    ligand_block = find_ligand_block(reference)
    for lk_ball_grid in (True, False):
        backend = GridBackend(
            case.backend.grids,
            ligand_block,
            case.backend.ligand_atom_types,
            case.backend.ligand_charges,
            param_db=case.param_db,
            kin_dtype=torch.float32,
            live_hbond=case.backend.live_hbond,
            live_ligand_intra=case.backend.live_ligand_intra,
            live_lk_ball=case.backend.live_lk_ball,
            lk_ball_grid=lk_ball_grid,
        )
        # The live ligand-intra energy adds more terms to the fp32 energy total,
        # so its fp32 reassociation in the energy history now reaches ~2.4e-3
        # (measured |dHistory|=2.42e-3 for the live mode); the gridded mode's
        # water log-sum-exp already sat near that scale. Both get 5e-3, which the
        # fp64 bit-identical test above (max |dCoord|=0) confirms is pure fp32
        # reassociation, not divergence. A GA selection flip would diverge by
        # O(0.1-1 A) and still fail this bound loudly.
        _assert_ligand_only_grid_ga_matches_full_complex(
            reference,
            ligand_block,
            backend,
            5.0e-3,
        )


def test_lightweight_grid_dof_gradient_matches_finite_difference(grid_pose_case):
    case = grid_pose_case
    genes = case.layout.genes_from_pose_stack(case.population)
    genes[0, :6] += torch.tensor(
        [0.11, -0.07, 0.05, 0.03, -0.02, 0.04], dtype=genes.dtype
    )
    genes[1, :6] += torch.tensor(
        [-0.09, 0.08, -0.04, -0.02, 0.05, -0.03], dtype=genes.dtype
    )
    raw_dofs = case.layout.raw_dofs_from_genes(genes)
    proposed = case.layout.pose_stack_from_genes(genes)
    objective = scoring_backend_module._LightweightGridObjective(
        case.backend,
        proposed,
        case.docking_dofs,
        torch.float64,
        raw_dofs,
    )
    # Each representation uses its complete, valid kinforest, detached from
    # autograd. Only the full complex includes frozen receptor nodes.
    ligand_node_count = 1 + proposed.n_poses * len(case.backend.ligand_atom_types)
    if proposed.max_n_blocks == 1:
        assert objective.forest.id.numel() == ligand_node_count
    else:
        assert objective.forest.id.numel() > ligand_node_count
    masked = objective.initial_masked_dofs.clone().requires_grad_(True)
    energies, analytic = objective.energy_and_gradient(masked)
    finite = torch.empty_like(analytic)
    step = 1.0e-6
    for column in range(masked.numel()):
        plus = masked.detach().clone()
        minus = masked.detach().clone()
        plus[column] += step
        minus[column] -= step
        segment = int(objective.segment_ids[column])
        finite[column] = (
            objective.energy_and_gradient(plus)[0][segment]
            - objective.energy_and_gradient(minus)[0][segment]
        ) / (2.0 * step)

    max_error = torch.max(torch.abs(analytic - finite))
    print(f"grid freed-DOF gradient max error={float(max_error):.3e}")
    torch.testing.assert_close(analytic, finite, rtol=2.0e-5, atol=2.0e-5)
    assert energies.grad_fn is None
    assert analytic.grad_fn is None


class _GridPoseObjective(torch.nn.Module):
    """Gather one ligand block and score it against a shared receptor grid."""

    def __init__(
        self,
        backend,
        pose_stack: PoseStack,
        ligand_block: int,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.n_poses = pose_stack.n_poses
        self.pose_indices = torch.arange(
            pose_stack.n_poses, dtype=torch.int64, device=pose_stack.device
        )
        self.atom_indices = backend._movable_atom_indices(pose_stack, ligand_block)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        ligand_coordinates = coordinates[self.pose_indices[:, None], self.atom_indices]
        return self.backend._score_ligand_coordinates(ligand_coordinates)


@pytest.mark.slow
def test_lightweight_grid_iteration_prefixes_are_monotone(cpu_grid_case):
    case = cpu_grid_case
    genes = case.layout.genes_from_pose_stack(case.population)
    genes[:, :3] += torch.tensor([0.25, -0.15, 0.1], dtype=genes.dtype)
    pose_stack = case.layout.pose_stack_from_genes(genes)
    raw_dofs = case.layout.raw_dofs_from_genes(genes)
    energies = [case.backend.score(pose_stack)]
    for maxiter in range(1, 5):
        result = case.backend.minimize(
            pose_stack,
            case.docking_dofs,
            maxiter=maxiter,
            initial_raw_dofs=raw_dofs,
        )
        energies.append(case.backend.score(result.pose_stack))
    history = torch.stack(energies)
    torch.testing.assert_close(
        torch.minimum(history[1:], history[:-1]),
        history[1:],
        rtol=0.0,
        atol=1.0e-10,
    )


@pytest.mark.slow
def test_grid_minimize_and_full_ga_cdk2_correctness(cpu_grid_case):
    case = cpu_grid_case
    genes = case.layout.genes_from_pose_stack(case.population)
    genes[1, 0] += 0.2
    genes[1, 1] -= 0.1
    proposed = case.layout.pose_stack_from_genes(genes)
    raw_dofs = case.layout.raw_dofs_from_genes(genes)
    before = case.backend.score(proposed)
    minimized = case.backend.minimize(
        proposed,
        case.docking_dofs,
        maxiter=5,
        initial_raw_dofs=raw_dofs,
    )
    after = case.backend.score(minimized.pose_stack)
    torch.testing.assert_close(
        torch.minimum(after, before), after, rtol=0.0, atol=1.0e-8
    )

    result = run_docking(
        case.reference,
        case.backend,
        schedule=GASchedule(
            generations=2,
            npool=4,
            rmsdthreshold=0.0,
            pmut=0.2,
            maxiter=5,
        ),
        seed=20260822,
        initialization="jitter",
    ).ga_result
    history = result.best_energy_history
    assert torch.all(history[1:] <= history[:-1] + 1.0e-8)
    assert torch.any(history[1:] < history[0] - 1.0e-8)
    assert torch.isfinite(result.pool.pose_stack.coords).all()

    native_indices = case.backend._ligand_atom_indices(
        case.reference, case.ligand_block
    )
    best_indices = case.backend._ligand_atom_indices(
        result.best_pose_stack, case.ligand_block
    )
    native = case.reference.coords[0, native_indices[0]]
    best = result.best_pose_stack.coords[0, best_indices[0]]
    atom_rms = torch.sqrt(torch.mean(torch.sum((best - native) ** 2, dim=1)))
    print(
        "cdk2 grid GA: history="
        f"{history.detach().cpu().tolist()} native-start atom-RMS="
        f"{float(atom_rms):.6f} A"
    )
    assert float(atom_rms) < 2.0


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
        bounds = torch.stack(
            (
                heavy.amin(dim=0) - placement.pocket_padding_angstrom,
                heavy.amax(dim=0) + placement.pocket_padding_angstrom,
            )
        )

    def initialize():
        return ga_module._random_initial_genes(
            layout,
            pocket_bounds=bounds if explicit_bounds else None,
            placement=placement,
            generator=torch.Generator().manual_seed(91),
        )

    genes = initialize()
    torch.testing.assert_close(genes, initialize(), rtol=0.0, atol=0.0)
    assert torch.all(genes[:, 6:] > -math.pi)
    assert torch.all(genes[:, 6:] <= math.pi)
    placed = layout.pose_stack_from_genes(genes)
    placed_centroids = layout.ligand_heavy_coords(placed).mean(dim=1)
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
                not torch.cuda.is_available(), reason="requires a CUDA device"
            ),
        ),
    ],
)
def test_run_docking_returns_ranked_single_cdk2_output(
    cpu_grid_case, backend_kind, device_name
):
    case = cpu_grid_case
    device = torch.device(device_name)
    dtype = torch.float64 if device_name == "cpu" else torch.float32
    if device_name == "cpu":
        reference, param_db = case.reference, case.param_db
    else:
        reference, param_db = load_target_pose(device=device)
    ligand_block = find_ligand_block(reference)
    if backend_kind == "exact":
        backend = ExactBackend(ligand_block, param_db=param_db, kin_dtype=dtype)
    else:
        backend = GridBackend(
            case.backend.grids,
            ligand_block,
            case.backend.ligand_atom_types,
            case.backend.ligand_charges,
            param_db=param_db,
            kin_dtype=dtype,
            live_hbond=case.backend.live_hbond,
            live_lk_ball=case.backend.live_lk_ball,
            live_ligand_intra=case.backend.live_ligand_intra,
            lk_ball_grid=case.backend.lk_ball_grid,
        )
    schedule = GASchedule(
        generations=1,
        npool=2,
        rmsdthreshold=0.0,
        pmut=0.2,
        maxiter=1,
    )
    result = run_docking(reference, backend, schedule=schedule, seed=20260822)

    assert result.best_pose_stack.n_poses == 1
    assert result.ga_result.pool.pose_stack.n_poses == schedule.npool
    assert result.best_energies.shape == (1,)
    assert result.best_genes.shape == (1, 8)
    assert result.ranked_energies.shape == (1, schedule.npool)
    assert result.ranked_genes.shape == (1, schedule.npool, 8)
    assert result.best_genes.device.type == device_name
    assert result.best_genes.dtype == dtype
    assert torch.isfinite(result.ranked_genes).all()
    assert torch.isfinite(result.ranked_energies).all()
    assert torch.isfinite(result.best_pose_stack.coords).all()
    assert torch.all(result.ranked_energies[:, 1:] >= result.ranked_energies[:, :-1])
    torch.testing.assert_close(
        result.best_energies, result.ranked_energies[:, 0], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        result.best_genes, result.ranked_genes[:, 0], rtol=0.0, atol=0.0
    )
    best_index = torch.argsort(result.ga_result.pool.energies)[:1]
    pool = result.ga_result.pool.pose_stack
    best_pool_coords = pool.coords[best_index]
    # Whatever pose a backend searches on, the result is the reference complex
    # with the searched ligand's coordinates copied in and nothing else touched.
    search_ligand_block = 0 if backend_kind == "grid" else ligand_block
    if backend_kind == "grid":
        assert pool.max_n_blocks == 1
        assert best_pool_coords.shape[1] == len(backend.ligand_atom_types)
    n_ligand_atoms = reference.block_type(0, ligand_block).n_atoms
    source = int(pool.block_coord_offset64[0, search_ligand_block]) + torch.arange(
        n_ligand_atoms, device=reference.device
    )
    ligand_indices = int(
        reference.block_coord_offset64[0, ligand_block]
    ) + torch.arange(n_ligand_atoms, device=reference.device)
    expected_coords = reference.coords.clone()
    expected_coords[:, ligand_indices] = best_pool_coords[:, source]
    assert result.best_pose_stack.max_n_blocks == reference.max_n_blocks
    assert result.best_pose_stack.pdb_info is reference.pdb_info
    assert result.best_pose_stack.constraint_set is reference.constraint_set
    torch.testing.assert_close(
        result.best_pose_stack.coords,
        expected_coords,
        rtol=0.0,
        atol=0.0,
    )


def test_ligand_is_found_by_name_block_or_atom_mask():
    reference, _ = load_target_pose()
    block = find_ligand_block(reference)
    name3 = reference.block_type(0, block).name3
    offset = int(reference.block_coord_offset64[0, block])
    n_atoms = reference.block_type(0, block).n_atoms
    atoms = torch.zeros(reference.coords.shape[1], dtype=torch.bool)
    atoms[offset : offset + n_atoms] = True

    for ligand in (name3, block, atoms):
        assert resolve_ligand_block(reference, ligand) == block
    partial = atoms.clone()
    partial[offset] = False
    for bad in ("NOPE", reference.max_n_blocks + 5, ~atoms, torch.zeros_like(atoms)):
        with pytest.raises(ValueError, match="selects"):
            resolve_ligand_block(reference, bad)
    with pytest.raises(ValueError, match="all atoms of its block"):
        resolve_ligand_block(reference, partial)
    with pytest.raises(ValueError, match="one entry per atom"):
        resolve_ligand_block(reference, torch.zeros(3, dtype=torch.bool))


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
    torch.testing.assert_close(
        shared.score(fresh), alone.score(reference), rtol=1e-10, atol=1e-10
    )
    # Backends sharing grids share one device copy of them.
    assert shared._scorer("cpu", torch.float64).grids is pocket.on(
        device="cpu", dtype=torch.float64
    )

    narrow = GridBackend.pocket_grids(reference, block, param_db, atom_types=("CH1",))
    with pytest.raises(ValueError, match="lack the ligand atom types"):
        GridBackend.from_pose_stack(reference, block, param_db, grids=narrow)


def test_default_pocket_grid_palette_includes_metal_bound_types(
    cdk2_pose_and_db, monkeypatch
):
    import tmol.dock.scoring_backend as backend_module

    reference, param_db = cdk2_pose_and_db
    block = find_ligand_block(reference)
    ligand_types = {atom.atom_type for atom in reference.block_type(0, block).atoms}
    assert "Ont" not in ligand_types
    monkeypatch.setattr(backend_module, "ligand_metal_atom_types", lambda *_: ("Ont",))
    monkeypatch.setattr(
        backend_module,
        "build_grid",
        lambda pose, atom_types, *args, **kwargs: atom_types,
    )
    palette = GridBackend.pocket_grids(reference, block, param_db, device="cpu")
    assert set(palette) == ligand_types | {"Ont"}


def test_grid_minimize_lowers_every_energy_and_returns_consistent_genes(
    grid_pose_case,
):
    case = grid_pose_case
    genes = case.layout.genes_from_pose_stack(case.population)
    genes[:, :6] += torch.tensor(
        [0.2, -0.1, 0.15, 0.08, -0.06, 0.04], dtype=genes.dtype
    )
    genes[:, 6:] += 0.2
    raw_dofs = case.layout.raw_dofs_from_genes(genes)
    proposed = case.layout.pose_stack_from_genes(genes)

    result = case.backend.minimize(
        proposed, case.docking_dofs, maxiter=30, initial_raw_dofs=raw_dofs
    )

    before, after = case.backend.score(proposed), case.backend.score(result.pose_stack)
    assert torch.all(after <= before + 1.0e-6) and torch.any(after < before - 1.0e-3)
    rebuilt = case.layout.pose_stack_from_genes(result.genes)
    torch.testing.assert_close(
        rebuilt.coords, result.pose_stack.coords, rtol=0.0, atol=1.0e-9
    )


@pytest.mark.parametrize("per_pose_tables", [False, True])
def test_armijo_batch_matches_separate_trials(cpu_grid_case, per_pose_tables):
    # Use distinct coordinates, grid chemistry and fixed DOFs so an incorrect
    # flatten, table lookup or repeat cannot pass by symmetry.
    case = cpu_grid_case
    pose = movable_pose_stack(case.population, case.ligand_block)
    pose.coords = pose.coords.clone()
    pose.coords[1, 0, 0] += 0.125
    backend = case.backend.for_ligand_block(0)
    backend._scorers = {}
    backend._minimizers = {}
    if per_pose_tables:
        scorer = backend._scorer(pose.device, pose.coords.dtype)
        types = scorer._type_table.repeat(2, 1)
        charges = scorer._charge_table.repeat(2, 1)
        charges[1] += 0.5
        backend._pose_atom_state = (
            types,
            charges,
            torch.ones_like(types, dtype=torch.bool),
        )
    dofs = build_ligand_docking_dofs(pose, 0)
    objective, minimizer = backend._objective_and_minimizer_for(
        pose, dofs, pose.coords.dtype, None
    )
    assert minimizer.pose_major == (not per_pose_tables)
    rows = [0, 1, 0, 1] if per_pose_tables else [0, 0, 1, 1]
    torch.testing.assert_close(
        minimizer.objective.pose_stack.coords, pose.coords[rows], rtol=0, atol=0
    )
    x = objective.initial_masked_dofs.reshape(2, -1)
    # Simulate reuse with changed bond lengths that are not minimized.
    objective.full_dofs[1:, 0].add_(0.01)
    minimizer.minimize(objective.full_dofs, x, 0)
    trials = torch.stack((x, x + 0.017), dim=1)
    energies, gradients = minimizer.lbfgs.evaluate(trials)
    for t in range(2):
        e, g = objective.energy_and_gradient(trials[:, t].reshape(-1))
        torch.testing.assert_close(energies[:, t], e, rtol=0, atol=1e-12)
        torch.testing.assert_close(gradients[:, t], g.reshape_as(x), rtol=0, atol=1e-12)
    # Also exercise compiled lbfgs_update steps on both pose-major and transposed layouts.
    stepped_x, stepped_f = minimizer.minimize(objective.full_dofs, x.clone(), 2)
    assert torch.isfinite(stepped_x).all()
    assert torch.isfinite(stepped_f).all()


def test_minimizer_cache_invalidates_on_variant_and_block_type_changes(
    cpu_grid_case, torch_device
):
    from tmol import PoseStackBuilder
    from tmol.pose import select_blocks

    case = cpu_grid_case
    pose_single = PoseStackBuilder.from_poses(
        [select_blocks(case.reference, [case.ligand_block])], device=torch_device
    )
    backend = case.backend.for_ligand_block(0)
    backend._scorers = {}
    backend._minimizers = {}
    dofs = build_ligand_docking_dofs(pose_single, 0)

    # First call caches pose_major=True with no ligand variants.
    _, m1 = backend._objective_and_minimizer_for(
        pose_single, dofs, pose_single.coords.dtype, None
    )
    assert m1.pose_major

    # Switching on per-pose tables must invalidate the cached pose-major minimizer.
    scorer = backend._scorer(pose_single.device, pose_single.coords.dtype)
    types = scorer._type_table.repeat(2, 1)
    charges = scorer._charge_table.repeat(2, 1)
    backend._pose_atom_state = (
        types,
        charges,
        torch.ones_like(types, dtype=torch.bool),
    )
    scorer._set_tables(types, charges)
    _, m2 = backend._objective_and_minimizer_for(
        pose_single, dofs, pose_single.coords.dtype, None
    )
    assert m2 is not m1
    assert not m2.pose_major

    # Switching from uniform to non-uniform block_type_ind on a 2-pose stack
    # (different receptor block 0, same ligand block 1) must not reuse the
    # pose-major minimizer.
    backend = case.backend.for_ligand_block(1)
    backend._scorers = {}
    backend._minimizers = {}
    backend._pose_atom_state = None
    pose_a = select_blocks(case.reference, [0, case.ligand_block])
    pose_b = select_blocks(case.reference, [2, case.ligand_block])
    pose_uniform = PoseStackBuilder.from_poses([pose_a, pose_a], device=torch_device)
    pose_mixed = PoseStackBuilder.from_poses([pose_a, pose_b], device=torch_device)
    dofs_u = build_ligand_docking_dofs(pose_uniform, 1)
    dofs_m = build_ligand_docking_dofs(pose_mixed, 1)
    _, m_uniform = backend._objective_and_minimizer_for(
        pose_uniform, dofs_u, pose_uniform.coords.dtype, None
    )
    assert m_uniform.pose_major
    assert not torch.equal(
        pose_mixed.block_type_ind,
        pose_mixed.block_type_ind[:1].expand_as(pose_mixed.block_type_ind),
    )
    _, m_mixed = backend._objective_and_minimizer_for(
        pose_mixed, dofs_m, pose_mixed.coords.dtype, None
    )
    assert m_mixed is not m_uniform
    assert not m_mixed.pose_major


def test_grid_backend_reuse_after_block_reordering(cpu_grid_case, torch_device):
    import attr
    from tmol import PoseStackBuilder
    from tmol.pose import select_blocks

    case = cpu_grid_case
    pose = select_blocks(case.reference, [0, case.ligand_block, 2])
    chains = torch.arange(3)[None, :]
    pose = attr.evolve(pose, chain_id=chains.int(), chain_id64=chains)
    pose = PoseStackBuilder.from_poses([pose], device=torch_device)
    backend = case.backend.for_ligand_block(1)
    expected = backend.score(pose)
    reordered = select_blocks(pose, [2, 1, 0])
    assert reordered.packed_block_types is pose.packed_block_types
    assert reordered.coords.shape == pose.coords.shape
    assert reordered.block_coord_offset64[0, 1] != pose.block_coord_offset64[0, 1]
    torch.testing.assert_close(backend.score(reordered), expected, rtol=0, atol=1e-10)

    old_dofs = build_ligand_docking_dofs(pose, 1)
    new_dofs = build_ligand_docking_dofs(reordered, 1)
    backend.minimize(pose, old_dofs, maxiter=1)
    reused = backend.minimize(reordered, new_dofs, maxiter=1)
    import gc
    import weakref

    old_minimizers = [weakref.ref(value[1]) for value in backend._minimizers.values()]
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        backend._minimizers.clear()
        assert all(reference() is None for reference in old_minimizers)
        fresh = backend.minimize(reordered, new_dofs, maxiter=1)
    finally:
        if gc_enabled:
            gc.enable()
    torch.testing.assert_close(
        reused.pose_stack.coords, fresh.pose_stack.coords, rtol=0, atol=1e-10
    )
    torch.testing.assert_close(reused.energies, fresh.energies, rtol=0, atol=1e-10)


def test_custom_weights_reach_live_intra_and_unversioned_lk_weights(tmp_path):
    from tmol.score import ScoreFunction
    from tmol.score.gridscore.grid import GridSet

    pose, db = load_target_pose()
    ligand = find_ligand_block(pose)
    backend = GridBackend.from_pose_stack(pose, ligand, db, voxel_spacing=0.6)
    zero = ScoreFunction(db, device=pose.device)
    custom = GridBackend.from_pose_stack(
        pose,
        ligand,
        db,
        grids=backend.grids,
        score_function=zero,
        lk_ball_grid=False,
    )
    assert custom.score(pose).item() == 0.0
    scorer = custom._scorer(pose.device, pose.coords.dtype)
    coords = scorer.live_ligand_intra.ligand_pose_stack.coords
    assert torch.count_nonzero(scorer.value_and_grad(coords)[1]) == 0
    filename = tmp_path / "legacy.pt"
    backend.grids.save(filename)
    state = torch.load(filename, weights_only=True)
    assert state["lk_ball_enabled"]
    del state["lk_ball_weights"]
    torch.save(state, filename)
    legacy = GridSet.load(filename)
    reused = GridBackend.from_pose_stack(
        pose, ligand, db, grids=legacy, lk_ball_grid=True
    )
    with pytest.raises(ValueError, match="construction weights are missing"):
        reused.score(pose)


def test_value_only_grid_score_skips_ligand_backward(monkeypatch):
    pose, db = load_target_pose()
    backend = GridBackend.from_pose_stack(
        pose, find_ligand_block(pose), db, voxel_spacing=0.6
    )
    scorer = backend._scorer(pose.device, pose.coords.dtype)
    x = scorer.live_ligand_intra.ligand_pose_stack.coords.repeat(2, 1, 1)
    expected, grad = scorer.value_and_grad(x)

    def unexpected(*args, **kwargs):
        raise AssertionError("value-only evaluation requested a ligand backward pass")

    monkeypatch.setattr(torch.autograd, "grad", unexpected)
    with torch.no_grad():
        torch.testing.assert_close(scorer(x), expected, rtol=0, atol=0)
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
        scorer = backend._scorer(pose.device, pose.coords.dtype)
        x = scorer.live_ligand_intra.ligand_pose_stack.coords.repeat(2, 1, 1)
        energy = scorer(x)
        expected, grad = scorer.value_and_grad(x)
    leaf = x.clone().requires_grad_()
    value = scorer(leaf)
    torch.testing.assert_close(energy, expected, rtol=0, atol=0)
    torch.testing.assert_close(value, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(value.sum(), leaf)[0], grad)


def test_grid_backend_minimize_reuses_cached_objective_without_kinematics_rebuild(
    torch_device, monkeypatch
):
    import attr
    import tmol.dock.scoring_backend as scoring_backend

    pose, db = load_target_pose(device=torch_device)
    ligand = find_ligand_block(pose)
    backend = GridBackend.from_pose_stack(pose, ligand, db, voxel_spacing=0.6)
    search_pose, search_backend, _ = backend.search_view(pose)
    dofs = build_ligand_docking_dofs(search_pose, search_backend.ligand_block)

    first = search_backend.minimize(search_pose, dofs, maxiter=2)
    shifted = attr.evolve(search_pose, coords=search_pose.coords + 0.05)

    def fail_kin_module(*args, **kwargs):
        raise AssertionError(
            "PoseStackKinematicsModule should not be rebuilt on cache hit"
        )

    monkeypatch.setattr(scoring_backend, "PoseStackKinematicsModule", fail_kin_module)
    second = search_backend.minimize(shifted, dofs, maxiter=2)
    assert torch.isfinite(first.energies).all()
    assert torch.isfinite(second.energies).all()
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
        block_type: scoring_backend_module.LigandVariantAtoms(
            local_atom=torch.tensor([0, block_type, -1], device=device),
            grid_index=torch.arange(4, device=device) + block_type,
            charges=torch.linspace(-1, 1, 4, device=device) * block_type,
            grid_present=torch.arange(4, device=device) != block_type % 4,
        )
        for block_type in (2, 5, 7)[:n_variants]
    }
    return backend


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
    block_types = torch.tensor(
        [[0, t, 1] for t in ligand_types], dtype=torch.int64, device=torch_device
    )
    pose_stack = SimpleNamespace(
        block_type_ind64=block_types,
        inter_residue_connections64=torch.zeros(
            (len(ligand_types), 3, 2, 2), dtype=torch.int64, device=torch_device
        ),
        n_poses=len(ligand_types),
        device=torch_device,
    )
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
        for actual, expected in zip(backend._pose_atom_state, expected_atoms):
            assert torch.equal(actual, expected)
        assert torch.equal(backend.ligand_local_atom_map(pose_stack), local)
        bt, connections, index, present = backend._pose_intra_state
        assert torch.equal(connections, pose_stack.inter_residue_connections64)
        assert torch.equal(bt, block_types)
        assert torch.equal(index[:, :3], local.clamp(min=0))
        assert torch.equal(
            index[:, 3:],
            torch.tensor([3, 4], device=torch_device).expand(len(rows), -1),
        )
        assert torch.equal(present[:, :3], local >= 0)
        assert bool(present[:, 3:].all())


def test_apply_pose_variants_follows_replaced_variants_and_types(torch_device):
    backend = _variant_backend(2, torch_device)
    pose_stack = SimpleNamespace(
        block_type_ind64=torch.tensor([[0, 5, 1]], device=torch_device),
        inter_residue_connections64=torch.zeros(
            (1, 3, 2, 2), dtype=torch.int64, device=torch_device
        ),
        n_poses=1,
        device=torch_device,
    )
    backend.apply_pose_variants(pose_stack)
    # set_ligand_variants clears and refills the shared dict in place.
    replacement = _variant_backend(3, torch_device).ligand_variants
    backend.ligand_variants.clear()
    backend.ligand_variants[5] = replacement[7]
    backend.apply_pose_variants(pose_stack)
    assert torch.equal(backend._pose_atom_state[0][0], replacement[7].grid_index)
    # Cached rows follow in-place edits of the same block-type tensor.
    pose_stack.block_type_ind64[0, 1] = 6
    with pytest.raises(ValueError, match=re.escape("ligand block types [6]")):
        backend.ligand_local_atom_map(pose_stack)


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
    # Narrow integer types gather like int64 and host sequences.
    assert torch.equal(
        variant_rows(packed, torch.tensor([5, 2], dtype=torch.int32), "rows"),
        torch.tensor([1, 0]),
    )


def test_apply_pose_variants_accepts_inference_mode_block_types(torch_device):
    backend = _variant_backend(3, torch_device)
    expected = _variant_backend(3, torch_device)
    expected.ligand_variants = backend.ligand_variants
    with torch.inference_mode():
        inference = _variant_pose_stack([7, 2, 7], torch_device)
    backend.apply_pose_variants(inference)
    expected.apply_pose_variants(_variant_pose_stack([7, 2, 7], torch_device))
    for actual, reference in zip(
        backend._pose_atom_state, expected._pose_atom_state, strict=True
    ):
        assert torch.equal(actual, reference)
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
    if (default_device.startswith("cuda") or grid_device.startswith("cuda")) and not (
        CUDA_AVAILABLE
    ):
        pytest.skip("CUDA is unavailable")
    case = cpu_grid_case
    expected = case.backend.score(case.reference)
    before_stack = list(torch.overrides._get_current_function_mode_stack())
    with torch.device(default_device):
        backend = GridBackend.from_pose_stack(
            case.reference,
            case.ligand_block,
            case.param_db,
            kin_dtype=torch.float64,
            grid_device=grid_device,
            lk_ball_grid=True,
        )
        energy = backend.score(case.reference)
    assert list(torch.overrides._get_current_function_mode_stack()) == before_stack
    torch.testing.assert_close(energy, expected, rtol=1e-5, atol=1e-5)
