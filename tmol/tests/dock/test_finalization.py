"""M8 gates for RosettaVS exact refinement and dG finalization."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import attr
import pytest
import torch
from torch.testing import assert_close

from tmol import ScoreType, pose_stack_from_file
from tmol.database import ParameterDatabase
from tmol.dock import GASchedule, GridBackend, run_docking, select_pocket_residues
import tmol.dock.finalization as fin
from tmol.dock.finalization import (
    RefineProtocol,
    _ligand_atom_indices,
    _mapped_atom_indices,
    _promote_top_candidates,
    _receptor_only_pose_stack,
    _score_pose_stack,
    _sidechain_block_atoms,
    count_non_proton_ligand_chis,
    finalize_ga_docking,
    refine_task_operations,
)
from tmol.dock.ga import GAPool, GAResult, LigandGeneLayout, search_layout
from tmol.dock.ligand_dofs import build_ligand_docking_dofs
from tmol.dock.scoring_backend import ScoringBackend
from tmol.pack.rotamer._samplers import DunbrackChiSampler
from tmol.pose import repeat_pose_stack
from tmol.score import ScoreFunction, beta2016_score_function
from tmol.score.gridscore._movable import movable_block_mapping, movable_pose_stack
from tmol.tests.ligand.complexes import find_ligand_block, load_target_pose
from tmol_core.pack.task import PackerPalette, PackerTask


class _CompactStubBackend(ScoringBackend):
    """Finalization-only backend searching the grid's compact layout."""

    def __init__(self, param_db, ligand_block, sidechain_blocks=()):
        self.param_db = param_db
        self.ligand_block = ligand_block
        self.sidechain_blocks = tuple(sidechain_blocks)

    def search_view(self, pose_stack):
        _, compact_sidechains, _ = movable_block_mapping(
            pose_stack, self.ligand_block, self.sidechain_blocks
        )
        view = copy.copy(self)
        view.ligand_block = 0
        return (
            movable_pose_stack(pose_stack, self.ligand_block, self.sidechain_blocks),
            view,
            compact_sidechains,
        )

    def score(self, pose_stack):
        raise NotImplementedError

    def minimize(self, pose_stack, docking_dofs, **kwargs):
        raise NotImplementedError


def _compact_atoms(layout):
    offsets = layout.pose_stack.block_coord_offset64[0]
    return torch.cat(
        [offsets[block] + atoms for block, _, atoms in layout.sidechain_atoms]
    )


def _refinable_atom_mask(reference, ligand_block, sidechain_blocks):
    """Atoms flexible refinement may move: ligand plus flexible residues minus backbone heavy atoms."""
    mask = torch.zeros(
        reference.max_n_pose_atoms, dtype=torch.bool, device=reference.device
    )
    mask[_ligand_atom_indices(reference, ligand_block)[0]] = True
    for block in sidechain_blocks:
        bt = reference.block_type(0, block)
        start = int(reference.block_coord_offset64[0, block])
        for idx, atom in enumerate(bt.atoms[: bt.n_atoms]):
            if atom.name not in ("N", "CA", "C", "O"):
                mask[start + idx] = True
    return mask


def _flexible_sidechains(reference, ligand_block, count=1):
    selected = select_pocket_residues(reference, ligand_block, cutoff=6.0)
    sidechain_blocks = tuple(
        block
        for block in selected.detach().cpu().tolist()
        if reference.block_type(0, block).n_sc_torsions
    )
    assert len(sidechain_blocks) >= count
    return sidechain_blocks[:count]


def _assert_exact(actual, expected, atol=0.0):
    assert_close(actual, expected, rtol=0.0, atol=atol)


def _load_target(*args, **kwargs):
    pose, param_db = load_target_pose(*args, **kwargs)
    return pose, param_db, find_ligand_block(pose)


def _build_ga_result(genes, pose_stack, energies, *, best_history=None):
    order = torch.argsort(energies)
    return GAResult(
        pool=GAPool(genes, pose_stack, energies, n_diverse=pose_stack.n_poses),
        best_energy_history=(
            energies[order[:1]] if best_history is None else best_history
        ),
        diverse_count_history=(),
        ranked_energies=energies[order][None, :],
        ranked_genes=genes[order][None, :, :],
    )


def _assert_dh(final):
    assert_close(
        final.dH,
        final.complex_energies
        - final.free_ligand_energies
        - final.free_receptor_energies,
    )


def _assert_receptor_unchanged(reference, actual, ligand_block, n_poses):
    receptor_atoms = torch.arange(
        int(reference.block_coord_offset64[0, ligand_block]), device=reference.device
    )
    _assert_exact(
        actual.coords[:, receptor_atoms],
        reference.coords[:, receptor_atoms].expand(n_poses, -1, -1),
    )


def _assert_refined_fixed_and_bonds(reference, actual, ligand_block, sidechain_blocks):
    moving_mask = _refinable_atom_mask(reference, ligand_block, sidechain_blocks)
    _assert_exact(
        actual.coords[0, ~moving_mask], reference.coords[0, ~moving_mask], atol=1.0e-6
    )
    assert _bad_bond_count(reference, actual, (ligand_block,) + sidechain_blocks) == 0


def _run_cuda_grid_docking(seed, *, flexible_count=0, sync=False):
    cpu_reference, param_db, ligand_block = _load_target()
    sidechain_blocks = (
        _flexible_sidechains(cpu_reference, ligand_block, count=flexible_count)
        if flexible_count
        else ()
    )
    backend_kwargs = {"flexible_residues": sidechain_blocks} if flexible_count else {}
    grid_backend = GridBackend.from_pose_stack(
        cpu_reference, ligand_block, param_db, kin_dtype=torch.float32, **backend_kwargs
    )
    reference, cuda_param_db = load_target_pose(device=torch.device("cuda"))
    if sync:
        torch.cuda.synchronize()
    result = run_docking(
        reference,
        grid_backend,
        schedule=GASchedule(
            generations=1, npool=2, rmsdthreshold=0.0, pmut=0.2, maxiter=1
        ),
        seed=seed,
        finalize=True,
        top_k=2,
    )
    if sync:
        torch.cuda.synchronize()
    return SimpleNamespace(
        cpu_reference=cpu_reference,
        param_db=param_db,
        cuda_param_db=cuda_param_db,
        reference=reference,
        grid_backend=grid_backend,
        ligand_block=ligand_block,
        sidechain_blocks=sidechain_blocks,
        result=result,
    )


def _flexible_ga_result(reference, ligand_block, sidechain_blocks, npool=3):
    movable = movable_pose_stack(reference, ligand_block, sidechain_blocks)
    _, compact_sidechains, _ = movable_block_mapping(
        reference, ligand_block, sidechain_blocks
    )
    population = repeat_pose_stack(movable, npool)
    docking_dofs = build_ligand_docking_dofs(
        population, 0, sidechain_blocks=compact_sidechains
    )
    layout = LigandGeneLayout.from_pose_stack(population, docking_dofs)
    genes = layout.genes_from_pose_stack(population)
    tensor_kw = dict(dtype=genes.dtype, device=genes.device)
    first_sc = 6 + len(docking_dofs.torsions)
    inc = torch.linspace(0.15, 0.15 * npool, npool, **tensor_kw)
    scale = torch.arange(1, len(docking_dofs.sidechain_torsions) + 1, **tensor_kw)
    genes[:, first_sc:] += inc[:, None] * scale[None, :]
    population = layout.pose_stack_from_genes(genes)
    energies = (
        torch.tensor([3.0, 1.0, 2.0], **tensor_kw)
        if npool == 3
        else torch.arange(npool, 0, -1, **tensor_kw)
    )
    return _build_ga_result(genes, population, energies)


def _sidechain_coords(pose_stack, block_local_atoms):
    return pose_stack.coords[0, _mapped_atom_indices(pose_stack, block_local_atoms)[0]]


def _assert_moved(coords_a, coords_b, threshold, *, use_amax=False):
    dist = torch.linalg.vector_norm(coords_a - coords_b, dim=1)
    assert (torch.amax(dist) > threshold) if use_amax else torch.any(dist > threshold)


def _bad_bond_count(reference, actual, blocks):
    bad_bonds = 0
    for block in blocks:
        bt = reference.block_type(0, block)
        bonds = torch.tensor(
            bt.bond_indices[::2], dtype=torch.int64, device=reference.device
        )
        off = reference.block_coord_offset64[0, block]
        lengths = torch.linalg.vector_norm(
            actual.coords[0, off + bonds[:, 0]] - actual.coords[0, off + bonds[:, 1]],
            dim=1,
        )
        bad_bonds += int(torch.sum((lengths < 0.8) | (lengths > 2.0)))
    return bad_bonds


def test_simple_entropy_excludes_known_ace_proton_chi():
    pose_stack, _, ligand_block = _load_target("ace", dtype=torch.float32)
    # Pinned ACE tmol residue declares 13 chis; chi13 is N3-H2.
    assert pose_stack.block_type(0, ligand_block).n_torsions == 13
    assert count_non_proton_ligand_chis(pose_stack, ligand_block) == 12


def test_receptor_only_builder_removes_ligand_and_preserves_receptor():
    reference, _, ligand_block = _load_target()
    receptor = _receptor_only_pose_stack(reference, ligand_block)
    ligand = movable_pose_stack(reference, ligand_block)

    assert receptor.max_n_blocks == reference.max_n_blocks - 1
    assert receptor.max_n_pose_atoms + ligand.max_n_pose_atoms == int(
        reference.n_ats_per_block[0].sum()
    )
    _assert_exact(receptor.coords, reference.coords[:, : receptor.max_n_pose_atoms])


def test_top_candidates_are_promoted_without_moving_receptor():
    reference, _, ligand_block = _load_target()
    population = repeat_pose_stack(reference, 3)
    ligand_population = movable_pose_stack(population, ligand_block)
    ligand_population.coords[:, :, 0] += torch.tensor([1.0, 2.0, 3.0])[:, None]
    energies = torch.tensor([3.0, 1.0, 2.0], dtype=reference.coords.dtype)
    genes = torch.arange(24, dtype=reference.coords.dtype).reshape(3, 8)
    ga_result = _build_ga_result(
        genes, ligand_population, energies, best_history=torch.tensor([1.0])
    )

    with pytest.raises(ValueError, match="requires one reference pose"):
        _promote_top_candidates(population, ga_result, 2, None)
    with pytest.raises(ValueError, match="requires one reference pose"):
        finalize_ga_docking(population, None, ga_result, top_k=2)

    layout = search_layout(reference, _CompactStubBackend(None, ligand_block))
    promoted, promoted_genes = _promote_top_candidates(reference, ga_result, 2, layout)
    ligand_indices = (
        promoted.block_coord_offset64[:, ligand_block, None]
        + torch.arange(ligand_population.max_n_pose_atoms)[None, :]
    )
    _assert_exact(
        promoted.coords[torch.arange(2)[:, None], ligand_indices],
        ligand_population.coords[[1, 2]],
    )
    assert_close(promoted_genes[0], genes[[1, 2]])
    _assert_receptor_unchanged(reference, promoted, ligand_block, 2)


def test_flexible_top_candidates_restore_distinct_sidechains():
    reference, param_db, ligand_block = _load_target()
    sidechain_blocks = _flexible_sidechains(reference, ligand_block, count=2)
    ga_result = _flexible_ga_result(reference, ligand_block, sidechain_blocks, npool=3)
    layout = search_layout(
        reference, _CompactStubBackend(param_db, ligand_block, sidechain_blocks)
    )
    compact_atoms, block_local_atoms = _compact_atoms(layout), _sidechain_block_atoms(
        layout
    )

    promoted, promoted_genes = _promote_top_candidates(reference, ga_result, 2, layout)
    full_atoms = _mapped_atom_indices(promoted, block_local_atoms)
    _assert_exact(
        promoted.coords[torch.arange(2)[:, None], full_atoms],
        ga_result.pool.pose_stack.coords[[1, 2]][:, compact_atoms],
        atol=1.0e-9,
    )
    assert_close(promoted_genes[0], ga_result.pool.genes[[1, 2]])
    first_sc = promoted.coords[0, full_atoms[0]]
    assert torch.any(first_sc != reference.coords[0, full_atoms[0]])
    assert torch.any(first_sc != promoted.coords[1, full_atoms[1]])

    promoted_one, _ = _promote_top_candidates(reference, ga_result, 1, layout)
    _assert_exact(
        _sidechain_coords(promoted_one, block_local_atoms),
        ga_result.pool.pose_stack.coords[1, compact_atoms],
        atol=1.0e-9,
    )


@pytest.mark.slow
def test_cdk2_cpu_flexible_finalization_refines_sidechain_and_apo(monkeypatch):
    reference, param_db, ligand_block = _load_target()
    sidechain_blocks = _flexible_sidechains(reference, ligand_block)
    ga_result = _flexible_ga_result(reference, ligand_block, sidechain_blocks, npool=1)
    backend = _CompactStubBackend(param_db, ligand_block, sidechain_blocks)
    layout = search_layout(reference, backend)
    block_local_atoms = _sidechain_block_atoms(layout)
    promoted, _ = _promote_top_candidates(reference, ga_result, 1, layout)

    captured_apo = {}
    real_run_cart_min = fin.run_cart_min

    def capture_apo(*args, **kwargs):
        result = real_run_cart_min(*args, **kwargs)
        if args[0].max_n_blocks == reference.max_n_blocks - 1:
            captured_apo.update(
                before=args[0], after=result, coord_mask=kwargs["coord_mask"]
            )
        return result

    monkeypatch.setattr(fin, "run_cart_min", capture_apo)
    final = finalize_ga_docking(reference, backend, ga_result, top_k=1)
    _assert_moved(
        _sidechain_coords(final.pose_stack, block_local_atoms),
        _sidechain_coords(promoted, block_local_atoms),
        1.0e-6,
        use_amax=True,
    )
    _assert_refined_fixed_and_bonds(
        reference, final.pose_stack, ligand_block, sidechain_blocks
    )
    assert torch.isfinite(final.complex_energies).all()
    assert torch.all(final.complex_energies <= final.pre_refine_energies + 1.0e-8)

    exact_sfxn = beta2016_score_function(device=reference.device, param_db=param_db)
    raw_receptor_energy = _score_pose_stack(
        _receptor_only_pose_stack(reference, ligand_block).split(0), exact_sfxn
    )[0]
    assert final.free_receptor_energies[0, 0] <= raw_receptor_energy + 1.0e-8
    assert not torch.equal(final.free_receptor_energies[0, 0], raw_receptor_energy)

    apo_before, apo_after = captured_apo["before"], captured_apo["after"]
    apo_mask = captured_apo["coord_mask"][0]
    _assert_exact(
        apo_after.coords[0, ~apo_mask], apo_before.coords[0, ~apo_mask], atol=1.0e-6
    )
    _assert_moved(apo_after.coords[0, apo_mask], apo_before.coords[0, apo_mask], 1.0e-6)
    real_blocks = torch.nonzero(reference.block_type_ind64[0] >= 0).flatten()
    rec_blocks = real_blocks[real_blocks != ligand_block].tolist()
    rec_sidechains = tuple(rec_blocks.index(block) for block in sidechain_blocks)
    assert _bad_bond_count(apo_before, apo_after, rec_sidechains) == 0
    assert final.dH.shape == final.free_receptor_energies.shape == (1, 1)
    _assert_dh(final)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.slow
def test_cdk2_grid_docking_exact_finalization_and_dg_assembly():
    run = _run_cuda_grid_docking(20260824)
    result = run.result
    final = result.finalization
    assert final is not None and final.pose_stack.n_poses == 2
    assert (
        torch.isfinite(final.pose_stack.coords).all() and torch.isfinite(final.dG).all()
    )
    assert torch.all(final.complex_energies <= final.pre_refine_energies + 5.0e-3)
    assert torch.any(final.complex_energies < final.pre_refine_energies)
    _assert_dh(final)
    assert_close(final.TdS, 0.4 * final.nchi.to(final.TdS.dtype))
    assert_close(final.dG, final.dH + final.TdS)
    _assert_exact(
        final.free_receptor_energies[:, 1:], final.free_receptor_energies[:, :1]
    )
    assert torch.all(final.complex_energies[:, 1:] >= final.complex_energies[:, :-1])
    assert_close(result.ranked_energies, final.dG)
    for field in ("dH", "TdS", "dG"):
        assert_close(getattr(result, field), getattr(final, field))
    _assert_receptor_unchanged(run.reference, final.pose_stack, run.ligand_block, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.slow
def test_cdk2_flexible_grid_docking_exact_finalization_e2e():
    run = _run_cuda_grid_docking(20260826, flexible_count=1, sync=True)
    final = run.result.finalization
    assert final is not None and torch.isfinite(final.dG).all()
    assert torch.all(final.complex_energies <= final.pre_refine_energies + 5.0e-3)
    block_local_atoms = _sidechain_block_atoms(
        search_layout(run.reference, run.grid_backend)
    )
    sc_atoms = _mapped_atom_indices(final.pose_stack, block_local_atoms)[0]
    _assert_moved(
        final.pose_stack.coords[0, sc_atoms],
        run.reference.coords[0, sc_atoms],
        1.0e-5,
    )
    _assert_refined_fixed_and_bonds(
        run.reference, final.pose_stack, run.ligand_block, run.sidechain_blocks
    )


@pytest.mark.parametrize("explicit_database", [False, True])
def test_free_state_constraints_do_not_modify_exact_weights(
    ubq_pdb, monkeypatch, explicit_database
):
    pdb = "\n".join(
        line[:21] + ("A" if int(line[22:26]) == 1 else "B") + line[22:]
        for line in ubq_pdb.splitlines()
        if line.startswith("ATOM") and int(line[22:26]) in (1, 2)
    )
    pose = pose_stack_from_file(
        pdb, device=torch.device("cpu"), optimize_hydrogens=False
    )
    database = ParameterDatabase.get_default() if explicit_database else None
    exact = beta2016_score_function(device=pose.device, param_db=database)
    original_weight = exact.get_weight(ScoreType.constraint).clone()

    def move(pose_stack, *args, **kwargs):
        return attr.evolve(pose_stack, coords=pose_stack.coords + 0.1)

    monkeypatch.setattr(fin, "run_cart_min", move)
    try:
        ligand_energy, _ = fin._free_state_energies(pose, pose, exact, database, 1, ())
        assert_close(exact.get_weight(ScoreType.constraint), original_weight)
        expected = _score_pose_stack(move(movable_pose_stack(pose, 1)), exact)
        assert_close(ligand_energy, expected)
    finally:
        exact.set_weight(ScoreType.constraint, original_weight)


def test_refine_repack_offers_rotamers(cdk2_pose_and_db):
    """A repacking refinement must give the movable blocks real rotamer choices."""
    pose_stack, param_db = cdk2_pose_and_db
    sfxn = ScoreFunction(param_db, device=pose_stack.device)
    blocks = (3, 4)

    def build(repack):
        task = PackerTask(pose_stack, PackerPalette())
        for op in refine_task_operations(pose_stack, sfxn, blocks, repack):
            op(task)
        return task

    def has_dunbrack(task):
        return any(
            isinstance(sampler, DunbrackChiSampler)
            for sampler in task.conformer_samplers
        )

    assert not has_dunbrack(build(False))
    task = build(True)
    assert has_dunbrack(task)
    packable = task.per_block_is_block_type_allowed.any(dim=-1)
    assert packable[0, list(blocks)].all() and int(packable[0].sum()) == len(blocks)
    assert refine_task_operations(pose_stack, sfxn, None, True) == []


def test_finalize_without_top_k_uses_protocol_count_capped_by_pool():
    """``finalize`` with no ``top_k`` takes the protocol's count, at most the pool."""
    reference, param_db, ligand_block = _load_target()
    backend = GridBackend.from_pose_stack(
        reference, ligand_block, param_db, kin_dtype=torch.float64
    )
    cheap = RefineProtocol(
        steps=({"fa_rep_pack_frac": 1.0, "fa_rep_min_frac": 1.0},),
        max_iter=1,
        space="torsion",
        sidechains=(),
    )
    assert cheap.top_k > 2
    result = run_docking(
        reference,
        backend,
        schedule=GASchedule(
            generations=0, npool=2, rmsdthreshold=0.0, pmut=0.0, maxiter=1
        ),
        seed=7,
        initialization="jitter",
        finalize=cheap,
    )
    assert result.finalization.pose_stack.n_poses == 2
    assert torch.isfinite(result.finalization.dG).all()


@pytest.mark.parametrize(
    "backend_flex, selection, space",
    [
        (True, "none", "torsion"),
        (True, "other", "cartesian"),
        (False, "other", "cartesian"),
        (True, "backend", "torsion"),
    ],
)
def test_refinement_uses_requested_freedoms(
    cdk2_pose_and_db, monkeypatch, backend_flex, selection, space
):
    reference, db = cdk2_pose_and_db
    ligand = find_ligand_block(reference)
    choices = _flexible_sidechains(reference, ligand, count=2)
    assert len(choices) == 2
    backend_blocks = choices[:1] if backend_flex else ()
    requested = {"none": (), "other": choices[1:], "backend": "backend"}[selection]
    expected_blocks = backend_blocks if requested == "backend" else requested
    backend = _CompactStubBackend(db, ligand, backend_blocks)
    layout = search_layout(reference, backend)
    protocol = RefineProtocol(
        steps=(), space=space, sidechains=requested, redetect_metal=False
    )
    observed = {}

    class StopProbe(Exception):
        pass

    def cartesian(pose, sfxn, db, mask, protocol, blocks):
        observed.update(space="cartesian", mask=mask, blocks=blocks)
        raise StopProbe

    def torsion(pose, sfxn, db, ligand, mask, protocol, blocks):
        observed.update(space="torsion", mask=mask, blocks=blocks)
        raise StopProbe

    monkeypatch.setattr(fin, "_refine_cartesian", cartesian)
    monkeypatch.setattr(fin, "_refine_torsion", torsion)
    monkeypatch.setattr(fin, "_score_pose_stack", lambda *args: None)
    with pytest.raises(StopProbe):
        fin._finalize_promoted(
            reference, backend, protocol, "score", reference, None, layout
        )
    assert observed["space"] == space and observed["blocks"] == expected_blocks
    mask = observed["mask"][0]
    for block in choices:
        start = int(reference.block_coord_offset64[0, block])
        bt = reference.block_type(0, block)
        assert bool(mask[start : start + bt.n_atoms].any()) == (
            block in expected_blocks
        )
        for atom in ("N", "CA", "C", "O"):
            assert not bool(mask[start + bt.atom_to_idx[atom]])
    assert bool(mask[_ligand_atom_indices(reference, ligand)[0]].all())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"opt_h": True},
        {"backbone_neighbors": 1},
        {"space": "unknown"},
        {"sidechains": "unknown"},
    ],
)
def test_unsupported_refinement_options_fail_explicitly(kwargs):
    with pytest.raises(ValueError):
        RefineProtocol(steps=(), **kwargs)


@pytest.mark.parametrize("space", ["cartesian", "torsion"])
def test_refinement_restores_fixed_atoms_after_packing(
    cdk2_pose_and_db, monkeypatch, space
):
    pose, db = cdk2_pose_and_db
    ligand = find_ligand_block(pose)
    mask = fin._ligand_atom_mask(pose, ligand)
    released = []
    sfxn = beta2016_score_function(device=pose.device, param_db=db)

    class IdentityMinimizer:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, candidate, *args, **kwargs):
            _assert_exact(candidate.coords[~mask], pose.coords[~mask])
            return candidate

        def release_retained_state(self):
            released.append(True)

    def repack(candidate, sfxn, *, minimizer, **kwargs):
        minimizer.release_retained_state()
        return minimizer(attr.evolve(candidate, coords=candidate.coords + 0.25), sfxn)

    for attr_name, target in (
        ("CartesianRelaxMinimizer", IdentityMinimizer),
        ("KinematicMinimizer", IdentityMinimizer),
        ("per_pose_fold_forest_and_move_map", lambda *args: (None, None)),
        ("fast_relax", repack),
        ("_score_pose_stack", lambda pose_stack, _: torch.zeros(pose_stack.n_poses)),
    ):
        monkeypatch.setattr(fin, attr_name, target)
    protocol = RefineProtocol(steps=(), repack=True, space=space)
    refined, _ = (
        fin._refine_cartesian(pose, sfxn, db, mask, protocol, ())
        if space == "cartesian"
        else fin._refine_torsion(pose, sfxn, db, ligand, mask, protocol, ())
    )
    assert_close(refined.coords[mask], pose.coords[mask] + 0.25)
    assert released == [True]


def test_torsion_repacking_preserves_fixed_receptor(cdk2_pose_and_db):
    pose, db = cdk2_pose_and_db
    ligand = find_ligand_block(pose)
    blocks = _flexible_sidechains(pose, ligand, count=1)
    atoms = fin._refinement_sidechain_atoms(pose, ligand, blocks)
    mask = fin._ligand_atom_mask(pose, ligand)
    mask.scatter_(1, _mapped_atom_indices(pose, atoms), True)
    sfxn = beta2016_score_function(device=pose.device, param_db=db)
    protocol = RefineProtocol(
        steps=({"fa_rep_pack_frac": 1.0, "fa_rep_min_frac": 1.0, "min_rtol": 0.01},),
        max_iter=2,
        space="torsion",
        repack=True,
        sidechains=blocks,
    )
    refined, energy = fin._refine_torsion(
        pose, sfxn, db, ligand, mask, protocol, blocks
    )
    assert torch.isfinite(energy).all() and torch.isfinite(refined.coords).all()
    _assert_exact(refined.coords[~mask], pose.coords[~mask])
