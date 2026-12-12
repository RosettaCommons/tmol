"""M8 gates for RosettaVS exact refinement and dG finalization."""

from __future__ import annotations

import time
import copy

import attr

import pytest
import torch

import tmol.dock.finalization as finalization_module
from tmol.database import ParameterDatabase
from tmol.dock import GASchedule, GridBackend, run_docking, select_pocket_residues
from tmol.dock.finalization import RefineProtocol, count_non_proton_ligand_chis
from tmol.dock.ga import GAPool, GAResult, LigandGeneLayout
from tmol.dock.ligand_dofs import build_ligand_docking_dofs
from tmol.pack._packer_task import PackerPalette, PackerTask
from tmol.pack.rotamer.dunbrack._dunbrack_chi_sampler import DunbrackChiSampler
from tmol.score import ScoreFunction
from tmol.dock.ga import search_layout
from tmol.dock.scoring_backend import ScoringBackend
from tmol.dock.finalization import (
    refine_task_operations,
    _ligand_atom_indices,
    _mapped_atom_indices,
    _promote_top_candidates,
    _sidechain_block_atoms,
    _receptor_only_pose_stack,
    _score_pose_stack,
    finalize_ga_docking,
)
from tmol.io._pose_stack_from_biotite import pose_stack_from_atom_array
from tmol.score import beta2016_score_function
from tmol.tests.dock.test_ligand_dof_roundtrip import _load_cdk2_pose_on_device
from tmol.tests.dock.test_ligand_dof_roundtrip import (
    PLI_DATA_DIR,
    _ligand_block,
    _load_cdk2_pose,
)
from tmol.tests.ligand.test_protein_ligand_ddg import _load_complex_cif
from tmol.pose import repeat_pose_stack
from tmol.score.gridscore._movable import (
    movable_block_mapping,
    movable_pose_stack,
)


class _CompactStubBackend(ScoringBackend):
    """Finalization-only backend searching the grid's compact layout.

    It never scores: the tests hand finalization a GA result directly.
    """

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
    """Search-pose atom indices of the moving sidechain atoms, layout order."""
    offsets = layout.pose_stack.block_coord_offset64[0]
    return torch.cat([offsets[b] + atoms for b, _, atoms in layout.sidechain_atoms])


def _refinable_atom_mask(reference, ligand_block, sidechain_blocks):
    """Atoms flexible refinement may move: the ligand, and each flexible
    residue except its backbone heavy atoms.

    Repacking rebuilds a whole sidechain from the rotamer library, so CB and
    the backbone hydrogens are placed anew, not only the chi-driven atoms. The
    backbone heavy atoms are the invariant: a sidechain refinement must leave
    them, and the rest of the receptor, exactly where they were.
    """
    mask = torch.zeros(
        reference.max_n_pose_atoms, dtype=torch.bool, device=reference.device
    )
    mask[_ligand_atom_indices(reference, ligand_block)[0]] = True
    for block in sidechain_blocks:
        block_type = reference.block_type(0, block)
        start = int(reference.block_coord_offset64[0, block])
        for index, atom in enumerate(block_type.atoms[: block_type.n_atoms]):
            if atom.name not in ("N", "CA", "C", "O"):
                mask[start + index] = True
    return mask


def _load_target(target: str, device: torch.device):
    pose_stack, context = pose_stack_from_atom_array(
        _load_complex_cif(target),
        device=device,
        prepare_ligands=True,
        ligand_params_files=[str(PLI_DATA_DIR / f"{target}.xtal-lig.mmff94.tmol")],
        optimize_hydrogens=False,
        param_db=ParameterDatabase.get_default(),
        return_context=True,
    )
    return pose_stack, context.parameter_database


def _flexible_sidechains(reference, ligand_block, count=1):
    selected = select_pocket_residues(reference, ligand_block, cutoff=6.0)
    sidechain_blocks = tuple(
        block
        for block in selected.detach().cpu().tolist()
        if reference.block_type(0, block).n_sc_torsions
    )
    assert len(sidechain_blocks) >= count
    return sidechain_blocks[:count]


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
    first_sidechain_gene = 6 + len(docking_dofs.torsions)
    per_pose_increment = torch.linspace(
        0.15,
        0.15 * npool,
        npool,
        dtype=genes.dtype,
        device=genes.device,
    )
    per_chi_scale = torch.arange(
        1,
        len(docking_dofs.sidechain_torsions) + 1,
        dtype=genes.dtype,
        device=genes.device,
    )
    genes[:, first_sidechain_gene:] += (
        per_pose_increment[:, None] * per_chi_scale[None, :]
    )
    population = layout.pose_stack_from_genes(genes)
    energies = torch.arange(npool, 0, -1, dtype=genes.dtype, device=genes.device)
    if npool == 3:
        energies = torch.tensor([3.0, 1.0, 2.0], dtype=genes.dtype, device=genes.device)
    order = torch.argsort(energies)
    return GAResult(
        pool=GAPool(genes, population, energies, n_diverse=npool),
        best_energy_history=energies[order[:1]],
        diverse_count_history=(),
        ranked_energies=energies[order][None, :],
        ranked_genes=genes[order][None, :, :],
    )


def _bad_bond_count(reference, actual, blocks):
    bad_bonds = 0
    for block in blocks:
        block_type = reference.block_type(0, block)
        bonds = torch.tensor(
            block_type.bond_indices[::2],
            dtype=torch.int64,
            device=reference.device,
        )
        offset = reference.block_coord_offset64[0, block]
        lengths = torch.linalg.vector_norm(
            actual.coords[0, offset + bonds[:, 0]]
            - actual.coords[0, offset + bonds[:, 1]],
            dim=1,
        )
        bad_bonds += int(torch.sum((lengths < 0.8) | (lengths > 2.0)))
    return bad_bonds


def test_simple_entropy_excludes_known_ace_proton_chi():
    pose_stack, _ = _load_target("ace", torch.device("cpu"))
    ligand_block = _ligand_block(pose_stack)
    block_type = pose_stack.block_type(0, ligand_block)

    # The pinned ACE tmol residue declares 13 chis; chi13 is N3-H2.
    assert block_type.n_torsions == 13
    assert count_non_proton_ligand_chis(pose_stack, ligand_block) == 12


def test_receptor_only_builder_removes_ligand_and_preserves_receptor():
    reference, _ = _load_cdk2_pose()
    ligand_block = _ligand_block(reference)
    receptor = _receptor_only_pose_stack(reference, ligand_block)
    ligand = movable_pose_stack(reference, ligand_block)

    assert receptor.max_n_blocks == reference.max_n_blocks - 1
    assert receptor.max_n_pose_atoms + ligand.max_n_pose_atoms == (
        int(reference.n_ats_per_block[0].sum())
    )
    torch.testing.assert_close(
        receptor.coords,
        reference.coords[:, : receptor.max_n_pose_atoms],
        rtol=0.0,
        atol=0.0,
    )


def test_top_candidates_are_promoted_without_moving_receptor():
    reference, _ = _load_cdk2_pose()
    ligand_block = _ligand_block(reference)
    population = repeat_pose_stack(reference, 3)
    ligand_population = movable_pose_stack(population, ligand_block)
    ligand_population.coords[:, :, 0] += torch.tensor([1.0, 2.0, 3.0])[:, None]
    energies = torch.tensor([3.0, 1.0, 2.0], dtype=reference.coords.dtype)
    genes = torch.arange(24, dtype=reference.coords.dtype).reshape(3, 8)
    pool = GAPool(genes, ligand_population, energies, n_diverse=3)
    ga_result = GAResult(
        pool=pool,
        best_energy_history=torch.tensor([1.0]),
        diverse_count_history=(),
        ranked_energies=torch.sort(energies)[0][None, :],
        ranked_genes=genes[torch.argsort(energies)][None, :, :],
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
    rows = torch.arange(2)[:, None]
    torch.testing.assert_close(
        promoted.coords[rows, ligand_indices],
        ligand_population.coords[[1, 2]],
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(promoted_genes[0], genes[[1, 2]])
    receptor_atoms = torch.arange(int(reference.block_coord_offset64[0, ligand_block]))
    torch.testing.assert_close(
        promoted.coords[:, receptor_atoms],
        reference.coords[:, receptor_atoms].expand(2, -1, -1),
        rtol=0.0,
        atol=0.0,
    )


def test_flexible_top_candidates_restore_distinct_sidechains():
    reference, param_db = _load_cdk2_pose()
    ligand_block = _ligand_block(reference)
    sidechain_blocks = _flexible_sidechains(reference, ligand_block, count=2)
    ga_result = _flexible_ga_result(reference, ligand_block, sidechain_blocks, npool=3)
    backend = _CompactStubBackend(param_db, ligand_block, sidechain_blocks)
    layout = search_layout(reference, backend)
    compact_atoms = _compact_atoms(layout)
    block_local_atoms = _sidechain_block_atoms(layout)

    promoted, promoted_genes = _promote_top_candidates(reference, ga_result, 2, layout)
    full_atoms = _mapped_atom_indices(promoted, block_local_atoms)
    rows = torch.arange(2)[:, None]
    torch.testing.assert_close(
        promoted.coords[rows, full_atoms],
        ga_result.pool.pose_stack.coords[[1, 2]][:, compact_atoms],
        rtol=0.0,
        atol=1.0e-9,
    )
    torch.testing.assert_close(promoted_genes[0], ga_result.pool.genes[[1, 2]])
    assert torch.any(
        promoted.coords[0, full_atoms[0]] != reference.coords[0, full_atoms[0]]
    )
    assert torch.any(
        promoted.coords[0, full_atoms[0]] != promoted.coords[1, full_atoms[1]]
    )

    promoted_one, _ = _promote_top_candidates(reference, ga_result, 1, layout)
    one_full_atoms = _mapped_atom_indices(promoted_one, block_local_atoms)
    torch.testing.assert_close(
        promoted_one.coords[0, one_full_atoms[0]],
        ga_result.pool.pose_stack.coords[1, compact_atoms],
        rtol=0.0,
        atol=1.0e-9,
    )


@pytest.mark.slow
def test_cdk2_cpu_flexible_finalization_refines_sidechain_and_apo(monkeypatch):
    reference, param_db = _load_cdk2_pose()
    ligand_block = _ligand_block(reference)
    sidechain_blocks = _flexible_sidechains(reference, ligand_block)
    ga_result = _flexible_ga_result(reference, ligand_block, sidechain_blocks, npool=1)
    backend = _CompactStubBackend(param_db, ligand_block, sidechain_blocks)
    layout = search_layout(reference, backend)
    block_local_atoms = _sidechain_block_atoms(layout)
    promoted, _ = _promote_top_candidates(reference, ga_result, 1, layout)
    promoted_sidechain_atoms = _mapped_atom_indices(promoted, block_local_atoms)

    captured_apo = {}
    real_run_cart_min = finalization_module.run_cart_min

    def capture_apo(*args, **kwargs):
        result = real_run_cart_min(*args, **kwargs)
        if args[0].max_n_blocks == reference.max_n_blocks - 1:
            captured_apo["before"] = args[0]
            captured_apo["after"] = result
            captured_apo["coord_mask"] = kwargs["coord_mask"]
        return result

    monkeypatch.setattr(finalization_module, "run_cart_min", capture_apo)
    final = finalize_ga_docking(reference, backend, ga_result, top_k=1)
    final_sidechain_atoms = _mapped_atom_indices(final.pose_stack, block_local_atoms)
    sidechain_refine_delta = torch.amax(
        torch.linalg.vector_norm(
            final.pose_stack.coords[0, final_sidechain_atoms[0]]
            - promoted.coords[0, promoted_sidechain_atoms[0]],
            dim=1,
        )
    )
    assert sidechain_refine_delta > 1.0e-6

    moving_mask = _refinable_atom_mask(reference, ligand_block, sidechain_blocks)
    torch.testing.assert_close(
        final.pose_stack.coords[0, ~moving_mask],
        reference.coords[0, ~moving_mask],
        rtol=0.0,
        atol=1.0e-6,
    )
    assert (
        _bad_bond_count(
            reference,
            final.pose_stack,
            (ligand_block,) + sidechain_blocks,
        )
        == 0
    )
    assert torch.isfinite(final.complex_energies).all()
    assert torch.all(final.complex_energies <= final.pre_refine_energies + 1.0e-8)

    exact_sfxn = beta2016_score_function(device=reference.device, param_db=param_db)
    raw_receptor_energy = _score_pose_stack(
        _receptor_only_pose_stack(reference, ligand_block).split(0), exact_sfxn
    )[0]
    assert final.free_receptor_energies[0, 0] <= raw_receptor_energy + 1.0e-8
    assert not torch.equal(final.free_receptor_energies[0, 0], raw_receptor_energy)
    apo_before = captured_apo["before"]
    apo_after = captured_apo["after"]
    apo_mask = captured_apo["coord_mask"][0]
    torch.testing.assert_close(
        apo_after.coords[0, ~apo_mask],
        apo_before.coords[0, ~apo_mask],
        rtol=0.0,
        atol=1.0e-6,
    )
    assert torch.any(
        torch.linalg.vector_norm(
            apo_after.coords[0, apo_mask] - apo_before.coords[0, apo_mask], dim=1
        )
        > 1.0e-6
    )
    real_blocks = torch.nonzero(
        reference.block_type_ind64[0] >= 0, as_tuple=False
    ).flatten()
    keep_blocks = real_blocks[real_blocks != ligand_block].tolist()
    source_to_receptor = {
        source_block: receptor_block
        for receptor_block, source_block in enumerate(keep_blocks)
    }
    assert (
        _bad_bond_count(
            apo_before,
            apo_after,
            tuple(source_to_receptor[block] for block in sidechain_blocks),
        )
        == 0
    )
    torch.testing.assert_close(
        final.dH,
        final.complex_energies
        - final.free_ligand_energies
        - final.free_receptor_energies,
    )
    print(
        "cpu fp64 flexible sidechain refine delta, apo raw/relaxed/delta, dH:",
        float(sidechain_refine_delta),
        float(raw_receptor_energy),
        float(final.free_receptor_energies[0, 0]),
        float(final.free_receptor_energies[0, 0] - raw_receptor_energy),
        float(final.dH[0, 0]),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.slow
def test_cdk2_grid_docking_exact_finalization_and_dg_assembly():
    cpu_reference, param_db = _load_cdk2_pose()
    ligand_block = _ligand_block(cpu_reference)
    grid_backend = GridBackend.from_pose_stack(
        cpu_reference, ligand_block, param_db, kin_dtype=torch.float32
    )
    reference, _ = _load_cdk2_pose_on_device(torch.device("cuda"))
    result = run_docking(
        reference,
        grid_backend,
        schedule=GASchedule(
            generations=1,
            npool=2,
            rmsdthreshold=0.0,
            pmut=0.2,
            maxiter=1,
        ),
        seed=20260824,
        finalize=True,
        top_k=2,
    )
    final = result.finalization
    assert final is not None
    assert final.pose_stack.n_poses == 2
    assert torch.isfinite(final.pose_stack.coords).all()
    assert torch.isfinite(final.dG).all()
    assert torch.all(final.complex_energies <= final.pre_refine_energies + 5.0e-3)
    assert torch.any(final.complex_energies < final.pre_refine_energies)
    torch.testing.assert_close(
        final.dH,
        final.complex_energies
        - final.free_ligand_energies
        - final.free_receptor_energies,
    )
    torch.testing.assert_close(final.TdS, 0.4 * final.nchi.to(final.TdS.dtype))
    torch.testing.assert_close(final.dG, final.dH + final.TdS)
    torch.testing.assert_close(
        final.free_receptor_energies[:, 1:],
        final.free_receptor_energies[:, :1],
        rtol=0.0,
        atol=0.0,
    )
    # Default top_pose_metric="score" sorts candidates by exact complex energy.
    assert torch.all(final.complex_energies[:, 1:] >= final.complex_energies[:, :-1])
    torch.testing.assert_close(result.ranked_energies, final.dG)
    torch.testing.assert_close(result.dH, final.dH)
    torch.testing.assert_close(result.TdS, final.TdS)
    torch.testing.assert_close(result.dG, final.dG)

    receptor_atoms = torch.arange(
        int(reference.block_coord_offset64[0, ligand_block]),
        device=reference.device,
    )
    torch.testing.assert_close(
        final.pose_stack.coords[:, receptor_atoms],
        reference.coords[:, receptor_atoms].expand(2, -1, -1),
        rtol=0.0,
        atol=0.0,
    )
    print(
        "cdk2 exact beta2016 pre/post:",
        final.pre_refine_energies.detach().cpu().tolist(),
        final.complex_energies.detach().cpu().tolist(),
        "dH/TdS/dG:",
        final.dH.detach().cpu().tolist(),
        final.TdS.detach().cpu().tolist(),
        final.dG.detach().cpu().tolist(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.slow
def test_cdk2_flexible_grid_docking_exact_finalization_e2e():
    cpu_reference, param_db = _load_cdk2_pose()
    ligand_block = _ligand_block(cpu_reference)
    sidechain_blocks = _flexible_sidechains(cpu_reference, ligand_block)
    grid_backend = GridBackend.from_pose_stack(
        cpu_reference,
        ligand_block,
        param_db,
        kin_dtype=torch.float32,
        flexible_residues=sidechain_blocks,
    )
    reference, _ = _load_cdk2_pose_on_device(torch.device("cuda"))
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = run_docking(
        reference,
        grid_backend,
        schedule=GASchedule(
            generations=1,
            npool=2,
            rmsdthreshold=0.0,
            pmut=0.2,
            maxiter=1,
        ),
        seed=20260826,
        finalize=True,
        top_k=2,
    )
    torch.cuda.synchronize()
    wall_seconds = time.perf_counter() - started

    final = result.finalization
    assert final is not None
    assert torch.isfinite(final.dG).all()
    assert torch.all(final.complex_energies <= final.pre_refine_energies + 5.0e-3)
    block_local_atoms = _sidechain_block_atoms(search_layout(reference, grid_backend))
    sidechain_atoms = _mapped_atom_indices(final.pose_stack, block_local_atoms)
    displacement = torch.linalg.vector_norm(
        final.pose_stack.coords[0, sidechain_atoms[0]]
        - reference.coords[0, sidechain_atoms[0]],
        dim=1,
    )
    assert torch.any(displacement > 1.0e-5)

    moving_mask = _refinable_atom_mask(reference, ligand_block, sidechain_blocks)
    torch.testing.assert_close(
        final.pose_stack.coords[0, ~moving_mask],
        reference.coords[0, ~moving_mask],
        rtol=0.0,
        atol=1.0e-6,
    )
    bad_bonds = _bad_bond_count(
        reference,
        final.pose_stack,
        (ligand_block,) + sidechain_blocks,
    )
    ligand_atoms = _ligand_atom_indices(reference, ligand_block)[0]
    rmsd_to_native = torch.sqrt(
        torch.mean(
            torch.sum(
                (
                    final.pose_stack.coords[0, ligand_atoms]
                    - reference.coords[0, ligand_atoms]
                )
                ** 2,
                dim=1,
            )
        )
    )
    print(
        "flexible cdk2 finalized RMSD, wall_s, moved_sidechain_atoms, " "bad_bonds:",
        float(rmsd_to_native),
        wall_seconds,
        int(torch.sum(displacement > 1.0e-5)),
        bad_bonds,
    )
    assert bad_bonds == 0


@pytest.mark.parametrize("explicit_database", [False, True])
def test_free_state_constraints_do_not_modify_exact_weights(
    ubq_pdb, monkeypatch, explicit_database
):
    import attr
    from tmol import pose_stack_from_file, ScoreType

    # Two disconnected standard residues exercise the optional default database.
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

    # Deterministic displacement leaves a nonzero restraint energy to exclude
    # from the free-state score, without depending on minimizer convergence.
    def move(pose, *args, **kwargs):
        return attr.evolve(pose, coords=pose.coords + 0.1)

    monkeypatch.setattr(finalization_module, "run_cart_min", move)
    try:
        ligand_energy, _ = finalization_module._free_state_energies(
            pose, pose, exact, database, 1, ()
        )
        torch.testing.assert_close(
            exact.get_weight(ScoreType.constraint), original_weight
        )
        expected = _score_pose_stack(move(movable_pose_stack(pose, 1)), exact)
        torch.testing.assert_close(ligand_energy, expected)
    finally:
        exact.set_weight(ScoreType.constraint, original_weight)


def test_refine_repack_offers_rotamers(cdk2_pose_and_db):
    """A repacking refinement must give the movable blocks real rotamer choices.

    The block restriction alone leaves only the fallback sampler, whose single
    rotamer is the input conformation, so the packer cannot move a sidechain.
    """
    pose_stack, param_db = cdk2_pose_and_db
    sfxn = ScoreFunction(param_db, device=pose_stack.device)
    blocks = (3, 4)

    def build(repack):
        task = PackerTask(pose_stack, PackerPalette())
        for operation in refine_task_operations(pose_stack, sfxn, blocks, repack):
            operation(task)
        return task

    assert not any(
        isinstance(s, DunbrackChiSampler)
        for s in build(repack=False).conformer_samplers
    )

    task = build(repack=True)
    assert any(isinstance(s, DunbrackChiSampler) for s in task.conformer_samplers)
    packable = task.per_block_is_block_type_allowed.any(dim=-1)
    assert packable[0, list(blocks)].all()
    assert int(packable[0].sum()) == len(blocks)

    assert refine_task_operations(pose_stack, sfxn, None, True) == []


def test_finalize_without_top_k_uses_protocol_count_capped_by_pool():
    """``finalize`` with no ``top_k`` takes the protocol's count, at most the pool."""
    reference, param_db = _load_cdk2_pose()
    ligand_block = _ligand_block(reference)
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
    ligand = _ligand_block(reference)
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

    monkeypatch.setattr(finalization_module, "_refine_cartesian", cartesian)
    monkeypatch.setattr(finalization_module, "_refine_torsion", torsion)
    monkeypatch.setattr(finalization_module, "_score_pose_stack", lambda *args: None)
    with pytest.raises(StopProbe):
        finalization_module._finalize_promoted(
            reference, backend, protocol, "score", reference, None, layout
        )
    assert observed["space"] == space
    assert observed["blocks"] == expected_blocks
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
    ligand = _ligand_block(pose)
    mask = finalization_module._ligand_atom_mask(pose, ligand)
    released = []
    sfxn = beta2016_score_function(device=pose.device, param_db=db)

    class IdentityMinimizer:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, candidate, *args, **kwargs):
            torch.testing.assert_close(
                candidate.coords[~mask], pose.coords[~mask], rtol=0, atol=0
            )
            return candidate

        def release_retained_state(self):
            released.append(True)

    def repack(candidate, sfxn, *, minimizer, **kwargs):
        minimizer.release_retained_state()
        changed = attr.evolve(candidate, coords=candidate.coords + 0.25)
        return minimizer(changed, sfxn)

    monkeypatch.setattr(
        finalization_module, "CartesianRelaxMinimizer", IdentityMinimizer
    )
    monkeypatch.setattr(finalization_module, "KinematicMinimizer", IdentityMinimizer)
    monkeypatch.setattr(
        finalization_module,
        "per_pose_fold_forest_and_move_map",
        lambda *args: (None, None),
    )
    monkeypatch.setattr(finalization_module, "fast_relax", repack)
    monkeypatch.setattr(
        finalization_module,
        "_score_pose_stack",
        lambda pose, sfxn: torch.zeros(pose.n_poses),
    )
    protocol = RefineProtocol(steps=(), repack=True, space=space)
    if space == "cartesian":
        refined, _ = finalization_module._refine_cartesian(
            pose, sfxn, db, mask, protocol, ()
        )
    else:
        refined, _ = finalization_module._refine_torsion(
            pose, sfxn, db, ligand, mask, protocol, ()
        )
    torch.testing.assert_close(refined.coords[mask], pose.coords[mask] + 0.25)
    assert released == [True]


def test_torsion_repacking_preserves_fixed_receptor(cdk2_pose_and_db):
    pose, db = cdk2_pose_and_db
    ligand = _ligand_block(pose)
    blocks = _flexible_sidechains(pose, ligand, count=1)
    atoms = finalization_module._refinement_sidechain_atoms(pose, ligand, blocks)
    mask = finalization_module._ligand_atom_mask(pose, ligand)
    mask.scatter_(1, _mapped_atom_indices(pose, atoms), True)
    sfxn = beta2016_score_function(device=pose.device, param_db=db)
    protocol = RefineProtocol(
        steps=({"fa_rep_pack_frac": 1.0, "fa_rep_min_frac": 1.0, "min_rtol": 0.01},),
        max_iter=2,
        space="torsion",
        repack=True,
        sidechains=blocks,
    )
    refined, energy = finalization_module._refine_torsion(
        pose, sfxn, db, ligand, mask, protocol, blocks
    )
    assert torch.isfinite(energy).all()
    assert torch.isfinite(refined.coords).all()
    torch.testing.assert_close(
        refined.coords[~mask], pose.coords[~mask], rtol=0, atol=0
    )
