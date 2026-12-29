"""M13a-2 gates for flexible-sidechain grid search and restoration."""

from __future__ import annotations

import pytest
import torch

from tmol.dock import GASchedule, GridBackend, run_docking, select_pocket_residues
from tmol.dock.ga import LigandGeneLayout
from tmol.dock.ligand_dofs import _block_kinforest_nodes, build_ligand_docking_dofs
from tmol.dock.scoring_backend import _LightweightGridObjective
from tmol.score import beta2016_score_function
from tmol.score._score_types import ScoreType
from tmol.score.gridscore import GridScorer
from tmol.score.gridscore._movable import (
    movable_block_mapping,
    movable_pose_stack,
    sidechain_context_blocks,
)
from tmol.score.gridscore.live_hbond import score_ligand_hbond
from tmol.score.gridscore.live_ligand_intra import (
    build_live_ligand_intra_data,
    score_ligand_intra,
)
from tmol.tests.dock.test_flexible_sidechain_dofs import _connected_chi_blocks
from tmol.tests.ligand.complexes import find_ligand_block, load_target_pose


def _cdk2_sidechain_blocks(reference, ligand_block):
    selected = select_pocket_residues(reference, ligand_block, cutoff=6.0)
    return _connected_chi_blocks(reference, ligand_block, selected)[:2]


def _movable_layout(reference, ligand_block, sidechain_blocks):
    movable = movable_pose_stack(reference, ligand_block, sidechain_blocks)
    _, compact_sidechains, _ = movable_block_mapping(
        reference, ligand_block, sidechain_blocks
    )
    docking_dofs = build_ligand_docking_dofs(
        movable, 0, sidechain_blocks=compact_sidechains
    )
    return (
        movable,
        docking_dofs,
        LigandGeneLayout.from_pose_stack(movable, docking_dofs),
    )


def _exact_movable_oracle(movable, param_db, context_blocks=()):
    sfxn = beta2016_score_function(device=torch.device("cpu"), param_db=param_db)
    pairs = sfxn.render_block_pair_scoring_module(movable)(movable.coords)
    if context_blocks:
        ctx = torch.tensor(context_blocks, dtype=torch.int64)
        pairs[:, ctx, ctx] = 0
    return pairs.sum(dim=(1, 2))


def test_movable_whole_pose_score_matches_exact_beta2016_fp64(cdk2_pose_and_db):
    reference, param_db = cdk2_pose_and_db
    ligand_block = find_ligand_block(reference)
    sidechain_blocks = _cdk2_sidechain_blocks(reference, ligand_block)
    movable, docking_dofs, layout = _movable_layout(
        reference, ligand_block, sidechain_blocks
    )
    genes = layout.genes_from_pose_stack(movable)
    genes[:, 0] += 0.08
    genes[:, 6] += 0.11
    genes[:, 6 + len(docking_dofs.torsions)] -= 0.17
    moved = layout.pose_stack_from_genes(genes)

    data = build_live_ligand_intra_data(
        reference, ligand_block, param_db, sidechain_blocks=sidechain_blocks
    )
    actual = score_ligand_intra(data, moved.coords)
    expected = _exact_movable_oracle(moved, param_db, data.context_block_indices)
    assert actual.numel() > 0
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1.0e-4)


@pytest.mark.slow
def test_movable_block_pairs_match_full_connected_complex_fp64(cdk2_pose_and_db):
    reference, param_db = cdk2_pose_and_db
    ligand_block = find_ligand_block(reference)
    sidechain_blocks = _cdk2_sidechain_blocks(reference, ligand_block)
    movable, _, _ = _movable_layout(reference, ligand_block, sidechain_blocks)
    source_blocks, compact_sidechains, compact_context = movable_block_mapping(
        reference, ligand_block, sidechain_blocks
    )

    sfxn = beta2016_score_function(device=torch.device("cpu"), param_db=param_db)
    compact_pairs = sfxn.render_block_pair_scoring_module(movable)(
        movable.coords, sum_terms=False
    )
    full_pairs = sfxn.render_block_pair_scoring_module(reference)(
        reference.coords, sum_terms=False
    )
    src = torch.tensor(source_blocks, dtype=torch.int64)
    expected_pairs = full_pairs.index_select(2, src).index_select(3, src)

    # Fold both tensors to triangle-agnostic form since compacting moves ligand to block 0.
    compact_sym = compact_pairs + compact_pairs.transpose(2, 3)
    expected_sym = expected_pairs + expected_pairs.transpose(2, 3)

    compare_mask = torch.ones(
        (len(source_blocks), len(source_blocks)), dtype=torch.bool
    )
    for compact_block in compact_context:
        compare_mask[compact_block, compact_block] = False

    # Restrict strict per-pair equality to score types optimized over flexible search
    # (backbone-constant rama/omega/p_aa_pp differ by a fixed constant at truncated boundaries).
    score_types = tuple(sfxn.all_score_types())
    backbone_constant = {
        name for name in ("rama", "omega", "p_aa_pp") if hasattr(ScoreType, name)
    }
    term_keep = torch.tensor(
        [st.name not in backbone_constant for st in score_types], dtype=torch.bool
    )
    compact_pair = compact_sym[term_keep][:, :, compare_mask]
    expected_pair = expected_sym[term_keep][:, :, compare_mask]
    assert compact_pair.numel() > 0
    torch.testing.assert_close(
        compact_pair,
        expected_pair,
        rtol=0.0,
        atol=1.0e-4,
    )

    # Explicit backbone-dependent Dunbrack: total rotamer energy per flexible block matches.
    dun_types = (
        ScoreType.dunbrack_rot,
        ScoreType.dunbrack_rotdev,
        ScoreType.dunbrack_semirot,
    )
    dun_idx = torch.tensor(
        [score_types.index(st) for st in dun_types], dtype=torch.int64
    )
    sel = torch.tensor(compact_sidechains, dtype=torch.int64)
    compact_dun = compact_sym[dun_idx][:, :, sel, :].sum(dim=(0, -1))
    expected_dun = expected_sym[dun_idx][:, :, sel, :].sum(dim=(0, -1))
    assert compact_dun.numel() > 0
    torch.testing.assert_close(
        compact_dun,
        expected_dun,
        rtol=0.0,
        atol=1.0e-4,
    )


@pytest.mark.slow
def test_flexible_grid_atom_partition_and_score_decomposition_fp64(cdk2_pose_and_db):
    reference, param_db = cdk2_pose_and_db
    ligand_block = find_ligand_block(reference)
    sidechain_blocks = _cdk2_sidechain_blocks(reference, ligand_block)
    backend = GridBackend.from_pose_stack(
        reference,
        ligand_block,
        param_db,
        kin_dtype=torch.float64,
        flexible_residues=torch.tensor(sidechain_blocks),
    )
    movable, docking_dofs, layout = _movable_layout(
        reference, ligand_block, sidechain_blocks
    )
    expected_grid_atoms = torch.cat(
        (
            torch.arange(movable.block_type(0, 0).n_atoms, dtype=torch.int64),
            layout.sidechain_atom_indices[0],
        )
    )
    assert torch.equal(backend.grid_atom_indices, expected_grid_atoms)
    for live in (backend.live_hbond, backend.live_lk_ball, backend.live_ligand_intra):
        assert live.n_ligand_atoms == movable.max_n_pose_atoms

    pbt = reference.packed_block_types
    context_blocks = sidechain_context_blocks(reference, ligand_block, sidechain_blocks)
    assert backend.context_blocks == context_blocks
    excluded = {ligand_block, *sidechain_blocks, *context_blocks}
    expected_receptor_heavy = torch.stack(
        [
            reference.coords[0, int(reference.block_coord_offset64[0, block]) + atom]
            for block in range(reference.max_n_blocks)
            for bti in (int(reference.block_type_ind64[0, block]),)
            if bti >= 0 and block not in excluded
            for atom in range(pbt.active_block_types[bti].n_atoms)
            if int(pbt.hbpbt_params.is_hydrogen[bti, atom]) == 0
        ]
    )
    torch.testing.assert_close(
        backend.live_lk_ball.receptor_coords,
        expected_receptor_heavy,
        rtol=0.0,
        atol=0.0,
    )
    assert backend.live_ligand_intra.ligand_pose_stack.max_n_blocks == (
        1 + len(sidechain_blocks) + len(context_blocks)
    )
    full = backend.for_ligand_block(0)._score_ligand_coordinates(movable.coords)
    sfxn = beta2016_score_function(
        device=torch.device("cpu"), param_db=backend.param_db
    )

    def scorer(**terms):
        return GridScorer(
            backend.grids,
            backend.ligand_atom_types,
            backend.ligand_charges,
            device="cpu",
            dtype=torch.float64,
            score_function=sfxn,
            grid_atoms=backend.grid_atom_indices,
            **terms,
        )

    grid_only = scorer()(movable.coords)
    hbond = scorer(live_hbond=backend.live_hbond)(movable.coords) - grid_only
    lk_ball = (
        scorer(live_lk_ball=backend.live_lk_ball, lk_ball_grid=backend.lk_ball_grid)(
            movable.coords
        )
        - grid_only
    )
    torch.testing.assert_close(
        hbond,
        sfxn.get_weight(ScoreType.hbond)
        * score_ligand_hbond(backend.live_hbond, movable.coords),
        rtol=0.0,
        atol=1.0e-10,
    )
    interface = scorer(
        live_hbond=backend.live_hbond,
        live_lk_ball=backend.live_lk_ball,
        lk_ball_grid=backend.lk_ball_grid,
    )(movable.coords)
    intra = score_ligand_intra(backend.live_ligand_intra, movable.coords)
    torch.testing.assert_close(
        interface, grid_only + hbond + lk_ball, rtol=0.0, atol=1.0e-10
    )
    torch.testing.assert_close(
        full, grid_only + hbond + lk_ball + intra, rtol=0.0, atol=1.0e-10
    )

    objective = _LightweightGridObjective(
        backend.for_ligand_block(0), movable, docking_dofs, torch.float64, None
    )
    masked = objective.initial_masked_dofs
    _, dof_gradient = objective.energy_and_gradient(masked)
    mapping = docking_dofs.sidechain_torsions[0]
    block_nodes = _block_kinforest_nodes(
        movable,
        mapping.block,
        movable.block_type(0, mapping.block).n_atoms,
        objective.forest.id,
    )
    flat_key = block_nodes[0, mapping.raw_atom] * 9 + int(mapping.dof_type)
    sc_col = torch.nonzero(objective.dof_flat_idx == flat_key, as_tuple=False).flatten()
    assert sc_col.numel() == 1
    sc_col = int(sc_col[0])
    step = 1.0e-6
    plus, minus = masked.clone(), masked.clone()
    plus[sc_col] += step
    minus[sc_col] -= step
    finite = (
        objective.energy_and_gradient(plus)[0][0]
        - objective.energy_and_gradient(minus)[0][0]
    ) / (2.0 * step)
    assert torch.abs(dof_gradient[sc_col]) > 1.0e-8
    torch.testing.assert_close(dof_gradient[sc_col], finite, rtol=2.0e-4, atol=2.0e-4)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_flexible_grid_search_moves_sidechain_and_restores_full_complex(
    cdk2_pose_and_db,
):
    cpu_reference, param_db = cdk2_pose_and_db
    ligand_block = find_ligand_block(cpu_reference)
    sidechain_blocks = _cdk2_sidechain_blocks(cpu_reference, ligand_block)
    backend = GridBackend.from_pose_stack(
        cpu_reference,
        ligand_block,
        param_db,
        kin_dtype=torch.float32,
        flexible_residues=sidechain_blocks,
    )
    cpu_movable, _, _ = _movable_layout(cpu_reference, ligand_block, sidechain_blocks)
    scorer_b = backend.for_ligand_block(0)
    cpu_energy, cpu_gradient = scorer_b._score_ligand_coordinates_with_gradients(
        cpu_movable.coords
    )
    cuda_energy, cuda_gradient = scorer_b._score_ligand_coordinates_with_gradients(
        cpu_movable.coords.to(device="cuda")
    )
    assert cpu_energy.numel() > 0
    assert cpu_gradient.numel() > 0
    torch.testing.assert_close(cuda_energy.cpu(), cpu_energy, rtol=1.0e-10, atol=1.0e-8)
    torch.testing.assert_close(
        cuda_gradient.cpu(), cpu_gradient, rtol=1.0e-6, atol=2.0e-7
    )

    reference, _ = load_target_pose(device=torch.device("cuda"))
    movable, _, layout = _movable_layout(reference, ligand_block, sidechain_blocks)
    native_score = scorer_b.score(movable)[0]
    torch.cuda.synchronize()
    result = run_docking(
        reference,
        backend,
        schedule=GASchedule(
            generations=1, npool=8, rmsdthreshold=0.0, pmut=0.2, maxiter=10
        ),
        seed=20260825,
        initialization="jitter",
    )
    torch.cuda.synchronize()
    assert torch.isfinite(result.best_energies).all()
    assert result.best_energies[0] <= native_score + 1.0e-5

    bad_bonds = 0
    for source_block in (ligand_block,) + sidechain_blocks:
        bt = reference.block_type(0, source_block)
        bonds = torch.tensor(
            bt.bond_indices[::2], dtype=torch.int64, device=reference.device
        )
        off = reference.block_coord_offset64[0, source_block]
        before = torch.linalg.vector_norm(
            reference.coords[0, off + bonds[:, 0]]
            - reference.coords[0, off + bonds[:, 1]],
            dim=1,
        )
        after = torch.linalg.vector_norm(
            result.best_pose_stack.coords[0, off + bonds[:, 0]]
            - result.best_pose_stack.coords[0, off + bonds[:, 1]],
            dim=1,
        )
        bad_bonds += int(torch.sum(torch.abs(after - before) > 2.0e-4))

    moved_count = 0
    _, compact_sidechains, _ = movable_block_mapping(
        reference, ligand_block, sidechain_blocks
    )
    for compact_block, source_block in zip(compact_sidechains, sidechain_blocks):
        compact_start = int(movable.block_coord_offset64[0, compact_block])
        bt = reference.block_type(0, source_block)
        compact_atoms = layout.sidechain_atom_indices[0]
        local_atoms = (
            compact_atoms[
                (compact_atoms >= compact_start)
                & (compact_atoms < compact_start + bt.n_atoms)
            ]
            - compact_start
        )
        source_atoms = reference.block_coord_offset64[0, source_block] + local_atoms
        disp = torch.linalg.vector_norm(
            result.best_pose_stack.coords[0, source_atoms]
            - reference.coords[0, source_atoms],
            dim=1,
        )
        moved_count += int(torch.sum(disp > 1.0e-5))

        bb_local = torch.tensor(
            [
                i
                for i, atom in enumerate(bt.atoms)
                if atom.name in {"N", "CA", "C", "O", "OXT"}
            ],
            dtype=torch.int64,
            device=reference.device,
        )
        bb_atoms = reference.block_coord_offset64[0, source_block] + bb_local
        torch.testing.assert_close(
            result.best_pose_stack.coords[0, bb_atoms],
            reference.coords[0, bb_atoms],
            rtol=0.0,
            atol=0.0,
        )

    assert moved_count > 0
    assert bad_bonds == 0
