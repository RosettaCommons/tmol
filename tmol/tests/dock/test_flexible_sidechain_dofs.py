"""M13a-1 gates for flexible-pocket sidechain DOF plumbing."""

from __future__ import annotations

import torch

from tmol.dock import select_pocket_residues
from tmol.dock.ga import (
    LigandGeneLayout,
    RandomPlacement,
    _block_heavy_coords,
    _canonicalize_genes,
    _random_initial_genes,
    crossover,
    mutate,
)
from tmol.dock.ligand_dofs import build_ligand_docking_dofs
from tmol.pose import repeat_pose_stack
from tmol.score.gridscore._movable import movable_block_mapping, movable_pose_stack
from tmol.tests.ligand.complexes import find_ligand_block


def _connected_chi_blocks(pose_stack, ligand_block, selected):
    lig_coords = _block_heavy_coords(pose_stack, ligand_block)
    candidates = []
    for block in selected.detach().cpu().tolist():
        if not pose_stack.block_type(0, block).n_sc_torsions:
            continue
        partners = pose_stack.inter_residue_connections64[0, block, :, 0]
        for partner in partners[partners >= 0].detach().cpu().tolist():
            if (
                partner == ligand_block
                or int(pose_stack.block_type_ind64[0, partner]) < 0
            ):
                continue
            pt = pose_stack.block_type(0, partner)
            if pt.properties.polymer.is_polymer and pt.n_sc_torsions:
                dist = float(
                    torch.amin(
                        torch.cdist(_block_heavy_coords(pose_stack, block), lig_coords)
                    )
                )
                candidates.append((dist, tuple(sorted((block, partner)))))
    assert candidates, "cdk2 pocket must have a contacting chi next to another chi"
    return min(candidates)[1]


def _one_sidechain_movable_pose(full_pose):
    ligand_block = find_ligand_block(full_pose)
    selected = select_pocket_residues(full_pose, ligand_block, cutoff=6.0)
    sc_block = _connected_chi_blocks(full_pose, ligand_block, selected)[0]
    movable = movable_pose_stack(full_pose, ligand_block, (sc_block,))
    _, compact_sidechains, _ = movable_block_mapping(
        full_pose, ligand_block, (sc_block,)
    )
    return movable, compact_sidechains[0]


def test_ga_operators_handle_appended_sidechain_chis(cdk2_pose_and_db):
    one_pose, compact_sidechain = _one_sidechain_movable_pose(cdk2_pose_and_db[0])
    pose_stack = repeat_pose_stack(one_pose, 4)
    docking_dofs = build_ligand_docking_dofs(
        pose_stack, ligand_block=0, sidechain_blocks=(compact_sidechain,)
    )
    layout = LigandGeneLayout.from_pose_stack(pose_stack, docking_dofs)
    genes = layout.genes_from_pose_stack(pose_stack)
    sidechain_start = 6 + len(docking_dofs.torsions)
    assert docking_dofs.sidechain_torsions
    assert genes.shape == (4, sidechain_start + len(docking_dofs.sidechain_torsions))

    outside = genes.clone()
    outside[:, 6:] += 5.0 * torch.pi
    parent2 = genes.clone()
    parent2[:, 6:] -= 5.0 * torch.pi
    generator = torch.Generator(device=genes.device).manual_seed(4815)

    operations = (
        ("canonicalize", _canonicalize_genes(outside)),
        (
            "mutate",
            mutate(
                genes,
                generator=generator,
                rtmutation_rate=0.0,
                torsmutation_rate=1.0,
                torsion_width=2.0 * torch.pi,
            ),
        ),
        ("crossover", crossover(outside, parent2, generator=generator)),
        (
            "randomize",
            _random_initial_genes(
                layout,
                pocket_bounds=None,
                placement=RandomPlacement(),
                generator=generator,
            ),
        ),
    )

    pose_indices = torch.arange(pose_stack.n_poses)[:, None]
    ligand_indices = (
        pose_stack.block_coord_offset64[:, 0, None] + layout.ligand_local_atoms[None, :]
    )
    for operator_name, operated in operations:
        assert operated.shape == genes.shape
        assert torch.all(operated[:, sidechain_start:] > -torch.pi)
        assert torch.all(operated[:, sidechain_start:] <= torch.pi)
        decoded = layout.pose_stack_from_genes(operated)
        assert torch.all(torch.isfinite(decoded.coords[pose_indices, ligand_indices]))

        recovered_decoded = layout.pose_stack_from_genes(
            layout.genes_from_pose_stack(decoded)
        )
        rec_sc = recovered_decoded.coords[pose_indices, layout.sidechain_atom_indices]
        dec_sc = decoded.coords[pose_indices, layout.sidechain_atom_indices]
        sidechain_error = torch.amax(torch.abs(rec_sc - dec_sc), dim=(1, 2))
        torch.testing.assert_close(rec_sc, dec_sc, rtol=0.0, atol=1.0e-8)
        assert bool(torch.all(sidechain_error < 1.0e-8))
        print(
            "GA sidechain decode/encode/decode per-pose max_A:",
            operator_name,
            sidechain_error.tolist(),
        )


def test_grouped_operators_keep_rotamers_intact():
    """A residue's chis mutate and cross over as one unit."""
    groups = torch.tensor([0, 1, 2, 2, 3, 3])
    parent1, parent2 = torch.zeros((64, 12)), torch.ones((64, 12))
    generator = torch.Generator().manual_seed(17)

    crossed = crossover(
        parent1, parent2, generator=generator, groups=groups, n_ligand_groups=2
    )
    for first, second in ((8, 9), (10, 11)):
        assert torch.equal(crossed[:, first], crossed[:, second])

    mutated = mutate(
        parent1,
        generator=generator,
        rtmutation_rate=0.0,
        torsmutation_rate=1.0,
        groups=groups,
        n_ligand_groups=2,
        mutable_groups=2,
    )
    assert torch.all(mutated[:, 8:] == 0.0) and torch.any(mutated[:, 6:8] != 0.0)
