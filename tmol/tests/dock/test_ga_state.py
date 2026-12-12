"""Population genes, coordinates and chemistry must describe the same candidates."""

from types import SimpleNamespace

import attr
import torch

from tmol import pose_stack_from_file
from tmol.dock.ga import GAPool, LigandGeneLayout, detect_metal_variants, update_pool
from tmol.dock.ligand_dofs import build_ligand_docking_dofs
from tmol.pose import repeat_pose_stack
from tmol.tests.dock.test_ligand_dof_roundtrip import _ligand_block
from tmol.tests.dock.test_metal_backend import _BareBackend


def test_detection_and_rebinding_preserve_gene_frame(cdk2_pose_and_db):
    pose, _ = cdk2_pose_and_db
    block = _ligand_block(pose)
    layout = LigandGeneLayout.from_pose_stack(
        pose, build_ligand_docking_dofs(pose, block)
    )
    genes = layout.genes_from_raw_dofs(layout.base_raw_dofs)
    genes[:, 3:6] = genes.new_tensor([0.3, -0.2, 0.4])
    genes[:, 6:] += 0.2
    proposed = layout.pose_stack_from_genes(genes)
    detected, unchanged = detect_metal_variants(proposed, layout, _BareBackend())
    assert detected is proposed
    assert unchanged is layout
    rebound = layout.rebound(proposed)
    torch.testing.assert_close(
        rebound.pose_stack_from_genes(genes).coords, proposed.coords, rtol=0, atol=1e-6
    )
    # Rebinding again must not accumulate the proposed rotation or torsions.
    torch.testing.assert_close(
        rebound.rebound(proposed).pose_stack_from_genes(genes).coords,
        proposed.coords,
        rtol=0,
        atol=1e-6,
    )


def test_pool_selection_keeps_topology_and_precision(ubq_pdb, torch_device):
    def population(start, energy):
        pose = pose_stack_from_file(
            ubq_pdb,
            device=torch_device,
            residue_start=start,
            residue_end=start + 1,
            optimize_hydrogens=False,
        )
        pose = repeat_pose_stack(pose, 2)
        coords = pose.coords.double() + 0.123456789
        return GAPool(
            torch.zeros((2, 6), device=torch_device),
            attr.evolve(pose, coords=coords),
            torch.tensor(energy, device=torch_device),
            2,
        )

    parents = population(0, [1.0, -2.0])
    children = population(1, [-3.0, 2.0])
    result = update_pool(
        parents,
        children,
        SimpleNamespace(ligand_heavy_coords=lambda p: p.coords[:, :1]),
        npool=2,
        rmsdthreshold=0,
    )
    for row, source in enumerate((children.pose_stack, parents.pose_stack)):
        torch.testing.assert_close(
            result.pose_stack.block_type_ind64[row], source.block_type_ind64[0]
        )
        n = source.coords.shape[1]
        torch.testing.assert_close(
            result.pose_stack.coords[row, :n], source.coords[0], rtol=0, atol=0
        )
        torch.testing.assert_close(
            result.pose_stack.block_coord_offset64[row], source.block_coord_offset64[0]
        )
    assert result.pose_stack.coords.dtype == torch.float64


def test_metal_variants_and_selection_preserve_genes():
    import numpy as np
    import biotite.structure as struc
    from tmol import pose_stack_from_atom_array
    from tmol.ligand import (
        prepare_ligand_from_smiles,
        nonstandard_residue_info_from_smiles_via_mol2,
    )
    from tmol.dock import ExactBackend
    from tmol.dock._metal_context import released_ligand
    from tmol.dock.ga import search_layout, optimize_generation

    db, _ = prepare_ligand_from_smiles("CCCS", res_name="LIG", protonate=False, seed=17)
    info = nonstandard_residue_info_from_smiles_via_mol2(
        "CCCS", res_name="LIG", protonate=False, seed=17
    )
    atoms = info.atom_array
    sulfur = atoms.coord[np.where(atoms.element == "S")[0][0]]
    metal = struc.AtomArray(1)
    metal.coord[0] = sulfur + np.array([2.3, 0, 0])
    metal.atom_name[:] = "ZN"
    metal.element[:] = "Zn"
    metal.res_name[:] = "ZN"
    metal.chain_id[:] = "Z"
    metal.res_id[:] = 1
    metal.hetero[:] = True
    pose = pose_stack_from_atom_array(
        atoms + metal, device=torch.device("cpu"), param_db=db, optimize_hydrogens=False
    )
    pose = released_ligand(pose, 0)
    backend = ExactBackend.from_pose_stack(pose, 0, param_db=db)
    view = search_layout(pose, backend)
    pose = repeat_pose_stack(view.pose_stack, 2)
    pose = attr.evolve(pose, coords=pose.coords.double())
    layout = LigandGeneLayout.from_pose_stack(pose, build_ligand_docking_dofs(pose, 0))
    genes = layout.genes_from_raw_dofs(layout.base_raw_dofs)
    genes[:, 3:6] = genes.new_tensor([0.1, -0.05, 0.1])
    genes[1, 0] += 12
    proposed = layout.pose_stack_from_genes(genes)
    detected, rebound = detect_metal_variants(proposed, layout, view.backend)
    assert (
        int(detected.n_ats_per_block[0, 0]) == int(proposed.n_ats_per_block[0, 0]) - 1
    )
    assert int(detected.n_ats_per_block[1, 0]) == int(proposed.n_ats_per_block[1, 0])
    torch.testing.assert_close(
        rebound.ligand_heavy_coords(rebound.pose_stack_from_genes(genes)),
        rebound.ligand_heavy_coords(detected),
        rtol=0,
        atol=2e-5,
    )

    parents = GAPool(genes, proposed, torch.tensor([0.0, -3.0]), 2)
    children = GAPool(genes, detected, torch.tensor([-2.0, 1.0]), 2)
    pool = update_pool(parents, children, rebound, npool=2, rmsdthreshold=0)
    selected = rebound.rebound(pool.pose_stack)
    torch.testing.assert_close(
        selected.ligand_heavy_coords(selected.pose_stack_from_genes(pool.genes)),
        selected.ligand_heavy_coords(pool.pose_stack),
        rtol=0,
        atol=2e-5,
    )
    for candidate in (
        selected,
        selected.rebound(repeat_pose_stack(detected.split(0), 2)),
    ):
        held = pool.genes if candidate is selected else genes[:1].repeat(2, 1)
        result = optimize_generation(held, candidate, view.backend, maxiter=2)
        torch.testing.assert_close(
            candidate.ligand_heavy_coords(result.pose_stack),
            candidate.ligand_heavy_coords(
                candidate.pose_stack_from_genes(result.genes)
            ),
            rtol=0,
            atol=2e-5,
        )
