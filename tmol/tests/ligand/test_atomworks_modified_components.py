"""Torch reconstruction of a missing ligand carbon."""

import biotite.structure as struc
import numpy as np
import pytest
import torch

from tmol import atom_array_from_file, pose_stack_from_atom_array
from tmol.io import build_context_from_atom_array
from tests.data import data_path
from tests.scientific.execution import score_and_minimize

DATA = data_path("atomworks_regressions")


def test_missing_ligand_carbon_reconstructs_and_backpropagates(torch_device):
    from tmol.io import canonical_form_from_biotite
    from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form

    array = atom_array_from_file(DATA / "missing_ligand_carbon_5hs6.cif.zst")
    array = array[(np.char.upper(array.element) != "NA") & (array.res_name != "HOH")]
    ligand = array[array.res_name == "J3Z"]
    assert int((ligand.atom_name == "C6").sum()) == 1
    assert np.isnan(ligand.coord[ligand.atom_name == "C6"]).all()
    context = build_context_from_atom_array(
        array, device=torch_device, prepare_ligands=True, ligand_seed=20260909
    )
    pose = pose_stack_from_atom_array(
        array, device=torch_device, context=context, optimize_hydrogens=False
    )
    types = pose.packed_block_types.active_block_types
    block = next(
        i for i, t in enumerate(pose.block_type_ind[0]) if types[int(t)].name == "J3Z"
    )
    residue = types[int(pose.block_type_ind[0, block])]
    observed = np.isfinite(ligand.coord).all(axis=-1)
    indices = [residue.atom_to_idx[name] for name in ligand.atom_name[observed]]
    score_and_minimize(pose, context)

    # The tensor constructor must route gradients through the carbon and then
    # its dependent hydrogens, including passes that initially leave them NaN.
    canonical = canonical_form_from_biotite(
        ligand, device=torch_device, canonical_ordering=context.canonical_ordering
    )
    args = list(canonical)
    source = canonical.coords.clone().requires_grad_()
    carbon = residue.atom_to_idx["C6"]
    hydrogen_types = {
        t.name
        for t in context.parameter_database.chemical.atom_types
        if t.element == "H"
    }
    targets = [carbon] + [
        int(j)
        for i, j in residue.bond_indices
        if i == carbon and residue.atoms[j].atom_type in hydrogen_types
    ]
    assert len(targets) == 4

    def rebuild(coords):
        args[2] = coords
        return _pose_stack_from_canonical_form(
            context.canonical_ordering, context.packed_block_types, *args
        )

    rebuilt = rebuild(source)
    assert torch.isfinite(rebuilt.coords[rebuilt.real_atoms]).all()
    # Fresh preparation must agree across atom order and bond order; the
    #    tensor route builds hydrogens that AtomWorks places from structures.
    other = atom_array_from_file(DATA / "missing_ligand_carbon_5hs6.cif.zst")
    other = other[other.res_name == "J3Z"]
    fresh = []
    for order in (slice(None), slice(None, None, -1)):
        reordered = other[order]
        reordered.bonds = struc.BondList(
            len(reordered), other[order].bonds.as_array()[order]
        )
        fresh.append(
            pose_stack_from_atom_array(
                reordered,
                device=torch_device,
                prepare_ligands=True,
                ligand_seed=20260909,
                optimize_hydrogens=False,
            )
        )
    torch.testing.assert_close(fresh[1].coords, fresh[0].coords, rtol=0, atol=0)
    heavy = [
        j
        for j, atom in enumerate(residue.atoms)
        if atom.atom_type not in hydrogen_types
    ]
    torch.testing.assert_close(
        fresh[1].coords[0, heavy], rebuilt.coords[0, heavy], rtol=0, atol=0
    )

    from atomworks.io.tools.rdkit import atom_array_to_rdkit
    from rdkit import Chem

    complete = ligand.copy()
    complete.coord = (
        rebuilt.coords[0, [residue.atom_to_idx[name] for name in ligand.atom_name]]
        .detach()
        .cpu()
        .numpy()
    )
    molecule = atom_array_to_rdkit(complete)
    assert {
        complete.atom_name[i]: code for i, code in Chem.FindMolChiralCenters(molecule)
    } == {"C2": "S", "C5": "S", "C10": "S", "C12": "R"}
    torch.testing.assert_close(
        rebuilt.coords[0, indices],
        torch.as_tensor(ligand.coord[observed], device=torch_device),
        rtol=0,
        atol=0,
    )
    rebuilt.coords[0, targets].sum().backward()
    assert torch.isfinite(source.grad).all()
    assert torch.count_nonzero(source.grad) > 0
    assert torch.count_nonzero(source.grad[torch.isnan(source)]) == 0
    torch.testing.assert_close(source.grad.sum(dim=(0, 1, 2)), source.new_full((3,), 4))
    direction = torch.zeros_like(source)
    # Perturb the strongest source derivative to avoid a vacuous zero comparison.
    direction.flatten()[source.grad.abs().argmax()] = 1
    epsilon = 0.01
    with torch.no_grad():
        positive = rebuild(source + epsilon * direction).coords[0, targets].sum()
        negative = rebuild(source - epsilon * direction).coords[0, targets].sum()
    torch.testing.assert_close(
        (positive - negative) / (2 * epsilon),
        (source.grad * direction).sum(),
        rtol=0.005,
        atol=0.005,
    )
    with pytest.raises(ValueError, match="missing non-leaf atom"):
        rebuild(torch.full_like(source, float("nan")))
