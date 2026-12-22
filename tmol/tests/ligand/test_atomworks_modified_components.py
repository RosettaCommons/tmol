"""Torch reconstruction of a missing ligand carbon."""

import numpy as np
import pytest
import torch

from tmol import atom_array_from_file
from tmol.io import build_context_from_atom_array
from tests.data import data_path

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
    # The tensor constructor must route gradients through the carbon and then
    # its dependent hydrogens, including passes that initially leave them NaN.
    canonical = canonical_form_from_biotite(
        ligand, device=torch_device, canonical_ordering=context.canonical_ordering
    )
    args = list(canonical)
    source = canonical.coords.clone().requires_grad_()

    def rebuild(coords):
        args[2] = coords
        return _pose_stack_from_canonical_form(
            context.canonical_ordering, context.packed_block_types, *args
        )

    rebuilt = rebuild(source)
    assert torch.isfinite(rebuilt.coords[rebuilt.real_atoms]).all()
    residue = rebuilt.block_type(0, 0)
    observed = np.isfinite(ligand.coord).all(axis=-1)
    indices = [residue.atom_to_idx[name] for name in ligand.atom_name[observed]]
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
