"""Torch error reporting, unresolved atom masks and optimizer integration."""

import pytest
import torch

from tests.scientific.execution import _torch_pdb_input
from tests.scientific.io.hydrogens import (
    build_small_component,
    small_component,
    torch_leaf_inputs,
    leaf_rebuild_mask,
)
from tmol.io.details._missing_atoms import _build_missing_leaf_atoms
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.tests.kinematics.test_script_modules import coord_weights_for_device


def _rebuild_leaves(fields, context):
    pbt, types, real, block, missing, connections = torch_leaf_inputs(context, fields)
    targets = leaf_rebuild_mask(pbt, types.cpu().numpy(), pbt)
    missing |= torch.as_tensor(targets, device=types.device)
    return pbt, types, real, block, missing, connections


def test_build_missing_leaf_atoms_error_handling(torch_device, ubq_pdb):
    fields, context = _torch_pdb_input(ubq_pdb, torch_device)
    fields["coords"][0, :, 1] = float("nan")
    inputs = _rebuild_leaves(fields, context)
    pbt, types = inputs[:2]
    with pytest.raises(ValueError) as err:
        _build_missing_leaf_atoms(*inputs)
    expected = "\n".join(
        f"Error: missing non-leaf atom CA on residue {i} "
        f"{pbt.active_block_types[t].name} on pose 0 real res? {t >= 0}"
        for i, t in enumerate(types[0].tolist())
    )
    assert str(err.value) == expected


def test_build_missing_leaf_atoms_backwards(torch_device, ubq_pdb):
    fields, context = _torch_pdb_input(ubq_pdb, torch_device)
    coords = torch.nn.Parameter(fields["coords"])
    weights = coord_weights_for_device(torch_device).unsqueeze(0)
    optimizer = LBFGS_Armijo([coords], lr=0.1, max_iter=1)

    def closure():
        optimizer.zero_grad()
        inputs = _rebuild_leaves(dict(fields, coords=coords), context)
        rebuilt = _build_missing_leaf_atoms(*inputs)[0]
        coord_sum = (weights * rebuilt).sum()
        coord_sum.backward()
        return coord_sum

    optimizer.step(closure)


def test_terminal_chi_atom_not_built_when_sibling_missing(torch_device, ubq_pdb):
    fields, context = _torch_pdb_input(ubq_pdb, torch_device)
    pbt, types, real, block, missing, connections = torch_leaf_inputs(context, fields)
    sibling = pbt.terminal_chi_sibling[types.clamp_min(0)]
    has_sib = (sibling >= 0) & real & (types >= 0).unsqueeze(-1)
    p, b, a = torch.nonzero(has_sib)[0].tolist()
    missing[p, b, a] = True
    missing[p, b, int(sibling[p, b, a])] = True
    # Without the sibling the atom must be reported for later reconstruction.
    *_, unresolved = _build_missing_leaf_atoms(
        pbt,
        types,
        real,
        block,
        missing,
        connections,
        fail_on_missing_nonleaf_atoms=False,
    )
    assert unresolved[p, b]


@pytest.mark.parametrize("smiles", ["[H]N=O", "O"])
def test_unanchored_small_component_stays_unresolved(torch_device, smiles):
    pose = small_component(smiles, torch_device)
    block = torch.full_like(pose.coords[:, None], float("nan"))
    missing = torch.ones_like(pose.real_atoms[:, None])
    with pytest.raises(ValueError, match="missing non-leaf atom"):
        build_small_component(pose, block, missing)
    unresolved = build_small_component(
        pose, block, missing, fail_on_missing_nonleaf_atoms=False
    )
    assert bool(torch.isnan(unresolved).all())


def test_small_component_heavy_atoms_are_not_newly_rebuilt(torch_device):
    pose = small_component("[H]N=O", torch_device)
    block = pose.coords[:, None].clone()
    missing = torch.zeros_like(pose.real_atoms[:, None])
    block[0, 0, 1] = float("nan")
    missing[0, 0, 1] = True
    with pytest.raises(ValueError, match="missing non-leaf atom O"):
        build_small_component(pose, block, missing)
