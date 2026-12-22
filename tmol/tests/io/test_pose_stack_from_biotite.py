"""Torch canonical-form internals and differentiable reconstruction."""

import torch

from tmol import pose_stack_from_atom_array
from tmol.io import build_context_from_atom_array, canonical_form_from_biotite
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
import tmol
from tests.scientific.io import pose_with_renamed_ligand_carbon


def test_positional_reader_arguments(biotite_1ubq, torch_device):
    """Calls valid in 1.1.0 must still bind the context, database and ordering."""
    atoms = biotite_1ubq[biotite_1ubq.res_id <= 3]
    context = build_context_from_atom_array(atoms, device=torch_device)
    canonical = canonical_form_from_biotite(
        atoms, 2.4, None, context.canonical_ordering, device=torch_device
    )
    args = (atoms, 2.4, None, 7.4, None, None, None, "names", None, None)
    for ctx, db in ((context, None), (None, context.parameter_database)):
        pose = pose_stack_from_atom_array(
            *args, ctx, db, optimize_hydrogens=False, device=torch_device
        )
        assert pose.block_type_ind.shape == canonical.res_types.shape == (1, 3)


def test_proton_chi_input_hydrogens_preserve_coordinate_gradients(torch_device):
    from tmol.io._canonical import _canonical_form_from_pose_stack

    pose_stack, context = pose_with_renamed_ligand_carbon(tmol, torch_device)
    canonical = _canonical_form_from_pose_stack(context.canonical_ordering, pose_stack)
    canonical.coords.requires_grad_()
    trusted = _pose_stack_from_canonical_form(
        context.canonical_ordering,
        context.packed_block_types,
        **canonical.as_dict(),
        ligand_hydrogens="input",
    )
    trusted.coords.sum().backward()
    observed = torch.isfinite(canonical.coords)
    torch.testing.assert_close(
        canonical.coords.grad[observed], torch.ones_like(canonical.coords[observed])
    )
