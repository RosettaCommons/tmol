"""Torch canonical-form internals and differentiable reconstruction."""

import numpy
import torch

from tmol import pose_stack_from_atom_array
from tmol.io import build_context_from_atom_array, canonical_form_from_biotite
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
from tests.data import data_path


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


def test_ligand_proton_chi_samples_build_finite_coords(torch_device):
    # Proton-chi samples are always emitted, and a pose built from a ligand
    # that carries them has finite coordinates: the sampled hydrogens are not
    # left as unbuilt DOFs.
    import biotite.structure
    import biotite.structure.io.pdbx
    from atomworks.io.utils.io_utils import read_any

    from tmol import ParameterDatabase

    cif_path = data_path("protein_ligand_test", "cif_inputs", "ace.ligand.cif.zst")
    bt_struct = biotite.structure.io.pdbx.get_structure(
        read_any(cif_path), model=1, include_bonds=True, extra_fields=["partial_charge"]
    )
    if isinstance(bt_struct, biotite.structure.AtomArrayStack):
        bt_struct = bt_struct[0]

    carbon = numpy.flatnonzero(
        (bt_struct.res_name == "LG1") & (bt_struct.element == "C")
    )[0]
    assert "QZ" not in bt_struct.atom_name
    bt_struct.atom_name[carbon] = "QZ"

    pose_stack, context = pose_stack_from_atom_array(
        bt_struct,
        device=torch_device,
        prepare_ligands=True,
        param_db=ParameterDatabase.get_default(),
        return_context=True,
        optimize_hydrogens=False,
    )
    # Public finite-coords/element round-trip parity lives in tests/scientific/io/.
    from tmol.io._pose_stack_deconstruction import _canonical_form_from_pose_stack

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
