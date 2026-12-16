"""Torch canonical-form internals and differentiable reconstruction."""

import numpy
import pytest
import torch

from tmol import (
    atom_array_from_file,
    atom_array_from_pose_stack,
    pose_stack_from_atom_array,
)
from tmol.io import canonical_form_from_biotite
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
from tmol.io._pose_stack_from_biotite import (
    _canonical_ordering_for_biotite,
    _packed_block_types_for_biotite_with_metals,
)
from tests.data import data_path


def test_canonical_form_from_biotite_smoke(biotite_1r21, torch_device):
    canonical_form_from_biotite(biotite_1r21, device=torch_device)


@pytest.mark.parametrize("n_models", [1, 3, 23])
def test_pose_stack_from_and_to_biotite_multiple_poses(
    biotite_1r21, torch_device, n_models
):
    from tmol import beta2016_score_function

    source = biotite_1r21[:n_models]
    canonical = canonical_form_from_biotite(source, device=torch_device)
    single = canonical_form_from_biotite(source[0], device=torch_device)
    torch.testing.assert_close(canonical.coords[0], single.coords[0], equal_nan=True)
    pose = pose_stack_from_atom_array(
        source, device=torch_device, optimize_hydrogens=False
    )
    restored = atom_array_from_pose_stack(pose)
    restored_coords = restored.coord
    if restored_coords.ndim == 2:
        restored_coords = restored_coords[None]
    assert restored_coords.shape[0] == n_models
    coords = pose.coords.detach().clone().requires_grad_()
    scores = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)(coords)
    scores.sum().backward()
    assert torch.isfinite(scores).all()
    assert torch.isfinite(coords.grad).all()


def test_canonical_form_multipose_metadata_propagation(biotite_1r21, torch_device):
    import attr
    from tmol.io._pose_stack_from_biotite import (
        _biotite_from_canonical_form,
    )

    cf = canonical_form_from_biotite(biotite_1r21, device=torch_device)
    co = _canonical_ordering_for_biotite()
    assert cf.atom_b_factor is not None
    assert cf.atom_occupancy is not None
    assert cf.atom_b_factor.shape[0] == biotite_1r21.stack_depth()
    assert cf.atom_occupancy.shape[0] == biotite_1r21.stack_depth()
    assert float(cf.atom_b_factor[1].sum()) > 0.0
    assert float(cf.atom_occupancy[1].sum()) > 0.0
    cf.residue_insertion_codes[:, 0] = "A"
    cf.chain_labels[:] = "long_author_chain"
    first_type = co.restype_io_equiv_classes[int(cf.res_types[0, 0])]
    missing = co.restypes_atom_index_mapping[first_type]["CB"]
    cf.coords[0, 0, missing] = float("nan")
    cf.coords.requires_grad_()
    restored = _biotite_from_canonical_form(cf, co)
    assert restored.stack_depth() == biotite_1r21.stack_depth()
    assert set(restored.chain_id) == {"long_author_chain"}
    assert restored.ins_code[0] == "A"
    missing_row = numpy.flatnonzero(
        (restored.res_id == restored.res_id[0]) & (restored.atom_name == "CB")
    )[0]
    assert numpy.isnan(restored.coord[0, missing_row]).all()
    numpy.testing.assert_array_equal(
        restored.coord[1, missing_row], cf.coords[1, 0, missing].detach().cpu().numpy()
    )
    canonical = canonical_form_from_biotite(
        restored, device=torch_device, canonical_ordering=co
    )
    numpy.testing.assert_array_equal(
        canonical.residue_insertion_codes, cf.residue_insertion_codes
    )
    numpy.testing.assert_array_equal(canonical.chain_labels, cf.chain_labels)
    torch.testing.assert_close(canonical.coords, cf.coords, equal_nan=True)

    # An AtomArrayStack has shared annotations; unequal models cannot be exported
    # without losing their occupancy or B-factor information.
    for field in ("atom_b_factor", "atom_occupancy"):
        changed = getattr(cf, field).copy()
        changed[1, 0, 0] += 1
        with pytest.raises(ValueError, match="different metadata"):
            _biotite_from_canonical_form(attr.evolve(cf, **{field: changed}), co)
    empty = attr.evolve(cf, coords=torch.full_like(cf.coords, float("nan")))
    empty_array = _biotite_from_canonical_form(empty, co)
    assert empty_array.array_length() == 0
    empty_canonical = canonical_form_from_biotite(
        empty_array, device=torch_device, canonical_ordering=co
    )
    assert empty_canonical.res_types.shape == (biotite_1r21.stack_depth(), 0)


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
    assert torch.isfinite(pose_stack.coords[pose_stack.real_atoms]).all()
    lg1 = next(
        rt for rt in context.parameter_database.chemical.residues if rt.name == "LG1"
    )
    assert lg1.torsions
    assert lg1.chi_samples
    exported = atom_array_from_pose_stack(pose_stack, context.canonical_ordering)
    assert exported.element[exported.atom_name == "QZ"].tolist() == ["C"]
    rebuilt = pose_stack_from_atom_array(
        exported,
        device=torch_device,
        context=context,
        optimize_hydrogens=False,
        ligand_hydrogens="input",
    )
    torch.testing.assert_close(rebuilt.coords, pose_stack.coords, rtol=0, atol=0)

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


def test_missing_mainchain_coords_are_reported_entry_major():
    """Every absent (pose, mainchain atom) is named, entry by entry."""
    from tmol.io._pose_stack_from_biotite import (
        Atom37MappingError,
        _validate_effective_mainchain_coords,
    )

    coords = torch.zeros((3, 2, 4, 3), dtype=torch.float32)
    entries = ((0, 1, "A:1:N"), (1, 2, "A:2:CA"))
    _validate_effective_mainchain_coords(coords, entries)

    coords[2, 0, 1] = torch.nan
    coords[0, 1, 2] = torch.nan
    coords[2, 1, 2] = torch.inf
    with pytest.raises(Atom37MappingError) as err:
        _validate_effective_mainchain_coords(coords, entries)
    reported = str(err.value)
    assert (
        reported.index("pose=2 residue=A:1:N")
        < reported.index("pose=0 residue=A:2:CA")
        < reported.index("pose=2 residue=A:2:CA")
    )


def test_partly_absent_mainchain_triplets_are_still_missing():
    """A mainchain atom needs all three coordinates, not just one."""
    from tmol.io._pose_stack_from_biotite import (
        Atom37MappingError,
        _validate_effective_mainchain_coords,
    )

    coords = torch.zeros((1, 1, 2, 3), dtype=torch.float32)
    coords[0, 0, 0, 1] = torch.nan
    with pytest.raises(Atom37MappingError, match="pose=0 residue=A:1:N"):
        _validate_effective_mainchain_coords(coords, ((0, 0, "A:1:N"),))


@pytest.mark.parametrize(
    "path",
    [
        ("metal_fixtures", "zn_tetrahedral_3ks3.cif.zst"),
        ("cif", "155c__1__1.A__1.B.cif"),
    ],
    ids=["3ks3_zinc", "155c_heme"],
)
def test_an_excised_residue_leaves_the_others_their_residue_metadata(path):
    """Residue annotations and metal origins shift left with their residues."""
    structure = atom_array_from_file(data_path(*path))
    # without ligand preparation the bonded ACE cap can be neither built nor dropped
    structure = structure[~numpy.isin(structure.res_name, ("HOH", "ACE"))]
    device = torch.device("cpu")
    co = _canonical_ordering_for_biotite()
    cf = canonical_form_from_biotite(structure, device=device, canonical_ordering=co)
    labels = list(zip(cf.chain_labels[0], cf.res_labels[0]))
    by_label = {
        name: dict(zip(labels, getattr(cf, name)[0].tolist()))
        for name in ("residue_annotations", "metal_origins")
        if getattr(cf, name) is not None
    }
    cf.res_types[0, 5] = -1
    cf.covalent_bonds = cf.covalent_bonds[(cf.covalent_bonds[:, [1, 3]] != 5).all(1)]
    pbt = _packed_block_types_for_biotite_with_metals(device)
    info = _pose_stack_from_canonical_form(co, pbt, *cf).pdb_info

    n = len(labels) - 1
    kept = list(zip(info.chain_labels[0, :n], info.residue_labels[0, :n]))
    for name, expected in by_label.items():
        assert getattr(info, name)[0, :n].tolist() == [expected[k] for k in kept]


def test_return_block_has_missing_atoms_is_honoured(biotite_1ubq, torch_device):
    pose_stack, extra = pose_stack_from_atom_array(
        biotite_1ubq,
        device=torch_device,
        return_block_has_missing_atoms=True,
        optimize_hydrogens=False,
    )
    assert list(extra) == ["block_has_missing_atoms"]
    assert extra["block_has_missing_atoms"].shape == pose_stack.block_type_ind.shape
    alone = pose_stack_from_atom_array(
        biotite_1ubq,
        device=torch_device,
        return_block_has_missing_atoms=False,
        optimize_hydrogens=False,
    )
    assert isinstance(alone, type(pose_stack))
