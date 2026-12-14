"""Legacy CCD supplementation must preserve identities and fail on ambiguity."""

import numpy as np
import pytest

from atomworks.io.utils.ccd import (
    atom_array_from_bundled_ccd_code,
    build_ccd_entries_from_cif_block,
)
from atomworks.io.utils.io_utils import read_any
from tmol_core.io.atomworks_reader import _read_structure
from tmol_core.io.ccd_compat import (
    _aligned_reference_coords,
    _supplement_mixed_name_templates,
    _unique_component_mapping,
)
from tmol.tests.data import data_path


@pytest.fixture(scope="module")
def lcc_components():
    path = data_path("sweep_regressions") / "lcc_leaving_atoms_6c8d.cif.zst"
    template = build_ccd_entries_from_cif_block(
        read_any(path).block, on_mismatch="ignore"
    )["LCC"]
    return template, atom_array_from_bundled_ccd_code("LCC"), path


def test_linked_copy_disambiguates_symmetric_phosphate_oxygens(lcc_components):
    template, reference, _ = lcc_components
    linked = template[~np.isin(template.atom_name, ["OXT", "HXT"])]
    mapping = _unique_component_mapping(template, reference, [linked], [{"P"}])
    names = {
        str(template.atom_name[i]): str(reference.atom_name[j])
        for i, j in mapping.items()
    }
    assert names["OXT"] == "OP3"
    assert names["O1P"] == "OP2"
    assert names["O2P"] == "OP1"
    # The alternate-name table alone would incorrectly displace O1P.
    assert reference.alt_atom_id[reference.atom_name == "OP3"].item() == "O1P"


def test_symmetric_unlinked_component_is_not_guessed(lcc_components):
    template, reference, _ = lcc_components
    assert _unique_component_mapping(template, reference, [template], [set()]) is None


@pytest.mark.parametrize("anchor_count", [1, 3])
def test_partial_template_coordinates_need_a_resolved_frame(
    lcc_components, anchor_count
):
    template, reference, _ = lcc_components
    template = template.copy()
    linked = template[~np.isin(template.atom_name, ["OXT", "HXT"])]
    mapping = _unique_component_mapping(template, reference, [linked], [{"P"}])
    anchors = list(mapping)[:anchor_count]
    translation = np.array([5.0, -3.0, 2.0])
    template.coord[anchors] = (
        reference.coord[[mapping[i] for i in anchors]] + translation
    )
    aligned = _aligned_reference_coords(template, reference, mapping)
    if anchor_count < 3:
        assert aligned is None
    else:
        np.testing.assert_allclose(aligned, reference.coord + translation, atol=1e-5)


@pytest.mark.parametrize("changed", ["bond", "charge", "element", "hydrogen", "stereo"])
def test_different_chemistry_is_not_supplemented(lcc_components, changed):
    template, reference, _ = lcc_components
    template = template.copy()
    if changed == "bond":
        template.bonds.remove_bond(0, 1)
    elif changed == "charge":
        template.charge[0] = 1
    elif changed == "element":
        template.element[0] = "S"
    elif changed == "hydrogen":
        template = template[template.atom_name != "HXT"]
    else:
        template.set_annotation("stereo", np.full(len(template), "N"))
        name = next(
            n for n, s in zip(reference.atom_name, reference.stereo) if s in ("R", "S")
        )
        original = reference.stereo[reference.atom_name == name].item()
        template.stereo[template.atom_name == name] = "R" if original == "S" else "S"
    linked = template[~np.isin(template.atom_name, ["OXT", "HXT"])]
    assert _unique_component_mapping(template, reference, [linked], [{"P"}]) is None


def test_supplement_preserves_input_and_authored_template(lcc_components):
    _, _, path = lcc_components
    array, _ = _read_structure(path)
    before = array.copy()
    old_template = array._custom_ccd_registry["LCC"].copy()
    _supplement_mixed_name_templates(array)
    np.testing.assert_array_equal(array.coord, before.coord)
    np.testing.assert_array_equal(array.atom_name, before.atom_name)
    np.testing.assert_array_equal(array.bonds.as_array(), before.bonds.as_array())
    template = array._custom_ccd_registry["LCC"]
    assert np.isfinite(template.coord[~np.isin(template.element, ["H", "D"])]).all()
    assert np.isnan(old_template.coord).all()
    np.testing.assert_array_equal(template.atom_name, old_template.atom_name)
    np.testing.assert_array_equal(
        template.bonds.as_array(), old_template.bonds.as_array()
    )

    # Explicit leaving flags and coordinates are authoritative on a later read.
    template.is_leaving_atom[:] = False
    template.coord[:] = 42
    _supplement_mixed_name_templates(array)
    assert not array._custom_ccd_registry["LCC"].is_leaving_atom.any()
    assert (array._custom_ccd_registry["LCC"].coord == 42).all()


def test_authored_leaving_flags_do_not_prevent_geometry_completion(lcc_components):
    _, _, path = lcc_components
    array, _ = _read_structure(path)
    template = array._custom_ccd_registry["LCC"].copy()
    flags = np.isin(template.atom_name, ["OXT", "HXT", "H3T"])
    template.set_annotation("is_leaving_atom", flags)
    array._custom_ccd_registry["LCC"] = template
    _supplement_mixed_name_templates(array)
    completed = array._custom_ccd_registry["LCC"]
    np.testing.assert_array_equal(completed.is_leaving_atom, flags)
    assert np.isfinite(completed.coord[~np.isin(template.element, ["H", "D"])]).all()
