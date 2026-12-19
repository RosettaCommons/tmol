"""Atom identity and mapping regressions independent of pose construction."""

import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest

from tests.data import data_path
from tmol_core.chemical.default import default_canonical_ordering
from tmol_core.io import atom_array_from_file
from tmol_core.io.canonical_atom_mapping import map_atoms_to_canonical

DATA = data_path("atomworks_regressions")


def test_author_named_view_preserves_the_conflicting_label_atom_coordinate():
    path = DATA / "unknown_heavy_atom_1a8o.cif"
    source = pdbx.CIFFile.read(path).block["atom_site"]
    selected = source["label_atom_id"].as_array(str) == "XYZ"
    expected = np.column_stack(
        [
            source[name].as_array(float)[selected]
            for name in ("Cartn_x", "Cartn_y", "Cartn_z")
        ]
    )
    array = atom_array_from_file(path)
    actual = array[(array.res_id == 152) & (array.atom_name == "CG")].coord
    np.testing.assert_allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize("element", ["H", "D"])
def test_unrecognized_hydrogen_names_can_be_rebuilt(element):
    mask, atoms, residues = map_atoms_to_canonical(
        default_canonical_ordering(),
        np.array([0, 0]),
        ["ALA", "ALA"],
        ["CA", "extra_H"],
        ["C", element],
    )
    np.testing.assert_array_equal(mask, [True, False])
    assert len(atoms) == len(residues) == 1
