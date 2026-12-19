"""CIF numbering rules are independent of tensor storage."""

import warnings

import biotite.structure
import numpy
import pytest

from tmol_core.io.structure_export import _renumbered_for_cif


def _residues(ids, chains, ins=None):
    array = biotite.structure.AtomArray(len(ids))
    array.res_id = numpy.array(ids)
    array.chain_id = numpy.array(chains)
    array.res_name = numpy.array(["ALA"] * len(ids))
    array.atom_name = numpy.array(["CA"] * len(ids))
    if ins is not None:
        array.ins_code = numpy.array(ins)
    return array


def test_cif_export_keeps_numbering_it_can_carry():
    array = _residues(
        [-3, -2, 0, 5, 5, 6, 101], ["A"] * 7, ["", "", "", "", "A", "", ""]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _renumbered_for_cif(array) is array


def test_cif_export_shifts_a_chain_numbered_through_minus_one():
    array = _residues([-3, -1, 0, 1, 7], ["A", "A", "A", "A", "B"])
    with pytest.warns(UserWarning, match="chain A .* residue id of -1"):
        out = _renumbered_for_cif(array)
    assert out.res_id.tolist() == [1, 3, 4, 5, 7]


def test_cif_export_renumbers_a_chain_whose_numbering_decreases():
    array = _residues([10, 11, 11, 5, 3], ["A"] * 5, ["", "", "B", "", ""])
    with pytest.warns(UserWarning, match="chain A .* decreases"):
        out = _renumbered_for_cif(array)
    assert out.res_id.tolist() == [1, 2, 3, 4, 5]
    assert out.ins_code.tolist() == [""] * 5
