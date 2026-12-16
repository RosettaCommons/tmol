"""Match declared and inferred bonds without involving a tensor runtime."""

import biotite.structure as struc
from biotite.structure.io.pdbx import CIFBlock, CIFCategory
import numpy as np
import pytest

from tests.data import gapped_dipeptide
from tmol_core.io.atomworks_reader import (
    INFERRED_POLYMER_BOND,
    _declared_cif_pairs,
    _mark_inferred_polymer_bonds,
    _with_declared_pdb_bonds,
)


def test_inferred_edge_tags_survive_reordering_but_do_not_match_other_inputs():
    first, carbon, nitrogen = gapped_dipeptide()
    second = first.copy()
    for atoms in (first, second):
        _mark_inferred_polymer_bonds(atoms, set())
        tags = atoms.get_annotation(INFERRED_POLYMER_BOND)
        assert tags[carbon] and tags[carbon] == tags[nitrogen]
        reordered = atoms[[nitrogen, carbon]]
        assert reordered.get_annotation(INFERRED_POLYMER_BOND).tolist() == [
            tags[carbon],
            tags[carbon],
        ]
    assert (
        first.get_annotation(INFERRED_POLYMER_BOND)[carbon]
        != second.get_annotation(INFERRED_POLYMER_BOND)[nitrogen]
    )


def test_supplied_or_ambiguous_ports_are_not_marked_inferred():
    atoms, carbon, nitrogen = gapped_dipeptide()
    _mark_inferred_polymer_bonds(atoms, {frozenset((carbon, nitrogen))})
    assert not atoms.get_annotation(INFERRED_POLYMER_BOND).any()
    sidechain = int(np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == "CB"))[0])
    atoms.bonds.add_bond(carbon, sidechain, struc.BondType.SINGLE)
    _mark_inferred_polymer_bonds(atoms, set())
    assert not atoms.get_annotation(INFERRED_POLYMER_BOND).any()


def test_missing_polymer_link_is_restored_without_turning_contacts_into_bonds():
    atoms, carbon, nitrogen = gapped_dipeptide()
    atoms.bonds.remove_bond(carbon, nitrogen)
    oxygens = np.flatnonzero(atoms.atom_name == "O")
    coordinates = atoms.coord.copy()
    expected = atoms.bonds.copy()
    expected.add_bond(carbon, nitrogen, struc.BondType.SINGLE)
    actual = _with_declared_pdb_bonds(
        atoms, {frozenset((carbon, nitrogen)), frozenset(oxygens)}
    )
    assert actual == expected
    np.testing.assert_array_equal(atoms.coord, coordinates)


@pytest.mark.parametrize(
    "selected_alt, declared_alt, expected",
    [("A", "A", 1), ("A", "B", 0), (".", "B", 1)],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("connection_type", ["metalc", "covale", "disulf"])
def test_declared_pairs_match_conformer_without_inferring_chemistry(
    selected_alt, declared_alt, expected, reverse, connection_type, monkeypatch
):
    def unexpected_inference(*args, **kwargs):
        pytest.fail("Matching declared endpoints must not infer chemistry")

    monkeypatch.setattr(
        "atomworks.io.utils.bonds.infer_link_order", unexpected_inference
    )
    atoms = struc.AtomArray(2)
    atoms.chain_id = ["A", "B"]
    atoms.res_id = [86, 237]
    atoms.res_name = ["GLU", "ZN"]
    atoms.atom_name = ["OE1", "ZN"]
    atoms.element = ["O", "ZN"]
    atoms.coord = np.array([[0, 0, 0], [2.1, 0, 0]], dtype=np.float32)
    atoms.set_annotation("label_alt_id", np.array([selected_alt, "."]))
    columns = {"id": ["link"], "conn_type_id": [connection_type]}
    for partner, atom in enumerate([1, 0] if reverse else [0, 1], 1):
        for field, values in (
            ("asym_id", atoms.chain_id),
            ("seq_id", atoms.res_id.astype(str)),
            ("comp_id", atoms.res_name),
            ("atom_id", atoms.atom_name),
        ):
            columns[f"ptnr{partner}_label_{field}"] = [values[atom]]
        columns[f"pdbx_ptnr{partner}_label_alt_id"] = [
            declared_alt if atom == 0 else "A"
        ]
    block = CIFBlock({"struct_conn": CIFCategory(columns)})
    pairs = _declared_cif_pairs(atoms, block)
    assert len(pairs) == expected
    assert "pdbx_value_order" not in block["struct_conn"]
    if expected:
        np.testing.assert_array_equal(pairs, [[0, 1]])
