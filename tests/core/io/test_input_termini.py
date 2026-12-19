"""Terminal forms selected from supplied atoms and covalent connections."""

import numpy as np
import pytest
from atomworks.io.utils.ccd import atom_array_from_ccd_code

from tests.data import data_path
from tmol_core.chemical.default import (
    default_canonical_ordering,
    default_patched_chemical_database,
)
from tmol_core.io import atom_array_from_file
from tmol_core.io.input_termini import (
    EXPLICIT_TERMINI,
    _validate_connection_hydrogens,
    _with_stated_termini,
)


def test_supplied_terminus_does_not_remove_an_explicit_covalent_bond():
    structure = atom_array_from_file(
        data_path("sweep_regressions", "stated_terminus_5lh4.pdb")
    )
    c = np.flatnonzero((structure.res_id == 130) & (structure.atom_name == "C"))[0]
    n = np.flatnonzero((structure.res_id == 132) & (structure.atom_name == "N"))[0]
    structure.bonds.add_bond(int(c), int(n), 1)
    with pytest.raises(ValueError, match="Stated terminus.*ALA/N -- A:130:SER/C"):
        _with_stated_termini(structure, default_patched_chemical_database())


def test_nonterminal_hydrogens_do_not_close_polymer_connections():
    structure = atom_array_from_ccd_code("SER")
    structure = structure[~np.isin(structure.atom_name, ("H2", "H3", "OXT", "HXT"))]
    marked = _with_stated_termini(structure, default_patched_chemical_database())
    if EXPLICIT_TERMINI in marked.get_annotation_categories():
        assert not marked.get_annotation(EXPLICIT_TERMINI).any()


@pytest.mark.parametrize("bonds_given", [False, True])
def test_stated_termini_use_database_residue_aliases(bonds_given):
    structure = atom_array_from_ccd_code("MSE")
    if not bonds_given:
        structure.bonds = None
    original = structure.copy()
    marked = _with_stated_termini(structure, default_patched_chemical_database())
    assert (marked.get_annotation(EXPLICIT_TERMINI) == 3).all()
    np.testing.assert_array_equal(marked.res_name, original.res_name)
    np.testing.assert_array_equal(marked.coord, original.coord)
    if not bonds_given:
        assert structure.bonds is None
        assert marked.bonds is not None


def test_connection_hydrogen_capacity_includes_charged_terminal_forms():
    import biotite.structure as struc

    structure = atom_array_from_file(
        data_path("sweep_regressions", "stated_terminus_5lh4.pdb")
    )
    structure = structure[structure.res_id == 132]
    structure = _with_stated_termini(structure, default_patched_chemical_database())
    n = int(np.flatnonzero(structure.atom_name == "N")[0])
    hydrogen = structure[structure.atom_name == "H1"].copy()
    for count in (3, 4):
        hydrogen.atom_name[:] = f"addedH{count}"
        structure = struc.concatenate([structure, hydrogen])
        structure.bonds.add_bond(n, len(structure) - 1, struc.BondType.SINGLE)
        if count == 3:
            _validate_connection_hydrogens(
                structure, default_patched_chemical_database()
            )
        else:
            with pytest.raises(
                ValueError, match="supplied 4, database forms support at most 3"
            ):
                _validate_connection_hydrogens(
                    structure, default_patched_chemical_database()
                )


@pytest.mark.parametrize("renamed", ["hydrogen", "heavy_element", "heavy_parent"])
def test_terminal_name_requires_chemical_identity(renamed):
    structure = atom_array_from_ccd_code("SER")
    structure = structure[~np.isin(structure.atom_name, ("H2", "H3", "OXT", "HXT"))]
    if renamed == "hydrogen":
        structure.atom_name[structure.atom_name == "HG"] = "H3"
    elif renamed == "heavy_element":
        structure.atom_name[structure.atom_name == "CB"] = "OXT"
    else:
        structure.atom_name[structure.atom_name == "OG"] = "OXT"
    original = structure.copy()
    marked = _with_stated_termini(structure, default_patched_chemical_database())
    if EXPLICIT_TERMINI in marked.get_annotation_categories():
        assert not marked.get_annotation(EXPLICIT_TERMINI).any()
    np.testing.assert_array_equal(marked.coord, original.coord)
    np.testing.assert_array_equal(marked.bonds.as_array(), original.bonds.as_array())


def test_terminal_oxygen_coordinated_to_metal_still_closes_port():
    import biotite.structure as struc

    structure = atom_array_from_ccd_code("ALA")
    structure = structure[~np.isin(structure.atom_name, ("H2", "H3", "HXT"))]
    metal = struc.AtomArray(1)
    metal.res_name[:] = "ZN"
    metal.atom_name[:] = "ZN"
    metal.element[:] = "ZN"
    metal.res_id[:] = 2
    metal.coord[:] = [10, 10, 10]
    structure = struc.concatenate([structure, metal])
    oxygen = int(np.flatnonzero(structure.atom_name == "OXT")[0])
    structure.bonds.add_bond(oxygen, len(structure) - 1, struc.BondType.COORDINATION)
    marked = _with_stated_termini(structure, default_patched_chemical_database())
    assert (marked.get_annotation(EXPLICIT_TERMINI)[:-1] == 2).all()
    np.testing.assert_array_equal(marked.bonds.as_array(), structure.bonds.as_array())


def test_pdb_explicit_connection_does_not_erase_supplied_terminus(tmp_path):
    source = data_path("sweep_regressions", "supplied_terminus_1hdq.pdb").read_text()
    serial = {
        (int(line[22:26]), line[12:16].strip()): int(line[6:11])
        for line in source.splitlines()
        if line.startswith(("ATOM  ", "HETATM"))
    }
    path = tmp_path / "contradiction.pdb"
    path.write_text(
        source.replace(
            "END\n", f"CONECT{serial[273, 'C']:5d}{serial[274, 'N']:5d}\nEND\n"
        )
    )
    with pytest.raises(ValueError, match="Stated terminus.*THR/N -- A:273:ASP/C"):
        atom_array_from_file(path)


_DNA = ("DA", "DC", "DG", "DT")
_NA_MAINCHAIN = ("P", "O5'", "C5'", "C4'", "C3'", "O3'")


@pytest.mark.parametrize("name3s", [_DNA, ("A", "C", "G", "U")])
def test_na_restypes_in_canonical_ordering(name3s):
    co = default_canonical_ordering()
    for name in name3s:
        assert name in co.restype_io_equiv_classes
        assert co.restypes_mainchain_atoms[name] == _NA_MAINCHAIN
        assert name in co.restypes_default_termini_mapping


def test_dna_five_prime_phosphate_is_not_required():
    co = default_canonical_ordering()
    for name in _DNA:
        assert co.restypes_mainchain_atoms[name][0] == "P"
        assert co.restypes_required_mainchain_atoms[name] == _NA_MAINCHAIN[1:]
    for name in ("ALA", "GLY", "PRO"):
        assert co.restypes_required_mainchain_atoms[name] == ("N", "CA", "C")


@pytest.mark.parametrize("trade_heavy", [False, True])
def test_terminal_selection_never_trades_a_supplied_atom(trade_heavy):
    """More hydrogen-name matches cannot compensate for losing a supplied oxygen."""
    from tmol_core.io.canonical_selection import canonical_atom_termini

    # Supplied atoms are O, H, H2, H3 and OXT. Reject a patch that drops O.
    absent = np.array(
        [[False, True, True, True, True], [trade_heavy, True, False, False, False]]
    )
    candidates = np.zeros((1, 4, 1, 1), np.int64)
    candidates[0, 3, 0, 0] = 1
    result = canonical_atom_termini(
        np.ones((1, 1, 5), bool),
        np.zeros((1, 1), np.int64),
        np.zeros((1, 1), np.int64),
        np.zeros((1, 1), np.int64),
        np.array([[[False, True]]]),
        np.ones((1, 1), bool),
        candidates,
        np.ones_like(candidates, bool),
        absent,
    )
    assert result.item() == (0 if trade_heavy else 3)
