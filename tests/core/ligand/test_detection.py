"""Ligand detection and atom typing without either numerical frontend."""

import os
from pathlib import Path
from types import SimpleNamespace

import biotite.structure as struc
import numpy as np
import pytest

from tests.data import data_path, load_cif_structure
from tmol_core.chemical.default import (
    default_canonical_ordering,
    default_patched_chemical_database,
)
from tmol_core.io import atom_array_from_file, file_from_atom_array
from tmol_core.ligand._detect import (
    _chem_comp_types_from_cif,
    _detect_nonstandard_residues,
    _dimorphite_protonate_smiles,
    _residue_names_with_cross_residue_bonds,
)
from tmol_core.ligand._registry import _collect_new_atom_types


def test_no_ligands_in_ubq(biotite_1ubq) -> None:
    assert not _detect_nonstandard_residues(biotite_1ubq, default_canonical_ordering())


def test_known_residues_skip_connectivity_scan(monkeypatch, biotite_1ubq) -> None:
    monkeypatch.setattr(
        "tmol_core.ligand._detect._residue_names_with_cross_residue_bonds",
        lambda _: pytest.fail("connectivity scan should be skipped"),
    )
    assert (
        _detect_nonstandard_residues(biotite_1ubq, default_canonical_ordering()) == []
    )


def test_detects_i4b_in_184l(cif_184l_with_i4b) -> None:
    ligands = _detect_nonstandard_residues(
        cif_184l_with_i4b, default_canonical_ordering()
    )
    i4b = {lig.res_name: lig for lig in ligands}.get("I4B")
    assert i4b is not None and i4b.in_polymer_entity is False
    assert i4b.coords.shape == (len(i4b.atom_names), 3)


def test_detects_pse_with_partial_occupancy(cif_1a25_with_pse) -> None:
    assert any(
        lig.res_name == "PSE"
        for lig in _detect_nonstandard_residues(
            cif_1a25_with_pse, default_canonical_ordering()
        )
    )


def test_collect_new_atom_types_strict_mode_errors() -> None:
    residue = SimpleNamespace(
        name="UNK", atoms=(SimpleNamespace(name="X1", atom_type="ZZZ"),)
    )
    with pytest.raises(ValueError, match="Unknown element mapping"):
        _collect_new_atom_types(
            default_patched_chemical_database(),
            residue,
            atom_type_elements={},
            strict_atom_types=True,
        )


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("CC(=O)ON", "CC(=O)ON"),
        ("CN(C)C=C", "C=CN(C)C"),
        ("CN(C)N=O", "CN(C)N=O"),
        ("COP(=O)(S)OC", "COP(=O)([S-])OC"),
        ("[O-]S([O-])(=O)=O", "O=S(=O)([O-])[O-]"),
        ("OP(O)(O)=O", "O=P([O-])([O-])O"),
    ],
)
def test_ligand_smiles_are_protonated_at_ph_7_4(smiles, expected) -> None:
    assert _dimorphite_protonate_smiles(smiles, ph=7.4) == expected


def _residue_atoms(res_id, res_name, names_coords, chain_id="A"):
    return [
        struc.Atom(
            np.asarray(coord, dtype=np.float32),
            chain_id=chain_id,
            res_id=res_id,
            res_name=res_name,
            atom_name=atom_name,
            element=element,
        )
        for atom_name, element, coord in names_coords
    ]


def test_nonpolymer_ligand_close_contact_not_flagged() -> None:
    close_arr = struc.array(
        _residue_atoms(
            1,
            "ALA",
            [("N", "N", (0, 0, 0)), ("CA", "C", (1.5, 0, 0)), ("C", "C", (2.5, 1, 0))],
        )
        + _residue_atoms(2, "LIG", [("C1", "C", (2.6, 0, 0))])
    )
    assert "LIG" not in _residue_names_with_cross_residue_bonds(close_arr)


def test_explicit_cross_residue_bond_is_flagged() -> None:
    bonded_arr = struc.array(
        _residue_atoms(1, "ALA", [("C", "C", (0, 0, 0))])
        + _residue_atoms(2, "LIG", [("C1", "C", (5.0, 0, 0))])
    )
    bonded_arr.bonds = struc.BondList(bonded_arr.array_length(), np.array([[0, 1, 1]]))
    assert "LIG" in _residue_names_with_cross_residue_bonds(bonded_arr)


def test_polymer_contacts_require_an_explicit_bond() -> None:
    glycan_cif = data_path("ligand_cif_fixtures", "glycan_nag_pair.cif")
    atoms = load_cif_structure(
        glycan_cif, include_bonds=True, extra_fields=["label_seq_id"]
    )
    assert _chem_comp_types_from_cif(glycan_cif) == {
        "NAG": "D-SACCHARIDE, BETA LINKING"
    }
    assert _residue_names_with_cross_residue_bonds(atoms) == frozenset()
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    first = next(i for i in range(starts[0], starts[1]) if atoms.atom_name[i] == "C1")
    second = next(i for i in range(starts[1], starts[2]) if atoms.atom_name[i] == "O4")
    atoms.bonds.add_bond(first, second, struc.BondType.SINGLE)
    assert _residue_names_with_cross_residue_bonds(atoms) == frozenset({"NAG"})
    atoms.coord[:] = 0
    assert _residue_names_with_cross_residue_bonds(atoms) == frozenset({"NAG"})


def _btn_contact_cif(path, distance):
    structure = atom_array_from_file(
        data_path("covalent_fixtures", "lys_biotin_1bdo.cif")
    )
    protein = structure[structure.res_name != "BTN"]
    ligand = structure[structure.res_name == "BTN"]
    ligand.res_name[:] = "B;N"
    ligand.chain_id[:] = "B"
    nz = protein.coord[(protein.res_id == 122) & (protein.atom_name == "NZ")][0]
    delta = ligand.coord[ligand.atom_name == "C11"][0] - nz
    ligand.coord += delta * (distance / np.linalg.norm(delta) - 1)
    return file_from_atom_array(protein + ligand, path)


@pytest.mark.parametrize("sample,distance", [(10, 1.0), (12, 1.3), (26, 1.6)])
def test_btn_close_contact_ligand_not_dropped_as_covalent(
    sample, distance, tmp_path
) -> None:
    directory = os.getenv("TMOL_BTN_DIR")
    path = (
        Path(directory) / f"9c9e8b02__BTN_{sample}_generated.cif"
        if directory
        else _btn_contact_cif(tmp_path / "contact.cif", distance)
    )
    arr = atom_array_from_file(path)
    if not directory:
        nz = arr.coord[(arr.res_id == 122) & (arr.atom_name == "NZ")][0]
        c11 = arr.coord[arr.atom_name == "C11"][0]
        assert np.linalg.norm(c11 - nz) == pytest.approx(distance, abs=1e-3)

    ligands = _detect_nonstandard_residues(arr, default_canonical_ordering())
    btn = next((lig for lig in ligands if lig.res_name == "B;N"), None)
    assert btn is not None, "B;N ligand was not detected"
    assert not btn.covalently_linked
