"""Targeted unit tests for ligand helper functions and error contracts.

These complement the end-to-end pipeline tests by exercising the smaller,
branch-heavy helpers directly: mol2-text parsers, SMILES/charge utilities, the
authoritative-charge mapper, the Rosetta ``.params`` reader, and the ``.tmol``
params loader's validation paths.
"""

from __future__ import annotations

from types import SimpleNamespace

import biotite.structure as struc
import numpy as np
import pytest
from rdkit import Chem

import tmol_core.ligand._detect as detect
import tmol_core.ligand._preparation as preparation
import tmol_core.ligand._rdkit_backend as rdkit_backend
import tmol_core.ligand._structure_to_smiles as s2s
from tests.core.ligand import _infer_element_from_name
from tests.data import data_path
from tmol_core.io.structure_io import atom_array_from_file
from tmol_core.ligand import NonStandardResidueInfo
from tmol_core.ligand._input_repair import _infer_oxyacid_bonds
from tmol_core.ligand._mol3d import _authoritative_charges_by_index
from tmol_core.ligand._rdkit_mol import _ligand_atom_array_to_rdkit_mol

DATA = data_path()
NEUTRALIZED_AMMONIUM_MOL2 = (
    "@<TRIPOS>MOLECULE\nammonium\n5 4 0 0 0\nSMALL\n{charge_model}\n"
    "@<TRIPOS>ATOM\n"
    "1 N 0 0 0 N.4 1 NH4 -0.4\n"
    "2 H1 1 0 0 H 1 NH4 0.1\n"
    "3 H2 -1 0 0 H 1 NH4 0.1\n"
    "4 H3 0 1 0 H 1 NH4 0.1\n"
    "5 H4 0 0 1 H 1 NH4 0.1\n"
    "@<TRIPOS>UNITY_ATOM_ATTR\n1 1\ncharge 1\n"
    "@<TRIPOS>BOND\n1 1 2 1\n2 1 3 1\n3 1 4 1\n4 1 5 1\n"
)


def delocalized_center(neighbors, center, substituents):
    """Build one acyclic center whose neighbour bonds are Tripos ``ar``.

    ``neighbors`` is ``(atomic_number, n_hydrogens, n_carbon_substituents)`` per
    delocalized neighbour, ordered nearest-first: among the neighbours that may
    take it, the double bond goes to the nearest.
    """
    mol = Chem.RWMol()
    center_index = mol.AddAtom(Chem.Atom(center))
    delocalized_bonds = set()
    coordinates = {center_index: (0.0, 0.0, 0.0)}
    for rank, (atomic_number, n_hydrogens, n_substituents) in enumerate(neighbors):
        index = mol.AddAtom(Chem.Atom(atomic_number))
        coordinates[index] = (1.25 + 0.2 * rank, 0.0, 0.0)
        mol.AddBond(center_index, index, Chem.BondType.AROMATIC)
        delocalized_bonds.add(frozenset((center_index, index)))
        for _ in range(n_hydrogens):
            mol.AddBond(index, mol.AddAtom(Chem.Atom(1)), Chem.BondType.SINGLE)
        for _ in range(n_substituents):
            mol.AddBond(index, mol.AddAtom(Chem.Atom(6)), Chem.BondType.SINGLE)
    for _ in range(substituents):
        mol.AddBond(center_index, mol.AddAtom(Chem.Atom(6)), Chem.BondType.SINGLE)
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for index in range(mol.GetNumAtoms()):
        conformer.SetAtomPosition(index, coordinates.get(index, (0.0, 0.0, 5.0)))
    mol.AddConformer(conformer)
    return mol.GetMol(), delocalized_bonds


def _rw_bond(z1: int, z2: int, bond_type):
    rw = Chem.RWMol()
    rw.AddAtom(Chem.Atom(z1))
    rw.AddAtom(Chem.Atom(z2))
    rw.AddBond(0, 1, bond_type)
    return rw.GetBondBetweenAtoms(0, 1)


def _carbon_array(n: int):
    arr = struc.AtomArray(n)
    arr.coord = np.zeros((n, 3), dtype=np.float32)
    arr.atom_name = np.array([f"C{i}" for i in range(n)], dtype="U4")
    arr.element = np.array(["C"] * n, dtype="U4")
    return arr


def _ligand_info(arr):
    return NonStandardResidueInfo(
        res_name="LG1",
        component_type="UNKNOWN",
        atom_names=tuple(str(n) for n in arr.atom_name),
        elements=tuple(str(e) for e in arr.element),
        coords=arr.coord.copy(),
        atom_array=arr,
    )


def test_detect_text_bond_and_smiles_utilities() -> None:
    fe = Chem.MolFromSmiles("[Fe]")
    assert fe.GetNumAtoms() == 1
    assert detect._strip_metals(fe).GetNumAtoms() == 0
    cco = Chem.MolFromSmiles("CCO")
    assert detect._strip_metals(cco).GetNumAtoms() == cco.GetNumAtoms()

    for smiles, expected in (
        ("c1ccccc1", struc.BondType.AROMATIC),
        ("CC", struc.BondType.SINGLE),
        ("C=C", struc.BondType.DOUBLE),
        ("C#C", struc.BondType.TRIPLE),
    ):
        bond = Chem.MolFromSmiles(smiles).GetBondWithIdx(0)
        assert detect._rdkit_bond_to_biotite_type(bond) == int(expected)
    assert detect._rdkit_bond_to_biotite_type(
        _rw_bond(6, 6, Chem.BondType.QUADRUPLE)
    ) == int(struc.BondType.QUADRUPLE)
    assert detect._rdkit_bond_to_biotite_type(
        _rw_bond(7, 6, Chem.BondType.DATIVE)
    ) == int(struc.BondType.ANY)

    mol = Chem.MolFromSmiles("CC")
    assert detect._infer_res_name_from_mol2(mol, "FALL") == "FALL"
    mol.GetAtomWithIdx(0).SetProp("_TriposSubstName", "LIG")
    assert detect._infer_res_name_from_mol2(mol, "FALL") == "LIG"

    assert detect._source_subtype_from_mol2_atom_type("C.ar") == "ar"
    assert detect._source_subtype_from_mol2_atom_type("C") == "?"
    assert detect._source_subtype_from_mol2_atom_type("") == "?"

    good = "@<TRIPOS>MOLECULE\nLIG\n 3 2 1 0 0\nSMALL\nGASTEIGER\n@<TRIPOS>ATOM\n"
    assert detect._mol2_charge_model_from_text(good) == "GASTEIGER"
    assert (
        detect._mol2_charge_model_from_text(
            "@<TRIPOS>MOLECULE\nLIG\n 3 2\n@<TRIPOS>ATOM\n"
        )
        == ""
    )
    assert detect._mol2_charge_model_from_text("nothing here\n") == ""

    bonds = detect._mol2_single_bond_ids(
        "@<TRIPOS>BOND\n1 1 2 1\n2 2 3 2\n3 3 4 ar\nbad line\n5 x y 1\n"
    )
    assert bonds == {frozenset((1, 2))}

    fixed = detect._normalize_radical_oxygens_in_smiles("CC(=O)[O]")
    fixed_mol = Chem.MolFromSmiles(fixed)
    assert fixed_mol is not None and any(
        a.GetFormalCharge() == -1 for a in fixed_mol.GetAtoms()
    )
    assert detect._normalize_radical_oxygens_in_smiles("CCO") == "CCO"
    assert (
        detect._normalize_radical_oxygens_in_smiles("not a smiles!!!")
        == "not a smiles!!!"
    )
    assert Chem.MolFromSmiles(detect._dimorphite_protonate_smiles("CC(=O)O", ph=7.4))
    assert detect._dimorphite_protonate_smiles("xxx!!!") == "xxx!!!"


@pytest.mark.parametrize(
    "model, expected",
    [
        ("MMFF94", True),
        ("MMFF94_CHARGES", True),
        ("AM1-BCC", True),
        ("USER_CHARGES", True),
        ("NO_CHARGES", False),
        ("DEL_RE", False),
        ("GASTEIGER", False),
        ("GAST_HUCK", False),
        ("HUCKEL", False),
        ("PULLMAN", False),
        ("MULLIKEN_CHARGES", False),
        ("GAUSS80_CHARGES", False),
        ("AMPAC_CHARGES", False),
    ],
)
def test_charge_model_is_authoritative(model, expected) -> None:
    assert detect._charge_model_is_authoritative(model) is expected


@pytest.mark.parametrize(
    "center_atomic_number, n_substituents",
    [(6, 0), (15, 1), (16, 1)],
    ids=["carbonate", "phosphate", "sulfonate"],
)
def test_infer_oxyacid_bonds_is_generic(center_atomic_number, n_substituents) -> None:
    mol = Chem.RWMol()
    center = mol.AddAtom(Chem.Atom(center_atomic_number))
    delocalized_bonds, declared_charges, oxygen_indices = set(), {}, []
    for charge in (0, -1, -1):
        oxygen = Chem.Atom(8)
        oxygen.SetFormalCharge(charge)
        oxygen.SetProp("_TriposAtomType", "O.co2")
        oxygen_index = mol.AddAtom(oxygen)
        mol.AddBond(center, oxygen_index, Chem.BondType.SINGLE)
        oxygen_indices.append(oxygen_index)
        delocalized_bonds.add(frozenset((center, oxygen_index)))
        if charge:
            declared_charges[oxygen_index] = charge
    for _ in range(n_substituents):
        mol.AddBond(center, mol.AddAtom(Chem.Atom(6)), Chem.BondType.SINGLE)

    _infer_oxyacid_bonds(mol, declared_charges, delocalized_bonds)
    orders = [
        mol.GetBondBetweenAtoms(center, ox).GetBondTypeAsDouble()
        for ox in oxygen_indices
    ]
    assert sorted(orders) == [1.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "neighbors, center, substituents, expected",
    [
        (((7, 1, 0), (7, 2, 0)), 6, 1, "CC(=N)N"),
        (((7, 0, 0), (7, 0, 0)), 6, 1, "CC(=N)N"),
        (((7, 1, 0), (7, 2, 0), (7, 2, 0)), 6, 0, "N=C(N)N"),
        (((7, 1, 1), (7, 2, 0), (7, 2, 0)), 6, 0, "C[NH+]=C(N)N"),
        (((7, 2, 0), (7, 1, 1), (7, 2, 0)), 6, 0, "CNC(N)=[NH2+]"),
        (((8, 0, 0), (8, 1, 0)), 6, 1, "CC(=O)O"),
        (((8, 1, 0), (8, 0, 0)), 6, 1, "CC(=O)O"),
        (((8, 0, 0), (8, 0, 0)), 6, 1, "CC(=O)[O-]"),
        (((8, 0, 0), (8, 0, 0), (8, 0, 1)), 15, 1, "COP(C)(=O)[O-]"),
        (((8, 0, 0), (8, 0, 0)), 7, 1, "C[N+](=O)[O-]"),
    ],
    ids=[
        "amidine",
        "amidine_without_hydrogens",
        "guanidine",
        "guanidinium_substituted_nitrogen_nearest",
        "guanidinium_substituted_nitrogen_second",
        "carboxylic_acid",
        "carboxylic_acid_hydroxyl_nearest",
        "carboxylate",
        "phosphonate_ester",
        "nitro",
    ],
)
def test_localization_places_the_double_bond_without_reprotonating(
    neighbors, center, substituents, expected
) -> None:
    """The double bond goes where it does not force a neighbour positive."""
    molecule, delocalized_bonds = delocalized_center(neighbors, center, substituents)
    _infer_oxyacid_bonds(molecule, {}, delocalized_bonds)
    Chem.SanitizeMol(molecule)
    assert Chem.MolToSmiles(Chem.RemoveHs(molecule)) == expected


@pytest.mark.parametrize(
    "neighbors, center, substituents, declared, expected, net",
    [
        (((7, 1, 1), (7, 2, 0), (7, 2, 0)), 6, 0, {4: 1}, "CNC(N)=[NH2+]", 1),
        (((7, 2, 0), (7, 2, 0)), 6, 1, {4: 1}, "CC(N)=[NH2+]", 1),
        (((8, 0, 0), (8, 0, 0)), 6, 1, {2: -1}, "CC(=O)[O-]", -1),
        (((8, 0, 0), (8, 0, 0), (8, 0, 0)), 16, 1, {3: -1}, "CS(=O)(=O)[O-]", -1),
    ],
    ids=["guanidinium", "amidinium", "carboxylate", "mesylate"],
)
def test_a_declared_charge_and_an_inferred_one_agree(
    neighbors, center, substituents, declared, expected, net
) -> None:
    """What the file says settles where the double bond goes, not what it adds."""
    molecule, delocalized_bonds = delocalized_center(neighbors, center, substituents)
    for index, charge in declared.items():
        molecule.GetAtomWithIdx(index).SetFormalCharge(charge)
    _infer_oxyacid_bonds(molecule, dict(declared), delocalized_bonds)
    Chem.SanitizeMol(molecule)
    assert Chem.MolToSmiles(Chem.RemoveHs(molecule)) == expected
    assert Chem.GetFormalCharge(molecule) == net


def test_contradictory_declared_charges_fail_rather_than_invent_a_center() -> None:
    """Both carboxylate oxygens cannot be the anion; refuse instead of balancing."""
    molecule, delocalized_bonds = delocalized_center(((8, 0, 0), (8, 0, 0)), 6, 1)
    declared = {1: -1, 2: -1}
    for index, charge in declared.items():
        molecule.GetAtomWithIdx(index).SetFormalCharge(charge)
    _infer_oxyacid_bonds(molecule, dict(declared), delocalized_bonds)
    assert not any(
        atom.GetSymbol() == "C" and atom.GetFormalCharge()
        for atom in molecule.GetAtoms()
    )
    with pytest.raises(Chem.AtomValenceException):
        Chem.SanitizeMol(molecule)


def test_authoritative_neutralized_charges_need_not_match_formal_charge() -> None:
    mol2 = NEUTRALIZED_AMMONIUM_MOL2.format(charge_model="USER_CHARGES")
    info = detect._nonstandard_residue_info_from_mol2_block(mol2)
    assert info.atom_array.charge.sum() == 1
    assert sum(info.partial_charges.values()) == pytest.approx(0)
    assert not info.protonate


@pytest.mark.parametrize(
    "charge_model",
    [
        "NO_CHARGES",
        "DEL_RE",
        "GASTEIGER",
        "GAST_HUCK",
        "HUCKEL",
        "PULLMAN",
        "MULLIKEN_CHARGES",
        "GAUSS80_CHARGES",
        "AMPAC_CHARGES",
    ],
)
def test_non_authoritative_charge_models_regenerate_in_auto(
    monkeypatch, tmp_path, charge_model
) -> None:
    path = tmp_path / "ammonium.mol2"
    path.write_text(NEUTRALIZED_AMMONIUM_MOL2.format(charge_model=charge_model))
    with pytest.raises(ValueError, match="authoritative partial charges"):
        preparation._prepare_mol2(path, mode="keep")
    monkeypatch.setattr(
        preparation,
        "_prepare_ligand_via_smiles",
        lambda _info, **_kwargs: "regenerated",
    )
    assert preparation._prepare_mol2(path, mode="auto") == "regenerated"


@pytest.mark.parametrize(
    "charges, usable",
    [
        ([0.1, -0.1, 0.0, 0.0, 0.0], True),
        ([0.17, -0.03, 0.0, 0.0, 0.0], False),
        ([np.nan, 0.0, 0.0, 0.0, 0.0], False),
        ([0.0], False),
        (None, False),
    ],
    ids=["ok", "wrong-net", "nonfinite", "wrong-shape", "missing"],
)
def test_generated_charge_validation(charges, usable) -> None:
    assert rdkit_backend._usable(charges, rdkit_backend._smiles_to_mol("C")) is usable


def test_eem_charges_and_no_usable_charges_error(monkeypatch) -> None:
    water = Chem.MolFromMolBlock(
        "\n  water\n\n"
        "  3  2  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 O   0  0\n"
        "    0.9572    0.0000    0.0000 H   0  0\n"
        "   -0.2400    0.9266    0.0000 H   0  0\n"
        "  1  2  1  0\n"
        "  1  3  1  0\n"
        "M  END\n",
        removeHs=False,
    )
    assert rdkit_backend._eem_partial_charges(water) == pytest.approx(
        [-0.641178, 0.320585, 0.320593], abs=1e-6
    )
    assert rdkit_backend._eem_partial_charges(Chem.MolFromSmiles("O")) is None

    monkeypatch.setattr(rdkit_backend, "_mmff94_partial_charges", lambda _mol: None)
    monkeypatch.setattr(rdkit_backend, "_eem_partial_charges", lambda _mol: None)
    with pytest.raises(ValueError, match="could not compute partial charges"):
        rdkit_backend._partial_charges(rdkit_backend._smiles_to_mol("C"), "C")


@pytest.mark.parametrize("geometry", ["optimize", "keep"])
@pytest.mark.parametrize(
    "mode, prepared_input, expected",
    [
        ("keep", True, "kept"),
        ("auto", True, "kept"),
        ("auto", False, "regenerated"),
        ("regenerate", True, "regenerated"),
        ("regenerate", False, "regenerated"),
    ],
)
def test_mol2_preparation_mode_dispatch(
    monkeypatch, mode, prepared_input, expected, geometry
) -> None:
    info = SimpleNamespace(protonate=not prepared_input)
    monkeypatch.setattr(
        detect, "nonstandard_residue_info_from_mol2", lambda *_a, **_k: info
    )
    monkeypatch.setattr(
        preparation, "_without_oxyacid_overprotonation", lambda _info: _info
    )

    def keep(_info, *, name_source, geometry):
        assert name_source is _info
        return "kept", geometry

    monkeypatch.setattr(preparation, "prepare_single_ligand", keep)
    monkeypatch.setattr(
        preparation,
        "_prepare_ligand_via_smiles",
        lambda _info, *, geometry, **_k: ("regenerated", geometry),
    )
    assert preparation._prepare_mol2("lig.mol2", mode=mode, geometry=geometry) == (
        expected,
        geometry,
    )


def test_structure_to_smiles_failure_contracts(monkeypatch) -> None:
    def _boom(*a, **k):
        raise RuntimeError("boom")

    with monkeypatch.context() as mp:
        mp.setattr(s2s.Chem, "MolToSmiles", _boom)
        assert s2s._mol_to_smiles(Chem.MolFromSmiles("CCO")) is None

    arr = atom_array_from_file(DATA / "ligand_cif_fixtures" / "vww.bonds_present.cif")
    monkeypatch.setattr(s2s, "_mol_to_smiles", lambda *a, **k: None)
    with pytest.raises(ValueError, match="Could not derive a SMILES"):
        s2s.ligand_smiles_from_atom_array(arr, res_name="LIG")


def test_authoritative_charges_mapping_and_errors() -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert _authoritative_charges_by_index(
        ["C1", "C2", "O1"], {"C1": 0.1, "C2": -0.1, "O1": -0.3}, mol
    ) == {0: 0.1, 1: -0.1, 2: -0.3}

    for names, charges, kwargs, match in (
        (["C1", "C2", "O1"], None, {}, "no authoritative partial charges"),
        (["C1", "C2"], {"C1": 0.0}, {}, "atom-count mismatch"),
        (
            ["C1", "C2", "O1"],
            {"C1": 0.1, "C2": -0.1},
            {"ligand_name": "LIG"},
            "missing for atoms",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            _authoritative_charges_by_index(names, charges, mol, **kwargs)


def test_infer_element_from_name_and_empty_missing_cif() -> None:
    for raw, expected in (
        ("CB", "C"),
        ("CA", "Ca"),
        ("CL", "Cl"),
        ("C", "C"),
        ("", "?"),
        ("1", "?"),
    ):
        assert _infer_element_from_name(raw) == expected
    assert preparation._missing_cif_heavy_atom_names(object(), set()) == set()


@pytest.mark.parametrize(
    ("n_atoms", "any_bond", "match"),
    [
        (0, False, "empty atom array"),
        (2, False, "bond inference is unsupported"),
        (2, True, "topology-only bonds"),
    ],
    ids=["empty", "no-bonds", "any-bonds"],
)
def test_ligand_atom_array_to_rdkit_mol_rejects_invalid_inputs(
    n_atoms, any_bond, match
) -> None:
    arr = _carbon_array(n_atoms)
    if any_bond:
        arr.bonds = struc.BondList(
            2, np.array([[0, 1, int(struc.BondType.ANY)]], dtype=np.uint32)
        )
    with pytest.raises(ValueError, match=match):
        _ligand_atom_array_to_rdkit_mol(_ligand_info(arr))
