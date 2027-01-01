"""The mol2 reader: skeleton parsing and kekulization with charge placement."""

import logging

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from tmol_core.ligand import ligand_smiles_from_atom_array
from tmol_core.ligand._detect import (
    _nonstandard_residue_info_from_mol2_block as _info_from_mol2,
)
from tmol_core.ligand._mol2_reader import _kekulize_with_charges, _mol2_skeleton
from tmol_core.ligand._rdkit_backend import _smiles_to_mol, _write_mol2

ROUND_TRIP = (
    "c1ccccc1 c1ccncc1 c1cc[nH]c1 c1c[nH+]c[nH]1 C[n+]1ccccc1 "
    "c1ccc2[nH]ccc2c1 O=c1cc[nH]c(=O)[nH]1 CC(=O)[O-] O=C([O-])c1ccccc1 "
    "C[N+](C)(C)C NC(N)=[NH2+] COP(=O)([O-])[O-] Cc1nc2ccccc2s1 "
    "c1ccc(-c2ccccn2)nc1"
).split()

HEAVY_ATOM_ONLY = (
    "c1ccccc1 c1ccncc1 c1cc[nH]c1 c1ccc2[nH]ccc2c1 c1c[nH]cn1 "
    "c1ccoc1 Cc1ccc(O)cc1 O=C(O)c1ccccc1 c1ccc2ccccc2c1"
).split()


def _write_zero_mol2(mol: Chem.Mol, charges="USER_CHARGES", *, embed=False) -> str:
    if embed:
        AllChem.EmbedMolecule(mol, randomSeed=1)
    else:
        mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
    return _write_mol2(mol, [0.0] * mol.GetNumAtoms(), charges)


def _mol2(smiles: str) -> str:
    return _write_zero_mol2(_smiles_to_mol(smiles))


def _read(block: str, net_charge, pinned=None) -> Chem.Mol:
    mol = _mol2_skeleton(block)
    _kekulize_with_charges(mol, pinned or {}, net_charge)
    Chem.SanitizeMol(mol)
    return mol


def _canonical(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def _canon_array(atom_array) -> str:
    return Chem.CanonSmiles(ligand_smiles_from_atom_array(atom_array))


def _handwritten_mol2(atoms, bonds, charges="USER_CHARGES") -> str:
    al = [
        f"{i} {n} {i:.1f} 0.0 0.0 {t} 1 LIG {q:.4f}"
        for i, (n, t, q) in enumerate(atoms, 1)
    ]
    bl = [f"{k} {i} {j} {o}" for k, (i, j, o) in enumerate(bonds, 1)]
    head = ["@<TRIPOS>MOLECULE", "LIG", f"{len(atoms)} {len(bonds)} 1", "SMALL"]
    return "\n".join(
        [*head, charges, "", "@<TRIPOS>ATOM", *al, "@<TRIPOS>BOND", *bl, ""]
    )


def _spec_atoms(spec: str):
    return [(n, t, float(q)) for n, t, q in (tok.split(":") for tok in spec.split())]


def _methylamine(n_h_on_n: int, charges: str, total: float) -> str:
    atoms = [("C1", "C.3", 0.0), ("N1", "N.4", total)] + [
        (f"H{i}", "H", 0.0) for i in range(3 + n_h_on_n)
    ]
    bonds = [(1, i, "1") for i in (2, 3, 4, 5)] + [
        (2, 6 + i, "1") for i in range(n_h_on_n)
    ]
    return _handwritten_mol2(atoms, bonds, charges)


@pytest.mark.parametrize("smiles", ROUND_TRIP)
def test_generated_mol2_reads_back_to_the_same_molecule(smiles):
    ref = Chem.MolFromSmiles(smiles)
    got = _read(_mol2(smiles), Chem.GetFormalCharge(ref))
    assert _canonical(got) == _canonical(ref)


def test_net_charge_decides_where_a_ring_proton_leaves_a_charge():
    mol = _read(_mol2("c1c[nH+]c[nH]1"), 1)
    assert [a.GetSymbol() for a in mol.GetAtoms() if a.GetFormalCharge()] == ["N"]


def test_pinned_charges_are_kept():
    block = _mol2("c1c[nH+]c[nH]1")
    ns = [a.GetIdx() for a in _mol2_skeleton(block).GetAtoms() if a.GetAtomicNum() == 7]
    mol = _read(block, 1, pinned={ns[1]: 1})
    assert [mol.GetAtomWithIdx(i).GetFormalCharge() for i in ns[:2]] == [0, 1]


def test_a_net_charge_two_charge_changes_away_is_reached():
    assert _canonical(_read(_mol2("c1c[nH+]cc[nH+]1"), 2)) == Chem.CanonSmiles(
        "c1c[nH+]cc[nH+]1"
    )


def test_an_unreachable_net_charge_warns_and_places_the_fewest_charges(caplog):
    with caplog.at_level(logging.WARNING, logger="tmol_core.ligand._mol2_reader"):
        mol = _read(_mol2("c1ccccc1"), 2)
    assert "declared net charge" in caplog.text and Chem.GetFormalCharge(mol) == 0


def test_without_a_net_charge_an_aromatic_charge_is_not_guessed():
    block = _mol2("c1c[nH+]c[nH]1")
    with pytest.raises(ValueError, match="need charges"):
        _read(block, None)


@pytest.mark.parametrize("smiles", HEAVY_ATOM_ONLY)
def test_a_mol2_without_hydrogens_reads_as_the_neutral_molecule(smiles):
    block = _write_zero_mol2(
        Chem.RemoveHs(_smiles_to_mol(smiles)), "NO_CHARGES", embed=True
    )
    assert _canon_array(_info_from_mol2(block).atom_array) == Chem.CanonSmiles(smiles)


@pytest.mark.parametrize("smiles", ["C[S+](C)C", "CO[P+](O)(O)O"])
def test_an_atom_with_extra_bonds_is_a_cation_not_given_a_hydrogen(smiles):
    got = _read(_mol2(smiles), None)
    assert _canonical(got) == _canonical(Chem.MolFromSmiles(smiles))


def test_a_metal_whole_number_partial_charge_is_its_formal_charge():
    mol = Chem.RWMol(Chem.AddHs(Chem.MolFromSmiles("CO.CO.CO.[Fe]")))
    oh_h = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetAtomicNum() == 8
    ]
    for i in sorted(oh_h, reverse=True):
        mol.RemoveAtom(i)
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
    charges = [{8: -1.0, 26: 3.0}.get(a.GetAtomicNum(), 0.0) for a in mol.GetAtoms()]
    arr = _info_from_mol2(_write_mol2(mol, charges, "USER_CHARGES")).atom_array
    charged = sorted((str(e), int(q)) for e, q in zip(arr.element, arr.charge) if q)
    assert charged == [("Fe", 3)] + [("O", -1)] * 3


def test_a_proton_drawn_on_a_sulfinate_sulfur_is_dropped():
    atoms = _spec_atoms(
        "C1:C.3:0 S1:S.o2:0 O1:O.co2:-0.5 O2:O.co2:-0.5 HS:H:0 H1:H:0 H2:H:0 H3:H:0"
    )
    bonds = [(1, 2, "1"), (2, 3, "ar"), (2, 4, "ar"), (2, 5, "1")] + [
        (1, i, "1") for i in (6, 7, 8)
    ]
    info = _info_from_mol2(_handwritten_mol2(atoms, bonds))
    assert "HS" not in info.atom_names
    assert _canon_array(info.atom_array) == Chem.CanonSmiles("CS(=O)[O-]")


def test_a_carboxylate_carbon_with_another_double_bond_is_rejected():
    atoms = _spec_atoms("C1:C.2:0 C2:C.2:0 O1:O.co2:-0.5 O2:O.co2:-0.5 H1:H:0 H2:H:0")
    bonds = [(1, 2, "2"), (2, 3, "ar"), (2, 4, "ar"), (1, 5, "1"), (1, 6, "1")]
    block = _handwritten_mol2(atoms, bonds)
    with pytest.raises(ValueError, match="no double bond to oxygen"):
        _info_from_mol2(block)


def test_an_n4_without_its_hydrogens_is_the_ammonium():
    assert list(
        _info_from_mol2(_methylamine(0, "NO_CHARGES", 0.0)).atom_array.charge[:2]
    ) == [0, 1]


def test_a_trusted_total_overrules_a_mistyped_n4():
    assert (
        _canon_array(_info_from_mol2(_methylamine(2, "USER_CHARGES", 0.0)).atom_array)
        == "CN"
    )


def test_a_declared_charge_allows_the_hydrogens_it_needs():
    arr = _info_from_mol2(_mol2("C[SH+](C)=O")).atom_array
    assert len(arr) == 11 and arr.charge.tolist().count(1) == 1


def test_aromatic_bonds_become_single_or_double():
    mol = _mol2_skeleton(_mol2("c1ccccc1"))
    _kekulize_with_charges(mol, {}, 0)
    orders = sorted(b.GetBondTypeAsDouble() for b in mol.GetBonds() if b.IsInRing())
    assert orders == [1.0] * 3 + [2.0] * 3


def test_atom_without_an_element_is_rejected():
    block = _mol2("C").replace("C.3", "Xx.3")
    with pytest.raises(ValueError, match="names no element"):
        _mol2_skeleton(block)


def test_undefined_bond_order_is_rejected():
    block = _mol2("CC").replace("    1\n", "   un\n", 1)
    with pytest.raises(ValueError, match="Undefined MOL2 bond order"):
        _mol2_skeleton(block)


def test_substructure_name_is_kept():
    atom0 = _mol2_skeleton(_mol2("C")).GetAtomWithIdx(0)
    assert atom0.GetProp("_TriposSubstName") == "UNL1"


@pytest.mark.parametrize(
    "smiles", "c1ccccc1 c1ccncc1 c1ccc2ccccc2c1 c1cc[nH]c1 c1ccc2[nH]ccc2c1".split()
)
def test_omitted_aromatic_hydrogens_do_not_create_charges(smiles):
    parsed = _read(_write_zero_mol2(Chem.MolFromSmiles(smiles), "NO_CHARGES"), None)
    assert Chem.GetFormalCharge(parsed) == 0
    assert any(a.GetNumRadicalElectrons() for a in parsed.GetAtoms())
