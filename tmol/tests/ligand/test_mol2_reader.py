"""The mol2 reader: skeleton parsing and kekulization with charge placement."""

import logging

import pytest
from rdkit import Chem

from tmol.ligand._mol2_reader import _kekulize_with_charges, _mol2_skeleton
from tmol.ligand._rdkit_backend import _smiles_to_mol, _write_mol2


def _mol2(smiles: str) -> str:
    """Generated mol2 text for a SMILES, with zero coordinates and charges."""
    mol = _smiles_to_mol(smiles)
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
    return _write_mol2(mol, [0.0] * mol.GetNumAtoms(), "USER_CHARGES")


def _read(block: str, net_charge, pinned=None) -> Chem.Mol:
    mol = _mol2_skeleton(block)
    _kekulize_with_charges(mol, pinned or {}, net_charge)
    Chem.SanitizeMol(mol)
    return mol


def _canonical(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


ROUND_TRIP = [
    "c1ccccc1",
    "c1ccncc1",
    "c1cc[nH]c1",
    "c1c[nH+]c[nH]1",
    "C[n+]1ccccc1",
    "c1ccc2[nH]ccc2c1",
    "O=c1cc[nH]c(=O)[nH]1",
    "CC(=O)[O-]",
    "O=C([O-])c1ccccc1",
    "C[N+](C)(C)C",
    "NC(N)=[NH2+]",
    "COP(=O)([O-])[O-]",
    "Cc1nc2ccccc2s1",
    "c1ccc(-c2ccccn2)nc1",
]


@pytest.mark.parametrize("smiles", ROUND_TRIP)
def test_generated_mol2_reads_back_to_the_same_molecule(smiles):
    """Charges are not pinned; the reader recovers them from bonds and net charge."""
    net = Chem.GetFormalCharge(Chem.MolFromSmiles(smiles))
    assert _canonical(_read(_mol2(smiles), net)) == _canonical(
        Chem.MolFromSmiles(smiles)
    )


def test_net_charge_decides_where_a_ring_proton_leaves_a_charge():
    """Imidazole with H on both nitrogens is the cation; the charge is on N."""
    mol = _read(_mol2("c1c[nH+]c[nH]1"), 1)
    charged = [a.GetSymbol() for a in mol.GetAtoms() if a.GetFormalCharge()]
    assert charged == ["N"]


def test_pinned_charges_are_kept():
    block = _mol2("c1c[nH+]c[nH]1")
    skeleton = _mol2_skeleton(block)
    nitrogens = [a.GetIdx() for a in skeleton.GetAtoms() if a.GetAtomicNum() == 7]
    mol = _read(block, 1, pinned={nitrogens[1]: 1})
    assert mol.GetAtomWithIdx(nitrogens[1]).GetFormalCharge() == 1
    assert mol.GetAtomWithIdx(nitrogens[0]).GetFormalCharge() == 0


def test_an_unreachable_net_charge_warns_and_places_the_fewest_charges(caplog):
    with caplog.at_level(logging.WARNING, logger="tmol.ligand._mol2_reader"):
        mol = _read(_mol2("c1ccccc1"), 2)
    assert "declared net charge" in caplog.text
    assert Chem.GetFormalCharge(mol) == 0


def test_aromatic_bonds_become_single_or_double():
    mol = _mol2_skeleton(_mol2("c1ccccc1"))
    _kekulize_with_charges(mol, {}, 0)
    orders = sorted(b.GetBondTypeAsDouble() for b in mol.GetBonds() if b.IsInRing())
    assert orders == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]


def test_atom_without_an_element_is_rejected():
    block = _mol2("C").replace("C.3", "Xx.3")
    with pytest.raises(ValueError, match="names no element"):
        _mol2_skeleton(block)


def test_undefined_bond_order_is_rejected():
    block = _mol2("CC").replace("    1\n", "   un\n", 1)
    with pytest.raises(ValueError, match="Undefined MOL2 bond order"):
        _mol2_skeleton(block)


def test_substructure_name_is_kept():
    mol = _mol2_skeleton(_mol2("C"))
    assert mol.GetAtomWithIdx(0).GetProp("_TriposSubstName") == "UNL1"


@pytest.mark.parametrize(
    "smiles",
    ["c1ccccc1", "c1ccncc1", "c1ccc2ccccc2c1", "c1cc[nH]c1", "c1ccc2[nH]ccc2c1"],
)
def test_omitted_aromatic_hydrogens_do_not_create_charges(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
    block = _write_mol2(mol, [0.0] * mol.GetNumAtoms(), "NO_CHARGES")
    parsed = _read(block, None)
    assert Chem.GetFormalCharge(parsed) == 0
    # Missing H remains detectable by the ligand-preparation pipeline.
    assert any(a.GetNumRadicalElectrons() for a in parsed.GetAtoms())
