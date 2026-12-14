"""Tripos atom and bond types the RDKit backend writes into generated mol2."""

import pytest
from rdkit import Chem

from tmol_core.ligand._rdkit_backend import (
    _smiles_to_mol,
    _sybyl_atom_type,
    _sybyl_bond_type,
)

# Heavy-atom types in SMILES order.
ATOM_TYPES = {
    "c1ccccc1": ["C.ar"] * 6,
    "CC(=O)[O-]": ["C.3", "C.2", "O.co2", "O.co2"],
    "CC(=O)NC": ["C.3", "C.2", "O.2", "N.am", "C.3"],
    "NC(N)=[NH2+]": ["N.pl3", "C.cat", "N.pl3", "N.pl3"],
    "C[N+](C)(C)C": ["C.3", "N.4", "C.3", "C.3", "C.3"],
    "[NH3+]NC": ["N.4", "N.3", "C.3"],
    "C[N+](C)(C)NC(C)=O": ["C.3", "N.4", "C.3", "C.3", "N.am", "C.2", "C.3", "O.2"],
    "[NH3+]c1ccccc1": ["N.pl3"] + ["C.ar"] * 6,
    "C[N+](C)(C)[O-]": ["C.3", "N.3", "C.3", "C.3", "O.co2"],
    "CC#N": ["C.3", "C.1", "N.1"],
    "CC=NC": ["C.3", "C.2", "N.2", "C.3"],
    "CN(C)C=C": ["C.3", "N.pl3", "C.3", "C.2", "C.2"],
    "CNC": ["C.3", "N.3", "C.3"],
    "CON=C(C)C": ["C.3", "O.2", "N.2", "C.2", "C.3", "C.3"],
    "CC(=O)ON=C(C)C": ["C.3", "C.2", "O.2", "O.3", "N.2", "C.2", "C.3", "C.3"],
    "C=COP(=O)(O)O": ["C.2", "C.2", "O.2", "P.3", "O.2", "O.3", "O.3"],
    "Oc1ccccc1": ["O.3"] + ["C.ar"] * 6,
    "CC(=O)OC": ["C.3", "C.2", "O.2", "O.3", "C.3"],
    "CS(=O)(=O)NC": ["C.3", "S.O2", "O.2", "O.2", "N.3", "C.3"],
    "CS(C)=O": ["C.3", "S.O", "C.3", "O.2"],
    "CS(=O)[O-]": ["C.3", "S.3", "O.2", "O.co2"],
    "c1ccsc1": ["C.ar", "C.ar", "C.ar", "S.2", "C.ar"],
    "CSC": ["C.3", "S.3", "C.3"],
    "CS(=O)(=O)NN=CC": ["C.3", "S.O2", "O.2", "O.2", "N.pl3", "N.2", "C.2", "C.3"],
    "CN(C)O": ["C.3", "N.3", "C.3", "O.3"],
    "COP(=O)([O-])[O-]": ["C.3", "O.3", "P.3", "O.2", "O.co2", "O.co2"],
    "c1ccncc1": ["C.ar", "C.ar", "C.ar", "N.ar", "C.ar", "C.ar"],
    "CC(=S)NC": ["C.3", "C.2", "S.2", "N.am", "C.3"],
    "NC(=O)N": ["N.am", "C.2", "O.2", "N.am"],
    "CC(=N)N": ["C.3", "C.2", "N.2", "N.pl3"],
}

# (SMILES, heavy-atom index pair, bond type).
BOND_TYPES = [
    ("c1ccccc1", (0, 1), "ar"),
    ("CC(=O)[O-]", (1, 2), "ar"),
    ("CC(=O)[O-]", (1, 3), "ar"),
    ("CC(=O)NC", (1, 3), "am"),
    ("CC(=O)NC", (1, 2), "2"),
    ("CC(=S)NC", (1, 3), "1"),
    ("C[NH+]=C(C)C(C)=O", (1, 2), "2"),
    ("CC#N", (1, 2), "3"),
    ("COP(=O)([O-])[O-]", (2, 4), "1"),
]


@pytest.mark.parametrize("smiles", list(ATOM_TYPES))
def test_atom_types_follow_tripos_conventions(smiles):
    mol = _smiles_to_mol(smiles)
    n = Chem.MolFromSmiles(smiles).GetNumAtoms()
    types = [_sybyl_atom_type(mol.GetAtomWithIdx(i)) for i in range(n)]
    assert types == ATOM_TYPES[smiles]


@pytest.mark.parametrize("smiles, pair, expected", BOND_TYPES)
def test_bond_types_follow_tripos_conventions(smiles, pair, expected):
    mol = _smiles_to_mol(smiles)
    assert _sybyl_bond_type(mol.GetBondBetweenAtoms(*pair)) == expected


def test_hydrogens_are_typed_h():
    mol = _smiles_to_mol("CO")
    assert {_sybyl_atom_type(a) for a in mol.GetAtoms() if a.GetAtomicNum() == 1} == {
        "H"
    }
