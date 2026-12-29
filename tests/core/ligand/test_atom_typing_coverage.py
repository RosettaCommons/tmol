"""Direct coverage of the Rosetta atom-type classifier across diverse chemistry."""

from __future__ import annotations

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from tmol_core.ligand._atom_typing import (
    HYB_SP2,
    HYB_SP3,
    RosettaTypingState,
    _assign_missing_hybridization,
    _assign_tmol_atom_types,
    _classify_H,
    _classify_N_sp2,
    _classify_O,
    _classify_O_no_carbon,
    _classify_O_sp2,
    _classify_S,
    _get_hyb,
    _has_sp2_oxygen_neighbor,
    _neighbor_counts,
)

_MOLECULES: dict[str, str] = {
    "primary_amine": "CCN",
    "secondary_amine": "CCNC",
    "tertiary_amine": "CCN(C)C",
    "amide": "CC(=O)N",
    "n_methyl_amide": "CC(=O)NC",
    "nitrile": "CC#N",
    "pyridine": "c1ccncc1",
    "pyrrole": "c1cc[nH]c1",
    "imidazole": "c1c[nH]cn1",
    "nitro": "O=[N+]([O-])C",
    "guanidine": "NC(=N)N",
    "amidine": "CC(=N)N",
    "aminopyridine": "Nc1ccccn1",
    "adenine": "Nc1ncnc2[nH]cnc12",
    "uracil": "O=c1cc[nH]c(=O)[nH]1",
    "cytosine": "Nc1cc[nH]c(=O)n1",
    "sulfonamide": "CS(=O)(=O)N",
    "indole": "c1ccc2[nH]ccc2c1",
    "aziridine": "C1CN1",
    "azide_like": "CN=[N+]=[N-]",
    "hydroxyl": "CCO",
    "ether": "COC",
    "aldehyde": "CC=O",
    "ketone": "CC(=O)C",
    "carboxylic_acid": "CC(=O)O",
    "carboxylate": "CC(=O)[O-]",
    "ester": "CC(=O)OC",
    "phosphate": "OP(=O)(O)O",
    "phosphonate": "CP(=O)(O)O",
    "sulfate": "OS(=O)(=O)O",
    "furan": "c1ccoc1",
    "water": "O",
    "epoxide": "C1CO1",
    "n_oxide": "C[N+](C)(C)[O-]",
    "thiol": "CS",
    "thioether": "CSC",
    "sulfoxide": "CS(=O)C",
    "sulfone": "CS(=O)(=O)C",
    "thiophene": "c1ccsc1",
    "disulfide": "CSSC",
    "trifluoromethyl": "CC(F)(F)F",
    "dichloromethane": "ClCCl",
    "dibromomethane": "BrCBr",
    "diiodomethane": "ICI",
    "cyclopropane": "C1CC1",
    "alkyne": "CC#C",
    "alkene": "C=C",
    "benzene": "c1ccccc1",
    "biphenyl": "c1ccc(-c2ccccc2)cc1",
    "styrene": "C=Cc1ccccc1",
    "acrylamide": "C=CC(=O)N",
    "phenol": "Oc1ccccc1",
    "aniline": "Nc1ccccc1",
    "benzaldehyde": "O=Cc1ccccc1",
    "pyrimidine": "c1cncnc1",
    "purine": "c1ncc2[nH]cnc2n1",
    "thione": "CC(=S)C",
    "nitroso": "CN=O",
    "phosphine": "P",
    "hydroxylamine": "NO",
    "oxime": "CC=NO",
    "thiocarbamate": "CSC(=O)N",
    "phenylcyclohexene": "C1=C(CCCC1)c1ccccc1",
}


def _mol(smiles: str, *, embed: bool = False) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"unparseable SMILES {smiles!r}"
    mol = Chem.AddHs(mol)
    if embed:
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xF00D
        if AllChem.EmbedMolecule(mol, params) != 0:
            if AllChem.EmbedMolecule(mol, useRandomCoords=True, randomSeed=1) != 0:
                AllChem.Compute2DCoords(mol)
    return mol


def _first_atom(mol: Chem.Mol, atomic_num: int):
    return next(a for a in mol.GetAtoms() if a.GetAtomicNum() == atomic_num)


@pytest.mark.parametrize("name", sorted(_MOLECULES))
def test_assign_tmol_atom_types_is_robust(name: str) -> None:
    """Every atom of a diverse molecule receives exactly one non-empty type."""
    mol = _mol(_MOLECULES[name], embed=True)
    assignments = _assign_tmol_atom_types(mol)
    assert len(assignments) == mol.GetNumAtoms()
    assert all(
        a.atom_type and isinstance(a.atom_type, str) and a.element for a in assignments
    )
    assert {a.index for a in assignments} == set(range(mol.GetNumAtoms()))


def test_assign_tmol_atom_types_refuses_an_unsupported_element() -> None:
    with pytest.raises(ValueError, match="element B"):
        _assign_tmol_atom_types(_mol("OB(O)O", embed=True))


def test_assign_tmol_atom_types_spot_checks() -> None:
    def types_for(smiles: str, element: str) -> set[str]:
        return {
            a.atom_type
            for a in _assign_tmol_atom_types(_mol(smiles, embed=True))
            if a.element == element
        }

    assert "Oat" in types_for("CC(=O)[O-]", "O")
    assert "Ohx" in types_for("CCO", "O")
    assert any(t.startswith(("CR", "aro")) for t in types_for("c1ccccc1", "C"))


def test_assign_tmol_atom_types_returns_state() -> None:
    pyr = _mol("c1ccncc1", embed=True)
    assignments, state = _assign_tmol_atom_types(pyr, return_state=True)
    assert len(assignments) == pyr.GetNumAtoms() and isinstance(
        state, RosettaTypingState
    )


def test_assign_missing_hybridization_geometry_and_aromatic() -> None:
    mol = _mol("CC(C)(C)C", embed=True)
    hyb = {a.GetIdx(): 0 for a in mol.GetAtoms()}
    _assign_missing_hybridization(mol, hyb, set())
    central = next(
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 6
        and sum(n.GetAtomicNum() == 6 for n in a.GetNeighbors()) == 4
    )
    assert hyb[central] in (HYB_SP2, HYB_SP3)
    assert all(v in (HYB_SP2, HYB_SP3) for v in hyb.values())

    aniline = _mol("Nc1ccccc1", embed=True)
    n_idx = _first_atom(aniline, 7).GetIdx()
    aro_ring = {a.GetIdx() for a in aniline.GetAtoms() if a.GetIsAromatic()}
    hyb_n = {n_idx: 0}
    _assign_missing_hybridization(aniline, hyb_n, aro_ring)
    assert hyb_n[n_idx] in (HYB_SP2, HYB_SP3)


class TestClassifierHelpers:
    def test_neighbor_counts_state_none(self) -> None:
        for atom in _mol("CC(=O)NCS").GetAtoms():
            nC, nH, nO, nN, nS, ntot = _neighbor_counts(atom)
            assert ntot == atom.GetDegree() and nC + nH + nO + nN + nS <= ntot

    def test_get_hyb_state_none(self) -> None:
        for smiles in ("c1ccccc1", "CCO", "CC#N"):
            assert all(_get_hyb(a) in (1, 2, 3, 5, 9) for a in _mol(smiles).GetAtoms())

    def test_has_sp2_oxygen_neighbor_state_none(self) -> None:
        ketone = _mol("CC(=O)C")
        carbonyl_c = next(
            a
            for a in ketone.GetAtoms()
            if a.GetAtomicNum() == 6
            and any(
                n.GetAtomicNum() == 8
                and ketone.GetBondBetweenAtoms(
                    a.GetIdx(), n.GetIdx()
                ).GetBondTypeAsDouble()
                == 2.0
                for n in a.GetNeighbors()
            )
        )
        methyl = next(
            a
            for a in ketone.GetAtoms()
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() == 0 and a is not carbonyl_c
        )
        assert _has_sp2_oxygen_neighbor(carbonyl_c) is True
        assert _has_sp2_oxygen_neighbor(methyl) is False

    def test_classify_h_on_phosphorus_is_hg(self) -> None:
        ph3 = _mol("P")
        assert _classify_H(_first_atom(ph3, 1), ph3) == "HG"

    def test_classify_s_terminal_thione(self) -> None:
        thione = _mol("CC(=S)C")
        assert _classify_S(_first_atom(thione, 16), thione) == "SG2"

    def test_classify_o_no_carbon_branches(self) -> None:
        po4 = _mol("OP(=O)(O)O")
        oh_on_p = next(
            a
            for a in po4.GetAtoms()
            if a.GetAtomicNum() == 8
            and any(n.GetAtomicNum() == 1 for n in a.GetNeighbors())
            and any(n.GetAtomicNum() == 15 for n in a.GetNeighbors())
        )
        assert _classify_O_no_carbon(oh_on_p, 3, 1, 0, 2) == "Ohx"
        no_o = _first_atom(_mol("NO"), 8)
        assert _classify_O_no_carbon(no_o, 3, 1, 1, 2) == "OG31"
        assert _classify_O_no_carbon(no_o, 3, 0, 1, 1) == "OG3"
        nitroso_o = _first_atom(_mol("CN=O"), 8)
        assert _classify_O_no_carbon(nitroso_o, 2, 0, 1, 1) == "Ont"
        assert _classify_O_no_carbon(nitroso_o, 1, 0, 1, 1) == "OG2"

    def test_classify_n_sp2_carbon_only_branches(self) -> None:
        for smiles, embed, args, expected in (
            ("CC(=O)N(C)C", False, (3, 0), "Nad3"),
            ("CN(C)c1ccccc1", False, (3, 0), "Nad3"),
            ("c1cc[nH]c1", True, (2, 1), "Nin"),
        ):
            assert (
                _classify_N_sp2(_first_atom(_mol(smiles, embed=embed), 7), *args)
                == expected
            )

    def test_classify_o_carbon_branches(self) -> None:
        ether = _mol("COC", embed=True)
        assert _classify_O(_first_atom(ether, 8), ether) == "Oet"
        assert _classify_O_sp2(_first_atom(Chem.MolFromSmiles("[O]"), 8), 0) == "OG2"
