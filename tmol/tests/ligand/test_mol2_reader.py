"""The mol2 reader: skeleton parsing and kekulization with charge placement."""

import logging

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from tmol.ligand import ligand_smiles_from_atom_array
from tmol.ligand._detect import (
    _nonstandard_residue_info_from_mol2_block,
    nonstandard_residue_info_from_smiles_via_mol2,
)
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


def test_a_net_charge_two_charge_changes_away_is_reached():
    """Pyrazine with H on both ring nitrogens reads neutral first; +2 needs both N+."""
    mol = _read(_mol2("c1c[nH+]cc[nH+]1"), 2)
    assert _canonical(mol) == Chem.CanonSmiles("c1c[nH+]cc[nH+]1")


def test_an_unreachable_net_charge_warns_and_places_the_fewest_charges(caplog):
    with caplog.at_level(logging.WARNING, logger="tmol.ligand._mol2_reader"):
        mol = _read(_mol2("c1ccccc1"), 2)
    assert "declared net charge" in caplog.text
    assert Chem.GetFormalCharge(mol) == 0


def test_without_a_net_charge_an_aromatic_charge_is_not_guessed():
    with pytest.raises(ValueError, match="need charges"):
        _read(_mol2("c1c[nH+]c[nH]1"), None)


HEAVY_ATOM_ONLY = [
    "c1ccccc1",
    "c1ccncc1",
    "c1cc[nH]c1",
    "c1ccc2[nH]ccc2c1",
    "c1c[nH]cn1",
    "c1ccoc1",
    "Cc1ccc(O)cc1",
    "O=C(O)c1ccccc1",
    "c1ccc2ccccc2c1",
]


@pytest.mark.parametrize("smiles", HEAVY_ATOM_ONLY)
def test_a_mol2_without_hydrogens_reads_as_the_neutral_molecule(smiles):
    """Aromatic atoms take the hydrogens a heavy-atom-only file leaves out."""
    mol = Chem.RemoveHs(_smiles_to_mol(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    block = _write_mol2(mol, [0.0] * mol.GetNumAtoms(), "NO_CHARGES")
    info = _nonstandard_residue_info_from_mol2_block(block)
    assert Chem.CanonSmiles(ligand_smiles_from_atom_array(info.atom_array)) == (
        Chem.CanonSmiles(smiles)
    )


@pytest.mark.parametrize("smiles", ["C[S+](C)C", "CO[P+](O)(O)O"])
def test_an_atom_with_extra_bonds_is_a_cation_not_given_a_hydrogen(smiles):
    assert _canonical(_read(_mol2(smiles), None)) == _canonical(
        Chem.MolFromSmiles(smiles)
    )


def test_a_metal_whole_number_partial_charge_is_its_formal_charge():
    """The ligand carries the charge that balances the metal's."""
    mol = Chem.RWMol(Chem.AddHs(Chem.MolFromSmiles("CO.CO.CO.[Fe]")))
    hydroxyl_h = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetAtomicNum() == 8
    ]
    for i in sorted(hydroxyl_h, reverse=True):
        mol.RemoveAtom(i)
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
    charges = [
        (
            {8: -1.0, 26: 3.0}[a.GetAtomicNum()]
            if a.GetAtomicNum() in {8: -1.0, 26: 3.0}
            else 0.0
        )
        for a in mol.GetAtoms()
    ]
    info = _nonstandard_residue_info_from_mol2_block(
        _write_mol2(mol, charges, "USER_CHARGES")
    )
    array = info.atom_array
    charged = sorted((str(e), int(q)) for e, q in zip(array.element, array.charge) if q)
    assert charged == [("Fe", 3), ("O", -1), ("O", -1), ("O", -1)]


def _handwritten_mol2(atoms, bonds, charges="USER_CHARGES") -> str:
    """Mol2 text from (name, type, partial charge) atoms and (i, j, order) bonds."""
    lines = ["@<TRIPOS>MOLECULE", "LIG", f"{len(atoms)} {len(bonds)} 1", "SMALL"]
    lines += [charges, "", "@<TRIPOS>ATOM"]
    lines += [
        f"{i} {name} {i:.1f} 0.0 0.0 {atom_type} 1 LIG {q:.4f}"
        for i, (name, atom_type, q) in enumerate(atoms, 1)
    ]
    lines += ["@<TRIPOS>BOND"]
    lines += [f"{k} {i} {j} {order}" for k, (i, j, order) in enumerate(bonds, 1)]
    return "\n".join(lines) + "\n"


def test_a_proton_drawn_on_a_sulfinate_sulfur_is_dropped():
    """PDBbind 3OPR's S.o2 carries an H; without it the group is the sulfinate."""
    atoms = [("C1", "C.3", 0.0), ("S1", "S.o2", 0.0)]
    atoms += [("O1", "O.co2", -0.5), ("O2", "O.co2", -0.5)]
    atoms += [("HS", "H", 0.0), ("H1", "H", 0.0), ("H2", "H", 0.0), ("H3", "H", 0.0)]
    bonds = [(1, 2, "1"), (2, 3, "ar"), (2, 4, "ar"), (2, 5, "1")]
    bonds += [(1, 6, "1"), (1, 7, "1"), (1, 8, "1")]
    info = _nonstandard_residue_info_from_mol2_block(_handwritten_mol2(atoms, bonds))
    assert "HS" not in info.atom_names
    assert Chem.CanonSmiles(ligand_smiles_from_atom_array(info.atom_array)) == (
        Chem.CanonSmiles("CS(=O)[O-]")
    )


def test_a_carboxylate_carbon_with_another_double_bond_is_rejected():
    """PDBbind 1TYR shifts its chain's double bonds onto the carboxylate carbon."""
    atoms = [("C1", "C.2", 0.0), ("C2", "C.2", 0.0)]
    atoms += [("O1", "O.co2", -0.5), ("O2", "O.co2", -0.5)]
    atoms += [("H1", "H", 0.0), ("H2", "H", 0.0)]
    bonds = [(1, 2, "2"), (2, 3, "ar"), (2, 4, "ar"), (1, 5, "1"), (1, 6, "1")]
    with pytest.raises(ValueError, match="no double bond to oxygen"):
        _nonstandard_residue_info_from_mol2_block(_handwritten_mol2(atoms, bonds))


def _methylamine(n_hydrogens_on_n: int, charges: str, total: float) -> str:
    atoms = [("C1", "C.3", 0.0), ("N1", "N.4", total)]
    atoms += [(f"H{i}", "H", 0.0) for i in range(3 + n_hydrogens_on_n)]
    bonds = [(1, 2, "1"), (1, 3, "1"), (1, 4, "1"), (1, 5, "1")]
    bonds += [(2, 6 + i, "1") for i in range(n_hydrogens_on_n)]
    return _handwritten_mol2(atoms, bonds, charges)


def _completed_smiles(block: str) -> str:
    info = _nonstandard_residue_info_from_mol2_block(block)
    return Chem.CanonSmiles(ligand_smiles_from_atom_array(info.atom_array))


def test_an_n4_without_its_hydrogens_is_the_ammonium():
    block = _methylamine(0, "NO_CHARGES", 0.0)
    charges = _nonstandard_residue_info_from_mol2_block(block).atom_array.charge
    assert list(charges[:2]) == [0, 1]


def test_a_trusted_total_overrules_a_mistyped_n4():
    assert _completed_smiles(_methylamine(2, "USER_CHARGES", 0.0)) == "CN"


def test_a_declared_charge_allows_the_hydrogens_it_needs():
    """S+ takes five bonds, so the H of C[SH+](C)=O is not misplaced."""
    info = _nonstandard_residue_info_from_mol2_block(_mol2("C[SH+](C)=O"))
    assert len(info.atom_array) == 11
    assert info.atom_array.charge.tolist().count(1) == 1


def test_a_generated_mol2_keeps_every_generated_atom():
    info = nonstandard_residue_info_from_smiles_via_mol2(
        "C[SH+](C)=O", protonate=False, seed=0
    )
    assert len(info.atom_array) == 11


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
