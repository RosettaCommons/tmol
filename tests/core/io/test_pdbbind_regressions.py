"""PDBbind file parsing, component identity and charge preservation."""

import numpy as np
import pytest

from tests.data import data_path, unpack_pdbbind
from tmol_core.io import atom_array_from_file, file_from_atom_array
from tmol_core.ligand import ligand_smiles_from_atom_array


def test_ring_delocalized_cations_localize(tmp_path):
    """Tripos ``ar`` bonds of a C.cat inside a ring give one double bond and a cation."""
    for name, net in (
        ("cyclic_acylguanidinium_3ge7.mol2.zst", 2),
        ("iminohydantoin_4djv.mol2.zst", 1),
    ):
        ligand = atom_array_from_file(unpack_pdbbind(tmp_path, name))
        assert int(ligand.charge.sum()) == net
        assert set(ligand.element[ligand.charge != 0]) == {"N"}


def test_sdf_ligand_reads_like_its_mol2(tmp_path):
    """An SDF ligand has its MOL2's chemistry: the charge the SDF writes on the
    C.cat carbon sits on a nitrogen, and its stray aromatic bond is single."""
    mol2, sdf = (
        atom_array_from_file(
            unpack_pdbbind(tmp_path, f"cyclic_acylguanidinium_3ge7.{ext}.zst")
        )
        for ext in ("mol2", "sdf")
    )
    assert list(sdf.element) == list(mol2.element)
    assert int(sdf.charge.sum()) == int(mol2.charge.sum()) == 2
    assert set(sdf.element[sdf.charge != 0]) == {"N"}


def test_a_carboxyl_written_with_single_bonds_reads_as_a_carboxylate(tmp_path):
    """2XEJ's PrepWizard MOL2 types its ligand's C-terminal carbon C.3 with single
    bonds to O and OXT; the planar group is a carboxylate, not a geminal diol."""
    from rdkit import Chem

    ligand = atom_array_from_file(
        unpack_pdbbind(tmp_path, "single_bonded_carboxyl_2xej.mol2.zst")
    )
    carbon = int(list(ligand.atom_name).index("C")) + 1
    mol = Chem.MolFromSmiles(ligand_smiles_from_atom_array(ligand, with_atom_map=True))
    (atom,) = [a for a in mol.GetAtoms() if a.GetAtomMapNum() == carbon]
    assert sorted(b.GetBondTypeAsDouble() for b in atom.GetBonds()) == [1, 1, 2]


def test_repeated_pdb_atom_names_take_the_mol2_names(tmp_path):
    """PDBbind writes 10gs' glutathione conjugate as one MOL residue whose atom
    names repeat; they read as the MOL2 reader names them, so its parameters fit."""
    pdb = atom_array_from_file(
        data_path("pdbbind_regressions", "repeated_names_ligand_10gs.pdb.zst")
    )
    mol2 = atom_array_from_file(
        unpack_pdbbind(tmp_path, "repeated_names_ligand_10gs.mol2.zst")
    )
    assert list(pdb.atom_name) == list(mol2.atom_name)


@pytest.mark.parametrize(
    "name, ligand, atoms, bonds",
    [
        ("own_ligand_mol_3udh.pdb.zst", "MOL", 27, 29),
        ("own_ligand_dgx_1igj.pdb.zst", "DGX", 81, 86),
        ("hydrogens_named_apart_hux_1e66.pdb.zst", "HUX", 40, 43),
        ("ligand_named_pro_3uri.pdb.zst", "L_1", 130, 133),
        ("hivrt_lg1.bond_table_only.cif", "LG1", 44, 45),
    ],
)
def test_a_ligand_named_by_another_component_has_only_its_own_atoms_and_bonds(
    tmp_path, name, ligand, atoms, bonds
):
    """A ligand whose file contradicts the CCD entry of its name gains no atom or bond
    from it: 3UDH MOL, 1IGJ DGX, 1E66 HUX (hydrogens named apart), 3URI PRO (renamed,
    beside prolines) and a CIF bonding LG1 in chem_comp_bond alone."""
    if name.endswith(".cif"):
        path = data_path("ligand_cif_fixtures", name)
    else:
        path = unpack_pdbbind(tmp_path, name)
    array = atom_array_from_file(path)
    mine = array.res_name == ligand
    pairs = array.bonds.as_array()
    assert mine.sum() == atoms and np.isfinite(array.coord[mine]).all()
    assert (mine[pairs[:, 0]] & mine[pairs[:, 1]]).sum() == bonds


def test_a_free_amino_acid_beside_its_chain_keeps_its_name(tmp_path):
    """3B3S's ligand is leucine, its hydrogens named apart from the CCD's: it stays LEU."""
    array = atom_array_from_file(unpack_pdbbind(tmp_path, "free_leucine_3b3s.pdb.zst"))
    assert set(array.res_name) == {"LEU"}


def test_a_mol2_ligand_is_a_non_polymer_whatever_its_name(tmp_path):
    """3URI's ligand, named PRO, reads and writes back as a non-polymer, not as the
    peptide-linking amino acid of that CCD entry."""
    ligand = atom_array_from_file(
        unpack_pdbbind(tmp_path, "ligand_named_pro_3uri.mol2.zst"), res_name="PRO"
    )
    back = atom_array_from_file(
        file_from_atom_array(ligand, path=tmp_path / "l.cif", file_format="cif")
    )
    assert set(ligand.chem_comp_type) == set(back.chem_comp_type) == {"NON-POLYMER"}
