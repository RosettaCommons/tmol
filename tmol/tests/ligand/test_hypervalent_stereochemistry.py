"""Declared phosphorane stereo survives conformer generation and H rebuilding."""

import numpy as np
import pytest
from rdkit import Chem

from tmol import atom_array_from_file, pose_stack_from_atom_array
from tmol.ligand import prepare_ligands
from tmol.ligand._rdkit_backend import _conformer
from tmol.tests.data import data_path
from tmol.tests.ligand.test_ligand_entry_paths import _score_and_minimize_ligand


@pytest.mark.parametrize("permutation", range(1, 21))
@pytest.mark.parametrize("reordered", [False, True])
def test_declared_tb_stereo_survives_conformer_generation(permutation, reordered):
    smiles = f"F[P@TB{permutation}](Cl)(Br)(I)C"
    if reordered:
        mol = Chem.MolFromSmiles(smiles)
        smiles = Chem.MolToSmiles(mol, canonical=False, rootedAtAtom=5)
    mol = _conformer(smiles, seed=11)
    phosphorus = next(a for a in mol.GetAtoms() if a.GetAtomicNum() == 15)
    expected = phosphorus.GetIntProp("_chiralPermutation")
    Chem.AssignAtomChiralTagsFromStructure(mol, replaceExistingTags=True)
    assert phosphorus.GetChiralTag() == Chem.ChiralType.CHI_TRIGONALBIPYRAMIDAL
    assert phosphorus.GetIntProp("_chiralPermutation") == expected
    xyz = mol.GetConformer().GetPositions()
    vectors = (
        xyz[[n.GetIdx() for n in phosphorus.GetNeighbors()]] - xyz[phosphorus.GetIdx()]
    )
    units = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip(units @ units.T, -1, 1)))
    np.testing.assert_allclose(
        np.sort(angles[np.triu_indices(5, 1)]), [90] * 6 + [120] * 3 + [180], atol=5
    )


@pytest.mark.parametrize("hydrogens", ["names", "input"])
def test_phosphorane_pose_preserves_heavy_atoms_and_p_h_direction(
    hydrogens, torch_device
):
    atoms = atom_array_from_file(data_path("phosphorus/phosphorane-0594f821.cif.zst"))
    database, _ = prepare_ligands(atoms, seed=11)
    pose = pose_stack_from_atom_array(
        atoms, torch_device, param_db=database, no_optH=True, ligand_hydrogens=hydrogens
    )
    bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
    rebuilt = (
        pose.coords[0, [bt.atom_to_idx[name] for name in atoms.atom_name]].cpu().numpy()
    )
    heavy = atoms.element != "H"
    np.testing.assert_array_equal(rebuilt[heavy], atoms.coord[heavy])
    parent = np.flatnonzero(atoms.element == "P").item()
    neighbors, _ = atoms.bonds.get_bonds(parent)
    hydrogen = neighbors[atoms.element[neighbors] == "H"].item()
    expected = atoms.coord[hydrogen] - atoms.coord[parent]
    actual = rebuilt[hydrogen] - rebuilt[parent]
    cosine = expected @ actual / np.linalg.norm(expected) / np.linalg.norm(actual)
    assert cosine > np.cos(np.deg2rad(5))
    assert np.linalg.norm(actual) == pytest.approx(1.42, abs=0.05)
    _score_and_minimize_ligand(pose, database)
