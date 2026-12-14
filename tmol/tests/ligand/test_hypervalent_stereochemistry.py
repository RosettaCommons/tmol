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
        atoms,
        device=torch_device,
        param_db=database,
        optimize_hydrogens=False,
        ligand_hydrogens=hydrogens,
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


@pytest.mark.parametrize("missing", range(5))
@pytest.mark.parametrize("reverse", [False, True])
def test_missing_phosphorane_h_uses_observed_shell(missing, reverse):
    import biotite.structure as struc
    from tmol_core.io.protonation_input import _phosphorane_hydrogen_positions

    shell = np.array(
        [
            [0, 0, 1],
            [1, 0, 0],
            [-0.5, np.sqrt(3) / 2, 0],
            [-0.5, -np.sqrt(3) / 2, 0],
            [0, 0, -1],
        ]
    )
    rotation = np.linalg.qr(np.random.default_rng(31).normal(size=(3, 3)))[0]
    observed = np.delete(shell, missing, axis=0) @ rotation
    if reverse:
        observed = observed[::-1]
    state = struc.AtomArray(5)
    state.element = np.array(["P", "C", "C", "C", "C"])
    origin = np.array([2.5, -1.0, 7.3])
    state.coord = np.vstack([origin, origin + observed * np.arange(1, 5)[:, None]])
    state.bonds = struc.BondList(5, np.array([[0, i, 1] for i in range(1, 5)]))
    state.set_annotation("nhyd", np.array([1, 0, 0, 0, 0]))
    state.set_annotation("skip_hydrogen_placement", np.zeros(5, dtype=bool))
    before = state.copy()
    parents, coords = _phosphorane_hydrogen_positions(state)
    np.testing.assert_array_equal(parents, [0])
    np.testing.assert_allclose(
        coords[0], origin + 1.42 * shell[missing] @ rotation, atol=1e-6
    )
    assert state == before
    state.nhyd[0] = 0
    assert len(_phosphorane_hydrogen_positions(state)[0]) == 0
    state.nhyd[0] = 1
    state.coord[1:] = origin + np.array(
        [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
    )
    with pytest.raises(ValueError, match="trigonal-bipyramidal"):
        _phosphorane_hydrogen_positions(state)


@pytest.mark.parametrize("distorted", [False, True])
def test_public_atomworks_missing_phosphorane_h_builds_and_scores(
    torch_device, distorted
):
    from tmol_core.io.protonation_input import _with_atomworks_hydrogens

    reference = atom_array_from_file(
        data_path("phosphorus/phosphorane-0594f821.cif.zst")
    )
    heavy = reference[reference.element != "H"]
    heavy._custom_ccd_registry = reference._custom_ccd_registry
    if distorted:
        # Distort the observed shell well beyond the former 15-degree gate.
        heavy.coord = heavy.coord @ np.array([[1, 1.5, 0], [0, 1, 0], [0, 0, 1]])
    rebuilt = _with_atomworks_hydrogens(heavy)
    np.testing.assert_array_equal(rebuilt.coord[rebuilt.element != "H"], heavy.coord)
    np.testing.assert_array_equal(rebuilt.charge[rebuilt.element != "H"], heavy.charge)
    parent = np.flatnonzero(rebuilt.element == "P").item()
    neighbors, _ = rebuilt.bonds.get_bonds(parent)
    hydrogen = neighbors[rebuilt.element[neighbors] == "H"].item()
    original_parent = np.flatnonzero(reference.element == "P").item()
    original_neighbors, _ = reference.bonds.get_bonds(original_parent)
    original_h = original_neighbors[reference.element[original_neighbors] == "H"].item()
    expected = reference.coord[original_h] - reference.coord[original_parent]
    actual = rebuilt.coord[hydrogen] - rebuilt.coord[parent]
    if distorted:
        observed = rebuilt.coord[neighbors] - rebuilt.coord[parent]
        units = observed / np.linalg.norm(observed, axis=1, keepdims=True)
        angles = np.degrees(np.arccos(np.clip(units @ units.T, -1, 1)))
        deviation = np.sort(angles[np.triu_indices(5, 1)]) - np.array(
            [90] * 6 + [120] * 3 + [180]
        )
        assert np.max(np.abs(deviation)) > 15
    else:
        assert expected @ actual / np.linalg.norm(expected) / np.linalg.norm(
            actual
        ) > np.cos(np.deg2rad(5))
    assert np.linalg.norm(actual) == pytest.approx(1.42, abs=1e-5)
    pose, context = pose_stack_from_atom_array(
        heavy,
        device=torch_device,
        prepare_ligands=True,
        return_context=True,
        optimize_hydrogens=False,
        ligand_seed=11,
    )
    _score_and_minimize_ligand(pose, context.parameter_database)
