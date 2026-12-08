"""Declared phosphorane stereo survives conformer generation and H rebuilding."""

import json
from pathlib import Path

import biotite.structure as struc
import numpy as np
import pytest
import torch
from rdkit import Chem

from tmol import (
    atom_array_from_pose_stack,
    beta2016_score_function,
    pose_stack_from_atom_array,
)
from tmol.ligand import prepare_ligands
from tmol.ligand._rdkit_backend import _conformer
from tmol.tests.data import data_path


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
    data = json.loads(
        Path(data_path("phosphorus/phosphorane-0594f821.json")).read_text()
    )
    atoms = struc.AtomArray(len(data["atom_name"]))
    for field in ("atom_name", "element", "coord"):
        setattr(atoms, field, np.array(data[field]))
    atoms.chain_id[:] = "A"
    atoms.res_name[:] = "X_"
    atoms.res_id[:] = 1
    atoms.hetero[:] = True
    atoms.set_annotation("charge", np.array(data["charge"], dtype=np.int8))
    atoms.bonds = struc.BondList(len(atoms), np.array(data["bonds"], dtype=np.uint32))
    database, _ = prepare_ligands(atoms, seed=11)
    pose = pose_stack_from_atom_array(
        atoms, torch_device, param_db=database, no_optH=True, ligand_hydrogens=hydrogens
    )
    rebuilt = atom_array_from_pose_stack(pose)
    if isinstance(rebuilt, struc.AtomArrayStack):
        rebuilt = rebuilt[0]
    by_name = dict(zip(rebuilt.atom_name, rebuilt.coord))
    for atom in atoms[atoms.element != "H"]:
        np.testing.assert_array_equal(by_name[atom.atom_name], atom.coord)
    parent = np.flatnonzero(rebuilt.atom_name == "P1").item()
    neighbors, _ = rebuilt.bonds.get_bonds(parent)
    ph = neighbors[rebuilt.element[neighbors] == "H"]
    assert len(ph) == 1
    expected = atoms.coord[atoms.atom_name == "H7"][0] - by_name["P1"]
    actual = rebuilt.coord[ph[0]] - by_name["P1"]
    angle = np.degrees(
        np.arccos(
            np.clip(
                expected @ actual / np.linalg.norm(expected) / np.linalg.norm(actual),
                -1,
                1,
            )
        )
    )
    assert angle < 5
    assert np.linalg.norm(actual) == pytest.approx(1.42, abs=0.05)
    coords = pose.coords.detach().clone().requires_grad_()
    energy = beta2016_score_function(
        torch_device, param_db=database
    ).render_whole_pose_scoring_module(pose)(coords)
    energy.sum().backward()
    assert torch.isfinite(energy).all()
    assert torch.isfinite(coords.grad).all()
