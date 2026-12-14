"""Concurrent ligand generations must not share mutable state."""

from concurrent.futures import ThreadPoolExecutor

from tmol.ligand._rdkit_backend import smiles_to_charged_mol2
from tmol_core.ligand._rdkit_backend import _seeded_coordinates

SMILES = ("CC(=O)C", "CCC=O", "Oc1ccccc1", "[NH3+]CC(=O)[O-]", "OB(O)c1ccccc1")


def _generate(smiles):
    return smiles_to_charged_mol2(smiles, seed=3)


def test_concurrent_generation_matches_serial():
    _seeded_coordinates.cache_clear()
    serial = [_generate(s) for s in SMILES]
    _seeded_coordinates.cache_clear()
    with ThreadPoolExecutor(max_workers=len(SMILES)) as executor:
        threaded = list(executor.map(_generate, SMILES))
    assert threaded == serial
