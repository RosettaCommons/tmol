"""Concurrent ligand generations must not share mutable state."""

from concurrent.futures import ThreadPoolExecutor

from tmol.ligand import _rdkit_backend as backend

SMILES = ("CC(=O)C", "CCC=O", "Oc1ccccc1", "[NH3+]CC(=O)[O-]", "OB(O)c1ccccc1")


def _generate(smiles):
    return backend.smiles_to_charged_mol2(smiles, seed=3)


def test_concurrent_generation_matches_serial():
    backend._seeded_coordinates.cache_clear()
    serial = [_generate(s) for s in SMILES]
    backend._seeded_coordinates.cache_clear()
    with ThreadPoolExecutor(max_workers=len(SMILES)) as executor:
        threaded = list(executor.map(_generate, SMILES))
    assert threaded == serial
