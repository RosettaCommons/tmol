"""Framework-independent rigid search, ranking and geometry."""

import numpy as np
import pytest

from tmol_core.dock import LigandAligner

LIGAND = np.array([[0, -1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
BOUNDS = [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]


def test_rigid_docking_batches_preserve_candidate_order_and_distances():
    batches = []

    def score(poses):
        batches.append(poses)
        return (poses**2).sum(axis=(1, 2))

    aligner = LigandAligner(n_candidates=37, diversity_pool_size=9, score_batch_size=8)
    result = aligner.dock(
        LIGAND,
        score,
        heavy_atom_indices=[0, 1],
        pocket_bounds=BOUNDS,
        n_placements=5,
        seed=17,
    )
    assert [len(batch) for batch in batches] == [8, 8, 8, 8, 5]
    coordinates = np.concatenate(batches)
    np.testing.assert_allclose(
        result.coordinates, coordinates[result.candidate_indices]
    )
    np.testing.assert_allclose(result.energies, score(result.coordinates))
    assert np.all(np.diff(result.energies) >= 0)
    assert result.energies[0] == score(coordinates).min()
    np.testing.assert_allclose(
        result.coordinates[:, :2].mean(axis=1), result.centroids, atol=1e-6
    )
    np.testing.assert_allclose(np.linalg.det(result.rotations), 1, atol=1e-6)
    np.testing.assert_allclose(
        np.linalg.norm(result.coordinates[:, 1] - result.coordinates[:, 0], axis=1),
        2,
        atol=1e-6,
    )


def test_stable_energy_ties_and_diversity_backfill():
    result = LigandAligner(n_candidates=7, score_batch_size=2, cluster_rmsd=20).dock(
        LIGAND,
        lambda x: np.zeros(len(x)),
        heavy_atom_indices=[0],
        pocket_bounds=BOUNDS,
        n_placements=3,
    )
    np.testing.assert_array_equal(result.candidate_indices, [0, 1, 2])

    reranked = result.rescore(lambda x: np.array([3.0, 1.0, 1.0]))
    np.testing.assert_array_equal(reranked.energies, [1.0, 1.0, 3.0])
    for field in ("coordinates", "rotations", "centroids", "candidate_indices"):
        expected = getattr(result, field)[[1, 2, 0]]
        np.testing.assert_array_equal(getattr(reranked, field), expected)
    with pytest.raises(ValueError, match="one energy"):
        result.rescore(lambda x: x.sum(axis=1))
    with pytest.raises(ValueError, match="nonfinite"):
        result.rescore(lambda x: np.full(len(x), np.nan))


@pytest.mark.parametrize("heavy", ([], [0, 0], [1.5], [3], [-1]))
def test_reject_invalid_heavy_atoms(heavy):
    with pytest.raises(ValueError, match="heavy_atom_indices"):
        LigandAligner().dock(
            LIGAND, np.sum, heavy_atom_indices=heavy, pocket_bounds=BOUNDS
        )
