"""Verify the standalone graph, seeded annealer and pose imposition together."""

import numpy as np
import pytest

from tests.data import DATA
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.pack._host import PreparedDunbrackSampler, impose_rotamers, pack_sparse


@pytest.mark.parametrize("prune", [False, True])
def test_host_assignments_and_fixed_background(host, prune):
    counts = np.array([[2, 2], [1, 1]], np.int32)
    indices = np.array(
        [
            [0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
            [0, 1, 2, 3, 4, 5, 0, 0, 1, 1],
            [0, 1, 2, 3, 4, 5, 2, 3, 2, 3],
        ],
        np.int32,
    )
    values = np.array([1, 3, 2, 7, -2, -5, 3, 3, -2, -2], np.float32)
    # The pair terms switch the first winner. Pose two has only fixed blocks.
    scores, selected = pack_sparse(
        host, counts, indices, values, seed=12, bump_check=prune
    )
    np.testing.assert_array_equal(scores, [3, -7])
    np.testing.assert_array_equal(selected, [[1, 2], [4, 5]])
    indices[2, -1] = 4
    with pytest.raises(ValueError, match="different poses"):
        pack_sparse(host, counts, indices, values, seed=12)


def test_host_imposition_and_seeded_replay(host):
    db = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", db, host)
    rot = PreparedDunbrackSampler(pose, db, host).build_rotamers(pose.coords)
    rows = np.arange(rot.n_rotamers_total, dtype=np.int32)
    indices = np.stack((rot.pose_for_rot, rows, rows))
    values = np.random.default_rng(42).standard_normal(len(rows), dtype=np.float32)
    args = (host, rot.n_rots_for_block, indices, values)
    scores, selected = pack_sparse(*args, seed=42)
    repeat, replay = pack_sparse(*args, seed=42)
    np.testing.assert_array_equal(scores, repeat)
    np.testing.assert_array_equal(selected, replay)
    np.testing.assert_allclose(scores, values[selected].sum(1), atol=1e-4)
    packed = impose_rotamers(pose, rot, selected)
    assert not np.shares_memory(packed.coords, pose.coords)
    for j, r in enumerate(selected[0]):
        assert rot.block_ind_for_rot[r] == j
        start = pose.block_coord_offset[0, j]
        src = rot.coord_offset_for_rot[r]
        n = pose.packed_block_types.n_atoms[pose.block_type_ind[0, j]]
        np.testing.assert_array_equal(
            packed.coords[0, start : start + n], rot.coords[src : src + n]
        )
