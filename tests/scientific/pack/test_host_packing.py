"""Verify the standalone graph, seeded annealer and pose imposition together."""

import numpy as np
import pytest

from tests.data import DATA
from tmol_core._host_relax import fast_relax
from tmol_core._native import CpuPlan
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.pack._host import PreparedDunbrackSampler, impose_rotamers, pack_sparse
from tmol_core.pack.task import PackerTask
from tmol_core.runtime import to_numpy
from tmol_core.scoring._host import prepare_score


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


@pytest.mark.parametrize("include_current", [False, True])
def test_seeded_live_repacking(host, backend, api, device, include_current):
    if backend.requested_device != "cpu":
        pytest.skip("standalone live packing uses CPU")
    db = ParameterDatabase.get_default()
    path = DATA / "pdb/1ubq.pdb"
    pose = prepare_pose(path, db, host)
    front = api.pose_stack_from_file(path, device=device, optimize_hydrogens=False)
    task = PackerTask(front)
    task.restrict_to_repacking()
    task.add_conformer_sampler(api.pack.default_dunbrack_chi_sampler(device=device))
    if include_current:
        task.add_conformer_sampler(api.pack.IncludeCurrentSampler())
    score = api.beta2016_score_function(device=device, offload=False)
    expected = api.pack_rotamers(front, score, task, seed=12)
    actual = PreparedDunbrackSampler(pose, db, host).pack(
        pose.coords, seed=12, include_current=include_current, offload=False
    )
    np.testing.assert_array_equal(
        actual.block_type_ind, to_numpy(expected.block_type_ind)
    )
    np.testing.assert_array_equal(actual.coords, to_numpy(expected.coords))


@pytest.mark.parametrize("repeats", [-1, True, 1.5])
def test_host_relax_validates_repeats_before_preparation(repeats):
    with pytest.raises(ValueError, match="num_repeats"):
        fast_relax(None, None, None, seed=12, num_repeats=repeats, max_iter=5)


def test_cartesian_host_relax_rebuilds_after_repacking(host):
    db = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", db, host)
    saved = pose.coords.copy()
    with CpuPlan(host, prepare_score(pose, db, host, offload=False)) as score:
        start = score(pose.coords)
    # The first soft repulsion stage permits a change in histidine tautomer.
    result = fast_relax(
        pose,
        db,
        host,
        seed=12,
        num_repeats=1,
        schedule=[0.04, 1.0],
        max_iter=5,
        offload=False,
    )
    with CpuPlan(host, prepare_score(result, db, host, offload=False)) as score:
        assert score(result.coords).item() < start.item()
    np.testing.assert_array_equal(saved, pose.coords)
    assert not np.shares_memory(result.coords, pose.coords)
