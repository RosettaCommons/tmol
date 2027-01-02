"""Reproduce the standalone CPU sampler through both public frontends."""

import numpy as np
import pytest

from tests.data import DATA
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.pack._host import PreparedDunbrackSampler
from tmol_core.pack.task import PackerTask, SetPackerTask
from tmol_core.runtime import to_numpy


@pytest.mark.parametrize("masked", [False, True])
def test_host_sampling_matches_frontend(backend, api, device, host, masked):
    if backend.requested_device != "cpu":
        pytest.skip("standalone host sampling uses CPU")
    source = DATA / "pdb/1ubq.pdb"
    db = ParameterDatabase.get_default()
    pose = prepare_pose(source, db, host)
    mask = np.ones_like(pose.block_type_ind, bool)
    if masked:
        mask[:, ::2] = False
    plan = PreparedDunbrackSampler(pose, db, host, block_mask=mask if masked else None)
    front = api.pose_stack_from_file(source, device=device, optimize_hydrogens=False)
    sampler = api.pack.default_dunbrack_chi_sampler(device=device)
    task = PackerTask(front)
    task.restrict_to_repacking()
    task.add_conformer_sampler_by_block_mask(sampler, mask)
    concrete = SetPackerTask.from_packer_task(task)
    samples = []
    for delta in (0.0, 0.01, 0.0):
        x = pose.coords.copy()
        x[:, :, 0] += delta * np.sin(np.arange(x.shape[1]))
        live = front.replace(coords=backend.array(x))
        expected = sampler.sample_chi_for_poses(live, concrete)
        actual = plan.sample(x)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, to_numpy(b), strict=True)
        assert actual.counts.sum() == len(actual.chi) > 0
        assert mask[
            plan.rows.cons_bt_pose[actual.owners],
            plan.rows.cons_bt_block[actual.owners],
        ].all()
        samples.append(actual.chi)
    assert not np.array_equal(samples[0], samples[1])
    np.testing.assert_array_equal(samples[0], samples[2])


def test_host_sampling_empty_and_invalid(host):
    db = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", db, host)
    with pytest.raises(ValueError, match="block_mask"):
        PreparedDunbrackSampler(pose, db, host, block_mask=pose.block_type_ind)
    mask = np.zeros_like(pose.block_type_ind, bool)
    plan = PreparedDunbrackSampler(pose, db, host, block_mask=mask)
    with pytest.raises(ValueError, match="shape and dtype"):
        plan.sample(pose.coords[:, 1:])
    with pytest.raises(ValueError, match="shape and dtype"):
        plan.sample(pose.coords.astype(np.float64))
    with pytest.raises(ValueError, match="finite coordinates"):
        plan.sample(np.full_like(pose.coords, np.nan))
    result = plan.sample(pose.coords)
    assert not result.counts.any()
    assert len(result.owners) == len(result.chi) == len(result.defining_atoms) == 0
