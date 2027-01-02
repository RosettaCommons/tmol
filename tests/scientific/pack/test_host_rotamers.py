"""Verify standalone Cartesian repacking against both CPU frontends."""

from dataclasses import replace

import numpy as np
import pytest

from tests.data import DATA
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.pack._host import PreparedDunbrackSampler
from tmol_core.pack.rotamer_set import _ROTAMER_LEAVES
from tmol_core.pack.task import PackerTask, SetPackerTask
from tmol_core.runtime import to_numpy


@pytest.mark.parametrize("selection", ("full", "alternating", "none"))
def test_host_rotamers_match_frontend(backend, api, device, host, selection):
    if backend.requested_device != "cpu":
        pytest.skip("standalone Cartesian packing uses CPU")
    source = DATA / "pdb/1ubq.pdb"
    db = ParameterDatabase.get_default()
    pose = prepare_pose(source, db, host)
    mask = np.full(pose.block_type_ind.shape, selection != "none")
    if selection == "alternating":
        mask[:, ::2] = False
    plan = PreparedDunbrackSampler(pose, db, host, block_mask=mask)
    front = api.pose_stack_from_file(source, device=device, optimize_hydrogens=False)
    task = PackerTask(front)
    task.restrict_to_repacking()
    task.add_conformer_sampler_by_block_mask(
        api.pack.default_dunbrack_chi_sampler(device=device), mask
    )
    concrete = SetPackerTask.from_packer_task(task)
    results = []
    for delta in (0.0, 0.00001, 0.01, 0.0):
        x = pose.coords.copy()
        x[:, :, 0] += delta * np.sin(np.arange(x.shape[1]))
        actual = plan.build_rotamers(x)
        live = front.replace(coords=backend.array(x))
        _, expected = api.pack.build_rotamers(
            live, concrete, front.packed_block_types.chem_db
        )
        for field in _ROTAMER_LEAVES:
            np.testing.assert_array_equal(
                getattr(actual, field),
                to_numpy(getattr(expected, field)),
                err_msg=field,
            )
        assert actual.max_n_rots_per_pose == expected.max_n_rots_per_pose
        assert np.isfinite(actual.coords).all()
        if selection == "none":
            np.testing.assert_array_equal(actual.coords, x.reshape(-1, 3))
        results.append(actual.coords)
    assert not np.array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[-1])


def test_host_rotamers_replay_and_export(host):
    db = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", db, host)
    plan = PreparedDunbrackSampler(pose, db, host)
    first = plan.build_rotamers(pose.coords)
    assert first.device == "cpu"
    atoms = first.to_atom_array(pose.packed_block_types)
    np.testing.assert_array_equal(atoms.coord, first.coords)
    first.coord_offset_for_rot[:] = -1
    replay = plan.build_rotamers(pose.coords)
    assert replay.coord_offset_for_rot[0] == 0
    np.testing.assert_array_equal(first.coords, replay.coords)


def test_host_rotamers_batch_offsets(host):
    db = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", db, host)
    xyz = np.repeat(pose.coords, 2, axis=0)
    xyz[1, :, 0] += 0.01 * np.sin(np.arange(xyz.shape[1]))
    topology = ("block_coord_offset", "block_type_ind", "inter_residue_connections")
    batch = replace(
        pose,
        coords=xyz,
        **{k: np.repeat(getattr(pose, k), 2, axis=0) for k in topology},
    )
    merged = PreparedDunbrackSampler(batch, db, host).build_rotamers(xyz)
    single = PreparedDunbrackSampler(pose, db, host)
    a, b = (single.build_rotamers(row[None]) for row in xyz)
    np.testing.assert_array_equal(merged.coords, np.concatenate((a.coords, b.coords)))
    np.testing.assert_array_equal(merged.rot_offset_for_pose, [0, a.n_rotamers_total])
    np.testing.assert_array_equal(
        merged.pose_ind_for_atom, np.repeat([0, 1], [len(a.coords), len(b.coords)])
    )
