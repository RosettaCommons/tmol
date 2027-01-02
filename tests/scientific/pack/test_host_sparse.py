"""Sparse host energy parity, including geometry-dependent candidate selection."""

from dataclasses import replace

import attr
import numpy as np
import pytest

from tests.data import DATA
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.pack._host import PreparedDunbrackSampler
from tmol_core.pack._host_scoring import prepare_rotamer_score
from tmol_core.pack.task import PackerTask, SetPackerTask


def _coalesce(values, indices):
    unique, inverse = np.unique(indices.T, axis=0, return_inverse=True)
    return unique, np.bincount(inverse.reshape(-1), weights=values)


@pytest.mark.parametrize(
    "name,rep", [("1ubq", None), ("1ubq", 0.11), ("1bna", None), ("6DMZ_A", None)]
)
def test_host_sparse_replay(backend, api, device, host, name, rep):
    if backend.requested_device != "cpu":
        pytest.skip("standalone sparse scoring uses CPU")
    source = DATA / "pdb" / f"{name}.pdb"
    db = ParameterDatabase.get_default()
    pose = prepare_pose(source, db, host)
    mask = np.zeros_like(pose.block_type_ind, bool)
    mask[:, :3] = name == "1ubq"
    sampler = PreparedDunbrackSampler(pose, db, host, block_mask=mask)
    rot = sampler.build_rotamers(pose.coords)
    score = prepare_rotamer_score(pose, rot, db, host, fa_rep_weight=rep)
    front = api.pose_stack_from_file(source, device=device, optimize_hydrogens=False)
    task = PackerTask(front)
    task.restrict_to_repacking()
    task.add_conformer_sampler_by_block_mask(
        api.pack.default_dunbrack_chi_sampler(device=device), mask
    )
    concrete = SetPackerTask.from_packer_task(task)
    front, expected_rot = api.pack.build_rotamers(
        front, concrete, front.packed_block_types.chem_db
    )
    sf = api.beta2016_score_function(device=device)
    if rep is not None:
        sf.set_weight(api.ScoreType.fa_ljrep, rep)
    expected = sf.render_rotamer_scoring_module(front, expected_rot)
    results = []
    for delta in (0, 25, 0):
        x = rot.coords.copy()
        x[: rot.coord_offset_for_rot[1], 0] += delta
        values, ids = score(x)
        ev, ei = backend.sparse_scores(expected, backend.array(x))
        assert ids.dtype == np.int32 and values.dtype == np.float32
        assert np.isfinite(values).all()
        if backend.framework == "jax":
            np.testing.assert_array_equal(ids, ei)
            np.testing.assert_array_equal(values, ev)
        else:
            # Torch coalesces entries with matching pose and rotamer IDs.
            rows, totals = _coalesce(values, ids)
            e_rows, e_totals = _coalesce(ev, ei)
            np.testing.assert_array_equal(rows, e_rows)
            np.testing.assert_allclose(totals, e_totals, atol=1e-4, rtol=2e-5)
        results.append((values, ids))
    assert not np.array_equal(results[0][1], results[1][1])
    for a, b in zip(results[0], results[-1], strict=True):
        np.testing.assert_array_equal(a, b)


def test_host_sparse_validates_layout(host):
    db = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", db, host)
    rot = PreparedDunbrackSampler(pose, db, host).build_rotamers(pose.coords)
    with pytest.raises(ValueError, match="fa_rep_weight"):
        prepare_rotamer_score(pose, rot, db, host, fa_rep_weight=np.nan)
    invalid = attr.evolve(rot, coord_offset_for_rot=rot.coord_offset_for_rot + 1)
    with pytest.raises(ValueError, match="indices"):
        prepare_rotamer_score(pose, invalid, db, host)
    score = prepare_rotamer_score(pose, rot, db, host)
    for invalid in (
        rot.coords[:-1],
        rot.coords.astype(np.float64),
        np.full_like(rot.coords, np.nan),
    ):
        with pytest.raises(ValueError, match="finite"):
            score(invalid)


def test_host_sparse_global_indices(host):
    db = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", db, host)
    batch = replace(
        pose,
        **{
            name: np.repeat(getattr(pose, name), 2, axis=0)
            for name in (
                "coords",
                "block_coord_offset",
                "block_type_ind",
                "inter_residue_connections",
            )
        },
    )
    mask = np.zeros_like(batch.block_type_ind, bool)
    mask[:, :3] = True
    r = PreparedDunbrackSampler(batch, db, host, block_mask=mask).build_rotamers(
        batch.coords
    )
    values, ids = prepare_rotamer_score(batch, r, db, host)(r.coords)
    for endpoints in ids[1:]:
        np.testing.assert_array_equal(r.pose_for_rot[endpoints], ids[0])
    np.testing.assert_array_equal(values[ids[0] == 0], values[ids[0] == 1])
