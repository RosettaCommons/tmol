"""Sparse host energy parity, including geometry-dependent candidate selection."""

from dataclasses import replace

import attr
import numpy as np
import pytest

from tests.data import DATA
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.pack import _host_scoring
from tmol_core.pack._host import PreparedDunbrackSampler, pack_sparse
from tmol_core.pack._host_scoring import prepare_rotamer_score
from tmol_core.pack.task import PackerTask, SetPackerTask


def _coalesce(values, indices):
    unique, inverse = np.unique(indices.T, axis=0, return_inverse=True)
    return unique, np.bincount(inverse.reshape(-1), weights=values)


def _prepare(api, device, host, name):
    source = DATA / "pdb" / f"{name}.pdb"
    db = ParameterDatabase.get_default()
    pose = prepare_pose(source, db, host)
    mask = np.zeros_like(pose.block_type_ind, bool)
    mask[:, :3] = name == "1ubq"
    sampler = PreparedDunbrackSampler(pose, db, host, block_mask=mask)
    rot = sampler.build_rotamers(pose.coords)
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
    return db, pose, rot, front, expected_rot


@pytest.mark.parametrize(
    "name,rep", [("1ubq", None), ("1ubq", 0.11), ("1bna", None), ("6DMZ_A", None)]
)
def test_host_sparse_replay(backend, api, device, host, name, rep):
    if backend.requested_device != "cpu":
        pytest.skip("standalone sparse scoring uses CPU")
    db, pose, rot, front, expected_rot = _prepare(api, device, host, name)
    score = prepare_rotamer_score(pose, rot, db, host, fa_rep_weight=rep)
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


def test_host_streamed_energy_bound_and_seeded_parity(host, monkeypatch):
    db = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", db, host)
    mask = np.zeros_like(pose.block_type_ind, bool)
    mask[:, :3] = True
    sampler = PreparedDunbrackSampler(pose, db, host, block_mask=mask)
    r = sampler.build_rotamers(pose.coords)
    score = prepare_rotamer_score(pose, r, db, host, fa_rep_weight=0.11)
    assert not score.stream
    coords = r.coords.copy()
    coords[: r.coord_offset_for_rot[1], 0] += 25
    values, ids = score(coords)
    # Force multiple pages even within one block pair. Check live buffer sizes,
    # not allocator-dependent process RSS or the final interaction graph.
    limit = 512
    monkeypatch.setattr(_host_scoring, "_HOST_SCORE_WINDOW", limit)
    assert np.prod(np.sort(r.n_rots_for_block[0])[-2:]) > limit
    pages = score.pages(coords)
    for topology in (True, False):
        offset = 0
        for page, energy in pages(topology_only=topology):
            stop = offset + page.shape[1]
            assert page.nbytes <= 3 * 4 * limit
            np.testing.assert_array_equal(page, ids[:, offset:stop])
            if topology:
                assert energy is None
            else:
                assert energy.nbytes <= 4 * limit
                np.testing.assert_array_equal(energy, values[offset:stop])
            offset = stop
        assert offset == len(values) > limit
    expected = pack_sparse(host, r.n_rots_for_block, ids, values, seed=13)
    actual = pack_sparse(host, r.n_rots_for_block, pages=pages, seed=13)
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(a, b)

    packed = sampler.pack(pose.coords, seed=13)
    monkeypatch.setattr(_host_scoring, "complete_table_fits_window", lambda *_: False)
    streamed = sampler.pack(pose.coords, seed=13)
    np.testing.assert_array_equal(packed.coords, streamed.coords)
    np.testing.assert_array_equal(packed.block_type_ind, streamed.block_type_ind)


def test_host_stream_rejects_bad_pages(host):
    counts = np.array([[20, 20, 2]], np.int32)
    ids = np.array([[0], [0], [20]], np.int32)

    def run(pages):
        return pack_sparse(host, counts, pages=pages, seed=17)

    def broken(*, topology_only):
        if not topology_only:
            raise RuntimeError("error while scoring")
        yield ids, None

    with pytest.raises(RuntimeError, match="error while scoring"):
        run(broken)
    with pytest.raises(ValueError, match="invalid energy"):
        run(lambda **_: [(ids, np.array([np.nan], np.float32))])
    with pytest.raises(ValueError, match="index"):
        run(lambda **_: [(ids + 50, None)])
    with pytest.raises(ValueError):
        run(lambda **_: [(ids, np.ones(2, np.float32))])
    with pytest.raises(ValueError, match="cannot prune"):
        pack_sparse(host, counts, pages=broken, seed=17, bump_check=True)
    with pytest.raises(ValueError, match="changed entry count"):
        run(lambda topology_only: [(ids, None)] if topology_only else [])

    # Replayed support must be present in the allocated block and chunk tables.
    for right, message in [(40, "missing replay block"), (37, "missing replay chunk")]:

        def changed(*, topology_only):
            other = ids.copy()
            if not topology_only:
                other[2, 0] = right
            yield other, np.ones(1, np.float32)

        with pytest.raises(ValueError, match=message):
            run(changed)
