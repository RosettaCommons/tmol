"""Fixed-topology scoring contracts for both frontends."""

from contextlib import contextmanager
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
import zstandard

from tests.data import DATA
from tmol_core.scoring.channels import NATIVE_SCORES, TERM_CHANNELS
from tmol_core.scoring.tensor_energy import encode_tensor_record
from .execution import Execution, assert_fd
from .molecules import DISULFIDE_CASES, DOMAIN_CASES, METAL_CASES
from .pose import pdb_fragment

_DEFAULT = object()


@pytest.fixture(autouse=True)
def tensor_backend(backend):
    if backend and backend.requested_device == "mps":
        pytest.skip("Tensor energy plans support CPU and CUDA")


@pytest.fixture
def pose(ubiquitin):
    return ubiquitin(10)


def _raises(exc, msg, fn, *a, **kw):
    with pytest.raises(exc, match=msg):
        fn(*a, **kw)


def _compare(act, exp, rtol=2e-5, atol=2e-5):
    for g, w in zip(act, exp, strict=True):
        assert_allclose(g, w, rtol=rtol, atol=atol, equal_nan=False)


def _value_and_grad(b, fn, c, **kw):
    return b.scorer_value_and_grad(fn, c, **kw)


def _pad_rows(rows):
    w = max(map(len, rows))
    return np.stack([np.pad(x, ((0, w - len(x)), (0, 0))) for x in rows])


def _weighted_sfxn(api, db, dev, **ws):
    sf = api.ScoreFunction(db, device=dev)
    for k, v in ws.items():
        sf.set_weight(api.ScoreType[k], v)
    return sf


def _plan(api, p, *a, opt_h=False, **kw):
    if opt_h is not _DEFAULT:
        kw["optimize_hydrogens"] = opt_h
    return api.score.EnergyTensorPlan.from_pose(p, *a, **kw)


def _seq_pose(api, seq, dev):
    return api.extended_pose_stack_from_sequences(seq, device=dev)


@contextmanager
def _store(api, root, poses, dev, *, opt_h=False, **kw):
    st = api.score.EnergyTensorStore
    fkw = {} if opt_h is _DEFAULT else {"optimize_hydrogens": opt_h}
    st.from_poses(root, poses, **fkw)
    with st(root, device=dev, **kw) as ds:
        yield ds


@contextmanager
def _scored_store(api, root, p, db, dev, terms, **kw):
    st = api.score.EnergyTensorStore
    with st.writer(root) as w:
        for k, t in terms.items():
            sf = _weighted_sfxn(api, db, dev, **{t: 1.0})
            w.add_pose(k, p, scorer=sf, optimize_hydrogens=False)
    st.seal(root)
    with st(root, device=dev, **kw) as ds:
        yield ds


def test_context_frame_degenerate_anchors(backend):
    from tmol_core.io.context import context_frame_xyz

    pts = backend.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]], np.float32)
    xyz, g = _value_and_grad(
        backend,
        lambda x: context_frame_xyz(x, (0, 1, 2), 1.0, 1.2, 0.4, backend.xp),
        pts,
    )
    assert_array_equal(xyz, backend.numpy(pts)[2])
    assert np.isfinite(g).all()


def test_batch_matches_single_poses(backend, api, device, tmp_path, pose, dna_pdb):
    st, d = api.score.EnergyTensorStore, device
    poses = {
        "ubq": pose,
        "dna": pdb_fragment(api, dna_pdb, d, 4),
        "ss": pdb_fragment(api, DATA / "pdb/bysize_015_res_1lu6.pdb", d),
    }
    for i, (k, p) in enumerate(poses.items()):
        wkw = dict(
            shard_index=i, shard_count=len(poses), manifest_extra={"split": "train"}
        )
        with st.writer(tmp_path, **wkw) as w:
            w.add_pose(k, p, optimize_hydrogens=k != "dna")
    seal = st.seal(tmp_path, sqlite_threshold=1)
    assert seal["split"] == "train" and seal["rows_sqlite"]["count"] == len(poses)
    with st.writer(tmp_path) as w:
        _raises(ValueError, "record fields", w.update_metadata, "ubq", {"n_heavy": -1})
        assert st.seal(tmp_path, sqlite_threshold=1) == seal
        w.update_metadata("ubq", {"revision": 2})
    _raises(ValueError, "changed after sealing", st, tmp_path, device=d)
    st.seal(tmp_path, sqlite_threshold=1)

    with (
        backend.double_precision(),
        st(tmp_path, device=d, prefetch_workers=2, cuda_streams=4) as ds,
    ):
        assert ds.metadata("ubq")["revision"] == 2
        keys, seeds = ["dna", "ubq", "ss", "ubq"], [5, 11, 17, 23]
        ds.prefetch(keys)
        ws, rng = np.array([0.7, -1.3, 0.5, 1.1]), np.random.default_rng(19)
        inps, vals, grads = [], [], []
        for k, sd in zip(keys, seeds, strict=True):
            x = backend.numpy(ds[k].heavy_coords(poses[k]))
            h = x + rng.normal(0, 0.015, x.shape)
            e, g = _value_and_grad(
                backend, lambda v: ds.score(k, v, seed=sd), backend.array(h)
            )
            inps.append(h)
            vals.append(e.item())
            grads.append(g)
        assert ds.stats()["loads"] == len(poses)
        xs = backend.array(_pad_rows(inps))

        def batch(x):
            return ds.score_batch(keys, x, seed=seeds)

        def rev_batch(x):
            rows = [v[: len(h)] for v, h in zip(x, inps, strict=True)]
            return ds.score_batch(keys[::-1], rows[::-1], seed=seeds[::-1])

        if backend.framework == "jax":
            ds.clear_cache()
            _raises(TypeError, "eager coordinates", backend.module.jit(batch), xs)
        eg = _pad_rows(grads) * ws[:, None, None]
        for fn, o in ((batch, 1), (rev_batch, -1)):
            w = backend.array(ws[::o].copy())
            _compare(
                _value_and_grad(backend, fn, xs, weights=w), (vals[::o], eg), 1e-5, 1e-8
            )
        terms = ds(keys, xs, seed=seeds, sum_terms=False)
        assert_allclose(backend.numpy(terms).sum(axis=1), vals, atol=1e-8, rtol=1e-5)
        _raises(ValueError, "Padded heavy_coords", ds, keys, xs[..., :2])
        _raises(TypeError, "store.score", ds, keys[0], xs)
        if backend.framework == "jax":
            with pytest.raises(ValueError, match="Nonfinite coordinates"):
                ds(keys, xs.at[1, 0].set(np.nan))


def test_acquired_weights_do_not_change_store_scores(
    backend, api, device, tmp_path, default_database, pose
):
    with _scored_store(
        api, tmp_path, pose, default_database, device, {"a": "fa_elec"}
    ) as ds:
        first = ds["a"]
        h = first.heavy_coords(pose)
        exp = backend.numpy(ds.score("a", h))
        assert exp.item() != 0
        loc = ds.acquire_batch(["a"])["a"]
        assert loc is not first
        if backend.framework == "torch":
            loc.scorer.weights.zero_()
            assert_array_equal(backend.numpy(loc(h)), 0)
        else:
            with pytest.raises(AttributeError, match="weights"):
                loc.scorer.weights = loc.scorer.weights * 0
        assert_allclose(backend.numpy(ds(["a"], [h])), exp)
        assert ds.stats()["loads"] == 1
    assert_allclose(backend.numpy(first(h)), exp)


def test_rejected_plan_releases_new_parameter_tables(
    api, device, tmp_path, default_database, pose
):
    ts = {"hbond": "hbond", "dunbrack_rot": "dunbrack_rot"}
    with _scored_store(
        api, tmp_path, pose, default_database, device, ts, max_cached_gpu_bytes=0
    ) as ds:
        first, used = ds["hbond"], ds.parameters.nbytes
        ds.max_parameter_bytes = used
        with pytest.raises(ValueError, match="max_parameter_bytes"):
            ds["dunbrack_rot"]
        assert ds.parameters.nbytes == used and ds["hbond"].n_heavy == first.n_heavy


def test_batch_diagnostics_require_matching_channels(
    backend, api, device, tmp_path, default_database, pose
):
    ts = {k: k for k in ("ref", "fa_elec", "fa_lk")}
    with _scored_store(api, tmp_path, pose, default_database, device, ts) as ds:
        h = ds["ref"].heavy_coords(pose)
        for k in ("fa_elec", "fa_lk"):
            ks = ["ref", k]
            exp = [backend.numpy(ds.score(x, h)).item() for x in ks]
            assert_allclose(backend.numpy(ds(ks, [h, h])), exp)
            _raises(ValueError, "score channels", ds, ks, [h, h], sum_terms=False)


def test_leaf_source_order_accepts_integer_indices(api, backend, pose):
    rnd = api.score.render_leaf_atom_module
    b = rnd(pose)
    ids = b.source_heavy_to_packed
    rev = backend.array(backend.numpy(ids)[::-1].copy(), np.int32)
    backend.assert_close(rnd(pose, rev)(pose.coords[0, rev]), b(pose.coords[0, ids]))
    with pytest.raises(ValueError, match="heavy-atom mapping"):
        rnd(pose, backend.array(backend.numpy(ids), np.float32))


def test_overwrite_updates_a_flat_record(api, device, tmp_path, pose):
    st = api.score.EnergyTensorStore
    with st.writer(tmp_path) as w:
        w.add_pose("example", pose, optimize_hydrogens=False)
        for folder in ("rows", "records"):
            (path,) = (tmp_path / folder).glob("*/*")
            path.rename(path.parent.parent / path.name)
        updated = w.add_pose("example", pose, overwrite=True)
        assert w.read_row("example") == updated
    st.seal(tmp_path)
    with st(tmp_path, device=device) as ds:
        assert ds["example"]._opth is not None


def test_writer_distinguishes_a_key_from_its_storage_name(api, tmp_path, pose):
    with api.score.EnergyTensorStore.writer(tmp_path) as w:
        orig = w.add_pose("example", pose, optimize_hydrogens=False)
        alias = orig["digest"]
        assert alias not in w
        _raises(FileNotFoundError, None, w.update_metadata, alias, {"split": "test"})
        for ov in (False, True):
            with pytest.raises(ValueError, match="Key digest collision"):
                w.add_pose(alias, pose, overwrite=ov)
        assert w.read_row("example") == orig


def test_overlapping_writers_keep_each_others_parameters(
    backend, api, device, default_database, tmp_path, pose
):
    st, exp = api.score.EnergyTensorStore, {}
    sf = api.ScoreFunction(default_database, device=device)
    with st.writer(tmp_path) as w1, st.writer(tmp_path) as w2:
        for i, w in enumerate((w1, w2, w1), 1):
            sf.set_weight(api.ScoreType.ref, float(i))
            w.add_pose(str(i), pose, scorer=sf, optimize_hydrogens=False)
            live = sf.render_whole_pose_scoring_module(pose)
            exp[str(i)] = backend.numpy(live(pose.coords))
    st.seal(tmp_path)
    with st(tmp_path, device=device) as ds:
        for k, v in exp.items():
            b = ds[k]
            assert_allclose(backend.numpy(b(b.heavy_coords(pose))), v, rtol=2e-6)


def test_resumed_writer_preserves_metadata(
    api, device, default_database, tmp_path, pose
):
    st, sf = api.score.EnergyTensorStore, _weighted_sfxn(
        api, default_database, device, ref=1.0
    )
    with st.writer(tmp_path) as w:
        orig = w.add_pose("example", pose, scorer=sf, optimize_hydrogens=False)
    st.seal(tmp_path)
    assert st.seal(tmp_path, manifest_extra={"revision": None})["revision"] is None
    with st.writer(tmp_path, manifest_extra={"split": "train"}) as w:
        assert "example" in w
    with pytest.raises(ValueError, match="manifest_extra.*split"):
        st.writer(tmp_path, manifest_extra={"split": "test"})
    upd = st.seal(tmp_path)
    assert upd["split"] == "train" and upd["revision"] is None
    with st.writer(tmp_path) as w:
        before = w.parameters.nbytes
        with pytest.raises(TypeError, match="JSON"):
            w.add_pose("example", pose, metadata={"path": tmp_path}, overwrite=True)
        assert w.parameters.nbytes == before and w.read_row("example") == orig
        for exc, meta in (
            (TypeError, {"path": tmp_path}),
            (ValueError, {"score": float("nan")}),
        ):
            _raises(exc, "JSON", w.update_metadata, "example", meta)
    _raises(TypeError, "JSON", st.seal, tmp_path, manifest_extra={"path": tmp_path})
    with st(tmp_path, device=device) as ds:
        assert ds.manifest == upd and ds.metadata("example") == orig


@pytest.mark.parametrize(
    "stem", ["sf4_ferredoxin_2fdn", "feo_myohemerythrin_2mhr", "cua_ba3_2cua"]
)
def test_cluster_virtuals_follow_their_anchors(api, backend, metal_fixture, stem):
    from tmol_core.chemical import _is_metal_cluster

    pose, _ = metal_fixture(stem)
    b = api.score.render_leaf_atom_module(pose)
    ids = b.source_heavy_to_packed
    virt = [
        int(pose.block_coord_offset[0, r]) + bt.atom_to_idx[n]
        for r in range(pose.max_n_blocks)
        if _is_metal_cluster(bt := pose.block_type(0, r))
        for n in bt.properties.virtual
    ]
    assert virt and set(virt).isdisjoint(backend.numpy(ids))
    h, exp = pose.coords[0, ids], pose.coords[:, virt]
    backend.assert_close(b(h)[:, virt], exp, rtol=0, atol=1e-5)
    mv = b(h[:, [1, 2, 0]] + 1)[:, virt]
    backend.assert_close(mv, exp[..., [1, 2, 0]] + 1, rtol=0, atol=2e-5)


def test_missing_zinc_donor_moves_with_its_frame(api, backend, metal_fixture):
    from .io.metal_fixtures import residue_index

    pose, _ = metal_fixture("zn_cterm_oxt_1yjo")
    r = residue_index(pose, "A", 6)
    oxt = int(pose.block_coord_offset[0, r]) + pose.block_type(0, r).atom_to_idx["OXT"]
    src = api.score.render_leaf_atom_module(pose).source_heavy_to_packed
    ids = src[src != oxt]
    b, h = api.score.render_leaf_atom_module(pose, ids), pose.coords[0, ids]
    backend.assert_close(b(h[:, [1, 2, 0]]), b(h)[..., [1, 2, 0]], rtol=1e-5, atol=2e-5)


def _val5_idx(pose):
    val, off = pose.block_type(0, 4), int(pose.block_coord_offset[0, 4])
    return tuple(off + val.atom_to_idx[n] for n in ("CB", "CA", "CG1", "CG2"))


def test_methyl_order_is_per_sample(backend, api, pose, device, tmp_path):
    st_cls = api.score.EnergyTensorStore
    poses = {"a": pose, "b": pose, "unmapped": pose}
    st_cls.from_poses(tmp_path, poses, optimize_hydrogens=False)
    with backend.double_precision(), st_cls(tmp_path, device=device) as st:
        b = st["a"]
        h = backend.numpy(b.heavy_coords(pose)).astype(np.float64)
        ids = _val5_idx(pose)
        packed = backend.numpy(b.source_heavy_to_packed).tolist()
        rows = [packed.index(k) for k in ids]
        sign = int(np.sign(np.linalg.det(h[rows[1:]] - h[rows[0]])))
        swap = np.arange(len(h))
        swap[rows[2:]] = rows[2:][::-1]
        br = {
            k: (api.io.MethylBranch("VAL", ids, s),)
            for k, s in (("a", sign), ("b", -sign))
        }
        e, g = _value_and_grad(backend, b, backend.array(h))
        oth, flp = _value_and_grad(backend, b, backend.array(h[swap]))
        ks = ["a", "b", "unmapped", "a"]
        res = _value_and_grad(
            backend,
            lambda x: st.score_batch(ks, x, methyl_branches=br),
            backend.array(np.stack([h, h, h[swap], h[swap]])),
        )
        exp = (
            [e.item(), oth.item(), oth.item(), e.item()],
            [g, flp[swap], flp, g[swap]],
        )
        _compare(res, exp, 1e-5, 1e-8)


def test_methyl_branches_partial_mapping_and_list_cache(
    api, backend, device, tmp_path, pose, monkeypatch
):
    poses = {"gly": _seq_pose(api, ["GGG"], device), "ubq": pose}
    with _store(api, tmp_path, poses, device) as st:
        keys = list(poses)
        plans = st.acquire_batch(keys)
        coords = [plans[k].heavy_coords(p) for k, p in poses.items()]
        br = {"ubq": [api.io.MethylBranch("VAL", _val5_idx(pose), 1)]}
        s2p = plans["ubq"].source_heavy_to_packed
        exp, _ = api.io.normalize_methyl_branches(coords[1], s2p, tuple(br["ubq"]))
        assert not np.array_equal(backend.numpy(exp), backend.numpy(coords[1]))
        ev, cached = st._evaluate_batch, []

        def check(ks, bs, hs, sds, **opts):
            backend.assert_close(hs[0], coords[0])
            backend.assert_close(hs[1], exp)
            assert bs[0]._methyl is None
            cached.append(bs[1]._methyl)
            return ev(ks, bs, hs, sds, **opts)

        monkeypatch.setattr(st, "_evaluate_batch", check)
        for _ in range(2):
            st.score_batch(keys, coords, methyl_branches=br)
        first, second = cached
        assert first is not None and second is first


@pytest.mark.parametrize("optimize", [False, True])
def test_heavy_gradient_includes_hydrogen_motion(backend, api, device, pose, optimize):
    with backend.double_precision():
        sc = _plan(api, pose, opt_h=optimize).bind(device=device)
        h = backend.array(backend.numpy(sc.heavy_coords(pose)), np.float64)
        _, g = _value_and_grad(backend, sc, h)
        assert_allclose(g.sum(axis=0), 0, atol=1e-4)
        kw = dict(seed=19, step=0.005, device=device, rtol=0.005, atol=0.03)
        assert_fd(lambda x: sc(x).sum(), h, g, **kw)


def test_composed_coordinate_gradients(backend, api, device, pose):
    s = api.score
    sfxn = api.beta2016_score_function(device=device)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    b = _plan(api, pose, opt_h=_DEFAULT, scorer=sfxn).bind(dtype=pose.coords.dtype)
    bld = s.render_leaf_atom_module(pose)
    h = pose.coords[0, bld.source_heavy_to_packed]
    opth = s.render_opt_h_module(pose, flip_NHQ=False)

    def comp(x):
        return sc(opth(bld(x), seed=42))

    exp = _value_and_grad(backend, lambda x: b(x, seed=42), h)
    _compare(_value_and_grad(backend, comp, h), exp)
    sc = s.render_scoring_module(pose, sfxn)
    _compare(_value_and_grad(backend, comp, h), exp)
    for fn in (sc, opth):
        _raises(ValueError, "layout", fn, h)
    _raises(ValueError, "flip_NHQ", s.render_opt_h_module, pose, flip_NHQ=True)


@pytest.mark.jax_only
def test_jax_cache_includes_prepared_opth(backend, api, device, tmp_path):
    p = _seq_pose(api, "S" * 24, device)
    with _store(api, tmp_path, {"a": p}, device, opt_h=_DEFAULT) as ds:
        b = ds["a"]
        diag, cost = b._opth.scorer._diag_cache["idx"], b._owned_gpu_bytes()
        assert np.isfinite(backend.numpy(b(b.heavy_coords(p)))).all()
        assert b._opth.scorer._diag_cache["idx"] is diag
        if backend.requested_device == "cuda":
            assert cost > ds.metadata("a")["record"]["decoded_bytes"]
            assert ds.stats()["cached_gpu_bytes"] == cost
            ds.clear_cache()
            for lim, m, want in (
                (cost - 1, "cached_entries", 0),
                (cost, "cached_gpu_bytes", cost),
            ):
                ds.max_cached_gpu_bytes = lim
                assert ds["a"].n_heavy == b.n_heavy
                assert ds.stats()[m] == want
        else:
            assert cost == 0


@pytest.mark.jax_only
def test_jax_traced_diagnostics_reuse_bound_tables(
    backend, api, device, default_database, pose
):
    sf = _weighted_sfxn(api, default_database, device, fa_elec=0.7, lk_ball=0.4)
    ps = api.score.ScoringTensorParameters()
    plan = _plan(api, pose, ps, scorer=sf)
    ps = ps.to(device)
    b, used = plan.bind(ps, dtype=pose.coords.dtype), ps.nbytes

    def ch(c):
        return b.scorer(c, sum_terms=False)

    tr = backend.module.jit(ch)(pose.coords)
    assert_allclose(ch(pose.coords), tr, rtol=2e-5, atol=2e-5)
    assert_allclose(b.scorer(pose.coords), tr.sum(axis=0), rtol=2e-5, atol=2e-5)
    assert ps.nbytes == used


def test_rejected_export_preserves_shared_parameters(api, device, default_database):
    p, ps = _seq_pose(api, "ASL", device), api.score.ScoringTensorParameters()
    plan = _plan(
        api, p, ps, scorer=_weighted_sfxn(api, default_database, device, ref=1.0)
    )
    used = ps.nbytes
    with pytest.raises((TypeError, ValueError), match="tensor export"):
        _plan(api, p, ps, opt_h=_DEFAULT, scorer=object())
    assert ps.nbytes == used and plan.bind(ps, device=device).n_heavy > 0


def test_shared_parameters_exclude_pose_topology_and_mobility(api, device, pose):
    """Reusing a palette must never reuse another pose's connections or mask."""
    plan = _plan(api, pose, parameters=api.score.ScoringTensorParameters())
    terms = {t["name"]: t for t in plan._state["scoring"]["terms"]}
    sep = terms["LJLK"]["arguments"][:2]
    assert sep == terms["Elec"]["arguments"][:2] and all(k == "local" for k, _ in sep)
    for name, pre in (("BackboneTorsion", 2), ("CartBonded", 1), ("Dunbrack", 1)):
        args = terms[name]["arguments"]
        assert all(k == "local" for k, _ in args[:pre])
        assert all(k == "shared" for k, _ in args[pre:-1]) and args[-1][0] == "local"


@pytest.mark.parametrize("key", NATIVE_SCORES)
def test_individual_native_module(
    backend, api, device, default_database, ubiquitin, key
):
    """Each native pattern must also work outside the fused scorer."""
    case = {
        NATIVE_SCORES["disulfide"].preparation: DISULFIDE_CASES["ll"],
        NATIVE_SCORES["metal"].preparation: METAL_CASES["zinc_site"],
        NATIVE_SCORES["genbonded"].preparation: DOMAIN_CASES["connected_noncanonical"],
    }.get(NATIVE_SCORES[key].preparation)
    if case is None:
        p = ubiquitin(10)
        sf = _weighted_sfxn(
            api, default_database, device, **{c: 1.0 for c in TERM_CHANNELS[key]}
        )
    else:
        backend.molecule(case, terms=TERM_CHANNELS[key])
        p, sf = backend.pose, backend.score_function
    live = sf.render_whole_pose_scoring_module(p)
    port = api.score.render_scoring_module(p, sf)
    exp = _value_and_grad(backend, lambda x: live(x, sum_terms=False), p.coords)
    assert np.any(exp[0]) and np.any(exp[1])
    _compare(
        _value_and_grad(backend, lambda x: port(x, sum_terms=False), p.coords), exp
    )


def test_export_owns_pose_topology(backend, api, device, default_database, tmp_path):
    p = _seq_pose(api, "LSVL", device)
    fs = "block_type_ind inter_residue_connections block_coord_offset chain_id".split()
    bufs = {n: backend.numpy(getattr(p, n)).copy() for n in fs}
    bufs["inter_block_bondsep"] = backend.numpy(p.inter_block_bondsep.to_dense()).copy()
    staged = p.replace(**bufs)
    sf = _weighted_sfxn(api, default_database, device, fa_elec=1.0)
    live = sf.render_whole_pose_scoring_module(staged)
    src = live if backend.framework == "torch" else sf
    plan = _plan(api, staged, opt_h=_DEFAULT, scorer=src)
    path = tmp_path / "plan.bin"
    before = plan.save(path)
    for a in bufs.values():
        a.fill(0)
    assert plan.save(path) == before
    b = plan.bind(dtype=p.coords.dtype)
    _compare(
        _value_and_grad(backend, b.scorer, p.coords),
        _value_and_grad(backend, live, p.coords),
    )
    if backend.framework == "torch":
        _raises(ValueError, "topology", api.score.render_scoring_module, staged, live)


def test_portable_charge_snapshot(
    backend, api, device, default_database, monkeypatch, tmp_path
):
    s, p = api.score, _seq_pose(api, "AAA", device)
    sf = _weighted_sfxn(api, default_database, device, fa_elec=1.0)
    blk = p.block_type(0, 0)
    qs = {a.name: 0.0 for a in blk.atoms}
    monkeypatch.setattr(blk, "elec_partial_charges", qs, raising=False)
    path = tmp_path / "charge.bin"
    s.render_scoring_module(p, sf).save(path)
    orig = _value_and_grad(backend, sf.render_whole_pose_scoring_module(p), p.coords)
    qs["CB"] = 0.75
    upd = _value_and_grad(backend, sf.render_whole_pose_scoring_module(p), p.coords)
    assert not np.allclose(orig[0], upd[0])
    saved, fresh = s.TensorModule.load(path, device=device), s.render_scoring_module(
        p, sf
    )
    for m, exp in ((saved, orig), (fresh, upd)):
        _compare(_value_and_grad(backend, m, p.coords), exp)


def test_empty_scorer_round_trip(
    backend, api, device, default_database, pose, tmp_path
):
    s, path = api.score, tmp_path / "empty.bin"
    score = api.ScoreFunction(default_database, device=device)
    s.render_scoring_module(pose, score).save(path)
    res = s.TensorModule.load(path, device=device)
    e, g = _value_and_grad(backend, res, pose.coords)
    assert_array_equal(e, 0)
    assert_array_equal(g, 0)
    assert res(pose.coords, sum_terms=False).shape == (0, pose.n_poses)


def test_reference_only_plan_has_zero_gradient(backend, api, device, default_database):
    p, sf = _seq_pose(api, "AGA", device), _weighted_sfxn(
        api, default_database, device, ref=1.0
    )
    sc = sf.render_whole_pose_scoring_module(p)
    res, g = _value_and_grad(backend, api.score.render_opt_h_module(p), p.coords)
    assert_array_equal(res, backend.numpy(p.coords))
    assert_array_equal(g, np.ones_like(res))
    plan = _plan(api, p, scorer=sc if backend.framework == "torch" else sf)
    b = plan.bind(dtype=p.coords.dtype, device=device)
    e, g = _value_and_grad(backend, b, b.heavy_coords(p))
    assert_allclose(e, backend.numpy(sc(p.coords)), rtol=1.3e-6, atol=1e-5, strict=True)
    assert np.count_nonzero(g) == 0
    _raises(ValueError, "layout", b.scorer, b.heavy_coords(p))
    with backend.double_precision():
        prec = plan.bind(dtype=backend.xp.float64, device=device).fork()
        _raises(ValueError, "float64", prec.scorer, p.coords)


@pytest.mark.jax_only
def test_export_rejects_overridden_scoring_term(api, pose):
    from tmol_jax.score.terms import RefEnergyTerm

    class ShiftedRef(RefEnergyTerm):
        @classmethod
        def evaluate(cls, term_state, coords):
            return {api.ScoreType.ref: term_state.astype(coords.dtype) + 7.0}

    class CustomScore(api.ScoreFunction):
        def _create_term_for_score_type(self, score_type):
            return ShiftedRef(self.param_db)

    sf = CustomScore()
    sf.set_weight(api.ScoreType.ref, 1.0)
    _raises(ValueError, "ShiftedRef", api.score.render_scoring_module, pose, sf)


def test_scalar_and_vector_parameters_keep_distinct_shapes(
    api, backend, device, tmp_path
):
    cls = api.score.ScoringTensorParameters
    ps, vec = cls(), backend.array([3.0], np.float32)
    sk, vk = ps._add(vec[0]), ps._add(vec)
    path = tmp_path / "parameters.bin"
    ps.save(path)
    ld = cls.load(path, device=device)
    assert ld._tables[sk].shape == () and ld._tables[vk].shape == (1,)


def test_saved_plan_rejects_previous_runtime(api, pose, device, tmp_path):
    plan = _plan(api, pose)
    plan._state["runtime_id"] = "previous-table-layout"
    path = tmp_path / "old-plan.bin"
    plan.save(path)
    with pytest.raises(ValueError, match="Rebuild the EnergyTensorPlan"):
        api.score.EnergyTensorPlan.load(path, device=device)


def test_score_record_rejects_unknown_schema(api, pose):
    plan = _plan(api, pose)
    plan._state["scoring"]["schema"] = "tmol.tensor-scoring.v1"
    _raises(ValueError, "schema", plan.bind)


def test_score_record_rejects_channel_mismatch(api, default_database, pose):
    sf = _weighted_sfxn(
        api, default_database, pose.coords.device, fa_ljatr=1.0, fa_elec=1.0
    )
    plan = _plan(api, pose, scorer=sf)
    ljlk, elec = plan._state["scoring"]["terms"]
    ljlk["n_score_types"] = elec["n_score_types"] = 2
    _raises(ValueError, "LJLK.*channels", plan.bind)


def test_invalid_tensor_records_fail_before_device_transfer(api, device, tmp_path):
    plan, path = api.score.EnergyTensorPlan, tmp_path / "malformed.bin"
    raw = encode_tensor_record({"x": np.arange(4, dtype=np.int64)})
    comp = zstandard.ZstdCompressor().compress
    bad_tag = comp(raw.replace(b'"tensor":0', b'"tensor":9', 1))
    for data, pat in (
        (bad_tag, "Invalid tensor record tag"),
        (comp(raw)[:-1], "Invalid compressed|Truncated"),
    ):
        path.write_bytes(data)
        _raises(ValueError, pat, plan.load, path, device=device)


def test_unknown_schema_manifest_raises_value_error(api, device, tmp_path):
    (tmp_path / "manifest.json").write_text(
        '{"schema": "future", "runtime_id": "test"}'
    )
    with pytest.raises(ValueError, match="schema"):
        api.score.EnergyTensorStore(tmp_path, runtime_id="test", device=device)


def test_corrupt_manifest_raises_value_error(api, device, tmp_path, pose):
    st, root = api.score.EnergyTensorStore, tmp_path / "valid"
    st.from_poses(root, {"ubq": pose}, optimize_hydrogens=False)
    path = root / "manifest.json"
    man = json.loads(path.read_text())
    cases = [(s, "manifest JSON") for s in ("{bad json", "[]", "null")]
    for k, v, msg in (
        ("runtime_id", "previous-table-layout", "Rebuild the store in a new directory"),
        ("parameters", None, "parameter manifest"),
        ("rows", 123, "row manifest"),
        ("rows_sqlite", {"file": "rows.sqlite", "count": True}, "SQLite row index"),
    ):
        cases.append((json.dumps({**man, k: v}), msg))
    for data, msg in cases:
        path.write_text(data)
        _raises(ValueError, msg, st, root, device=device)


def test_seed_validation_across_store_plan_and_opth(api, device, tmp_path, pose):
    opth = api.score.render_opt_h_module(pose)
    with _store(api, tmp_path, {"ubq": pose}, device, opt_h=True) as st:
        b = st["ubq"]
        h = b.heavy_coords(pose)
        full = b.complete(h)
        calls = (
            lambda v: st.score("ubq", h, seed=v),
            lambda v: st.score_batch(["ubq"], [h], seed=v),
            lambda v: st.score_batch(["ubq"], [h], seed=[v]),
            lambda v: b.optimize_hydrogens(full, seed=v),
            lambda v: opth(full, seed=v),
        )
        for bad in (True, 1.5, "7", b"7", 1 << 100):
            for c in calls:
                _raises(ValueError, "seed", c, bad)


@pytest.mark.jax_only
def test_jax_f64_store_scored_after_disabling_x64(api, backend, device, tmp_path, pose):
    f64 = backend.xp.float64
    with (
        backend.double_precision(),
        _store(api, tmp_path, {"ubq": pose}, device, dtype=f64) as st,
    ):
        h = st["ubq"].heavy_coords(pose).astype(backend.xp.float32)
        with (
            backend.module.enable_x64(False),
            pytest.raises(ValueError, match="jax_enable_x64"),
        ):
            st.score("ubq", h)


def test_tensor_energy_rejects_wrong_type_inputs(api, device, pose):
    s = api.score
    _raises(TypeError, "PoseStack", s.EnergyTensorPlan.from_pose, None)
    sfxn = api.beta2016_score_function(device=device)
    _raises(
        TypeError, "ScoringTensorParameters", s.EnergyTensorPlan.from_pose, pose, sfxn
    )
    b = _plan(api, pose).bind()
    for bad in (None, [[0.0, 0.0, 0.0]]):
        _raises(TypeError, "PoseStack or tensor coordinates", b.heavy_coords, bad)
    _raises(TypeError, "Expected tensor coordinates", s.render_opt_h_module(pose), None)


@pytest.mark.cross_backend
def test_tensor_energy_rejects_cross_backend_inputs(tmp_path, ubq_pdb):
    pytest.importorskip("torch")
    pytest.importorskip("jax")
    from tmol_core.backend import use_backend

    with use_backend("torch") as tapi:
        pt = pdb_fragment(tapi, ubq_pdb, "cpu", 5)
        sft = tapi.beta2016_score_function(device="cpu")
    with use_backend("jax") as japi:
        pj = pdb_fragment(japi, ubq_pdb, "cpu", 5)
    ts, js = tapi.score, japi.score
    tp, jp = ts.ScoringTensorParameters(), js.ScoringTensorParameters()
    _raises(TypeError, "requires a torch PoseStack", ts.render_leaf_atom_module, pj)
    _raises(TypeError, "requires a jax PoseStack", js.render_opt_h_module, pt)
    _raises(TypeError, "requires a torch PoseStack", ts.render_scoring_module, pj, sft)
    path = tmp_path / "plan.bin"
    for name, sc, p, op, par, opar in (
        ("torch", ts, pt, pj, tp, jp),
        ("jax", js, pj, pt, jp, tp),
    ):
        cls = sc.EnergyTensorPlan
        _raises(TypeError, f"requires a {name} PoseStack", cls.from_pose, op)
        _raises(TypeError, "ScoringTensorParameters", cls.from_pose, p, opar)
        plan = cls.from_pose(p, par, optimize_hydrogens=False)
        plan.save(path)
        _raises(TypeError, "ScoringTensorParameters", plan.bind, opar)
        _raises(TypeError, "ScoringTensorParameters", cls.load, path, opar)
        _raises(ValueError, "share a device", plan.bind(par).heavy_coords, op)


@pytest.mark.cross_backend
def test_portable_archives(tmp_path, pytestconfig):
    """Both writers and both readers must agree, including custom scores and NA OptH."""
    from tmol_core.backend import use_backend

    lanes = pytestconfig.getoption("backend")
    torch, jax = (
        Execution(f"{n}-cuda" if f"{n}-cuda" in lanes else f"{n}-cpu")
        for n in ("torch", "jax")
    )

    def write(api, dev, root):
        s = api.score
        p = pdb_fragment(api, DATA / "pdb/1ubq.pdb", dev, 12)
        rna = pdb_fragment(api, DATA / "pdb/3zp8.pdb", dev, 5)
        sf = api.beta2016_score_function(
            api.ParameterDatabase.get_default(), device=dev
        )
        sf.set_options({"soft_rep": True, "ref_weights": {"MET": 4.0}})
        s.EnergyTensorStore.from_poses(root, {"ubq": p, "rna": rna})
        s.render_leaf_atom_module(p).save(root / "leaf.bin")
        s.render_opt_h_module(p).save(root / "opth.bin")
        s.render_scoring_module(p, sf).save(root / "score.bin")
        ori = api.beta2016_score_function(device=dev)
        plan = _plan(api, rna, opt_h=_DEFAULT, scorer=sf, orientation_score=ori)
        plan.save(root / "rna.bin")
        for rec in (plan._state["scoring"], plan._state["packing"]["scoring"]):
            (term,) = [t for t in rec["terms"] if t["name"] == "NaTorsion"]
            na = term["arguments"]
            assert na[0] == ("scalar", True)
            assert all(r[0] == "local" for r in na[1:8])
            assert all(r[0] == "shared" for r in na[8:-2])
        term["arguments"] = na[:-1]
        _raises(ValueError, "NaTorsion tensor layout", plan.bind)
        return {"ubq": p, "rna": rna}

    def read(b, api, root, inps):
        s, ev = api.score, b.scorer_value_and_grad
        plan = s.EnergyTensorPlan.load(root / "rna.bin", device=b.device)
        mods = [
            s.TensorModule.load(root / f"{n}.bin", device="cpu").to(b.device)
            for n in ("leaf", "opth", "score")
        ]
        leaf, opth, sc = mods
        with s.EnergyTensorStore(root, device=b.device) as st:
            r0 = ev(lambda x: plan(x, seed=9), b.array(inps[1]))
            r1 = ev(lambda x: sc(opth(leaf(x), seed=9)), b.array(inps[0], np.float32))
            r2 = ev(lambda x: st(["ubq", "rna"], x, seed=7), b.array(_pad_rows(inps)))
            return r0, r1, r2

    troot, jroot = tmp_path / "torch", tmp_path / "jax"
    with jax.double_precision():
        with use_backend("torch") as api, torch.device_ctx():
            poses = write(api, torch.device, troot)
            with api.score.EnergyTensorStore(troot, device=torch.device) as st:
                inps = [
                    torch.numpy(st[k].heavy_coords(p)).astype(np.float64)
                    for k, p in poses.items()
                ]
            inps = [h + 0.01 * np.sin(h) for h in inps]
            ref = read(torch, api, troot, inps)
        with use_backend("jax") as api, jax.device_ctx():
            from_t = read(jax, api, troot, inps)
            poses = write(api, jax.device, jroot)
            jax_rt = read(jax, api, jroot, inps)
            prec, w = api.ScoreFunction(weight_dtype=np.float64), 1.0 + 2.0**-30
            prec.set_weight(api.ScoreType.ref, w)
            plan = _plan(api, poses["ubq"], scorer=prec)
            plan.save(jroot / "precise.bin")
            assert plan.bind().scorer.weights.item() == w
        with use_backend("torch") as api, torch.device_ctx():
            from_j = read(torch, api, jroot, inps)
            ld = api.score.EnergyTensorPlan.load(
                jroot / "precise.bin", device=torch.device
            )
            assert ld.scorer.weights.item() == w
        for pl, stg, bat in (from_t, from_j, jax_rt):
            _compare(pl, ref[0], 1e-5, 1e-8)
            _compare(stg, ref[1], atol=1e-4)
            _compare(bat, ref[2], 1e-5, 1e-8)


@pytest.mark.cross_backend
def test_hydrogen_direction_rounding_matches_between_cpu_frontends():
    """A rounded coordinate can cross a float32 boundary far from the origin."""
    torch, jax = pytest.importorskip("torch"), pytest.importorskip("jax")
    from tmol.io.details._tensor_leaf_atoms import _hydrogen_sqrt
    from tmol_core.scoring.tensor_leaf import hydrogen_positions
    from tmol_jax.score.tensor_energy import _place_hydrogens_jax

    n, rng = 4096, np.random.default_rng(459)
    xyz = rng.uniform(30, 160, (1, n * 5, 3)).astype(np.float32)
    par = np.arange(n, dtype=np.int32)
    nbrs = par[:, None] + n * np.arange(1, 4, dtype=np.int32)
    xyz[0, nbrs] = xyz[0, par, None] + rng.normal(size=(n, 3, 3))
    fr = (
        np.zeros_like(par),
        par + 4 * n,
        par,
        np.full((n, 1), 1.09, np.float32),
        nbrs,
        np.ones_like(nbrs, dtype=bool),
    )
    with jax.default_device(jax.devices("cpu")[0]):
        act = _place_hydrogens_jax(
            jax.device_put(xyz), jax.tree.map(jax.device_put, fr)
        )
    ref = torch.from_numpy(xyz.copy())
    p, t, pl = hydrogen_positions(
        ref, jax.tree.map(torch.from_numpy, fr), torch, sqrt=_hydrogen_sqrt
    )
    ref[p, t] = pl
    assert_array_equal(np.asarray(act), ref.numpy())
