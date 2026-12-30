"""Torch-specific integration with native packing, autograd and direct scoring."""

from contextlib import contextmanager
import copy
import gc
from multiprocessing.reduction import ForkingPickler
import pickle
import weakref
from unittest.mock import patch

import attr
import numpy as np
import pytest
import torch
from torch.testing import assert_close

from tests.data import DATA
from tests.scientific.pose import pdb_fragment
from tests.scientific.score import repack_rotamers
from tests.scientific.score.elec import isolated_charge_database
from tests.scientific.score.masks import block_mask
import tmol
from tmol.io.details._missing_atoms import (
    _build_missing_leaf_atoms,
    _optimize_hydrogens,
)
from tmol.pack import PreparedOptHTask
from tmol.pack.rotamer._build_rotamers import build_rotamers
from tmol.score import (
    EnergyTensorPlan,
    EnergyTensorStore,
    ScoringTensorParameters,
    _energy_tensor_plan as etp,
    render_scoring_module,
)
from tmol.score._whole_pose_plan import WholePosePlan
from tmol_core.runtime import backend_for_pose
from tmol_core.scoring.tensor_energy import is_zstd_tensor_record
from tmol.tests import requires_cuda
from tmol.tests.ligand.complexes import load_target_pose

_DEFAULT = object()
_F32, _F64, _I32, _I64 = torch.float32, torch.float64, torch.int32, torch.int64


def _orientation_score(pose):
    be = backend_for_pose(pose)
    return be.opth_score_function(be.default_param_db(), device=pose.device)


def _grad(y, x, *a, **kw):
    return torch.autograd.grad(y, x, *a, **kw)[0]


def _assert_exact(a, b):
    assert_close(a, b, rtol=0, atol=0)


def _assert_value_and_grad(a, e, x):
    assert_close(a, e, rtol=1e-5, atol=1e-8)
    assert_close(_grad(a.sum(), x), _grad(e.sum(), x), rtol=1e-5, atol=1e-8)


def _seq_pose(seq="LSVL", dev="cpu"):
    return tmol.extended_pose_stack_from_sequences(seq, device=torch.device(dev))


def _weighted_sfxn(dev, db=None, **ws):
    sf = tmol.ScoreFunction(db or tmol.ParameterDatabase.get_default(), device=dev)
    for k, v in ws.items():
        sf.set_weight(tmol.ScoreType[k], v)
    return sf


def _term_module(sc, cls):
    return next(t for t in sc.term_modules if t.classname == cls)


def _plan(p, *a, opt_h=False, **kw):
    if opt_h is not _DEFAULT:
        kw["optimize_hydrogens"] = opt_h
    return EnergyTensorPlan.from_pose(p, *a, **kw)


def _bound(p, *a, opt_h=False, dtype=_DEFAULT, device=_DEFAULT, **kw):
    bkw = {k: v for k, v in (("dtype", dtype), ("device", device)) if v is not _DEFAULT}
    return _plan(p, *a, opt_h=opt_h, **kw).bind(**bkw)


def _ubq(pdb, dev, end=None):
    return pdb_fragment(tmol, pdb, dev, end)


def _whole(p, sf=None, *, db=None, **kw):
    sf = sf or tmol.beta2016_score_function(param_db=db, device=p.device)
    return sf.render_whole_pose_scoring_module(p, **kw)


def _leaf(t, *, dt=None):
    return (t if dt is None else t.to(dt)).detach().requires_grad_()


def _load_db(path, dev, **kw):
    p, ctx = tmol.pose_stack_from_file(
        path, device=dev, optimize_hydrogens=False, return_context=True, **kw
    )
    return p, ctx.parameter_database


def _ref_sc(p):
    return _whole(p, _weighted_sfxn(p.device, ref=1.0))


@contextmanager
def _default_dtype(dt):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dt)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _exp_rot(p, db, dev, **ws):
    p, rots = repack_rotamers(tmol, p, db)
    live = _weighted_sfxn(dev, db, **ws).render_rotamer_scoring_module(p, rots)
    ps = ScoringTensorParameters()
    return p, rots, live, ps, etp._export_scorer(live, tuple(rots.coords.shape), ps)


def _assert_export_rejected(p, sc, msg):
    for fn in (render_scoring_module, lambda x, s: _plan(x, scorer=s)):
        with pytest.raises(ValueError, match=msg):
            fn(p, sc)


def _eval_sp(fix, fr, c, *, tail=False):
    a, ps = fix(c)
    e, ref = fr(c)
    if tail:
        assert ps.numel() and ps.is_set_to(fix._static_tail_f32[-3])
    assert_close(ps, ref)
    _assert_value_and_grad(a, e, c)
    return ps


def test_empty_parameter_table_loads_on_explicit_device(tmp_path):
    path = tmp_path / "empty.bin"
    ScoringTensorParameters().save(path)
    with torch.device("meta"):
        ld = ScoringTensorParameters.load(path, device="cpu")
    assert ld.device == torch.device("cpu") and ld.nbytes == 0


@pytest.mark.parametrize("fixture", ["ubq_pdb", "rna_pdb"])
def test_plan_against_live_packing(request, fixture, torch_device, tmp_path):
    pose = pdb_fragment(tmol, request.getfixturevalue(fixture), torch_device, 18)
    pbt, types = pose.packed_block_types, pose.block_type_ind64
    _, real = pose.expand_coords()
    miss = pbt.atom_is_hydrogen[types].bool() & real
    if fixture == "rna_pdb":
        miss[0, 1, pose.block_type(0, 1).atom_to_idx["OP1"]] = True
    src = torch.where(~miss[real])[0].flip(0)
    with pytest.raises(ValueError, match="mapping"):
        tmol.score.render_leaf_atom_module(pose, src.repeat(2))
    ps = ScoringTensorParameters("custom")
    plan = EnergyTensorPlan.from_pose(pose, ps, src)
    path, tabs = tmp_path / "pose.bin", tmp_path / "parameters.pt"
    plan.save(path)
    ps.save(tabs)
    with pytest.raises(ValueError, match="runtime"):
        EnergyTensorPlan.load(path, ScoringTensorParameters("different"))
    with torch.inference_mode():
        ld = ScoringTensorParameters.load(tabs, "custom", device=torch_device)
    b = EnergyTensorPlan.load(path, ld)
    h = b.heavy_coords(pose)
    with pytest.raises(ValueError, match="layout|shape"):
        b.complete(h[:-1])
    ori = _orientation_score(pose)
    for step in (0.0, 0.031):
        x = (h + step * h.sin()).requires_grad_()
        blk = x.new_full((*real.shape, 3), float("nan"))
        blk[real & ~miss] = x.flip(0)
        blt = _build_missing_leaf_atoms(
            pbt, types, real, blk, miss, pose.inter_residue_connections
        )[0]
        live = pose.replace(coords=blt)
        exp, _ = _optimize_hydrogens(live, ori, seed=73)
        with torch.no_grad():
            pr = PreparedOptHTask(live, flip_NHQ=False)
            _, rots = build_rotamers(
                live, pr.bind(live), pbt.chem_db, _annotation_plan=pr
            )
            _assert_exact(b._opth.conformers.build(blt), rots.coords)
        fr = b.complete(x)
        _assert_exact(fr, blt)
        act = b.optimize_hydrogens(fr, seed=73)
        _assert_exact(act[0, src], x)
        assert_close(act, exp.coords, rtol=0, atol=1e-5)
        prb = act.detach().sin()
        assert_close(
            _grad(act, x, prb), _grad(exp.coords, x, prb), rtol=1e-5, atol=1e-5
        )


def test_coordinate_modules_survive_inference_mode(tmp_path, torch_device):
    pose = _seq_pose("LSVL", torch_device)
    ref = _bound(pose, opt_h=_DEFAULT)
    x = _leaf(ref.heavy_coords(pose))
    op, pp = tmp_path / "opth.bin", tmp_path / "plan.bin"
    with torch.inference_mode():
        leaf = tmol.score.render_leaf_atom_module(pose)
        opth = tmol.score.render_opt_h_module(pose.clone())
        opth.save(op)
        res = tmol.score.TensorModule.load(op, device=torch_device)
        plan = _plan(pose, opt_h=_DEFAULT)
        plan.save(pp)
        ld = EnergyTensorPlan.load(pp, device=torch_device)
        b = plan.to(torch_device).bind()
        assert_close(opth(leaf(x)), res(leaf(x)))
        assert_close(ld(x), b(x))
    for fn in (opth, res):
        want = ref.optimize_hydrogens(ref.complete(x))
        _assert_value_and_grad(fn(leaf(x)), want, x)
    for fn in (b, ld):
        _assert_value_and_grad(fn(x), ref(x), x)


def test_inference_then_training(tmp_path, torch_device, monkeypatch):
    src = DATA / "pdb/bysize_015_res_1lu6.pdb"
    EnergyTensorPlan.from_file(src, device=torch_device).save(tmp_path / "one.bin")
    direct = EnergyTensorPlan.load(tmp_path / "one.bin", device=torch_device)
    with torch.inference_mode():
        root = EnergyTensorStore.from_files(
            tmp_path / "store", {"a": src}, device=torch_device
        )
        st = EnergyTensorStore(root, device=torch_device, max_cached_gpu_bytes=0)
    with st:
        with torch.inference_mode():
            b = st["a"]
        h = b.heavy_coords(pdb_fragment(tmol, src, torch_device))
        x, y = (h + 0.01).requires_grad_(), (h - 0.02).requires_grad_()
        for nm in ("whole_pose", "rotamer"):
            monkeypatch.setattr(
                tmol.ScoreFunction, f"render_{nm}_scoring_module", pytest.fail
            )
        monkeypatch.setattr(torch, "load", pytest.fail)
        losses, exp = [], []
        for hi, w in ((x, 0.7), (y, 1.3)):
            ls = w * b(hi, seed=19)
            exp.append(_grad(ls, hi, retain_graph=True).clone())
            losses.append(ls)
        _assert_exact(torch.autograd.grad(losses, (x, y)), tuple(exp))
        assert_close(b(h), direct(h))


def test_plan_uses_fresh_default_weights(default_database, torch_device):
    pose = _seq_pose("LSVL", torch_device)
    sh = tmol.beta2016_score_function(device=torch_device)
    std = tmol.beta2016_score_function(default_database, device=torch_device)
    ch = tmol.ScoreType.fa_ljrep
    w0 = float(sh.get_weight(ch))

    def ws(sc=None):
        return _bound(pose, scorer=sc, dtype=pose.coords.dtype).scorer.weights.flatten()

    try:
        sh.set_weight(ch, 0.2 * w0)
        assert_close(ws(sh), sh.weights_tensor())
        assert_close(ws(), std.weights_tensor())
    finally:
        sh.set_weight(ch, w0)


def test_bound_plan_prepares_weights_even_with_hooks(torch_device):
    pose = _seq_pose("LSVL", torch_device)
    rec, calls = _plan(pose), []
    with torch.nn.modules.module.register_module_forward_hook(
        lambda m, a, r: calls.append(m)
    ):
        b = rec.bind()
        p = b.scorer._whole_pose_plan
        packed, h = p._pw_cache[3], b.heavy_coords(pose)
        exp = b(h)
        assert all(t in calls for t in b.scorer.term_modules)
    assert_close(b(h), exp)
    assert p._pw_cache[3] is packed


def test_fork_reuses_term_setup_with_independent_execution(torch_device):
    pose = _seq_pose("LSVL", torch_device)
    orig = _bound(pose)
    h = orig.heavy_coords(pose).requires_grad_()
    exp = orig(h)
    with torch.inference_mode():
        loc = orig.fork()
    assert loc.scorer._execution_modules is orig.scorer._execution_modules
    assert loc.scorer._cuda_graphs is not orig.scorer._cuda_graphs
    if (p := orig.scorer._whole_pose_plan) is not None:
        o = loc.scorer._whole_pose_plan
        assert o is not p and o._tail_f64 is p._tail_f64
        assert o._vg_graphs is not p._vg_graphs and o._pw_cache is None
    loc.scorer.weights.mul_(2)
    _assert_value_and_grad(loc(h), 2 * exp, h)
    assert_close(orig(h), exp)


def test_bound_score_differentiates_coordinates_and_weights(torch_device):
    pose = _seq_pose("LSVL", torch_device)
    bound = _bound(pose, opt_h=_DEFAULT, dtype=_F32)
    h, w = _leaf(bound.heavy_coords(pose)), bound.scorer.weights.requires_grad_()
    full = bound.optimize_hydrogens(bound.complete(h), seed=19)
    exp = bound.scorer(full)
    act = bound(h, seed=19)
    assert_close(act, exp)
    assert_close(
        torch.autograd.grad(act.sum(), (h, w)), torch.autograd.grad(exp.sum(), (h, w))
    )


def test_mixed_parameter_bundle(dna_pdb, torch_device, tmp_path):
    ps, cases = ScoringTensorParameters(), []
    lkw = dict(prepare_ligands=True, missing_density_distance_threshold=0.0)
    paths = (
        dna_pdb,
        DATA / "disulfide/6dmz_3_47_ld.cif",
        DATA / "metal_fixtures/fe_rubredoxin_30oh.cif.zst",
        None,
    )
    for path in paths:
        pose, db = (
            load_target_pose("cdk2", device=torch_device)
            if path is None
            else _load_db(path, torch_device, **lkw)
        )
        sc, x = _whole(pose, db=db), pose.coords.double()
        rec = etp._export_scorer(sc, tuple(x.shape), ps)
        cases.append((rec, sc, (x + 0.013 * x.sin()).requires_grad_()))
    path = tmp_path / "parameters.bin"
    ps.save(path)
    ld = ScoringTensorParameters.load(path, device=torch_device)
    kw = dict(sum_terms=False, apply_weights=False)
    for rec, live, x in cases:
        sc, _, _ = etp._bind_scorer(rec, ld, _F64)
        _assert_value_and_grad(sc(x, **kw), live(x, **kw), x)
    term = next(t for t in live.term_modules if hasattr(t, "term_score_poses"))
    with patch.object(term, "term_score_poses", lambda *a: None):
        with pytest.raises(ValueError, match="Unsupported"):
            etp._export_scorer(live, tuple(x.shape), ps)


def test_cpu_export_owns_term_tables(tmp_path):
    pose = _seq_pose("LSVL", "cpu")
    live = _ref_sc(pose)
    exp = live(pose.coords).clone()
    port, plan = render_scoring_module(pose, live), _plan(pose, scorer=live)
    before = plan.save(tmp_path / "plan.bin")
    live.term_modules[0].term_parameters[1].add_(9)
    pose.block_coord_offset.zero_()
    pose.inter_residue_connections.fill_(-1)
    pose.block_type_ind.zero_()
    assert plan.save(tmp_path / "plan.bin") == before
    assert_close(port(pose.coords), exp)
    assert_close(plan.bind(dtype=_F32).scorer(pose.coords), exp)


def test_rendered_scorer_preserves_opth_database(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 18)
    db = isolated_charge_database(default_database, 0.5)
    sf = _weighted_sfxn(torch_device, db, ref=1)
    live = _whole(pose, sf, _allow_mps_offload=False)

    def orient(sc):
        return _bound(pose, opt_h=_DEFAULT, scorer=sc, dtype=_F32).optimize_hydrogens(
            pose.coords, seed=0
        )

    _assert_exact(orient(live), orient(sf))
    del sf, db
    gc.collect()
    with pytest.raises(ValueError, match="orientation_score"):
        _plan(pose, opt_h=_DEFAULT, scorer=live)
    _plan(pose, opt_h=_DEFAULT, scorer=live, orientation_score=_orientation_score(pose))


def test_export_checks_rendered_pose_topology(torch_device):
    a, b = (_seq_pose(s, torch_device) for s in ("LAA", "IAA"))
    assert a.coords.shape == b.coords.shape
    sc = _ref_sc(a)
    mv = a.clone()
    mv.coords += 0.1
    assert_close(render_scoring_module(mv, sc)(mv.coords), sc(a.coords))
    _assert_export_rejected(b, sc, "topology")
    a.block_type_ind.copy_(b.block_type_ind)
    with pytest.raises(ValueError, match="topology"):
        render_scoring_module(a, sc)


@pytest.mark.parametrize("include_frozen", [False, True])
def test_export_rejects_masked_scorer(ubq_pdb, torch_device, include_frozen):
    pose = _ubq(ubq_pdb, torch_device, 10)
    sc = _whole(
        pose,
        movable_blocks=block_mask(pose, [3, 4]),
        include_frozen_energy=include_frozen,
        _allow_mps_offload=False,
    )
    _assert_export_rejected(pose, sc, "movable_blocks")


def test_cpu_export_matches_live_packing(ubq_pdb, tmp_path, torch_device):
    path = tmp_path / "cpu.bin"
    _plan(_ubq(ubq_pdb, torch.device("cpu"), 18), opt_h=_DEFAULT).save(path)
    b = EnergyTensorPlan.load(path, device=torch_device)
    tgt = _ubq(ubq_pdb, torch_device, 18)
    tgt.coords = tgt.coords + 0.029 * tgt.coords.sin()
    exp = tmol.pack_rotamers(
        tgt,
        _orientation_score(tgt),
        PreparedOptHTask(tgt, flip_NHQ=False),
        seed=42,
        anneal_device=torch_device,
    )
    _assert_exact(b._opth(tgt.coords, seed=42), exp.coords)
    live = _leaf(exp.coords, dt=_F64)
    _assert_value_and_grad(b.scorer(live), _whole(tgt)(live), live)


def test_bound_dunbrack_shares_fused_indices(default_database, torch_device):
    pose = _seq_pose("LSVL", torch_device)
    sf = _weighted_sfxn(torch_device, default_database, dunbrack_rot=1.0)
    ps = ScoringTensorParameters()
    plan = _plan(pose, ps, scorer=sf)
    ps = ps.to(torch_device)
    orig = ps.nbytes
    with torch.inference_mode():
        a = plan.bind(ps, dtype=_F32).scorer
    b = plan.bind(ps, dtype=_F32).scorer
    direct = [
        t
        for t in a.term_modules[0].term_parameters
        if isinstance(t, torch.Tensor) and t.dtype == _I64
    ]
    assert direct and ps.nbytes == orig + sum(t.nbytes // 2 for t in direct)
    for sc in (a, b):
        tail = sc._whole_pose_plan._tail_f32
        for tab in ps._derived.values():
            assert tab.dtype == _I32 and any(tab.is_set_to(t) for t in tail)
    c = _leaf(pose.coords)
    _assert_value_and_grad(a(c), b(c, sum_terms=False).sum(dim=0), c)


def test_fused_indices_reject_overflow_before_caching():
    ps = ScoringTensorParameters()
    k = ps._add(torch.tensor([2**31], dtype=_I64))
    with pytest.raises(OverflowError, match="int32"):
        ps._resolve(k, _I32)
    assert not ps._derived


def test_bound_bonded_terms_share_rotamer_indices(default_database, torch_device):
    _, rots, live, ps, st = _exp_rot(
        _seq_pose("LSVL", torch_device),
        default_database,
        torch_device,
        cart_lengths=1.0,
        gen_torsions=0.75,
    )
    empty = torch.empty((0, 0), dtype=_I32, device="cpu")
    for t in st["terms"]:
        st["tensors"][t["common"][11][1]] = empty.clone()
    with torch.inference_mode():
        b, _, owned = etp._bind_scorer(st, ps.to(torch_device), _F32)
    x = _leaf(rots.coords, dt=_F64)
    inds = [
        _eval_sp(fx, fr, x)
        for fx, fr in zip(b.term_modules, live.term_modules, strict=True)
    ]
    assert inds[0].is_set_to(inds[1])
    cost = b.weights.nbytes + sum(
        t.nbytes for t in b.term_modules[0]._static_tail_f32[-3:-1]
    )
    assert owned == (cost if torch_device.type == "cuda" else 0)


@pytest.mark.parametrize(
    "path,channel",
    [
        ("disulfide/6dmz_3_47_ld.cif", tmol.ScoreType.disulfide),
        (
            "metal_fixtures/fe_rubredoxin_30oh.cif.zst",
            tmol.ScoreType.metal_coordination,
        ),
    ],
)
def test_bound_connection_rotamers(path, channel, torch_device):
    pose, db = _load_db(DATA / path, torch_device)
    _, rots, live, ps, st = _exp_rot(pose, db, torch_device, **{channel.name: 1.0})
    b, _, _ = etp._bind_scorer(st, ps.to(torch_device), _F32)
    x = rots.coords.detach().double()
    for c in (x, x + 0.013 * x.sin()):
        c.requires_grad_()
        _eval_sp(b.term_modules[0], live.term_modules[0], c, tail=True)


def test_lk_ball_direct_calls_match_rendered_tables(
    ubq_pdb, default_database, torch_device
):
    pose, rots = repack_rotamers(tmol, _ubq(ubq_pdb, torch_device, 6), default_database)
    term = tmol.score.LKBallEnergyTerm(default_database, device=torch_device)
    pbt = pose.packed_block_types
    lk = term.setup_packed_block_types(pbt)
    term.setup_poses(pose)
    tabs = (pose, pbt.hbpbt_params, lk)
    whole, sp = term.render_whole_pose_scoring_module(
        pose
    ), term.render_rotamer_scoring_module(pose, rots)
    c = _leaf(pose.coords, dt=_F64)
    d, _ = term.pose_score_lk_ball(
        c.flatten(0, 1),
        *whole.common_parameters,
        *tabs,
        False,
        whole._empty_block_neighbors,
    )
    _assert_value_and_grad(d, whole(c), c)
    c = _leaf(rots.coords, dt=_F64)
    tail = sp._static_tail_for_coords(c)
    for ps in (tabs, tail[len(sp.common_parameters) : -1]):
        exp, inds = sp(c)
        d, prs = term.rotamer_score_lk_ball(c, *sp.common_parameters, *ps, True, inds)
        assert_close(prs, inds)
        _assert_value_and_grad(d, exp, c)


def test_opth_water_cache_lifetime(torch_device):
    pose = _seq_pose("ASL", torch_device)
    pk = _bound(pose, opt_h=_DEFAULT, device=torch_device)._opth
    term = _term_module(pk.scorer, "LKBall")
    sc = term.term_score_poses
    with torch.no_grad():
        c = pk.conformers.build(pose.coords)
        term(c)
        r1 = weakref.ref(sc._cache[-1])
        term(c)
        assert sc._cache[-1] is r1()
        c.add_(0.01)
        term(c)
        assert r1() is None
        r2 = weakref.ref(sc._cache[-1])
        del c
        assert r2() is None


def test_cpu_plan_export_stays_on_cpu_with_automatic_offload(ubq_pdb, monkeypatch):
    pose = _ubq(ubq_pdb, torch.device("cpu"), 12)
    monkeypatch.setattr(tmol.ScoreFunction, "_mps_offload_plan", pytest.fail)
    plan = _plan(pose, opt_h=_DEFAULT)
    assert plan._state["packing"] is not None
    assert plan.bind().source_heavy_to_packed.device.type == "cpu"


@requires_cuda
def test_cuda_cache_budget_includes_prepared_opth_indices(ubq_pdb, tmp_path):
    root = EnergyTensorStore.from_poses(
        tmp_path, {"a": _ubq(ubq_pdb, torch.device("cpu"))}
    )
    with EnergyTensorStore(root, device="cuda", dtype=_F32) as st:
        b = st["a"]
        rec, opth = b.source_heavy_to_packed.untyped_storage().nbytes(), b._opth
        cf = opth.conformers
        inds = (opth._layout, *opth._ig, cf._conformer_ids, cf._original_ids)
        cost = b._owned_gpu_bytes()
        assert cost >= rec + sum(t.nbytes for t in inds)
        assert st.stats()["cached_gpu_bytes"] == cost
        st.clear_cache()
        for lim, m, want in (
            (cost - 1, "cached_entries", 0),
            (cost, "cached_gpu_bytes", cost),
        ):
            st.max_cached_gpu_bytes = lim
            assert st["a"].n_heavy == b.n_heavy
            assert st.stats()[m] == want


@requires_cuda
def test_cuda_prefetched_record_tracks_consumer_stream(tmp_path, monkeypatch):
    root = EnergyTensorStore.from_poses(
        tmp_path, {"a": _seq_pose("LSVL", "cpu")}, optimize_hydrogens=False
    )
    cons, rec, orig = torch.cuda.Stream(), set(), torch.Tensor.record_stream

    def obs(t, s):
        rec.add((t.untyped_storage().data_ptr(), s))
        return orig(t, s)

    with (
        torch.cuda.stream(cons),
        EnergyTensorStore(root, device="cuda", max_cached_gpu_bytes=0) as st,
    ):
        monkeypatch.setattr(torch.Tensor, "record_stream", obs)
        st.prefetch(["a"])
        assert (
            st["a"].source_heavy_to_packed.untyped_storage().data_ptr(),
            cons,
        ) in rec


def test_batch_stream_ownership():
    from tmol.score._energy_tensor_store import _pose_streams

    ks, pool = ["idle", "a", "b", "a", "c"], [object(), object(), object()]
    assert _pose_streams(ks, []) == [None] * len(ks)
    assert _pose_streams(ks, pool) == [pool[0], pool[1], pool[2], pool[1], pool[0]]


def test_value_and_grad_inference_and_graph_buffers(torch_device):
    def score(inps, *_a):
        c, w, off = inps
        return c.sum() * w + off, c * w

    plan = WholePosePlan(
        score,
        **dict.fromkeys(("term_mask", "base_flags", "shared_reach"), 0),
        **dict.fromkeys(("head_f32", "tail_f32", "extra_terms"), ()),
        slot_src=torch.zeros(1, dtype=torch.long, device=torch_device),
        slot_mask=torch.ones(1, device=torch_device),
        coordinate_shape=(2, 1, 3),
        device=torch_device,
    )
    c = torch.ones(2, 1, 3, device=torch_device, requires_grad=True)
    w, off = c.new_ones(1), c.new_ones(2)

    def run(x, wt, o):
        e, g = plan.value_and_grad(x, wt, frozen_offset=o, use_graph=True)
        assert_close(e, x.detach().sum() * wt + o)
        assert_close(g, x.detach() * wt)

    with torch.inference_mode():
        run(c, w, off)
        inf = c.clone(), w.clone(), off.clone()
    for args in ((inf[0], w, off), (c, inf[1], off), (c, w, inf[2])):
        run(*args)
    assert not plan._vg_graphs
    if c.is_cuda:
        with torch.enable_grad():
            run(c, w, off)
            w.add_(1)
            off.add_(3)
            run(c * 2, w, off)
            run(c + 1, w.clone(), off.clone())
            run(c, w, off[:, None])
        assert len(plan._vg_graphs) == 2
        assert all(
            not e[1].requires_grad and e[1].grad_fn is None
            for e in plan._vg_graphs.values()
        )


def test_parameter_dedup_detects_in_place_edits_and_version_bumps(torch_device):
    pose = _seq_pose("LSVL", torch_device)
    live, ps = _ref_sc(pose), ScoringTensorParameters()
    p1 = _plan(pose, ps, scorer=live)
    live.term_modules[0].term_parameters[1].data.add_(3.0)
    p2 = _plan(pose, ps, scorer=live)
    dev_ps = ps.to(torch_device)
    b1, b2 = (p.bind(dev_ps, dtype=_F32) for p in (p1, p2))
    assert not torch.allclose(b1(b1.heavy_coords(pose)), b2(b2.heavy_coords(pose)))

    def f32(n):
        return torch.arange(n, dtype=_F32, device=torch_device)

    raw = f32(8)
    ps._trust_default_tables = True
    k1 = ps._add(raw, slot=("test", 0))
    raw.add_(1.0)
    assert ps._add(raw, slot=("test", 0)) != k1
    with torch.inference_mode():
        ki = ps._add(f32(8), slot=("test", 1))
    assert ki == k1 and not ps._tables[ki].is_inference()

    def chk(t, slot):
        ps._trust_default_tables = True
        ka = ps._add(t, slot=slot)
        assert ps._add(t, slot=slot) == ka
        ps._trust_default_tables = False
        assert ps._add(t, slot=slot) == ka

    st = f32(6)[::3][:1]
    assert st.shape == (1,) and st.stride() == (3,)
    chk(st, ("strided", 0))
    if torch_device.type == "cpu":
        sh = torch.from_numpy(np.arange(16, dtype=np.float32)[1:])[1:]
        assert sh.storage_offset() * sh.element_size() == 4
        chk(sh, ("shifted", 0))


def test_default_table_cache_detects_cross_wrapper_shared_storage_edits(torch_device):
    pose = _seq_pose("ASL", torch_device)
    bb = _bound(pose, dtype=_F32)
    h = bb.heavy_coords(pose)
    s0, pub = bb(h), _whole(pose)
    tgt = _term_module(pub, "BackboneTorsion").term_parameters[9]
    saved = tgt.detach().clone()
    try:
        with torch.no_grad():
            tgt.add_(10.0)
        ep = _plan(pose)
        ed = ep.bind(dtype=_F32)(h)
        assert not torch.allclose(ed, s0)
        cm = etp._BoundCoordinates(ep._state, ep._parameters(None, torch_device))
        assert torch.allclose(ed, pub(cm.complete(h)), atol=1e-4)
        tgt.data.add_(5.0)
        assert not torch.allclose(_bound(pose, dtype=_F32)(h), ed)
    finally:
        with torch.no_grad():
            tgt.copy_(saved)


@pytest.mark.parametrize(
    "make_alias",
    [
        lambda p: p,
        lambda p: p.to("cpu"),
        copy.copy,
        lambda p: pickle.loads(ForkingPickler.dumps(p)),
    ],
)
def test_inline_plan_and_aliases_verify_tables_on_bind(make_alias):
    plan = _plan(_seq_pose("ASL"))
    alias = make_alias(plan)
    b = alias.bind(dtype=_F32)
    with torch.no_grad():
        _term_module(b.scorer, "BackboneTorsion").term_parameters[9].add_(10.0)
    for tgt in (plan, alias) if alias is not plan else (plan,):
        with pytest.raises(ValueError, match="Corrupt shared scoring tensor"):
            tgt.bind(dtype=_F32)


def test_default_table_cache_hits_on_warm_cpu_export():
    pose, hb, real = _seq_pose("ASL"), [], etp.array_sha256_key

    def chash(arr):
        hb.append(arr.nbytes)
        return real(arr)

    _plan(pose)
    with patch.object(etp, "array_sha256_key", side_effect=chash):
        assert _plan(pose) is not None and sum(hb) < 4096


@attr.s(frozen=True, slots=True)
class _SlottedParameterDatabase(tmol.ParameterDatabase):
    label: str = attr.ib(default="custom")


def test_default_scorer_cache_respects_default_dtype_and_releases_replaced_db():
    def dsc(p=None):
        p = _seq_pose("ASL") if p is None else p
        return EnergyTensorPlan._module_cls._default_scorer(
            backend_for_pose(p), "beta2016", torch.device("cpu")
        )

    def unp(o):
        return pickle.loads(pickle.dumps(o, protocol=5))

    scs = {}
    for dt in (_F32, _F64):
        with _default_dtype(dt):
            p = _seq_pose("ASL")
            scs[dt], pl = dsc(p), _plan(p)
            assert (
                pl._state["inline_tables"][pl._state["scoring"]["weights"][1]].dtype
                == _F32
            )
    assert scs[_F64] is not scs[_F32]
    with _default_dtype(_F32):
        assert dsc() is scs[_F32]

    db = tmol.ParameterDatabase.get_default()
    res, cdb = unp(db), copy.copy(db)
    assert res.chemical is not None and res.scoring is not None
    sub = _SlottedParameterDatabase(
        scoring=db.scoring, chemical=db.chemical, label="slotted-tag"
    )
    object.__setattr__(sub, "_default_plan_scorers", {"k": object()})
    clones = (copy.copy(sub), copy.deepcopy(sub), unp(sub))
    assert all("_default_plan_scorers" not in o.__dict__ for o in (res, cdb, *clones))
    assert all(c.label == "slotted-tag" for c in clones)

    prev = tmol.ParameterDatabase.__dict__.get("_default")
    alt = tmol.ParameterDatabase._load_default()
    ref = weakref.ref(alt)
    try:
        tmol.ParameterDatabase._default = cdb
        assert dsc().param_db is cdb
        tmol.ParameterDatabase._default = alt
        assert _plan(_seq_pose("ASL")) is not None
    finally:
        tmol.ParameterDatabase._default = prev
    del alt
    gc.collect()
    assert ref() is None


def test_seal_converts_legacy_pt_shard_renamed_to_bin(tmp_path):
    pose, root = _seq_pose("ASL"), tmp_path / "legacy_store"
    EnergyTensorStore.from_poses(
        root, {"a": pose}, optimize_hydrogens=False, seal=False
    )
    sh = root / "parameter_shards" / "parameters-0-of-1.bin"
    assert is_zstd_tensor_record(sh)
    ps = ScoringTensorParameters()
    _plan(pose, ps)
    pt = tmp_path / "legacy.pt"
    ps.save(pt)
    assert not is_zstd_tensor_record(pt)
    sh.write_bytes(pt.read_bytes())
    assert not is_zstd_tensor_record(sh)
    EnergyTensorStore.seal(root)
    assert is_zstd_tensor_record(root / "parameters.bin")
    with EnergyTensorStore(root, device="cpu", dtype=_F32) as st:
        heavy = st["a"].heavy_coords(pose)
        assert torch.isfinite(st.score_batch(["a"], heavy[None])).all()
