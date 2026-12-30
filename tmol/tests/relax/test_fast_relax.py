import contextlib
import copy
import gc
import weakref

import attrs
import numpy
import pytest
import torch
from torch.testing import assert_close

import tmol
import tmol.pack._pack_rotamers as pr_mod
import tmol.relax._fast_relax as fr_mod
import tmol_core.relax as sr
from tests.scientific.execution import torch_pdb_pose
from tests.scientific.score import relax_protein, relax_score
from tmol import CartesianRelaxMinimizer, KinematicRelaxMinimizer
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.optimization._minimizers import CartesianMinimizer, CartesianSfxnNetwork
from tmol.pack import FixedAAChiSampler, IncludeCurrentSampler
from tmol.score.constraint._utility import constrain_all_ca

_MINIMIZERS = [CartesianRelaxMinimizer, KinematicRelaxMinimizer]
_REQ_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _assert_exact(a, b):
    assert_close(a, b, atol=0, rtol=0)


def _pose(pdb, dev, end=None, start=0, *, opt_h=False, mddt=0.0, **kw):
    if not opt_h:
        kw.setdefault("optimize_hydrogens", False)
        if mddt is not None:
            kw.setdefault("missing_density_distance_threshold", mddt)
    return tmol.pose_stack_from_file(
        pdb, device=dev, residue_start=start, residue_end=end, **kw
    )


def _sfxn(db, dev, *, cst=None):
    sf = relax_score(tmol, db, dev)
    if cst is not None:
        sf.set_weight(tmol.ScoreType.constraint, cst)
    return sf


def _pose_sfxn(pdb, db, dev, end=None, *, opt_h=False, cst=None):
    return _pose(pdb, dev, end, opt_h=opt_h), _sfxn(db, dev, cst=cst)


def _stack(poses, dev):
    return tmol.PoseStackBuilder.from_poses(poses, device=dev)


def _relax_prot(ps, sf, minimizer):
    relax_protein(
        tmol,
        ps,
        sf,
        minimizer=minimizer,
        packer_palette=tmol.PackerPalette(),
        verbose=True,
    )


def _need_cuda(dev):
    if dev == torch.device("cpu"):
        pytest.skip("CUDA only test")


@contextlib.contextmanager
def _single_thread():
    orig = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(orig)


def _relax(pose, sf, *, num_repeats=1, seed=0, **kw):
    return tmol.fast_relax(pose, sf, num_repeats=num_repeats, seed=seed, **kw)


def _score(sf, pose):
    return sf.render_whole_pose_scoring_module(pose)(pose.coords)


def _assert_kin_cache(km, *, cleared):
    for n in ("_default_topo_refs", "_default_move_map", "_default_fold_forest"):
        assert (getattr(km, n) is None) is cleared


def _count(mp, obj, name, *, pred=None):
    cnt, orig = [0], getattr(obj, name)

    def wrap(*a, **kw):
        if pred is None:
            cnt[0] += 1
            return orig(*a, **kw)
        r = orig(*a, **kw)
        if pred(r):
            cnt[0] += 1
        return r

    mp.setattr(obj, name, wrap)
    return cnt


class _HookedCartesianMinimizer(CartesianRelaxMinimizer):
    def __init__(self, *, before=None, after=None, **kw):
        super().__init__(**kw)
        self._before, self._after = before, after

    def __call__(self, cur, st_sc, **kw):
        if self._before is not None:
            self._before(self, cur, st_sc)
        res = super().__call__(cur, st_sc, **kw)
        if self._after is not None:
            self._after(self, cur, st_sc, res)
        return res


def _record_reuse(mp):
    cls = fr_mod._TorchRelaxExecution
    res, orig = [], cls.score_with_minimizer

    def rec(*a, **kw):
        r = orig(*a, **kw)
        res.append(r)
        return r

    mp.setattr(cls, "score_with_minimizer", staticmethod(rec))
    return res


def _reuse_vs_fresh(mp, run_once):
    rs = _record_reuse(mp)
    reused = run_once()
    mp.setattr(
        fr_mod._TorchRelaxExecution,
        "score_with_minimizer",
        staticmethod(lambda *a, **kw: None),
    )
    return rs, reused, run_once()


def _assert_reuse(rs, out_r, out_f, dev):
    assert sum(r is not None for r in rs) == 1
    atol = 1e-5 if dev.type == "cuda" else 0
    assert_close(out_r.coords, out_f.coords, atol=atol, rtol=0)
    return atol


@pytest.mark.parametrize("n_poses", [1])
def test_cart_relax_ubq(default_database, ubq_pdb, torch_device, n_poses):
    _need_cuda(torch_device)
    p = _pose(ubq_pdb, torch_device, 76)
    _relax_prot(
        _stack([p] * n_poses, torch_device),
        _sfxn(default_database, torch_device),
        CartesianRelaxMinimizer(tmol.CartesianMoveMap(), cuda_graph=True),
    )


def test_fast_relax_releases_minimizer_state_between_packing_stages(
    default_database, ubq_pdb, dun_sampler, torch_device, monkeypatch
):
    pose = _pose(ubq_pdb, torch_device, 8)
    pal, sched = tmol.PackerPalette(), [0.2, 1.0]
    okw = dict(max_iter=1, fixed_iterations=True, gradtol=0.0, atol=0.0, rtol=0.0)
    is_cuda = torch_device.type == "cuda"

    def cmem():
        torch.cuda.synchronize(torch_device)
        return torch.cuda.memory_allocated(torch_device)

    def task_op(task):
        task.restrict_to_repacking()
        for s in (dun_sampler, FixedAAChiSampler(), IncludeCurrentSampler()):
            task.add_conformer_sampler(s)

    ref_c = []

    class RecMin:
        def __init__(self, rel):
            self.minimizer, self.rel = CartesianMinimizer(cuda_graph=is_cuda), rel
            self.es, self.gs, self.allocs, self.nrefs, self.orefs = [], [], [], [], []

        def __call__(self, cur, sf, *, verbose):
            res = self.minimizer(cur, sf, optimizer_kwargs=okw)
            net = self.minimizer.network
            self.nrefs.append(weakref.ref(net))
            self.orefs.append(weakref.ref(self.minimizer.optimizer))
            mc = net.masked_coords.detach().clone()
            st = len(self.es)
            if st == len(ref_c):
                ref_c.append(mc.clone())
            with torch.no_grad():
                net.masked_coords.copy_(ref_c[st])
            net.zero_grad()
            e = net()
            e.sum().backward()
            self.es.append(e.detach().clone())
            self.gs.append(net.masked_coords.grad.detach().clone())
            with torch.no_grad():
                net.masked_coords.copy_(mc)
            return res

        def release_retained_state(self):
            if not self.rel:
                return
            self.minimizer.release_retained_state()
            if is_cuda:
                self.allocs.append(cmem())

    orig_pack = fr_mod.pack_rotamers

    def run(rel):
        asns, pallocs = [], []

        def rec_pack(cur, sf, task, verbose=False):
            if is_cuda:
                pallocs.append(cmem())
            pk = orig_pack(cur, sf, task, verbose=verbose)
            asns.append(
                (pk.block_type_ind.detach().clone(), pk.coords.detach().clone())
            )
            return pk

        monkeypatch.setattr(fr_mod, "pack_rotamers", rec_pack)
        m = RecMin(rel)
        torch.manual_seed(742)
        res = tmol.fast_relax(
            pose,
            _sfxn(default_database, torch_device),
            minimizer=m,
            packer_palette=pal,
            task_operations=[task_op],
            num_repeats=1,
            schedule=sched,
        )
        return res, asns, m, pallocs

    with _single_thread():
        ret_r, ret_a, ret_m, _ = run(False)
        ret_m.minimizer.release_retained_state()
        rel_r, rel_a, rel_m, pallocs = run(True)

    atol = 1e-6 if is_cuda else 0
    assert_close(rel_r.coords, ret_r.coords, rtol=0, atol=atol)
    assert len(rel_a) == len(ret_a) == len(sched)
    for a, b in zip(rel_a, ret_a):
        _assert_exact(a[0], b[0])
        assert_close(a[1], b[1], rtol=0, atol=atol)
    for a, b in zip(rel_m.es, ret_m.es):
        assert_close(a, b, rtol=1e-6, atol=1e-6)
    for a, b in zip(rel_m.gs, ret_m.gs):
        assert_close(a, b, rtol=1e-5, atol=1e-5)
    assert rel_m.minimizer.network is None and rel_m.minimizer.optimizer is None
    assert all(r() is None for r in (*rel_m.nrefs, *rel_m.orefs))
    if is_cuda:
        assert len(pallocs) == len(rel_m.allocs) == len(sched)
        for al in (pallocs, rel_m.allocs):
            assert max(al) - min(al) < 2 * 1024**2, al


@pytest.mark.parametrize("n_poses", [1])
def test_fast_relax_pertuz(
    default_database, erbb2_and_pertuzumab_pdb, torch_device, n_poses
):
    _need_cuda(torch_device)
    n0 = 563 - 9
    nc = torch.zeros(
        (1, n0 + 1 + 214 + 216 + 6, 2), dtype=torch.bool, device=torch_device
    )
    nc[0, 100, 1] = nc[0, 101, 0] = True
    p = _pose(erbb2_and_pertuzumab_pdb, torch_device, start=None, res_not_connected=nc)
    ps = _stack([p] * n_poses, torch_device)
    sf = _sfxn(default_database, torch_device)
    et = tmol.EdgeType
    edges = numpy.array(
        [
            [et.root_jump, -1, 0, 0],
            [et.polymer, 0, 100, 0],
            [et.jump, 0, 101, 0],
            [et.polymer, 101, n0, 0],
            [et.jump, 0, n0 + 1, 1],
            [et.jump, 0, n0 + 215, 2],
            [et.polymer, n0 + 1, n0 + 214, 0],
            [et.polymer, n0 + 215, n0 + 214 + 216 + 6, 0],
        ],
        dtype=numpy.int32,
    )
    ff = tmol.FoldForest.from_edges(
        numpy.tile(edges, (n_poses, 1, 1)).reshape(n_poses, -1, 4)
    )
    mm = tmol.MoveMap.from_pose_stack(ps)
    pidx = torch.arange(n_poses, dtype=torch.int64, device=torch_device)
    for j in (1, 2):
        mm.set_move_all_jump_dofs_for_jump(pidx, j)
    mm.move_all_named_torsions = True
    _relax_prot(ps, sf, KinematicRelaxMinimizer(fold_forest=ff, move_map=mm))


def test_fast_relax_for_different_shapes(
    ubq_pdb, erbb2_and_pertuzumab_pdb, default_database, torch_device
):
    _need_cuda(torch_device)
    nc = torch.zeros((1, 40, 2), dtype=torch.bool, device=torch_device)
    nc[0, 0, 0] = nc[0, 39, 1] = True
    ps = _stack(
        [
            _pose(ubq_pdb, torch_device, 50, 10, res_not_connected=nc),
            _pose(ubq_pdb, torch_device),
            _pose(erbb2_and_pertuzumab_pdb, torch_device, start=None),
        ],
        torch_device,
    )
    mm = tmol.MoveMap.from_pose_stack(ps)
    mm.move_all_jumps = mm.move_all_named_torsions = True
    sf = _sfxn(default_database, torch_device)
    ff = tmol.FoldForest.reasonable_fold_forest(ps)
    _relax_prot(ps, sf, KinematicRelaxMinimizer(fold_forest=ff, move_map=mm))


def test_fast_relax_retains_zero_weight_terms_and_cuda_imposition(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = constrain_all_ca(_pose(ubq_pdb, torch_device, 20, opt_h=True))
    sf = _sfxn(default_database, torch_device, cst=1.0)
    assert not sf._retain_zero_weight_terms
    builds = _count(monkeypatch, CartesianSfxnNetwork, "__init__")
    sched = (
        dict(fa_rep_pack_frac=0.1, fa_rep_min_frac=0.2, cst_frac=1.0, min_rtol=1e-2),
        dict(fa_rep_pack_frac=0.5, fa_rep_min_frac=1.0, cst_frac=0.0, min_rtol=1e-2),
    )
    out = _relax(pose, sf, num_repeats=2, schedule=sched, release_between_stages=False)
    assert (
        builds[0] == 1
        and not sf._retain_zero_weight_terms
        and torch.isfinite(out.coords).all()
    )

    if torch_device.type == "cuda":
        task = tmol.PackerTask(pose, tmol.PackerPalette())
        sr.default_relax_task_operation(pose, sf)(task)
        fn = "_impose_top_rotamer_assignments_cuda_same_types"
        hits = _count(monkeypatch, pr_mod, fn, pred=lambda r: r is not None)
        fast = tmol.pack_rotamers(pose, sf, task, seed=0)
        assert hits[0] == 1
        monkeypatch.setattr(pr_mod, fn, lambda *a, **kw: None)
        ref = tmol.pack_rotamers(pose, sf, task, seed=0)
        for f in ("block_type_ind", "block_coord_offset", "coords"):
            _assert_exact(getattr(fast, f), getattr(ref, f))


@_REQ_CUDA
def test_cold_relax_reuses_graph_across_weight_ramp(ubq_pdb):
    dev = torch.device("cuda")
    pose, sc = _pose(ubq_pdb, dev, 20, opt_h=True), tmol.beta2016_score_function(
        device=dev
    )
    caps = []

    def after(m, _c, _s, _r):
        mod = m.minimizer.network.whole_pose_scoring_module
        caps.append(
            (mod._whole_pose_plan._last_vg[1][0], mod.weights, mod.weights.clone())
        )

    stream = torch.cuda.current_stream()
    hook = _HookedCartesianMinimizer(
        before=lambda *_: gc.collect(), after=after, max_iter=3
    )
    res = _relax(pose, sc, minimizer=hook, release_between_stages=False)
    gc.collect()
    assert torch.cuda.current_stream() == stream
    assert torch.isfinite(res.coords).all() and len(caps) == 4
    g0, w0, init = caps[0]
    for g, w, snap in caps[1:]:
        assert g is g0 and w is w0
        assert torch.count_nonzero(snap != init) == 1


def test_fast_relax_ramp_constraints_option(ubq_pdb, default_database, torch_device):
    cases = (
        (True, True, [1.0, 0.5, 0.0, 0.0]),
        (True, False, [1.0, 1.0, 1.0, 1.0]),
        (False, False, [0.0, 0.0, 0.0, 0.0]),
    )
    scheds = [
        sr._normalize_schedule(
            sr.DEFAULT_RELAX_SCHEDULE, constrain=cst, ramp_constraints=ramp
        )
        for cst, ramp, _ in cases
    ]
    for sched, (_, _, exp) in zip(scheds, cases, strict=True):
        assert [step[2] for step in sched] == exp

    pose = constrain_all_ca(_pose(ubq_pdb, torch_device, 15, opt_h=True))
    sf = _sfxn(default_database, torch_device, cst=2.0)
    for ramp, exp in ((False, [2.0, 2.0, 2.0, 2.0]), (True, [2.0, 1.0, 0.0, 0.0])):
        seen = []
        hook = _HookedCartesianMinimizer(
            before=lambda _m, _c, s: seen.append(
                float(s.get_weight(tmol.ScoreType.constraint))
            ),
            max_iter=2,
        )
        _relax(pose, sf, minimizer=hook, ramp_constraints=ramp)
        assert seen == exp


def test_relax_minimizer_forwards_options_and_rejects_unknown(
    ubq_pdb, default_database, torch_device
):
    pose, sf = _pose_sfxn(ubq_pdb, default_database, torch_device, 15, opt_h=True)
    for cls in _MINIMIZERS:
        with pytest.raises(TypeError, match="unexpected option"):
            cls(bogus_option=1)(pose, sf)

    called = False

    class TrackingLBFGS(LBFGS_Armijo):
        def __init__(self, *a, **kw):
            nonlocal called
            called = True
            super().__init__(*a, **kw)

    mov = torch.ones(pose.block_type_ind.shape, dtype=torch.bool, device=torch_device)
    km = KinematicRelaxMinimizer(
        kin_dtype=torch.float64,
        movable_blocks=mov,
        optimizer_cls=TrackingLBFGS,
        max_iter=2,
    )
    out = km(pose, sf)
    assert called
    assert km.minimizer.movable_blocks is mov
    assert km.minimizer.kin_dtype == km.minimizer.network.kin_dtype == torch.float64
    assert torch.isfinite(out.coords).all()


@_REQ_CUDA
@pytest.mark.parametrize("minimizer_cls", _MINIMIZERS)
def test_fast_relax_outer_graph_capture_count_and_release(
    ubq_pdb, minimizer_cls, monkeypatch
):
    dev = torch.device("cuda")
    pose, sf = _pose(ubq_pdb, dev, 15, opt_h=True), tmol.beta2016_score_function(
        device=dev
    )
    caps = _count(monkeypatch, torch.cuda.CUDAGraph, "capture_begin")

    def run(cg, rel):
        caps[0] = 0
        m = minimizer_cls(cuda_graph=cg)
        return m, _relax(pose, sf, minimizer=m, release_between_stages=rel), caps[0]

    cm, out_c, n_c = run(True, False)
    _, out_r, n_r = run(True, True)
    _, out_e, _ = run(False, True)
    assert n_c == 1 and n_r == 4
    _assert_exact(out_c.coords, out_r.coords)
    _assert_exact(out_c.coords, out_e.coords)

    opt = cm.minimizer._lbfgs_factory.optimizer
    assert opt is not None and opt._outer_graph_cache is not None
    if minimizer_cls is KinematicRelaxMinimizer:
        _assert_kin_cache(cm, cleared=False)
    cm.release_retained_state()
    assert opt._outer_graph_cache is None
    if minimizer_cls is KinematicRelaxMinimizer:
        _assert_kin_cache(cm, cleared=True)


def test_kinematic_relax_minimizer_invalidates_default_fold_forest_on_chain_id_change(
    dna_pdb, default_database, torch_device
):
    pose, sf = torch_pdb_pose(dna_pdb, torch_device), _sfxn(
        default_database, torch_device
    )
    km = KinematicRelaxMinimizer(max_iter=1, cuda_graph=False)
    km(pose, sf)
    ff2 = km._default_fold_forest
    assert ff2 is not None
    p1 = attrs.evolve(pose, chain_id=torch.zeros_like(pose.chain_id))
    km(p1, sf)
    ff1 = km._default_fold_forest
    assert ff1 is not None and ff1 is not ff2
    numpy.testing.assert_array_equal(
        ff1.edges, tmol.FoldForest.reasonable_fold_forest(p1).edges
    )
    assert not numpy.array_equal(ff1.edges, ff2.edges)
    km.release_retained_state()
    _assert_kin_cache(km, cleared=True)


@pytest.mark.parametrize("minimizer_cls", _MINIMIZERS)
def test_relax_minimizers_work_with_torch_lbfgs(
    ubq_pdb, default_database, torch_device, minimizer_cls
):
    pose, sf = _pose_sfxn(ubq_pdb, default_database, torch_device, 15, opt_h=True)
    out = minimizer_cls(optimizer_cls=torch.optim.LBFGS, max_iter=1)(
        pose, sf, rtol=0.01
    )
    assert torch.isfinite(out.coords).all()


def test_fast_relax_zero_repeats_returns_clone_and_validates(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose, sf = _pose_sfxn(ubq_pdb, default_database, torch_device, 12, opt_h=True)

    def fail(*_a, **_kw):
        raise AssertionError("num_repeats=0 must not score, pack, or minimize")

    monkeypatch.setattr(sf, "render_whole_pose_scoring_module", fail)
    monkeypatch.setattr(fr_mod, "pack_rotamers", fail)
    with pytest.raises(ValueError, match="at least one step"):
        tmol.fast_relax(pose, sf, num_repeats=0, schedule=[])
    with pytest.warns(UserWarning, match="not 1.0"):
        out = tmol.fast_relax(pose, sf, num_repeats=0, schedule=[0.5])
    assert out is not pose and out.coords is not pose.coords
    _assert_exact(out.coords, pose.coords)
    _assert_exact(out.block_type_ind, pose.block_type_ind)


@pytest.mark.parametrize("minimizer_cls", _MINIMIZERS)
@pytest.mark.parametrize("release_between_stages", [True, False])
@pytest.mark.parametrize("with_constraints", [False, True])
def test_fast_relax_minimizer_score_reuse_matches_fresh_scoring(
    ubq_pdb,
    default_database,
    torch_device,
    monkeypatch,
    minimizer_cls,
    release_between_stages,
    with_constraints,
):
    pose = _pose(ubq_pdb, torch_device, 76, 60)
    sf = _sfxn(default_database, torch_device, cst=1.0 if with_constraints else None)
    if with_constraints:
        pose = constrain_all_ca(pose)
    sched = [
        dict(fa_rep_pack_frac=0.1, fa_rep_min_frac=0.2, min_rtol=1e-2),
        dict(fa_rep_pack_frac=0.5, fa_rep_min_frac=1.0, min_rtol=1e-2),
    ]

    def run_once():
        m = minimizer_cls(max_iter=3, cuda_graph=torch_device.type == "cuda")
        return _relax(
            pose,
            sf,
            minimizer=m,
            schedule=sched,
            ramp_constraints=with_constraints,
            release_between_stages=release_between_stages,
        )

    with _single_thread():
        rs, out_r, out_f = _reuse_vs_fresh(monkeypatch, run_once)
    atol = _assert_reuse(rs, out_r, out_f, torch_device)
    _assert_exact(out_r.block_type_ind, out_f.block_type_ind)
    with torch.no_grad():
        assert_close(_score(sf, out_r), _score(sf, out_f), atol=atol, rtol=0)


def test_fast_relax_skips_minimizer_score_reuse_with_movable_blocks(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose, sf = _pose_sfxn(ubq_pdb, default_database, torch_device, 15)
    mov = torch.zeros(pose.block_type_ind.shape, dtype=torch.bool, device=torch_device)
    mov[0, :5] = True
    rs = _record_reuse(monkeypatch)
    m = KinematicRelaxMinimizer(movable_blocks=mov, max_iter=2, cuda_graph=False)
    sched = [dict(fa_rep_pack_frac=0.5, fa_rep_min_frac=1.0, min_rtol=1e-2)]
    out = _relax(pose, sf, minimizer=m, schedule=sched, release_between_stages=True)
    assert rs == [None] and torch.isfinite(out.coords).all()


def test_fast_relax_rescores_when_release_retained_state_overridden(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose, sf = _pose_sfxn(ubq_pdb, default_database, torch_device, 12)
    init = _score(sf, pose)

    class CorruptMin(CartesianRelaxMinimizer):
        def __call__(self, cur, st_sc, **kw):
            self._last = super().__call__(cur, st_sc, **kw)
            return self._last

        def release_retained_state(self):
            self._last.coords.zero_()
            super().release_retained_state()

    rs = _record_reuse(monkeypatch)
    m = CorruptMin(max_iter=2, cuda_graph=False)
    out = _relax(pose, sf, minimizer=m, schedule=[1.0], release_between_stages=True)
    assert rs == [None] and torch.all(_score(sf, out) <= init)
    _assert_exact(out.coords, pose.coords)


def test_accept_best_recovers_nonfinite_score(ubq_pdb, torch_device):
    best = _pose(ubq_pdb, torch_device, 10, mddt=None)
    cand, sc = best.replace(coords=best.coords + 1), best.coords.new_tensor([-10.0])
    for inv in (float("nan"), float("inf"), -float("inf")):
        w, r = sr.accept_best(
            None, best, sc.new_tensor([inv]), cand, candidate_score=sc
        )
        assert torch.equal(r, sc) and torch.equal(w.coords, cand.coords)


def test_accept_best_rejects_nonfinite_candidates_in_batch(ubq_pdb, torch_device):
    best = _stack([_pose(ubq_pdb, torch_device, 10, mddt=None)] * 5, torch_device)
    cand, scs = best.replace(coords=best.coords + 1), best.coords.new_tensor(
        [-10.0] * 5
    )
    props = scs.new_tensor([-float("inf"), -11, float("inf"), -9, float("nan")])
    w, r = sr.accept_best(None, best, scs, cand, candidate_score=props)
    assert torch.equal(r, scs.new_tensor([-10, -11, -10, -10, -10]))
    exp = best.coords.clone()
    exp[1] = cand.coords[1]
    assert torch.equal(w.coords, exp)


def test_accept_best_all_winners_preserves_grad_ownership_and_constraints(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    best = _pose(ubq_pdb, torch_device, 10)
    cc = best.coords.detach().clone().requires_grad_(True)
    cand = best.replace(
        coords=cc,
        block_type_ind=best.block_type_ind.clone(),
        block_coord_offset=best.block_coord_offset.clone(),
        pdb_info=copy.deepcopy(best.pdb_info),
    )
    sf = _sfxn(default_database, torch_device)
    bs, cs = (best.coords.new_tensor([v]) for v in (10.0, 1.0))
    w, ws = sr.accept_best(sf, best, bs, cand, candidate_score=cs)
    _assert_exact(ws, cs)
    assert w.coords.requires_grad
    w.coords.sum().backward()
    assert cc.grad is not None
    _assert_exact(cc.grad, torch.ones_like(cc))

    fs = ("coords", "block_type_ind", "block_coord_offset")
    for f in (*fs, "pdb_info"):
        assert getattr(w, f) is not getattr(cand, f)
    orig = (
        w.coords.detach().clone(),
        w.block_type_ind.clone(),
        w.block_coord_offset.clone(),
    )
    obf = w.pdb_info.atom_b_factor.copy()
    with torch.no_grad():
        cand.coords.add_(5.0)
        cand.block_type_ind.fill_(0)
        cand.block_coord_offset.fill_(0)
    cand.pdb_info.atom_b_factor.fill(99.0)
    _assert_exact((w.coords.detach(), w.block_type_ind, w.block_coord_offset), orig)
    numpy.testing.assert_array_equal(w.pdb_info.atom_b_factor, obf)

    ccand = constrain_all_ca(best.clone_sharing_topology())
    assert best.constraint_set is None and ccand.constraint_set is not None
    monkeypatch.setattr(type(sr.backend_for_pose(best)), "is_mutable", False)
    iw, _ = sr.accept_best(sf, best, bs, ccand, candidate_score=cs)
    assert iw.constraint_set is ccand.constraint_set


def test_fast_relax_reactivates_removed_fa_ljrep_term(
    ubq_pdb, default_database, torch_device
):
    pose, sf = _pose_sfxn(ubq_pdb, default_database, torch_device, 10)
    rep = tmol.ScoreType.fa_ljrep
    sf.remove_term_for_score_type(rep)
    assert float(
        sf.get_weight(rep)
    ) != 0.0 and not sf.score_type_covered_by_contained_term(rep)
    seen = []
    hook = _HookedCartesianMinimizer(
        before=lambda _m, _c, s: seen.append(
            s.score_type_covered_by_contained_term(rep)
        ),
        max_iter=1,
        cuda_graph=False,
    )
    out = _relax(pose, sf, minimizer=hook, schedule=[1.0])
    assert seen == [True] and torch.isfinite(out.coords).all()
    assert not sf.score_type_covered_by_contained_term(rep)


def test_fast_relax_handles_inference_tensors_and_tensor_options(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose, sf = _pose_sfxn(ubq_pdb, default_database, torch_device, 10)

    def vec(v):
        return torch.tensor(v, device=torch_device)

    sf.set_option("custom_vec", vec([1.0, 2.0]))
    sf.set_option("custom_np", numpy.array([3.0, 4.0]))
    rs = _record_reuse(monkeypatch)
    m = CartesianRelaxMinimizer(max_iter=2, cuda_graph=False)
    out = _relax(pose, sf, minimizer=m, schedule=[1.0], release_between_stages=True)
    assert sum(r is not None for r in rs) == 1 and torch.isfinite(out.coords).all()
    assert not fr_mod._options_equal({"a": vec([1.0, 2.0])}, {"a": vec([1.0, 3.0])})

    saw_inf = []

    def noop(cur, st_sc, **kw):
        saw_inf.append(st_sc._weights.is_inference())
        return cur

    with torch.inference_mode():
        assert fr_mod._tensor_version(torch.zeros(1, device=torch_device)) is None
        isf = _sfxn(default_database, torch_device)
        isf.set_option("inf_vec", vec([1.0, 2.0]))
        iout = _relax(pose, isf, minimizer=noop, schedule=[0.5, 1.0])
        assert saw_inf == [False, False] and torch.isfinite(iout.coords).all()


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_fast_relax_score_with_minimizer_matches_caller_grad_mode(
    ubq_pdb, default_database, torch_device, monkeypatch, grad_enabled
):
    pose = _pose(ubq_pdb, torch_device, 10)
    seen = []

    def grad_cst(atoms, params):
        en = torch.is_grad_enabled()
        seen.append(en)
        d = torch.linalg.norm(atoms[:, 0] - atoms[:, 1], dim=-1)
        return (d - params[:, 0]) ** 2 + (100.0 if en else 0.0)

    cs = tmol.ConstraintSet.create_empty(n_poses=pose.n_poses, device=torch_device)
    ats = torch.tensor([[[0, 0, 0], [0, 1, 0]]], dtype=torch.int32, device=torch_device)
    prs = torch.tensor([[3.8]], dtype=torch.float32, device=torch_device)
    pose = pose.replace(constraint_set=cs.add_constraints(grad_cst, ats, prs))
    sf = _sfxn(default_database, torch_device, cst=1.0)

    class GradMin(CartesianRelaxMinimizer):
        def __call__(self, cur, st_sc, **kw):
            with torch.enable_grad():
                return super().__call__(cur, st_sc, **kw)

    def run_once():
        seen.clear()
        m = GradMin(max_iter=2, cuda_graph=False)
        out = _relax(
            pose,
            sf,
            minimizer=m,
            schedule=[1.0],
            ramp_constraints=False,
            release_between_stages=True,
        )
        return out, seen[-1]

    with torch.set_grad_enabled(grad_enabled):
        rs, (out_r, rm), (out_f, fm) = _reuse_vs_fresh(monkeypatch, run_once)
    _assert_reuse(rs, out_r, out_f, torch_device)
    assert rm is grad_enabled and fm is grad_enabled
