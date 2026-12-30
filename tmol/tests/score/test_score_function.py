from contextlib import contextmanager
import gc
import os
import subprocess
import sys
import threading
import weakref

import attr
import pytest
import torch
from torch.testing import assert_close

import tmol
from tests.scientific.pose import pdb_fragment
from tmol import PoseStackBuilder, ScoreFunction, ScoreType
from tmol._load_ext import _load_bridge
from tmol.pack import PreparedOptHTask
from tmol.score import HBondEnergyTerm, _score_function as sf_mod
from tmol.score._mps_offload import WHOLE_POSE_SCORE_TYPES, OffloadPlan
from tmol.score._standard_terms import LKBallEnergyTerm, _lk_ball_args, _water_inputs
from tmol.score.common._scoring_module import (
    ZeroTermPoseScoringModule,
    _coordinate_independent_score,
)


def _separate_unweighted(sc, c):
    return torch.cat([t(c) for t in sc.term_modules], dim=0)


def _leaf(c, *, req=True):
    return c.detach().clone().requires_grad_(req)


def _grad(out, inp, *a, **kw):
    return torch.autograd.grad(out, inp, *a, **kw)[0]


def _grad_sum(out, inp, **kw):
    return torch.autograd.grad(out.sum(), inp, **kw)[0]


def _score_and_grad(fn, c, *, sum_s=False, clone=True):
    x = _leaf(c) if clone else c.detach().requires_grad_(True)
    s = fn(x).sum() if sum_s else fn(x)
    return s, _grad(s, x) if sum_s else _grad_sum(s, x)


def _raises(fn, cases):
    for exc, msg, bad in cases:
        with pytest.raises(exc, match=msg):
            fn(bad)


def _ubq(pdb, dev, end=None):
    return pdb_fragment(tmol, pdb, dev, end)


def _tensor(vals, dev="cpu", dtype=None):
    return torch.tensor(vals, dtype=dtype, device=dev)


def _linspace_like(t, a, b):
    return torch.linspace(a, b, t.numel(), device=t.device, dtype=t.dtype).reshape_as(t)


def _assert_score_and_grad_close(act, exp, *, st=(1e-5, 1e-3), gt=(1e-4, 1e-3)):
    assert_close(act[0], exp[0], rtol=st[0], atol=st[1])
    assert_close(act[1], exp[1], rtol=gt[0], atol=gt[1])


def _weighted_unweighted(sc, c):
    return (sc.unweighted_scores(c) * sc.weights).sum(0)


def _req_omp():
    if "parallel backend: OpenMP" not in torch.__config__.parallel_info():
        pytest.skip("torch is not using an OpenMP runtime")


def _run_py(code, **kw):
    p = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, **kw
    )
    assert p.returncode == 0, p.stdout + p.stderr


@contextmanager
def _restore_threads():
    orig = torch.get_num_threads()
    try:
        yield
    finally:
        torch.set_num_threads(orig)


def _seq_pose(seq, dev="cpu"):
    return tmol.extended_pose_stack_from_sequences(seq, device=dev)


def _stack(poses, dev):
    return PoseStackBuilder.from_poses(poses, device=dev)


def _evolve_pbt(pose, dev, bts=None):
    pbt = pose.packed_block_types
    bts = list(pbt.active_block_types if bts is None else bts)
    cl = tmol.PackedBlockTypes.from_restype_list(
        pbt.chem_db, pbt.restype_set, bts, device=dev
    )
    return attr.evolve(pose, packed_block_types=cl)


def _req_dev(dev, kind, reason):
    if dev.type != kind:
        pytest.skip(reason)


def _score_fn(db, dev, *weights, cls=ScoreFunction):
    sf = cls(db, device=dev)
    for e in weights:
        st, w = e if isinstance(e, tuple) else (e, 1.0)
        sf.set_weight(ScoreType[st] if isinstance(st, str) else st, w)
    return sf


def _beta2016(dev, db=None, *, memoized=True):
    fn = tmol.beta2016_score_function if memoized else tmol.score._non_memoized_beta2016
    return fn(device=dev) if db is None else fn(device=dev, param_db=db)


def _render(sf, pose, **kw):
    return sf.render_whole_pose_scoring_module(pose, **kw)


def _render_beta2016(pose, *, dev=None, db=None, memoized=True, **kw):
    return _render(
        _beta2016(pose.device if dev is None else dev, db, memoized=memoized),
        pose,
        **kw,
    )


def _score_wp(sf, pose, c=None):
    return _render(sf, pose)(pose.coords if c is None else c)


def _load(path, dev, **kw):
    return tmol.pose_stack_from_file(path, device=dev, optimize_hydrogens=False, **kw)


def _sized(sys_sz, n, dev):
    return _load(sys_sz[n], dev, missing_density_distance_threshold=0.0)


def _term(mods, name):
    return next(t for t in mods if t.classname == name)


def _check_sep_w(sc, c, *, sep_first=False):
    def sep(x):
        return (_separate_unweighted(sc, x) * sc.weights).sum(dim=0)

    fns = (sep, sc) if sep_first else (sc, sep)
    c0, c1 = _leaf(c), _leaf(c)
    s0, s1 = fns[0](c0), fns[1](c1)
    g0, g1 = _grad_sum(s0, c0), _grad_sum(s1, c1)
    act, exp = ((c1, s1, g1), (s0, g0)) if sep_first else ((c0, s0, g0), (s1, g1))
    _assert_score_and_grad_close(act[1:], exp, st=(3e-5, 2e-3), gt=(5e-5, 5e-5))
    return act


class _QuadTerm(torch.nn.Module):
    def __init__(self, scale, *, trainable=False, constant=False, record=False):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(scale)) if trainable else scale
        self.constant, self.record, self.calls = constant, record, []

    def forward(self, c):
        if self.record:
            row = (
                threading.get_ident(),
                torch.is_grad_enabled(),
                torch.is_inference_mode_enabled(),
            )
            self.calls.append(row)
        if self.constant:
            return torch.ones((1, 1), dtype=c.dtype, device=c.device)
        return (self.scale * c.square().sum()).reshape(1, 1)


def _rot_sc(w, terms, dev="cpu", *, cls=sf_mod.RotamerScoringModule):
    return cls(w if torch.is_tensor(w) else _tensor(w, dev), terms)


def _quad_sc(scales, *, extra=(), **kw):
    terms = [_QuadTerm(s, **kw) for s in scales] + list(extra)
    return sf_mod.WholePoseScoringModule(torch.ones(len(terms)), terms), terms


class _SparseTerm(torch.nn.Module):
    def __init__(self, scores=None, indices=None, **kw):
        super().__init__()
        self.scores, self.indices = scores, indices
        self.n_poses, self.n_rots = kw.pop("n_poses", 1), kw.pop("n_rots", 3)
        self.barrier = kw.pop("barrier", None)
        if kw.pop("include_n_score_types", False):
            self.n_score_types = scores.shape[0]
        self.__dict__.update(kw)

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.barrier is not None:
            self.barrier.wait()
        vals = c.reshape(1, 1) if self.scores is None else self.scores * c
        idx = self.indices
        return vals, torch.zeros((3, 1), dtype=torch.int32) if idx is None else idx


def _consume_pages(sc, topo, *, shape=None):
    n = 0
    pages = sc._iter_weighted_sparse_entries(
        torch.zeros((1, 3)), retain_shared_dispatch=False, topology_only=topo
    )
    for _, idx, vals in pages:
        if shape is not None:
            assert idx.shape == shape
        assert vals.numel() == (0 if topo else 2)
        n += 1
        del idx, vals
    return n


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_hbond_and_lk_ball_calls_match_rendered_terms(
    ubq_pdb, default_database, torch_device, dtype
):
    pose = _ubq(ubq_pdb, torch_device, 10)
    sf = _score_fn(default_database, torch_device, "hbond", "lk_ball")
    sf.pre_work_initialization(pose)
    pbt, c = pose.packed_block_types, pose.coords.to(dtype)
    for term in sf.all_terms():
        mod = _render(term, pose)
        common = (c.reshape(-1, 3), *mod.common_parameters)
        args = (pose, pbt.hbpbt_params)
        if term.class_name() == "LKBall":
            args = (*args, pbt.lk_ball_params)
        call, exp = term.get_pose_score_term_function(), mod(c)
        for attrs in (args, term.get_score_term_attributes(pose)):
            scores, _ = call(*common, *attrs, False, mod._empty_block_neighbors)
            assert_close(scores, exp)


def test_custom_hbond_pose_call_is_preserved(ubq_pdb, default_database, torch_device):
    class Shifted(HBondEnergyTerm):
        def pose_score_hbond(self, *args):
            scores, grad = super().pose_score_hbond(*args)
            return scores + 7, grad

    pose = _ubq(ubq_pdb, torch_device, 10)
    terms = [
        cls(default_database, device=torch_device) for cls in (HBondEnergyTerm, Shifted)
    ]
    for t in terms:
        t.setup_packed_block_types(pose.packed_block_types)
        t.setup_poses(pose)
    exp, act = (_render(t, pose)(pose.coords) for t in terms)
    assert_close(act, exp + 7)


def test_rendered_pair_tables_are_independent(ubq_pdb, default_database, torch_device):
    pose = _ubq(ubq_pdb, torch_device, 10)
    sf = _score_fn(
        default_database, torch_device, "fa_ljatr", "fa_elec", "hbond", "lk_ball"
    )
    sf.pre_work_initialization(pose)
    for t in sf.all_terms():
        a, b = _render(t, pose), _render(t, pose)
        for x, y in zip(a.term_parameters, b.term_parameters, strict=True):
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                assert_close(x, y, equal_nan=True)
                assert not x.is_set_to(y)


def test_shared_block_neighbors_preserve_scores_and_gradients(ubq_pdb, torch_device):
    pose = _ubq(ubq_pdb, torch_device)
    sc = _render_beta2016(pose, dev=torch_device)
    legacy = _score_and_grad(lambda x: _separate_unweighted(sc, x), pose.coords)
    c = _leaf(pose.coords)
    nbrs = sc._build_shared_block_neighbors(c)
    assert nbrs is not None and nbrs.dtype == torch.int32 and nbrs.ndim == 1
    assert 0 <= int(nbrs[0]) < nbrs.numel()
    s = sc.unweighted_scores(c)
    assert_close((s, _grad_sum(s, c)), legacy, atol=1e-5, rtol=1e-5)


def _check_compact_subsets(ubq_pdb, dev, name, dtype, *, weighted=False):
    _req_dev(dev, "cuda", "CUDA compact interaction specialization")
    reps = 8 if name == "LKBall" else 32
    s1, s2 = _ubq(ubq_pdb, dev), _ubq(ubq_pdb, dev, 10)
    pose = _stack([s1, s2] * reps, dev)
    sc = _render_beta2016(pose, dev=dev, memoized=False)
    c = pose.coords.to(dtype).detach().requires_grad_(True)
    nbrs = sc._build_shared_block_neighbors(c)
    assert nbrs.numel() - 1 >= 32768
    sub = nbrs[1 : int(nbrs[0]) + 1 : 4].flip(0).clone()
    nbrs[0], nbrs[1 : sub.numel() + 1] = sub.numel(), sub
    comp = nbrs[: sub.numel() + 1].clone()
    assert comp.numel() - 1 < 32768
    tol = 1e-10 if dtype == torch.float64 else 1e-5
    if name == "fused":
        term = sc._execution_modules[sc._fused_ljlk_elec_module_index]
        assert term.n_valid_rots == 32 * (s1.max_n_blocks + s2.max_n_blocks)
        assert term.n_valid_rots < pose.block_type_ind.numel()
        w = (_tensor([0.7, -0.2, 0.0, 1.3], dev, dtype),) if weighted else ()
        modes = (False, True)
    else:
        term = _term(sc.term_modules, name)
        assert getattr(
            pose,
            (
                "_lk_ball_allow_split_backward"
                if name == "LKBall"
                else "_hbond_allow_split_pairs"
            ),
        )
        w, modes = (), (True,)
    for grad in modes:
        c.requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            exp = term(c, comp, *w)
            eg = _grad(exp, c, _linspace_like(exp, -1, 2)) if grad else None
            act = term(c, nbrs, *w)
            ag = _grad(act, c, _linspace_like(act, -1, 2)) if grad else None
        assert_close(act, exp, atol=tol, rtol=tol)
        if grad:
            assert_close(ag, eg, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "dtype,weighted",
    [(torch.float32, False), (torch.float32, True), (torch.float64, True)],
)
def test_fused_compact_specialization_preserves_subsets(
    ubq_pdb, torch_device, dtype, weighted
):
    _check_compact_subsets(ubq_pdb, torch_device, "fused", dtype, weighted=weighted)


@pytest.mark.parametrize(
    "dtype,reverse_neighbors,strided_neighbors",
    [
        (torch.float32, False, False),
        (torch.float32, True, False),
        (torch.float32, False, True),
        (torch.float64, True, True),
    ],
)
def test_cpu_compact_neighbors_preserve_pose_accumulation_order(
    ubq_pdb, dtype, reverse_neighbors, strided_neighbors
):
    dev = torch.device("cpu")
    a, b = _ubq(ubq_pdb, dev, 3), _ubq(ubq_pdb, dev, 5)
    pose = _stack([a, b, b, a], dev)
    sc = _render_beta2016(pose, dev=dev, memoized=False)
    pair = [
        t
        for t in sc.term_modules
        if getattr(t, "block_neighbor_cutoff", None) is not None
    ]

    def run(threads):
        torch.set_num_threads(threads)
        c = pose.coords.to(dtype=dtype).detach().requires_grad_(True)
        n = sc._build_shared_block_neighbors(c)
        if reverse_neighbors:
            k = int(n[0])
            n[1 : k + 1] = n[1 : k + 1].flip(0)
        if strided_neighbors:
            buf = n.new_empty(n.numel() * 2)
            buf[::2] = n
            n = buf[::2]
        s = torch.cat([t(c, n) for t in pair])
        up = torch.tensor([0.5, -2.0, 0.0, 3.0], dtype=dtype).expand_as(s)
        return s, _grad(s, c, up)

    with _restore_threads():
        serial, parallel = run(1), run(4)
    assert_close(parallel, serial, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("term_name", ["LKBall", "HBond"])
def test_compact_specialization_preserves_subsets(
    ubq_pdb, torch_device, dtype, term_name
):
    _check_compact_subsets(ubq_pdb, torch_device, term_name, dtype)


def test_shared_block_neighbors_follow_active_terms(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    sf = _score_fn(default_database, torch_device, "fa_ljatr")
    for ew, cnt, fused in ((None, 1, False), (1.0, 2, True), (0.0, 1, False)):
        if ew is not None:
            sf.set_weight(ScoreType.fa_elec, ew)
        sc = _render(sf, pose)
        assert len(sc._shared_neighbor_term_indices) == cnt
        nbrs = sc._build_shared_block_neighbors(pose.coords)
        if fused:
            assert (
                nbrs is not None and sc._execution_modules[0].classname == "LJLK+Elec"
            )
        else:
            assert nbrs is None
            assert all(t.classname != "LJLK+Elec" for t in sc._execution_modules)


def test_fused_pair_respects_hooks_added_after_rendering(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    pose = _ubq(ubq_pdb, torch_device, 4)
    sc = _render(
        _score_fn(default_database, torch_device, ("fa_ljatr", 0.5), ("fa_elec", 0.75)),
        pose,
    )
    c = pose.coords.detach().requires_grad_()
    before, tol = sc(c), dict(atol=2e-5, rtol=2e-5)

    for term, w in zip(sc.term_modules, (0.5, 0.75), strict=True):
        with term.register_forward_hook(lambda m, inp, out: out + 7 + inp[0][:, 0, 0]):
            with pytest.raises(ValueError, match="hooks"):
                sc._graph_capturable_module(c)
            exp = before + w * (7 + c[:, 0, 0])
            act, lanes = sc(c), sc(c, sum_terms=False)
            assert_close(act, exp, **tol)
            assert_close(lanes.sum(0), exp, **tol)
            g = _grad_sum(act - exp, c, retain_graph=True)
            assert_close(g, torch.zeros_like(g), atol=3e-5, rtol=0)
    assert_close(sc(c), before)


def test_custom_kernel_keeps_its_gradient_and_stays_on_host(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    class Custom(tmol.score.ElecEnergyTerm):
        def get_pose_score_term_function(self):
            native = super().get_pose_score_term_function()

            def shifted(c, *args):
                e, d = native(c, *args)
                return e + 7 + c[0, 0], d

            return shifted

    class CustomScore(ScoreFunction):
        def _create_term_for_score_type(self, st):
            if st == ScoreType.fa_elec:
                return Custom(self.param_db, device=self.device)
            return super()._create_term_for_score_type(st)

    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    pose = _ubq(ubq_pdb, torch_device, 4)
    c = pose.coords.double().requires_grad_()
    ws = (("fa_ljatr", 0.5), ("fa_elec", 0.75))
    orig = _score_fn(default_database, torch_device, *ws)
    custom = _score_fn(default_database, torch_device, *ws, cls=CustomScore)
    assert OffloadPlan.for_terms(
        custom.all_terms(), WHOLE_POSE_SCORE_TYPES
    ).host_indices == (1,)
    exp = _score_wp(orig, pose, c) + 0.75 * (7 + c[:, 0, 0])
    act = _score_wp(custom, pose, c)
    assert_close(act, exp)
    diff = _grad_sum(act - exp, c)
    assert_close(diff, torch.zeros_like(diff))


def test_fused_ljlk_elec_preserves_term_lanes_weights_and_gradients(
    ubq_pdb, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    fused = _render_beta2016(pose, dev=torch_device)
    assert [t.classname for t in fused.term_modules][:2] == ["LJLK", "Elec"]
    assert fused._execution_modules[0].classname == "LJLK+Elec"
    tol = dict(atol=2e-5, rtol=2e-5)
    sc_in, fc_in = _leaf(pose.coords), _leaf(pose.coords)
    sep_l = _separate_unweighted(fused, sc_in)
    lanes = fused(fc_in, sum_terms=False, apply_weights=False)
    assert_close(lanes, sep_l, **tol)
    sep_g = _grad_sum(sep_l, sc_in)
    assert_close(_grad_sum(lanes, fc_in), sep_g, atol=3e-5, rtol=3e-5)
    with torch.no_grad():
        for k, v in (
            ("fa_ljatr", 0.25),
            ("fa_ljrep", -0.5),
            ("fa_lk", 1.25),
            ("fa_elec", 0.0),
        ):
            fused.weights[ScoreType[k].value] = v
    wl = fused(pose.coords, sum_terms=False, apply_weights=True)
    assert_close(wl, lanes.detach() * fused.weights, **tol)
    assert_close(fused(pose.coords), wl.sum(dim=0), **tol)
    fused.weights.requires_grad_(True)
    fused(pose.coords.detach()).sum().backward()
    assert fused.weights.grad is not None and torch.isfinite(fused.weights.grad).all()
    assert torch.count_nonzero(fused.weights.grad[:4]) != 0
    cap = fused._graph_capturable_module(pose.coords)
    assert_close(_grad_sum(cap(pose.coords), fused.weights), fused.weights.grad, **tol)


def test_cpu_fused_shard_planner_preserves_fallbacks(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    _req_dev(torch_device, "cpu", "CPU execution-planner check")
    pose = _ubq(ubq_pdb, torch_device, 4)
    not_darwin = sf_mod.sys.platform != "darwin"

    def render(p, th):
        monkeypatch.setattr(torch, "get_num_threads", lambda: th)
        return _render_beta2016(p, dev=torch_device, db=default_database)

    mods = {}
    for th, shards, ng in ((4, 2, True), (16, 8, False), (2, 2, None)):
        m = render(pose, th)
        assert m._execution_modules[0].classname == "LJLK+Elec"
        assert m._cpu_pair_shards == shards
        if ng is not None:
            can = m._can_use_weighted_fused_default
            assert can(pose.coords.detach()) is ng
            assert can(pose.coords.detach().requires_grad_(True)) == not_darwin
        mods[th] = m

    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    fused = mods[4]
    fc, fs, fg = _check_sep_w(fused, pose.coords, sep_first=True)
    rep = fused(fc)
    assert_close((rep, _grad_sum(rep, fc)), (fs, fg), atol=0, rtol=0)
    batch = _stack([pose, pose], torch_device)
    batched = render(batch, 4)
    assert batched._execution_modules[0].classname == "LJLK+Elec"
    _check_sep_w(batched, batch.coords)


def test_cpu_sharding_covers_every_pair_list_term(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    _req_dev(torch_device, "cpu", "CPU execution-planner check")
    pose = _ubq(ubq_pdb, torch_device)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    sc = _render_beta2016(pose, dev=torch_device, db=default_database)
    sharded = {sc._execution_modules[i].classname for i in sc._cpu_sharded_term_indices}
    unsharded = sf_mod._UNSHARDED_PAIR_TERMS
    assert {"LJLK+Elec", "HBond", "LKBall"} - unsharded <= sharded
    assert not sharded & unsharded
    _check_sep_w(sc, pose.coords)


def test_cpu_score_workers_share_the_thread_budget():
    _req_omp()
    assert sf_mod._openmp_runtime() is not None
    with _restore_threads():
        torch.set_num_threads(4)
        ex = sf_mod._cpu_score_term_executor(2)
        wt = set(ex.map(lambda _: torch.get_num_threads(), range(8)))
        exp = 2 if sf_mod._CAP_CPU_SCORE_WORKER_THREADS else 4
        assert wt == {exp} and torch.get_num_threads() == 4


_BOUND_WORKER_AFFINITY_SCRIPT = """import os
cpus = os.sched_getaffinity(0)
import torch, tmol.score._score_function as sf
assert os.sched_getaffinity(0) < cpus, "OpenMP binding did not pin the main thread"
torch.set_num_threads(4)
x = torch.randn(1_000_000)
def run_openmp_region(_):
    (x * 2).sum()
    return torch.get_num_threads(), os.sched_getaffinity(0)
for share_threads in (True, False):
    workers = list(sf._cpu_score_term_executor(2, share_threads=share_threads).map(run_openmp_region, range(8)))
    assert all(worker == (1, cpus) for worker in workers), (share_threads, workers)
"""


def test_cpu_score_workers_escape_openmp_binding():
    if not hasattr(os, "sched_setaffinity"):
        pytest.skip("thread affinity is not settable on this platform")
    _req_omp()
    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("binding is only observable with two or more CPUs")
    env = dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="cores")
    env.pop("OMP_NUM_THREADS", None)
    _run_py(_BOUND_WORKER_AFFINITY_SCRIPT, env=env)


def test_weighted_fused_score_adaptive_dispatch():
    assert sf_mod._use_weighted_fused_score(torch.zeros((1, 10, 3)))


def test_weighted_fused_score_cuda_adaptive_dispatch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    dev = torch.device("cuda")
    for shape, ng, exp in (
        ((1, 14_999, 3), None, False),
        ((1, 15_000, 3), None, True),
        ((32, 1_999, 3), None, False),
        ((32, 2_000, 3), None, True),
        ((29, 730, 3), True, False),
        ((30, 730, 3), True, True),
    ):
        kw = {} if ng is None else {"needs_gradient": ng}
        assert (
            sf_mod._use_weighted_fused_score(torch.zeros(shape, device=dev), **kw)
            is exp
        )


@pytest.mark.parametrize(
    "shape, message",
    [((1, 65_536), "at most 65,535 blocks"), ((2, 46_341), "exceeds int32 capacity")],
)
def test_compact_block_neighbor_capacity_checks(shape, message):
    ef, ei = torch.empty((0, 3), dtype=torch.float32), torch.empty(
        (0,), dtype=torch.int32
    )
    args = [
        ei,
        torch.empty(shape, dtype=torch.int32),
        *([ei] * 4),
        torch.empty((0, 0), dtype=torch.int32),
    ]
    with pytest.raises(RuntimeError, match=message):
        _load_bridge().build_compact_block_neighbors(ef, args, 6.0)


def test_large_cpu_spatial_neighbor_build_is_deterministic(
    systems_bysize, default_database, torch_device
):
    _req_dev(torch_device, "cpu", "CPU compact-list determinism check")
    pose = _sized(systems_bysize, 300, torch_device)
    sc = _render_beta2016(pose, dev=torch_device, db=default_database)
    with _restore_threads():
        torch.set_num_threads(1)
        serial = sc._build_shared_block_neighbors(pose.coords)
        torch.set_num_threads(4)
        p1, p2 = sc._build_shared_block_neighbors(
            pose.coords
        ), sc._build_shared_block_neighbors(pose.coords)
    assert serial is not None and serial.numel() == int(serial[0]) + 1
    assert torch.equal(p1, serial) and torch.equal(p2, serial)
    exp = _separate_unweighted(sc, pose.coords)
    assert_close(sc.unweighted_scores(pose.coords), exp, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("inference_indices", [False, True])
def test_block_pair_gradients_after_inference_setup(
    default_database, torch_device, inference_indices
):
    pose, other = (_seq_pose(s, torch_device) for s in ("LSVA", "ISVA"))
    render = _score_fn(
        default_database, torch_device, "fa_elec"
    ).render_block_pair_scoring_module
    with torch.inference_mode():
        src = pose.clone() if inference_indices else pose.replace()
        sc = render(src)
        sc(pose.coords)
        if inference_indices:
            src.block_type_ind.copy_(other.block_type_ind)
    assert_close(
        _score_and_grad(sc, pose.coords, clone=False),
        _score_and_grad(render(pose), pose.coords, clone=False),
    )


@pytest.mark.parametrize("evaluate", [torch.no_grad, torch.inference_mode])
def test_weight_updates_after_inference(default_database, torch_device, evaluate):
    with evaluate():
        sf = _score_fn(default_database, torch_device, "fa_ljatr")
        sf.weights_tensor()
    w = torch.tensor(2.0, device=torch_device, requires_grad=True)
    sf.set_weight(ScoreType.fa_ljrep, w)
    with evaluate():
        assert not sf.weights_tensor().requires_grad
    for _ in range(2):
        wt = sf.weights_tensor()
        assert wt.tolist() == [1.0, 2.0, 0.0]
        assert _grad_sum(wt, w).item() == 1.0
    sf.set_weight(ScoreType.fa_ljrep, 3.0)
    assert not sf.weights_tensor().requires_grad
    assert sf.weights_tensor().tolist() == [1.0, 3.0, 0.0]


@pytest.mark.parametrize("apply_weights", [True, False])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_block_pair_score_interactions_matches_full_matrix(
    ubq_pdb, default_database, torch_device, apply_weights, requires_grad
):
    pose = _ubq(ubq_pdb, torch_device, 6)
    sc = _beta2016(torch_device, default_database).render_block_pair_scoring_module(
        pose
    )
    pairs = _tensor([[0, 1], [1, 3], [2, 5]], torch_device, torch.int64)
    kw, tol = dict(sum_terms=False, apply_weights=apply_weights), dict(
        atol=1e-5, rtol=1e-5
    )
    c_ref, c_sub = _leaf(pose.coords, req=requires_grad), _leaf(
        pose.coords, req=requires_grad
    )
    exp = sc(c_ref, **kw)[..., pairs[:, 0], pairs[:, 1]].sum(dim=2)
    act = sc.score_interactions(c_sub, pairs, **kw)
    assert_close(act, exp, **tol)
    owners = (t for t in sc.term_modules for _ in range(t.n_score_types))
    lanes = [
        i for i, o in enumerate(owners) if not isinstance(o, ZeroTermPoseScoringModule)
    ]
    sc._interaction_lanes = torch.tensor(lanes, device=torch_device)
    c_fast = _leaf(pose.coords, req=requires_grad)
    fast = sc.score_interactions(c_fast, pairs, **kw)
    assert_close(fast, exp, **tol)
    if requires_grad:
        gr = _grad_sum(exp, c_ref)
        g_sub = _grad_sum(act, c_sub)
        g_fast = _grad_sum(fast, c_fast)
        assert_close(g_sub, gr, **tol)
        assert_close(g_fast, gr, **tol)
    assert_close(
        sc.score_interactions(
            pose.coords, pairs, sum_terms=True, apply_weights=apply_weights
        ),
        exp.sum(dim=0),
        **tol,
    )
    z3 = torch.zeros((3,), dtype=torch.int64, device=torch_device)
    _raises(
        lambda b: sc.score_interactions(pose.coords, b),
        ((ValueError, "shape", z3), (TypeError, "integer dtype", pairs.float())),
    )


def test_score_function_resolves_unindexed_cuda(default_database, torch_device):
    _req_dev(torch_device, "cuda", "Requires CUDA")
    sf = ScoreFunction(default_database, device=torch.device("cuda"))
    assert sf.device == torch_device and sf._weights.device == torch_device


@pytest.mark.parametrize("device_index", [0, 1])
def test_cuda_term_gradients_accept_strided_lane_weights(ubq_pdb, device_index):
    if torch.cuda.device_count() <= device_index:
        pytest.skip("Requested CUDA device is unavailable")
    orig_dev, dev = torch.cuda.current_device(), torch.device("cuda", device_index)
    with torch.cuda.device(dev):
        one = _ubq(ubq_pdb, dev, 4)
        pose = _stack([one, one], dev)
        sc = _render_beta2016(pose, dev=dev, memoized=False)
        s0, s1 = torch.cuda.default_stream(dev), torch.cuda.Stream(device=dev)
        s1.wait_stream(s0)
        tested = set()
        for t in sc.term_modules:
            rc = _leaf(pose.coords)
            rs = t(rc)
            if not rs.requires_grad:
                continue
            vals = _linspace_like(rs, -1, 1)
            exp = _grad(rs, rc, vals, allow_unused=True)
            if exp is None:
                continue
            for st, stm in ((1, s0), (2, s1), (3, s1)):
                with torch.cuda.stream(stm):
                    c = _leaf(pose.coords)
                    buf = vals.new_empty(vals.numel() * st)
                    buf[::st] = vals.flatten()
                    act = _grad(t(c), c, buf[::st].view_as(rs), allow_unused=True)
                stm.synchronize()
                assert act is not None
                assert_close(act, exp, rtol=5e-5, atol=5e-5)
            tested.add(rs.shape[0])
        assert tested == {1, 2, 3, 4, 5}
    assert torch.cuda.current_device() == orig_dev


def test_packed_block_setup_is_reused_and_cross_score_function_safe(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    sf = _score_fn(default_database, torch_device, "ref")
    term = sf.all_terms()[0]
    orig, seen = term.setup_block_type, set()

    def rec(bt):
        seen.add(id(bt))
        return orig(bt)

    monkeypatch.setattr(term, "setup_block_type", rec)
    all_bts = {id(bt) for bt in pose.packed_block_types.active_block_types}
    sf.pre_work_initialization(pose)
    assert seen == all_bts
    seen.clear()
    sf.pre_work_initialization(pose)
    assert seen == set()
    _score_fn(default_database, torch_device, "ref").pre_work_initialization(pose)
    sf.pre_work_initialization(pose)
    assert seen == all_bts


def test_packed_block_setup_reuses_annotations_for_identical_types(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    poses = [_evolve_pbt(pose, torch_device) for _ in range(2)]
    pbts = [p.packed_block_types for p in poses]
    pbts[0].unrelated_annotation = object()
    sf = _score_fn(default_database, torch_device, "ref")
    sf.pre_work_initialization(poses[0])
    w0 = pbts[0].ref_weights
    sf.pre_work_initialization(poses[1])
    assert pbts[1].ref_weights is w0
    assert pbts[1]._ref_annotation is pbts[0]._ref_annotation
    assert not hasattr(pbts[1], "unrelated_annotation")
    rev = _evolve_pbt(
        pose, torch_device, reversed(pose.packed_block_types.active_block_types)
    )
    sf.pre_work_initialization(rev)
    assert rev.packed_block_types.ref_weights is not w0


def test_packed_block_annotation_reuse_survives_option_changes(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    sf = _score_fn(default_database, torch_device, "ref")
    p1 = _evolve_pbt(pose, torch_device)
    sf.pre_work_initialization(p1)
    ovr = dict(default_database.scoring.ref.weights)
    ovr[pose.packed_block_types.active_block_types[0].base_name] = 123.0
    sf.set_option("ref_weights", ovr)
    sf.pre_work_initialization(p1)
    overridden = p1.packed_block_types.ref_weights
    p2 = _evolve_pbt(pose, torch_device)
    sf.pre_work_initialization(p2)
    assert p2.packed_block_types.ref_weights is overridden


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_score_and_grad_autograd_fallback(context, ubq_pdb, monkeypatch):
    dev = torch.device("cpu")
    pose = _ubq(ubq_pdb, dev, 8)
    scorer = tmol.beta2016_score_function(device=dev).render_whole_pose_scoring_module(
        pose
    )
    expected = _score_and_grad(scorer, pose.coords)
    monkeypatch.setattr(scorer, "value_and_grad", lambda x: None)
    with context():
        coords = pose.coords.clone()
        energy, grad = tmol.score_and_grad(scorer, coords)
        assert not coords.requires_grad and not energy.requires_grad
        assert_close(energy, expected[0])
        assert_close(grad, expected[1])


def test_no_grad_scoring_detaches_coordinates():
    class Rec(torch.nn.Module):
        def forward(self, c):
            self.req = c.requires_grad
            return c.sum().reshape(1, 1)

    t = Rec()
    sc = sf_mod.WholePoseScoringModule(torch.ones(1), [t])
    c = torch.ones(1, requires_grad=True)
    sc(c)
    assert t.req
    with torch.no_grad():
        sc(c)
    assert not t.req


def test_coordinate_independent_score_preserves_its_own_gradient():
    c, s = torch.ones(3, requires_grad=True), torch.ones(2, requires_grad=True)
    cg, sg = torch.autograd.grad(
        _coordinate_independent_score(c, s).sum(), (c, s), allow_unused=True
    )
    assert cg is None
    assert_close(sg, torch.ones_like(s))


def test_cpu_whole_pose_terms_run_concurrently_and_preserve_modes(monkeypatch):
    monkeypatch.setattr(sf_mod, "_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS", 0)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    sc, terms = _quad_sc(
        (1.0, 2.0, 3.0, 4.0),
        extra=(_QuadTerm(0.0, constant=True, record=True),),
        record=True,
    )
    c = torch.arange(3.0, requires_grad=True)
    s = sc(c)
    s.backward(retain_graph=True)
    assert_close(s, torch.tensor([51.0]))
    assert_close(c.grad, 20 * c.detach())
    c.grad = None
    s.backward()
    assert_close(c.grad, 20 * c.detach())

    def check(pred):
        assert all(pred(x) for t in terms for x in t.calls)
        for t in terms:
            t.calls.clear()

    tid = threading.get_ident()
    check(lambda x: x[0] != tid and x[1:] == (True, False))
    with torch.inference_mode():
        sc(c)
    check(lambda x: x[1:] == (False, True))
    sc._cpu_term_workers = 0
    sc(c)
    check(lambda x: x[0] == tid)


def test_cpu_whole_pose_preserves_trainable_term_gradients(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    sc, terms = _quad_sc((2.0, 3.0), trainable=True)
    c = torch.arange(3.0, requires_grad=True)
    sc(c).backward()
    assert_close(c.grad, 10 * c.detach())
    for t in terms:
        assert_close(t.scale.grad, c.detach().square().sum())


def test_trainable_reference_after_double_precision_inference(monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    pose = _seq_pose("LSVA")
    sc = _render_beta2016(pose)
    c = pose.coords.double().requires_grad_()
    with torch.inference_mode():
        init = sc(c)
    p = _term(sc.term_modules, "Ref").term_parameters[1].requires_grad_()
    assert_close(_grad_sum(sc(c), p), torch.ones_like(p))
    with torch.no_grad():
        p.add_(2)
        assert_close(sc(c), init + 2)
    p.requires_grad_(False)
    assert_close(sc(c), init + 2)


def test_native_plan_detects_edits_to_strided_coords(monkeypatch, default_database):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    pose = _seq_pose("LSVA")
    sc = _render(_score_fn(default_database, pose.device, "hbond"), pose)
    x = pose.coords.transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()
    assert not x.is_contiguous()
    tot = sc(x).sum()
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace"):
        tot.backward()


@pytest.mark.parametrize(
    "end,mode", [(10, "full"), (76, "full"), (76, "frozen"), (76, "bonded")]
)
def test_cpu_plan_shards_preserve_scores_and_gradients(
    ubq_pdb, default_database, monkeypatch, end, mode
):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    dev = torch.device("cpu")
    pose = _load(ubq_pdb, dev, residue_end=end)
    mov = None
    if mode == "bonded":
        sf = _score_fn(default_database, dev, "cart_lengths", "dunbrack_rot", "rama")
    else:
        sf = _beta2016(dev, default_database)
        if mode == "frozen":
            mov = torch.zeros_like(pose.block_type_ind, dtype=torch.bool)
    sc = _render(sf, pose, movable_blocks=mov)

    def run():
        return sc(pose.coords), *sc.value_and_grad(pose.coords)

    with _restore_threads():
        torch.set_num_threads(1)
        serial = run()
        torch.set_num_threads(4)
        parallel = run()
        assert_close(run(), parallel, atol=0, rtol=0)
    assert_close(parallel, serial, atol=3e-5, rtol=3e-5)


def test_cpu_parallel_whole_pose_gradient_matches_serial_order(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    _req_dev(torch_device, "cpu", "CPU term-parallel scoring test")
    monkeypatch.setattr(sf_mod, "_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS", 0)
    pose = _ubq(ubq_pdb, torch_device, 10)
    sc = _render_beta2016(pose, dev=torch_device, db=default_database)
    par = _score_and_grad(sc, pose.coords)
    sc._cpu_term_workers = 0
    assert_close(par, _score_and_grad(sc, pose.coords), atol=5e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "backward_threshold", [0, 10_000], ids=["parallel", "single-call"]
)
def test_cpu_parallel_whole_pose_supports_second_coordinate_derivatives(
    monkeypatch, backward_threshold
):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(
        sf_mod, "_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS", backward_threshold
    )
    sc, _ = _quad_sc((1.0, 2.0, 3.0, 4.0))
    c = torch.arange(3.0, requires_grad=True)
    g = _grad_sum(sc(c), c, create_graph=True)
    assert_close(g, 20 * c.detach())
    assert_close(_grad_sum(g, c), torch.full_like(c, 20))


def test_rotamer_scores_call_hooked_terms():
    kw = dict(n_rots=1, n_score_types=1, packing_score_iterator=None)
    t = _SparseTerm(**kw)
    sc = _rot_sc([1.0, 2.0], [_SparseTerm(**kw), t])
    c = torch.tensor([3.0], requires_grad=True)
    with t.register_forward_hook(lambda m, args, out: (2 * out[0], out[1])):
        s = sc(c).to_dense().sum()
        assert s.item() == 15 and _grad(s, c).item() == 5
        with torch.no_grad():
            assert sc.forward_sparse_entries(c)[1].sum() == 15
            pages = sc._iter_weighted_sparse_entries(c, retain_shared_dispatch=False)
            assert sum(v.sum() for _, _, v in pages) == 15
    assert sc(c).to_dense().sum() == 9


def test_rotamer_scorer_combines_identical_sparse_layouts(torch_device, monkeypatch):
    monkeypatch.setattr(sf_mod, "_CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES", 0)
    dev = torch_device
    sh = _tensor([[0, 0], [0, 1], [1, 0]], dev, torch.int32)
    di = _tensor([[0, 0], [0, 2], [2, 1]], dev, torch.int32)
    terms = [
        _SparseTerm(_tensor(v, dev), idx)
        for v, idx in (
            ([[1.0, 2.0]], sh),
            ([[3.0, 4.0]], sh.clone()),
            ([[5.0, 6.0]], di),
        )
    ]
    sc = _rot_sc([1.0, 2.0, 4.0], terms, dev)
    c = torch.ones((), device=dev, requires_grad=True)
    s = sc(c)
    dense = s.to_dense()
    assert s._nnz() == 4
    assert_close(
        dense, _tensor([[[0.0, 7.0, 20.0], [10.0, 0.0, 0.0], [0.0, 24.0, 0.0]]], dev)
    )
    dense.sum().backward()
    assert_close(c.grad, _tensor(61.0, dev))


def test_rotamer_weighted_reduction_preserves_layout_values_and_gradients(
    torch_device, monkeypatch
):
    monkeypatch.setattr(sf_mod, "_CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES", 0)
    dev = torch_device
    sh = _tensor([[0, 0, 0], [0, 0, 1], [0, 1, 2]], dev, torch.int32)
    di = _tensor([[0, 0], [1, 2], [0, 1]], dev, torch.int32)
    lanes = [
        _tensor(v, dev)
        for v in (
            [[1.0, 2.0, 3.0], [4.0, -1.0, 2.0], [0.5, 1.5, -2.0]],
            [[7.0, 8.0, 9.0], [-3.0, 2.0, 1.0]],
            [[2.0, 5.0], [4.0, -6.0]],
        )
    ]
    w = _tensor([0.0, 2.0, -1.0, 0.0, 4.0, -3.0, 0.5], dev)
    terms = [
        _SparseTerm(ln, i, include_n_score_types=True)
        for ln, i in zip(lanes, (sh, sh.clone(), di))
    ]
    sc = _rot_sc(w, terms)
    sc.weights.requires_grad_(True)
    c = torch.tensor(1.25, device=dev, requires_grad=True)
    idx, vals = sc.forward_sparse_entries(c)
    rw, rc = _leaf(w), _leaf(c)
    ref_v = torch.cat(
        (
            (rw[:3, None] * lanes[0] * rc).sum(0)
            + (rw[3:5, None] * lanes[1] * rc).sum(0),
            (rw[5:, None] * lanes[2] * rc).sum(0),
        )
    )
    up = _linspace_like(vals, 0.25, 1.25)
    ag = torch.autograd.grad((vals * up).sum(), (c, sc.weights))
    rg = torch.autograd.grad((ref_v * up).sum(), (rc, rw))
    assert torch.equal(idx, torch.cat((sh, di), dim=1))
    assert_close((vals, ag[0], ag[1].reshape(-1)), (ref_v, *rg))


def test_weighted_score_sum_has_output_sized_cuda_peak_growth(torch_device):
    _req_dev(torch_device, "cuda", "CUDA allocation accounting test")
    w, ms = _tensor([0.0, 2.0, -1.0, 0.5], torch_device), []
    for n in (1024 * 1024, 4 * 1024 * 1024):
        s = torch.ones((4, n), device=torch_device)
        sf_mod._weighted_score_sum(w, s)
        torch.cuda.synchronize(torch_device)
        torch.cuda.reset_peak_memory_stats(torch_device)
        base = torch.cuda.memory_allocated(torch_device)
        res = sf_mod._weighted_score_sum(w, s)
        torch.cuda.synchronize(torch_device)
        ms.append((torch.cuda.max_memory_allocated(torch_device) - base, res.nbytes))
        assert_close(res, torch.full_like(res, 1.5))
        del res, s
    assert (ms[1][0] - ms[0][0]) <= (ms[1][1] - ms[0][1]) + 8 * 1024 * 1024


def test_rotamer_scorer_raw_entries_keep_int32_and_uncoalesced_duplicates():
    def mk(ps, vs):
        idx = torch.tensor([[0] * len(ps), *zip(*ps)], dtype=torch.int32)
        return _SparseTerm(torch.tensor([vs]), idx, n_rots=2)

    sc = _rot_sc([2.0, 3.0], [mk([(0, 0), (0, 1)], [4.0, 5.0]), mk([(0, 1)], [7.0])])
    idx, vals = sc.forward_sparse_entries(torch.ones(()))
    assert idx.dtype == torch.int32 and idx.shape == (3, 3)
    assert torch.equal(idx[:, 1], idx[:, 2])
    assert_close(vals, torch.tensor([8.0, 10.0, 21.0]))


def test_cpu_rotamer_scorer_coalesces_subset_layouts(monkeypatch):
    monkeypatch.setattr(sf_mod, "_CPU_ROTAMER_SORTED_LAYOUT_MIN_NNZ", 0)
    full = torch.tensor([[0, 0, 0], [2, 0, 1], [2, 0, 1]], dtype=torch.int32)
    sc = _rot_sc(
        [1.0, 2.0],
        [
            _SparseTerm(torch.tensor([[1.0, 2.0, 3.0]]), full),
            _SparseTerm(torch.tensor([[4.0, 5.0]]), full[:, [0, 2]]),
        ],
    )
    c = torch.ones((), requires_grad=True)
    s = sc(c)
    assert s.is_coalesced()
    assert_close(
        s.to_dense(),
        torch.tensor([[[2.0, 0.0, 0.0], [0.0, 13.0, 0.0], [0.0, 0.0, 9.0]]]),
    )
    s.values().sum().backward()
    assert_close(c.grad, torch.tensor(24.0))


def test_rotamer_scorer_reuses_only_exact_cutoff_dispatch_on_cpu(monkeypatch):
    monkeypatch.setattr(sf_mod, "_cpu_score_term_worker_count", lambda *_: 1)
    idx = torch.tensor([[0], [0], [0]], dtype=torch.int32)
    prod = _SparseTerm(
        indices=idx,
        n_rots=1,
        block_neighbor_cutoff=6.0,
        rotamer_dispatch_key="sphere_overlap",
    )

    class Consumer(torch.nn.Module):
        n_poses = n_rots = 1
        accepts_shared_dispatch, rotamer_dispatch_key, received = (
            True,
            "sphere_overlap",
            None,
        )

        def __init__(self, cutoff):
            super().__init__()
            self.block_neighbor_cutoff = cutoff

        def forward(self, c, sd=None):
            self.received = sd
            return c.reshape(1, 1), (idx.clone() if sd is None else sd)

    m, ch = Consumer(6.0), Consumer(6.5)
    s = _rot_sc(torch.ones(3), [prod, m, ch])(torch.ones(()))
    assert m.received is idx and ch.received is None
    assert_close(s.to_dense(), torch.tensor([[[3.0]]]))


def test_rotamer_superset_dispatch_policy():
    ok = sf_mod._rotamer_dispatch_cutoff_compatible
    assert ok("cpu", 6.0, 6.0) and not ok("cpu", 6.0, 5.5)
    assert ok("cuda", 6.0, 5.5) and not ok("cuda", 5.5, 6.0)


def test_cpu_rotamer_terms_run_concurrently(monkeypatch):
    bar = threading.Barrier(2, timeout=2)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    terms = [_SparseTerm(n_rots=1, barrier=bar) for _ in range(2)]
    sc = _rot_sc(torch.ones(2), terms)
    assert_close(sc(torch.ones(())).to_dense(), torch.tensor([[[2.0]]]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nonbonded_nonfinite_coords_and_waters_preserve_parity(
    ubq_pdb, default_database, torch_device, dtype
):
    op = _load_bridge()
    groups = (
        ("ljlk_elec", ("fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec")),
        ("lk_ball", ("lk_ball", "lk_ball_iso", "lk_bridge", "lk_bridge_uncpl")),
    )

    def setup(dev, sts):
        p = _load(ubq_pdb, dev, residue_end=6)
        return _render(
            _score_fn(default_database, dev, *sts), p
        ), p.coords.detach().clone().to(dtype)

    def eval_wp(dev, sts, mode):
        sc, c = setup(dev, sts)
        c[0, 4 if mode == "nan" else [4, 24], 0] = float(
            "nan" if mode == "nan" else "inf"
        )
        e, g = sc.value_and_grad(c, use_graph=False)
        return e.detach().cpu(), g.detach().cpu()

    def mask_eq(a, b, *, fin=True, nan=True):
        assert (not fin or torch.equal(a.isfinite(), b.isfinite())) and (
            not nan or torch.equal(a.isnan(), b.isnan())
        )

    for name, sts in groups:
        for mode in ("nan", "same_sign_inf"):
            e, g = eval_wp(torch_device, sts, mode)
            re, rg = eval_wp(torch.device("cpu"), sts, mode)
            assert (mode != "nan" and name != "ljlk_elec") or bool(e.isnan().any())
            assert bool((~g.isfinite()).any())
            mask_eq(e, re, fin=False)
            mask_eq(g, rg)

    def eval_lkb(dev, mode):
        sc, c = setup(dev, groups[1][1])
        t = sc.term_modules[0]
        base = (c.reshape(-1, 3), *t.common_parameters)
        ps = [
            p.to(dtype) if isinstance(p, torch.Tensor) and p.is_floating_point() else p
            for p in t.term_parameters
        ]
        with torch.no_grad():
            w = op.water_gen(base[0], _water_inputs(base, ps, ps[29])).clone()
        if mode == "inf_water":
            m = w[:, 0, 0].isfinite()
            w[m, 2, :], w[m, 2, 0] = 0.0, float("inf")
        else:
            c[0, [0, 6], 0] = float("inf")
        c.requires_grad_(True)
        w.requires_grad_(True)
        args = _lk_ball_args((c.reshape(-1, 3), *t.common_parameters), ps, False)
        lk, _ = LKBallEnergyTerm._score_ops.pose(
            *args, t._empty_block_neighbors, waters=w, water_meta=(), split_pairs=ps[30]
        )
        dx, dw = torch.autograd.grad(lk.sum(), (c, w))
        return tuple(x.detach().cpu() for x in (lk, dx, dw))

    for mode in ("inf_water", "same_sign_inf"):
        lk, dx, dw = eval_lkb(torch_device, mode)
        rlk, rdx, rdw = eval_lkb(torch.device("cpu"), mode)
        assert bool(lk.isfinite().all()) and int((~dx.isfinite()).sum()) > 0
        assert mode != "inf_water" or int((~dw.isfinite()).sum()) > 0
        mask_eq(lk, rlk, fin=False)
        mask_eq(dx, rdx)
        mask_eq(dw, rdw, nan=False)


def test_cuda_graphed_protein_score_matches_eager(ubq_pdb, torch_device):
    _req_dev(torch_device, "cuda", "CUDA graph test")
    pose = _ubq(ubq_pdb, torch_device, 10)
    sf = _beta2016(torch_device, memoized=False)
    gc.collect()
    gr, eager = _render(sf, pose, cuda_graph=True), _render(sf, pose)
    c, lkw = pose.coords, dict(sum_terms=False, apply_weights=False)
    exp, exp_t = _score_and_grad(eager, c), eager(c, **lkw)
    assert gr._cuda_forward_graph_uses_fused_execution
    assert gr._cuda_forward_graph_uses_weighted_fusion
    gi = _leaf(c)
    gs = gr(gi)
    _assert_score_and_grad_close((gs, _grad_sum(gs, gi)), exp)
    ret = gs.detach().clone()
    gr(_leaf(c))
    assert_close(gs, ret)
    assert_close(gr(c, **lkw), exp_t)
    with torch.no_grad():
        eager.weights.copy_(_linspace_like(eager.weights, 0.0, 1.0))
        gr.weights.copy_(eager.weights)
    exp_rw = _score_and_grad(eager, c)
    _assert_score_and_grad_close(_score_and_grad(gr, c), exp_rw)
    mv = c.detach().clone()
    mv[0, 0, 0] += 0.1
    assert_close(gr(mv), eager(mv), rtol=1e-5, atol=1e-3)
    _raises(
        gr,
        (
            (ValueError, "must have shape", mv[0]),
            (TypeError, "must have dtype", mv.double()),
            (ValueError, "must be on", mv.cpu()),
        ),
    )
    pend, ref = gr(gi), weakref.ref(gr)
    del gr
    assert ref() is None
    assert_close(_grad_sum(pend, gi), exp_rw[1], rtol=1e-4, atol=1e-3)


def test_large_cuda_pose_score_matches_serial_terms_on_caller_stream(
    systems_bysize, torch_device
):
    _req_dev(torch_device, "cuda", "Requires CUDA")
    pose = _sized(systems_bysize, 600, torch_device)
    sc = _render_beta2016(pose, dev=torch_device)
    c, stm, tol = (
        pose.coords.detach().clone(),
        torch.cuda.Stream(),
        dict(rtol=5e-5, atol=1e-2),
    )

    def run(ax, d, *, clone=False):
        with torch.inference_mode(), torch.cuda.stream(stm):
            c[0, 0, ax] += d
            exp = (_separate_unweighted(sc, c) * sc.weights).sum(dim=0)
            act = sc(c).clone() if clone else sc(c)
        stm.synchronize()
        assert_close(act, exp, **tol)
        return exp

    exp = run(0, 0.125)
    assert sc._whole_pose_plan is not None or sc._cuda_term_streams is not None
    sc.enable_cuda_graphs(c, mode="forward")
    assert sc._whole_pose_plan is not None or sc._cuda_term_streams is not None
    assert_close(sc(c), exp, **tol)
    run(1, -0.25, clone=True)


def test_large_cuda_compact_scores_match_block_pair_reference(
    systems_bysize, default_database, torch_device
):
    _req_dev(torch_device, "cuda", "Requires CUDA")
    pose = _stack([_sized(systems_bysize, 300, torch_device)] * 8, torch_device)
    sf = _beta2016(torch_device, default_database)
    wsc, bsc = _render(sf, pose), sf.render_block_pair_scoring_module(pose)
    kw = dict(sum_terms=False, apply_weights=False)
    with torch.inference_mode():
        comp, bp = wsc(pose.coords, **kw), bsc(pose.coords, **kw)
    assert_close(comp, bp.sum(dim=(2, 3)), rtol=1e-5, atol=3e-3)
    stm = torch.cuda.Stream()
    with torch.cuda.stream(stm):
        whole = _score_and_grad(wsc, pose.coords, sum_s=True)
    stm.synchronize()
    blk = _score_and_grad(bsc, pose.coords, sum_s=True)
    tol = dict(st=(1e-5, 1e-2), gt=(2e-3, 2e-3))
    _assert_score_and_grad_close(whole, blk, **tol)
    wsc.enable_cuda_graphs(_leaf(pose.coords), mode="both")
    assert wsc._cuda_forward_graph_uses_fused_execution
    assert wsc._cuda_forward_graph_uses_weighted_fusion
    _assert_score_and_grad_close(
        _score_and_grad(wsc, pose.coords, sum_s=True), whole, **tol
    )


def test_block_pair_reduction_includes_hooked_zero_terms():
    class Term(torch.nn.Module):
        def forward(self, c):
            return c.view(1, 1, 1, 1)

    c = torch.tensor([3.0], requires_grad=True)
    z = ZeroTermPoseScoringModule("zero", 1, 1, c.device, 1)
    sc = _rot_sc([1.0, 2.0], [Term(), z], cls=sf_mod.BlockPairScoringModule)
    with z.register_forward_hook(lambda m, args, out: out + 2 * args[0]):
        s = sc(c)
        assert_close(s, sc(c, sum_terms=False).sum(0))
        assert s.item() == 15 and _grad_sum(s, c).item() == 5


def test_block_pair_scoring_supports_only_invariant_zero_terms(torch_device):
    z = ZeroTermPoseScoringModule("zero", 2, 3, torch_device, 4)
    sc = _rot_sc(
        torch.ones(2, device=torch_device), [z], cls=sf_mod.BlockPairScoringModule
    )
    c = torch.zeros((3, 1, 3), device=torch_device, requires_grad=True)
    s = sc(c)
    assert s.shape == (3, 4, 4) and torch.count_nonzero(s) == 0
    s.sum().backward()


def test_cpu_block_pair_terms_parallelize_only_forward(monkeypatch):
    bar = threading.Barrier(2, timeout=2)

    class Rec(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale, self.parallel, self.tids = scale, True, []

        def forward(self, c):
            self.tids.append(threading.get_ident())
            if self.parallel:
                bar.wait()
            return (self.scale * c.sum()).expand(1, 1, 2, 2)

    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    ts = [Rec(1.0), Rec(2.0)]
    z = ZeroTermPoseScoringModule("zero", 1, 1, torch.device("cpu"), 2)
    sc = _rot_sc([1.0, 7.0, 1.0], [ts[0], z, ts[1]], cls=sf_mod.BlockPairScoringModule)
    for kw, post, exp in (
        ({}, lambda s: s, torch.full((1, 2, 2), 9.0)),
        (
            {"sum_terms": False, "apply_weights": False},
            lambda s: s[:, 0, 0, 0],
            torch.tensor([3.0, 0.0, 6.0]),
        ),
    ):
        for t in ts:
            t.tids.clear()
        with torch.no_grad():
            out = sc(torch.ones((1, 1, 3)), **kw)
        assert_close(post(out), exp)
        assert all(t.tids[0] != threading.get_ident() for t in ts)
    c = torch.ones((1, 1, 3), requires_grad=True)
    for t in ts:
        t.parallel = False
        t.tids.clear()
    sc(c).sum().backward()
    assert_close(c.grad, torch.full_like(c, 12.0))
    assert all(t.tids == [threading.get_ident()] for t in ts)


@pytest.mark.parametrize("topology_only", [False, True])
def test_packing_releases_previous_page_before_allocating_next(
    monkeypatch, topology_only
):
    kw = dict(n_rots=4, rotamer_dispatch_key="sphere_overlap")
    lj = _SparseTerm(classname="LJLK", n_score_types=3, block_neighbor_cutoff=6.0, **kw)
    el = _SparseTerm(classname="Elec", n_score_types=1, block_neighbor_cutoff=5.5, **kw)
    fused = sf_mod._FusedLJLKAndElecRotamerModule(lj, el)
    sc = _rot_sc(torch.ones(4), [lj, el])
    sc._fused_ljlk_elec = fused
    sc._fused_ljlk_elec_index = sc._fused_ljlk_elec_weight_offset = 0
    monkeypatch.setattr(fused, "_native_arguments", lambda _: ())
    monkeypatch.setattr(sf_mod, "_PACK_FUSED_ROTAMER_SCORE_WINDOW", 2)
    l_lay, l_sc = [], []

    def dispatches(_):
        for _ in range(3):
            assert all(r() is None for r in l_lay + l_sc)
            idx = torch.zeros((3, 4), dtype=torch.int32)
            l_lay.append(weakref.ref(idx))
            yield idx
            del idx

    def score(*args):
        assert not topology_only and all(r() is None for r in l_sc)
        idx = args[-1]
        s = torch.ones((1, idx.shape[1]))
        l_sc.append(weakref.ref(s))
        return s, idx, torch.empty(0)

    monkeypatch.setattr(fused, "iter_packing_dispatches", dispatches)
    monkeypatch.setattr(_load_bridge(), "ljlk_elec_weighted_rotamer_scores", score)
    with torch.no_grad():
        n = _consume_pages(sc, topology_only, shape=(3, 2))
    assert n == 6 and all(r() is None for r in l_lay + l_sc)


@pytest.mark.parametrize("topology_only", [False, True])
def test_packing_releases_term_iterator_pages(topology_only):
    live = []

    class Term(torch.nn.Module):
        n_score_types, packing_score_iterator = 1, True

        def iter_packing_entries(self, c, *, topology_only):
            for _ in range(3):
                assert all(r() is None for r in live)
                idx = torch.zeros((3, 2), dtype=torch.int32)
                s = None if topology_only else torch.ones((1, 2))
                live.append(weakref.ref(idx))
                if s is not None:
                    live.append(weakref.ref(s))
                yield s, idx
                del s, idx

    scorer = _rot_sc(torch.ones(1), [Term()])
    assert _consume_pages(scorer, topology_only) == 3
    assert all(r() is None for r in live)


@pytest.mark.parametrize("layout", ["dense", "strided", "negative"])
def test_whole_pose_gradient_accumulation(ubq_pdb, torch_device, layout):
    pose = _stack([_ubq(ubq_pdb, torch_device, n) for n in (4, 6)], torch_device)
    sc = _render_beta2016(pose, dev=torch_device)
    if sc._native_score_capture is None:
        pytest.skip("Requires stable native operators")
    c = pose.coords.detach().clone()
    if layout == "strided":
        c = torch.stack((c, c), dim=1)[:, 0]
    c.requires_grad_()
    if layout == "negative":
        c = torch._neg_view(c)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        act, exp = sc._score_with_gradients(c), _weighted_unweighted(sc, c)
        act.mul_(1.25)
        exp.mul_(1.25)
        up = torch.tensor([0.25, -0.75], device=torch_device, requires_grad=True)
        ga = _grad(act, c, up, create_graph=True, retain_graph=True)
        ge = _grad(exp, c, up, create_graph=True)
        _assert_score_and_grad_close((act, ga), (exp, ge))
        assert_close(_grad_sum(ga, up), _grad_sum(ge, up), atol=1e-3, rtol=1e-4)
        assert_close(_grad(act, c, up.detach()), ge, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("term_name", ["CartBonded", "HBond", "Disulfide"])
def test_whole_pose_accumulation_preserves_term_hooks(
    ubq_pdb, torch_device, monkeypatch, term_name
):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    pose = _ubq(ubq_pdb, torch_device, 4)
    sc = _render_beta2016(pose, dev=torch_device)
    if sc._native_score_capture is None:
        pytest.skip("Requires stable native operators")
    t = _term(sc._execution_modules, term_name)
    if term_name != "Disulfide":
        assert sf_mod._can_capture_score_term(t)
    c, nested = _leaf(pose.coords), _render_beta2016(pose, dev=torch_device)
    pre = t.register_forward_pre_hook(lambda m, args: (args[0] * 1.001,))
    post = t.register_forward_hook(
        lambda m, args, out: out.square() + nested._score_with_gradients(args[0])
    )
    with pre, post:
        assert not sf_mod._can_capture_score_term(t)
        act, exp = sc._score_with_gradients(c), _weighted_unweighted(sc, c)
        assert_close(act, exp)
        assert_close(_grad_sum(act, c), _grad_sum(exp, c))
    pref = _term(sc.term_modules, "Ref").term_parameters[1].requires_grad_()
    act, exp = sc(c), _weighted_unweighted(sc, c)
    assert_close(_grad_sum(act, pref), _grad_sum(exp, pref))


def test_default_float64_keeps_weights_and_ljlk_global_params_float32(
    ubq_pdb, default_database, torch_device
):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        pose = _load(ubq_pdb, torch_device, residue_end=10)
        sf = _beta2016(torch_device, default_database, memoized=False)
        assert sf._weights.dtype == torch.float32
        by = {type(t).__name__: t for t in sf.all_terms()}
        for gp in (
            by["LKBallEnergyTerm"].ljlk_param_resolver.global_params,
            by["DisulfideEnergyTerm"].global_params,
        ):
            for f in attr.fields(type(gp)):
                assert getattr(gp, f.name).dtype == torch.float32, f.name
        e, g = _score_and_grad(_render(sf, pose), pose.coords)
        assert e.dtype == torch.float32 and g.dtype == torch.float32
        assert torch.isfinite(e).all() and torch.isfinite(g).all()
        be = sf.render_block_pair_scoring_module(pose)(pose.coords)
        assert be.dtype == torch.float32 and torch.isfinite(be).all()
        assert torch.isfinite(
            tmol.pack_rotamers(pose, sf, PreparedOptHTask(pose), seed=1).coords
        ).all()
    finally:
        torch.set_default_dtype(prev)


@pytest.mark.parametrize("kind", ["whole_pose", "frozen_context", "block_pair"])
def test_scoring_modules_validate_coords_shape_dtype_and_device(
    ubq_pdb, torch_device, kind
):
    pose, sf, mask = _ubq(ubq_pdb, torch_device, 4), _beta2016(torch_device), None
    if kind == "block_pair":
        sc = sf.render_block_pair_scoring_module(pose)
    else:
        if kind == "frozen_context":
            mask = torch.zeros_like(pose.block_type_ind, dtype=torch.bool)
            mask[:, 1] = True
        sc = _render(sf, pose, movable_blocks=mask)
    c = pose.coords
    sm, tm = (
        "expected floating coordinates with shape",
        "expected torch.Tensor coordinates",
    )
    bad_sh = (c.reshape(-1, 3), c.repeat(2, 1, 1), c[:, :-1, :], c[..., :2])
    bad_dt = (c.int(), torch.zeros_like(c, dtype=torch.bool), c.half(), c.bfloat16())
    both, meta = (sc, sc.unweighted_scores), torch.empty(
        c.shape, dtype=c.dtype, device="meta"
    )
    for exc, msg, fns, ins in (
        (ValueError, sm, both, bad_sh),
        (ValueError, sm, (sc,), bad_dt),
        (TypeError, tm, both, ([], c.tolist())),
        (ValueError, "expected coordinates on device", (sc,), (meta,)),
    ):
        for fn in fns:
            _raises(fn, ((exc, msg, b) for b in ins))
    if kind == "block_pair":
        pairs = _tensor([[0, 1]], torch_device, torch.int64)
        with pytest.raises(ValueError, match=sm):
            sc.score_interactions(c[:, :-1, :], pairs)
        return
    _raises(sc.value_and_grad, ((ValueError, sm, c[:, :-1, :]), (TypeError, tm, [])))
    if torch_device.type == "cuda":
        for mode in ("forward", "forward_backward"):
            gr = _render(sf, pose, cuda_graph=mode, movable_blocks=mask)
            for fn in (gr, gr.value_and_grad):
                with pytest.raises(TypeError, match=tm):
                    fn([])
            with torch.no_grad(), pytest.raises(TypeError, match=tm):
                gr([])
            for dt in (torch.float16, torch.bfloat16):
                bad = c.to(dt).requires_grad_(mode == "forward_backward")
                with pytest.raises(
                    TypeError, match="CUDA graph coordinates must have dtype"
                ):
                    gr(bad)


def test_missing_ligand_param_db_keyerror_includes_hint(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 3)
    sf = _score_fn(default_database, torch_device, "fa_ljatr")
    t = sf.all_terms()[0]

    def run(key):
        t.setup_poses = lambda _p: (_ for _ in ()).throw(KeyError(key))
        with pytest.raises(KeyError) as info:
            _render(sf, pose)
        return info.value

    err = run("LIG_ATOM_TYPE")
    assert "LIG_ATOM_TYPE" in str(err) and "param_db=context.parameter_database" in str(
        err
    )
    assert run("already mentions param_db=custom").args == (
        "already mentions param_db=custom",
    )


def test_ref_only_score_function_autograd_and_cart_min(default_database, torch_device):
    pose = _seq_pose(["ACDE"], torch_device)
    sf = _score_fn(default_database, torch_device, "ref")
    for sc in (_render(sf, pose), sf.render_block_pair_scoring_module(pose)):
        _, g = _score_and_grad(sc, pose.coords)
        assert g.shape == pose.coords.shape and g.dtype == pose.coords.dtype
        assert_close(g, torch.zeros_like(pose.coords))
    assert_close(
        tmol.run_cart_min(pose, sf, optimizer_kwargs={"max_iter": 3}).coords,
        pose.coords,
    )


def test_beta2016_score_function_returns_isolated_clones(ubq_pdb, torch_device):
    def gw(s, k):
        return float(s.get_weight(ScoreType[k]))

    sf1, sf2 = _beta2016(torch_device), _beta2016(torch_device)
    assert sf1 is not sf2
    orig_rep = gw(sf1, "fa_ljrep")
    assert orig_rep > 0.0 and gw(sf1, "constraint") == 0.0
    sf1.set_weight(ScoreType.fa_ljrep, 0.0)
    sf1.set_weight(ScoreType.constraint, 1.0)
    sf3 = _beta2016(torch_device)
    assert sf3 is not sf1
    for sf in (sf2, sf3):
        assert gw(sf, "fa_ljrep") == pytest.approx(orig_rep)
        assert gw(sf, "constraint") == 0.0
    with torch.inference_mode():
        sf_inf = _beta2016(torch_device)
    sf_inf.set_weight(ScoreType.fa_ljatr, 2.0)
    assert gw(sf_inf, "fa_ljatr") == pytest.approx(2.0)
    pose = _ubq(ubq_pdb, torch_device, 4)
    assert torch.isfinite(_score_and_grad(_render(sf_inf, pose), pose.coords)[1]).all()
    sf_m, sf_r = _beta2016(torch_device), _beta2016(torch_device)
    rm, rc = (
        next(t for t in sf.all_terms() if isinstance(t, tmol.score.RefEnergyTerm))
        for sf in (sf_m, sf_r)
    )
    assert rm.ref_weights is not rc.ref_weights
    assert rm.ref_weights is not sf_r.param_db.scoring.ref.weights
    eb, om = _score_wp(sf_r, pose), rm.ref_weights["MET"]
    rm.ref_weights["MET"] = om + 10.0
    assert rc.ref_weights["MET"] == om
    assert sf_r.param_db.scoring.ref.weights["MET"] == om
    assert_close(_score_wp(sf_m, pose), eb + 10.0 * sf_m.get_weight(ScoreType.ref))
    for sf in (sf_r, _beta2016(torch_device)):
        assert_close(_score_wp(sf, pose), eb, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("first_is_edited", [True, False])
def test_direct_term_options_mutation_isolated_across_render_orders(
    ubq_pdb, default_database, torch_device, first_is_edited
):
    pose = _load(ubq_pdb, torch_device, residue_end=5)
    c = pose.coords * 0.78
    hsf, ssf = (_beta2016(torch_device, default_database) for _ in range(2))
    ssf.set_option("soft_rep", True)
    href, sref = (_score_wp(sf, pose, c) for sf in (hsf, ssf))
    assert abs(float(sref) - float(href)) > 1.0
    tmol.score._memoized_beta2016.cache_clear()
    ed, cl = _beta2016(torch_device), _beta2016(torch_device)
    ed.term_options["soft_rep"] = True
    scores = {
        sf: _score_wp(sf, pose, c) for sf in ((ed, cl) if first_is_edited else (cl, ed))
    }
    assert_close(scores[ed], sref)
    assert_close(scores[cl], href)
    assert_close(_render_beta2016(pose, dev=torch_device)(c), href)
    cloned = ed.clone()
    ed.term_options.clear()
    assert_close(_score_wp(ed, pose, c), href)
    assert_close(_score_wp(cloned, pose, c), sref)


def test_rendered_lj_table_mutation_isolated_across_factory_calls(
    ubq_pdb, torch_device
):
    pose = _load(ubq_pdb, torch_device, residue_end=5)
    tmol.score._memoized_beta2016.cache_clear()
    sfa, sfb = _beta2016(torch_device), _beta2016(torch_device)
    ma, mb = (_render(sf, pose) for sf in (sfa, sfb))
    lj_i = sfa.all_score_types().index(ScoreType.fa_ljatr)

    def find(nm, fn):
        return tuple(
            next(p for p in _term(m.term_modules, nm).term_parameters if fn(p))
            for m in (ma, mb)
        )

    wa, wb = find(
        "LJLK",
        lambda a: torch.is_tensor(a)
        and a.is_floating_point()
        and a.ndim == 2
        and a.size(0) > 1,
    )
    assert wa.data_ptr() != wb.data_ptr()

    def ljv(m, x):
        return m(x, False, False)[lj_i]

    c64 = pose.coords.double()
    o64 = ljv(mb, c64).clone()
    _ = ljv(ma, c64)
    vb = wb._version
    with torch.no_grad():
        wa[:, 1].zero_()
    assert wb._version == vb
    for m, x, want, kw in (
        (ma, pose.coords, torch.zeros_like(o64.float()), {}),
        (ma, c64, torch.zeros_like(o64), {}),
        (mb, c64, o64, {}),
        (mb, pose.coords, o64.float(), {"atol": 1e-4, "rtol": 1e-4}),
    ):
        assert_close(ljv(m, x), want, **kw)
    assert_close(ljv(_render_beta2016(pose, dev=torch_device), c64), o64)
    da, db = find(
        "Dunbrack",
        lambda a: isinstance(a, torch.nn.Parameter) and a.is_floating_point(),
    )
    da.requires_grad_(True)
    assert not db.requires_grad


def test_score_function_clone_preserves_slotted_and_unhashable_custom_terms(
    ubq_pdb, default_database, torch_device
):
    class SlottedHBond(HBondEnergyTerm):
        __slots__ = ("scale",)

        def __init__(self, db, device, scale=2.0):
            super().__init__(db, device=device)
            self.scale = scale

    class ByValueHBond(HBondEnergyTerm):
        __hash__ = None

        def __init__(self, db, device, scale=2.0):
            super().__init__(db, device=device)
            self.scale = scale

        def __eq__(self, other):
            return type(self) is type(other) and self.scale == other.scale

    pose = _load(ubq_pdb, torch_device, residue_end=5)
    for cls in (SlottedHBond, ByValueHBond):

        class CustomSF(ScoreFunction):
            def _create_term_for_score_type(self, st):
                return cls(self.param_db, device=self.device, scale=2.5)

        cloned = _score_fn(
            default_database, torch_device, "hbond", cls=CustomSF
        ).clone()
        t = cloned.all_terms()[0]
        assert isinstance(t, cls) and t.scale == 2.5
        assert torch.isfinite(_score_wp(cloned, pose)).all()


def test_invalid_coordinates_never_reach_native_scoring():
    code = (
        "import pytest, torch, tmol\n"
        "pose = tmol.extended_pose_stack_from_sequences('AG', device=torch.device('cpu'))\n"
        "sfxn = tmol.beta2016_score_function(device=pose.device)\n"
        "for sc in (sfxn.render_whole_pose_scoring_module(pose), "
        "sfxn.render_block_pair_scoring_module(pose)):\n"
        "    for bad in (pose.coords[:, :5], pose.coords.int(), pose.coords.to('meta')):\n"
        "        with pytest.raises(ValueError, match='coordinates'): sc(bad)\n"
    )
    _run_py(code, check=False, timeout=60)
