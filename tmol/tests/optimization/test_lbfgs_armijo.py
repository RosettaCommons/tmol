import pickle
import time
import types
import weakref
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.testing import assert_close

from tmol._load_ext import _load_bridge
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol_core.optimization.setup import validate_settings

_F32, _F64, _I64, _B = torch.float32, torch.float64, torch.int64, torch.bool
_COUNTED_KEYS = tuple(
    "func_evals n_iter t history_start history_count prev_flat_grad prev_loss_vec "
    "x_ref old_dirs_mat old_stps_mat".split()
)
_HUGE_LOSS_CASES = [
    ([2.4e38, 2.2e38, 2.0e38, 1.8e38, 1.6e38, 1.4e38], 1.2e38, 3, 1e-3, 1, False, None),
    ([2e38, 1.9998e38, 1.9996e38, 1.9994e38, 1.9992e38], 1.999e38, 5, 1e-3, 2, True, 2),
    (
        [4.0591188297280775e31, 4.0187295852354084e31, 3.978742289383054e31],
        3.93e31,
        2,
        1e-2,
        1,
        False,
        None,
    ),
]


def _param(vals, **kw):
    return torch.nn.Parameter(torch.tensor(vals, **kw))


def _assert_exact(a, b):
    assert_close(a, b, atol=0, rtol=0)


def _zeros(dev, sh, dt=_F32):
    return torch.zeros(sh, dtype=dt, device=dev)


def _full_f32(dev, sh, val, *, grad=False):
    return torch.full(sh, val, dtype=_F32, device=dev, requires_grad=grad)


def _cuda_or_skip(op):
    if not torch.cuda.is_available():
        pytest.skip(f"CUDA required for {op}")
    return torch.device("cuda")


def _opt_on(start, **kw):
    x = torch.nn.Parameter(start.clone())
    return x, LBFGS_Armijo([x], **kw)


def _legacy_setstate(opt, smap, ov=None, *, match=None):
    leg = LBFGS_Armijo.__new__(LBFGS_Armijo)
    st = {
        "defaults": dict(opt.defaults),
        "state": smap,
        "param_groups": [{**opt.param_groups[0], **(ov or {})}],
    }
    if match is not None:
        with pytest.raises(ValueError, match=match):
            leg.__setstate__(st)
    else:
        leg.__setstate__(st)
    return leg


def _closure(opt, p, fn=None, *, split=None, nan_idx=None):
    def run():
        opt.zero_grad()
        if split is not None:
            sq = p.square()
            loss = (
                torch.stack((sq[:split].sum(), sq[split:].sum()))
                if fn is None
                else fn(p)
            )
            loss.sum().backward()
        else:
            loss = (p * p).sum() if fn is None else fn(p)
            loss.backward()
        if nan_idx is not None:
            p.grad.data[nan_idx] = float("nan")
        return loss

    return run


def _step(opt, p, fn=None, *, split=None, nan_idx=None):
    opt.step(_closure(opt, p, fn, split=split, nan_idx=nan_idx))


def _segment_ids(first, total, dev):
    return torch.tensor([0] * first + [1] * (total - first), dtype=_I64, device=dev)


def _assert_preserved(opt, p, start, split=None):
    assert torch.isfinite(p.data).all()
    if split is None:
        _assert_exact(p.data, start)
        assert opt.state[p]["converged"].cpu().tolist() == [False]
    else:
        assert_close(
            p.data[:split], _zeros(start.device, split, start.dtype), atol=1e-4, rtol=0
        )
        _assert_exact(p.data[split:], start[split:])
        assert opt.state[p]["converged"].cpu().tolist() == [True, False]


def _op1_bufs(dev, *, n=16, m=1, p=1, fd=3.0, fs=4.0):
    return (
        _full_f32(dev, (p, n), fd),
        _full_f32(dev, (p, n), fs),
        _zeros(dev, (p, m, n), _F64),
        _zeros(dev, (p, m, n), _F64),
        _zeros(dev, (p, m, m), _F64),
        _full_f32(dev, (p, n), 1.0),
        _full_f32(dev, (p, n), 9.0),
        torch.empty((0,), dtype=_B, device=dev),
    )


def _op1_args(bufs, x_ref, y):
    return [*bufs[:5], x_ref, y, *bufs[5:]]


def _assert_op1_alias_rejected(br, bufs, w, ro, *, no_grad=False, check_v=True):
    args, d0 = _op1_args(bufs, w, ro), bufs[0].clone()
    vb = (bufs[0]._version, w._version, ro._version) if check_v else None
    with pytest.raises(RuntimeError, match="aliases"):
        br.lbfgs_op(1, args, 0, 1)
    if no_grad:
        with torch.no_grad(), pytest.raises(RuntimeError, match="aliases"):
            br.lbfgs_op(1, args, 0, 1)
    if check_v:
        assert (bufs[0]._version, w._version, ro._version) == vb
    _assert_exact(bufs[0], d0)


def test_lbfgs_releases_closure_after_step(torch_device):
    x = _param([2.0, -3.0], device=torch_device)
    opt = LBFGS_Armijo([x], max_iter=3)
    oref = weakref.ref(opt)

    class Closure:
        def __call__(self):
            oref().zero_grad()
            loss = x.square().sum()
            loss.backward()
            return loss

    c = Closure()
    cref = weakref.ref(c)
    opt.step(c)
    del c
    assert cref() is None
    del opt
    assert oref() is None


class SimpleLJScore:
    def __init__(self, r_m=1.0, epsilon=1.0):
        self.r_m, self.epsilon = r_m, epsilon

    def __call__(self, coords):
        row, col = torch.tril_indices(coords.shape[0], coords.shape[0], offset=-1)
        fd = self.r_m / torch.norm(coords[row] - coords[col], 2, -1)
        fd6 = (fd * fd) ** 3
        self.lj = self.epsilon * (fd6 * fd6 - 3 * fd6)
        self.total_score = 2 * torch.sum(self.lj)
        return self


def _run_counted(vo=None, *, max_iter=6):
    x = torch.tensor([8.0, -3.0], dtype=_F64, requires_grad=True)
    tgt = torch.tensor([1.0, 2.0], dtype=_F64)
    kw = dict(
        lr=1.0, max_iter=max_iter, rtol=1e-8, atol=1e-8, gradtol=1e-12, history_size=4
    )
    if vo is not None:
        kw["value_only_line_search"] = vo
    opt, fh, vh = LBFGS_Armijo([x], **kw), [], []

    def closure():
        opt.zero_grad()
        loss = torch.sum((x - tgt) ** 2)
        loss.backward()
        fh.append(loss.detach().clone())
        return loss

    def vclosure():
        with torch.no_grad():
            loss = torch.sum((x - tgt) ** 2)
        assert not loss.requires_grad
        vh.append(loss.detach().clone())
        return loss

    opt.step(closure, vclosure if vo else None)
    snap = {
        k: v.detach().clone() if torch.is_tensor(v) else v
        for k, v in opt.state[x].items()
        if k in _COUNTED_KEYS
    }
    return x.detach().clone(), x.grad.detach().clone(), tuple(fh), tuple(vh), snap


def _assert_counted_equal(a, e):
    for av, ev in zip(a[:-1], e[:-1]):
        if torch.is_tensor(av):
            assert torch.equal(av, ev)
        else:
            assert len(av) == len(ev) and all(torch.equal(u, v) for u, v in zip(av, ev))
    assert a[-1].keys() == e[-1].keys()
    for k in a[-1]:
        av, ev = a[-1][k], e[-1][k]
        if k in ("old_dirs_mat", "old_stps_mat"):
            av, ev = av[: a[-1]["history_count"]], ev[: e[-1]["history_count"]]
        assert torch.equal(av, ev) if torch.is_tensor(av) else av == ev, k


def _assert_value_only_matches_standard(vo, std):
    for a, e in zip(vo[:2], std[:2]):
        _assert_exact(a, e)
    _assert_exact(vo[2][-1], std[2][-1])
    x, g = vo[:2]
    assert_close(g, 2 * (x - x.new_tensor([1.0, 2.0])))


def test_full_gradient_trial_default_matches_explicit_false_bit_exactly():
    _assert_counted_equal(_run_counted(None), _run_counted(False))


def test_value_only_trials_refresh_gradient_and_are_self_deterministic():
    first = _run_counted(True)
    _assert_counted_equal(first, _run_counted(True))
    _, _, fh, vh, st = first
    assert len(fh) == st["n_iter"] + 1 and len(vh) > 0
    std = _run_counted(False)
    assert len(fh) < len(std[2])
    assert st["func_evals"] == len(fh) + len(vh)
    _assert_value_only_matches_standard(first, std)


def test_value_only_line_search_requires_value_closure():
    x = torch.zeros(1, requires_grad=True)
    opt = LBFGS_Armijo([x], value_only_line_search=True)
    with pytest.raises(ValueError, match="value_only_closure is required"):
        opt.step(lambda: x.sum())


@pytest.mark.parametrize("max_iter", [1, 2])
def test_value_only_matches_standard_at_accepted_iteration_prefix(max_iter):
    _assert_value_only_matches_standard(
        _run_counted(True, max_iter=max_iter), _run_counted(False, max_iter=max_iter)
    )


def test_lbfgs_constructor_and_zero_grad_contracts():
    x, y = _param([0.0]), _param([0.0])
    with pytest.raises(ValueError, match="exactly one parameter tensor"):
        LBFGS_Armijo([x, y])
    named = LBFGS_Armijo([("x", x)])
    assert named.param_groups[0]["params"][0] is x
    assert named.param_groups[0]["param_names"] == ["x"]

    p = _param([2.0, -3.0])
    pos = LBFGS_Armijo(
        [p],
        0.5,
        3,
        1e-5,
        1e-6,
        1e-3,
        4,
        1e-9,
        False,
        torch.tensor([0, 1]),
        True,
        patience=2,
    )
    g = pos.param_groups[0]
    ks = "lr max_iter history_size patience rtol atol gradtol".split()
    assert tuple(g[k] for k in ks) == (0.5, 3, 4, 2, 1e-5, 1e-6, 1e-3)
    assert g["fixed_iterations"] is True and pos.verbose is False
    assert pos._minstep == 1e-9 and pos._n_segments == 2

    saved = LBFGS_Armijo(
        [_param([1.0])], rtol=None, atol=None, gradtol=None, patience=7
    )
    resumed = LBFGS_Armijo([_param([1.0])])
    resumed.load_state_dict(saved.state_dict())
    rg = resumed.param_groups[0]
    assert rg["patience"] == 7 and all(
        rg[n] is None for n in ("rtol", "atol", "gradtol")
    )

    z = _param([1.0, 1.0])
    zopt = LBFGS_Armijo([z])
    z.sum().backward()
    zopt.zero_grad(set_to_none=False)
    assert_close(z.grad, torch.zeros_like(z))
    z.sum().backward()
    zopt.zero_grad()
    assert z.grad is None


@pytest.mark.parametrize("dtype", [_F32, _F64])
@pytest.mark.parametrize("rtol,atol", [(None, None), (0.0, None), (None, 0.0)])
def test_lbfgs_resumes_checkpoint_before_patience(dtype, rtol, atol):
    """Legacy None tolerances and one-step stopping survive a checkpoint load."""
    tol = float(torch.finfo(dtype).eps ** 0.5)
    x = _param([3.0, -2.0, 1.0], dtype=dtype)
    opt = LBFGS_Armijo(
        [x],
        max_iter=1,
        history_size=1,
        gradtol=0.0,
        patience=1,
        rtol=tol if rtol is None else rtol,
        atol=tol if atol is None else atol,
    )

    def fn(p):
        return (p.square() * p.new_tensor([1.0, 10.0, 100.0])).sum()

    _step(opt, x, fn)
    ckpt = deepcopy(opt.state_dict())
    del ckpt["param_groups"][0]["patience"]
    ckpt["param_groups"][0].update(rtol=rtol, atol=atol)
    for st in ckpt["state"].values():
        del st["small_steps"]
    rx, ropt = _opt_on(x.detach())
    ropt.load_state_dict(ckpt)
    ld = ropt.param_groups[0]
    assert ld["patience"] == 1 and "patience" not in ckpt["param_groups"][0]
    assert ropt.defaults["patience"] == 5
    assert all(ld[k] == opt.param_groups[0][k] for k in ("rtol", "atol"))
    _step(opt, x, fn)
    _step(ropt, rx, fn)
    assert_close(rx, x)
    assert ropt.state[rx]["n_iter"] == opt.state[x]["n_iter"]


@pytest.mark.parametrize("n_atoms,history_size", [(100, None), (20, 2)])
def test_lbfgs_armijo_simple_lj(n_atoms, history_size):
    x = torch.randn(n_atoms, 3, device="cpu", dtype=torch.float, requires_grad=True)
    sf = SimpleLJScore(r_m=1.0, epsilon=1.0)
    kw = {"history_size": history_size} if history_size is not None else {}
    opt = LBFGS_Armijo([x], lr=1.0, rtol=1e-2, gradtol=1e-2, **kw)
    cl = _closure(opt, x, lambda p: sf(10 * p).total_score)
    s0 = cl()
    opt.step(cl)
    assert s0 > cl()


def test_large_negative_gradient_does_not_converge():
    x = torch.zeros(1, dtype=_F64, requires_grad=True)
    opt = LBFGS_Armijo([x], max_iter=2, rtol=1e-6, atol=1e-6, gradtol=1.0)
    _step(opt, x, lambda p: -10 * p.sum())
    assert opt.state[x]["n_iter"] == 2
    assert_close(x.grad, torch.tensor([-10.0], dtype=_F64))


def test_short_run_allocates_only_reachable_history():
    x = _param([3.0, -2.0])
    opt = LBFGS_Armijo(
        [x], max_iter=3, history_size=128, rtol=0.0, atol=0.0, gradtol=0.0
    )
    _step(opt, x)
    assert (
        opt.state[x]["old_dirs_mat"].shape[0],
        opt.state[x]["old_stps_mat"].shape[0],
    ) == (2, 2)


@pytest.mark.parametrize("resume", [False, True])
def test_short_steps_preserve_reachable_history(torch_device, resume):
    def run(sched):
        x = _param([3.0, -2.0, 1.0], dtype=_F64, device=torch_device)
        w = x.new_tensor([0.25, 1.5, 3.0])
        opt = LBFGS_Armijo([x], history_size=8, fixed_iterations=True)
        for i, steps in enumerate(sched):
            if resume and i:
                sd = opt.state_dict()
                opt = LBFGS_Armijo([x])
                opt.load_state_dict(sd)
            opt.param_groups[0]["max_iter"] = steps
            _step(opt, x, lambda p: (w * p.square()).sum())
        return x.detach()

    exp = run([6])
    assert_close(run([2, 4]), exp)
    assert_close(run([2, 2, 2]), exp)


def test_reset_reuses_scratch_and_restarts_trajectory():
    init = torch.tensor([3.0, -2.0])
    x, opt = _opt_on(init, max_iter=3, rtol=0.0, atol=0.0, gradtol=0.0)
    cl = _closure(opt, x)
    opt.step(cl)
    first, ptr = x.detach().clone(), opt.state[x]["old_dirs_mat"].data_ptr()
    with torch.no_grad():
        x.copy_(init)
    opt.reset()
    opt.step(cl)
    assert_close(x, first)
    assert opt.state[x]["old_dirs_mat"].data_ptr() == ptr


def test_fixed_iterations_skips_early_convergence():
    x = torch.nn.Parameter(torch.zeros(2))
    opt = LBFGS_Armijo([x], max_iter=4, fixed_iterations=True)
    _step(opt, x)
    assert opt.state[x]["n_iter"] == 4


def test_default_tolerances_do_not_stop_a_descending_run():
    """Many small gradients can still mean a large energy drop."""
    x = torch.nn.Parameter(torch.zeros(10000, dtype=_F64))
    _step(LBFGS_Armijo([x], max_iter=50), x, lambda p: 0.25 * ((p - 1.0) ** 2).sum())
    assert_close(x.detach(), torch.ones_like(x), rtol=0, atol=1e-3)


@pytest.mark.parametrize("patience", [1, 3, 5])
def test_convergence_needs_patience_small_iterations(patience):
    """A segment converges only after patience consecutive small iterations."""
    x = _param([3.0, -2.0, 1.0], dtype=_F64)
    sc = torch.tensor([1.0, 10.0, 100.0], dtype=_F64)
    opt = LBFGS_Armijo([x], max_iter=50, atol=1e9, patience=patience)
    _step(opt, x, lambda p: ((p * sc) ** 2).sum())
    assert opt.state[x]["n_iter"] == patience


@pytest.mark.parametrize("bad_idx", [32, 100, 257])
def test_nan_gradient_does_not_falsely_converge(torch_device, bad_idx):
    """A NaN gradient entry in any warp or loop stride must not trigger convergence."""
    x = torch.nn.Parameter(_zeros(torch_device, (1, 300)))
    opt = LBFGS_Armijo([x], max_iter=2, gradtol=1e-3, atol=None, rtol=None)

    def closure():
        opt.zero_grad()
        x.grad = torch.zeros_like(x)
        x.grad[0, bad_idx] = float("nan")
        return _zeros(torch_device, (1,))

    opt.step(closure)
    assert not bool(opt.state[x]["converged"].any())


def test_rtol_convergence_avoids_premature_float32_scaling_cancellation(torch_device):
    """Normal-magnitude float32 losses near rtol must not prematurely converge due to prescaling."""
    p = torch.nn.Parameter(_zeros(torch_device, (1,)))
    opt = LBFGS_Armijo([p], rtol=0.01, atol=None, gradtol=None, patience=1)
    ctx = types.SimpleNamespace(
        loss_vec=_full_f32(torch_device, (1,), 1.981386661529541),
        prev_loss_vec=_full_f32(torch_device, (1,), 2.001300096511841),
        flat_grad=_full_f32(torch_device, (1,), 1.0),
        small_steps=_zeros(torch_device, (1,), _I64),
        converged=_zeros(torch_device, (1,), _B),
        stalled=_zeros(torch_device, (1,), _B),
        needs_reset=_zeros(torch_device, (1,), _B),
        atol=None,
        rtol=0.01,
        gradtol=None,
        patience=1,
    )
    opt._update_convergence(ctx)
    assert not bool(ctx.converged.item())


@pytest.mark.xfail(reason="sparse tensor _copy failure in torch 1.6")
def test_lbfgs_armijo_sparse():
    a = torch.sparse_coo_tensor(
        torch.LongTensor([[0, 0, 1], [0, 1, 1]]),
        torch.FloatTensor([2, 3, 4]),
        [2, 2],
        requires_grad=True,
    )
    opt = LBFGS_Armijo([a], lr=0.1, rtol=1e-8, atol=1e-8, gradtol=1e-8)
    cl = _closure(opt, a, lambda p: (p.coalesce().values().sum()) ** 2)
    s0 = cl()
    opt.step(cl)
    assert s0 > cl()


@pytest.mark.parametrize("first_segment_size", [6, 7])
def test_lbfgs_armijo_wrapped_segment_histories(torch_device, first_segment_size):
    x = torch.nn.Parameter(torch.linspace(-2, 2, 12, dtype=_F64, device=torch_device))
    curv = torch.tensor(
        [1, 2, 4, 8, 1, 2, 4, 8, 4, 2, 1, 8], dtype=_F64, device=torch_device
    )
    opt = LBFGS_Armijo(
        [x],
        segment_ids=_segment_ids(first_segment_size, 12, torch_device),
        history_size=2,
        max_iter=80,
        rtol=0,
        atol=0,
        gradtol=1e-8,
    )

    def fn(p):
        t = curv * (p - 1).square()
        return torch.stack((t[:first_segment_size].sum(), t[first_segment_size:].sum()))

    _step(opt, x, fn, split=first_segment_size)
    assert opt.state[x]["n_iter"] > 4
    assert_close(x, torch.ones_like(x), atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    "losses,fallback,max_iter,rtol,patience,expect_conv,expect_iter",
    _HUGE_LOSS_CASES,
    ids=["large_drop", "small_drop", "borderline"],
)
def test_lbfgs_armijo_huge_loss_convergence_no_overflow(
    torch_device, losses, fallback, max_iter, rtol, patience, expect_conv, expect_iter
):
    """Relative tolerance check on ~1e38 float32 losses must not overflow to Inf/NaN."""
    x = _param([1.0, 2.0], dtype=_F32, device=torch_device)
    opt = LBFGS_Armijo(
        [x],
        max_iter=max_iter,
        rtol=rtol,
        atol=None,
        gradtol=None,
        patience=patience,
        lr=1.0,
        segment_ids=_zeros(torch_device, 2, _I64),
    )
    seq = iter(losses)

    def closure():
        opt.zero_grad()
        x.grad = torch.ones_like(x)
        return _full_f32(torch_device, (1,), next(seq, fallback))

    opt.step(closure)
    assert torch.isfinite(x).all()
    st = opt.state[x]
    if expect_conv:
        assert bool(st["converged"].all()) and st["n_iter"] == expect_iter
    else:
        assert not bool(st["converged"].any())


def test_lbfgs_op3_requires_contiguous_flat_grad():
    """lbfgs_op(3) writes back into flat_grad and must reject non-contiguous buffers."""
    dev = _cuda_or_skip("lbfgs_op(3)")
    pn, p1 = (1, 4), (1,)
    specs = (
        [(pn, _F32)] * 3
        + [None, (pn, _F32), (p1, _F32), ((8,), _F32), (p1, _I64), ((4,), _B)]
        + [(p1, _F32)]
        + [(p1, _B)] * 4
        + [(p1, _I64), ((7,), torch.int32), ((10,), _F64)]
    )
    args = [
        _zeros(dev, (1, 8))[:, ::2] if s is None else _zeros(dev, *s) for s in specs
    ]
    with pytest.raises(RuntimeError, match="contiguous"):
        _load_bridge().lbfgs_op(3, args, 0, 0)


def test_lbfgs_op1_readonly_y_grad_and_latency(torch_device):
    """lbfgs_op(1) treats y as read-only for autograd/version tracking and stays fast."""
    br, n = _load_bridge(), 16384
    bufs = _op1_bufs(torch_device, n=n, fd=0.0, fs=0.0)
    x_ref = _zeros(torch_device, (1, n))
    bufs[6].fill_(1.0)
    yb = _full_f32(torch_device, (1, n), 1.0, grad=True)
    y = yb * 2.0
    args = _op1_args(bufs, x_ref, y)
    br.lbfgs_op(1, args, 0, 1)

    loss, vy, vd = y.square().sum(), y._version, bufs[0]._version
    with torch.no_grad():
        br.lbfgs_op(1, args, 0, 1)
    assert y._version == vy and bufs[0]._version == vd + 1
    loss.backward()
    assert_close(yb.grad, torch.full_like(yb, 8.0))

    fargs = _op1_args(bufs, x_ref, y.detach())
    for _ in range(3):
        br.lbfgs_op(1, fargs, 0, 1)
    sync = torch.cuda.synchronize if torch_device.type == "cuda" else (lambda _: None)
    sync(torch_device)
    t0 = time.perf_counter()
    for _ in range(10):
        br.lbfgs_op(1, fargs, 0, 1)
    sync(torch_device)
    el = (time.perf_counter() - t0) / 10
    assert el < 5e-3, f"lbfgs_op(1) too slow: {el * 1e3:.3f} ms"


@pytest.mark.parametrize(
    "y_requires_grad", [True, False], ids=["grad_y", "saved_nograd_y"]
)
def test_lbfgs_op1_rejects_aliased_readonly_y(torch_device, y_requires_grad):
    """Writable DLPack alias of a saved/grad-tracked read-only y must fail before mutation."""
    br, bufs = _load_bridge(), _op1_bufs(torch_device)
    leaf = _full_f32(torch_device, (1, 16), 1.0, grad=True)
    if y_requires_grad:
        y = leaf * 2.0
        loss, eg = y.square().sum(), 8.0
    else:
        y = _full_f32(torch_device, (1, 16), 2.0)
        assert not y.requires_grad
        loss, eg = (leaf * y).sum(), 2.0
    alias = torch.from_dlpack(y.detach())
    y0 = y.detach().clone()
    _assert_op1_alias_rejected(br, bufs, alias, y, no_grad=True)
    _assert_exact(y.detach(), y0)
    loss.backward()
    assert_close(leaf.grad, torch.full_like(leaf, eg))


@pytest.mark.parametrize("same_wrapper", [False, True])
def test_lbfgs_op1_rejects_inference_mode_dlpack_alias(torch_device, same_wrapper):
    """Inference-mode DLPack aliases of a saved tensor must fail before mutation."""
    br = _load_bridge()
    p = _full_f32(torch_device, (1, 16), 1.0, grad=True)
    y = _full_f32(torch_device, (1, 16), 2.0)
    loss = (p * y).sum()
    assert y._version == 0
    with torch.inference_mode():
        bufs, w = _op1_bufs(torch_device), torch.from_dlpack(y)
        _assert_op1_alias_rejected(
            br, bufs, w, w if same_wrapper else torch.from_dlpack(y), check_v=False
        )
    _assert_exact(y, torch.full_like(y, 2.0))
    assert y._version == 0
    loss.backward()
    assert_close(p.grad, torch.full_like(p, 2.0))


def test_lbfgs_op2_converged_stalled_readonly():
    """lbfgs_op(2) reads converged/stalled (slots 15, 16) without bumping their versions."""
    dev = _cuda_or_skip("lbfgs_op(2)")
    br = _load_bridge()
    with torch.inference_mode():
        c_inf, s_inf = _zeros(dev, (1,), _B), _zeros(dev, (1,), _B)

    def mk(conv, stall):
        hm = _zeros(dev, (7,), torch.int32)
        hm[2] = -1
        ps = torch.tensor(
            [1.0, 1e-12, 0.5, 0.1, 0.8, 1e-5, 1e-5, 1e-5, 1.0, 0.0],
            dtype=_F64,
            device=dev,
        )
        mid = (
            [((2, 1, 4), _F32)] * 2
            + [((1, 2, 4), _F64)] * 2
            + [((1, 2, 2), _F64), ((1, 4), _F64), ((32,), _F64)]
        )
        return [
            _full_f32(dev, (1, 4), 1.0),
            _zeros(dev, (1, 4)),
            _zeros(dev, (1, 4)),
            _full_f32(dev, (1, 4), 1.0),
            _zeros(dev, (1, 4)),
            _zeros(dev, (1, 4)),
            *(_zeros(dev, *s) for s in mid),
            _full_f32(dev, (1,), 1.0),
            _zeros(dev, (8, 1)),
            conv,
            stall,
            _zeros(dev, (1,), _B),
            _zeros(dev, (1,), _B),
            _zeros(dev, (4, 1), _B),
            hm,
            ps,
        ]

    conv, stall = _zeros(dev, (1,), _B), _zeros(dev, (1,), _B)
    args = mk(conv, stall)
    vc, vs, vd = conv._version, stall._version, args[5]._version
    br.lbfgs_op(2, args, 0, 0)
    assert conv._version == vc and stall._version == vs
    assert args[5]._version == vd + 1
    br.lbfgs_op(2, mk(c_inf, s_inf), 0, 0)


@pytest.mark.parametrize("dtype", [_F32, _F64])
@pytest.mark.parametrize("first_segment_size", [2, 3])
@pytest.mark.parametrize("gradtol", [None, 1e-4])
def test_lbfgs_armijo_nan_gradient_preserves_coords_and_convergence(
    torch_device, dtype, first_segment_size, gradtol
):
    start = torch.tensor([3.0, -2.0, 1.5, -0.5], dtype=dtype, device=torch_device)
    kw = {
        "rtol": 1e-4,
        "atol": 1e-4,
        **({"gradtol": gradtol} if gradtol is not None else {}),
    }
    x, opt = _opt_on(
        start,
        max_iter=20,
        segment_ids=_segment_ids(first_segment_size, 4, torch_device),
        **kw,
    )
    _step(opt, x, split=first_segment_size, nan_idx=first_segment_size)
    _assert_preserved(opt, x, start, first_segment_size)
    xs, os_ = _opt_on(start, max_iter=10, **kw)
    _step(os_, xs, nan_idx=0)
    _assert_preserved(os_, xs, start)


@pytest.mark.parametrize("dtype", [_F32, _F64])
@pytest.mark.parametrize("energy_tol", [(1e-4, 1e-4), (None, None)])
@pytest.mark.parametrize("first_segment_size", [2, 3])
def test_lbfgs_armijo_nan_loss_zero_grad_does_not_converge(
    torch_device, dtype, energy_tol, first_segment_size
):
    rtol, atol = energy_tol
    start = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=dtype, device=torch_device)
    seg = _segment_ids(first_segment_size, 4, torch_device)
    for sids, lv, exp in (
        (seg, [0.0, float("nan")], [True, False]),
        (None, float("nan"), [False]),
    ):
        x, opt = _opt_on(
            start, max_iter=10, rtol=rtol, atol=atol, gradtol=1e-4, segment_ids=sids
        )

        def closure(opt=opt, x=x, lv=lv):
            opt.zero_grad()
            x.grad = torch.zeros_like(x.data)
            return torch.tensor(lv, dtype=dtype, device=torch_device)

        opt.step(closure)
        assert torch.isfinite(x.data).all()
        assert opt.state[x]["converged"].cpu().tolist() == exp


@pytest.mark.parametrize("first_segment_size", [1, 2])
def test_lbfgs_armijo_divergent_exp_rejects_nonfinite_trial(
    torch_device, first_segment_size
):
    s0 = torch.tensor([0.85], dtype=_F32, device=torch_device)
    x, opt = _opt_on(s0, max_iter=5)
    _step(opt, x, lambda p: -torch.exp(100.0 * p).sum())
    _assert_preserved(opt, x, s0)

    n = first_segment_size
    start = torch.tensor([2.0] * n + [0.85], dtype=_F32, device=torch_device)
    xm, om = _opt_on(
        start,
        max_iter=20,
        rtol=1e-4,
        atol=1e-4,
        segment_ids=_segment_ids(n, n + 1, torch_device),
    )
    _step(
        om,
        xm,
        lambda p: torch.stack((p[:n].square().sum(), -torch.exp(100.0 * p[n:]).sum())),
        split=n,
    )
    _assert_preserved(om, xm, start, n)


@pytest.mark.parametrize("value_only", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_lbfgs_armijo_pickle_roundtrip_preserves_state_and_step(
    torch_device, value_only, ragged
):
    x = _param([3.0, -2.0, 4.0, -1.0], dtype=_F64, device=torch_device)
    opt = LBFGS_Armijo(
        [x],
        max_iter=2,
        minstep=1e-9,
        verbose=False,
        segment_ids=_segment_ids(3, 4, torch_device) if ragged else None,
        value_only_line_search=value_only,
    )

    def closures(p):
        def vc():
            sq = p.square()
            return torch.stack((sq[:3].sum(), sq[3:].sum())) if ragged else sq.sum()

        def c():
            p.grad = None
            loss = vc()
            loss.sum().backward()
            return loss

        return c, vc if value_only else None

    c1, vc1 = closures(x)
    opt.step(c1, value_only_closure=vc1)
    res = pickle.loads(pickle.dumps(opt))
    assert res._minstep == 1e-9
    assert res.value_only_line_search is value_only and res._n_segments == (
        2 if ragged else 1
    )
    p = res.param_groups[0]["params"][0]
    c2, vc2 = closures(p)
    res.step(c2, value_only_closure=vc2)
    assert torch.isfinite(p).all()
    res.reset()
    res.param_groups[0]["max_iter"] = 40
    res.step(c2, value_only_closure=vc2)
    assert_close(p.data, torch.zeros_like(p), atol=1e-5, rtol=0)

    lp = _param([2.0, -1.0], dtype=_F64, device=torch_device)
    leg = _legacy_setstate(opt, {lp: {}}, {"params": [lp]})
    leg.reset()
    _step(leg, lp)
    assert torch.isfinite(lp).all()


@pytest.mark.parametrize(
    "bad_minstep", [None, 0, 0.0, -1e-6, float("nan"), float("inf"), True]
)
def test_lbfgs_armijo_rejects_nonpositive_or_nonfinite_minstep(
    bad_minstep, torch_device
):
    x = torch.nn.Parameter(torch.ones(2, device=torch_device))
    with pytest.raises(ValueError, match="minstep"):
        LBFGS_Armijo([x], minstep=bad_minstep)
    grp = dict(
        lr=1.0,
        max_iter=5,
        rtol=1e-4,
        atol=1e-4,
        gradtol=1e-4,
        history_size=5,
        patience=1,
        minstep=1e-6,
    )
    with pytest.raises(ValueError, match="minstep"):
        validate_settings(grp, False, minstep=bad_minstep)


def test_lbfgs_armijo_fp32_underflowing_minstep_with_nan_objective_terminates(
    torch_device,
):
    x = _param([2.0, -3.0], dtype=_F32, device=torch_device)
    opt, calls = LBFGS_Armijo([x], max_iter=2, minstep=1e-100), 0

    def closure():
        nonlocal calls
        calls += 1
        assert calls <= 256, f"line search did not terminate (calls={calls})"
        if calls == 1:
            return _closure(opt, x)()
        opt.zero_grad()
        x.grad = torch.ones_like(x)
        return torch.tensor(float("nan"), dtype=_F32, device=torch_device)

    opt.step(closure)
    assert calls <= 256 and torch.isfinite(x.data).all()


def test_lbfgs_armijo_scalar_tensor_lr_accepted_and_invalid_rejected(torch_device):
    def t(v, dt=None):
        return torch.tensor(v, dtype=dt, device=torch_device)

    for lr in (
        t(0.5, _F32),
        t(0.5, torch.bfloat16),
        np.float32(0.5),
        np.array(0.5, np.float64),
    ):
        x = _param([3.0, -2.0], dtype=_F32, device=torch_device)
        _step(LBFGS_Armijo([x], lr=lr, atol=x.new_tensor(1e-2), max_iter=10), x)
        assert float(x.detach().square().sum()) < 1e-3
    for bad in (
        t([0.5], _F32),
        t(True),
        t(float("nan")),
        t(0.0),
        np.array([0.5]),
        np.bool_(True),
    ):
        with pytest.raises(ValueError, match="lr"):
            LBFGS_Armijo([_param([1.0, 1.0], device=torch_device)], lr=bad)


def test_lbfgs_armijo_legacy_multisegment_unpickle_raises(torch_device):
    x = _param([3.0, -2.0, 4.0, -1.0], dtype=_F64, device=torch_device)
    opt = LBFGS_Armijo([x], max_iter=2, segment_ids=_segment_ids(2, 4, torch_device))
    _step(opt, x, split=2)
    _legacy_setstate(opt, {x: dict(opt.state[x])}, match="segment metadata")


@pytest.mark.parametrize("dtype", [_F32, _F64])
def test_masked_history_slot_and_gram_update(
    torch_device: torch.device, dtype: torch.dtype
) -> None:
    """Only the selected slot and Gram row/column change for each pose."""
    poses, cap, size = 3, 4, 257
    data = torch.arange(poses * size, device=torch_device).reshape(poses, size)
    y, s = (data % 7).to(dtype), (data % 5 - 2).to(dtype)
    x, keep = -y, torch.tensor([False, True, False], device=torch_device)
    Y, S = (v.double()[:, None].repeat(1, cap, 1) for v in (y, s))
    SY = torch.full((poses, cap, cap), -1.0, device=torch_device).double()
    ref = torch.ones_like(x)
    dirs, stps = (torch.full_like(x, float("nan")) for _ in range(2))
    _load_bridge().lbfgs_op(1, [dirs, stps, Y, S, SY, ref, y, s, x, keep], 2, 3)

    ys, ss = (torch.where(keep[:, None], v, 0) for v in (y, s))
    ey, es = (v.double()[:, None].repeat(1, cap, 1) for v in (y, s))
    ey[:, 2], es[:, 2] = ys, ss
    gram = es @ ey.transpose(1, 2)
    esy = torch.full_like(SY, -1)
    esy[:, 2, :3], esy[:, :3, 2] = gram[:, 2, :3], gram[:, :3, 2]
    _assert_exact(
        (dirs, stps, Y, S, SY, ref),
        (ys, ss, ey, es, esy, torch.where(keep[:, None], x, 1)),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("depth", [1, 31, 32, 33])
def test_rotated_direction_across_warp_boundary(depth: int) -> None:
    from tmol.tests.optimization.test_lbfgs_native_direction import _direction, _history

    h = _history(2, 40, 67, depth, _F64)
    exp = _direction(*h, depth, depth - 1)
    act = _direction(*(t.cuda() for t in h), depth, depth - 1)
    assert_close(act.cpu(), exp, atol=1e-12, rtol=1e-12)
