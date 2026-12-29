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


def _param(values, **kwargs):
    return torch.nn.Parameter(torch.tensor(values, **kwargs))


def _eq(actual, expected):
    assert_close(actual, expected, atol=0, rtol=0)


def _z(device, shape, dtype=torch.float32):
    return torch.zeros(shape, dtype=dtype, device=device)


def _f32(device, shape, val, *, grad=False):
    return torch.full(
        shape, val, dtype=torch.float32, device=device, requires_grad=grad
    )


def _cuda_or_skip(op_name):
    if not torch.cuda.is_available():
        pytest.skip(f"CUDA required for {op_name}")
    return torch.device("cuda")


def _opt_on(start, **kwargs):
    x = torch.nn.Parameter(start.clone())
    return x, LBFGS_Armijo([x], **kwargs)


def _legacy_setstate(opt, state_map, group_overrides=None, *, match=None):
    legacy = LBFGS_Armijo.__new__(LBFGS_Armijo)
    group = {**opt.param_groups[0], **(group_overrides or {})}
    state = {
        "defaults": dict(opt.defaults),
        "state": state_map,
        "param_groups": [group],
    }
    if match is not None:
        with pytest.raises(ValueError, match=match):
            legacy.__setstate__(state)
    else:
        legacy.__setstate__(state)
    return legacy


def _quad_closure(optimizer, param, fn=None, *, post_backward=None):
    def closure():
        optimizer.zero_grad()
        loss = (param * param).sum() if fn is None else fn(param)
        loss.backward()
        if post_backward is not None:
            post_backward(param)
        return loss

    return closure


def _step_quad(opt, param, fn=None, *, post_backward=None):
    opt.step(_quad_closure(opt, param, fn, post_backward=post_backward))


def _nan_grad(idx):
    def _poison(p):
        p.grad.data[idx] = float("nan")

    return _poison


def _two_seg_closure(opt, param, split, *, fn=None, post_backward=None):
    def closure():
        opt.zero_grad()
        sq = param.square()
        loss = (
            torch.stack((sq[:split].sum(), sq[split:].sum()))
            if fn is None
            else fn(param)
        )
        loss.sum().backward()
        if post_backward is not None:
            post_backward(param)
        return loss

    return closure


def _segment_ids(first_size, total, device):
    return torch.tensor(
        [0] * first_size + [1] * (total - first_size), dtype=torch.int64, device=device
    )


def _assert_single_preserved(opt, param, expected):
    assert torch.isfinite(param.data).all()
    _eq(param.data, expected)
    assert opt.state[param]["converged"].cpu().tolist() == [False]


def _assert_two_seg_converged_and_preserved(opt, param, start, split):
    assert torch.isfinite(param.data).all()
    assert_close(
        param.data[:split], _z(start.device, split, start.dtype), atol=1e-4, rtol=0
    )
    _eq(param.data[split:], start[split:])
    assert opt.state[param]["converged"].cpu().tolist() == [True, False]


def _make_op1_buffers(device, *, n=16, m_cap=1, p=1, fill_dirs=3.0, fill_stps=4.0):
    f64 = torch.float64
    return (
        _f32(device, (p, n), fill_dirs),
        _f32(device, (p, n), fill_stps),
        _z(device, (p, m_cap, n), f64),
        _z(device, (p, m_cap, n), f64),
        _z(device, (p, m_cap, m_cap), f64),
        _f32(device, (p, n), 1.0),
        _f32(device, (p, n), 9.0),
        torch.empty((0,), dtype=torch.bool, device=device),
    )


def _op1_args(bufs, x_ref, y):
    return [*bufs[:5], x_ref, y, *bufs[5:]]


def _assert_op1_alias_rejected(
    bridge, bufs, w, ro, *, also_no_grad=False, check_versions=True
):
    args, dirs_orig = _op1_args(bufs, w, ro), bufs[0].clone()
    v_before = (bufs[0]._version, w._version, ro._version) if check_versions else None
    with pytest.raises(RuntimeError, match="aliases"):
        bridge.lbfgs_op(1, args, 0, 1)
    if also_no_grad:
        with torch.no_grad(), pytest.raises(RuntimeError, match="aliases"):
            bridge.lbfgs_op(1, args, 0, 1)
    if check_versions:
        assert (bufs[0]._version, w._version, ro._version) == v_before
    _eq(bufs[0], dirs_orig)


def test_lbfgs_releases_closure_after_step(torch_device):
    x = _param([2.0, -3.0], device=torch_device)
    optimizer = LBFGS_Armijo([x], max_iter=3)
    optimizer_ref = weakref.ref(optimizer)

    class Closure:
        def __call__(self):
            optimizer_ref().zero_grad()
            loss = x.square().sum()
            loss.backward()
            return loss

    closure = Closure()
    closure_ref = weakref.ref(closure)
    optimizer.step(closure)
    del closure
    assert closure_ref() is None
    del optimizer
    assert optimizer_ref() is None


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


_COUNTED_STATE_KEYS = tuple(
    "func_evals n_iter t history_start history_count prev_flat_grad prev_loss_vec "
    "x_ref old_dirs_mat old_stps_mat".split()
)


def _run_counted_quadratic(value_only_line_search=None, *, max_iter=6):
    x = torch.tensor([8.0, -3.0], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([1.0, 2.0], dtype=x.dtype)
    kw = dict(
        lr=1.0, max_iter=max_iter, rtol=1e-8, atol=1e-8, gradtol=1e-12, history_size=4
    )
    if value_only_line_search is not None:
        kw["value_only_line_search"] = value_only_line_search
    opt = LBFGS_Armijo([x], **kw)
    full_hist, val_hist = [], []

    def closure():
        opt.zero_grad()
        loss = torch.sum((x - target) ** 2)
        loss.backward()
        full_hist.append(loss.detach().clone())
        return loss

    def value_only_closure():
        with torch.no_grad():
            loss = torch.sum((x - target) ** 2)
        assert not loss.requires_grad
        val_hist.append(loss.detach().clone())
        return loss

    opt.step(closure, value_only_closure if value_only_line_search else None)
    snap = {
        k: v.detach().clone() if torch.is_tensor(v) else v
        for k, v in opt.state[x].items()
        if k in _COUNTED_STATE_KEYS
    }
    return (
        x.detach().clone(),
        x.grad.detach().clone(),
        tuple(full_hist),
        tuple(val_hist),
        snap,
    )


def _assert_counted_runs_equal(actual, expected):
    for av, ev in zip(actual[:-1], expected[:-1]):
        if torch.is_tensor(av):
            assert torch.equal(av, ev)
        else:
            assert len(av) == len(ev) and all(torch.equal(a, b) for a, b in zip(av, ev))
    assert actual[-1].keys() == expected[-1].keys()
    for key in actual[-1]:
        av, ev = actual[-1][key], expected[-1][key]
        if key in ("old_dirs_mat", "old_stps_mat"):
            # Only populated history slots are initialized and consumed.
            av = av[: actual[-1]["history_count"]]
            ev = ev[: expected[-1]["history_count"]]
        assert torch.equal(av, ev) if torch.is_tensor(av) else av == ev, key


def _assert_value_only_matches_standard(value_only, standard):
    for actual, expected in zip(value_only[:2], standard[:2]):
        _eq(actual, expected)
    _eq(value_only[2][-1], standard[2][-1])
    x, gradient = value_only[:2]
    assert_close(gradient, 2 * (x - x.new_tensor([1.0, 2.0])))


def test_full_gradient_trial_default_matches_explicit_false_bit_exactly():
    _assert_counted_runs_equal(
        _run_counted_quadratic(None), _run_counted_quadratic(False)
    )


def test_value_only_trials_refresh_gradient_and_are_self_deterministic():
    first = _run_counted_quadratic(True)
    _assert_counted_runs_equal(first, _run_counted_quadratic(True))

    _, _, full_history, value_history, state = first
    assert len(full_history) == state["n_iter"] + 1 and len(value_history) > 0
    standard = _run_counted_quadratic(False)
    assert len(full_history) < len(standard[2])
    assert state["func_evals"] == len(full_history) + len(value_history)
    _assert_value_only_matches_standard(first, standard)


def test_value_only_line_search_requires_value_closure():
    x = torch.zeros(1, requires_grad=True)
    opt = LBFGS_Armijo([x], value_only_line_search=True)
    with pytest.raises(ValueError, match="value_only_closure is required"):
        opt.step(lambda: x.sum())


@pytest.mark.parametrize("max_iter", [1, 2])
def test_value_only_matches_standard_at_accepted_iteration_prefix(max_iter):
    _assert_value_only_matches_standard(
        _run_counted_quadratic(True, max_iter=max_iter),
        _run_counted_quadratic(False, max_iter=max_iter),
    )


def test_lbfgs_constructor_and_zero_grad_contracts():
    x, y = _param([0.0]), _param([0.0])
    with pytest.raises(ValueError, match="exactly one parameter tensor"):
        LBFGS_Armijo([x, y])

    named_opt = LBFGS_Armijo([("x", x)])
    assert named_opt.param_groups[0]["params"][0] is x
    assert named_opt.param_groups[0]["param_names"] == ["x"]

    p = _param([2.0, -3.0])
    pos_args = (0.5, 3, 1e-5, 1e-6, 1e-3, 4, 1e-9, False, torch.tensor([0, 1]), True)
    pos_opt = LBFGS_Armijo([p], *pos_args, patience=2)
    g = pos_opt.param_groups[0]
    keys = "lr max_iter history_size patience rtol atol gradtol".split()
    assert tuple(g[k] for k in keys) == (0.5, 3, 4, 2, 1e-5, 1e-6, 1e-3)
    assert g["fixed_iterations"] is True and pos_opt.verbose is False
    assert pos_opt._minstep == 1e-9 and pos_opt._n_segments == 2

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
    z_opt = LBFGS_Armijo([z])
    z.sum().backward()
    z_opt.zero_grad(set_to_none=False)
    assert_close(z.grad, torch.zeros_like(z))
    z.sum().backward()
    z_opt.zero_grad()
    assert z.grad is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rtol,atol", [(None, None), (0.0, None), (None, 0.0)])
def test_lbfgs_resumes_checkpoint_before_patience(dtype, rtol, atol):
    """Legacy None tolerances and one-step stopping survive a checkpoint load."""
    tol = float(torch.finfo(dtype).eps ** 0.5)
    x = _param([3.0, -2.0, 1.0], dtype=dtype)
    kw = dict(max_iter=1, history_size=1, gradtol=0.0, patience=1)
    opt = LBFGS_Armijo(
        [x],
        rtol=tol if rtol is None else rtol,
        atol=tol if atol is None else atol,
        **kw,
    )

    def fn(p):
        return (p.square() * p.new_tensor([1.0, 10.0, 100.0])).sum()

    _step_quad(opt, x, fn)
    ckpt = deepcopy(opt.state_dict())
    del ckpt["param_groups"][0]["patience"]
    ckpt["param_groups"][0].update(rtol=rtol, atol=atol)
    for state in ckpt["state"].values():
        del state["small_steps"]
    resumed_x, resumed = _opt_on(x.detach())
    resumed.load_state_dict(ckpt)
    loaded = resumed.param_groups[0]
    assert loaded["patience"] == 1 and "patience" not in ckpt["param_groups"][0]
    assert resumed.defaults["patience"] == 5
    assert all(loaded[k] == opt.param_groups[0][k] for k in ("rtol", "atol"))
    _step_quad(opt, x, fn)
    _step_quad(resumed, resumed_x, fn)
    assert_close(resumed_x, x)
    assert resumed.state[resumed_x]["n_iter"] == opt.state[x]["n_iter"]


@pytest.mark.parametrize("n_atoms,history_size", [(100, None), (20, 2)])
def test_lbfgs_armijo_simple_lj(n_atoms, history_size):
    x = torch.randn(n_atoms, 3, device="cpu", dtype=torch.float, requires_grad=True)
    scorefunc = SimpleLJScore(r_m=1.0, epsilon=1.0)
    kw = {"history_size": history_size} if history_size is not None else {}
    optimizer = LBFGS_Armijo([x], lr=1.0, rtol=1e-2, gradtol=1e-2, **kw)
    closure = _quad_closure(optimizer, x, lambda p: scorefunc(10 * p).total_score)
    score_start = closure()
    optimizer.step(closure)
    assert score_start > closure()


def test_large_negative_gradient_does_not_converge():
    x = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = LBFGS_Armijo([x], max_iter=2, rtol=1e-6, atol=1e-6, gradtol=1.0)
    _step_quad(opt, x, lambda p: -10 * p.sum())
    assert opt.state[x]["n_iter"] == 2
    assert_close(x.grad, torch.tensor([-10.0], dtype=x.dtype))


def test_short_run_allocates_only_reachable_history():
    x = _param([3.0, -2.0])
    opt = LBFGS_Armijo(
        [x], max_iter=3, history_size=128, rtol=0.0, atol=0.0, gradtol=0.0
    )
    _step_quad(opt, x)
    assert (
        opt.state[x]["old_dirs_mat"].shape[0],
        opt.state[x]["old_stps_mat"].shape[0],
    ) == (2, 2)


@pytest.mark.parametrize("resume", [False, True])
def test_short_steps_preserve_reachable_history(torch_device, resume):
    def run(schedule):
        x = _param([3.0, -2.0, 1.0], dtype=torch.float64, device=torch_device)
        weights = x.new_tensor([0.25, 1.5, 3.0])
        opt = LBFGS_Armijo([x], history_size=8, fixed_iterations=True)
        for i, steps in enumerate(schedule):
            if resume and i:
                state = opt.state_dict()
                opt = LBFGS_Armijo([x])
                opt.load_state_dict(state)
            opt.param_groups[0]["max_iter"] = steps
            _step_quad(opt, x, lambda p: (weights * p.square()).sum())
        return x.detach()

    expected = run([6])
    assert_close(run([2, 4]), expected)
    assert_close(run([2, 2, 2]), expected)


def test_reset_reuses_scratch_and_restarts_trajectory():
    initial = torch.tensor([3.0, -2.0])
    x, opt = _opt_on(initial, max_iter=3, rtol=0.0, atol=0.0, gradtol=0.0)
    closure = _quad_closure(opt, x)
    opt.step(closure)
    first, history_ptr = x.detach().clone(), opt.state[x]["old_dirs_mat"].data_ptr()
    with torch.no_grad():
        x.copy_(initial)
    opt.reset()
    opt.step(closure)
    assert_close(x, first)
    assert opt.state[x]["old_dirs_mat"].data_ptr() == history_ptr


def test_fixed_iterations_skips_early_convergence():
    x = torch.nn.Parameter(torch.zeros(2))
    opt = LBFGS_Armijo([x], max_iter=4, fixed_iterations=True)
    _step_quad(opt, x)
    assert opt.state[x]["n_iter"] == 4


def test_default_tolerances_do_not_stop_a_descending_run():
    """Many small gradients can still mean a large energy drop."""
    x = torch.nn.Parameter(torch.zeros(10000, dtype=torch.float64))
    opt = LBFGS_Armijo([x], max_iter=50)
    _step_quad(opt, x, lambda p: 0.25 * ((p - 1.0) ** 2).sum())
    assert_close(x.detach(), torch.ones_like(x), rtol=0, atol=1e-3)


@pytest.mark.parametrize("patience", [1, 3, 5])
def test_convergence_needs_patience_small_iterations(patience):
    """A segment converges only after patience consecutive small iterations."""
    x = _param([3.0, -2.0, 1.0], dtype=torch.float64)
    scale = torch.tensor([1.0, 10.0, 100.0], dtype=torch.float64)
    opt = LBFGS_Armijo([x], max_iter=50, atol=1e9, patience=patience)
    _step_quad(opt, x, lambda p: ((p * scale) ** 2).sum())
    assert opt.state[x]["n_iter"] == patience


@pytest.mark.parametrize("bad_idx", [32, 100, 257])
def test_nan_gradient_does_not_falsely_converge(torch_device, bad_idx):
    """A NaN gradient entry in any warp or loop stride must not trigger convergence."""
    x = torch.nn.Parameter(_z(torch_device, (1, 300)))
    opt = LBFGS_Armijo([x], max_iter=2, gradtol=1e-3, atol=None, rtol=None)

    def closure():
        opt.zero_grad()
        x.grad = torch.zeros_like(x)
        x.grad[0, bad_idx] = float("nan")
        return _z(torch_device, (1,))

    opt.step(closure)
    assert not bool(opt.state[x]["converged"].any())


def test_rtol_convergence_avoids_premature_float32_scaling_cancellation(torch_device):
    """Normal-magnitude float32 losses near rtol must not prematurely converge due to prescaling."""
    p = torch.nn.Parameter(_z(torch_device, (1,)))
    opt = LBFGS_Armijo([p], rtol=0.01, atol=None, gradtol=None, patience=1)
    ctx = types.SimpleNamespace(
        loss_vec=_f32(torch_device, (1,), 1.981386661529541),
        prev_loss_vec=_f32(torch_device, (1,), 2.001300096511841),
        flat_grad=_f32(torch_device, (1,), 1.0),
        small_steps=_z(torch_device, (1,), torch.int64),
        converged=_z(torch_device, (1,), torch.bool),
        stalled=_z(torch_device, (1,), torch.bool),
        needs_reset=_z(torch_device, (1,), torch.bool),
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
    optimizer = LBFGS_Armijo([a], lr=0.1, rtol=1e-8, atol=1e-8, gradtol=1e-8)
    closure = _quad_closure(optimizer, a, lambda p: (p.coalesce().values().sum()) ** 2)
    score_start = closure()
    optimizer.step(closure)
    assert score_start > closure()


@pytest.mark.parametrize("first_segment_size", [6, 7])
def test_lbfgs_armijo_wrapped_segment_histories(torch_device, first_segment_size):
    x = torch.nn.Parameter(
        torch.linspace(-2, 2, 12, dtype=torch.float64, device=torch_device)
    )
    curv = torch.tensor(
        [1, 2, 4, 8, 1, 2, 4, 8, 4, 2, 1, 8], dtype=x.dtype, device=torch_device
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

    def loss_fn(p):
        t = curv * (p - 1).square()
        return torch.stack((t[:first_segment_size].sum(), t[first_segment_size:].sum()))

    opt.step(_two_seg_closure(opt, x, first_segment_size, fn=loss_fn))
    assert opt.state[x]["n_iter"] > 4
    assert_close(x, torch.ones_like(x), atol=1e-6, rtol=0)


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


@pytest.mark.parametrize(
    "losses,fallback,max_iter,rtol,patience,expect_conv,expect_iter",
    _HUGE_LOSS_CASES,
    ids=["large_drop", "small_drop", "borderline"],
)
def test_lbfgs_armijo_huge_loss_convergence_no_overflow(
    torch_device, losses, fallback, max_iter, rtol, patience, expect_conv, expect_iter
):
    """Relative tolerance check on ~1e38 float32 losses must not overflow to Inf/NaN."""
    x = _param([1.0, 2.0], dtype=torch.float32, device=torch_device)
    opt = LBFGS_Armijo(
        [x],
        max_iter=max_iter,
        rtol=rtol,
        atol=None,
        gradtol=None,
        patience=patience,
        lr=1.0,
        segment_ids=_z(torch_device, 2, torch.int64),
    )
    seq = iter(losses)

    def closure():
        opt.zero_grad()
        x.grad = torch.ones_like(x)
        return _f32(torch_device, (1,), next(seq, fallback))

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
    P, N, f32, i64, b = 1, 4, torch.float32, torch.int64, torch.bool
    pn, p1 = (P, N), (P,)
    specs = (
        [(pn, f32)] * 3
        + [None, (pn, f32), (p1, f32), ((8 * P,), f32), (p1, i64), ((4 * P,), b)]
        + [(p1, f32)]
        + [(p1, b)] * 4
        + [(p1, i64), ((7,), torch.int32), ((10,), torch.float64)]
    )
    args = [_z(dev, (P, N * 2))[:, ::2] if s is None else _z(dev, *s) for s in specs]
    with pytest.raises(RuntimeError, match="contiguous"):
        _load_bridge().lbfgs_op(3, args, 0, 0)


def test_lbfgs_op1_readonly_y_grad_and_latency(torch_device):
    """lbfgs_op(1) treats y as read-only for autograd/version tracking and stays fast."""
    bridge, N = _load_bridge(), 16384
    bufs = _make_op1_buffers(torch_device, n=N, fill_dirs=0.0, fill_stps=0.0)
    old_dirs_slot = bufs[0]
    x_ref = _z(torch_device, (1, N))
    bufs[6].fill_(1.0)
    y_base = _f32(torch_device, (1, N), 1.0, grad=True)
    y = y_base * 2.0
    args = _op1_args(bufs, x_ref, y)

    # Allowed under grad enabled because y (slot 6) is read-only.
    bridge.lbfgs_op(1, args, 0, 1)

    # Under no_grad, y's version counter must not advance so saved backward succeeds.
    loss = y.square().sum()
    v_y, v_dirs = y._version, old_dirs_slot._version
    with torch.no_grad():
        bridge.lbfgs_op(1, args, 0, 1)
    assert y._version == v_y and old_dirs_slot._version == v_dirs + 1
    loss.backward()
    assert_close(y_base.grad, torch.full_like(y_base, 8.0))

    # Latency check: P=1, N=16384, history=1 must execute well below 5 ms.
    fast_args = _op1_args(bufs, x_ref, y.detach())
    for _ in range(3):
        bridge.lbfgs_op(1, fast_args, 0, 1)
    sync = torch.cuda.synchronize if torch_device.type == "cuda" else (lambda _: None)
    sync(torch_device)
    iters, t0 = 10, time.perf_counter()
    for _ in range(iters):
        bridge.lbfgs_op(1, fast_args, 0, 1)
    sync(torch_device)
    elapsed = (time.perf_counter() - t0) / iters
    assert elapsed < 5e-3, f"lbfgs_op(1) too slow: {elapsed * 1e3:.3f} ms"


@pytest.mark.parametrize(
    "y_requires_grad", [True, False], ids=["grad_y", "saved_nograd_y"]
)
def test_lbfgs_op1_rejects_aliased_readonly_y(torch_device, y_requires_grad):
    """Writable DLPack alias of a saved/grad-tracked read-only y must fail before mutation."""
    bridge = _load_bridge()
    bufs = _make_op1_buffers(torch_device)
    leaf = _f32(torch_device, (1, 16), 1.0, grad=True)
    if y_requires_grad:
        y = leaf * 2.0
        loss, expected_grad = y.square().sum(), 8.0
    else:
        y = _f32(torch_device, (1, 16), 2.0)
        assert not y.requires_grad
        loss, expected_grad = (leaf * y).sum(), 2.0

    x_ref_alias, y_orig = torch.from_dlpack(y.detach()), y.detach().clone()
    _assert_op1_alias_rejected(bridge, bufs, x_ref_alias, y, also_no_grad=True)
    _eq(y.detach(), y_orig)
    loss.backward()
    assert_close(leaf.grad, torch.full_like(leaf, expected_grad))


@pytest.mark.parametrize("same_wrapper", [False, True])
def test_lbfgs_op1_rejects_inference_mode_dlpack_alias(torch_device, same_wrapper):
    """Inference-mode DLPack aliases of a saved tensor must fail before mutation."""
    bridge = _load_bridge()
    p = _f32(torch_device, (1, 16), 1.0, grad=True)
    y = _f32(torch_device, (1, 16), 2.0)
    loss = (p * y).sum()
    assert y._version == 0

    with torch.inference_mode():
        bufs = _make_op1_buffers(torch_device)
        w = torch.from_dlpack(y)
        ro = w if same_wrapper else torch.from_dlpack(y)
        _assert_op1_alias_rejected(bridge, bufs, w, ro, check_versions=False)

    _eq(y, torch.full_like(y, 2.0))
    assert y._version == 0
    loss.backward()
    assert_close(p.grad, torch.full_like(p, 2.0))


def test_lbfgs_op2_converged_stalled_readonly():
    """lbfgs_op(2) reads converged/stalled (slots 15, 16) without bumping their versions."""
    dev = _cuda_or_skip("lbfgs_op(2)")
    bridge, P, M_cap, N = _load_bridge(), 1, 2, 4
    f32, f64, b = torch.float32, torch.float64, torch.bool
    with torch.inference_mode():
        converged_inf, stalled_inf = _z(dev, (P,), b), _z(dev, (P,), b)

    def _make_args(converged, stalled):
        hist_meta = _z(dev, (7,), torch.int32)
        hist_meta[2] = -1
        params = torch.tensor(
            [1.0, 1e-12, 0.5, 0.1, 0.8, 1e-5, 1e-5, 1e-5, 1.0, 0.0],
            dtype=f64,
            device=dev,
        )
        mid_specs = (
            [((M_cap, P, N), f32)] * 2
            + [((P, M_cap, N), f64)] * 2
            + [((P, M_cap, M_cap), f64), ((P, N), f64), ((P * 8 * M_cap * M_cap,), f64)]
        )
        return [
            _f32(dev, (P, N), 1.0),
            *(_z(dev, (P, N)) for _ in range(2)),
            _f32(dev, (P, N), 1.0),
            *(_z(dev, (P, N)) for _ in range(2)),
            *(_z(dev, *s) for s in mid_specs),
            _f32(dev, (P,), 1.0),
            _z(dev, (8, P)),
            converged,
            stalled,
            *(_z(dev, (P,), b) for _ in range(2)),
            _z(dev, (4, P), b),
            hist_meta,
            params,
        ]

    converged, stalled = _z(dev, (P,), b), _z(dev, (P,), b)
    args = _make_args(converged, stalled)
    v_conv, v_stall, v_d = converged._version, stalled._version, args[5]._version
    bridge.lbfgs_op(2, args, 0, 0)
    assert converged._version == v_conv and stalled._version == v_stall
    assert args[5]._version == v_d + 1
    bridge.lbfgs_op(2, _make_args(converged_inf, stalled_inf), 0, 0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("first_segment_size", [2, 3])
@pytest.mark.parametrize("gradtol", [None, 1e-4])
def test_lbfgs_armijo_nan_gradient_preserves_coords_and_convergence(
    torch_device, dtype, first_segment_size, gradtol
):
    start = torch.tensor([3.0, -2.0, 1.5, -0.5], dtype=dtype, device=torch_device)
    base_kw = {"rtol": 1e-4, "atol": 1e-4}
    if gradtol is not None:
        base_kw["gradtol"] = gradtol
    seg = _segment_ids(first_segment_size, 4, torch_device)
    x, opt = _opt_on(start, max_iter=20, segment_ids=seg, **base_kw)
    opt.step(
        _two_seg_closure(
            opt, x, first_segment_size, post_backward=_nan_grad(first_segment_size)
        )
    )
    _assert_two_seg_converged_and_preserved(opt, x, start, first_segment_size)

    # Single-segment NaN gradient must also preserve coordinates and stay unconverged.
    x_s, opt_s = _opt_on(start, max_iter=10, **base_kw)
    _step_quad(opt_s, x_s, post_backward=_nan_grad(0))
    _assert_single_preserved(opt_s, x_s, start)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("energy_tol", [(1e-4, 1e-4), (None, None)])
@pytest.mark.parametrize("first_segment_size", [2, 3])
def test_lbfgs_armijo_nan_loss_zero_grad_does_not_converge(
    torch_device, dtype, energy_tol, first_segment_size
):
    rtol, atol = energy_tol
    start = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=dtype, device=torch_device)
    seg = _segment_ids(first_segment_size, 4, torch_device)
    for seg_ids, loss_vals, expected in (
        (seg, [0.0, float("nan")], [True, False]),
        (None, float("nan"), [False]),
    ):
        x, opt = _opt_on(
            start, max_iter=10, rtol=rtol, atol=atol, gradtol=1e-4, segment_ids=seg_ids
        )

        def closure(opt=opt, x=x, loss_vals=loss_vals):
            opt.zero_grad()
            x.grad = torch.zeros_like(x.data)
            return torch.tensor(loss_vals, dtype=dtype, device=torch_device)

        opt.step(closure)
        assert torch.isfinite(x.data).all()
        assert opt.state[x]["converged"].cpu().tolist() == expected


@pytest.mark.parametrize("first_segment_size", [1, 2])
def test_lbfgs_armijo_divergent_exp_rejects_nonfinite_trial(
    torch_device, first_segment_size
):
    single_start = torch.tensor([0.85], dtype=torch.float32, device=torch_device)
    x, opt = _opt_on(single_start, max_iter=5)
    _step_quad(opt, x, lambda p: -torch.exp(100.0 * p).sum())
    _assert_single_preserved(opt, x, single_start)

    # Two-pose run: pose 0 converges while divergent pose 1 stays finite and unconverged.
    n = first_segment_size
    start = torch.tensor([2.0] * n + [0.85], dtype=torch.float32, device=torch_device)
    x_m, opt_m = _opt_on(
        start,
        max_iter=20,
        rtol=1e-4,
        atol=1e-4,
        segment_ids=_segment_ids(n, n + 1, torch_device),
    )

    def div_fn(p):
        return torch.stack((p[:n].square().sum(), -torch.exp(100.0 * p[n:]).sum()))

    opt_m.step(_two_seg_closure(opt_m, x_m, n, fn=div_fn))
    _assert_two_seg_converged_and_preserved(opt_m, x_m, start, n)


@pytest.mark.parametrize("value_only", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_lbfgs_armijo_pickle_roundtrip_preserves_state_and_step(
    torch_device, value_only, ragged
):
    x = _param([3.0, -2.0, 4.0, -1.0], dtype=torch.float64, device=torch_device)
    seg = _segment_ids(3, 4, torch_device) if ragged else None
    opt = LBFGS_Armijo(
        [x],
        max_iter=2,
        minstep=1e-9,
        verbose=False,
        segment_ids=seg,
        value_only_line_search=value_only,
    )

    def _closures(p):
        def vc():
            sq = p.square()
            return torch.stack((sq[:3].sum(), sq[3:].sum())) if ragged else sq.sum()

        def c():
            p.grad = None
            loss = vc()
            loss.sum().backward()
            return loss

        return c, vc if value_only else None

    c1, vc1 = _closures(x)
    opt.step(c1, value_only_closure=vc1)
    restored = pickle.loads(pickle.dumps(opt))
    assert restored._minstep == 1e-9 and restored.value_only_line_search is value_only
    assert restored._n_segments == (2 if ragged else 1)

    p = restored.param_groups[0]["params"][0]
    c2, vc2 = _closures(p)
    restored.step(c2, value_only_closure=vc2)
    assert torch.isfinite(p).all()

    restored.reset()
    restored.param_groups[0]["max_iter"] = 40
    restored.step(c2, value_only_closure=vc2)
    assert_close(p.data, torch.zeros_like(p), atol=1e-5, rtol=0)

    # Legacy state dict without custom fields still restores safely.
    lp = _param([2.0, -1.0], dtype=torch.float64, device=torch_device)
    legacy = _legacy_setstate(opt, {lp: {}}, {"params": [lp]})
    legacy.reset()
    _step_quad(legacy, lp)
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

    group = {
        "lr": 1.0,
        "max_iter": 5,
        "rtol": 1e-4,
        "atol": 1e-4,
        "gradtol": 1e-4,
        "history_size": 5,
        "patience": 1,
        "minstep": 1e-6,
    }
    with pytest.raises(ValueError, match="minstep"):
        validate_settings(group, False, minstep=bad_minstep)


def test_lbfgs_armijo_fp32_underflowing_minstep_with_nan_objective_terminates(
    torch_device,
):
    x = _param([2.0, -3.0], dtype=torch.float32, device=torch_device)
    opt = LBFGS_Armijo([x], max_iter=2, minstep=1e-100)
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        assert calls <= 256, f"line search did not terminate (calls={calls})"
        if calls == 1:
            return _quad_closure(opt, x)()
        opt.zero_grad()
        x.grad = torch.ones_like(x)
        return torch.tensor(float("nan"), dtype=torch.float32, device=torch_device)

    opt.step(closure)
    assert calls <= 256 and torch.isfinite(x.data).all()


def test_lbfgs_armijo_scalar_tensor_lr_accepted_and_invalid_rejected(torch_device):
    def t(val, dt=None):
        return torch.tensor(val, dtype=dt, device=torch_device)

    for good_lr in (
        t(0.5, torch.float32),
        t(0.5, torch.bfloat16),
        np.float32(0.5),
        np.array(0.5, np.float64),
    ):
        x = _param([3.0, -2.0], dtype=torch.float32, device=torch_device)
        _step_quad(
            LBFGS_Armijo([x], lr=good_lr, atol=x.new_tensor(1e-2), max_iter=10), x
        )
        assert float(x.detach().square().sum()) < 1e-3

    for bad_lr in (
        t([0.5], torch.float32),
        t(True),
        t(float("nan")),
        t(0.0),
        np.array([0.5]),
        np.bool_(True),
    ):
        with pytest.raises(ValueError, match="lr"):
            LBFGS_Armijo([_param([1.0, 1.0], device=torch_device)], lr=bad_lr)


def test_lbfgs_armijo_legacy_multisegment_unpickle_raises(torch_device):
    x = _param([3.0, -2.0, 4.0, -1.0], dtype=torch.float64, device=torch_device)
    opt = LBFGS_Armijo([x], max_iter=2, segment_ids=_segment_ids(2, 4, torch_device))
    opt.step(_two_seg_closure(opt, x, 2))
    _legacy_setstate(opt, {x: dict(opt.state[x])}, match="segment metadata")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_masked_history_slot_and_gram_update(
    torch_device: torch.device, dtype: torch.dtype
) -> None:
    """Only the selected slot and Gram row/column change for each pose."""
    # Integer-valued floats give an exact oracle across both reduction orders.
    poses, capacity, size = 3, 4, 257
    data = torch.arange(poses * size, device=torch_device).reshape(poses, size)
    y, s = (data % 7).to(dtype), (data % 5 - 2).to(dtype)
    x, keep = -y, torch.tensor([False, True, False], device=torch_device)
    Y, S = (v.double()[:, None].repeat(1, capacity, 1) for v in (y, s))
    SY = torch.full((poses, capacity, capacity), -1.0, device=torch_device).double()
    ref = torch.ones_like(x)
    dirs, steps = (torch.full_like(x, float("nan")) for _ in range(2))
    _load_bridge().lbfgs_op(1, [dirs, steps, Y, S, SY, ref, y, s, x, keep], 2, 3)

    y_slot, s_slot = (torch.where(keep[:, None], v, 0) for v in (y, s))
    exp_y, exp_s = (v.double()[:, None].repeat(1, capacity, 1) for v in (y, s))
    exp_y[:, 2], exp_s[:, 2] = y_slot, s_slot
    gram = exp_s @ exp_y.transpose(1, 2)
    exp_sy = torch.full_like(SY, -1)
    exp_sy[:, 2, :3], exp_sy[:, :3, 2] = gram[:, 2, :3], gram[:, :3, 2]
    exp = (y_slot, s_slot, exp_y, exp_s, exp_sy, torch.where(keep[:, None], x, 1))
    _eq((dirs, steps, Y, S, SY, ref), exp)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("depth", [1, 31, 32, 33])
def test_rotated_direction_across_warp_boundary(depth: int) -> None:
    from tmol.tests.optimization.test_lbfgs_native_direction import _direction, _history

    # Keep unpublished slots poisoned and wrap the oldest pair across slot 0.
    history = _history(2, 40, 67, depth, torch.float64)
    expected = _direction(*history, depth, depth - 1)
    actual = _direction(*(t.cuda() for t in history), depth, depth - 1)
    assert_close(actual.cpu(), expected, atol=1e-12, rtol=1e-12)
