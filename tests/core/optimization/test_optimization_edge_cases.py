"""Edge-case and contract tests for tmol_core.optimization."""

import math
import subprocess
import sys

import numpy as np
import pytest

from tmol_core.optimization import lbfgs, strong_wolfe
from tmol_core.optimization.setup import prepare_segments_host


class _NumPyCompactExec:
    float64 = staticmethod(lambda x: np.asarray(x, dtype=np.float64))
    cast = staticmethod(lambda x, dt: np.asarray(x, dtype=dt))
    einsum = staticmethod(np.einsum)
    roll = staticmethod(lambda x, shift, dims: np.roll(x, shift, axis=dims))
    triu = staticmethod(np.triu)
    diagonal = staticmethod(lambda x: np.diagonal(x, axis1=-2, axis2=-1))
    fill_diagonal_where = staticmethod(
        lambda m, mask, val: np.where(
            np.eye(m.shape[-1], dtype=bool) & mask[..., None], val, m
        )
    )

    @staticmethod
    def solve_triangular(a, b, *, upper):
        out = np.empty_like(b)
        for i in range(a.shape[0]):
            out[i] = np.linalg.solve(a[i], b[i])
        return out


class _NumPySWExec:
    clone = staticmethod(np.copy)
    dot = staticmethod(lambda x, y: float(np.dot(x, y)))
    abs_max = staticmethod(lambda x: float(np.max(np.abs(x))) if x.size else 0.0)
    abs_sum = staticmethod(lambda x: float(np.sum(np.abs(x))))
    sqrt = staticmethod(math.sqrt)
    add_scaled = staticmethod(lambda x, y, alpha: x + alpha * y)


def test_core_optimization_imports_are_torch_free():
    code = (
        "import sys\n"
        "for m in ('setup', 'lbfgs', 'armijo', 'segmented', 'strong_wolfe'):\n"
        "    __import__(f'tmol_core.optimization.{m}')\n"
        "assert 'torch' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_strong_wolfe_reexports_two_loop_direction():
    assert strong_wolfe.two_loop_direction is lbfgs.two_loop_direction


@pytest.mark.parametrize("dtype", (np.int32, np.int64))
def test_prepare_segments_host_edge_cases(dtype):
    # Empty DOF with explicit n_segments preserves zero-active poses.
    flat, n_seg, width, ranks = prepare_segments_host([], n_segments=3, dtype=dtype)
    assert (flat.size, n_seg, width, ranks.size) == (0, 3, 1, 0)
    assert flat.dtype == dtype and ranks.dtype == dtype

    # Sparse explicit segments (interior and trailing empty poses).
    flat, n_seg, width, ranks = prepare_segments_host(
        [0, 2, 2], n_segments=4, dtype=dtype
    )
    assert (n_seg, width) == (4, 2)
    np.testing.assert_array_equal(ranks, np.array([0, 4, 5], dtype=dtype))

    # Sorted dense fast-path returns ranks=None.
    dense = np.repeat(np.arange(4, dtype=np.int64), 5)
    flat, n_seg, width, ranks = prepare_segments_host(dense, dtype=dtype)
    assert (n_seg, width, ranks) == (4, 5, None)
    assert flat.dtype == dtype

    # Unsorted ragged matches stable per-segment order.
    unsorted = np.array([2, 0, 2, 1, 0, 0], dtype=np.int64)
    flat, n_seg, width, ranks = prepare_segments_host(unsorted, dtype=dtype)
    assert (n_seg, width) == (3, 3)
    np.testing.assert_array_equal(ranks, np.array([6, 0, 7, 3, 1, 2], dtype=dtype))


def test_prepare_segments_host_overflow_and_validation():
    with pytest.raises(OverflowError):
        prepare_segments_host(
            [0], n_segments=np.iinfo(np.int32).max + 2, dtype=np.int32
        )
    # np.int32(50000) * 50000 wraps in int32; must check in Python int and raise.
    wide = np.concatenate(
        [np.zeros(50000, dtype=np.int32), np.array([49999], dtype=np.int32)]
    )
    with pytest.raises(OverflowError):
        prepare_segments_host(wide, n_segments=np.int32(50000), dtype=np.int32)
    with pytest.raises(AssertionError, match="non-negative"):
        prepare_segments_host([-1, 0])
    with pytest.raises(AssertionError, match="non-negative"):
        prepare_segments_host([-0.5, 0])
    with pytest.raises(AssertionError, match="skip a segment"):
        prepare_segments_host([0, 2])
    with pytest.raises(ValueError, match="positive integer"):
        prepare_segments_host([0], n_segments=True)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("shape", ((0,), (3, 0)))
def test_compact_lbfgs_empty_history_and_empty_dof(dtype, shape):
    grad = np.zeros(shape, dtype=dtype)
    if grad.ndim == 1:
        dirs = np.zeros((2, 0), dtype=dtype)
        stps = np.zeros((2, 0), dtype=dtype)
    else:
        dirs = np.zeros((2, shape[0], 0), dtype=dtype)
        stps = np.zeros((2, shape[0], 0), dtype=dtype)
    out = lbfgs.compact_lbfgs_direction(grad, dirs, stps, execution=_NumPyCompactExec)
    assert out.shape == shape and out.dtype == dtype

    # Zero history (M = 0) returns -grad cleanly.
    g_nonempty = np.ones((2, 4), dtype=dtype)
    empty_hist = np.zeros((0, 2, 4), dtype=dtype)
    out0 = lbfgs.compact_lbfgs_direction(
        g_nonempty, empty_hist, empty_hist, execution=_NumPyCompactExec
    )
    np.testing.assert_allclose(out0, -g_nonempty)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_strong_wolfe_empty_dof_and_zero_grad(dtype):
    x_empty = np.empty(0, dtype=dtype)
    res_empty = strong_wolfe.lbfgs_minimize(
        lambda x: (0.0, np.empty(0, dtype=dtype)),
        x_empty,
        _NumPySWExec,
        max_iter=10,
    )
    assert res_empty["reason"] == "gradient_tolerance"
    assert res_empty["n_iter"] == 0 and res_empty["x"].size == 0

    x_stat = np.zeros(5, dtype=dtype)
    res_stat = strong_wolfe.lbfgs_minimize(
        lambda x: (1.5, np.zeros_like(x)), x_stat, _NumPySWExec, max_iter=10
    )
    assert res_stat["reason"] == "gradient_tolerance"
    assert res_stat["n_iter"] == 0 and res_stat["n_eval"] == 1


def test_strong_wolfe_rejects_nan_trial_and_handles_degenerate_cubic():
    # Cubic interpolation guards equal endpoints, zero denominator, and NaN.
    mid = strong_wolfe._cubic_interpolate(_NumPySWExec, 1.0, 2.0, -1.0, 1.0, 2.0, -1.0)
    assert mid == 1.0
    assert math.isfinite(
        strong_wolfe._cubic_interpolate(_NumPySWExec, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0)
    )
    assert math.isfinite(
        strong_wolfe._cubic_interpolate(
            _NumPySWExec, 0.0, 1.0, -1.0, 2.0, float("nan"), float("nan")
        )
    )

    # Objective returns NaN for x > 0.5, quadratic otherwise: must never accept NaN.
    def obj(x, step, d):
        cand = x + step * d
        if float(cand[0]) > 0.5:
            return float("nan"), np.array([float("nan")])
        return float(0.5 * (cand[0] - 0.25) ** 2), cand - 0.25

    x0 = np.array([0.0])
    f0, g0 = obj(x0, 0.0, np.zeros(1))
    d0 = -g0
    gtd0 = float(np.dot(g0, d0))
    f_acc, g_acc, step_acc, _ = strong_wolfe.strong_wolfe(
        _NumPySWExec, obj, x0, 10.0, d0, f0, g0, gtd0, max_ls=10
    )
    assert math.isfinite(f_acc) and np.isfinite(g_acc).all() and f_acc < f0
    assert step_acc > 0.0

    # With max_ls=0 and a NaN trial, keeps the finite origin (step=0).
    f_acc0, g_acc0, step_acc0, _ = strong_wolfe.strong_wolfe(
        _NumPySWExec, obj, x0, 10.0, d0, f0, g0, gtd0, max_ls=0
    )
    assert step_acc0 == 0.0 and f_acc0 == f0 and np.isfinite(g_acc0).all()

    # Budget fallback must also reject a finite lower loss paired with a NaN gradient.
    def obj_nan_grad(x, step, d):
        return f0 - 1.0, np.array([float("nan")])

    f_ng, g_ng, step_ng, _ = strong_wolfe.strong_wolfe(
        _NumPySWExec, obj_nan_grad, x0, 1.0, d0, f0, g0, gtd0, max_ls=0
    )
    assert step_ng == 0.0 and f_ng == f0 and np.isfinite(g_ng).all()


def test_strong_wolfe_record_curvature_guards_scale_overflow():
    # ys=1000, yy=1e-306 are individually finite but ys/yy overflows to inf.
    old_dirs, old_steps, rho = [], [], []
    y = np.array([1e-153], dtype=np.float64)
    s = np.array([1e156], dtype=np.float64)
    new_scale = strong_wolfe._record_curvature(
        _NumPySWExec, old_dirs, old_steps, rho, 5, y, s, 2.5
    )
    assert new_scale == 2.5 and not old_dirs and not old_steps and not rho


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_strong_wolfe_infinite_curvature_does_not_poison_scale(dtype):
    calls = {"n": 0}

    def vg(x):
        calls["n"] += 1
        # First trial after iter 1 yields huge gradient causing y.y overflow in fp32,
        # then normal quadratic.
        diff = x - np.array([1.0, -0.5], dtype=dtype)
        return float(0.5 * np.dot(diff, diff)), diff

    res = strong_wolfe.lbfgs_minimize(
        vg,
        np.array([0.0, 0.0], dtype=dtype),
        _NumPySWExec,
        max_iter=20,
        tolerance_grad=1e-5,
    )
    assert np.isfinite(res["x"]).all()
    np.testing.assert_allclose(res["x"], np.array([1.0, -0.5], dtype=dtype), atol=1e-4)


@pytest.mark.parametrize("dtype_name", ("float32", "float64"))
@pytest.mark.parametrize("mode", ("atol", "gradtol", "value_only", "fixed"))
def test_torch_segmented_edge_cases(dtype_name, mode):
    torch = pytest.importorskip("torch")
    from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

    dtype = getattr(torch, dtype_name)
    # 4 segments:
    # seg 0: active quadratic
    # seg 1: masked / frozen DOFs (zero gradient, already stationary)
    # seg 2: active quadratic (different length -> ragged)
    # seg 3: NaN energy/gradient (must not corrupt siblings or falsely converge)
    lengths = [4, 3, 5, 2]
    starts = [0, 4, 7, 12, 14]
    seg_ids = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    x0 = torch.linspace(-1.0, 1.0, sum(lengths), dtype=dtype)
    target = torch.full_like(x0, 0.25)
    x = torch.nn.Parameter(x0.clone())

    kwargs = dict(segment_ids=seg_ids, max_iter=25, history_size=8)
    if mode == "atol":
        kwargs.update(atol=1e-6, rtol=None, gradtol=None)
    elif mode == "gradtol":
        kwargs.update(atol=None, rtol=None, gradtol=1e-4)
    elif mode == "value_only":
        kwargs.update(atol=1e-6, rtol=None, gradtol=None, value_only_line_search=True)
    else:
        kwargs.update(fixed_iterations=True, max_iter=10)

    opt = LBFGS_Armijo([x], **kwargs)

    def _eval(need_grad):
        diff = x.data - target
        e = 0.5 * diff * diff
        losses = []
        for i in range(4):
            if i == 1:
                losses.append(torch.zeros((), dtype=dtype))
            elif i == 3:
                losses.append(torch.tensor(float("nan"), dtype=dtype))
            else:
                losses.append(e[starts[i] : starts[i + 1]].sum())
        if need_grad:
            g = diff.clone()
            g[starts[1] : starts[2]] = 0.0
            g[starts[3] : starts[4]] = float("nan")
            x.grad = g
        return torch.stack(losses)

    opt.step(
        lambda: _eval(True),
        value_only_closure=(lambda: _eval(False)) if mode == "value_only" else None,
    )

    # Active segments 0 and 2 converged to target.
    torch.testing.assert_close(
        x.data[starts[0] : starts[1]],
        target[starts[0] : starts[1]],
        atol=1e-3,
        rtol=1e-3,
    )
    torch.testing.assert_close(
        x.data[starts[2] : starts[3]],
        target[starts[2] : starts[3]],
        atol=1e-3,
        rtol=1e-3,
    )
    # Masked segment 1 stayed frozen at x0.
    torch.testing.assert_close(x.data[starts[1] : starts[2]], x0[starts[1] : starts[2]])
    # Nonfinite segment 3 was never falsely marked converged.
    state = opt.state[x]
    assert not bool(state["converged"][3].item())


def test_torch_zero_active_pose_and_empty_dof_strong_wolfe():
    torch = pytest.importorskip("torch")
    from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

    # All poses already stationary (zero active poses) + verbose + max_iter=0.
    x = torch.nn.Parameter(torch.zeros(6, dtype=torch.float32))
    seg = torch.tensor([0, 0, 1, 1, 2, 2])
    opt = LBFGS_Armijo(
        [x],
        segment_ids=seg,
        max_iter=5,
        atol=None,
        rtol=None,
        gradtol=1e-5,
        verbose=True,
    )

    def closure():
        x.grad = torch.zeros_like(x.data)
        return torch.zeros(3, dtype=torch.float32)

    opt.step(closure)
    assert bool(opt.state[x]["converged"].all().item())

    # Empty Torch tensor in strong_wolfe.lbfgs_minimize.
    class _TorchSWExec:
        clone = staticmethod(torch.clone)
        dot = staticmethod(lambda a, b: float(torch.dot(a, b).item()))
        abs_max = staticmethod(
            lambda a: float(a.abs().max().item()) if a.numel() else 0.0
        )
        abs_sum = staticmethod(lambda a: float(a.abs().sum().item()))
        sqrt = staticmethod(math.sqrt)
        add_scaled = staticmethod(lambda a, b, alpha: a + alpha * b)

    empty = torch.empty(0, dtype=torch.float32)
    res = strong_wolfe.lbfgs_minimize(
        lambda t: (0.0, torch.empty_like(t)), empty, _TorchSWExec, max_iter=5
    )
    assert res["reason"] == "gradient_tolerance" and res["x"].numel() == 0


def test_torch_resumed_stale_any_inactive_never_moves_retired_pose():
    torch = pytest.importorskip("torch")
    from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

    x = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    seg = torch.tensor([0, 1])
    opt = LBFGS_Armijo(
        [x], segment_ids=seg, max_iter=2, fixed_iterations=True, minstep=1e-2
    )

    def failing_closure():
        # Energy increases with step so Armijo fails twice and retires both poses.
        x.grad = torch.tensor([1.0, 1.0], dtype=torch.float64)
        return torch.tensor([10.0, 10.0], dtype=torch.float64)

    opt.step(failing_closure)
    assert bool(opt.state[x]["stalled"].all().item())
    # Simulate a legacy/master checkpoint where any_inactive was persisted as False.
    ckpt = opt.state_dict()
    ckpt["state"][0]["any_inactive"] = False

    x_res = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    resumed = LBFGS_Armijo([x_res], segment_ids=seg, max_iter=5, fixed_iterations=False)
    resumed.load_state_dict(ckpt)
    resumed_init = x_res.data.clone()

    def active_closure():
        diff = x_res.data
        x_res.grad = diff.clone()
        return 0.5 * diff * diff

    resumed.step(active_closure)
    torch.testing.assert_close(x_res.data, resumed_init, atol=0, rtol=0)
    assert resumed.state[x_res]["any_inactive"] is True


def test_torch_disabling_energy_tolerances_resets_patience_streak():
    torch = pytest.importorskip("torch")
    from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

    x = torch.nn.Parameter(torch.tensor([5.0], dtype=torch.float64))
    opt = LBFGS_Armijo([x], max_iter=1, atol=100.0, rtol=None, gradtol=None, patience=2)

    def closure():
        x.grad = torch.tensor([0.1], dtype=torch.float64)
        return (0.1 * x.data).sum()

    # Step 1 (atol=100): streak -> 1.
    opt.step(closure)
    assert int(opt.state[x]["small_steps"].item()) == 1
    assert not bool(opt.state[x]["converged"].item())

    # Step 2 (atol=None): disabling energy tolerances must reset streak to 0.
    opt.param_groups[0]["atol"] = None
    opt.step(closure)
    assert int(opt.state[x]["small_steps"].item()) == 0
    assert not bool(opt.state[x]["converged"].item())

    # Step 3 (atol=100): streak -> 1 (< patience=2), must NOT falsely converge.
    opt.param_groups[0]["atol"] = 100.0
    opt.step(closure)
    assert int(opt.state[x]["small_steps"].item()) == 1
    assert not bool(opt.state[x]["converged"].item())


@pytest.mark.parametrize("dtype_name", ("float32", "float64"))
@pytest.mark.parametrize("empty_axis", ("history", "coords"))
def test_torch_compact_lbfgs_empty_preserves_autograd_graph(dtype_name, empty_axis):
    torch = pytest.importorskip("torch")
    from tmol.optimization._lbfgs_armijo import _lbfgs_two_loop

    dtype = getattr(torch, dtype_name)
    if empty_axis == "history":
        grad = torch.randn(2, 4, dtype=dtype, requires_grad=True)
        dirs = torch.empty(0, 2, 4, dtype=dtype, requires_grad=True)
        stps = torch.empty(0, 2, 4, dtype=dtype, requires_grad=True)
    else:
        grad = torch.empty(2, 0, dtype=dtype, requires_grad=True)
        dirs = torch.empty(2, 2, 0, dtype=dtype, requires_grad=True)
        stps = torch.empty(2, 2, 0, dtype=dtype, requires_grad=True)

    out = _lbfgs_two_loop(grad, dirs, stps)
    assert out.shape == grad.shape and out.dtype == dtype
    g_grad, g_dirs, g_stps = torch.autograd.grad(out.sum(), (grad, dirs, stps))
    torch.testing.assert_close(g_grad, -torch.ones_like(grad))
    assert g_dirs.shape == dirs.shape and g_stps.shape == stps.shape


def test_jax_edge_cases_in_core_optimization():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from tmol_jax.optimization.armijo import armijo_minimize
    from tmol_jax.optimization.minimizers import (
        JaxLBFGSExecution,
        lbfgs_minimize as jax_lbfgs_min,
    )

    # Empty DOF directly through tmol_core.optimization.strong_wolfe with JAX execution.
    empty = jnp.empty((0,), dtype=jnp.float32)
    res_empty = strong_wolfe.lbfgs_minimize(
        lambda x: (jnp.asarray(0.0, x.dtype), jnp.zeros_like(x)),
        empty,
        JaxLBFGSExecution(empty, 4),
        max_iter=5,
    )
    assert res_empty["reason"] == "gradient_tolerance" and res_empty["x"].size == 0

    # Active JAX strong_wolfe convergence in float32 (and float64 when x64 enabled).
    dtypes = (jnp.float32, jnp.float64) if jax.config.jax_enable_x64 else (jnp.float32,)
    for dt in dtypes:
        target = jnp.array([1.0, -2.0, 0.5], dtype=dt)
        res = jax_lbfgs_min(
            lambda x, t=target: 0.5 * jnp.sum((x - t) ** 2),
            jnp.zeros((3,), dtype=dt),
            max_iter=20,
            gtol=1e-5,
        )
        np.testing.assert_allclose(np.asarray(res["x"]), np.asarray(target), atol=1e-4)

    # JAX segmented Armijo: masked segment + active ragged segments + gradtol/atol.
    seg_ids = np.array([0, 0, 1, 1, 1, 2, 2], dtype=np.int32)
    x0 = jnp.linspace(-1.0, 1.0, 7, dtype=jnp.float32)
    target = jnp.full((7,), 0.25, dtype=jnp.float32)
    grad_mask = np.array([1, 1, 0, 0, 0, 1, 1], dtype=bool)

    def seg_obj(x):
        diff = x - target
        e = 0.5 * diff * diff
        return jnp.stack([e[0:2].sum(), e[2:5].sum(), e[5:7].sum()])

    for opts in (
        dict(atol=1e-6, rtol=None),
        dict(atol=None, rtol=None, gradtol=1e-4),
        dict(atol=1e-6, rtol=None, value_only_line_search=True),
    ):
        out = armijo_minimize(
            seg_obj,
            x0,
            segment_ids=seg_ids,
            grad_mask=grad_mask,
            max_iter=25,
            **opts,
        )
        np.testing.assert_allclose(np.asarray(out["x"][0:2]), 0.25, atol=1e-3)
        np.testing.assert_allclose(np.asarray(out["x"][2:5]), np.asarray(x0[2:5]))
        np.testing.assert_allclose(np.asarray(out["x"][5:7]), 0.25, atol=1e-3)
