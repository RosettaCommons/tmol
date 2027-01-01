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
    flat, n_seg, width, ranks = prepare_segments_host([], n_segments=3, dtype=dtype)
    assert (flat.size, n_seg, width, ranks.size) == (0, 3, 1, 0)
    assert flat.dtype == dtype and ranks.dtype == dtype

    flat, n_seg, width, ranks = prepare_segments_host(
        [0, 2, 2], n_segments=4, dtype=dtype
    )
    assert (n_seg, width) == (4, 2)
    np.testing.assert_array_equal(ranks, np.array([0, 4, 5], dtype=dtype))

    dense = np.repeat(np.arange(4, dtype=np.int64), 5)
    flat, n_seg, width, ranks = prepare_segments_host(dense, dtype=dtype)
    assert (n_seg, width, ranks) == (4, 5, None) and flat.dtype == dtype

    flat, n_seg, width, ranks = prepare_segments_host(
        np.array([2, 0, 2, 1, 0, 0], dtype=np.int64), dtype=dtype
    )
    assert (n_seg, width) == (3, 3)
    np.testing.assert_array_equal(ranks, np.array([6, 0, 7, 3, 1, 2], dtype=dtype))


def test_prepare_segments_host_overflow_and_validation():
    wide = np.concatenate(
        [np.zeros(50000, dtype=np.int32), np.array([49999], dtype=np.int32)]
    )
    for args, kwargs, exc, match in (
        (
            ([0],),
            dict(n_segments=np.iinfo(np.int32).max + 2, dtype=np.int32),
            OverflowError,
            None,
        ),
        (
            (wide,),
            dict(n_segments=np.int32(50000), dtype=np.int32),
            OverflowError,
            None,
        ),
        (([-1, 0],), {}, AssertionError, "non-negative"),
        (([-0.5, 0],), {}, AssertionError, "non-negative"),
        (([0, 2],), {}, AssertionError, "skip a segment"),
        (([0],), dict(n_segments=True), ValueError, "positive integer"),
    ):
        with pytest.raises(exc, match=match):
            prepare_segments_host(*args, **kwargs)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("shape", ((0,), (3, 0)))
def test_compact_lbfgs_empty_history_and_empty_dof(dtype, shape):
    grad = np.zeros(shape, dtype=dtype)
    hist = np.zeros((2, *shape), dtype=dtype)
    out = lbfgs.compact_lbfgs_direction(grad, hist, hist, execution=_NumPyCompactExec)
    assert out.shape == shape and out.dtype == dtype

    g_nonempty = np.ones((2, 4), dtype=dtype)
    empty_hist = np.zeros((0, 2, 4), dtype=dtype)
    np.testing.assert_allclose(
        lbfgs.compact_lbfgs_direction(
            g_nonempty, empty_hist, empty_hist, execution=_NumPyCompactExec
        ),
        -g_nonempty,
    )


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_strong_wolfe_empty_dof_and_zero_grad(dtype):
    res_empty = strong_wolfe.lbfgs_minimize(
        lambda x: (0.0, np.empty(0, dtype=dtype)),
        np.empty(0, dtype=dtype),
        _NumPySWExec,
        max_iter=10,
    )
    assert (
        res_empty["reason"] == "gradient_tolerance"
        and res_empty["n_iter"] == 0
        and res_empty["x"].size == 0
    )

    res_stat = strong_wolfe.lbfgs_minimize(
        lambda x: (1.5, np.zeros_like(x)),
        np.zeros(5, dtype=dtype),
        _NumPySWExec,
        max_iter=10,
    )
    assert (
        res_stat["reason"] == "gradient_tolerance"
        and res_stat["n_iter"] == 0
        and res_stat["n_eval"] == 1
    )


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_strong_wolfe_infinite_curvature_does_not_poison_scale(dtype):
    target = np.array([1.0, -0.5], dtype=dtype)
    res_q = strong_wolfe.lbfgs_minimize(
        lambda x: (float(0.5 * np.dot(x - target, x - target)), x - target),
        np.array([0.0, 0.0], dtype=dtype),
        _NumPySWExec,
        max_iter=20,
        tolerance_grad=1e-5,
    )
    assert np.isfinite(res_q["x"]).all()
    np.testing.assert_allclose(res_q["x"], target, atol=1e-4)


def test_strong_wolfe_rejects_nan_trial_and_handles_degenerate_cubic():
    assert (
        strong_wolfe._cubic_interpolate(_NumPySWExec, 1.0, 2.0, -1.0, 1.0, 2.0, -1.0)
        == 1.0
    )
    assert math.isfinite(
        strong_wolfe._cubic_interpolate(_NumPySWExec, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0)
    )
    assert math.isfinite(
        strong_wolfe._cubic_interpolate(
            _NumPySWExec, 0.0, 1.0, -1.0, 2.0, float("nan"), float("nan")
        )
    )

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
    assert (
        math.isfinite(f_acc)
        and np.isfinite(g_acc).all()
        and f_acc < f0
        and step_acc > 0.0
    )

    for fn, init_step in (
        (obj, 10.0),
        (lambda x, s, d: (f0 - 1.0, np.array([float("nan")])), 1.0),
    ):
        f_r, g_r, step_r, _ = strong_wolfe.strong_wolfe(
            _NumPySWExec, fn, x0, init_step, d0, f0, g0, gtd0, max_ls=0
        )
        assert step_r == 0.0 and f_r == f0 and np.isfinite(g_r).all()


def test_strong_wolfe_record_curvature_guards_scale_overflow():
    old_dirs, old_steps, rho = [], [], []
    new_scale = strong_wolfe._record_curvature(
        _NumPySWExec,
        old_dirs,
        old_steps,
        rho,
        5,
        np.array([1e-153], dtype=np.float64),
        np.array([1e156], dtype=np.float64),
        2.5,
    )
    assert new_scale == 2.5 and not old_dirs and not old_steps and not rho


@pytest.mark.parametrize("dtype_name", ("float32", "float64"))
@pytest.mark.parametrize("mode", ("atol", "gradtol", "value_only", "fixed"))
def test_torch_segmented_edge_cases(dtype_name, mode):
    torch = pytest.importorskip("torch")
    from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

    dtype = getattr(torch, dtype_name)
    lengths = [4, 3, 5, 2]
    starts = [0, 4, 7, 12, 14]
    seg_ids = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    x0 = torch.linspace(-1.0, 1.0, sum(lengths), dtype=dtype)
    target = torch.full_like(x0, 0.25)
    x = torch.nn.Parameter(x0.clone())

    mode_kw = {
        "atol": dict(max_iter=25, atol=1e-6, rtol=None, gradtol=None),
        "gradtol": dict(max_iter=25, atol=None, rtol=None, gradtol=1e-4),
        "value_only": dict(
            max_iter=25, atol=1e-6, rtol=None, gradtol=None, value_only_line_search=True
        ),
        "fixed": dict(fixed_iterations=True, max_iter=10),
    }[mode]
    opt = LBFGS_Armijo([x], segment_ids=seg_ids, history_size=8, **mode_kw)

    def _eval(need_grad):
        diff = x.data - target
        e = 0.5 * diff * diff
        losses = [
            e[starts[0] : starts[1]].sum(),
            torch.zeros((), dtype=dtype),
            e[starts[2] : starts[3]].sum(),
            torch.tensor(float("nan"), dtype=dtype),
        ]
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
    for i in (0, 2):
        torch.testing.assert_close(
            x.data[starts[i] : starts[i + 1]],
            target[starts[i] : starts[i + 1]],
            atol=1e-3,
            rtol=1e-3,
        )
    torch.testing.assert_close(x.data[starts[1] : starts[2]], x0[starts[1] : starts[2]])
    assert not bool(opt.state[x]["converged"][3].item())


def test_torch_zero_active_pose_and_empty_dof_strong_wolfe():
    torch = pytest.importorskip("torch")
    from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

    x = torch.nn.Parameter(torch.zeros(6, dtype=torch.float32))
    opt = LBFGS_Armijo(
        [x],
        segment_ids=torch.tensor([0, 0, 1, 1, 2, 2]),
        max_iter=5,
        atol=None,
        rtol=None,
        gradtol=1e-5,
        verbose=True,
    )

    def zero_closure():
        x.grad = torch.zeros_like(x.data)
        return torch.zeros(3, dtype=torch.float32)

    opt.step(zero_closure)
    assert bool(opt.state[x]["converged"].all().item())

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

    xr = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    seg = torch.tensor([0, 1])
    opt_r = LBFGS_Armijo(
        [xr], segment_ids=seg, max_iter=2, fixed_iterations=True, minstep=1e-2
    )

    def failing_closure():
        xr.grad = torch.tensor([1.0, 1.0], dtype=torch.float64)
        return torch.tensor([10.0, 10.0], dtype=torch.float64)

    opt_r.step(failing_closure)
    assert bool(opt_r.state[xr]["stalled"].all().item())
    ckpt = opt_r.state_dict()
    ckpt["state"][0]["any_inactive"] = False

    x_res = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    resumed = LBFGS_Armijo([x_res], segment_ids=seg, max_iter=5, fixed_iterations=False)
    resumed.load_state_dict(ckpt)
    init = x_res.data.clone()

    def active_closure():
        diff = x_res.data
        x_res.grad = diff.clone()
        return 0.5 * diff * diff

    resumed.step(active_closure)
    torch.testing.assert_close(x_res.data, init, atol=0, rtol=0)
    assert resumed.state[x_res]["any_inactive"] is True


def test_torch_disabling_energy_tolerances_resets_patience_streak():
    torch = pytest.importorskip("torch")
    from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

    xp = torch.nn.Parameter(torch.tensor([5.0], dtype=torch.float64))
    opt_p = LBFGS_Armijo(
        [xp], max_iter=1, atol=100.0, rtol=None, gradtol=None, patience=2
    )

    def linear_closure():
        xp.grad = torch.tensor([0.1], dtype=torch.float64)
        return (0.1 * xp.data).sum()

    for atol_val, expected_streak in ((100.0, 1), (None, 0), (100.0, 1)):
        opt_p.param_groups[0]["atol"] = atol_val
        opt_p.step(linear_closure)
        assert int(opt_p.state[xp]["small_steps"].item()) == expected_streak
        assert not bool(opt_p.state[xp]["converged"].item())


@pytest.mark.parametrize("dtype_name", ("float32", "float64"))
@pytest.mark.parametrize("empty_axis", ("history", "coords"))
def test_torch_compact_lbfgs_empty_preserves_autograd_graph(dtype_name, empty_axis):
    torch = pytest.importorskip("torch")
    from tmol.optimization._lbfgs_armijo import _lbfgs_two_loop

    dtype = getattr(torch, dtype_name)
    shape = (2, 4) if empty_axis == "history" else (2, 0)
    hist_shape = (0, 2, 4) if empty_axis == "history" else (2, 2, 0)
    grad = (
        torch.randn(*shape, dtype=dtype, requires_grad=True)
        if empty_axis == "history"
        else torch.empty(*shape, dtype=dtype, requires_grad=True)
    )
    dirs = torch.empty(*hist_shape, dtype=dtype, requires_grad=True)
    stps = torch.empty(*hist_shape, dtype=dtype, requires_grad=True)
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

    empty = jnp.empty((0,), dtype=jnp.float32)
    res_empty = strong_wolfe.lbfgs_minimize(
        lambda x: (jnp.asarray(0.0, x.dtype), jnp.zeros_like(x)),
        empty,
        JaxLBFGSExecution(empty, 4),
        max_iter=5,
    )
    assert res_empty["reason"] == "gradient_tolerance" and res_empty["x"].size == 0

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

    seg_ids = np.array([0, 0, 1, 1, 1, 2, 2], dtype=np.int32)
    x0 = jnp.linspace(-1.0, 1.0, 7, dtype=jnp.float32)
    target = jnp.full((7,), 0.25, dtype=jnp.float32)
    grad_mask = np.array([1, 1, 0, 0, 0, 1, 1], dtype=bool)

    def seg_obj(x):
        e = 0.5 * (x - target) ** 2
        return jnp.stack([e[0:2].sum(), e[2:5].sum(), e[5:7].sum()])

    for opts in (
        dict(atol=1e-6, rtol=None),
        dict(atol=None, rtol=None, gradtol=1e-4),
        dict(atol=1e-6, rtol=None, value_only_line_search=True),
    ):
        out = armijo_minimize(
            seg_obj, x0, segment_ids=seg_ids, grad_mask=grad_mask, max_iter=25, **opts
        )
        np.testing.assert_allclose(np.asarray(out["x"][0:2]), 0.25, atol=1e-3)
        np.testing.assert_allclose(np.asarray(out["x"][2:5]), np.asarray(x0[2:5]))
        np.testing.assert_allclose(np.asarray(out["x"][5:7]), 0.25, atol=1e-3)
