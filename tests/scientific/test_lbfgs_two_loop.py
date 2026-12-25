"""L-BFGS compact directions against the original two-loop recursion."""

import numpy as np
import pytest

from tmol_core.runtime import to_numpy


@pytest.fixture
def direction(backend):
    with backend.double_precision():
        if backend.framework == "torch":
            from tmol.optimization._lbfgs_armijo import _lbfgs_two_loop

            yield _lbfgs_two_loop
        else:
            from tmol_jax.optimization.armijo import compact_direction_core

            yield lambda g, y, s, start=0: compact_direction_core(
                g, y, s, start, rotate=bool(start)
            )


def _gradients(backend, fn, *inputs):
    if backend.framework == "torch":
        leaves = [v.detach().requires_grad_() for v in inputs]
        return backend.module.autograd.grad(fn(*leaves), leaves)
    return backend.module.grad(fn, argnums=tuple(range(len(inputs))))(*inputs)


def _two_loop(grad, y, s):
    """Apply the original recursion independently of both compact solvers."""
    rho = 1 / (y * s).sum(-1)
    alpha = np.empty_like(rho)
    result = -grad
    for i in reversed(range(len(y))):
        alpha[i] = rho[i] * (s[i] @ result)
        result = result - alpha[i] * y[i]
    for i in range(len(y)):
        result = result + (alpha[i] - rho[i] * (y[i] @ result)) * s[i]
    return result


def _history(n, m, dtype, seed=0):
    """Guarantee positive curvature in every slot."""
    rng = np.random.default_rng(seed)
    grad = rng.standard_normal(n, dtype=dtype)
    s, y = rng.standard_normal((2, m, n), dtype=dtype)
    y = np.where((s * y).sum(-1, keepdims=True) >= 0, y, -y)
    return grad, y + 0.5 * s, s


def _check(actual, expected, *, atol=1e-12, rtol=1e-10):
    np.testing.assert_allclose(
        to_numpy(actual),
        to_numpy(expected),
        atol=atol,
        rtol=rtol,
        strict=True,
        equal_nan=False,
    )


def _check_reference(result, expected):
    atol, rtol = (1e-9, 1e-7) if expected.dtype == np.float64 else (1e-3, 1e-3)
    _check(result, expected, atol=atol, rtol=rtol)


_dtypes = [np.dtype("float32"), np.dtype("float64")]


@pytest.mark.parametrize("dtype", _dtypes, ids=["float32", "float64"])
@pytest.mark.parametrize("N,m", [(1, 1), (10, 1), (256, 5), (1024, 128), (5003, 64)])
def test_lbfgs_two_loop_matches_reference(backend, direction, N, m, dtype):
    case = _history(N, m, dtype)
    _check_reference(direction(*map(backend.array, case)), _two_loop(*case))


def _batch(backend, n, m, dtype, count):
    cases = [_history(n, m, dtype, seed=i) for i in range(count)]
    grad, y, steps = zip(*cases, strict=True)
    arrays = (np.stack(grad), np.stack(y, axis=1), np.stack(steps, axis=1))
    return tuple(map(backend.array, arrays)), cases


@pytest.mark.parametrize("dtype", _dtypes)
def test_lbfgs_two_loop_batched_matches_reference(backend, direction, dtype):
    arrays, cases = _batch(backend, 17, 4, dtype, 3)
    _check_reference(direction(*arrays), np.stack([_two_loop(*case) for case in cases]))


def test_batched_two_loop_matches_one_problem_at_a_time(backend, direction):
    (grad, y, s), _ = _batch(backend, 13, 7, np.float64, 4)
    batched = direction(grad, y, s)
    for i in range(grad.shape[0]):
        _check(batched[i], direction(grad[i], y[:, i], s[:, i]))


def test_two_loop_ignores_zeroed_history_slots(backend, direction):
    (grad, y, s), _ = _batch(backend, 9, 7, np.float64, 3)
    full = direction(grad, y, s)
    mask = np.ones((*y.shape[:2], 1))
    mask[3, 1] = 0
    keep = backend.array(np.flatnonzero(mask[:, 1, 0]))
    mask = backend.array(mask)
    zeroed = direction(grad, y * mask, s * mask)
    _check(zeroed[1], direction(grad[1], y[keep, 1], s[keep, 1]))
    _check(zeroed[0], full[0])


@pytest.mark.parametrize(
    "dtype,layout,differentiable",
    [
        (_dtypes[0], "contiguous", False),
        (_dtypes[1], "strided", False),
        (_dtypes[1], "broadcast", False),
        (_dtypes[0], "single", False),
        (_dtypes[0], "contiguous", True),
    ],
)
def test_lbfgs_two_loop_diagonal_history(
    backend, direction, dtype, layout, differentiable
):
    batch = 1 if layout == "single" else 3
    history_batch = 1 if layout == "broadcast" else batch
    stride = 2 if layout in ("strided", "single") else 1
    steps = np.zeros((5, history_batch, 7 * stride), dtype=dtype)
    for i in range(3):
        steps[i, :, i * stride] = 1
    steps = backend.array(steps)[..., ::stride]
    diagonal = backend.array([2, 4, 8, 1, 1, 1, 1], dtype)
    grad = backend.array(np.arange(1, batch * 7 + 1, dtype=dtype).reshape(batch, 7))

    def solve(g):
        return direction(g, steps * diagonal, steps)

    _check(solve(grad), -grad / diagonal, atol=0, rtol=0)
    if differentiable:
        (derivative,) = _gradients(backend, lambda g: solve(g).sum(), grad)
        _check(derivative, -backend.xp.ones_like(grad) / diagonal, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", _dtypes)
@pytest.mark.parametrize("history_start", [1, 3, 7])
@pytest.mark.parametrize("layout", ["single", "batched", "broadcast", "strided"])
def test_circular_history_matches_chronological_history(
    backend, direction, dtype, history_start, layout
):
    rng = np.random.default_rng(713)
    batch = 1 if layout == "single" else 3
    history_batch = 1 if layout == "broadcast" else batch
    stride = 2 if layout == "strided" else 1
    steps = rng.standard_normal((8, history_batch, 37 * stride), dtype=dtype)
    y = 2 * steps[..., ::stride] + 0.1 * rng.standard_normal(
        (8, history_batch, 37), dtype=dtype
    )
    # A rejected slot and a completely reset segment.
    steps[2] = y[2] = 0
    if history_batch > 1:
        steps[:, 1] = y[:, 1] = 0
    args = (
        backend.array(rng.standard_normal((batch, 37), dtype=dtype)),
        backend.array(y),
        backend.array(steps)[..., ::stride],
    )

    def circular(g, y, s):
        return direction(g, y, s, history_start)

    def chronological(g, y, s):
        roll = backend.xp.roll
        return direction(g, roll(y, -history_start, 0), roll(s, -history_start, 0))

    def gradients(fn):
        return _gradients(backend, lambda *inputs: (fn(*inputs) ** 2).sum(), *args)

    tol = 1e-12 if dtype == np.float64 else 1e-6
    _check(circular(*args), chronological(*args), atol=tol, rtol=tol)
    for actual, expected in zip(
        gradients(circular), gradients(chronological), strict=True
    ):
        _check(actual, expected, atol=tol, rtol=tol)


@pytest.mark.jax_only
def test_jax_update_convergence_huge_fp32_no_overflow(backend):
    """Compiled JAX rtol check must not overflow FP32 ~1e38 losses under XLA."""
    jnp = backend.module.numpy
    from tmol_jax._compilation import jit_without_autotuning
    from tmol_jax.optimization.armijo import _update_convergence

    fn = jit_without_autotuning(
        lambda g, loss, prev_loss, conv, stalled, needs_reset, small_steps, rtol: _update_convergence(
            g,
            loss,
            prev_loss,
            conv,
            stalled,
            needs_reset,
            small_steps,
            None,
            jnp.float32(0.0),
            jnp.float32(0.0),
            rtol,
            jnp.int32(1),
            shape=(1, 2),
            has_gtol=False,
            has_atol=False,
            has_rtol=True,
        )
    )
    g = jnp.ones((2,), jnp.float32)
    false = jnp.zeros((1,), jnp.bool_)
    zero_steps = jnp.zeros((1,), jnp.int32)

    cases = [
        (2.4e38, 2.2e38, 1e-3, False),
        (2.0e38, 1.9998e38, 1e-3, True),
        (3.4e38, -3.4e38, 1e-3, False),
        (-3.4e38, -3.4e38, 1e-3, True),
        (1.8472282886505127, 1.941957950592041, 0.05, False),
        (1.981386661529541, 2.001300096511841, 0.01, False),
        (4.0591188297280775e31, 4.0187295852354084e31, 0.01, False),
        (float("inf"), 1.0, 0.01, False),
        (float("inf"), float("inf"), 0.01, False),
        (float("nan"), 1.0, 0.01, False),
    ]
    for loss_val, prev_val, rtol_val, expected in cases:
        converged, _, _ = fn(
            g,
            jnp.array([loss_val], jnp.float32),
            jnp.array([prev_val], jnp.float32),
            false,
            false,
            false,
            zero_steps,
            jnp.float32(rtol_val),
        )
        assert bool(converged[0]) is expected, (loss_val, prev_val, rtol_val)


@pytest.mark.parametrize("compiled", [False, True])
def test_jax_armijo_nonfinite_preserves_backup_coords(backend, compiled):
    if backend.name not in ("jax-cpu", "jax-cuda"):
        pytest.skip("JAX-specific LBFGS_Armijo nonfinite regression")
    import jax
    import jax.numpy as jnp
    from tmol_jax.optimization.armijo import armijo_minimize

    # 1. Two poses, pose 1 has NaN gradient, default gradtol=None:
    # pose 0 converges to 0.0, pose 1 stays unconverged at 0.85 (never NaN).
    x0 = jnp.array([2.0, 0.85], dtype=jnp.float32)
    seg_ids = jnp.array([0, 1], dtype=jnp.int32)

    def _nan_val(x, _ops=None):
        return jnp.array([0.5 * x[0] * x[0], 0.5 * x[1] * x[1]], dtype=jnp.float32)

    def _nan_vg(x, _ops=None):
        loss = _nan_val(x)
        grad = jnp.array([x[0], jnp.nan], dtype=jnp.float32)
        return loss, grad

    res = armijo_minimize(
        _nan_val,
        x0,
        segment_ids=seg_ids,
        value_and_grad=_nan_vg,
        value_only=_nan_val,
        _compiled_objective=(_nan_val, _nan_vg, (), False) if compiled else None,
        max_iter=10,
    )
    assert np.array_equal(np.asarray(res["converged"]), np.array([True, False]))
    np.testing.assert_allclose(np.asarray(res["x"]), np.array([0.0, 0.85]), atol=1e-5)

    # 2. Divergent -exp(100*x) starting at x=0.85 in FP32 must keep finite coords.
    x_div = jnp.array([0.85], dtype=jnp.float32)

    def _div_val(x, _ops=None):
        return -jnp.exp(jnp.float32(100.0) * x)

    _div_vg_single = jax.value_and_grad(lambda x: -jnp.exp(jnp.float32(100.0) * x[0]))

    def _div_vg(x, _ops=None):
        v, g = _div_vg_single(x)
        return jnp.array([v], dtype=jnp.float32), g

    res_div = armijo_minimize(
        _div_val,
        x_div,
        value_and_grad=_div_vg,
        value_only=_div_val,
        _compiled_objective=(_div_val, _div_vg, (), False) if compiled else None,
        max_iter=10,
    )
    assert not bool(np.asarray(res_div["converged"]).any())
    assert np.all(np.isfinite(np.asarray(res_div["x"])))
    assert np.all(np.isfinite(np.asarray(res_div["per_segment_fun"])))
