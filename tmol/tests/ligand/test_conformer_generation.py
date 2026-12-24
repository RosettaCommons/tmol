"""Regression tests for analytical NumPy ligand conformer refinement."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest
import torch

from tmol.ligand import _conformer_generation as cg
from tmol_core.ligand import refinement as ref
from tmol_core.optimization.strong_wolfe import two_loop_direction


class _TorchRefinementOps:
    gather = staticmethod(lambda c, i: c.index_select(0, i))
    clamp_min = staticmethod(torch.clamp_min)
    relu = staticmethod(torch.relu)
    sqrt = staticmethod(torch.sqrt)
    cross = staticmethod(torch.linalg.cross)
    eigvalsh = staticmethod(torch.linalg.eigvalsh)


class _TorchFloat64Execution:
    index_array = staticmethod(partial(torch.as_tensor, dtype=torch.long))
    float_array = staticmethod(partial(torch.as_tensor, dtype=torch.float64))
    double_array = staticmethod(partial(torch.as_tensor, dtype=torch.float64))


@pytest.mark.parametrize(
    "dim, fourth_dimension, use_chirals, shift",
    [
        (3, None, True, 0.0),
        (3, None, False, 0.0),
        (4, 0.0, True, 0.0),
        (4, 5.0, True, 0.0),
        (3, None, True, 1000.0),
    ],
    ids=["3d-chiral", "3d-no-chiral", "4d-zero", "4d-positive", "3d-shifted"],
)
def test_refinement_value_and_grad_matches_torch_float64_autograd(
    dim, fourth_dimension, use_chirals, shift
):
    rng = np.random.default_rng(42)
    n = 18
    l0 = rng.uniform(1.0, 2.5, (n, n))
    l0 = 0.5 * (l0 + l0.T)
    np.fill_diagonal(l0, 0.0)
    u0 = l0 + rng.uniform(0.5, 4.0, (n, n))
    u0 = 0.5 * (u0 + u0.T)
    for i in range(n - 1):
        l0[i, i + 1] = u0[i, i + 1] = 1.54
        l0[i + 1, i] = u0[i + 1, i] = 1.54
    lower = l0.copy()
    upper = u0.copy()
    upper[0, 10] = upper[10, 0] = 1e6
    components = [[0, 1, 2, 3, 4], [8, 9, 10, 11]]
    chirals = (
        [(0, 1, 2, 3, 1.0), (4, 5, 6, 7, -1.0), (8, 9, 10, 11, 1.0)]
        if use_chirals
        else []
    )

    coords = rng.standard_normal((n, dim)) + shift
    params_np = cg._prepare_dense_parameters(l0, u0, lower, upper, components, chirals)
    loss_np, grad_np = cg._refinement_value_and_grad(
        coords, params_np, fourth_dimension=fourth_dimension
    )

    params_th = ref.prepare_refinement(
        l0, u0, lower, upper, components, chirals, execution=_TorchFloat64Execution
    )
    coords_th = torch.tensor(coords, dtype=torch.float64, requires_grad=True)
    loss_th = ref.refinement_loss(
        coords_th,
        params_th,
        _TorchRefinementOps,
        fourth_dimension=fourth_dimension,
    )
    loss_th.backward()

    assert loss_np == pytest.approx(float(loss_th.detach()), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(grad_np, coords_th.grad.numpy(), rtol=1e-11, atol=1e-11)


def test_planar_value_and_grad_matches_torch_float64_autograd():
    rng = np.random.default_rng(7)
    y0 = rng.standard_normal((10, 2))
    pairs = [(0, 1, 1.4), (1, 2, 1.4), (2, 3, 1.4), (0, 3, 2.4), (5, 6, 1.5)]
    pi = np.asarray([p[0] for p in pairs], dtype=np.intp)
    pj = np.asarray([p[1] for p in pairs], dtype=np.intp)
    tg = np.asarray([p[2] for p in pairs], dtype=np.float64)

    loss_np, grad_np = cg._planar_value_and_grad(y0, pi, pj, tg)

    y_th = torch.tensor(y0, dtype=torch.float64, requires_grad=True)
    loss_th = ref.planar_loss(
        y_th,
        torch.as_tensor(pi),
        torch.as_tensor(pj),
        torch.as_tensor(tg),
        _TorchRefinementOps,
    )
    loss_th.backward()

    assert loss_np == pytest.approx(float(loss_th.detach()), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(grad_np, y_th.grad.numpy(), rtol=1e-12, atol=1e-12)


class _ReferenceTwoLoopExecution:
    dot = staticmethod(lambda x, y: float(np.dot(x, y)))
    add_scaled = staticmethod(lambda x, y, alpha: x + alpha * y)
    zero_coefficients = staticmethod(lambda rhos: [0.0] * len(rhos))

    @staticmethod
    def set_coefficient(coeffs, index, value):
        coeffs[index] = value
        return coeffs

    @staticmethod
    def fori_loop(lower, upper, body, state):
        for i in range(lower, upper):
            state = body(i, state)
        return state


def test_compact_two_loop_matches_reference_across_eviction_and_reset():
    rng = np.random.default_rng(99)
    n, m = 45, 7
    compact = cg._CompactTwoLoop(m, n)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for step in range(25):
        if step == 14:
            # Simulate a curvature reset (history cleared and restarted).
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
        else:
            s = rng.standard_normal(n)
            y = s + 0.25 * rng.standard_normal(n)
            sy = float(np.dot(s, y))
            assert sy > 0.0
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)
            if len(s_hist) > m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)

        grad = rng.standard_normal(n)
        scale = (
            0.7
            if not s_hist
            else float(np.dot(s_hist[-1], y_hist[-1]) / np.dot(y_hist[-1], y_hist[-1]))
        )
        got = compact(grad, s_hist, y_hist, rho_hist, scale)
        want = two_loop_direction(
            grad,
            s_hist,
            y_hist,
            rho_hist,
            scale,
            len(s_hist),
            _ReferenceTwoLoopExecution,
        )
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


def test_refinement_entry_points_preserve_dtypes_under_meta_and_threads():
    rng = np.random.default_rng(11)
    n = 6
    l0 = np.full((n, n), 1.5)
    u0 = np.full((n, n), 3.0)
    np.fill_diagonal(l0, 0.0)
    np.fill_diagonal(u0, 0.0)
    for i in range(n - 1):
        l0[i, i + 1] = u0[i, i + 1] = 1.5
        l0[i + 1, i] = u0[i + 1, i] = 1.5
    coords3 = rng.standard_normal((n, 3))
    y0 = rng.standard_normal((n, 2))
    pairs = [(i, i + 1, 1.5) for i in range(n - 1)]

    def run_once():
        with torch.device("meta"):
            a = cg.chiral_anneal(coords3, l0, u0, l0, u0, [], [(0, 1, 2, 3, 1.0)], 7)
            s = cg.stress_refine(coords3, l0, u0, l0, u0, [], [])
            p = cg.planar_refine(y0, pairs, 20)
        return a, s, p

    a0, s0, p0 = run_once()
    assert a0.dtype == np.float32 and np.isfinite(a0).all()
    assert s0.dtype == np.float32 and np.isfinite(s0).all()
    assert p0.dtype == np.float64 and np.isfinite(p0).all()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: run_once(), range(4)))
    for a, s, p in results:
        np.testing.assert_array_equal(a, a0)
        np.testing.assert_array_equal(s, s0)
        np.testing.assert_array_equal(p, p0)
