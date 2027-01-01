"""Distance geometry invariants independent of the chosen backend."""

import numpy as np
import pytest

from tmol_core.ligand import _conformer_generation as cg
from tmol_core.ligand import _numpy_conformer as nc


def _reference_bounds(lower, upper, passes):
    lower, upper = lower.copy(), upper.copy()
    for k in range(len(upper)):
        upper = np.minimum(upper, upper[:, k, None] + upper[k])
    for _ in range(passes):
        for k in range(len(upper)):
            candidate = lower[:, k, None] - upper[k]
            lower = np.maximum(np.maximum(lower, candidate), candidate.T)
    np.fill_diagonal(lower, 0)
    return np.minimum(lower, upper), upper


@pytest.mark.parametrize(
    "n,passes", [(0, 2), (1, 2), (2, 1), (3, 3), (50, 2), (256, 2)]
)
def test_smoothing_sparse_with_overlapping_neighbors(n, passes):
    rng = np.random.default_rng(n)
    upper = np.full((n, n), 1e5)
    i = np.arange(n - 1)
    upper[i, i + 1] = rng.uniform(0.1, 1.5, len(i))
    upper[i + 1, i] = rng.uniform(0.1, 1.5, len(i))  # Directed shortest paths.
    np.fill_diagonal(upper, 0)
    lower = rng.uniform(0, 3, (n, n))
    lower = np.maximum(lower, lower.T)
    expected = _reference_bounds(lower, upper, passes)
    for got, want in zip(cg._smooth_bounds(lower, upper, passes), expected):
        np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))


@pytest.mark.parametrize(
    "kind",
    [
        "dense",
        "coincident",
        "tiny",
        "all-zero",
        "positive-diagonal",
        "negative-upper",
        "negative-lower",
        "nan-lower",
        "nan-upper",
        "disconnected",
        "asymmetric-lower",
        "float32",
    ],
)
@pytest.mark.parametrize("passes", [0, 2])
def test_smoothing_pathologies(kind, passes):
    n = 68
    rng = np.random.default_rng(914)
    u = rng.uniform(1, 2, (n, n))
    np.fill_diagonal(u, 0.0)
    l = np.full_like(u, 1.5)
    if kind in ("coincident", "tiny"):
        u[2, 1] = 0.0 if kind == "coincident" else 1e-14
        u[2, 0] = 5.0
    elif kind == "all-zero":
        u.fill(0.0)
    elif kind == "positive-diagonal":
        np.fill_diagonal(u, 0.5)
    elif kind == "negative-upper":
        u[0, 2] = -5.0
    elif kind == "negative-lower":
        l[0, 2] = -5.0
    elif kind == "nan-lower":
        l[0, 2] = np.nan
    elif kind == "nan-upper":
        u[0, 2] = np.nan
    elif kind == "disconnected":
        u[:3, 3:] = u[3:, :3] = np.inf
    elif kind == "asymmetric-lower":
        l[0, 2] = 0.1
    elif kind == "float32":
        l, u = l.astype(np.float32), u.astype(np.float32)
    l.setflags(write=False)
    u.setflags(write=False)
    with np.errstate(invalid="ignore"):
        expected = _reference_bounds(l, u, passes)
        got = cg._smooth_bounds(l, u, passes)
    for result, ref in zip(got, expected):
        np.testing.assert_array_equal(result, ref, strict=True)


@pytest.mark.parametrize("dim", [3, 4])
@pytest.mark.parametrize("spread,upper_limit", [(2.0, 4.5), (10.0, 29.0)])
def test_refinement_matches_independent_pair_sum(dim, spread, upper_limit):
    rng = np.random.default_rng(172)
    n = 180
    coords = rng.uniform(-spread, spread, (n, dim))
    coords[1] = coords[0]
    i, j = np.triu_indices(n, 1)
    lower, upper = np.full((n, n), 1.3), np.full((n, n), upper_limit)
    upper[i[::3], j[::3]] = upper[j[::3], i[::3]] = np.inf
    bonds = np.arange(n - 1)
    upper[bonds, bonds + 1] = upper[bonds + 1, bonds] = 1.3
    params = nc.prepare_parameters(lower, upper, lower, upper, [], [])
    loss, grad = nc._refinement_value_and_grad(coords, params)

    delta = coords[i] - coords[j]
    r = np.linalg.norm(delta, axis=1).clip(min=1e-6)
    exact = j == i + 1
    err = np.where(
        exact, r - 1.3, np.minimum(r - 1.3, 0) + np.maximum(r - upper[i, j], 0)
    )
    weight = np.where(exact, cg.W_EXACT, cg.W_BOUND)
    pair_grad = ((2 * weight * err / r) * (r > 1e-6))[:, None] * delta
    ref = np.zeros_like(coords)
    np.add.at(ref, i, pair_grad)
    np.add.at(ref, j, -pair_grad)
    assert loss == pytest.approx(np.dot(weight, err**2), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(grad, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dim", [3, 4])
def test_analytic_refinement_directional_derivative(dim):
    rng = np.random.default_rng(37)
    coords = rng.standard_normal((80, dim))
    coords[1] = coords[0]  # The clamped exact distance contributes zero force.
    lower, upper = np.full((80, 80), 1.0), np.full((80, 80), 3.0)
    i = np.arange(79)
    upper[i, i + 1] = upper[i + 1, i] = 1.0
    params = nc.prepare_parameters(
        lower, upper, lower, upper, [i[:6]], [(2, 3, 4, 5, 1)]
    )
    weight = 0.5 if dim == 4 else None

    def evaluate(x):
        return nc._refinement_value_and_grad(x, params, fourth_dimension=weight)

    loss, grad = evaluate(coords)
    assert np.isfinite(loss) and np.isfinite(grad).all()
    direction = rng.standard_normal(coords.shape)
    direction[1] = direction[0]
    eps = 1e-5
    numeric = (
        evaluate(coords + eps * direction)[0] - evaluate(coords - eps * direction)[0]
    ) / (2 * eps)
    assert np.vdot(grad, direction) == pytest.approx(numeric, rel=1e-8)


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf])
def test_nonfinite_refinement_preserves_masked_distance_behavior(nonfinite):
    n = 180
    x = np.zeros((n, 3))
    x[0, 0] = nonfinite
    l, u = np.ones((n, n)), np.full((n, n), np.inf)
    p = nc.prepare_parameters(l, u, l, u, [], [])
    with np.errstate(invalid="ignore"):
        loss, grad = nc._refinement_value_and_grad(x, p)
    assert np.isnan(loss)
    assert np.isnan(grad[:, 0]).all()
    np.testing.assert_array_equal(grad[:, 1:], 0.0)
