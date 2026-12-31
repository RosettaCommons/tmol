"""Shared host NumPy analytical execution for ligand distance geometry."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.linalg import blas

from tmol_core.chemical.ideal_coords import _cross3
from tmol_core.ligand._conformer_generation import (
    CHIRAL_MARGIN,
    REFINE_ITERS,
    STAGE_A_ANNEAL,
    STAGE_A_ITERS,
    W_BOUND,
    W_CHIRAL,
    W_EXACT,
    W_PLANE,
)
from tmol_core.optimization.strong_wolfe import lbfgs_minimize

_TWO_PI_OVER_3 = 2.0 * math.pi / 3.0
_NONFINITE_MSG = "ligand refinement produced nonfinite coordinates"


@dataclass(frozen=True)
class _DenseRefinementParameters:
    n_atoms: int
    exact_mask: np.ndarray
    nonexact_mask: np.ndarray
    finite_upper_mask: np.ndarray
    exact_float: np.ndarray
    sparse_bounds: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    target: np.ndarray
    lower_inf: np.ndarray
    upper_inf: np.ndarray
    components: tuple[tuple[np.ndarray, float], ...]
    chiral_indices: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    chiral_sign: np.ndarray


class _RefinementScratch:
    """Reusable per-call scratch buffers for ``_refinement_value_and_grad``."""

    __slots__ = ("r2", "r", "tmp", "coeff", "row_sum", "v0")

    def __init__(self, n_atoms: int) -> None:
        self.r2, self.r, self.tmp, self.coeff = (
            np.empty((n_atoms, n_atoms), dtype=np.float64) for _ in range(4)
        )
        self.row_sum = np.empty(n_atoms, dtype=np.float64)
        self.v0 = np.empty(3, dtype=np.float64)


def _sq_sum(arr: np.ndarray) -> float:
    flat = arr.ravel()
    return float(np.dot(flat, flat))


def _eigh_fallback(cov: np.ndarray, out_vec: np.ndarray) -> tuple[float, np.ndarray]:
    w, v = np.linalg.eigh(cov)
    out_vec[:] = v[:, 0]
    return float(w[0]), out_vec


def _eigh_3x3_smallest(
    cov: np.ndarray, out_vec: np.ndarray
) -> tuple[float, np.ndarray]:
    """Smallest eigenvalue and unit eigenvector of a symmetric 3x3 matrix.

    Uses closed-form Cardano with Rayleigh-quotient refinement and falls back
    to ``np.linalg.eigh`` near degeneracies or poor conditioning.
    """
    if not np.isfinite(cov).all():
        raise FloatingPointError(_NONFINITE_MSG)
    a00, a01, a02 = float(cov[0, 0]), float(cov[0, 1]), float(cov[0, 2])
    a11, a12, a22 = float(cov[1, 1]), float(cov[1, 2]), float(cov[2, 2])
    if max(abs(x) for x in (a00, a01, a02, a11, a12, a22)) > 1e70:
        return _eigh_fallback(cov, out_vec)
    q = (a00 + a11 + a22) / 3.0
    b00, b11, b22 = a00 - q, a11 - q, a22 - q
    p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)
    scale = max(abs(q), 1.0)
    if p2 <= 1e-26 * scale * scale:
        return _eigh_fallback(cov, out_vec)

    p = math.sqrt(p2 / 6.0)
    inv_p = 1.0 / p
    c00, c01, c02 = b00 * inv_p, a01 * inv_p, a02 * inv_p
    c11, c12, c22 = b11 * inv_p, a12 * inv_p, b22 * inv_p
    det = (
        c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02)
    )
    phi = math.acos(max(-1.0, min(1.0, 0.5 * det))) / 3.0
    eig2 = q + 2.0 * p * math.cos(phi)
    eig0 = q + 2.0 * p * math.cos(phi + _TWO_PI_OVER_3)
    eig1 = 3.0 * q - eig0 - eig2
    if (eig1 - eig0) <= 5e-2 * max(abs(eig2), 1.0):
        return _eigh_fallback(cov, out_vec)

    # Two cofactor + Rayleigh passes eliminate cancellation when eig0 << eig2.
    n_thresh = 1e-16 * max(eig2 * eig2, 1.0) ** 2
    for _ in range(2):
        m00, m11, m22 = a00 - eig0, a11 - eig0, a22 - eig0
        c0, c1, c2 = m11 * m22 - a12 * a12, a12 * a02 - a01 * m22, a01 * a12 - m11 * a02
        c3, c4, c5 = m22 * m00 - a02 * a02, a02 * a01 - a12 * m00, m00 * m11 - a01 * a01
        vx, vy, vz = max(
            ((c0, c1, c2), (c1, c3, c4), (c2, c4, c5)),
            key=lambda row: row[0] * row[0] + row[1] * row[1] + row[2] * row[2],
        )
        nmax = vx * vx + vy * vy + vz * vz
        if nmax <= n_thresh:
            return _eigh_fallback(cov, out_vec)
        inv_n = 1.0 / math.sqrt(nmax)
        vx, vy, vz = vx * inv_n, vy * inv_n, vz * inv_n
        eig0 = (
            vx * (a00 * vx + a01 * vy + a02 * vz)
            + vy * (a01 * vx + a11 * vy + a12 * vz)
            + vz * (a02 * vx + a12 * vy + a22 * vz)
        )
    out_vec[0], out_vec[1], out_vec[2] = vx, vy, vz
    return eig0, out_vec


def _masked_f64(mask: np.ndarray, values: np.ndarray, fill: float) -> np.ndarray:
    return np.where(mask, values, fill).astype(np.float64, copy=False)


def _prepare_dense_parameters(
    initial_lower, initial_upper, lower, upper, components, chirals
) -> _DenseRefinementParameters:
    n_atoms = int(initial_lower.shape[0])
    offdiag = ~np.eye(n_atoms, dtype=bool)
    exact_mask = offdiag & np.isclose(initial_lower, initial_upper)
    nonexact_mask = offdiag & ~exact_mask
    finite_upper_mask = nonexact_mask & (upper < 1e4)
    lower_inf = _masked_f64(nonexact_mask, lower, -np.inf)
    upper_inf = _masked_f64(finite_upper_mask, upper, np.inf)
    # Small matrices fit comfortably in cache; dense ufuncs win over indexing.
    sparse_bounds = None
    if (
        n_atoms >= 128
        and np.count_nonzero(exact_mask) <= exact_mask.size // 8
        and (lower_inf <= upper_inf).all()
    ):
        # sqrt(max(r2, 1e-12)) is at least 1e-6. Negative or tiny upper
        # bounds may thus be violated even when r2 is zero or negative.
        with np.errstate(over="ignore", under="ignore"):
            lower_sq = np.where(lower_inf > 1e-6, np.square(lower_inf), -np.inf)
            upper_sq = np.where(upper_inf < 1e-6, -np.inf, np.square(upper_inf))
        sparse_bounds = (np.flatnonzero(exact_mask), lower_sq, upper_sq)
    chiral = np.array(chirals, dtype=np.float64).reshape(-1, 5)
    return _DenseRefinementParameters(
        n_atoms=n_atoms,
        exact_mask=exact_mask,
        nonexact_mask=nonexact_mask,
        finite_upper_mask=finite_upper_mask,
        exact_float=exact_mask.astype(np.float64),
        sparse_bounds=sparse_bounds,
        target=_masked_f64(exact_mask, initial_lower, 0.0),
        lower_inf=lower_inf,
        upper_inf=upper_inf,
        components=tuple(
            (np.asarray(c, dtype=np.intp), 1.0 / len(c))
            for c in components
            if len(c) >= 4
        ),
        chiral_indices=tuple(chiral[:, k].astype(np.intp) for k in range(4)),
        chiral_sign=np.ascontiguousarray(chiral[:, 4], dtype=np.float64),
    )


prepare_parameters = _prepare_dense_parameters


def _sparse_pair_terms(
    r2: np.ndarray,
    parameters: _DenseRefinementParameters,
    bounds: tuple[np.ndarray, np.ndarray, np.ndarray],
    residual: np.ndarray,
    coeff: np.ndarray,
) -> tuple[float, float] | None:
    """Skip guaranteed zero residuals, retaining the dense loss reduction order."""
    exact, lower_sq, upper_sq = bounds
    lower_candidates = r2 < lower_sq
    upper_candidates = r2 > upper_sq
    # Dense violations make indexed gathers and their temporary vectors more
    # expensive than the contiguous dense fallback.
    if (
        exact.size
        + np.count_nonzero(lower_candidates)
        + np.count_nonzero(upper_candidates)
        > r2.size // 4
    ):
        return None
    raw, work, deriv = r2.ravel(), residual.ravel(), coeff.ravel()
    work.fill(0.0)
    deriv.fill(0.0)
    exact_loss = bound_loss = 0.0
    for i, (indices, bound, weight) in enumerate(
        (
            (exact, parameters.target, W_EXACT),
            (np.flatnonzero(lower_candidates), parameters.lower_inf, W_BOUND),
            (np.flatnonzero(upper_candidates), parameters.upper_inf, W_BOUND),
        )
    ):
        d2 = raw[indices]
        distance = np.sqrt(np.maximum(d2, 1e-12))
        delta = distance - bound.ravel()[indices]
        if i == 1:
            np.minimum(delta, 0.0, out=delta)
        elif i == 2:
            np.maximum(delta, 0.0, out=delta)
        work[indices] = delta
        if i == 0:
            exact_loss = _sq_sum(work)
        else:
            bound_loss += _sq_sum(work)
        work[indices] = 0.0
        # Ordered lower/upper bounds ensure at most one nonzero force per pair.
        deriv[indices] += np.where(d2 > 1e-12, ((2.0 * weight) * delta) / distance, 0.0)
    return exact_loss, bound_loss


def _refinement_value_and_grad(
    coordinates: np.ndarray,
    parameters: _DenseRefinementParameters,
    *,
    fourth_dimension: float | None = None,
    scratch: _RefinementScratch | None = None,
) -> tuple[float, np.ndarray]:
    """Analytical distance-geometry stress objective and gradient."""
    n = parameters.n_atoms
    if n == 0:
        return 0.0, np.zeros_like(coordinates)
    if scratch is None:
        scratch = _RefinementScratch(n)

    # Center coordinates before Gram product for translation-invariant float64 conditioning.
    centered = coordinates - coordinates.sum(axis=0) * (1.0 / n)
    sq = np.einsum("ij,ij->i", centered, centered)
    r2, r, tmp, coeff = scratch.r2, scratch.r, scratch.tmp, scratch.coeff

    np.matmul(centered, centered.T, out=r2)
    r2 *= -2.0
    r2 += sq[:, None]
    r2 += sq[None, :]
    bounds = parameters.sparse_bounds
    # With finite, bounded squared norms, the Gram distances cannot overflow.
    # Otherwise preserve the original dense IEEE behavior, including 0 * NaN.
    sparse = None
    if (
        bounds is not None
        and sq.dtype == np.float64
        and sq.max() < np.finfo(np.float64).max / 8
    ):
        sparse = _sparse_pair_terms(r2, parameters, bounds, tmp, coeff)
    if sparse is not None:
        loss_exact, loss_bound = sparse
    else:
        np.sqrt(np.maximum(r2, 1e-12, out=r), out=r)

        if np.isfinite(coordinates).all():
            # Every undirected pair (i, j) appears twice in the symmetric (n, n) matrix.
            np.subtract(r, parameters.target, out=tmp)
            tmp *= parameters.exact_float
            loss_exact = _sq_sum(tmp)
            np.multiply(tmp, 2.0 * W_EXACT, out=coeff)

            np.subtract(parameters.lower_inf, r, out=tmp)
            np.maximum(tmp, 0.0, out=tmp)
            loss_bound = _sq_sum(tmp)
            tmp *= -2.0 * W_BOUND
            coeff += tmp

            np.subtract(r, parameters.upper_inf, out=tmp)
            np.maximum(tmp, 0.0, out=tmp)
            loss_bound += _sq_sum(tmp)
            tmp *= 2.0 * W_BOUND
            coeff += tmp
            coeff /= r
            coeff[r2 <= 1e-12] = 0.0
        else:
            exact_diff = np.where(parameters.exact_mask, r - parameters.target, 0.0)
            lower_viol = np.where(
                parameters.nonexact_mask, np.maximum(parameters.lower_inf - r, 0.0), 0.0
            )
            upper_viol = np.where(
                parameters.finite_upper_mask,
                np.maximum(r - parameters.upper_inf, 0.0),
                0.0,
            )
            loss_exact = _sq_sum(exact_diff)
            loss_bound = _sq_sum(lower_viol) + _sq_sum(upper_viol)
            dL_dr = (2.0 * W_EXACT) * exact_diff + (2.0 * W_BOUND) * (
                upper_viol - lower_viol
            )
            np.copyto(coeff, np.where(r2 > 1e-12, dL_dr / r, 0.0))

    loss = 0.5 * (W_EXACT * loss_exact + W_BOUND * loss_bound)
    np.sum(coeff, axis=1, out=scratch.row_sum)
    grad = scratch.row_sum[:, None] * centered - coeff @ centered

    xyz = coordinates[:, :3]
    if parameters.components:
        plane_sum = 0.0
        for comp, inv_len in parameters.components:
            pts = xyz[comp]
            pts = pts - pts.sum(axis=0) * inv_len
            eig0, v0 = _eigh_3x3_smallest(np.einsum("ki,kj->ij", pts, pts), scratch.v0)
            plane_sum += eig0
            grad[comp, :3] += (2.0 * W_PLANE) * ((pts @ v0)[:, None] * v0[None, :])
        loss += W_PLANE * plane_sum

    if parameters.chiral_sign.size:
        i0, i1, i2, i3 = parameters.chiral_indices
        origin = xyz[i0]
        u, v, w = xyz[i1] - origin, xyz[i2] - origin, xyz[i3] - origin
        vxw = _cross3(v, w)
        viol = np.maximum(
            CHIRAL_MARGIN - parameters.chiral_sign * np.einsum("ij,ij->i", u, vxw), 0.0
        )
        loss += W_CHIRAL * float(np.dot(viol, viol))
        active = np.nonzero(viol > 0.0)[0]
        if active.size:
            scale = (-2.0 * W_CHIRAL * parameters.chiral_sign[active] * viol[active])[
                :, None
            ]
            ua, va, wa = u[active], v[active], w[active]
            gu, gv, gw = (
                scale * vxw[active],
                scale * _cross3(wa, ua),
                scale * _cross3(ua, va),
            )
            g0 = -(gu + gv + gw)
            grad_xyz = grad[:, :3]
            for j, idx in enumerate(active.tolist()):
                grad_xyz[i1[idx]] += gu[j]
                grad_xyz[i2[idx]] += gv[j]
                grad_xyz[i3[idx]] += gw[j]
                grad_xyz[i0[idx]] += g0[j]

    if fourth_dimension is not None and fourth_dimension > 0:
        c3, fw = coordinates[:, 3], float(fourth_dimension)
        loss += fw * float(np.dot(c3, c3))
        grad[:, 3] += (2.0 * fw) * c3

    return loss, grad


def _planar_value_and_grad(
    coordinates: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    target: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Analytical 2D planar pair-distance objective and gradient."""
    grad = np.zeros_like(coordinates)
    if pair_i.size == 0:
        return 0.0, grad
    delta = coordinates[pair_i] - coordinates[pair_j]
    r2 = np.einsum("ij,ij->i", delta, delta)
    r = np.sqrt(np.maximum(r2, 1e-12))
    diff = r - target
    gd = np.where(r2 > 1e-12, (2.0 * diff) / r, 0.0)[:, None] * delta
    np.add.at(grad, pair_i, gd)
    np.add.at(grad, pair_j, -gd)
    return float(np.dot(diff, diff)), grad


@lru_cache(maxsize=8)
def _packed_rollover_indices(history_size: int) -> np.ndarray:
    arr = np.asarray(
        [
            col * (col + 1) // 2 + 1 + row
            for col in range(1, history_size)
            for row in range(col)
        ],
        dtype=np.intp,
    )
    arr.setflags(write=False)
    return arr


class _CompactTwoLoop:
    """Compact BLAS two-loop L-BFGS direction using packed triangular storage."""

    def __init__(self, history_size: int, n_vars: int):
        self._cap = history_size
        self._S = np.empty((history_size, n_vars), dtype=np.float64)
        self._Y = np.empty((history_size, n_vars), dtype=np.float64)
        # Upper-triangular R packed column-major so every prefix is contiguous for f2py.
        self._R_packed = np.zeros(
            history_size * (history_size + 1) // 2, dtype=np.float64
        )
        self._D = np.empty(history_size, dtype=np.float64)
        self._shift_src = _packed_rollover_indices(history_size)
        self._m = 0
        self._last_step = None

    def _rebuild(self, steps, differences) -> None:
        m = len(steps)
        self._m, self._last_step = m, steps[-1]
        self._S[:m], self._Y[:m] = steps, differences
        sy = self._S[:m] @ self._Y[:m].T
        pos = 0
        for j in range(m):
            self._R_packed[pos : pos + j + 1] = sy[: j + 1, j]
            self._D[j] = sy[j, j]
            pos += j + 1

    def __call__(self, gradient, steps, differences, inverse_curvatures, scale):
        m = len(steps)
        if m == 0:
            self._m, self._last_step = 0, None
            return -gradient * float(scale)
        last_step = steps[-1]
        if last_step is not self._last_step or m != self._m:
            if (m == self._m + 1 and self._m < self._cap) or (
                m == self._cap and self._m == self._cap
            ):
                k = m - 1
                if m == self._m:
                    self._S[:k], self._Y[:k], self._D[:k] = (
                        self._S[1:],
                        self._Y[1:],
                        self._D[1:],
                    )
                    self._R_packed[: len(self._shift_src)] = self._R_packed[
                        self._shift_src
                    ]
                self._m, self._last_step = m, last_step
                last_diff = differences[-1]
                self._S[k], self._Y[k] = last_step, last_diff
                col = self._S[:m] @ last_diff
                start = k * (k + 1) // 2
                self._R_packed[start : start + m] = col
                self._D[k] = col[k]
            else:
                self._rebuild(steps, differences)

        S, Y = self._S[:m], self._Y[:m]
        Rp = self._R_packed[: m * (m + 1) // 2]
        q = -gradient
        u = blas.dtpsv(m, Rp, S @ q, lower=0, trans=0, overwrite_x=1)
        r_tilde = float(scale) * (q - u @ Y)
        rhs = self._D[:m] * u - Y @ r_tilde
        p = blas.dtpsv(m, Rp, rhs, lower=0, trans=1, overwrite_x=1)
        return r_tilde + p @ S


class _NumPyLBFGSExecution:
    clone = staticmethod(np.copy)
    dot = staticmethod(lambda x, y: float(np.dot(x, y)))
    abs_max = staticmethod(
        lambda x: max(float(x.max()), -float(x.min())) if x.size else 0.0
    )
    abs_sum = staticmethod(lambda x: float(np.sum(np.abs(x))))
    sqrt = staticmethod(math.sqrt)
    add_scaled = staticmethod(lambda x, y, alpha: x + alpha * y)

    def __init__(self, history_size: int, n_vars: int):
        self.two_loop = _CompactTwoLoop(history_size, n_vars)


def _as_finite_coordinates(coordinates: np.ndarray, *, dtype) -> np.ndarray:
    with np.errstate(over="ignore"):
        output = np.ascontiguousarray(coordinates, dtype=dtype)
    if not np.isfinite(output).all():
        raise FloatingPointError(_NONFINITE_MSG)
    return output


def _minimize_numpy(value_and_grad, x0: np.ndarray, *, max_iter: int) -> np.ndarray:
    shape = x0.shape
    flat0 = _as_finite_coordinates(x0, dtype=np.float64).ravel()
    execution = _NumPyLBFGSExecution(history_size=50, n_vars=flat0.size)

    def evaluate(flat: np.ndarray) -> tuple[float, np.ndarray]:
        loss, grad = value_and_grad(flat.reshape(shape))
        return loss, grad.ravel()

    result = lbfgs_minimize(
        evaluate, flat0, execution, max_iter=max_iter, history_size=50
    )
    return _as_finite_coordinates(result["x"].reshape(shape), dtype=np.float64)


def _refine(
    coords,
    parameters: _DenseRefinementParameters,
    weights,
    max_iter: int,
    *,
    project: bool = False,
) -> np.ndarray:
    scratch = _RefinementScratch(parameters.n_atoms)
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    for weight in weights:
        coords = _minimize_numpy(
            lambda c, w=weight: _refinement_value_and_grad(
                c, parameters, fourth_dimension=w, scratch=scratch
            ),
            coords,
            max_iter=max_iter,
        )
    return _as_finite_coordinates(
        coords[:, :3] if project else coords, dtype=np.float32
    )


def chiral_anneal(
    X0,
    L0,
    U0,
    L,
    U,
    components,
    chirals,
    rng_seed: int,
    *,
    parameters: _DenseRefinementParameters | None = None,
) -> np.ndarray:
    fourth = np.random.default_rng(rng_seed).normal(0, 0.5, (X0.shape[0], 1))
    coords = np.hstack((X0, fourth))
    params = (
        _prepare_dense_parameters(L0, U0, L, U, components, chirals)
        if parameters is None
        else parameters
    )
    return _refine(coords, params, STAGE_A_ANNEAL, STAGE_A_ITERS, project=True)


def stress_refine(
    X0,
    L0,
    U0,
    L,
    U,
    components,
    chirals,
    *,
    parameters: _DenseRefinementParameters | None = None,
) -> np.ndarray:
    params = (
        _prepare_dense_parameters(L0, U0, L, U, components, chirals)
        if parameters is None
        else parameters
    )
    return _refine(X0, params, (None,), REFINE_ITERS)


def planar_refine(Y0, tp, max_iters) -> np.ndarray:
    pair_i = np.asarray([p[0] for p in tp], dtype=np.intp)
    pair_j = np.asarray([p[1] for p in tp], dtype=np.intp)
    target = np.asarray([p[2] for p in tp], dtype=np.float64)
    return _minimize_numpy(
        lambda coords: _planar_value_and_grad(coords, pair_i, pair_j, target),
        np.ascontiguousarray(Y0, dtype=np.float64),
        max_iter=max_iters,
    )
