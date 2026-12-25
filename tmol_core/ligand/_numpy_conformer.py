"""Shared host NumPy analytical execution for ligand distance geometry."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.linalg import blas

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


@dataclass(frozen=True)
class _DenseRefinementParameters:
    n_atoms: int
    exact_mask: np.ndarray
    nonexact_mask: np.ndarray
    finite_upper_mask: np.ndarray
    exact_float: np.ndarray
    target: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    lower_inf: np.ndarray
    upper_inf: np.ndarray
    components: tuple[tuple[np.ndarray, float], ...]
    chiral_indices: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    chiral_sign: np.ndarray


class _RefinementScratch:
    """Reusable per-call scratch buffers for ``_refinement_value_and_grad``."""

    __slots__ = ("r2", "r", "tmp", "coeff", "row_sum", "v0")

    def __init__(self, n_atoms: int) -> None:
        self.r2 = np.empty((n_atoms, n_atoms), dtype=np.float64)
        self.r = np.empty((n_atoms, n_atoms), dtype=np.float64)
        self.tmp = np.empty((n_atoms, n_atoms), dtype=np.float64)
        self.coeff = np.empty((n_atoms, n_atoms), dtype=np.float64)
        self.row_sum = np.empty(n_atoms, dtype=np.float64)
        self.v0 = np.empty(3, dtype=np.float64)


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def _eigh_3x3_smallest(
    cov: np.ndarray, out_vec: np.ndarray
) -> tuple[float, np.ndarray]:
    """Smallest eigenvalue and unit eigenvector of a symmetric 3x3 matrix.

    Uses the closed-form Cardano trigonometric formula with Rayleigh-quotient
    eigenvalue refinement and falls back to ``np.linalg.eigh`` near degeneracies
    or poor conditioning.
    """
    if not np.isfinite(cov).all():
        raise FloatingPointError("ligand refinement produced nonfinite coordinates")
    a00 = float(cov[0, 0])
    a01 = float(cov[0, 1])
    a02 = float(cov[0, 2])
    a11 = float(cov[1, 1])
    a12 = float(cov[1, 2])
    a22 = float(cov[2, 2])
    max_abs = max(abs(a00), abs(a01), abs(a02), abs(a11), abs(a12), abs(a22))
    if max_abs <= 1e70:
        q = (a00 + a11 + a22) / 3.0
        b00 = a00 - q
        b11 = a11 - q
        b22 = a22 - q
        p2 = (
            b00 * b00
            + b11 * b11
            + b22 * b22
            + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)
        )
        scale = max(abs(q), 1.0)
        if p2 > 1e-26 * scale * scale:
            p = math.sqrt(p2 / 6.0)
            inv_p = 1.0 / p
            c00 = b00 * inv_p
            c01 = a01 * inv_p
            c02 = a02 * inv_p
            c11 = b11 * inv_p
            c12 = a12 * inv_p
            c22 = b22 * inv_p
            r = 0.5 * (
                c00 * (c11 * c22 - c12 * c12)
                - c01 * (c01 * c22 - c12 * c02)
                + c02 * (c01 * c12 - c11 * c02)
            )
            if r <= -1.0:
                phi = math.pi / 3.0
            elif r >= 1.0:
                phi = 0.0
            else:
                phi = math.acos(r) / 3.0
            eig2 = q + 2.0 * p * math.cos(phi)
            eig0 = q + 2.0 * p * math.cos(phi + _TWO_PI_OVER_3)
            eig1 = 3.0 * q - eig0 - eig2
            if (eig1 - eig0) > 5e-2 * max(abs(eig2), 1.0):
                # Two cofactor + Rayleigh-quotient passes eliminate Cardano
                # cancellation when eig0 is tiny relative to eig2.
                n_thresh = 1e-16 * max(eig2 * eig2, 1.0) ** 2
                for _ in range(2):
                    m00 = a00 - eig0
                    m11 = a11 - eig0
                    m22 = a22 - eig0
                    c0 = m11 * m22 - a12 * a12
                    c1 = a12 * a02 - a01 * m22
                    c2 = a01 * a12 - m11 * a02
                    c3 = m22 * m00 - a02 * a02
                    c4 = a02 * a01 - a12 * m00
                    c5 = m00 * m11 - a01 * a01
                    n0 = c0 * c0 + c1 * c1 + c2 * c2
                    n1 = c1 * c1 + c3 * c3 + c4 * c4
                    n2 = c2 * c2 + c4 * c4 + c5 * c5
                    if n0 >= n1 and n0 >= n2:
                        vx, vy, vz, nmax = c0, c1, c2, n0
                    elif n1 >= n2:
                        vx, vy, vz, nmax = c1, c3, c4, n1
                    else:
                        vx, vy, vz, nmax = c2, c4, c5, n2
                    if nmax <= n_thresh:
                        break
                    inv_n = 1.0 / math.sqrt(nmax)
                    vx *= inv_n
                    vy *= inv_n
                    vz *= inv_n
                    eig0 = (
                        vx * (a00 * vx + a01 * vy + a02 * vz)
                        + vy * (a01 * vx + a11 * vy + a12 * vz)
                        + vz * (a02 * vx + a12 * vy + a22 * vz)
                    )
                else:
                    out_vec[0] = vx
                    out_vec[1] = vy
                    out_vec[2] = vz
                    return eig0, out_vec
    w, v = np.linalg.eigh(cov)
    out_vec[:] = v[:, 0]
    return float(w[0]), out_vec


def _prepare_dense_parameters(
    initial_lower, initial_upper, lower, upper, components, chirals
) -> _DenseRefinementParameters:
    n_atoms = int(initial_lower.shape[0])
    offdiag = ~np.eye(n_atoms, dtype=bool)
    exact_mask = offdiag & np.isclose(initial_lower, initial_upper)
    nonexact_mask = offdiag & ~exact_mask
    finite_upper_mask = nonexact_mask & (upper < 1e4)

    exact_float = exact_mask.astype(np.float64)
    target = np.where(exact_mask, initial_lower, 0.0).astype(np.float64, copy=False)
    low = np.where(nonexact_mask, lower, 0.0).astype(np.float64, copy=False)
    high = np.where(finite_upper_mask, upper, 0.0).astype(np.float64, copy=False)
    lower_inf = np.where(nonexact_mask, lower, -np.inf).astype(np.float64, copy=False)
    upper_inf = np.where(finite_upper_mask, upper, np.inf).astype(
        np.float64, copy=False
    )

    comp_arrays = tuple(
        (np.asarray(c, dtype=np.intp), 1.0 / len(c)) for c in components if len(c) >= 4
    )
    chiral = np.array(chirals, dtype=np.float64).reshape(-1, 5)
    chiral_indices = (
        chiral[:, 0].astype(np.intp),
        chiral[:, 1].astype(np.intp),
        chiral[:, 2].astype(np.intp),
        chiral[:, 3].astype(np.intp),
    )
    chiral_sign = np.ascontiguousarray(chiral[:, 4], dtype=np.float64)
    return _DenseRefinementParameters(
        n_atoms=n_atoms,
        exact_mask=exact_mask,
        nonexact_mask=nonexact_mask,
        finite_upper_mask=finite_upper_mask,
        exact_float=exact_float,
        target=target,
        lower=low,
        upper=high,
        lower_inf=lower_inf,
        upper_inf=upper_inf,
        components=comp_arrays,
        chiral_indices=chiral_indices,
        chiral_sign=chiral_sign,
    )


prepare_parameters = _prepare_dense_parameters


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

    # Center coordinates before the Gram product to keep squared distances well
    # conditioned in float64 regardless of global translation.
    centered_coords = coordinates - coordinates.sum(axis=0) * (1.0 / n)
    sq = np.einsum("ij,ij->i", centered_coords, centered_coords)

    r2 = scratch.r2
    r = scratch.r
    tmp = scratch.tmp
    coeff = scratch.coeff

    np.matmul(centered_coords, centered_coords.T, out=r2)
    np.multiply(r2, -2.0, out=r2)
    np.add(r2, sq[:, None], out=r2)
    np.add(r2, sq[None, :], out=r2)
    np.maximum(r2, 1e-12, out=r)
    np.sqrt(r, out=r)

    if np.isfinite(coordinates).all():
        # Every undirected pair (i, j) appears twice in the symmetric (n, n) matrix.
        np.subtract(r, parameters.target, out=tmp)
        np.multiply(tmp, parameters.exact_float, out=tmp)
        t_flat = tmp.ravel()
        loss_exact = float(np.dot(t_flat, t_flat))
        np.multiply(tmp, 2.0 * W_EXACT, out=coeff)

        np.subtract(parameters.lower_inf, r, out=tmp)
        np.maximum(tmp, 0.0, out=tmp)
        loss_lower = float(np.dot(t_flat, t_flat))
        np.multiply(tmp, -2.0 * W_BOUND, out=tmp)
        np.add(coeff, tmp, out=coeff)

        np.subtract(r, parameters.upper_inf, out=tmp)
        np.maximum(tmp, 0.0, out=tmp)
        loss_upper = float(np.dot(t_flat, t_flat))
        np.multiply(tmp, 2.0 * W_BOUND, out=tmp)
        np.add(coeff, tmp, out=coeff)

        loss = 0.5 * (W_EXACT * loss_exact + W_BOUND * (loss_lower + loss_upper))
        np.divide(coeff, r, out=coeff)
        coeff[r2 <= 1e-12] = 0.0
    else:
        exact_diff = np.where(parameters.exact_mask, r - parameters.target, 0.0)
        lower_viol = np.where(
            parameters.nonexact_mask, np.maximum(parameters.lower - r, 0.0), 0.0
        )
        upper_viol = np.where(
            parameters.finite_upper_mask, np.maximum(r - parameters.upper, 0.0), 0.0
        )
        ed_flat = exact_diff.ravel()
        lv_flat = lower_viol.ravel()
        uv_flat = upper_viol.ravel()
        loss = 0.5 * (
            W_EXACT * float(np.dot(ed_flat, ed_flat))
            + W_BOUND
            * (float(np.dot(lv_flat, lv_flat)) + float(np.dot(uv_flat, uv_flat)))
        )
        dL_dr = (2.0 * W_EXACT) * exact_diff + (2.0 * W_BOUND) * (
            upper_viol - lower_viol
        )
        np.copyto(coeff, np.where(r2 > 1e-12, dL_dr / r, 0.0))

    np.sum(coeff, axis=1, out=scratch.row_sum)
    grad = scratch.row_sum[:, None] * centered_coords - coeff @ centered_coords

    xyz = coordinates[:, :3]
    if parameters.components:
        w_plane_2 = 2.0 * W_PLANE
        plane_sum = 0.0
        v0_buf = scratch.v0
        for comp, inv_len in parameters.components:
            pts = xyz[comp]
            pts = pts - pts.sum(axis=0) * inv_len
            cov = np.einsum("ki,kj->ij", pts, pts)
            eig0, v0 = _eigh_3x3_smallest(cov, v0_buf)
            plane_sum += eig0
            grad[comp, :3] += w_plane_2 * ((pts @ v0)[:, None] * v0[None, :])
        loss += W_PLANE * plane_sum

    if parameters.chiral_sign.size:
        i0, i1, i2, i3 = parameters.chiral_indices
        origin = xyz[i0]
        u = xyz[i1] - origin
        v = xyz[i2] - origin
        w = xyz[i3] - origin
        vxw = _cross3(v, w)
        volume = np.einsum("ij,ij->i", u, vxw)
        viol = np.maximum(CHIRAL_MARGIN - parameters.chiral_sign * volume, 0.0)
        loss += W_CHIRAL * float(np.dot(viol, viol))
        active = np.nonzero(viol > 0.0)[0]
        if active.size:
            scale = ((-2.0 * W_CHIRAL) * parameters.chiral_sign[active] * viol[active])[
                :, None
            ]
            ua = u[active]
            va = v[active]
            wa = w[active]
            gu = scale * vxw[active]
            gv = scale * _cross3(wa, ua)
            gw = scale * _cross3(ua, va)
            g0 = -(gu + gv + gw)
            grad_xyz = grad[:, :3]
            for j, idx in enumerate(active.tolist()):
                grad_xyz[i1[idx]] += gu[j]
                grad_xyz[i2[idx]] += gv[j]
                grad_xyz[i3[idx]] += gw[j]
                grad_xyz[i0[idx]] += g0[j]

    if fourth_dimension is not None and fourth_dimension > 0:
        c3 = coordinates[:, 3]
        fw = float(fourth_dimension)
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
    loss = float(np.dot(diff, diff))
    coeff = np.where(r2 > 1e-12, (2.0 * diff) / r, 0.0)
    gd = coeff[:, None] * delta
    np.add.at(grad, pair_i, gd)
    np.add.at(grad, pair_j, -gd)
    return loss, grad


@lru_cache(maxsize=8)
def _packed_rollover_indices(history_size: int) -> np.ndarray:
    indices: list[int] = []
    for col_idx in range(1, history_size):
        src = col_idx * (col_idx + 1) // 2 + 1
        indices.extend(range(src, src + col_idx))
    arr = np.asarray(indices, dtype=np.intp)
    arr.setflags(write=False)
    return arr


class _CompactTwoLoop:
    """Compact BLAS two-loop L-BFGS direction using packed triangular storage."""

    def __init__(self, history_size: int, n_vars: int):
        self._cap = history_size
        self._S = np.empty((history_size, n_vars), dtype=np.float64)
        self._Y = np.empty((history_size, n_vars), dtype=np.float64)
        # Upper-triangular R packed column-major: column k spans [k(k+1)/2, (k+1)(k+2)/2).
        # Every prefix _R_packed[:m(m+1)/2] is contiguous, avoiding f2py slice copies.
        self._R_packed = np.zeros(
            history_size * (history_size + 1) // 2, dtype=np.float64
        )
        self._D = np.empty(history_size, dtype=np.float64)
        self._shift_src = _packed_rollover_indices(history_size)
        self._shift_len = int(self._shift_src.size)
        self._m = 0
        self._last_step = None

    def _rebuild(self, steps, differences) -> None:
        m = len(steps)
        self._m = m
        self._last_step = steps[-1]
        for idx in range(m):
            self._S[idx] = steps[idx]
            self._Y[idx] = differences[idx]
        S = self._S[:m]
        Y = self._Y[:m]
        sy = S @ Y.T
        pos = 0
        for col_idx in range(m):
            end = pos + col_idx + 1
            self._R_packed[pos:end] = sy[: col_idx + 1, col_idx]
            pos = end
        self._D[:m] = np.diag(sy)

    def __call__(self, gradient, steps, differences, inverse_curvatures, scale):
        m = len(steps)
        if m == 0:
            self._m = 0
            self._last_step = None
            return -gradient * float(scale)
        last_step = steps[-1]
        if last_step is not self._last_step or m != self._m:
            if m == self._m + 1 and self._m < self._cap:
                k = self._m
                self._m = m
                self._last_step = last_step
                last_diff = differences[-1]
                self._S[k] = last_step
                self._Y[k] = last_diff
                col = self._S[:m] @ last_diff
                start = k * (k + 1) // 2
                self._R_packed[start : start + m] = col
                self._D[k] = col[k]
            elif m == self._cap and self._m == self._cap:
                k = self._cap - 1
                self._last_step = last_step
                last_diff = differences[-1]
                self._S[:k] = self._S[1:]
                self._Y[:k] = self._Y[1:]
                self._R_packed[: self._shift_len] = self._R_packed[self._shift_src]
                self._D[:k] = self._D[1:]
                self._S[k] = last_step
                self._Y[k] = last_diff
                col = self._S @ last_diff
                self._R_packed[self._shift_len : self._shift_len + self._cap] = col
                self._D[k] = col[k]
            else:
                self._rebuild(steps, differences)

        S = self._S[:m]
        Y = self._Y[:m]
        Rp = self._R_packed[: m * (m + 1) // 2]
        D = self._D[:m]
        q = -gradient
        a = S @ q
        u = blas.dtpsv(m, Rp, a, lower=0, trans=0, overwrite_x=1)
        r_tilde = float(scale) * (q - u @ Y)
        v = D * u - Y @ r_tilde
        p = blas.dtpsv(m, Rp, v, lower=0, trans=1, overwrite_x=1)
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
        raise FloatingPointError("ligand refinement produced nonfinite coordinates")
    return output


def _minimize_numpy(value_and_grad, x0: np.ndarray, *, max_iter: int) -> np.ndarray:
    shape = x0.shape
    flat0 = np.ascontiguousarray(x0, dtype=np.float64).ravel()
    if not np.isfinite(flat0).all():
        raise FloatingPointError("ligand refinement produced nonfinite coordinates")
    execution = _NumPyLBFGSExecution(history_size=50, n_vars=flat0.size)

    def evaluate(flat: np.ndarray) -> tuple[float, np.ndarray]:
        loss, grad = value_and_grad(flat.reshape(shape))
        return loss, grad.ravel()

    result = lbfgs_minimize(
        evaluate,
        flat0,
        execution,
        max_iter=max_iter,
        history_size=50,
    )
    return _as_finite_coordinates(result["x"].reshape(shape), dtype=np.float64)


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
    if parameters is None:
        parameters = _prepare_dense_parameters(L0, U0, L, U, components, chirals)
    scratch = _RefinementScratch(parameters.n_atoms)
    fourth = np.random.default_rng(rng_seed).normal(0, 0.5, (X0.shape[0], 1))
    coordinates = np.ascontiguousarray(np.hstack((X0, fourth)), dtype=np.float64)
    for weight in STAGE_A_ANNEAL:
        coordinates = _minimize_numpy(
            lambda coords, w=weight: _refinement_value_and_grad(
                coords, parameters, fourth_dimension=w, scratch=scratch
            ),
            coordinates,
            max_iter=STAGE_A_ITERS,
        )
    return _as_finite_coordinates(coordinates[:, :3], dtype=np.float32)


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
    if parameters is None:
        parameters = _prepare_dense_parameters(L0, U0, L, U, components, chirals)
    scratch = _RefinementScratch(parameters.n_atoms)
    coordinates = _minimize_numpy(
        lambda coords: _refinement_value_and_grad(coords, parameters, scratch=scratch),
        np.ascontiguousarray(X0, dtype=np.float64),
        max_iter=REFINE_ITERS,
    )
    return _as_finite_coordinates(coordinates, dtype=np.float32)


def planar_refine(Y0, tp, max_iters) -> np.ndarray:
    pair_i = np.asarray([p[0] for p in tp], dtype=np.intp)
    pair_j = np.asarray([p[1] for p in tp], dtype=np.intp)
    target = np.asarray([p[2] for p in tp], dtype=np.float64)
    return _minimize_numpy(
        lambda coords: _planar_value_and_grad(coords, pair_i, pair_j, target),
        np.ascontiguousarray(Y0, dtype=np.float64),
        max_iter=max_iters,
    )
