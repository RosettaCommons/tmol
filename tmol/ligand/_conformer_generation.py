"""Host NumPy analytical execution for shared ligand distance geometry."""

from contextlib import nullcontext
from dataclasses import dataclass
import math
import sys

import numpy as np
from scipy.linalg import blas

from tmol_core.ligand import _conformer_generation as _core
from tmol_core.ligand import refinement as _refinement
from tmol_core.optimization.strong_wolfe import lbfgs_minimize


def __getattr__(name):
    return getattr(_core, name)


_flush_denormals = nullcontext
flush_denormals = _flush_denormals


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


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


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


def _refinement_value_and_grad(
    coordinates: np.ndarray,
    parameters: _DenseRefinementParameters,
    *,
    fourth_dimension: float | None = None,
) -> tuple[float, np.ndarray]:
    """Analytical value and gradient matching ``refinement_loss``."""
    n = parameters.n_atoms
    if n == 0:
        return 0.0, np.zeros_like(coordinates)

    # Center coordinates before the Gram product to keep squared distances well
    # conditioned in float64 regardless of global translation.
    centered_coords = coordinates - coordinates.sum(axis=0) * (1.0 / n)
    sq = np.einsum("ij,ij->i", centered_coords, centered_coords)
    r2 = sq[:, None] + sq[None, :] - 2.0 * (centered_coords @ centered_coords.T)
    r = np.sqrt(np.maximum(r2, 1e-12))

    if np.isfinite(r).all():
        exact_diff = (r - parameters.target) * parameters.exact_float
        lower_viol = np.maximum(parameters.lower_inf - r, 0.0)
        upper_viol = np.maximum(r - parameters.upper_inf, 0.0)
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
    # Every undirected pair (i, j) appears twice in the symmetric (n, n) matrix.
    loss = 0.5 * (
        _refinement.W_EXACT * float(np.dot(ed_flat, ed_flat))
        + _refinement.W_BOUND
        * (float(np.dot(lv_flat, lv_flat)) + float(np.dot(uv_flat, uv_flat)))
    )

    dL_dr = (2.0 * _refinement.W_EXACT) * exact_diff + (2.0 * _refinement.W_BOUND) * (
        upper_viol - lower_viol
    )
    coeff = np.where(r2 > 1e-12, dL_dr / r, 0.0)
    grad = coeff.sum(axis=1, keepdims=True) * centered_coords - coeff @ centered_coords

    xyz = coordinates[:, :3]
    if parameters.components:
        k = len(parameters.components)
        covs = np.empty((k, 3, 3), dtype=np.float64)
        centered_pts = []
        for idx, (comp, inv_len) in enumerate(parameters.components):
            pts = xyz[comp]
            pts = pts - pts.sum(axis=0) * inv_len
            centered_pts.append(pts)
            covs[idx] = pts.T @ pts
        eigvals, eigvecs = np.linalg.eigh(covs)
        loss += _refinement.W_PLANE * float(eigvals[:, 0].sum())
        w_plane_2 = 2.0 * _refinement.W_PLANE
        for idx, (comp, _) in enumerate(parameters.components):
            v0 = eigvecs[idx, :, 0]
            grad[comp, :3] += w_plane_2 * (
                (centered_pts[idx] @ v0)[:, None] * v0[None, :]
            )

    if parameters.chiral_sign.size:
        i0, i1, i2, i3 = parameters.chiral_indices
        origin = xyz[i0]
        u = xyz[i1] - origin
        v = xyz[i2] - origin
        w = xyz[i3] - origin
        vxw = _cross3(v, w)
        volume = np.einsum("ij,ij->i", u, vxw)
        viol = np.maximum(
            _refinement.CHIRAL_MARGIN - parameters.chiral_sign * volume, 0.0
        )
        loss += _refinement.W_CHIRAL * float(np.dot(viol, viol))
        active = np.nonzero(viol > 0.0)[0]
        if active.size:
            scale = (
                (-2.0 * _refinement.W_CHIRAL)
                * parameters.chiral_sign[active]
                * viol[active]
            )[:, None]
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
    """Analytical value and gradient matching ``planar_loss``."""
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


class _CompactTwoLoop:
    """Compact BLAS two-loop L-BFGS direction using incremental triangular factors."""

    def __init__(self, history_size: int, n_vars: int):
        self._cap = history_size
        self._S = np.empty((history_size, n_vars), dtype=np.float64)
        self._Y = np.empty((history_size, n_vars), dtype=np.float64)
        self._R = np.zeros((history_size, history_size), dtype=np.float64, order="F")
        self._D = np.empty(history_size, dtype=np.float64)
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
        self._R[:m, :m] = np.triu(sy)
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
                self._R[:m, k] = col
                self._D[k] = col[k]
            elif m == self._cap and self._m == self._cap:
                k = self._cap - 1
                self._last_step = last_step
                last_diff = differences[-1]
                self._S[:k] = self._S[1:]
                self._Y[:k] = self._Y[1:]
                self._R[:k, :k] = self._R[1:, 1:]
                self._D[:k] = self._D[1:]
                self._S[k] = last_step
                self._Y[k] = last_diff
                col = self._S @ last_diff
                self._R[:, k] = col
                self._D[k] = col[k]
            else:
                self._rebuild(steps, differences)

        S = self._S[:m]
        Y = self._Y[:m]
        R = self._R[:m, :m]
        D = self._D[:m]
        q = -gradient
        a = S @ q
        u = blas.dtrsv(R, a, lower=0, trans=0, overwrite_x=1)
        r_tilde = float(scale) * (q - u @ Y)
        v = D * u - Y @ r_tilde
        p = blas.dtrsv(R, v, lower=0, trans=1, overwrite_x=1)
        return r_tilde + p @ S


class _NumPyLBFGSExecution:
    clone = staticmethod(np.copy)
    dot = staticmethod(lambda x, y: float(np.dot(x, y)))
    abs_max = staticmethod(lambda x: float(np.max(np.abs(x))) if x.size else 0.0)
    abs_sum = staticmethod(lambda x: float(np.sum(np.abs(x))))
    sqrt = staticmethod(math.sqrt)
    add_scaled = staticmethod(lambda x, y, alpha: x + alpha * y)

    def __init__(self, history_size: int, n_vars: int):
        self.two_loop = _CompactTwoLoop(history_size, n_vars)


def _minimize_numpy(value_and_grad, x0: np.ndarray, *, max_iter: int) -> np.ndarray:
    shape = x0.shape
    flat0 = np.ascontiguousarray(x0, dtype=np.float64).ravel()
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
    return result["x"].reshape(shape)


def _chiral_anneal(X0, L0, U0, L, U, components, chirals, rng_seed: int) -> np.ndarray:
    parameters = _prepare_dense_parameters(L0, U0, L, U, components, chirals)
    fourth = np.random.default_rng(rng_seed).normal(0, 0.5, (X0.shape[0], 1))
    coordinates = np.ascontiguousarray(np.hstack((X0, fourth)), dtype=np.float64)
    for weight in _refinement.STAGE_A_ANNEAL:
        coordinates = _minimize_numpy(
            lambda coords, w=weight: _refinement_value_and_grad(
                coords, parameters, fourth_dimension=w
            ),
            coordinates,
            max_iter=_refinement.STAGE_A_ITERS,
        )
    return np.ascontiguousarray(coordinates[:, :3], dtype=np.float32)


def _stress_refine(X0, L0, U0, L, U, components, chirals) -> np.ndarray:
    parameters = _prepare_dense_parameters(L0, U0, L, U, components, chirals)
    coordinates = _minimize_numpy(
        lambda coords: _refinement_value_and_grad(coords, parameters),
        np.ascontiguousarray(X0, dtype=np.float64),
        max_iter=_refinement.REFINE_ITERS,
    )
    return np.ascontiguousarray(coordinates, dtype=np.float32)


def planar_refine(Y0, tp, max_iters) -> np.ndarray:
    pair_i = np.asarray([p[0] for p in tp], dtype=np.intp)
    pair_j = np.asarray([p[1] for p in tp], dtype=np.intp)
    target = np.asarray([p[2] for p in tp], dtype=np.float64)
    return _minimize_numpy(
        lambda coords: _planar_value_and_grad(coords, pair_i, pair_j, target),
        np.ascontiguousarray(Y0, dtype=np.float64),
        max_iter=max_iters,
    )


chiral_anneal = _chiral_anneal
stress_refine = _stress_refine


def _bind_core_conformer(fn):
    def wrapper(*args, execution=None, **kwargs):
        return fn(*args, execution=execution or sys.modules[__name__], **kwargs)

    wrapper.__name__ = fn.__name__
    return wrapper


for _name in (
    "_embed_ligand",
    "_planar_component_distances",
    "_bounds_matrix",
    "_embed_coordinates",
):
    globals()[_name] = _bind_core_conformer(getattr(_core, _name))
