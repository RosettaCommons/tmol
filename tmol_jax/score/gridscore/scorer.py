"""JAX bindings for the shared native receptor-grid scorer."""

from functools import partial
import sys

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.scoring.grid import (
    GRID_CHANNELS,
    GRID_NAMES,
    OUT_OF_BOUNDS_PENALTY,
    grid_indices,
)
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._ffi import resolve_device, stage
from tmol_jax.score import ScoreType, beta2016_score_function

_S = jax.ShapeDtypeStruct
# GridStorage in tmol/kernels/grid.hh. Only coefficients use compact storage.
_COMPACT = {
    np.dtype(dt): i
    for i, dt in enumerate((jnp.float16, jnp.bfloat16, jnp.float8_e4m3fn), start=1)
}


def _storage(dtype, compute):
    if dtype == compute and compute in (np.float32, np.float64):
        return 0
    if compute != np.float32 or dtype not in _COMPACT:
        raise ValueError(
            "grid_dtype must match float32/64 compute or use compact storage with float32"
        )
    return _COMPACT[dtype]


def _pack(coeffs, storage):
    return jax.lax.bitcast_convert_type(coeffs, jnp.uint8) if storage else coeffs


def _interpolate(coefficients, indices, channels):
    storage = _storage(coefficients.dtype, indices.dtype)
    values = _S((indices.shape[0],), indices.dtype)
    slopes = _S(indices.shape, indices.dtype)
    return stage(
        (indices, channels, _pack(coefficients, storage)),
        "tmol_grid",
        (values, slopes, values, slopes),
        0,
        storage,
        spacing=np.float64(1),
        penalty=np.float64(OUT_OF_BOUNDS_PENALTY),
    )


def _interpolate_fwd(*args):
    v, g, p, dp = _interpolate(*args)
    return (v, p), (g, dp)


@jax.custom_vjp
def _sample(*args):
    return _interpolate_fwd(*args)[0]


def _interpolate_bwd(slopes, weights):
    g, dp = slopes
    dv, dpenalty = weights
    return None, dv[:, None] * g + dpenalty[:, None] * dp, None


_sample.defvjp(_interpolate_fwd, _interpolate_bwd)


def interpolate_grid(coefficients, indices, grid_indices, penalty=False):
    """Boundary-clamped cubic values and optional quadratic outside penalties."""
    result = _sample(coefficients, indices, grid_indices)
    return result if penalty else result[0]


@partial(
    jit_without_autotuning,
    static_argnames=("spacing", "storage", "operation", "gradient"),
)
def _atoms(coords, params, spacing, storage, operation, gradient):
    energies = _S((coords.shape[0], params[0].shape[0]), coords.dtype)
    outputs = (energies, _S(coords.shape, coords.dtype)) if gradient else energies
    result = stage(
        (coords, *params),
        "tmol_grid",
        outputs,
        operation,
        storage,
        spacing=np.float64(spacing),
        penalty=np.float64(OUT_OF_BOUNDS_PENALTY),
    )
    if gradient:
        return result[0].sum(axis=1), result[1]
    return result.sum(axis=1)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _score(coords, params, spacing, storage, operation):
    return _atoms(coords, params, spacing, storage, operation, False)


_score.defvjp(
    lambda *args: _atoms(*args, True),
    lambda spacing, storage, operation, grad, weight: (
        grad * weight[:, None, None],
        None,
    ),
)


def _compress(coeffs, grid_dtype):
    if grid_dtype == jnp.bfloat16:
        return coeffs.astype(grid_dtype), jnp.empty((0,), dtype=jnp.float32)
    limit = float(jnp.finfo(grid_dtype).max)
    peak = jnp.max(jnp.abs(coeffs), axis=(1, 2, 3))
    scaled = peak > 0
    if grid_dtype == jnp.float16:
        scaled &= jnp.max(peak) > limit
    scale = jnp.where(scaled, peak / limit, 1.0)
    scaled = jnp.clip(coeffs / scale[:, None, None, None], -limit, limit)
    return scaled.astype(grid_dtype), scale


class GridScorer:
    """Weighted receptor-grid energies and Cartesian gradients of ligand poses."""

    def __init__(
        self,
        grids,
        ligand_atom_types,
        ligand_charges,
        *,
        score_function=None,
        grid_atoms=None,
        grid_dtype=None,
        dtype=None,
        device=None,
    ):
        self.device = dev = resolve_device(device)
        self.dtype = dt = np.dtype(jnp.float32 if dtype is None else dtype)
        if dt == np.float64 and not jax.config.x64_enabled:
            raise ValueError("float64 scoring requires jax_enable_x64=True")
        self.grid_dtype = gd = np.dtype(dt if grid_dtype is None else grid_dtype)
        self._storage = storage = _storage(gd, dt)
        # Retain only the coefficients used by the scorer, especially in FP8.
        self.geometry = grids.geometry
        self._spacing = float(grids.geometry.voxel_spacing)
        types = grid_indices(grids.atom_type_to_grid, ligand_atom_types)
        if grid_atoms is None:
            slots = np.arange(len(types), dtype=np.int32)
        else:
            slots = np.asarray(grid_atoms)
            if not np.issubdtype(slots.dtype, np.integer):
                raise TypeError("grid_atoms must contain integer indices")
            slots = check_int32(slots)
        if np.shape(slots) != (len(types),) or np.shape(ligand_charges) != (
            len(types),
        ):
            raise ValueError("each grid atom needs one type and charge")
        score_function = score_function or beta2016_score_function(device=dev)
        self._offload = (
            score_function.offload
            if sys.platform == "darwin"
            and dev.platform == "cpu"
            and gd == dt == np.float32
            else False
        )
        weights = [score_function.get_weight(ScoreType[name]) for name in GRID_CHANNELS]
        with jax.default_device(dev):

            def array(x):
                return jnp.asarray(x, dtype=dt, device=dev)

            coeffs, scales = [], []
            for name in GRID_NAMES:
                c = array(getattr(grids, f"{name}_coeffs"))
                if name == "fa_elec":
                    c = c[None]
                if storage:
                    c, scale = _compress(c, gd)
                    scales.append(scale)
                coeffs.append(_pack(c, storage))
            empty = jnp.empty((0, *grids.geometry.dims), dtype=gd)
            if scales:
                scales.append(jnp.empty((0,), dtype=dt))
            self._params = (
                jnp.asarray(slots, dtype=jnp.int32, device=dev),
                jnp.asarray(types, dtype=jnp.int32, device=dev).reshape(1, -1),
                array(ligand_charges)[None],
                *coeffs,
                _pack(empty, storage),
                array(grids.geometry.origin),
                array(weights),
                *scales,
            )

    def _args(self, coords):
        if coords.ndim != 3 or coords.shape[-1] != 3 or coords.dtype != self.dtype:
            raise TypeError(f"expected {self.dtype} [pose, atom, 3] coordinates")
        # GridOp in tmol/kernels/grid.hh. Bound the cost of copying grids for
        # small calls. An explicit request also permits timing smaller batches.
        use_metal = self._offload
        if use_metal is None:
            items = coords.shape[0] * self._params[0].size
            use_metal = (
                items >= 131072 and sum(x.nbytes for x in self._params) <= 64 * items
            )
        return coords, self._params, self._spacing, self._storage, 4 if use_metal else 1

    def __call__(self, coords):
        """One energy per pose, differentiable with respect to coordinates."""
        return _score(*self._args(coords))

    def value_and_grad(self, coords):
        """Return per-pose energies and analytic Cartesian gradients."""
        return _atoms(*self._args(coords), True)
