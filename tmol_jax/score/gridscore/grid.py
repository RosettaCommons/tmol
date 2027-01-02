"""Mirror-boundary receptor grids over prepared atom-type channels."""

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.scoring.grid import (
    DEFAULT_BBOX_PADDING,
    DEFAULT_VOXEL_SPACING,
    BUILD,
    PREFILTER,
    GridGeometry as _GridGeometry,
    ReceptorChannels,
    check_grid_shape,
    prepare_receptor_grid,
)
from tmol_core.scoring.grid import probe_atom_types_from_name3  # noqa: F401
from tmol_jax._ffi import resolve_device, stage


def compute_cubic_bspline_coefficients(values):
    """Fit coefficients in FP64 with the shared mirror-boundary prefilter."""
    check_grid_shape(values)
    if values.dtype not in (np.float32, np.float64):
        raise TypeError("grid values must be float32 or float64")
    with jax.enable_x64():
        data = jnp.asarray(values, dtype=jnp.float64).reshape(-1, *values.shape[-3:])
        coeffs = stage(
            (data,),
            "tmol_grid",
            jax.ShapeDtypeStruct(data.shape, data.dtype),
            PREFILTER,
            spacing=np.float64(1),
            penalty=np.float64(0),
            aliases={0: 0},
        )
        return coeffs.reshape(values.shape).astype(values.dtype)


class GridGeometry(_GridGeometry):
    _xp = jnp


class GridSet(ReceptorChannels):
    _prefilter = staticmethod(compute_cubic_bspline_coefficients)


def build_grid(
    pose_stack,
    probe_atom_types,
    param_db,
    *,
    ligand_name3="LG1",
    voxel_spacing=DEFAULT_VOXEL_SPACING,
    bbox_padding=DEFAULT_BBOX_PADDING,
    excluded_receptor_blocks=(),
    device=None,
):
    """Prepare rigid receptor channels on CPU and place the grids on device."""
    names, geometry, args, shapes = prepare_receptor_grid(
        pose_stack,
        probe_atom_types,
        param_db,
        ligand_name3,
        excluded_receptor_blocks,
        voxel_spacing,
        bbox_padding,
    )
    origin, dims, spacing, com, radius = geometry
    dev = resolve_device(device)
    cpu = jax.devices("cpu")[0]
    outputs = tuple(jax.ShapeDtypeStruct(shape, np.float64) for shape in shapes)
    with jax.enable_x64(), jax.default_device(cpu):
        grids = stage(
            jax.device_put(args, cpu),
            "tmol_grid",
            outputs,
            BUILD,
            spacing=np.float64(spacing),
            penalty=np.float64(0),
        )
    with jax.enable_x64(), jax.default_device(dev):
        geometry = GridGeometry(
            jax.device_put(origin, dev), dims, spacing, jax.device_put(com, dev), radius
        )
        return GridSet(
            geometry,
            names,
            jax.device_put(args[4], dev),
            *(jax.device_put(g.reshape(*g.shape[:-1], *dims), dev) for g in grids),
        )
