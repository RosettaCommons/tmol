"""Mirror-boundary receptor grids over prepared atom-type channels."""

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.scoring.grid import (
    DEFAULT_BBOX_PADDING,
    DEFAULT_VOXEL_SPACING,
    GRID_NAMES,
    check_grid_shape,
    prepare_receptor_grid,
    validate_geometry,
    validate_grid_request,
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
            2,
            spacing=np.float64(1),
            penalty=np.float64(0),
            aliases={0: 0},
        )
        return coeffs.reshape(values.shape).astype(values.dtype)


@dataclass(frozen=True)
class GridGeometry:
    """Cubic grid geometry with zero-based tensor indices."""

    origin: jax.Array
    dims: tuple[int, int, int]
    voxel_spacing: float
    ligand_com: jax.Array
    max_radius: float

    def __post_init__(self):
        validate_geometry(self.dims, self.voxel_spacing)

    def cartesian_from_zero_based_index(self, index):
        return self.origin + self.voxel_spacing * jnp.asarray(
            index, dtype=self.origin.dtype
        )

    def zero_based_index_from_cartesian(self, xyz):
        return (xyz - self.origin) / self.voxel_spacing


@dataclass(frozen=True)
class GridSet:
    """Rigid-receptor values with transformed repulsion and shared electrostatics."""

    geometry: GridGeometry
    atom_type_names: tuple[str, ...]
    atom_type_indices: jax.Array
    fa_atr: jax.Array
    fa_rep: jax.Array
    fa_sol: jax.Array
    fa_elec: jax.Array
    fa_atr_coeffs: jax.Array = field(init=False)
    fa_rep_coeffs: jax.Array = field(init=False)
    fa_sol_coeffs: jax.Array = field(init=False)
    fa_elec_coeffs: jax.Array = field(init=False)

    def __post_init__(self):
        n = len(self.atom_type_names)
        if not n or self.atom_type_indices.shape != (n,):
            raise ValueError("atom_type_indices must have one entry per grid type")
        for name in GRID_NAMES:
            values = getattr(self, name)
            dims = self.geometry.dims
            if values.shape != (dims if name == "fa_elec" else (n, *dims)):
                raise ValueError(f"{name} shape does not match the grid geometry")
            object.__setattr__(
                self, f"{name}_coeffs", compute_cubic_bspline_coefficients(values)
            )

    @property
    def atom_type_to_grid(self):
        return {name: index for index, name in enumerate(self.atom_type_names)}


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
    names = validate_grid_request(
        pose_stack, probe_atom_types, excluded_receptor_blocks
    )
    geometry, args = prepare_receptor_grid(
        pose_stack,
        names,
        param_db,
        ligand_name3,
        excluded_receptor_blocks,
        voxel_spacing,
        bbox_padding,
    )
    origin, dims, spacing, com, radius = geometry
    dev = resolve_device(device)
    cpu = jax.devices("cpu")[0]
    voxels = math.prod(dims)
    k = len(names)
    if k * voxels >= 2**31 - 1:
        raise ValueError("grid dimensions must fit 32-bit work indices")
    values = jax.ShapeDtypeStruct((k, voxels), np.float64)
    elec = jax.ShapeDtypeStruct((voxels,), np.float64)
    with jax.enable_x64(), jax.default_device(cpu):
        grids = stage(
            jax.device_put(args, cpu),
            "tmol_grid",
            (values, values, values, elec),
            3,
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
