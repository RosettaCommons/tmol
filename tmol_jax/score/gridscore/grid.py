"""Mirror-boundary receptor grids over prepared atom-type channels."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.scoring.grid import GRID_NAMES, check_grid_shape, validate_geometry
from tmol_jax._ffi import stage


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
