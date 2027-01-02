"""Shared molecular channel order and input checks for receptor grids."""

import math


GRID_NAMES = ("fa_atr", "fa_rep", "fa_sol", "fa_elec")
GRID_CHANNELS = ("fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec")
OUT_OF_BOUNDS_PENALTY = 50.0


def validate_geometry(dims, voxel_spacing):
    if len(dims) != 3 or any(d <= 0 for d in dims):
        raise ValueError("dims must contain three positive integers")
    if not math.isfinite(voxel_spacing) or voxel_spacing <= 0:
        raise ValueError("voxel_spacing must be finite and positive")


def check_grid_shape(values):
    if values.ndim < 3:
        raise ValueError("grid values must have at least three dimensions")
    if any(s <= 0 for s in values.shape[-3:]):
        raise ValueError("spatial grid dimensions must be positive")


def grid_indices(atom_type_to_grid, ligand_atom_types):
    try:
        return [atom_type_to_grid[name] for name in ligand_atom_types]
    except KeyError as error:
        raise ValueError("ligand atom types are absent from the grid") from error
