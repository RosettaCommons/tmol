"""Shared molecular channel order and input checks for receptor grids."""

import math

import numpy as np

from tmol_core.runtime import to_numpy
from tmol_core.scoring.elec import (
    elec_global_columns,
    native_elec_global_parameters,
    partial_charge_table,
    partial_charges_for_block,
)
from tmol_core.scoring.ljlk import (
    ljlk_global_columns,
    ljlk_palette_fields,
    ljlk_type_columns,
    native_global_parameters,
)

GRID_NAMES = ("fa_atr", "fa_rep", "fa_sol", "fa_elec")
GRID_CHANNELS = ("fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec")
OUT_OF_BOUNDS_PENALTY = 50.0
DEFAULT_VOXEL_SPACING, DEFAULT_BBOX_PADDING = 0.25, 4.0


def validate_geometry(dims, voxel_spacing):
    if len(dims) != 3 or any(d <= 0 for d in dims):
        raise ValueError("dims must contain three positive integers")
    _validate_spacing(voxel_spacing)


def _validate_spacing(voxel_spacing):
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


def probe_atom_types_from_name3(pose_stack, ligand_name3="LG1"):
    """Return all chemical atom types in matching ligand blocks."""
    blocks = pose_stack.packed_block_types.active_block_types
    names = {
        atom.atom_type
        for i in to_numpy(pose_stack.block_type_ind).reshape(-1)
        if i >= 0 and blocks[i].name3 == ligand_name3
        for atom in blocks[i].atoms
    }
    if not names:
        raise ValueError(f"no ligand block type with name3={ligand_name3!r}")
    return tuple(sorted(names))


def validate_grid_request(pose, probe_atom_types, excluded_receptor_blocks):
    if pose.n_poses != 1:
        raise ValueError("M2b grid construction supports exactly one pose")
    if len(set(excluded_receptor_blocks)) != len(excluded_receptor_blocks):
        raise ValueError("excluded_receptor_blocks must not contain duplicates")
    if any(b < 0 or b >= pose.max_n_blocks for b in excluded_receptor_blocks):
        raise ValueError("excluded receptor block is out of range")
    if not (names := tuple(sorted(set(probe_atom_types)))):
        raise ValueError("at least one probe atom type is required")
    return names


def probe_type_indices(database, names):
    rows = {atom.name: i for i, atom in enumerate(database.chemical.atom_types)}
    if missing := [name for name in names if name not in rows]:
        raise ValueError(f"unknown probe atom types: {missing}")
    return np.asarray([rows[name] for name in names], dtype=np.int64)


def grid_geometry(ligand_coords, voxel_spacing, bbox_padding):
    """Ligand-centered cubic grid. Compute the box in double precision."""
    _validate_spacing(voxel_spacing)
    if not len(ligand_coords):
        raise ValueError("at least one ligand atom is required")
    xyz = np.asarray(ligand_coords, dtype=np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError("nonfinite ligand coordinates")
    com = xyz.mean(axis=0)
    radius = max(np.linalg.norm(xyz - com, axis=1).max(), 1.5 * bbox_padding)
    half = radius + bbox_padding
    dim = math.ceil(2 * half / voxel_spacing)
    return com - half, (dim,) * 3, float(voxel_spacing), com, float(radius)


def _host_cells(points, cutoff):
    """Stable cell order for eager host preparation of a rigid receptor."""
    minimum = points.min(axis=0)
    origin = np.minimum(np.floor(minimum / cutoff) * cutoff, minimum)
    cells = np.floor((points - origin) / cutoff).astype(np.int64)
    dims = cells.max(axis=0) + 1
    linear = np.ravel_multi_index(cells.T, dims)
    order = np.argsort(linear, kind="stable")
    offsets = np.searchsorted(linear[order], np.arange(dims.prod() + 1))
    return offsets, order, origin, dims


def prepare_receptor_grid(
    pose, probe_names, database, ligand_name3, excluded, spacing, padding
):
    """Bind the host receptor, probe types, native radial terms, and cell list."""
    pbt = pose.packed_block_types
    probes = probe_type_indices(database, probe_names)
    blocks = pbt.active_block_types
    types = to_numpy(pose.block_type_ind[0])
    offsets = to_numpy(pose.block_coord_offset[0])
    coords = to_numpy(pose.coords[0], np.float64)
    real = types >= 0
    safe = types.clip(min=0)
    ligand = real & np.asarray([b.name3 == ligand_name3 for b in blocks])[safe]
    receptor = real & ~ligand
    receptor[list(excluded)] = False
    mask = pbt.host_data.atom_is_real[safe]
    lb, la = np.nonzero(mask & ligand[:, None])
    rb, ra = np.nonzero(mask & receptor[:, None])
    if not lb.size or not rb.size:
        raise ValueError("a receptor grid requires ligand and receptor atoms")
    geometry = grid_geometry(coords[offsets[lb] + la], spacing, padding)
    origin, dims = geometry[:2]

    fields = ljlk_palette_fields(pbt, database)
    fields = {k: v.astype(np.float64) for k, v in fields.items()}
    fields["is_hydrogen"] = np.zeros_like(fields["lj_radius"])
    with np.errstate(invalid="ignore", divide="ignore"):
        params = np.stack(ljlk_type_columns(fields, np.sqrt), axis=1)
    lj = native_global_parameters(
        ljlk_global_columns(database.scoring.ljlk.global_parameters)
    ).astype(np.float64)
    # Match the FP32 scoring tables before fitting the FP64 grid splines.
    columns = elec_global_columns(database.scoring.elec.global_parameters)
    elec = native_elec_global_parameters(
        np.asarray(columns, dtype=np.float32), np.float64
    )
    cutoff = max(lj[0, 0], elec[0, 4])
    table = partial_charge_table(database.scoring.elec)
    charges = np.zeros_like(pbt.host_data.atom_is_real, dtype=np.float64)
    for i in np.unique(types[rb]):
        b = blocks[i]
        charges[i, : b.n_atoms] = partial_charges_for_block(
            b, table, chem_db=database.chemical
        )
    xyz = coords[offsets[rb] + ra]
    if not np.isfinite(xyz).all():
        raise ValueError("nonfinite receptor coordinates")
    # Keep one atom for an empty neighborhood, just like the device builder.
    hi = origin + (np.asarray(dims) - 1) * spacing
    keep = ((xyz >= origin - cutoff - 1e-3) & (xyz <= hi + cutoff + 1e-3)).all(axis=1)
    if not keep.any():
        keep[0] = True
    xyz, rows, atoms = xyz[keep], types[rb[keep]], ra[keep]
    args = (
        xyz,
        pbt.host_data.atom_types[rows, atoms].astype(np.int64),
        charges[rows, atoms],
        np.empty((0, 4, 3)),
        probes,
        params,
        *_host_cells(xyz, cutoff),
        origin,
        lj,
        elec,
        np.zeros(4),
        np.asarray(dims, dtype=np.int64),
    )
    return geometry, args
