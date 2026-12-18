"""Ordered LJ/LK host parameters and validation of the active chemistry."""

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np

from tmol_core.scoring.atom_types import atom_type_parameters
from tmol_core.scoring.tiling import tile_subset_indices

LJLK_TILE_SIZE = 32
LJLK_FIELDS = ("lj_radius", "lj_wdepth", "lk_dgfree", "lk_lambda", "lk_volume")

LJLK_TYPE_FLAGS = (
    "is_donor",
    "is_hydroxyl",
    "is_polarh",
    "is_acceptor",
    "is_carbon_lk",
)
LJLK_GRID_TYPE_FIELDS = LJLK_FIELDS + LJLK_TYPE_FLAGS
LJLK_NATIVE_TYPE_FIELDS = (*LJLK_GRID_TYPE_FIELDS, "is_hydrogen")
LJ_HBOND_FIELDS = ("lj_hbond_dis", "lj_hbond_OH_donor_dis", "lj_hbond_hdis")


def pack_ljlk_tiles(pbt, tile_size=LJLK_TILE_SIZE, *, blocks=None):
    """Pack heavy-atom indices for native Torch and portable score records."""
    if blocks is None:
        host = pbt.host_data
        heavy = host.atom_is_real & (host.atom_is_hydrogen == 0)
        blocks = (tile_subset_indices(np.flatnonzero(row), tile_size) for row in heavy)

    n_tiles = (pbt.max_n_atoms + tile_size - 1) // tile_size
    counts = np.zeros((pbt.n_types, n_tiles), dtype=np.int32)
    indices = np.full((pbt.n_types, n_tiles * tile_size), -1, dtype=np.int32)
    for i, (atoms, sizes) in enumerate(blocks):
        indices[i, : atoms.size] = atoms
        counts[i, : sizes.size] = sizes
    return counts, indices


class LJLKOptions:
    soft_repulsive = False

    def set_options(self, options: dict) -> None:
        self.soft_repulsive = options.get("soft_rep", False)


@dataclass
class LJLKTypeData:
    names: tuple
    values: np.ndarray
    is_carbon_lk: np.ndarray
    invalid_type_parameters: dict

    def fields(self, atom_type_flags):
        values = dict(zip(LJLK_FIELDS, self.values.T))
        values.update(atom_type_flags)
        values["is_carbon_lk"] = self.is_carbon_lk
        return values

    def native_parameters(self, atom_type_flags):
        return native_ljlk_type_parameters(self.fields(atom_type_flags))

    def validate_block_type(self, block_type):
        validate_block_type(block_type, self.invalid_type_parameters)


def validate_block_type(block_type, invalid_type_parameters):
    if not invalid_type_parameters:
        return
    invalid = [
        f"{atom.name} ({atom.atom_type}): {', '.join(fields)}"
        for atom in block_type.atoms
        if (fields := invalid_type_parameters.get(atom.atom_type))
    ]
    if invalid:
        raise ValueError(
            f"Residue {block_type.name} has missing or non-finite LJLK parameters: "
            + "; ".join(invalid)
        )


def ljlk_type_parameters(names, database):
    """Pack float32 kernel values in the supplied chemical type order.

    Missing unused types and explicit padding retain NaNs. Callers validate
    active types before gathering or replacing padding with safe values.
    """
    names = tuple(names)
    records = {row.name: row for row in database.atom_type_parameters}
    if len(records) != len(database.atom_type_parameters):
        raise ValueError("LJLK atom type parameter names must be unique")
    values = np.full((len(names), len(LJLK_FIELDS)), np.nan, dtype=np.float32)
    with np.errstate(over="ignore"):
        for i, name in enumerate(names):
            if name in records:
                values[i] = [getattr(records[name], field) for field in LJLK_FIELDS]
    finite = np.isfinite(values)
    invalid = {
        name: tuple(field for field, valid in zip(LJLK_FIELDS, finite[i]) if not valid)
        for i in np.flatnonzero(~finite.all(axis=1))
        if (name := names[i]) is not None
    }
    return LJLKTypeData(
        names,
        values,
        np.asarray([name in ("CH1", "CH2", "CH3", "Caro") for name in names]),
        invalid,
    )


def ljlk_palette_fields(pbt, database):
    """Order the shared LJ/LK and LK-Ball rows for every possible rotamer."""
    names, flags = atom_type_parameters(
        database.chemical.atom_types, ordered_like=pbt.chem_db.atom_types
    )
    lj = ljlk_type_parameters(names, database.scoring.ljlk)
    if lj.invalid_type_parameters:
        for block in pbt.active_block_types:
            lj.validate_block_type(block)
    return lj.fields(flags)


def lk_isotropic_coefficients(dgfree, lk_lambda):
    """Preserve the caller's precision and device, including float64 grid scoring."""
    return -dgfree / (2 * 5.56832799683 * lk_lambda), 1 / (lk_lambda * lk_lambda)


def ljlk_type_columns(p, sqrt):
    """Native column order for pre-cast fields on either host or device."""
    return (
        p["lj_radius"],
        sqrt(p["lj_wdepth"]),
        *(p[name] for name in LJLK_NATIVE_TYPE_FIELDS[2:]),
        *lk_isotropic_coefficients(p["lk_dgfree"], p["lk_lambda"]),
    )


def native_ljlk_type_parameters(parameters):
    """Pack the canonical 13-scalar native record from NumPy field arrays."""
    p = {
        name: np.asarray(parameters[name], dtype=np.float32)
        for name in LJLK_NATIVE_TYPE_FIELDS
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack(ljlk_type_columns(p, np.sqrt), axis=1)


def global_columns(parameters, fields):
    """Read database records or device fields without converting their values."""
    if isinstance(parameters, Mapping):
        return tuple(parameters[name] for name in fields)
    return tuple(getattr(parameters, name) for name in fields)


def native_global_parameters(columns):
    return np.stack(
        [np.atleast_1d(np.asarray(v, dtype=np.float32)) for v in columns], axis=1
    )


def ljlk_global_columns(parameters, soft_repulsive=False):
    sigma = "lj_dlin_sigma_factor_soft" if soft_repulsive else "lj_dlin_sigma_factor"
    return global_columns(parameters, ("max_dis", sigma, *LJ_HBOND_FIELDS))


def native_ljlk_global_parameters(parameters, soft_repulsive=False):
    return native_global_parameters(ljlk_global_columns(parameters, soft_repulsive))
