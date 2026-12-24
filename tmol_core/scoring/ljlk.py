"""Ordered LJ/LK host parameters and validation of the active chemistry."""

from dataclasses import dataclass

import attr
import numpy as np

from . import parameter_columns
from .atom_types import atom_type_lookup, atom_type_parameters, block_type_indices
from .count_pair import packed_ljlk_distances
from .radial import AtomPairPreparation, palette_atom_types, palette_type_rows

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


def pack_ljlk_type_flags(p, *, include_hydrogen=True):
    """Pack boolean atom-type flags into one exact integer-valued float column."""
    flags = (
        p["is_donor"]
        + 2 * p["is_hydroxyl"]
        + 4 * p["is_polarh"]
        + 8 * p["is_acceptor"]
        + 16 * p["is_carbon_lk"]
    )
    if include_hydrogen:
        flags = flags + 32 * p["is_hydrogen"]
    return flags


def ljlk_type_columns(p, sqrt):
    """Native column order for pre-cast fields on either host or device."""
    return (
        p["lj_radius"],
        sqrt(p["lj_wdepth"]),
        p["lk_volume"],
        *lk_isotropic_coefficients(p["lk_dgfree"], p["lk_lambda"]),
        pack_ljlk_type_flags(p, include_hydrogen=True),
    )


def native_global_parameters(columns):
    return np.stack(
        [np.atleast_1d(np.asarray(v, dtype=np.float32)) for v in columns], axis=1
    )


def ljlk_global_columns(parameters, soft_repulsive=False):
    sigma = "lj_dlin_sigma_factor_soft" if soft_repulsive else "lj_dlin_sigma_factor"
    return parameter_columns(parameters, ("max_dis", sigma, *LJ_HBOND_FIELDS))


class LJLKPreparation(AtomPairPreparation):
    """Lennard-Jones and isotropic solvation tables for every frontend."""

    soft_repulsive = False
    operands = (
        "atom_types",
        "n_conn",
        "conn_atoms",
        "paths",
        "ligand_typed",
        "type_params",
        "globals",
    )

    def set_options(self, options: dict) -> None:
        self.soft_repulsive = options.get("soft_rep", False)

    def setup_native(self, database):
        super().setup_native(database)
        names, flags = atom_type_parameters(database.chemical.atom_types)
        self._type_data = ljlk_type_parameters(names, database.scoring.ljlk)
        self._type_flags = flags
        self._type_lookup = atom_type_lookup(names)

    def validate_block(self, block):
        block_type_indices(None, block, lookup=self._type_lookup)
        self._type_data.validate_block_type(block)

    def reach(self):
        return float(self.param_db.scoring.ljlk.global_parameters.max_dis)

    def parameter_settings(self):
        return (self.soft_repulsive,)

    def parameter_sets(self):
        record = self.param_db.scoring.ljlk.global_parameters
        return {
            "type_params": self._type_data.fields(self._type_flags),
            "global_params": {
                name: np.asarray(value, dtype=np.float32).reshape(-1)
                for name, value in attr.asdict(record).items()
            },
        }

    def palette_tables(self, pbt):
        for block in pbt.active_block_types:
            self.validate_block(block)
        paths, generic = packed_ljlk_distances(
            pbt.active_block_types, pbt.max_n_atoms, self.rosetta_typed
        )
        return {
            "atom_types": palette_atom_types(pbt),
            "paths": paths,
            "ligand_typed": generic,
            "_type_rows": palette_type_rows(
                self.param_db.chemical.atom_types, pbt.chem_db.atom_types
            ),
        }

    def parameter_tables(self, sets, palette, xp):
        rows = palette["_type_rows"]
        types = sets["type_params"]
        fields = {
            name: xp.asarray(types[name][rows], dtype=xp.float32)
            for name in LJLK_NATIVE_TYPE_FIELDS
        }
        with np.errstate(invalid="ignore", divide="ignore"):
            columns = ljlk_type_columns(fields, xp.sqrt)
        glob = ljlk_global_columns(sets["global_params"], self.soft_repulsive)
        return {"type_params": xp.stack(columns, 1), "globals": xp.stack(glob, 1)}
