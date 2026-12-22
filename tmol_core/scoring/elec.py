"""Canonical electrostatic charge and count-pair lookup on host chemistry.

Tables belong to their parameter-database owner. Each lookup returns a fresh
NumPy array; frontends own device materialization and topology-aware caching.
"""

import math

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from tmol_core.weak_identity_cache import WeakIdentityLRU
from .count_pair import electrostatic_distances
from .radial import AtomPairPreparation
from typing import TypeAlias

import attr
import numpy as np

PartialChargeTable: TypeAlias = Mapping[str, Mapping[str, Mapping[str, float]]]
CountPairTable: TypeAlias = Mapping[str, Mapping[str, Mapping[str, str]]]
_ELEC_TABLES = WeakIdentityLRU(capacity=8)


def _variant_table(rows, atom_field, value_field):
    table = {}
    for row in rows:
        base, _, variant = row.res.partition(":")
        table.setdefault(base, {}).setdefault(getattr(row, atom_field), {})[variant] = (
            getattr(row, value_field)
        )
    return table


def _cached_variant_table(database, key, rows, atom_field, value_field):
    try:
        return _ELEC_TABLES.get_or_create(
            database,
            key,
            lambda: _variant_table(rows, atom_field, value_field),
        )
    except TypeError:
        return _variant_table(rows, atom_field, value_field)


def partial_charge_table(database) -> PartialChargeTable:
    """Index charge rows by residue, atom and exact patch tag; last row wins."""
    return _cached_variant_table(
        database, "charges", database.atom_charge_parameters, "atom", "charge"
    )


def count_pair_table(database) -> CountPairTable:
    """Index outer -> inner rows; the outer atom represents the inner atom."""
    return _cached_variant_table(
        database,
        "cp_reps",
        database.atom_cp_reps_parameters,
        "atm_outer",
        "atm_inner",
    )


def lookup_order(name: str) -> tuple[str, tuple[str, ...]]:
    """Exact variant, terminal-conjugation tag, individual patches, then base.

    Only terminal N-conjugation pairs apply inside a longer variant name;
    arbitrary compound patch rows require an exact match.
    """
    base, _, patches = name.partition(":")
    tags = patches.split(":") if patches else []
    terminal_conjugations = (
        ":".join(tags[i : i + 2])
        for i in range(len(tags) - 1)
        if "nterm" in tags[i : i + 2]
        and any(tag.startswith("conj_") for tag in tags[i : i + 2])
    )
    return base, tuple(dict.fromkeys((patches, *terminal_conjugations, *tags, "")))


def _charge_override(block):
    return getattr(block, "elec_partial_charges", None)


def charge_override_settings(block_types):
    """Snapshot mutable per-atom overrides for block and palette cache keys."""
    return tuple(
        (i, tuple(sorted(row.items())))
        for i, block in enumerate(block_types)
        if (row := _charge_override(block)) is not None
    )


def partial_charges_for_block(
    block_type,
    partial_charges: PartialChargeTable,
    *,
    missing: float | None = None,
    overrides: Mapping[str, float] | None = None,
    chem_db=None,
) -> np.ndarray:
    """Return float32 charges in atom order, rejecting non-finite values.

    Missing charges raise by default. A frontend preserving zero-filled missing
    charges must explicitly pass ``missing=0.0``. Explicit overrides take
    precedence over database rows and must contain every physical atom; the
    missing-value fallback never applies to an incomplete override.
    """

    if overrides is None:
        overrides = _charge_override(block_type)

    def charge_map(bt):
        residue, variants = lookup_order(bt.name)
        residue_charges = partial_charges.get(residue, {})

        def lookup(atom):
            name = getattr(atom, "name", atom)
            if overrides is not None:
                if name not in overrides:
                    raise KeyError(f"Elec charge for atom {bt.name},{name} not found")
                return overrides[name]
            charges = residue_charges.get(name, {})
            for variant in variants:
                if variant in charges:
                    return charges[variant]
            if missing is not None:
                return missing
            raise KeyError(f"Elec charge for atom {bt.name},{name} not found")

        return {getattr(atom, "name", atom): lookup(atom) for atom in bt.atoms}

    values = charge_map(block_type)
    if overrides is None and ":metal" in block_type.name:
        from tmol_core.ligand._metal_deprotonation import _metal_bound_charges

        base = block_type.name.partition(":")[0]
        residue_charges = partial_charges.get(base, {})
        combined = _metal_bound_charges(
            block_type, chem_db, residue_charges, charge_map
        )
        if combined is not None:
            values = combined

    with np.errstate(over="ignore"):
        charges = np.fromiter(
            (values[getattr(atom, "name", atom)] for atom in block_type.atoms),
            dtype=np.float32,
            count=len(block_type.atoms),
        )
    invalid = ~np.isfinite(charges)
    if np.any(invalid):
        atoms = ", ".join(
            getattr(block_type.atoms[i], "name", block_type.atoms[i])
            for i in np.flatnonzero(invalid)
        )
        raise ValueError(
            f"Elec charges for {block_type.name} atoms {atoms} are non-finite in float32"
        )
    return charges


def representative_mapping_for_block(block_type, cp_reps: CountPairTable) -> np.ndarray:
    """Return int32 representative indices with identity for unmapped atoms.

    Prefer the most specific row across competing outer atoms. Equal-specificity
    nominations retain the historical last-outer-in-atom-order rule.
    """
    mapping = np.arange(len(block_type.atoms), dtype=np.int32)
    residue, variants = lookup_order(block_type.name)
    residue_reps = cp_reps.get(residue)
    if residue_reps is None:
        return mapping
    atom_to_idx = getattr(block_type, "atom_to_idx", None)
    if atom_to_idx is None:
        atom_to_idx = {
            getattr(atom, "name", atom): i for i, atom in enumerate(block_type.atoms)
        }
    best_rank = {}
    for outer in atom_to_idx:
        candidates = residue_reps.get(outer)
        if candidates is None:
            continue
        for rank, variant in enumerate(variants):
            if variant not in candidates:
                continue
            inner = candidates[variant]
            if inner not in atom_to_idx:
                raise KeyError(f"Invalid elec cp mapping: {residue} {outer}->{inner}")
            if rank <= best_rank.get(inner, len(variants)):
                best_rank[inner] = rank
                mapping[atom_to_idx[inner]] = atom_to_idx[outer]
            break
    return mapping


def elec_global_columns(parameters):
    """Shared dielectric and distance inputs for grid and whole-pose scoring."""
    return (
        parameters.elec_sigmoidal_die_D,
        parameters.elec_sigmoidal_die_D0,
        parameters.elec_sigmoidal_die_S,
        parameters.elec_min_dis,
        parameters.elec_max_dis,
    )


def native_elec_global_parameters(parameters):
    """Pack dielectric and cutoff-spline constants in native field order."""
    D, D0, S, min_dis, max_dis = map(float, elec_global_columns(parameters))

    def eps(dist):
        return D - 0.5 * (D - D0) * (2 + 2 * dist * S + dist * dist * S * S) * math.exp(
            -dist * S
        )

    def deps(dist):
        return 0.5 * (D - D0) * dist * dist * S * S * S * math.exp(-dist * S)

    eps_at_cutoff = eps(max_dis)
    cutoff_offset = 322.0637 / (max_dis * eps_at_cutoff)
    min_score = 322.0637 / (min_dis * eps(min_dis)) - cutoff_offset

    low_end = min_dis + 0.25
    low_eps = eps(low_end)
    low_score = 322.0637 / (low_end * low_eps) - cutoff_offset
    low_deriv = (
        -322.0637
        * (low_eps + low_end * deps(low_end))
        / (low_end * low_end * low_eps * low_eps)
    )

    high_start = max_dis - 1.0
    high_eps = eps(high_start)
    high_score = 322.0637 / (high_start * high_eps) - cutoff_offset
    high_deriv = (
        -322.0637
        * (high_eps + high_start * deps(high_start))
        / (high_start * high_start * high_eps * high_eps)
    )

    return np.asarray(
        [
            D,
            D0,
            S,
            min_dis,
            max_dis,
            cutoff_offset,
            min_score,
            low_score,
            low_deriv,
            high_score,
            high_deriv,
        ],
        dtype=np.float32,
    )[None, :]


@dataclass(frozen=True)
class ElecBlockGeometry:
    representatives: np.ndarray
    inter: np.ndarray
    intra: np.ndarray


def pack_elec_charges(block_types, charges, rosetta_typed, max_n_atoms):
    """Zero-padded charge rows and all-ligand-typed flags in block order."""
    packed = np.zeros((len(block_types), max_n_atoms), dtype=np.float32)
    for i, (block, row) in enumerate(zip(block_types, charges)):
        packed[i, : block.n_atoms] = row
    ligand = np.asarray(
        [
            all(atom.atom_type not in rosetta_typed for atom in block.atoms)
            for block in block_types
        ],
        dtype=np.int32,
    )
    return packed, ligand


_GEOMETRY = WeakIdentityLRU(capacity=4096)
_CHARGES = WeakIdentityLRU(capacity=4096)
_PACKED_GEOMETRY = WeakIdentityLRU(capacity=8)


def _block_geometry(block, representatives, rosetta_typed):
    """Bond-path geometry, shared by databases that differ only in charges."""

    def build():
        inter, intra = electrostatic_distances(block, representatives, rosetta_typed)
        return ElecBlockGeometry(representatives, inter, intra)

    key = (rosetta_typed, representatives.tobytes())
    return _GEOMETRY.get_or_create(block, key, build)


def _packed_geometry(block_types, geometry, max_n_atoms):
    def build():
        shape = (len(block_types), max_n_atoms, max_n_atoms)
        inter, intra = np.zeros(shape, dtype=np.int32), np.zeros(shape, dtype=np.int32)
        for i, (block, g) in enumerate(zip(block_types, geometry)):
            inter[i, : block.n_atoms, : block.n_atoms] = g.inter
            intra[i, : block.n_atoms, : block.n_atoms] = g.intra
        return inter, intra

    return _PACKED_GEOMETRY.get_or_create_many(geometry, (max_n_atoms,), build)


class ElecPreparation(AtomPairPreparation):
    """Partial charges and count-pair representatives for every frontend."""

    operands = (
        "charges",
        "n_conn",
        "conn_atoms",
        "inter_paths",
        "intra_paths",
        "ligand_typed",
        "globals",
    )
    exports = MappingProxyType(
        {
            "charges": "elec_partial_charge",
            "inter_paths": "elec_inter_repr_path_distance",
            "intra_paths": "elec_intra_repr_path_distance",
            "ligand_typed": "elec_all_atoms_ligand_typed",
        }
    )

    def setup_native(self, database):
        super().setup_native(database)
        self.rosetta_typed = frozenset(database.scoring.genbonded.rosetta_typed)

    def reach(self):
        return float(self.database.scoring.elec.global_parameters.elec_max_dis)

    def palette_settings(self, pbt):
        return charge_override_settings(pbt.active_block_types)

    def parameter_sets(self):
        record = self.database.scoring.elec.global_parameters
        return {
            "global_params": {
                name: np.asarray(value, dtype=np.float32)
                for name, value in attr.asdict(record).items()
            }
        }

    def block_charges(self, block):
        """Charges in atom order, from this database's chemistry and charge rows."""
        chemical, elec = self.database.chemical, self.database.scoring.elec

        def build():
            table = partial_charge_table(elec)
            return partial_charges_for_block(block, table, chem_db=chemical)

        settings = charge_override_settings((block,))
        return _CHARGES.get_or_create_many((block, chemical, elec), settings, build)

    def palette_tables(self, pbt):
        types = pbt.active_block_types
        reps = count_pair_table(self.database.scoring.elec)
        geometry = tuple(
            _block_geometry(
                block, representative_mapping_for_block(block, reps), self.rosetta_typed
            )
            for block in types
        )
        charges, ligand = pack_elec_charges(
            types,
            [self.block_charges(block) for block in types],
            self.rosetta_typed,
            pbt.max_n_atoms,
        )
        inter, intra = _packed_geometry(types, geometry, pbt.max_n_atoms)
        return {
            "charges": charges,
            "inter_paths": inter,
            "intra_paths": intra,
            "ligand_typed": ligand,
        }

    def parameter_tables(self, sets, palette, xp):
        # Spline constants come from the double-precision database record.
        record = self.database.scoring.elec.global_parameters
        return {"globals": xp.asarray(native_elec_global_parameters(record))}
