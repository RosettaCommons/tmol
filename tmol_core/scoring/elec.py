"""Canonical electrostatic charge and count-pair lookup on host chemistry.

Tables belong to their parameter-database owner. Each lookup returns a fresh
NumPy array; frontends own device materialization and topology-aware caching.
"""

import math

from collections.abc import Mapping
from dataclasses import dataclass, replace

from tmol_core.chemical.constants import CONJUGATION_PREFIX
from tmol_core.weak_identity_cache import WeakIdentityLRU
from .count_pair import electrostatic_distances
from typing import TypeAlias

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
        and any(tag.startswith(CONJUGATION_PREFIX) for tag in tags[i : i + 2])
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


@dataclass(frozen=True)
class ElecBlockParameters:
    charges: np.ndarray
    geometry: ElecBlockGeometry
    rosetta_typed: frozenset


@dataclass(frozen=True)
class PackedElecParameters:
    charges: np.ndarray
    inter: np.ndarray | None
    intra: np.ndarray | None
    all_ligand_typed: np.ndarray | None
    global_parameters: np.ndarray | None = None


def prepare_elec_block(
    block_type,
    charges,
    representatives,
    rosetta_typed,
    *,
    overrides=None,
    chem_db=None,
    previous=None,
):
    """Combine validated charge rows with chemistry and parameter-owned geometry.

    A previous geometry may be reused only when both representative indices and
    the generic/canonical atom-type convention match. Charges are always fresh.
    """
    charges = partial_charges_for_block(
        block_type, charges, overrides=overrides, chem_db=chem_db
    )
    representatives = representative_mapping_for_block(block_type, representatives)
    rosetta_typed = frozenset(rosetta_typed)
    if (
        previous is not None
        and previous.rosetta_typed == rosetta_typed
        and np.array_equal(representatives, previous.geometry.representatives)
    ):
        geometry = previous.geometry
    else:
        inter, intra = electrostatic_distances(
            block_type, representatives, rosetta_typed
        )
        geometry = ElecBlockGeometry(representatives, inter, intra)
    return ElecBlockParameters(charges, geometry, rosetta_typed)


def pack_elec_parameters(
    block_types,
    block_parameters,
    max_n_atoms,
    *,
    include_geometry=True,
    include_ligand_flags=True,
):
    """Pack native electrostatic rows with the canonical zero-padding convention.

    Adapters retaining unchanged device geometry or flags may omit those host
    allocations. All physical atom axes and ligand flags are prepared here.
    """
    if len(block_parameters) != len(block_types):
        raise ValueError("electrostatic parameter rows must match block types")
    n_types = len(block_types)
    charges = np.zeros((n_types, max_n_atoms), dtype=np.float32)
    shape = (n_types, max_n_atoms, max_n_atoms)
    inter = np.zeros(shape, dtype=np.int32) if include_geometry else None
    intra = np.zeros(shape, dtype=np.int32) if include_geometry else None
    for i, (block, params) in enumerate(zip(block_types, block_parameters)):
        charges[i, : block.n_atoms] = params.charges
        if include_geometry:
            inter[i, : block.n_atoms, : block.n_atoms] = params.geometry.inter
            intra[i, : block.n_atoms, : block.n_atoms] = params.geometry.intra
    ligand = (
        np.asarray(
            [
                all(atom.atom_type not in params.rosetta_typed for atom in block.atoms)
                for block, params in zip(block_types, block_parameters)
            ],
            dtype=np.int32,
        )
        if include_ligand_flags
        else None
    )
    return PackedElecParameters(charges, inter, intra, ligand)


def prepare_electrostatic_parameters(
    block_types,
    max_n_atoms,
    database,
    rosetta_typed,
    *,
    charge_overrides=None,
    chem_db=None,
):
    """Resolve complete native electrostatic tables from one parameter database.

    ``charge_overrides`` optionally supplies one atom-name mapping or None per
    block type. Missing rows, invalid representatives, compound variants and
    non-finite overrides use the same lookup and validation as individual blocks.
    """
    if charge_overrides is None:
        charge_overrides = (None,) * len(block_types)
    if len(charge_overrides) != len(block_types):
        raise ValueError("charge overrides must match block types")
    charges = partial_charge_table(database)
    representatives = count_pair_table(database)
    rosetta_typed = frozenset(rosetta_typed)
    blocks = [
        prepare_elec_block(
            block,
            charges,
            representatives,
            rosetta_typed,
            overrides=override,
            chem_db=chem_db,
        )
        for block, override in zip(block_types, charge_overrides)
    ]
    return replace(
        pack_elec_parameters(block_types, blocks, max_n_atoms),
        global_parameters=native_elec_global_parameters(database.global_parameters),
    )
