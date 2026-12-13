"""JAX port of ``tmol.chemical``.

Re-exports the major classes and helpers used by downstream code.
"""

from __future__ import annotations

from tmol_core.chemical.all_bonds import (
    _bonds_and_bond_ranges as bonds_and_bond_ranges,
)
from tmol_core.chemical.constants import (
    MAX_PATHS_FROM_CONNECTION,
    MAX_SIG_BOND_SEPARATION,
)
from tmol_core.chemical.ideal_coords import (
    _build_coords_from_icoors as build_coords_from_icoors,
    _build_ideal_coords as build_ideal_coords,
)
from tmol_core.chemical.restypes import _THREE_LETTER_CODE
from tmol_jax.chemical.restypes import (
    AtomIndex,
    BondCount,
    ConnectionIndex,
    IcoorIndex,
    RefinedResidueType,
    ResName3,
    ResidueTypeSet,
    UnresolvedAtomID,
    uaid_t,
)
from tmol_jax.chemical.patched_chemdb import (
    PatchedChemicalDatabase,
    default_patched_chemdb,
)

one2three = dict(sorted(_THREE_LETTER_CODE.items()))
three2one = {v: k for k, v in one2three.items()}
canonical_aa_3letter = tuple(one2three.values())
canonical_aa_1letter = tuple(one2three)

__all__ = [
    # constants
    "MAX_SIG_BOND_SEPARATION",
    "MAX_PATHS_FROM_CONNECTION",
    "one2three",
    "three2one",
    "canonical_aa_1letter",
    "canonical_aa_3letter",
    # ideal_coords
    "build_coords_from_icoors",
    "build_ideal_coords",
    # all_bonds
    "bonds_and_bond_ranges",
    # restypes
    "AtomIndex",
    "BondCount",
    "ConnectionIndex",
    "IcoorIndex",
    "ResName3",
    "UnresolvedAtomID",
    "uaid_t",
    "RefinedResidueType",
    "ResidueTypeSet",
    # patched_chemdb
    "PatchedChemicalDatabase",
    "default_patched_chemdb",
]
