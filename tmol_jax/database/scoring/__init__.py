"""Shared scoring parameters with JAX-compatible table archive readers."""

from __future__ import annotations

import os
from typing import Optional

import attr
from tmol_core.database.numpy_libraries import NumPyScoringDatabase

from tmol_core.database.metal_coordination import MetalCoordinationDatabase
from tmol_core.database.na_torsion import NaTorsionDatabase

from tmol_core.database.cartbonded import CartBondedDatabase
from tmol_core.database.disulfide import DisulfideDatabase
from tmol_core.database.genbonded import GenBondedDatabase
from tmol_core.database.hbond import HBondDatabase
from tmol_core.database.numpy_libraries import (
    DunbrackRotamerLibrary,
    OmegaBBDepDatabase,
    RamaDatabase,
)
from tmol_core.database.elec import ElecDatabase
from tmol_core.database.ljlk import LJLKDatabase
from tmol_core.database.ref import RefDatabase


@attr.s(auto_attribs=True, slots=True, frozen=True)
class ScoringDatabase(NumPyScoringDatabase):
    """Shared NumPy scoring parameters with a JAX-specific path override."""

    @classmethod
    def from_file(cls, path: Optional[str] = None) -> "ScoringDatabase":
        if path is None and "TMOL_JAX_DATABASE" in os.environ:
            path = os.path.join(os.environ["TMOL_JAX_DATABASE"], "scoring")
        return super().from_file(path)


__all__ = [
    "ScoringDatabase",
    "CartBondedDatabase",
    "GenBondedDatabase",
    "DisulfideDatabase",
    "DunbrackRotamerLibrary",
    "ElecDatabase",
    "HBondDatabase",
    "LJLKDatabase",
    "MetalCoordinationDatabase",
    "NaTorsionDatabase",
    "OmegaBBDepDatabase",
    "RamaDatabase",
    "RefDatabase",
]
