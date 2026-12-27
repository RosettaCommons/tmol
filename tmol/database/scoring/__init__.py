"""Typed schemas and loaders for TMol scoring parameters."""

import os
import attr

from tmol_core.database.cartbonded import CartBondedDatabase  # noqa: F401
from tmol_core.database.disulfide import DisulfideDatabase  # noqa: F401
from ._dunbrack_libraries import DunbrackRotamerLibrary  # noqa: F401
from tmol_core.database.elec import ElecDatabase  # noqa: F401
from tmol_core.database.genbonded import GenBondedDatabase  # noqa: F401
from tmol_core.database.hbond import HBondDatabase  # noqa: F401
from tmol_core.database.ljlk import LJLKDatabase  # noqa: F401
from tmol_core.database.metal_coordination import (
    MetalCoordinationDatabase,
)  # noqa: F401
from tmol_core.database.na_torsion import NaTorsionDatabase  # noqa: F401
from ._omega_bbdep import OmegaBBDepDatabase  # noqa: F401
from ._rama import RamaDatabase  # noqa: F401
from tmol_core.database.ref import RefDatabase  # noqa: F401
from tmol_core.database.scoring import load_scoring_parameters

__all__ = [
    "CartBondedDatabase",
    "DisulfideDatabase",
    "DunbrackRotamerLibrary",
    "ElecDatabase",
    "GenBondedDatabase",
    "HBondDatabase",
    "LJLKDatabase",
    "MetalCoordinationDatabase",
    "NaTorsionDatabase",
    "OmegaBBDepDatabase",
    "RamaDatabase",
    "RefDatabase",
    "ScoringDatabase",
]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class ScoringDatabase:
    """Immutable parameters for all standard TMol energy terms."""

    cartbonded: CartBondedDatabase
    genbonded: GenBondedDatabase
    disulfide: DisulfideDatabase
    metal_coordination: MetalCoordinationDatabase
    na_torsion: NaTorsionDatabase
    dun: DunbrackRotamerLibrary
    elec: ElecDatabase
    hbond: HBondDatabase
    ljlk: LJLKDatabase
    omega_bbdep: OmegaBBDepDatabase
    rama: RamaDatabase
    ref: RefDatabase

    @classmethod
    def from_file(cls, path: str | os.PathLike[str] | None = None) -> "ScoringDatabase":
        """Load the bundled scoring parameters or a custom scoring directory."""
        if path is None:
            path = os.path.join(os.path.dirname(__file__), "..", "default", "scoring")

        return cls(
            **load_scoring_parameters(
                path,
                dun_loader=lambda root: DunbrackRotamerLibrary.from_file(
                    os.path.join(root, "dunbrack.bin"),
                    lookup=os.path.join(root, "dunbrack.yaml"),
                ),
                rama_loader=lambda root: RamaDatabase.from_file(
                    os.path.join(root, "rama.zip")
                ),
                omega_loader=lambda root: OmegaBBDepDatabase.from_file(
                    os.path.join(root, "omega_bbdep.zip")
                ),
            )
        )
