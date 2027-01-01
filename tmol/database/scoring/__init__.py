"""Typed schemas and loaders for TMol scoring parameters."""

import os
import attr
import numpy as np
import torch

from tmol_core.database import numpy_libraries as _numpy
from . import _dunbrack_libraries, _omega_bbdep, _rama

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


_TORCH_RECORD = {
    _numpy.RamaTables: _rama.RamaTables,
    _numpy.RamaDatabase: RamaDatabase,
    _numpy.OmegaBBDepTables: _omega_bbdep.OmegaBBDepTables,
    _numpy.OmegaBBDepDatabase: OmegaBBDepDatabase,
    _numpy.RotamericDataForAA: _dunbrack_libraries.RotamericDataForAA,
    _numpy.RotamericAADunbrackLibrary: _dunbrack_libraries.RotamericAADunbrackLibrary,
    _numpy.SemiRotamericAADunbrackLibrary: (
        _dunbrack_libraries.SemiRotamericAADunbrackLibrary
    ),
    _numpy.DunbrackRotamerLibrary: DunbrackRotamerLibrary,
}


def _torch_record(value):
    if isinstance(value, np.ndarray):
        # A tensor can be mutated. Never expose a writable alias to core tables.
        return torch.from_numpy(value.copy())
    if isinstance(value, tuple):
        return tuple(_torch_record(item) for item in value)
    if record := _TORCH_RECORD.get(type(value)):
        return record(
            **{
                field.name: _torch_record(getattr(value, field.name))
                for field in attr.fields(type(value))
            }
        )
    return value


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
        if path is None or os.path.isfile(os.path.join(path, "dunbrack.npz")):
            host = _numpy.NumPyScoringDatabase.from_file(path)
            parameters = attr.asdict(host, recurse=False)
            parameters["dun"] = parameters.pop("dunbrack")
            for key in ("rama", "omega_bbdep", "dun"):
                parameters[key] = _torch_record(parameters[key])
            return cls(**parameters)

        # Explicit historical parameter directories still use Torch archives.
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
