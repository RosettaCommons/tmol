from tmol_core.scoring.torsion_ownership import _omega_connection  # noqa: F401
import attr

import numpy
import torch

from tmol.utility import resolve_device
from tmol.utility.weak_identity_cache import WeakIdentityLRU

from tmol.types._torch import Tensor
from tmol.types._attrs import ValidateAttrs, ConvertAttrs
from tmol.types._functional import _validate_args
from tmol.numeric._bspline import BSplineInterpolation
from tmol_core.scoring.backbone_torsion import (
    BackboneTorsionPreparation,
    prepare_backbone_tables,
)

from tmol.database.scoring import (
    RamaDatabase,
    OmegaBBDepDatabase,
)


# the rama database packed into a single tensor
@attr.s(auto_attribs=True, slots=True, frozen=True)
class PackedRamaDatabase(ConvertAttrs):
    tables: Tensor[torch.float][:, :, :]
    bbsteps: Tensor[torch.float][:, :]
    bbstarts: Tensor[torch.float][:, :]


# the omega bb-dep database packed into a single tensor
@attr.s(auto_attribs=True, slots=True, frozen=True)
class PackedOmegaDatabase(ConvertAttrs):
    tables: Tensor[torch.float][:, 2, :, :]
    bbsteps: Tensor[torch.float][:, :]
    bbstarts: Tensor[torch.float][:, :]


@attr.s(frozen=True, slots=True, auto_attribs=True)
class BackboneTorsionParamResolver(ValidateAttrs):
    _from_rama_db_cache = WeakIdentityLRU()

    # rama tables (spline coeffs)
    rama_params: PackedRamaDatabase
    omega_params: PackedOmegaDatabase

    # tables before the mirrored copies; table i has its mirror at i + n
    n_rama_tables: int
    n_omega_tables: int

    device: torch.device
    host_preparation: object = None

    @classmethod
    @_validate_args
    def from_database(
        cls,
        rama_database: RamaDatabase,
        bbdep_omega_database: OmegaBBDepDatabase,
        device: torch.device,
    ):
        device = resolve_device(device)
        return cls._from_rama_db_cache.get_or_create_many(
            (rama_database, bbdep_omega_database),
            device,
            lambda: cls._from_database(rama_database, bbdep_omega_database, device),
        )

    @classmethod
    def _from_database(cls, rama_database, bbdep_omega_database, device):
        rama_rows = rama_database.rama_tables
        omega_rows = bbdep_omega_database.bbdep_omega_tables
        host = BackboneTorsionPreparation.from_database(
            rama_database, bbdep_omega_database
        )

        def fit(raw):
            tensor = torch.from_numpy(numpy.ascontiguousarray(raw))
            return BSplineInterpolation._coefficients_from_coordinates(tensor).numpy()

        rama, omega = prepare_backbone_tables(rama_rows, omega_rows, fit)

        def on_device(data, cls):
            return cls(
                **{
                    f.name: torch.from_numpy(getattr(data, f.name)).to(device)
                    for f in attr.fields(type(data))
                }
            )

        return cls(
            rama_params=on_device(rama, PackedRamaDatabase),
            omega_params=on_device(omega, PackedOmegaDatabase),
            n_rama_tables=host.n_rama_tables,
            n_omega_tables=host.n_omega_tables,
            device=device,
            host_preparation=host,
        )
