from typing import Union

import attr
import numpy
import pandas
import torch

from tmol.database.scoring import HBondDatabase
from tmol.score.common._scoring_module import _reusable_setup
from tmol.types._attrs import ConvertAttrs, ValidateAttrs
from tmol.types._functional import _validate_args
from tmol.types._tensor import TensorGroup
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol.utility._device import _dev_tensor
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.chemical import ChemicalDatabase
from tmol_core.chemical.patching import PatchedChemicalDatabase
from tmol_core.scoring.hbond import hbond_pair_parameters, native_hbond_parameters

from .._chemical_database import AcceptorHybridization  # noqa: F401


@attr.s(auto_attribs=True, slots=True, frozen=True)
class HBondPolyParams(TensorGroup, ConvertAttrs):
    range: Tensor[torch.double][..., 2]
    bound: Tensor[torch.double][..., 2]
    coeffs: Tensor[torch.double][..., 11]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class HBondPairParams(TensorGroup, ValidateAttrs):
    donor_weight: Tensor[torch.float32][...]
    acceptor_weight: Tensor[torch.float32][...]
    acceptor_hybridization: Tensor[torch.int32][...]
    AHdist: HBondPolyParams
    cosBAH: HBondPolyParams
    cosAHD: HBondPolyParams

    @classmethod
    def full(cls, shape, fill_value):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        return cls(
            donor_weight=torch.full(shape, fill_value, dtype=torch.float),
            acceptor_weight=torch.full(shape, fill_value, dtype=torch.float),
            acceptor_hybridization=torch.full(
                shape, numpy.nan_to_num(fill_value), dtype=torch.int32
            ),
            AHdist=HBondPolyParams.full(shape, fill_value),
            cosBAH=HBondPolyParams.full(shape, fill_value),
            cosAHD=HBondPolyParams.full(shape, fill_value),
        )


class _HBondResolver(ValidateAttrs):
    """Cache each representation separately by both databases and device."""

    @classmethod
    @_validate_args
    @_reusable_setup
    def from_database(
        cls,
        chemical_database: Union[ChemicalDatabase, PatchedChemicalDatabase],
        hbond_database: HBondDatabase,
        device: torch.device,
    ):
        device = resolve_device(device)
        return cls._from_db_cache.get_or_create_many(
            (chemical_database, hbond_database),
            device,
            lambda: cls._from_database(chemical_database, hbond_database, device),
        )


@attr.s(auto_attribs=True, frozen=True, slots=True)
class HBondParamResolver(_HBondResolver):
    _from_db_cache = WeakIdentityLRU()

    donor_type_index: pandas.Index = attr.ib()
    acceptor_type_index: pandas.Index = attr.ib()
    pair_params: HBondPairParams = attr.ib()
    device: torch.device = attr.ib()

    @classmethod
    def _from_database(cls, chemical_database, hbond_database, device):
        host = hbond_pair_parameters(chemical_database, hbond_database)
        poly_device = torch.device("cpu") if device.type == "mps" else device
        return cls(
            donor_type_index=pandas.Index(host.donor_names),
            acceptor_type_index=pandas.Index(host.acceptor_names),
            pair_params=HBondPairParams(
                donor_weight=torch.tensor(host.donor_weight, device=device),
                acceptor_weight=torch.tensor(host.acceptor_weight, device=device),
                acceptor_hybridization=torch.tensor(
                    host.acceptor_hybridization, device=device
                ),
                **{
                    kind: HBondPolyParams(
                        range=torch.tensor(v[..., :2], device=poly_device),
                        bound=torch.tensor(v[..., 2:4], device=poly_device),
                        coeffs=torch.tensor(v[..., 4:], device=poly_device),
                    )
                    for kind, v in host.polynomials.items()
                },
            ),
            device=device,
        )


def _metal_polynomials(packed):
    """Keep double precision coefficients as hi + lo float32 pairs on Metal."""
    hi = packed.float()
    lo = (packed - hi.double()).float()
    return torch.stack((hi, lo), dim=-1).flatten(-2)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class CompactedHBondDatabase(_HBondResolver):
    """Store the hbond evaluation parameters in a compact form."""

    _from_db_cache = WeakIdentityLRU()

    global_param_table: Tensor[torch.float32][:, :]
    pair_param_table: Tensor[torch.float32][:, :, :]
    # float64 on CPU/CUDA; unevaluated hi + lo float32 pairs on Metal.
    pair_poly_table: torch.Tensor

    @classmethod
    def _from_database(cls, chemical_database, hbond_database, device):
        host = native_hbond_parameters(chemical_database, hbond_database)
        if device.type == "mps":
            host["pair_poly_table"] = _metal_polynomials(
                torch.from_numpy(host["pair_poly_table"])
            ).numpy()
        return cls(
            **{
                name: torch.nn.Parameter(
                    _dev_tensor(value, device), requires_grad=False
                )
                for name, value in host.items()
            }
        )
