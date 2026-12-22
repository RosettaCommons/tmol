from types import SimpleNamespace

import attr

import numpy
import pandas
import torch

from tmol.types._array import NDArray
from tmol.types._torch import Tensor
from tmol.types._attrs import ValidateAttrs
from tmol.utility._device import _dev_tensor
from tmol.types._functional import _validate_args
from tmol.numeric._bspline import BSplineInterpolation
from tmol.utility import resolve_device
from tmol.utility.weak_identity_cache import WeakIdentityLRU

from tmol.database.scoring import DunbrackRotamerLibrary

from tmol_core.scoring.dunbrack import (
    DUNBRACK_SAMPLING_TABLE_ARGUMENTS,
    dunbrack_sampling_tables,
    prepare_dunbrack_sampling_extra,
    prepare_dunbrack_tables,
    _DunbrackBuilder,
)


def _host_record(value):
    if isinstance(value, torch.Tensor):
        return value.numpy(force=True)
    if attr.has(type(value)):
        return SimpleNamespace(
            **{
                f.name: _host_record(getattr(value, f.name))
                for f in attr.fields(type(value))
            }
        )
    if isinstance(value, (list, tuple)):
        return type(value)(_host_record(v) for v in value)
    return value


def _fit_coefficients(tables):
    return [
        t.numpy()
        for t in BSplineInterpolation._coefficients_from_coordinate_tables(
            [torch.from_numpy(t) for t in tables]
        )
    ]


def _device_arrays(value, device, memo=None):
    if memo is None:
        memo = {}
    if isinstance(value, numpy.ndarray):
        if id(value) not in memo:
            memo[id(value)] = _dev_tensor(value, device)
        return memo[id(value)]
    if isinstance(value, tuple):
        return tuple(_device_arrays(v, device, memo) for v in value)
    return value


def _table_dataframe(mapping):
    return pandas.DataFrame(
        {"dun_table_name": numpy.asarray(list(mapping.values()), dtype=numpy.int64)},
        index=pandas.Index(mapping, name="residue_name"),
    )


# Keep the sampler's named fields in the same order as the native arguments.
SamplingDunbrackDatabaseView = attr.make_class(
    "SamplingDunbrackDatabaseView",
    DUNBRACK_SAMPLING_TABLE_ARGUMENTS,
    slots=True,
    frozen=True,
)


@attr.s(frozen=True, slots=True, auto_attribs=True)
class DunbrackParamResolver(ValidateAttrs):
    # Each default resolver owns about 67 MB of derived tables. Keep a small
    # working set, and release an entry when its immutable source expires.
    _from_dun_db_cache = WeakIdentityLRU(capacity=4)

    # Retain the ordered field mappings built by tmol_core for both frontends.
    scoring_db: dict
    scoring_db_aux: dict

    # This will live on the CPU
    all_table_indices: pandas.DataFrame
    rotameric_table_indices: pandas.DataFrame
    semirotameric_table_indices: pandas.DataFrame

    device: torch.device

    block_parameters: tuple = attr.ib(repr=False, kw_only=True)
    _sampling_db_cache: object = attr.ib(
        default=None, alias="sampling_db", repr=False, kw_only=True
    )
    _sampling_source: object = attr.ib(default=None, repr=False, kw_only=True)

    @property
    def sampling_db(self) -> SamplingDunbrackDatabaseView:
        cached = self._sampling_db_cache
        if cached is not None:
            return cached
        extra = prepare_dunbrack_sampling_extra(
            self._sampling_source, _fit_coefficients
        )
        memo = {}
        dev_extra = {
            name: _device_arrays(value, self.device, memo)
            for name, value in extra.items()
        }
        view = SamplingDunbrackDatabaseView(
            **dunbrack_sampling_tables(
                self.scoring_db,
                self.scoring_db_aux,
                dev_extra,
            )
        )
        object.__setattr__(self, "_sampling_db_cache", view)
        object.__setattr__(self, "_sampling_source", None)
        return view

    @classmethod
    @_validate_args
    def from_database(cls, dun_database: DunbrackRotamerLibrary, device: torch.device):
        device = resolve_device(device)
        return cls._from_dun_db_cache.get_or_create(
            dun_database,
            (cls, device),
            lambda: cls._from_database(dun_database, device),
        )

    @classmethod
    def _from_database(cls, dun_database, device):
        host_db = _host_record(dun_database)
        prepared = prepare_dunbrack_tables(
            host_db, _fit_coefficients, include_sampling=False
        )
        memo = {}

        def record(arrays):
            return {k: _device_arrays(v, device, memo) for k, v in arrays.items()}

        resolver = cls(
            block_parameters=prepared.block_parameters,
            scoring_db=record(prepared.scoring_db),
            scoring_db_aux=record(prepared.scoring_db_aux),
            all_table_indices=_table_dataframe(prepared.all_table_indices),
            rotameric_table_indices=_table_dataframe(prepared.rotameric_table_indices),
            semirotameric_table_indices=_table_dataframe(
                prepared.semirotameric_table_indices
            ),
            device=device,
        )
        object.__setattr__(resolver, "_sampling_source", host_db)
        return resolver

    @classmethod
    def _calculate_rot_mean_coeffs(cls, all_rotlibs, device):
        return _device_arrays(
            _DunbrackBuilder(_fit_coefficients)._calculate_rot_mean_coeffs(
                _host_record(all_rotlibs)
            ),
            device,
        )

    @classmethod
    def _create_rotind2tableinds(cls, dun_database, device):
        return _device_arrays(
            _DunbrackBuilder(_fit_coefficients)._create_rotind2tableinds(
                _host_record(dun_database)
            ),
            device,
        )

    def _indices_from_names(
        self,
        dataframe: pandas.DataFrame,
        names: NDArray[object][:, :],
        device: torch.device,
    ) -> Tensor[torch.int64][:, :]:
        names_flat = names.ravel()
        inds = dataframe.index.get_indexer(names_flat)
        inds[inds != -1] = dataframe.iloc[inds[inds != -1]]["dun_table_name"].values
        inds = inds.reshape(names.shape)
        return torch.tensor(inds, dtype=torch.int64, device=device)
