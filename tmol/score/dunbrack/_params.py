from types import SimpleNamespace

import attr

import numpy
import pandas
import torch

from tmol.types._array import NDArray
from tmol.types._torch import Tensor
from tmol.types._attrs import ValidateAttrs, ConvertAttrs
from tmol.types._functional import _validate_args
from tmol.numeric._bspline import BSplineInterpolation
from tmol.utility import resolve_device
from tmol.utility.weak_identity_cache import WeakIdentityLRU

from tmol.database.scoring import DunbrackRotamerLibrary

from tmol_core.scoring.dunbrack import (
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
            tensor = torch.from_numpy(value)
            # NumPy gives empty arrays zero strides; native typed views require
            # the usual positive consumed-dimension strides even with no rows.
            memo[id(value)] = (
                tensor.to(device)
                if value.size
                else torch.empty(value.shape, dtype=tensor.dtype, device=device)
            )
        return memo[id(value)]
    if isinstance(value, tuple):
        return tuple(_device_arrays(v, device, memo) for v in value)
    return value


def _table_dataframe(mapping):
    return pandas.DataFrame(
        {"dun_table_name": numpy.asarray(list(mapping.values()), dtype=numpy.int64)},
        index=pandas.Index(mapping, name="residue_name"),
    )


@attr.s(auto_attribs=True, slots=True, frozen=True)
class ScoringDunbrackDatabaseView(ConvertAttrs):
    """The tables for the dunbrack database needed for scoring
    stored on the device
    """

    rotameric_neglnprob_tables: Tensor[torch.float][:, :, :]
    rotprob_table_sizes: Tensor[torch.long][:, 2]
    rotprob_table_strides: Tensor[torch.long][:, 2]
    rotameric_mean_tables: Tensor[torch.float][:, :, :]
    rotameric_sdev_tables: Tensor[torch.float][:, :, :]
    rotmean_table_sizes: Tensor[torch.long][:, 2]
    rotmean_table_strides: Tensor[torch.long][:, 2]

    rotameric_bb_start: Tensor[torch.float][:, :]
    rotameric_bb_step: Tensor[torch.float][:, :]
    rotameric_bb_periodicity: Tensor[torch.float][:, :]

    rotameric_rotind2tableind: Tensor[torch.int32][:]
    semirotameric_rotind2tableind: Tensor[torch.int32][:]

    semirotameric_tables: Tensor[torch.float][:, :, :, :]
    semirot_table_sizes: Tensor[torch.long][:, 3]
    semirot_table_strides: Tensor[torch.long][:, 3]
    semirot_start: Tensor[torch.float][:, :]
    semirot_step: Tensor[torch.float][:, :]
    semirot_periodicity: Tensor[torch.float][:, :]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class ScoringDunbrackDatabaseAux(ConvertAttrs):
    rotameric_prob_tableset_offsets: Tensor[torch.int32][:]
    rotameric_meansdev_tableset_offsets: Tensor[torch.int32][:]
    nchi_for_table_set: Tensor[torch.int32][:]
    rotameric_chi_ri2ti_offsets: Tensor[torch.int32][:]
    semirotameric_tableset_offsets: Tensor[torch.int32][:]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class SamplingDunbrackDatabaseView(ConvertAttrs):
    """The tables that are needed in order to sample
    side-chain conformations.
    """

    rotameric_prob_tables: Tensor[torch.float][:, :, :]
    rotprob_table_sizes: Tensor[torch.long][:, 2]
    rotprob_table_strides: Tensor[torch.long][:, 2]
    rotameric_mean_tables: Tensor[torch.float][:, :, :]
    rotameric_sdev_tables: Tensor[torch.float][:, :, :]
    rotmean_table_sizes: Tensor[torch.long][:, 2]
    rotmean_table_strides: Tensor[torch.long][:, 2]
    rotameric_meansdev_tableset_offsets: Tensor[torch.int32][:]

    n_rotamers_for_tableset: Tensor[torch.long][:]
    n_rotamers_for_tableset_offsets: Tensor[torch.int32][:]
    sorted_rotamer_2_rotamer: Tensor[torch.long][:, :, :]

    rotameric_bb_start: Tensor[torch.float][:, :]
    rotameric_bb_step: Tensor[torch.float][:, :]
    rotameric_bb_periodicity: Tensor[torch.float][:, :]
    rotameric_bb_source_start: Tensor[torch.float][:, :]
    rotameric_bb_is_mirrored: Tensor[torch.bool][:]

    rotameric_rotind2tableind: Tensor[torch.int32][:]
    semirotameric_rotind2tableind: Tensor[torch.int32][:]
    all_chi_rotind2tableind: Tensor[torch.int32][:]
    all_chi_rotind2tableind_offsets: Tensor[torch.int32][:]

    semirotameric_tables: Tensor[torch.float][:, :, :, :]
    semirot_table_sizes: Tensor[torch.long][:, 3]
    semirot_table_strides: Tensor[torch.long][:, 3]
    semirot_start: Tensor[torch.float][:, :]
    semirot_step: Tensor[torch.float][:, :]
    semirot_periodicity: Tensor[torch.float][:, :]

    nchi_for_table_set: Tensor[torch.int32][:]
    rotwells: Tensor[torch.int32][:, :]


@attr.s(frozen=True, slots=True, auto_attribs=True)
class DunbrackParamResolver(ValidateAttrs):
    # Each default resolver owns about 67 MB of derived tables. Keep a small
    # working set, and release an entry when its immutable source expires.
    _from_dun_db_cache = WeakIdentityLRU(capacity=4)

    # These live on the device
    scoring_db: ScoringDunbrackDatabaseView
    scoring_db_aux: ScoringDunbrackDatabaseAux

    # This will live on the CPU
    all_table_indices: pandas.DataFrame
    rotameric_table_indices: pandas.DataFrame
    semirotameric_table_indices: pandas.DataFrame

    device: torch.device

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
        s = self.scoring_db
        a = self.scoring_db_aux
        view = SamplingDunbrackDatabaseView(
            rotameric_prob_tables=dev_extra["rotameric_prob_tables"],
            rotprob_table_sizes=s.rotprob_table_sizes,
            rotprob_table_strides=s.rotprob_table_strides,
            rotameric_mean_tables=s.rotameric_mean_tables,
            rotameric_sdev_tables=s.rotameric_sdev_tables,
            rotmean_table_sizes=s.rotmean_table_sizes,
            rotmean_table_strides=s.rotmean_table_strides,
            rotameric_meansdev_tableset_offsets=a.rotameric_meansdev_tableset_offsets,
            n_rotamers_for_tableset=dev_extra["n_rotamers_for_tableset"],
            n_rotamers_for_tableset_offsets=a.rotameric_prob_tableset_offsets,
            sorted_rotamer_2_rotamer=dev_extra["sorted_rotamer_2_rotamer"],
            rotameric_bb_start=s.rotameric_bb_start,
            rotameric_bb_step=s.rotameric_bb_step,
            rotameric_bb_periodicity=s.rotameric_bb_periodicity,
            rotameric_bb_source_start=dev_extra["rotameric_bb_source_start"],
            rotameric_bb_is_mirrored=dev_extra["rotameric_bb_is_mirrored"],
            rotameric_rotind2tableind=s.rotameric_rotind2tableind,
            semirotameric_rotind2tableind=s.semirotameric_rotind2tableind,
            all_chi_rotind2tableind=dev_extra["all_chi_rotind2tableind"],
            all_chi_rotind2tableind_offsets=dev_extra[
                "all_chi_rotind2tableind_offsets"
            ],
            semirotameric_tables=s.semirotameric_tables,
            semirot_table_sizes=s.semirot_table_sizes,
            semirot_table_strides=s.semirot_table_strides,
            semirot_start=s.semirot_start,
            semirot_step=s.semirot_step,
            semirot_periodicity=s.semirot_periodicity,
            nchi_for_table_set=a.nchi_for_table_set,
            rotwells=dev_extra["rotwells"],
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

        def record(record_type, arrays):
            return record_type(
                **{
                    name: _device_arrays(value, device, memo)
                    for name, value in arrays.items()
                }
            )

        scoring_aux = dict(prepared.scoring_db_aux)
        scoring_aux["nchi_for_table_set"] = cls._create_nchi_for_table_set(
            (*host_db.rotameric_libraries, *host_db.semi_rotameric_libraries), device
        )
        resolver = cls(
            scoring_db=record(ScoringDunbrackDatabaseView, prepared.scoring_db),
            scoring_db_aux=record(ScoringDunbrackDatabaseAux, scoring_aux),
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
    def _create_nchi_for_table_set(cls, all_rotlibs, device):
        return _device_arrays(
            _DunbrackBuilder(_fit_coefficients)._create_nchi_for_table_set(
                _host_record(all_rotlibs)
            ),
            device,
        )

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

    # TO DO: DECIDE IF THIS IS PART OF THE API OF THIS CLASS
    # SURE SEEMS LIKE IT IS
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
