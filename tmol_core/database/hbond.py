from functools import cached_property
from os import PathLike
from typing import Any, Tuple

import attr
import cattr
from tmol_core._yaml import _load_yaml


@attr.s(auto_attribs=True, frozen=True, slots=True)
class GlobalParams:
    hb_sp2_range_span: float
    hb_sp2_BAH180_rise: float
    hb_sp2_outer_width: float
    hb_sp3_softmax_fade: float
    threshold_distance: float


@attr.s(auto_attribs=True, frozen=True, slots=True)
class DonorAtomType:
    d: str
    donor_type: str


@attr.s(auto_attribs=True, frozen=True, slots=True)
class AcceptorAtomType:
    a: str
    acceptor_type: str


@attr.s(auto_attribs=True, frozen=True, slots=True)
class DonorTypeParam:
    name: str
    weight: float


@attr.s(auto_attribs=True, frozen=True, slots=True)
class AcceptorTypeParam:
    name: str
    weight: float


@attr.s(auto_attribs=True, slots=True, frozen=True)
class PolynomialParameters:
    name: str
    dimension: str
    xmin: float
    xmax: float
    min_val: float
    max_val: float
    degree: int
    # Polynomial coefficients
    # The polynomial value is sum_{N=0..10} c_N * X^N. Default to 0
    c_0: float = 0.0
    c_1: float = 0.0
    c_2: float = 0.0
    c_3: float = 0.0
    c_4: float = 0.0
    c_5: float = 0.0
    c_6: float = 0.0
    c_7: float = 0.0
    c_8: float = 0.0
    c_9: float = 0.0
    c_10: float = 0.0


@attr.s(auto_attribs=True, slots=True, frozen=True)
class PairParameters:
    donor_type: str
    acceptor_type: str
    AHdist: str
    cosBAH: str
    cosAHD: str


@attr.s(auto_attribs=True, frozen=True, slots=True)
class HBondDatabaseRaw:
    global_parameters: GlobalParams
    donor_atom_types: Tuple[DonorAtomType, ...]
    donor_type_params: Tuple[DonorTypeParam, ...]

    acceptor_atom_types: Tuple[AcceptorAtomType, ...]
    acceptor_type_params: Tuple[AcceptorTypeParam, ...]

    pair_parameters: Tuple[PairParameters, ...]
    polynomial_parameters: Tuple[PolynomialParameters, ...]

    @classmethod
    def from_file(cls, path: str | PathLike[str]) -> "HBondDatabaseRaw":
        return cattr.structure(_load_yaml(path), cls)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class HBondDatabase:
    """Keep the original mapper arguments, building lookup frames only on demand."""

    global_parameters: GlobalParams
    donor_atom_types: Tuple[DonorAtomType, ...]
    donor_type_params: Tuple[DonorTypeParam, ...]
    _donor_type_mapper: Any = attr.ib(repr=False, eq=False)
    acceptor_atom_types: Tuple[AcceptorAtomType, ...]
    acceptor_type_params: Tuple[AcceptorTypeParam, ...]
    _acceptor_type_mapper: Any = attr.ib(repr=False, eq=False)
    pair_parameters: Tuple[PairParameters, ...]
    polynomial_parameters: Tuple[PolynomialParameters, ...]

    @staticmethod
    def _build_mapper(override, rows, key_attr, type_attr, col_name):
        if override is not None:
            return override
        import pandas

        names = [getattr(row, key_attr) for row in rows]
        return pandas.DataFrame(
            {key_attr: names, col_name: [getattr(row, type_attr) for row in rows]},
            index=names,
        )

    @cached_property
    def donor_type_mapper(self) -> Any:
        return self._build_mapper(
            self._donor_type_mapper,
            self.donor_atom_types,
            "d",
            "donor_type",
            "don_type",
        )

    @cached_property
    def acceptor_type_mapper(self) -> Any:
        return self._build_mapper(
            self._acceptor_type_mapper,
            self.acceptor_atom_types,
            "a",
            "acceptor_type",
            "acc_type",
        )

    @classmethod
    def from_raw_hbond_db(cls, hbr: HBondDatabaseRaw) -> "HBondDatabase":
        return cls(
            **attr.asdict(hbr, recurse=False),
            donor_type_mapper=None,
            acceptor_type_mapper=None,
        )

    @classmethod
    def from_file(cls, path: str | PathLike[str]) -> "HBondDatabase":
        return cls.from_raw_hbond_db(HBondDatabaseRaw.from_file(path))


HBondGlobalParams = GlobalParams
