import attr
import cattr
from tmol_core._yaml import _load_yaml

from os import PathLike
from typing import Any, Tuple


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
    donor_type_mapper: Any = attr.ib(
        default=None, repr=False, eq=False, hash=False, kw_only=True
    )
    acceptor_type_mapper: Any = attr.ib(
        default=None, repr=False, eq=False, hash=False, kw_only=True
    )

    def __getattribute__(self, name: str):
        val = super().__getattribute__(name)
        if val is None and name in ("donor_type_mapper", "acceptor_type_mapper"):
            try:
                import pandas
            except ImportError:
                return None
            if name == "donor_type_mapper":
                rows = super().__getattribute__("donor_atom_types")
                return pandas.DataFrame(
                    {
                        "d": [x.d for x in rows],
                        "don_type": [x.donor_type for x in rows],
                    },
                    index=pandas.Index([x.d for x in rows]),
                )
            rows = super().__getattribute__("acceptor_atom_types")
            return pandas.DataFrame(
                {"a": [x.a for x in rows], "acc_type": [x.acceptor_type for x in rows]},
                index=pandas.Index([x.a for x in rows]),
            )
        return val

    @classmethod
    def from_raw_hbond_db(cls, hbr: "HBondDatabaseRaw") -> "HBondDatabaseRaw":
        return hbr

    @classmethod
    def from_file(cls, path: str | PathLike[str]) -> "HBondDatabaseRaw":
        return cattr.structure(_load_yaml(path), cls)


HBondGlobalParams = GlobalParams
HBondDatabase = HBondDatabaseRaw
