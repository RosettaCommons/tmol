"""NumPy statistical-library records and archive readers shared by frontends."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import attr
import numpy as np
from cattr import structure

from tmol_core._yaml import _load_yaml
from .content_hash import _content_hash
from .mirrored_dunbrack import _LazyMirroredLibraryMixin
from .library_records import (
    RamaMappingParams,
    OmegaBBDepMappingParams,
    DunMappingParams,
)

from .scoring import load_scoring_parameters
from .cartbonded import CartBondedDatabase
from .disulfide import DisulfideDatabase
from .elec import ElecDatabase
from .genbonded import GenBondedDatabase
from .hbond import HBondDatabase
from .ljlk import LJLKDatabase
from .ref import RefDatabase
from .metal_coordination import MetalCoordinationDatabase
from .na_torsion import NaTorsionDatabase


def _readonly(arr, dtype=None):
    arr = np.asarray(arr, dtype=dtype)
    if not arr.flags.owndata:
        arr = arr.copy()
    arr.setflags(write=False)
    return arr


def _load_backbone_tables(path, record_type, array_fields):
    with np.load(path, allow_pickle=False) as data:
        return tuple(
            record_type(
                table_id=str(data[f"t{i}__table_id"]),
                **{
                    field: _readonly(data[f"t{i}__{field}"], dtype=np.float32)
                    for field in array_fields
                },
                bbstep=tuple(float(x) for x in data[f"t{i}__bbstep"]),
                bbstart=tuple(float(x) for x in data[f"t{i}__bbstart"]),
            )
            for i in range(int(data["__n_tables"]))
        )


def _load_backbone_db(cls, path, raw_type, lookup_attr):
    rows = structure(_load_yaml(path), raw_type)
    tables = cls.load_tables_from_npz(os.path.splitext(path)[0] + ".npz")
    db = cls("", getattr(rows, lookup_attr), tables)
    return attr.evolve(db, uniq_id=db.content_id())


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RamaTables:
    table_id: str
    table: np.ndarray
    bbstep: Tuple[float, float]
    bbstart: Tuple[float, float]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _RamaLookupRaw:
    rama_lookup: Tuple[RamaMappingParams, ...]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RamaDatabase:
    uniq_id: str
    rama_lookup: Tuple[RamaMappingParams, ...]
    rama_tables: Tuple[RamaTables, ...] = ()

    @staticmethod
    def load_tables_from_npz(npz_path: str) -> Tuple[RamaTables, ...]:
        """Load rama energy tables from a numpy ``.npz`` archive.

        Uses the flat per-table layout written by
        ``scripts/build_packages.py export``.
        """
        return _load_backbone_tables(npz_path, RamaTables, ("table",))

    @classmethod
    def from_file(cls, path):
        return _load_backbone_db(cls, path, _RamaLookupRaw, "rama_lookup")

    def content_id(self):
        return _content_hash(self.rama_lookup, self.rama_tables)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class OmegaBBDepTables:
    table_id: str
    mu: np.ndarray
    sigma: np.ndarray
    bbstep: Tuple[float, float]
    bbstart: Tuple[float, float]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _OmegaBBDepLookupRaw:
    omega_bbdep_lookup: Tuple[OmegaBBDepMappingParams, ...]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class OmegaBBDepDatabase:
    uniq_id: str
    bbdep_omega_lookup: Tuple[OmegaBBDepMappingParams, ...]
    bbdep_omega_tables: Tuple[OmegaBBDepTables, ...] = ()

    @staticmethod
    def load_tables_from_npz(npz_path: str) -> Tuple[OmegaBBDepTables, ...]:
        """Load omega_bbdep tables from a numpy ``.npz`` archive."""
        return _load_backbone_tables(npz_path, OmegaBBDepTables, ("mu", "sigma"))

    @classmethod
    def from_file(cls, path):
        return _load_backbone_db(cls, path, _OmegaBBDepLookupRaw, "omega_bbdep_lookup")

    def content_id(self):
        return _content_hash(self.bbdep_omega_lookup, self.bbdep_omega_tables)


@attr.s(auto_attribs=True, slots=True, frozen=True)
class RotamericDataForAA:
    rotamers: np.ndarray
    rotamer_probabilities: np.ndarray
    rotamer_means: np.ndarray
    rotamer_stdvs: np.ndarray
    prob_sorted_rot_inds: np.ndarray
    backbone_dihedral_start: np.ndarray
    backbone_dihedral_step: np.ndarray
    rotamer_alias: np.ndarray
    backbone_is_mirrored: bool = False
    backbone_source_start: Optional[np.ndarray] = None

    def nchi(self) -> int:
        return int(self.rotamers.shape[1])


@attr.s(auto_attribs=True, slots=True, frozen=True)
class RotamericAADunbrackLibrary:
    table_name: str
    rotameric_data: RotamericDataForAA


@attr.s(auto_attribs=True, slots=True, frozen=True)
class SemiRotamericAADunbrackLibrary:
    table_name: str
    rotameric_data: RotamericDataForAA
    non_rot_chi_start: float
    non_rot_chi_step: float
    non_rot_chi_period: float
    rotameric_chi_rotamers: np.ndarray
    nonrotameric_chi_probabilities: np.ndarray
    rotamer_boundaries: np.ndarray


@attr.s(auto_attribs=True, slots=True, frozen=True)
class _DunbrackLookupRaw:
    dunbrack_lookup: Tuple[DunMappingParams, ...]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class DunbrackRotamerLibrary(_LazyMirroredLibraryMixin):
    dun_lookup: Tuple[DunMappingParams, ...]
    rotameric_libraries: Tuple[RotamericAADunbrackLibrary, ...] = ()
    semi_rotameric_libraries: Tuple[SemiRotamericAADunbrackLibrary, ...] = ()

    @staticmethod
    def load_libraries_from_npz(
        npz_path: str,
    ) -> Tuple[
        Tuple[RotamericAADunbrackLibrary, ...],
        Tuple[SemiRotamericAADunbrackLibrary, ...],
    ]:
        """Load the Dunbrack rotamer libraries from a numpy ``.npz``.

        The archive layout matches the one written by
        ``scripts/build_packages.py export`` -- flat arrays keyed by
        ``rot{i}__...`` / ``semi{i}__...`` prefixes, plus ``__n_rot``
        and ``__n_semi`` counters.
        """
        rot_data_fields = (
            "rotamers",
            "rotamer_probabilities",
            "rotamer_means",
            "rotamer_stdvs",
            "prob_sorted_rot_inds",
            "backbone_dihedral_start",
            "backbone_dihedral_step",
            "rotamer_alias",
        )

        def _load_rot_data(data, prefix: str) -> RotamericDataForAA:
            mirror_key = prefix + "data__backbone_is_mirrored"
            source_key = prefix + "data__backbone_source_start"
            return RotamericDataForAA(
                **{
                    field: _readonly(data[prefix + "data__" + field])
                    for field in rot_data_fields
                },
                backbone_is_mirrored=(
                    bool(data[mirror_key]) if mirror_key in data else False
                ),
                backbone_source_start=(
                    _readonly(data[source_key]) if source_key in data else None
                ),
            )

        with np.load(npz_path, allow_pickle=False) as data:
            rot_libs = tuple(
                RotamericAADunbrackLibrary(
                    table_name=str(data[f"rot{i}__table_name"]),
                    rotameric_data=_load_rot_data(data, f"rot{i}__"),
                )
                for i in range(int(data["__n_rot"]))
            )
            semi_libs = tuple(
                SemiRotamericAADunbrackLibrary(
                    table_name=str(data[f"semi{i}__table_name"]),
                    rotameric_data=_load_rot_data(data, f"semi{i}__"),
                    non_rot_chi_start=float(data[f"semi{i}__non_rot_chi_start"]),
                    non_rot_chi_step=float(data[f"semi{i}__non_rot_chi_step"]),
                    non_rot_chi_period=float(data[f"semi{i}__non_rot_chi_period"]),
                    rotameric_chi_rotamers=_readonly(
                        data[f"semi{i}__rotameric_chi_rotamers"]
                    ),
                    nonrotameric_chi_probabilities=_readonly(
                        data[f"semi{i}__nonrotameric_chi_probabilities"]
                    ),
                    rotamer_boundaries=_readonly(data[f"semi{i}__rotamer_boundaries"]),
                )
                for i in range(int(data["__n_semi"]))
            )
        return (rot_libs, semi_libs)

    @classmethod
    def from_file(cls, path):
        rows = structure(_load_yaml(path), _DunbrackLookupRaw)
        stem = os.path.splitext(path)[0]
        rot, semi = cls.load_libraries_from_npz(stem + ".npz")
        return cls(rows.dunbrack_lookup, rot, semi)


@attr.s(auto_attribs=True, slots=True, frozen=True)
class NumPyScoringDatabase:
    """Aggregate scoring-parameter database (one object per term)."""

    ljlk: LJLKDatabase
    elec: ElecDatabase
    hbond: HBondDatabase
    cartbonded: CartBondedDatabase
    genbonded: GenBondedDatabase
    ref: RefDatabase
    rama: RamaDatabase
    dunbrack: DunbrackRotamerLibrary
    disulfide: DisulfideDatabase
    omega_bbdep: OmegaBBDepDatabase
    metal_coordination: MetalCoordinationDatabase
    na_torsion: NaTorsionDatabase

    @property
    def dun(self):
        """The common ligand-preparation name for the same rotamer library."""
        return self.dunbrack

    @classmethod
    def from_file(cls, path):
        """Load shared scalar parameters and NumPy tables from an explicit path."""
        path = os.path.abspath(path)

        parameters = load_scoring_parameters(
            path,
            dun_loader=lambda root: DunbrackRotamerLibrary.from_file(
                os.path.join(root, "dunbrack.yaml")
            ),
            rama_loader=lambda root: RamaDatabase.from_file(
                os.path.join(root, "rama.yaml")
            ),
            omega_loader=lambda root: OmegaBBDepDatabase.from_file(
                os.path.join(root, "omega_bbdep.yaml")
            ),
        )
        parameters["dunbrack"] = parameters.pop("dun")
        return cls(**parameters)
