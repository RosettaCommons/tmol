"""NumPy statistical-library records and archive readers shared by frontends."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import attr
import numpy as np
from cattr import structure

from ._yaml import _load_yaml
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


def _archive_array(data, key, dtype=None):
    """Freeze an independently decoded NPZ member in owned storage."""
    arr = np.asarray(data[key], dtype=dtype)
    if not arr.flags.owndata:
        # np.load returns a fresh 1-D owner reshaped to the NPY header. Reuse
        # that allocation only for a full C-order view of the same dtype.
        owner = arr.base
        if (
            isinstance(owner, np.ndarray)
            and owner.flags.owndata
            and owner.ndim == 1
            and arr.flags.c_contiguous
            and owner.dtype == arr.dtype
            and owner.size == arr.size > 0
        ):
            owner.resize(arr.shape)
            arr = owner
        else:
            arr = arr.copy()
    arr.setflags(write=False)
    return arr


def _load_backbone_tables(path, record_type, array_fields):
    with np.load(path, allow_pickle=False) as data:
        return tuple(
            record_type(
                table_id=str(data[f"t{i}__table_id"]),
                **{
                    field: _archive_array(data, f"t{i}__{field}", dtype=np.float32)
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
        ``scripts/build_packages.py convert-legacy``.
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
        ``scripts/build_packages.py convert-legacy`` -- flat arrays keyed by
        ``rot{i}__...`` / ``semi{i}__...`` prefixes, plus ``__n_rot``
        and ``__n_semi`` counters.
        """

        required = [
            f.name for f in attr.fields(RotamericDataForAA) if f.default is attr.NOTHING
        ]
        with np.load(npz_path, allow_pickle=False) as data:

            def entries(kind, lib_type):
                for i in range(int(data[f"__n_{kind}"])):
                    prefix = f"{kind}{i}__"
                    name = str(data[prefix + "table_name"])
                    rot = prefix + "data__"
                    fields = {key: _archive_array(data, rot + key) for key in required}
                    if (key := rot + "backbone_is_mirrored") in data:
                        fields["backbone_is_mirrored"] = bool(data[key])
                    if (key := rot + "backbone_source_start") in data:
                        fields["backbone_source_start"] = _archive_array(data, key)
                    extra = {}
                    if kind == "semi":
                        for key in (
                            "non_rot_chi_start",
                            "non_rot_chi_step",
                            "non_rot_chi_period",
                        ):
                            # Preserve scalar types in the content identity.
                            value = data[prefix + key]
                            if value.ndim or value.dtype.kind not in "iuf":
                                raise ValueError(
                                    f"invalid numeric scalar {prefix}{key}"
                                )
                            extra[key] = value.item()
                        for key in (
                            "rotameric_chi_rotamers",
                            "nonrotameric_chi_probabilities",
                            "rotamer_boundaries",
                        ):
                            extra[key] = _archive_array(data, prefix + key)
                    yield lib_type(name, RotamericDataForAA(**fields), **extra)

            return tuple(entries("rot", RotamericAADunbrackLibrary)), tuple(
                entries("semi", SemiRotamericAADunbrackLibrary)
            )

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
    def from_file(cls, path=None):
        """Load scalar parameters and portable tables from core or a custom path."""
        from tmol_core.data import scoring_directory
        from ._disk_cache import load_or_build_snapshot

        if path is None or os.path.abspath(path) == str(scoring_directory()):
            root = str(scoring_directory())
            # One format and cache key for all consumers, including Torch.
            records = load_or_build_snapshot(
                "scoring-numpy-v2", (root,), lambda: NumPyScoringDatabase._read(root)
            )
            if cls is NumPyScoringDatabase:
                return records
            return cls(**attr.asdict(records, recurse=False))
        return cls._read(os.path.abspath(path))

    @classmethod
    def _read(cls, path):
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
