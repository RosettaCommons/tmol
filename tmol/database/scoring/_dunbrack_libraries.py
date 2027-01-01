from typing import Optional, Tuple

import attr
import cattr
import yaml

from tmol.types._torch import Tensor
from tmol_core.database.library_records import DunMappingParams
from tmol_core.database.mirrored_dunbrack import _LazyMirroredLibraryMixin

from ._content_hash import _load_legacy_torch_archive


@attr.s(auto_attribs=True, slots=True, frozen=True)
class RotamericDataForAA:
    rotamers: Tensor[int][:, :]  # nrotamers x nchi
    rotamer_probabilities: Tensor[float]  # (1 + n-bb) table
    rotamer_means: Tensor[float]  # nrots x [nbb] x nchi
    rotamer_stdvs: Tensor[float]  # nrots x [nbb] x nchi
    prob_sorted_rot_inds: Tensor[int]  # (n-bb + 1) table
    backbone_dihedral_start: Tensor[float][:]
    backbone_dihedral_step: Tensor[float][:]
    rotamer_alias: Tensor[int][:, :]
    backbone_is_mirrored: bool = False
    backbone_source_start: Optional[Tensor[float][:]] = None

    def __repr__(self):
        return "testing __repr__ for RotamericDataForAA"

    def __str__(self):
        return "testing __str__ for RotamericDataForAA"

    def nrotamers(self):
        return self.rotamers.shape[0]

    def nchi(self):
        return self.rotamers.shape[1]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class RotamericAADunbrackLibrary:
    table_name: str
    rotameric_data: RotamericDataForAA

    def __repr__(self):
        return "testing __repr__ for RotamericAADunbrackLibrary " + self.table_name


@attr.s(auto_attribs=True, slots=True, frozen=True)
class SemiRotamericAADunbrackLibrary:
    table_name: str
    rotameric_data: RotamericDataForAA
    non_rot_chi_start: float
    non_rot_chi_step: float
    non_rot_chi_period: float  # 180 or 360
    rotameric_chi_rotamers: Tensor[int][:, :]  # nrots x n-rotameric-chi
    nonrotameric_chi_probabilities: Tensor[float]  # (1 + nbb + 1) table
    rotamer_boundaries: Tensor[float][:, 2]  # 0=left, 1=right

    def __repr__(self):
        return "testing __repr__ for SemiRotamericAADunbrackLibrary " + self.table_name


@attr.s(auto_attribs=True, slots=True, frozen=True)
class DunbrackRotamerLibrary(_LazyMirroredLibraryMixin):
    dun_lookup: Tuple[DunMappingParams, ...]
    rotameric_libraries: Tuple[RotamericAADunbrackLibrary, ...]
    semi_rotameric_libraries: Tuple[SemiRotamericAADunbrackLibrary, ...]

    @classmethod
    def from_file(
        cls, fname: str, lookup: Optional[str] = None
    ) -> "DunbrackRotamerLibrary":
        """Load the libraries; a lookup yaml, if given, replaces the stored lookup."""
        library = _load_legacy_torch_archive(
            fname,
            "tmol.database.scoring.dunbrack_libraries",
            (
                DunbrackRotamerLibrary,
                DunMappingParams,
                SemiRotamericAADunbrackLibrary,
                RotamericAADunbrackLibrary,
                RotamericDataForAA,
            ),
            extra=(
                (
                    DunMappingParams,
                    "tmol.database.scoring._dunbrack_libraries.DunMappingParams",
                ),
            ),
        )
        # Backfill fields absent from older binary archives on newly loaded instances.
        for entry in (*library.rotameric_libraries, *library.semi_rotameric_libraries):
            data = entry.rotameric_data
            for field, default in (
                ("backbone_is_mirrored", False),
                ("backbone_source_start", None),
            ):
                if not hasattr(data, field):
                    object.__setattr__(data, field, default)
        if lookup is not None:
            with open(lookup) as infile:
                raw = yaml.safe_load(infile)["dunbrack_lookup"]
            library = attr.evolve(
                library, dun_lookup=cattr.structure(raw, Tuple[DunMappingParams, ...])
            )
        return library
