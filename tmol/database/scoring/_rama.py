import attr
import torch

from typing import Tuple

from tmol.types._torch import Tensor
from tmol_core.database.library_records import RamaMappingParams

from ._content_hash import _content_hash, _load_legacy_torch_archive


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RamaTables:
    table_id: str
    table: Tensor[torch.float32]
    bbstep: Tuple[float, float]
    bbstart: Tuple[float, float]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RamaDatabase:
    # content-derived; caches key on it, so it must change with the contents
    uniq_id: str
    rama_lookup: Tuple[RamaMappingParams, ...]
    rama_tables: Tuple[RamaTables, ...]

    @classmethod
    def from_file(cls, fname: str) -> "RamaDatabase":
        db = _load_legacy_torch_archive(
            fname,
            "tmol.database.scoring.rama",
            (RamaDatabase, RamaTables, RamaMappingParams),
            extra=(
                (RamaMappingParams, "tmol.database.scoring._rama.RamaMappingParams"),
            ),
        )
        return attr.evolve(db, uniq_id=db.content_id())

    def content_id(self) -> str:
        """Identity derived from the lookup and the tables themselves."""
        return _content_hash(self.rama_lookup, self.rama_tables)
