import os
from collections.abc import Iterable

import attr
import cattr

from tmol_core._yaml import _existing_paths, _load_yaml


@attr.s(auto_attribs=True, slots=True, frozen=True)
class RefDatabase:
    weights: dict[str, float]

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        generated: Iterable[str | os.PathLike[str]] = (),
    ) -> "RefDatabase":
        raw = _load_yaml(path)
        for extra in _existing_paths(generated):
            raw["weights"].update(_load_yaml(extra)["weights"])
        return cattr.structure(raw, cls)
