"""JAX-default binding of unified :class:`PackedBlockTypes`."""

from __future__ import annotations

from typing import ClassVar

import attrs

import tmol_jax._backend  # noqa: F401
from tmol_core.pose.packed_block_types import PackedBlockTypes as _CorePackedBlockTypes
from tmol_core.runtime import register_pytree_class


@attrs.define(slots=False)
class PackedBlockTypes(_CorePackedBlockTypes):
    """Ordered palette of refined residue types defaulting to JAX."""

    _default_backend: ClassVar[str | None] = "jax"


register_pytree_class(PackedBlockTypes, *_CorePackedBlockTypes._pytree_spec)

__all__ = ["PackedBlockTypes"]
