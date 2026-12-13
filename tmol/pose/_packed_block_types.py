"""Torch-default binding of unified :class:`PackedBlockTypes`."""

from __future__ import annotations

from typing import ClassVar

import attrs

from tmol_core.pose.packed_block_types import (  # noqa: F401
    MAX_N_CONN,
    PackedBlockTypes as _CorePackedBlockTypes,
    _annotate_packed_block_types_w_conjugation_conns,
    _annotate_packed_block_types_w_dslf_conn_inds,
    _annotate_packed_block_types_w_kinematic_conns,
)


@attrs.define(slots=False)
class PackedBlockTypes(_CorePackedBlockTypes):
    """Ordered palette of refined residue types defaulting to PyTorch."""

    _default_backend: ClassVar[str | None] = "torch"

    @classmethod
    def _max_n_conn_limit(cls) -> int:
        return MAX_N_CONN


__all__ = [
    "MAX_N_CONN",
    "PackedBlockTypes",
    "_annotate_packed_block_types_w_conjugation_conns",
    "_annotate_packed_block_types_w_dslf_conn_inds",
    "_annotate_packed_block_types_w_kinematic_conns",
]
