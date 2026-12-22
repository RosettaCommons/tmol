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
    """Ordered residue types and their atom, bond and torsion tables on one device.

    A pose's block type indices refer to entries in ``active_block_types``.
    Use ``from_restype_list`` to pack a new palette. It preserves the input
    order and requires unique residue type names. Changing the original list
    later leaves the palette and its tables intact.
    """

    _default_backend: ClassVar[str | None] = "torch"


__all__ = [
    "MAX_N_CONN",
    "PackedBlockTypes",
    "_annotate_packed_block_types_w_conjugation_conns",
    "_annotate_packed_block_types_w_dslf_conn_inds",
    "_annotate_packed_block_types_w_kinematic_conns",
]
