"""Torch-default binding of unified :class:`ConstraintSet`."""

from __future__ import annotations

from typing import ClassVar

import attr

from tmol_core.pose.constraints import (  # noqa: F401
    ConstraintFunction,
    ConstraintSet as _CoreConstraintSet,
    MAX_N_ATOMS,
)


@attr.s(frozen=True, slots=True, auto_attribs=True)
class ConstraintSet(_CoreConstraintSet):
    """Immutable batched coordinate constraints defaulting to PyTorch."""

    _default_backend: ClassVar[str | None] = "torch"


__all__ = ["ConstraintFunction", "ConstraintSet", "MAX_N_ATOMS"]
