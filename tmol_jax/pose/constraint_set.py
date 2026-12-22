"""JAX-default binding of unified :class:`ConstraintSet`."""

from __future__ import annotations

from typing import ClassVar

import attr

import tmol_jax._backend  # noqa: F401
from tmol_core.pose.constraints import ConstraintSet as _CoreConstraintSet
from tmol_core.runtime import register_pytree_class


@attr.s(frozen=True, slots=True, auto_attribs=True)
class ConstraintSet(_CoreConstraintSet):
    """Immutable batched coordinate constraints defaulting to JAX."""

    _default_backend: ClassVar[str | None] = "jax"


register_pytree_class(ConstraintSet, *_CoreConstraintSet._pytree_spec)

__all__ = ["ConstraintSet"]
