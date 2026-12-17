"""Nested parameter tables for cache lifetime and stream tests."""

from dataclasses import dataclass

import attr


@dataclass
class Owner:
    """Weak-referenceable, unhashable cache owner."""

    label: str


@dataclass(frozen=True)
class NestedTensors:
    """Dataclass layer matching nested cached table structures."""

    by_name: dict


@attr.s(auto_attribs=True, frozen=True, slots=True)
class Resolver:
    """Attrs layer matching cached TMol parameter resolvers."""

    nested: NestedTensors


def cached_resolver(tensor):
    return Resolver(NestedTensors({"table": (tensor,)}))
