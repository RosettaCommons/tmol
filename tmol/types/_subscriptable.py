"""Metaclass for subscriptable runtime type annotations."""

from typing import Any

_SKIP_COPY = frozenset(
    {
        "__dict__",
        "__weakref__",
        "_hash",
        "_match_cache",
        "_tmol_shape_meta",
        "_tmol_group_meta",
        "_tmol_field_getters",
    }
)


# adapted from typish (https://github.com/ramonhagenaars/typish)
class SubscriptableType(type):
    """Metaclass allowing a type to be specialized through ``T[item]``."""

    def __init_subclass__(mcs, **kwargs: Any) -> None:
        mcs._hash = None
        mcs.__args__ = None
        mcs.__origin__ = None

    def __getitem__(self, item):
        body = {k: v for k, v in self.__dict__.items() if k not in _SKIP_COPY}
        body["__args__"] = item
        body["__origin__"] = self
        body["_hash"] = None
        result = type(self.__name__, (self, *self.__bases__), body)
        if hasattr(result, "_after_subscription"):
            result._after_subscription(item)
        return result

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        return (
            isinstance(other, SubscriptableType)
            and self.__module__ == other.__module__
            and self.__qualname__ == other.__qualname__
            and getattr(self, "__args__", None) == getattr(other, "__args__", None)
            and getattr(self, "__origin__", None) == getattr(other, "__origin__", None)
        )

    def __hash__(self) -> int:
        h = self.__dict__.get("_hash")
        if h is None:
            key = (
                self.__module__,
                self.__qualname__,
                getattr(self, "__origin__", None),
                getattr(self, "__args__", None),
            )
            try:
                h = hash(key)
            except TypeError:
                h = hash(repr(key))
            self._hash = h
        return h
