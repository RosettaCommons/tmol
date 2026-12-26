"""Generic type conversion functions."""

from functools import singledispatch
import threading
from typing import get_args

from . import _validators as validators

_converters = []
_registry_lock = threading.RLock()
_registry_generation = 0


@singledispatch
def _get_converter(type_annotation):
    """Return the registered value converter for a type annotation."""
    with _registry_lock:
        snapshot = tuple(_converters)

    for pred, factory in snapshot:
        if pred(type_annotation):
            return factory(type_annotation)

    return _constructor_convert(type_annotation)


def _constructor_convert(type_annotation):
    """Convert a value by calling the annotated type when necessary."""

    def convert(value):
        return value if isinstance(value, type_annotation) else type_annotation(value)

    return convert


def _validate_convert(type_annotation):
    """Validate a value against an annotation and return it unchanged."""
    vgen = validators._registry_generation
    validate = validators._get_validator(type_annotation)

    def convert(value):
        if validators._registry_generation != vgen:
            return _get_converter(type_annotation)(value)
        validate(value)
        return value

    return convert


def _union_convert(union_annotation):
    """Convert a value using the first compatible member of a union."""
    args = get_args(union_annotation)
    cgen = _registry_generation
    vgen = validators._registry_generation
    allow_none, fast_types, custom_vals = validators._split_union_members(args)
    subconverters = tuple(_get_converter(ut) for ut in args)

    def convert(value):
        if _registry_generation != cgen or validators._registry_generation != vgen:
            return _get_converter(union_annotation)(value)
        if allow_none and value is None:
            return None
        if fast_types and validators._matches_any_type(value, fast_types):
            return value
        for val in custom_vals:
            try:
                val(value)
                return value
            except (TypeError, ValueError):
                pass
        for conv in subconverters:
            try:
                return conv(value)
            except (TypeError, ValueError):
                pass
        raise TypeError(
            f"Unable to convert to any union subtype: "
            f"{union_annotation} value: {value!r}"
        )

    return convert


def _register_converter(type_predicate, converter):
    """Register a converter factory for annotations matching a predicate."""
    global _registry_generation
    with _registry_lock:
        _converters.append((type_predicate, converter))
        _registry_generation += 1


_register_converter(validators._is_union_type, _union_convert)
_register_converter(validators._is_tuple_type, _validate_convert)
