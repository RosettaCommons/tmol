"""Generic type validator functions."""

from collections.abc import Sequence
from functools import singledispatch
import threading
from types import UnionType
from typing import Any, Generic, Union, get_args, get_origin, is_typeddict

_validators = []
_registry_lock = threading.RLock()
_registry_generation = 0
_NONE_TYPE = type(None)


def _is_isinstance_safe(tp) -> bool:
    if tp is Any or not isinstance(tp, type) or is_typeddict(tp):
        return False
    if getattr(tp, "_is_protocol", False) and not getattr(
        tp, "_is_runtime_protocol", False
    ):
        return False
    return True


def _matches_any_type(value, fast_types) -> bool:
    try:
        return isinstance(value, fast_types)
    except (TypeError, ValueError):
        for ft in fast_types:
            try:
                if isinstance(value, ft):
                    return True
            except (TypeError, ValueError):
                pass
        return False


def _is_tuple_type(tp):
    return get_origin(tp) is tuple or (
        isinstance(tp, type) and issubclass(tp, Generic) and issubclass(tp, tuple)
    )


def _is_list_type(tp):
    return get_origin(tp) is list


def _is_sequence_type(tp):
    return get_origin(tp) is Sequence


def _is_union_type(tp):
    return get_origin(tp) in (Union, UnionType)


@singledispatch
def _get_validator(type_annotation):
    """Return the registered runtime validator for a type annotation."""
    with _registry_lock:
        snapshot = tuple(_validators)

    for pred, factory in snapshot:
        if pred(type_annotation):
            return factory(type_annotation)

    return _validate_isinstance(type_annotation)


def _validate_isinstance(type_annotation):
    """Require a value to be an instance of the annotated type."""

    def validate(value):
        if not isinstance(value, type_annotation):
            raise TypeError(f"expected {type_annotation}, received {type(value)!r}")

    if _is_isinstance_safe(type_annotation):
        validate._isinstance_type = type_annotation
    return validate


def _validate_homogeneous(annotation, container, elem_annotation, wrap_index=False):
    gen = _registry_generation
    elem_val = _get_validator(elem_annotation)
    elem_type = getattr(elem_val, "_isinstance_type", None)

    if elem_type is not None:

        def validate(value):
            if _registry_generation != gen:
                return _get_validator(annotation)(value)
            if not isinstance(value, container):
                raise TypeError(f"expected {annotation}, received {type(value)!r}")
            for i, v in enumerate(value):
                if not isinstance(v, elem_type):
                    msg = f"expected {elem_type}, received {type(v)!r}"
                    if wrap_index:
                        msg = (
                            f"Failed to validate {annotation}: "
                            f"{i}th argument error: {msg}"
                        )
                    raise TypeError(msg)

        return validate

    def validate(value):
        if _registry_generation != gen:
            return _get_validator(annotation)(value)
        if not isinstance(value, container):
            raise TypeError(f"expected {annotation}, received {type(value)!r}")
        for i, v in enumerate(value):
            try:
                elem_val(v)
            except TypeError as err:
                if wrap_index:
                    raise TypeError(
                        f"Failed to validate {annotation}: {i}th argument error: {err}"
                    ) from err
                raise

    return validate


def _validate_tuple(tup):
    args = get_args(tup)
    if not args:
        return _validate_isinstance(tuple)
    if args[-1] is Ellipsis:
        return _validate_homogeneous(tup, tuple, args[0])

    gen = _registry_generation
    elem_vals = tuple(_get_validator(t) for t in args)
    expected_len = len(args)

    def validate(value):
        if _registry_generation != gen:
            return _get_validator(tup)(value)
        if not isinstance(value, tuple):
            raise TypeError(f"expected {tup}, received {type(value)!r}")
        if len(value) != expected_len:
            raise ValueError(f"expected {tup}, received invalid length: {len(value)}")
        for val_fn, v in zip(elem_vals, value):
            val_fn(v)

    return validate


def _validate_list(lst):
    args = get_args(lst)
    if not args:
        return _validate_isinstance(list)
    return _validate_homogeneous(lst, list, args[0], wrap_index=True)


def _validate_sequence(annotation):
    args = get_args(annotation)
    if not args:
        return _validate_isinstance(Sequence)
    return _validate_homogeneous(annotation, Sequence, args[0])


def _split_union_members(args):
    allow_none = False
    fast_types = []
    custom = []
    for ut in args:
        if ut is _NONE_TYPE:
            allow_none = True
        else:
            val = _get_validator(ut)
            inst_type = getattr(val, "_isinstance_type", None)
            if inst_type is not None:
                fast_types.append(inst_type)
            else:
                custom.append(val)
    return allow_none, tuple(fast_types), tuple(custom)


def _validate_union(union):
    args = get_args(union)
    assert args
    gen = _registry_generation
    allow_none, fast_types, custom = _split_union_members(args)

    if not custom:

        def validate(value):
            if _registry_generation != gen:
                return _get_validator(union)(value)
            if (allow_none and value is None) or (
                fast_types and _matches_any_type(value, fast_types)
            ):
                return
            raise TypeError(f"expected {union}, received {type(value)!r}")

        return validate

    def validate(value):
        if _registry_generation != gen:
            return _get_validator(union)(value)
        if (allow_none and value is None) or (
            fast_types and _matches_any_type(value, fast_types)
        ):
            return
        for val in custom:
            try:
                val(value)
                return
            except (ValueError, TypeError):
                pass
        raise TypeError(f"expected {union}, received {type(value)!r}")

    return validate


def _register_validator(type_predicate, validator):
    """Register a validator factory for annotations matching a predicate."""
    global _registry_generation
    with _registry_lock:
        _validators.append((type_predicate, validator))
        _registry_generation += 1


_register_validator(_is_tuple_type, _validate_tuple)
_register_validator(_is_list_type, _validate_list)
_register_validator(_is_sequence_type, _validate_sequence)
_register_validator(_is_union_type, _validate_union)
