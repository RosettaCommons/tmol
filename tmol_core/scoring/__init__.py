"""Host parameter preparation shared by execution frontends."""

from collections.abc import Mapping

import numpy as np


def parameter_columns(parameters, fields):
    """Read host mappings or device records in kernel order without copying."""
    if isinstance(parameters, Mapping):
        return tuple(parameters[name] for name in fields)
    return tuple(getattr(parameters, name) for name in fields)


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    arr.flags.writeable = False
    return arr


def _freeze_record(record, fields):
    for name in fields:
        value = getattr(record, name)
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return record


def _copy_record(record, fields):
    vals = []
    for name in fields:
        v = getattr(record, name)
        vals.append(v.copy() if isinstance(v, (np.ndarray, dict)) else v)
    return type(record)(*vals)


def _cached_or_build(cache, owner, key, builder):
    try:
        return cache.get_or_create(owner, key, builder)
    except TypeError:
        return builder()


def _cached_or_build_many(cache, owners, key, builder):
    try:
        return cache.get_or_create_many(owners, key, builder)
    except TypeError:
        return builder()
