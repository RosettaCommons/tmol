"""Host parameter preparation shared by execution frontends."""

from collections.abc import Mapping


def parameter_columns(parameters, fields):
    """Read host mappings or device records in kernel order without copying."""
    if isinstance(parameters, Mapping):
        return tuple(parameters[name] for name in fields)
    return tuple(getattr(parameters, name) for name in fields)


def _freeze_array(arr):
    arr.flags.writeable = False
    return arr


def _freeze_record(record, fields):
    import numpy as np

    for name in fields:
        value = getattr(record, name)
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return record


def _copy_record(record, fields):
    import numpy as np

    vals = []
    for name in fields:
        v = getattr(record, name)
        vals.append(v.copy() if isinstance(v, (np.ndarray, dict)) else v)
    return type(record)(*vals)


def _cached_or_build(cache, owner, key, builder):
    return _cached_or_build_many(cache, (owner,), key, builder)


def _cached_or_build_many(cache, owners, key, builder):
    state = 0
    result = None

    def _run():
        nonlocal state, result
        state = 1
        result = builder()
        state = 2
        return result

    try:
        return cache.get_or_create_many(owners, key, _run)
    except TypeError:
        if state == 1:
            raise
        return result if state == 2 else builder()
