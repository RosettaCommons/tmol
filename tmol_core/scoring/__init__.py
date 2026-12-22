"""Host parameter preparation shared by execution frontends."""

from collections.abc import Mapping


def parameter_columns(parameters, fields):
    """Read host mappings or device records in kernel order without copying."""
    if isinstance(parameters, Mapping):
        return tuple(parameters[name] for name in fields)
    return tuple(getattr(parameters, name) for name in fields)
