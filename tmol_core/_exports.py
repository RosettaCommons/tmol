"""Resolve public package attributes without loading unused frontends."""

from importlib import import_module


def lazy_exports(namespace, exports, *, submodules=()):
    """Provide module lookup and completion without importing unused frontends."""
    package = namespace["__name__"]

    def lookup(name):
        if name in exports:
            value = getattr(import_module(exports[name], package), name)
        elif name in submodules:
            value = import_module(f"{package}.{name}")
        else:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        namespace[name] = value
        return value

    def names():
        return sorted(namespace.keys() | exports.keys() | set(submodules))

    return lookup, names
