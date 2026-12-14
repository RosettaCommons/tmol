"""Lazy module-alias helper for sharing ``tmol_core`` across frontends."""

from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
import sys
import types

_LAZY_ALIASES: dict[str, str] = {}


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


def install_frontend_proxy(module_name: str, core, *, decorator=None, wrapped=()):
    """Keep frontend overrides local and forward other reads and writes to core."""
    module = sys.modules[module_name]
    local = vars(module)
    wrappers = {}
    for name in wrapped:
        original = getattr(core, name)
        wrappers[name] = (original, decorator(original))

    class FrontendModule(types.ModuleType):
        @property
        def __dict__(self):
            # Introspection and patch restoration must see the forwarded names.
            return vars(core) | local

        def __getattr__(self, name):
            value = getattr(core, name)
            pair = wrappers.get(name)
            return pair[1] if pair and value is pair[0] else value

        def __setattr__(self, name, value):
            if name in local or name.startswith("__"):
                return super().__setattr__(name, value)
            # Restoring a patched wrapper must restore the undecorated core function.
            pair = wrappers.get(name)
            setattr(core, name, pair[0] if pair and value is pair[1] else value)

        def __delattr__(self, name):
            if name in local:
                return super().__delattr__(name)
            delattr(core, name)

        def __dir__(self):
            return sorted(local.keys() | set(dir(core)))

    module.__name__ = core.__name__  # Match the logger emitting the messages.
    module.__class__ = FrontendModule


class _AliasLoader(Loader):
    def __init__(self, target: str):
        self._target = target

    def create_module(self, spec):
        return import_module(self._target)

    def exec_module(self, module):
        pass


class _AliasFinder(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        dest = _LAZY_ALIASES.get(fullname)
        if dest is None:
            return None
        return ModuleSpec(fullname, _AliasLoader(dest))


_FINDER = _AliasFinder()


def register_lazy_aliases(package: str, source: str, names):
    """Register lazy module aliases resolved on first import without eager loading."""
    if _FINDER not in sys.meta_path:
        from importlib.machinery import PathFinder

        try:
            idx = sys.meta_path.index(PathFinder)
        except ValueError:
            idx = len(sys.meta_path)
        sys.meta_path.insert(idx, _FINDER)
    items = names.items() if isinstance(names, dict) else ((n, n) for n in names)
    for local, remote in items:
        target = remote if "." in remote else f"{source}.{remote}"
        _LAZY_ALIASES[f"{package}.{local}"] = target
