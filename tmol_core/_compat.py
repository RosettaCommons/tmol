"""Lazy module-alias helper for sharing ``tmol_core`` across frontends."""

from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
import sys

_LAZY_ALIASES: dict[str, str] = {}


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
