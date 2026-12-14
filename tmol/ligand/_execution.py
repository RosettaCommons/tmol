"""Torch defaults and result conversion for the shared ligand pipeline."""

import sys
import types
from typing import Any

from tmol.database import ParameterDatabase
from tmol.io._canonical_ordering import CanonicalOrdering
from tmol_core.ligand.execution import make_frontend_execution_decorator


def _conformer_executor():
    from . import _conformer_generation

    return _conformer_generation


_with_torch_execution = make_frontend_execution_decorator(
    ParameterDatabase.get_default,
    _conformer_executor,
    lambda: CanonicalOrdering,
)


def _install_core_proxy(
    module_name: str, core_module: types.ModuleType, wrapped_names: tuple[str, ...]
) -> None:
    module = sys.modules[module_name]
    wrappers = {}
    for name in wrapped_names:
        orig = getattr(core_module, name)
        wrapped = _with_torch_execution(orig)
        for attr in ("cache_clear", "cache_info", "cache_parameters"):
            if hasattr(orig, attr):
                setattr(wrapped, attr, getattr(orig, attr))
        wrappers[name] = wrapped
    module.__dict__.update(wrappers)
    saved: dict[str, tuple[bool, Any]] = {}

    class _CoreProxy(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            return getattr(core_module, name)

        def __setattr__(self, name: str, value: Any) -> None:
            if name not in saved and not name.startswith("__"):
                saved[name] = (
                    name in core_module.__dict__,
                    core_module.__dict__.get(name),
                )
            super().__setattr__(name, value)
            if name.startswith("__"):
                return
            if value is wrappers.get(name):
                had, orig = saved.pop(name, (True, getattr(core_module, name)))
                if had:
                    setattr(core_module, name, orig)
                elif name in core_module.__dict__:
                    delattr(core_module, name)
            else:
                setattr(core_module, name, value)

        def __delattr__(self, name: str) -> None:
            super().__delattr__(name)
            if name in saved:
                had, orig = saved.pop(name)
                if had:
                    setattr(core_module, name, orig)
                elif name in core_module.__dict__:
                    delattr(core_module, name)

    module.__class__ = _CoreProxy
