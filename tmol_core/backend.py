"""Lightweight backend registry for switching between Torch and JAX frontends.

This module imports neither ``torch`` nor ``jax``; importing it from
``tmol_core`` preserves Torch-free JAX environments.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from importlib import import_module
from importlib.util import find_spec
import os
import threading
from types import ModuleType
from typing import Iterator

BACKENDS = ("torch", "jax")
ENV_VAR = "TMOL_BACKEND"

_LOCK = threading.RLock()
_ACTIVE: str | None = None
_CONTEXT_BACKEND: ContextVar[str | None] = ContextVar(
    "tmol_context_backend", default=None
)


def _normalize(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"backend name must be a string, got {type(name).__name__}")
    normalized = name.strip().lower()
    if normalized not in BACKENDS:
        raise ValueError(
            f"unknown TMol backend {name!r}; expected one of {', '.join(BACKENDS)}"
        )
    return normalized


def _initial_backend() -> str:
    raw = os.environ.get(ENV_VAR, "").strip()
    if raw:
        return _normalize(raw)
    installed = available_backends()
    return installed[0] if installed else "torch"


def available_backends() -> tuple[str, ...]:
    """Return installed backends without importing PyTorch or JAX."""
    available = []
    if find_spec("tmol") is not None and find_spec("torch") is not None:
        available.append("torch")
    if find_spec("tmol_jax") is not None and find_spec("jax") is not None:
        available.append("jax")
    return tuple(available)


def active_backend() -> str:
    """Return the active frontend backend name (``'torch'`` or ``'jax'``)."""
    scoped = _CONTEXT_BACKEND.get()
    if scoped is not None:
        return scoped
    global _ACTIVE
    if _ACTIVE is None:
        with _LOCK:
            if _ACTIVE is None:
                _ACTIVE = _initial_backend()
    return _ACTIVE


def get_backend(name: str | None = None) -> ModuleType | object:
    """Return the frontend namespace for ``name`` (or the active backend)."""
    target = active_backend() if name is None else _normalize(name)
    return _frontend(target)


@cache
def _frontend(target: str):
    if target == "jax":
        return import_module("tmol_jax")
    return import_module("tmol")._torch_backend_view()


def set_backend(name: str) -> str:
    """Switch the active TMol backend and return the previous backend name."""
    global _ACTIVE
    target = _normalize(name)
    _frontend(target)  # Leave the current backend intact if loading fails.
    with _LOCK:
        previous = active_backend()
        _ACTIVE = target
        if _CONTEXT_BACKEND.get() is not None:
            _CONTEXT_BACKEND.set(target)
    return previous


@contextmanager
def use_backend(name: str) -> Iterator[ModuleType | object]:
    """Temporarily switch the active TMol backend in the current context."""
    target = _normalize(name)
    token = _CONTEXT_BACKEND.set(target)
    try:
        yield _frontend(target)
    finally:
        _CONTEXT_BACKEND.reset(token)
