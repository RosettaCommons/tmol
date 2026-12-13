"""Lightweight backend registry for switching between Torch and JAX frontends.

This module imports neither ``torch`` nor ``jax``; importing it from
``tmol_core`` preserves Torch-free JAX environments.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from importlib.util import find_spec
import os
import threading
from types import ModuleType
from typing import Callable, Iterator

BACKENDS = ("torch", "jax")
ENV_VAR = "TMOL_BACKEND"

_LOCK = threading.RLock()
_ACTIVE: str | None = None
_CONTEXT_BACKEND: ContextVar[str | None] = ContextVar(
    "tmol_context_backend", default=None
)
_OVERRIDE_DEPTH = 0
_LISTENERS: list[Callable[[str], None]] = []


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
    raw = os.environ.get(ENV_VAR)
    if raw is None or not raw.strip():
        return "torch"
    return _normalize(raw)


def available_backends() -> tuple[str, ...]:
    """Return installed backends without importing PyTorch or JAX."""
    available = []
    if find_spec("tmol") is not None and find_spec("torch") is not None:
        available.append("torch")
    if find_spec("tmol_jax") is not None and find_spec("jax") is not None:
        available.append("jax")
    return tuple(available)


def has_context_override() -> bool:
    """Whether any thread or async task currently has a ``use_backend`` scope open."""
    with _LOCK:
        return _OVERRIDE_DEPTH > 0


def active_backend() -> str:
    """Return the active frontend backend name (``'torch'`` or ``'jax'``)."""
    scoped = _CONTEXT_BACKEND.get()
    if scoped is not None:
        return scoped
    global _ACTIVE
    with _LOCK:
        if _ACTIVE is None:
            _ACTIVE = _initial_backend()
        return _ACTIVE


def register_switch_listener(callback: Callable[[str], None]) -> None:
    """Register a callback invoked whenever the active backend changes."""
    with _LOCK:
        if callback not in _LISTENERS:
            _LISTENERS.append(callback)


def get_backend(name: str | None = None) -> ModuleType | object:
    """Return the frontend namespace for ``name`` (or the active backend)."""
    target = active_backend() if name is None else _normalize(name)
    if target == "jax":
        return import_module("tmol_jax")
    tmol_mod = import_module("tmol")
    if active_backend() == "torch" and not has_context_override():
        return tmol_mod
    return tmol_mod._torch_backend_view()


def set_backend(name: str) -> str:
    """Switch the active TMol backend and return the previous backend name."""
    global _ACTIVE
    target = _normalize(name)
    if target == "jax":
        import_module("tmol_jax")
    with _LOCK:
        previous = active_backend()
        _ACTIVE = target
        if _CONTEXT_BACKEND.get() is not None:
            _CONTEXT_BACKEND.set(target)
        listeners = tuple(_LISTENERS)
    for listener in listeners:
        listener(target)
    return previous


@contextmanager
def use_backend(name: str) -> Iterator[ModuleType | object]:
    """Temporarily switch the active TMol backend in the current context."""
    global _OVERRIDE_DEPTH
    target = _normalize(name)
    if target == "jax":
        import_module("tmol_jax")
    with _LOCK:
        _OVERRIDE_DEPTH += 1
        listeners = tuple(_LISTENERS)
    token = _CONTEXT_BACKEND.set(target)
    for listener in listeners:
        listener(target)
    try:
        yield get_backend(target)
    finally:
        _CONTEXT_BACKEND.reset(token)
        with _LOCK:
            _OVERRIDE_DEPTH -= 1
            restored = active_backend()
            listeners = tuple(_LISTENERS)
        for listener in listeners:
            listener(restored)
