"""Framework-free Backend base class and runtime registry for tmol_core.

This module imports neither ``torch`` nor ``jax``. Backends register lazily
on demand, and shared container classes can declare JAX pytree specs here
without importing JAX.
"""

from __future__ import annotations

from importlib import import_module
import threading
from typing import Any, Callable

import numpy as np

from .backend import active_backend

Array = Any
Device = Any
DType = Any

_LOCK = threading.RLock()
_FACTORIES: dict[str, Callable[[], Backend]] = {}
_INSTANCES: dict[str, Backend] = {}
_PYTREE_SPECS: list[tuple[type, Callable[..., Any], Callable[..., Any]]] = []
_PYTREE_HOOKS: list[Callable[[type, Callable[..., Any], Callable[..., Any]], None]] = []

_DEFAULT_MODULES = {"torch": "tmol._backend", "jax": "tmol_jax._backend"}


def lazy_method(module: str, attr: str) -> Callable[..., Any]:
    """Return a Backend method forwarding ``*args, **kwargs`` to ``module.attr``."""
    target = None

    def _call(self, *args: Any, **kwargs: Any) -> Any:
        nonlocal target
        if target is None:
            target = getattr(import_module(module), attr)
        return target(*args, **kwargs)

    _call.__name__ = attr
    return _call


class Backend:
    """Shared base for Torch and JAX runtime adapters."""

    name: str
    is_mutable: bool
    idx_dtype: DType
    _dtypes: dict[str, DType]
    _score_type_module: str
    _param_db_module: str
    _restype_set_module: str

    def dtype(self, name: str) -> DType:
        return self._dtypes[name]

    def is_tracer(self, value: Any) -> bool:
        return False

    def tracks_gradients(self, *arrays: Array) -> bool:
        """Whether eager array operations must preserve a gradient graph."""
        return False

    def check_float64_allowed(self) -> None:
        return None

    def detach(self, arr: Array) -> Array:
        return arr

    def default_param_db(self) -> Any:
        return import_module(self._param_db_module).ParameterDatabase.get_default()

    def opth_score_function(self, param_db: Any, *, device: Device = None) -> Any:
        from tmol_core.pack.input_completion import opth_score_function_from

        st = import_module(self._score_type_module).ScoreType
        return opth_score_function_from(
            self.beta2016_score_function, st, param_db=param_db, device=device
        )

    def restype_set_for_db(self, param_db: Any) -> Any:
        rts = import_module(self._restype_set_module).ResidueTypeSet
        if param_db is self.default_param_db():
            return rts.get_default()
        return rts.from_database(param_db.chemical)

    def create_cartesian_minimizer(self) -> Any:
        return None

    def create_kinematic_minimizer(self) -> Any:
        return None


def register_backend(name: str, factory: Callable[[], Backend]) -> None:
    """Register a backend factory under ``'torch'`` or ``'jax'``."""
    with _LOCK:
        _FACTORIES[name] = factory
        _INSTANCES.pop(name, None)


def get_runtime(name: str | None = None) -> Backend:
    """Return the adapter for a frontend, importing it only on first use."""
    target = active_backend() if name is None else name
    runtime = _INSTANCES.get(target)
    if runtime is not None:
        return runtime
    if target not in _FACTORIES:
        module = _DEFAULT_MODULES.get(target)
        if module is None:
            raise ValueError(f"unknown TMol runtime backend: {target!r}")
        import_module(module)
    with _LOCK:
        if target not in _INSTANCES:
            _INSTANCES[target] = _FACTORIES[target]()
        return _INSTANCES[target]


def backend_name_for_object(obj: Any) -> str | None:
    """Infer ``'torch'`` or ``'jax'`` from an array/device/pose without importing either."""
    if obj is None:
        return None
    be = getattr(obj, "_backend", None)
    if callable(be):
        be = be()
    if be is not None:
        return be.name if hasattr(be, "name") else str(be)
    mod = type(obj).__module__.split(".", 1)[0]
    if mod == "torch":
        return "torch"
    if mod in ("jax", "jaxlib"):
        return "jax"
    for attr_name in ("coords", "n_atoms", "device"):
        child = getattr(obj, attr_name, None)
        if child is not None and child is not obj:
            found = backend_name_for_object(child)
            if found is not None:
                return found
    return None


def backend_for_array(arr: Any) -> Backend:
    return get_runtime(backend_name_for_object(arr))


backend_for_pose = backend_for_array
backend_for_device = backend_for_array


def to_numpy(arr: Any, dtype: Any = None) -> np.ndarray:
    """Convert any host, Torch, or JAX array to NumPy without importing them."""
    if isinstance(arr, np.ndarray):
        return (
            arr
            if dtype is None or arr.dtype == np.dtype(dtype)
            else np.asarray(arr, dtype=dtype)
        )
    name = backend_name_for_object(arr)
    out = get_runtime(name).to_numpy(arr) if name is not None else np.asarray(arr)
    return out if dtype is None else np.asarray(out, dtype=dtype)


def register_pytree_class(
    cls: type,
    flatten_fn: Callable[..., Any],
    unflatten_fn: Callable[..., Any],
) -> type:
    """Record a framework-free pytree spec; JAX registers it lazily on import."""
    cls._pytree_spec = (flatten_fn, unflatten_fn)
    spec = (cls, flatten_fn, unflatten_fn)
    with _LOCK:
        _PYTREE_SPECS.append(spec)
        hooks = tuple(_PYTREE_HOOKS)
    for hook in hooks:
        hook(*spec)
    return cls


def register_pytree_hook(
    hook: Callable[[type, Callable[..., Any], Callable[..., Any]], None],
) -> None:
    """Called by ``tmol_jax._backend`` to bind all past and future pytree specs."""
    with _LOCK:
        if hook in _PYTREE_HOOKS:
            return
        _PYTREE_HOOKS.append(hook)
        specs = tuple(_PYTREE_SPECS)
    for spec in specs:
        hook(*spec)
