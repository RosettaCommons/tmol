"""Framework-free Backend protocol and runtime registry for tmol_core.

This module imports neither ``torch`` nor ``jax``. Backends register lazily
on demand, and shared container classes can declare JAX pytree specs here
without importing JAX.
"""

from __future__ import annotations

from importlib import import_module
import threading
from typing import Any, Callable, Protocol, runtime_checkable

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

_DEFAULT_MODULES = {
    "torch": ("tmol._backend", "get_torch_backend"),
    "jax": ("tmol_jax._backend", "get_jax_backend"),
}


@runtime_checkable
class Backend(Protocol):
    """Minimal tensor, device, and native-capability protocol."""

    name: str
    is_mutable: bool
    idx_dtype: DType

    def resolve_device(self, device: Device = None) -> Device:
        pass

    def device_of(self, arr: Array) -> Device:
        pass

    def device_kind(self, device: Device) -> str:
        pass

    def same_device(self, *named: tuple[str, Any]) -> Device:
        pass

    def device_scope(self, device: Device) -> Any:
        pass

    def synchronize(self, device: Device = None) -> None:
        pass

    def is_array(self, value: Any) -> bool:
        pass

    def is_tracer(self, value: Any) -> bool:
        pass

    def default_param_db(self) -> Any:
        pass

    def check_float64_allowed(self) -> None:
        pass

    def is_float_dtype(self, arr: Array) -> bool:
        pass

    def is_bool_dtype(self, arr: Array) -> bool:
        pass

    def dtype(self, name: str) -> DType:
        pass

    def from_numpy(
        self, arr: Any, *, device: Device = None, dtype: DType = None
    ) -> Array:
        pass

    def to_numpy(self, arr: Array) -> np.ndarray:
        pass

    def to_device(self, arr: Array, device: Device) -> Array:
        pass

    def cast(self, arr: Array, dtype: DType) -> Array:
        pass

    def clone(self, arr: Array) -> Array:
        pass

    def detach(self, arr: Array) -> Array:
        pass

    def zeros(self, shape: tuple[int, ...], *, dtype: DType, device: Device) -> Array:
        pass

    def ones(self, shape: tuple[int, ...], *, dtype: DType, device: Device) -> Array:
        pass

    def full(
        self, shape: tuple[int, ...], fill_value: Any, *, dtype: DType, device: Device
    ) -> Array:
        pass

    def empty(self, shape: tuple[int, ...], *, dtype: DType, device: Device) -> Array:
        pass

    def arange(
        self, start: int, stop: int | None = None, *, dtype: DType, device: Device
    ) -> Array:
        pass

    def concatenate(self, arrays: Any, axis: int = 0) -> Array:
        pass

    def stack(self, arrays: Any, axis: int = 0) -> Array:
        pass

    def pad(self, arr: Array, pad_width: Any, value: Any = 0) -> Array:
        pass

    def tile(self, arr: Array, reps: Any) -> Array:
        pass

    def repeat_interleave(
        self, arr: Array, repeats: Any, axis: int | None = None
    ) -> Array:
        pass

    def broadcast_to(self, arr: Array, shape: tuple[int, ...]) -> Array:
        pass

    def clip_min(self, arr: Array, minimum: Any) -> Array:
        pass

    def where(self, cond: Array, x: Any, y: Any) -> Array:
        pass

    def sum(self, arr: Array, axis: int | None = None) -> Array:
        pass

    def any(self, arr: Array, axis: int | None = None) -> Array:
        pass

    def all(self, arr: Array, axis: int | None = None) -> Array:
        pass

    def isfinite(self, arr: Array) -> Array:
        pass

    def equal(self, left: Array, right: Array) -> bool:
        pass

    def argsort(self, arr: Array, axis: int = -1, *, stable: bool = True) -> Array:
        pass

    def take_along_axis(self, arr: Array, indices: Array, axis: int = -1) -> Array:
        pass

    def nonzero_flat(self, mask: Array) -> Array:
        pass

    def nonzero_tuple(self, mask: Array) -> tuple[Array, ...]:
        pass

    def scatter_set(self, arr: Array, indices: Any, values: Any) -> Array:
        pass

    def scatter_add(self, arr: Array, indices: Any, values: Any) -> Array:
        pass

    def cumsum(self, arr: Array, axis: int = 0) -> Array:
        pass

    def exclusive_cumsum2d(self, arr: Array) -> Array:
        pass

    def coord_dihedrals(
        self, p0: Array, p1: Array, p2: Array, p3: Array, *, output_dtype: DType = None
    ) -> Array:
        pass

    def fit_bspline_coefficients(self, values: np.ndarray) -> np.ndarray:
        pass

    def beta2016_score_function(
        self, *, param_db: Any = None, device: Device = None
    ) -> Any:
        pass

    def pack_rotamers(
        self,
        pose_stack: Any,
        sfxn: Any,
        task: Any,
        *,
        seed: int | None = None,
        **kwargs: Any,
    ) -> Any:
        pass

    def dunbrack_sampler(self, param_db: Any, *, device: Device = None) -> Any:
        pass

    def add_conjugated_group_sampler(
        self, task: Any, pose_stack: Any, sampler: Any = None, exclude: Any = ()
    ) -> Any:
        pass

    def pack_fill_dofs(self, kind: str, *args: Any, **kwargs: Any) -> None:
        pass

    def opth_score_function(self, param_db: Any, *, device: Device = None) -> Any:
        pass

    def na_sampler(self, param_db: Any, *, device: Device = None) -> Any:
        pass

    def prepare_ligands_from_smiles(self, smiles: Any, *, param_db: Any = None) -> Any:
        pass

    def restype_set_for_db(self, param_db: Any) -> Any:
        pass

    def packed_block_types_for_db(
        self, restype_set: Any, *, device: Device = None, default_db: bool = False
    ) -> Any:
        pass

    def apply_torsion_deltas(self, pose_stack: Any, requests: Any, deltas: Any) -> Any:
        pass

    def pose_stack_from_atom_array(
        self, array: Any, *, device: Device = None, **kwargs: Any
    ) -> Any:
        pass

    def canonical_ordering_default(self) -> Any:
        pass

    def canonical_ordering_cls(self) -> type:
        pass

    def minimize_proton_chis(self, pose_stack: Any, sfxn: Any) -> Any:
        pass


def register_backend(name: str, factory: Callable[[], Backend]) -> None:
    """Register a backend factory under ``'torch'`` or ``'jax'``."""
    with _LOCK:
        _FACTORIES[name] = factory
        _INSTANCES.pop(name, None)


def get_runtime(name: str | None = None) -> Backend:
    """Return the singleton :class:`Backend` for ``name`` (or active backend)."""
    target = active_backend() if name is None else name
    with _LOCK:
        inst = _INSTANCES.get(target)
        if inst is not None:
            return inst
        factory = _FACTORIES.get(target)
    if factory is None:
        spec = _DEFAULT_MODULES.get(target)
        if spec is None:
            raise ValueError(f"unknown TMol runtime backend: {target!r}")
        mod = import_module(spec[0])
        factory = getattr(mod, spec[1])
    inst = factory()
    with _LOCK:
        _INSTANCES.setdefault(target, inst)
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
    """Return the :class:`Backend` owning ``arr``, falling back to active backend."""
    return get_runtime(backend_name_for_object(arr))


def backend_for_pose(pose: Any) -> Backend:
    """Return the :class:`Backend` owning ``pose``."""
    return get_runtime(backend_name_for_object(pose))


def backend_for_device(device: Any) -> Backend:
    """Return the :class:`Backend` owning ``device`` (or active backend for strings/None)."""
    return get_runtime(backend_name_for_object(device))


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
