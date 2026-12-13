"""JAX implementation of the shared ``tmol_core.runtime.Backend`` protocol."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.runtime import register_backend, register_pytree_hook
from tmol_jax._ffi import resolve_device as _jax_resolve_device

_JAX_DTYPES = {
    "float32": jnp.float32,
    "float64": jnp.float64,
    "int32": jnp.int32,
    "int64": jnp.int64,
    "int8": jnp.int8,
    "uint8": jnp.uint8,
    "bool": jnp.bool_,
}


class JaxBackend:
    """Thin JAX runtime adapter for shared ``tmol_core`` containers & workflows."""

    name = "jax"
    is_mutable = False
    idx_dtype = jnp.int32

    def resolve_device(self, device: Any = None) -> jax.Device:
        return _jax_resolve_device(device)

    def device_of(self, arr: Any) -> jax.Device:
        if isinstance(arr, jax.Array) and not isinstance(arr, jax.core.Tracer):
            return arr.device
        return self.resolve_device(None)

    def device_kind(self, device: Any) -> str:
        plat = self.resolve_device(device).platform
        return "cuda" if plat == "gpu" else plat

    def same_device(self, *named: tuple[str, Any]) -> jax.Device:
        found: list[tuple[str, jax.Device]] = []
        for label, item in named:
            if item is None:
                continue
            if isinstance(item, jax.core.Tracer):
                continue
            dev = getattr(item, "device", item)
            if isinstance(dev, jax.Device) or isinstance(dev, str):
                found.append((label, self.resolve_device(dev)))
        if not found:
            return self.resolve_device(None)
        first_label, first_dev = found[0]
        for label, dev in found[1:]:
            if dev != first_dev:
                raise ValueError(
                    f"Expected {first_label} ({first_dev}) and {label} ({dev}) on the same device"
                )
        return first_dev

    def device_scope(self, device: Any):
        return jax.default_device(self.resolve_device(device))

    def synchronize(self, device: Any = None) -> None:
        jax.effects_barrier()

    def is_array(self, value: Any) -> bool:
        return isinstance(value, (jax.Array, jax.core.Tracer))

    def is_tracer(self, value: Any) -> bool:
        return isinstance(value, jax.core.Tracer)

    def default_param_db(self):
        from tmol_jax.database import ParameterDatabase

        return ParameterDatabase.get_default()

    def check_float64_allowed(self) -> None:
        if not jax.config.x64_enabled:
            raise ValueError("float64 coordinates require jax_enable_x64=True")

    def is_float_dtype(self, arr: Any) -> bool:
        return bool(jnp.issubdtype(arr.dtype, jnp.floating))

    def is_bool_dtype(self, arr: Any) -> bool:
        return arr.dtype == jnp.bool_

    def dtype(self, name: str):
        return _JAX_DTYPES[name]

    def from_numpy(
        self, arr: Any, *, device: Any = None, dtype: Any = None
    ) -> jax.Array:
        dev = self.resolve_device(device)
        if isinstance(arr, (jax.Array, jax.core.Tracer)):
            out = arr if dtype is None or arr.dtype == dtype else arr.astype(dtype)
            return (
                out
                if isinstance(out, jax.core.Tracer) or out.device == dev
                else jax.device_put(out, dev)
            )
        np_arr = np.asarray(arr)
        if dtype is not None and np_arr.dtype != np.dtype(dtype):
            np_arr = np_arr.astype(dtype, copy=False)
        return jax.device_put(np_arr, dev)

    def to_numpy(self, arr: Any) -> np.ndarray:
        return np.asarray(arr)

    def to_device(self, arr: Any, device: Any) -> jax.Array:
        return jax.device_put(arr, self.resolve_device(device))

    def cast(self, arr: Any, dtype: Any) -> jax.Array:
        return arr if arr.dtype == dtype else arr.astype(dtype)

    def clone(self, arr: Any) -> jax.Array:
        return jnp.array(arr, copy=True)

    def detach(self, arr: Any) -> Any:
        return arr

    def zeros(self, shape: tuple[int, ...], *, dtype: Any, device: Any) -> jax.Array:
        with self.device_scope(device):
            return jnp.zeros(shape, dtype=dtype)

    def ones(self, shape: tuple[int, ...], *, dtype: Any, device: Any) -> jax.Array:
        with self.device_scope(device):
            return jnp.ones(shape, dtype=dtype)

    def full(
        self, shape: tuple[int, ...], fill_value: Any, *, dtype: Any, device: Any
    ) -> jax.Array:
        with self.device_scope(device):
            return jnp.full(shape, fill_value, dtype=dtype)

    def empty(self, shape: tuple[int, ...], *, dtype: Any, device: Any) -> jax.Array:
        with self.device_scope(device):
            return jnp.empty(shape, dtype=dtype)

    def arange(
        self, start: int, stop: int | None = None, *, dtype: Any, device: Any
    ) -> jax.Array:
        with self.device_scope(device):
            if stop is None:
                return jnp.arange(start, dtype=dtype)
            return jnp.arange(start, stop, dtype=dtype)

    def concatenate(self, arrays: Any, axis: int = 0) -> jax.Array:
        return jnp.concatenate(tuple(arrays), axis=axis)

    def stack(self, arrays: Any, axis: int = 0) -> jax.Array:
        return jnp.stack(tuple(arrays), axis=axis)

    def pad(self, arr: Any, pad_width: Any, value: Any = 0) -> jax.Array:
        return jnp.pad(arr, pad_width, constant_values=value)

    def tile(self, arr: Any, reps: Any) -> jax.Array:
        return jnp.tile(arr, reps)

    def repeat_interleave(
        self, arr: Any, repeats: Any, axis: int | None = None
    ) -> jax.Array:
        return jnp.repeat(arr, repeats, axis=axis)

    def broadcast_to(self, arr: Any, shape: tuple[int, ...]) -> jax.Array:
        return jnp.broadcast_to(arr, shape)

    def clip_min(self, arr: Any, minimum: Any) -> jax.Array:
        return jnp.maximum(arr, minimum)

    def where(self, cond: Any, x: Any, y: Any) -> jax.Array:
        return jnp.where(cond, x, y)

    def sum(self, arr: Any, axis: int | None = None) -> jax.Array:
        return jnp.sum(arr) if axis is None else jnp.sum(arr, axis=axis)

    def any(self, arr: Any, axis: int | None = None) -> jax.Array:
        return jnp.any(arr) if axis is None else jnp.any(arr, axis=axis)

    def all(self, arr: Any, axis: int | None = None) -> jax.Array:
        return jnp.all(arr) if axis is None else jnp.all(arr, axis=axis)

    def isfinite(self, arr: Any) -> jax.Array:
        return jnp.isfinite(arr)

    def equal(self, left: Any, right: Any) -> bool:
        return bool(np.array_equal(np.asarray(left), np.asarray(right)))

    def argsort(self, arr: Any, axis: int = -1, *, stable: bool = True) -> jax.Array:
        return jnp.argsort(arr, axis=axis, stable=stable)

    def take_along_axis(self, arr: Any, indices: Any, axis: int = -1) -> jax.Array:
        return jnp.take_along_axis(arr, indices, axis=axis)

    def nonzero_flat(self, mask: Any) -> jax.Array:
        return jnp.flatnonzero(mask)

    def nonzero_tuple(self, mask: Any) -> tuple[jax.Array, ...]:
        dev = self.device_of(mask)
        return tuple(
            jax.device_put(np.asarray(a, dtype=np.int32), dev)
            for a in np.nonzero(np.asarray(mask))
        )

    def scatter_set(self, arr: Any, indices: Any, values: Any) -> jax.Array:
        return arr.at[indices].set(values)

    def scatter_add(self, arr: Any, indices: Any, values: Any) -> jax.Array:
        return arr.at[indices].add(values)

    def cumsum(self, arr: Any, axis: int = 0) -> jax.Array:
        return jnp.cumsum(arr, axis=axis)

    def exclusive_cumsum2d(self, arr: Any) -> jax.Array:
        return jnp.cumsum(arr, axis=1, dtype=jnp.int32) - arr

    def coord_dihedrals(
        self, p0: Any, p1: Any, p2: Any, p3: Any, *, output_dtype: Any = None
    ) -> jax.Array:
        from tmol_jax.score.constraint import torsion

        dev = self.device_of(p0)
        with jax.enable_x64(), self.device_scope(dev):
            atoms = jnp.stack((p0, p1, p2, p3), axis=-2).astype(jnp.float64)
            measured = torsion(atoms)
            if output_dtype is not None:
                measured = measured.astype(output_dtype)
            return measured

    def fit_bspline_coefficients(self, values: np.ndarray) -> np.ndarray:
        from tmol_jax.score._native import fit_bspline_coefficients

        return fit_bspline_coefficients(values)

    def beta2016_score_function(
        self, *, param_db: Any = None, device: Any = None
    ) -> Any:
        from tmol_jax.score import beta2016_score_function

        return beta2016_score_function(param_db=param_db)

    def pack_rotamers(
        self, pose_stack: Any, sfxn: Any, task: Any, *, seed: int | None = None, **kw
    ) -> Any:
        from tmol_jax.pack.packing import pack_rotamers

        return pack_rotamers(pose_stack, sfxn, task, seed=seed, **kw)

    def dunbrack_sampler(self, param_db: Any, *, device: Any = None) -> Any:
        from tmol_jax.pack.samplers import DunbrackChiSampler

        return DunbrackChiSampler.from_database(param_db)

    def add_conjugated_group_sampler(
        self, task: Any, pose_stack: Any, sampler: Any = None, exclude: Any = ()
    ) -> Any:
        from tmol_jax.pack.samplers import add_conjugated_group_sampler

        return add_conjugated_group_sampler(task, sampler=sampler, exclude=exclude)

    def pack_fill_dofs(self, kind: str, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "JAX build_rotamers does not use fill_dofs_for_samples"
        )

    def opth_score_function(self, param_db: Any, *, device: Any = None) -> Any:
        from tmol_core.pack.input_completion import opth_score_function_from
        from tmol_jax.score import ScoreType, beta2016_score_function

        return opth_score_function_from(beta2016_score_function, ScoreType, param_db)

    def na_sampler(self, param_db: Any, *, device: Any = None) -> Any:
        from tmol_jax.pack import NaChiRotamerSampler

        return NaChiRotamerSampler.from_database(param_db)

    def prepare_ligands_from_smiles(self, smiles: Any, *, param_db: Any = None) -> Any:
        from tmol_core.ligand._preparation import _prepare_ligands_from_smiles
        from tmol_jax.ligand._execution import with_jax_execution

        return with_jax_execution(_prepare_ligands_from_smiles)(
            smiles, param_db=param_db
        )

    def restype_set_for_db(self, param_db: Any) -> Any:
        from tmol_jax.chemical.restypes import ResidueTypeSet
        from tmol_jax.database import ParameterDatabase

        if param_db is ParameterDatabase.get_default():
            return ResidueTypeSet.get_default()
        return ResidueTypeSet.from_database(param_db.chemical)

    def packed_block_types_for_db(
        self, restype_set: Any, *, device: Any = None, default_db: bool = False
    ) -> Any:
        from tmol_jax.io.structure import default_packed_block_types
        from tmol_jax.pose import PackedBlockTypes

        dev = self.resolve_device(device)
        with self.device_scope(dev):
            if default_db:
                return default_packed_block_types(dev)
            return PackedBlockTypes.from_restypes(
                restype_set.chem_db, restype_set.residue_types
            )

    def apply_torsion_deltas(self, pose_stack: Any, requests: Any, deltas: Any) -> Any:
        from tmol_jax.kinematics.pose import _apply_torsion_deltas

        return _apply_torsion_deltas(pose_stack, requests, deltas)

    def pose_stack_from_atom_array(
        self, array: Any, *, device: Any = None, **kwargs: Any
    ) -> Any:
        from tmol_jax.io.structure import pose_stack_from_atom_array

        return pose_stack_from_atom_array(array, device=device, **kwargs)

    def canonical_ordering_default(self) -> Any:
        from tmol_jax.io.structure import default_canonical_ordering

        return default_canonical_ordering()

    def canonical_ordering_cls(self) -> type:
        from tmol_jax.io.structure import CanonicalOrdering

        return CanonicalOrdering

    def minimize_proton_chis(self, pose_stack: Any, sfxn: Any) -> Any:
        from tmol_jax.io.pose_stack_construction import minimize_proton_chis

        return minimize_proton_chis(pose_stack, sfxn)


_INSTANCE = JaxBackend()


def get_jax_backend() -> JaxBackend:
    return _INSTANCE


def _register_jax_pytree(cls, flatten_fn, unflatten_fn) -> None:
    jax.tree_util.register_pytree_node(cls, flatten_fn, unflatten_fn)


register_backend("jax", get_jax_backend)
register_pytree_hook(_register_jax_pytree)
