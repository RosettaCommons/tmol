"""JAX implementation of the shared ``tmol_core.runtime.Backend`` adapter."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.runtime import (
    Backend,
    lazy_method,
    register_backend,
    register_pytree_hook,
)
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


class JaxBackend(Backend):
    """Thin JAX runtime adapter for shared ``tmol_core`` containers & workflows."""

    name = "jax"
    is_mutable = False
    idx_dtype = jnp.int32
    _dtypes = _JAX_DTYPES
    _score_type_module = "tmol_jax.score"
    _param_db_module = "tmol_jax.database"
    _restype_set_module = "tmol_jax.chemical.restypes"

    resolve_device = staticmethod(_jax_resolve_device)
    synchronize = staticmethod(lambda device=None: jax.effects_barrier())
    is_array = staticmethod(
        lambda value: isinstance(value, (jax.Array, jax.core.Tracer))
    )
    is_tracer = staticmethod(lambda value: isinstance(value, jax.core.Tracer))
    is_float_dtype = staticmethod(
        lambda arr: bool(jnp.issubdtype(arr.dtype, jnp.floating))
    )
    is_bool_dtype = staticmethod(lambda arr: arr.dtype == jnp.bool_)
    to_numpy = staticmethod(np.asarray)
    cast = staticmethod(
        lambda arr, dtype: arr if arr.dtype == dtype else arr.astype(dtype)
    )
    clone = staticmethod(lambda arr: jnp.array(arr, copy=True))
    concatenate = staticmethod(
        lambda arrays, axis=0: jnp.concatenate(tuple(arrays), axis=axis)
    )
    stack = staticmethod(lambda arrays, axis=0: jnp.stack(tuple(arrays), axis=axis))
    pad = staticmethod(
        lambda arr, pad_width, value=0: jnp.pad(arr, pad_width, constant_values=value)
    )
    tile = staticmethod(jnp.tile)
    repeat_interleave = staticmethod(
        lambda arr, repeats, axis=None: jnp.repeat(arr, repeats, axis=axis)
    )
    broadcast_to = staticmethod(jnp.broadcast_to)
    clip_min = staticmethod(jnp.maximum)
    where = staticmethod(jnp.where)
    amin = staticmethod(jnp.amin)
    cross = staticmethod(jnp.cross)
    atan2 = staticmethod(jnp.arctan2)
    sin = staticmethod(jnp.sin)
    sqrt = staticmethod(jnp.sqrt)
    sigmoid = staticmethod(jax.nn.sigmoid)
    softmax = staticmethod(jax.nn.softmax)
    sum = staticmethod(
        lambda arr, axis=None: jnp.sum(arr) if axis is None else jnp.sum(arr, axis=axis)
    )
    any = staticmethod(
        lambda arr, axis=None: jnp.any(arr) if axis is None else jnp.any(arr, axis=axis)
    )
    isfinite = staticmethod(jnp.isfinite)
    argsort = staticmethod(
        lambda arr, axis=-1, *, stable=True: jnp.argsort(arr, axis=axis, stable=stable)
    )
    take_along_axis = staticmethod(jnp.take_along_axis)
    nonzero_flat = staticmethod(jnp.flatnonzero)
    scatter_set = staticmethod(lambda arr, indices, values: arr.at[indices].set(values))
    scatter_add = staticmethod(lambda arr, indices, values: arr.at[indices].add(values))
    cumsum = staticmethod(lambda arr, axis=0: jnp.cumsum(arr, axis=axis))

    def device_of(self, arr: Any) -> jax.Device:
        if isinstance(arr, jax.Array) and not isinstance(arr, jax.core.Tracer):
            return arr.device
        return self.resolve_device(None)

    def device_kind(self, device: Any) -> str:
        plat = self.resolve_device(device).platform
        return "cuda" if plat == "gpu" else plat

    def same_device(self, *named: tuple[str, Any]) -> jax.Device:
        found = [
            (label, self.resolve_device(dev))
            for label, item in named
            if item is not None and not isinstance(item, jax.core.Tracer)
            for dev in (getattr(item, "device", item),)
            if isinstance(dev, (jax.Device, str))
        ]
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

    def check_float64_allowed(self) -> None:
        if not jax.config.x64_enabled:
            raise ValueError("float64 coordinates require jax_enable_x64=True")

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

    def to_device(self, arr: Any, device: Any) -> jax.Array:
        return jax.device_put(arr, self.resolve_device(device))

    def zeros(self, shape, *, dtype, device):
        with self.device_scope(device):
            return jnp.zeros(shape, dtype=dtype)

    def ones(self, shape, *, dtype, device):
        with self.device_scope(device):
            return jnp.ones(shape, dtype=dtype)

    def full(self, shape, fill_value, *, dtype, device):
        with self.device_scope(device):
            return jnp.full(shape, fill_value, dtype=dtype)

    def empty(self, shape, *, dtype, device):
        with self.device_scope(device):
            return jnp.empty(shape, dtype=dtype)

    def arange(self, start, stop=None, *, dtype, device):
        with self.device_scope(device):
            return (
                jnp.arange(start, dtype=dtype)
                if stop is None
                else jnp.arange(start, stop, dtype=dtype)
            )

    def nonzero_tuple(self, mask: Any) -> tuple[jax.Array, ...]:
        dev = self.device_of(mask)
        return tuple(
            jax.device_put(np.asarray(a, dtype=np.int32), dev)
            for a in np.nonzero(np.asarray(mask))
        )

    def coord_dihedrals(self, p0, p1, p2, p3, *, output_dtype=None):
        from tmol_jax.score.constraint import torsion

        with jax.enable_x64(), self.device_scope(self.device_of(p0)):
            measured = torsion(jnp.stack((p0, p1, p2, p3), axis=-2).astype(jnp.float64))
            return measured if output_dtype is None else measured.astype(output_dtype)

    def inverse_kinematics_cpu(self, *arrays: np.ndarray) -> np.ndarray:
        from tmol_jax.kinematics.pose import NativePosePlanner

        return NativePosePlanner().inverse_kinematics(*arrays)

    def beta2016_score_function(self, *, param_db=None, device=None):
        from tmol_jax.score import beta2016_score_function

        return beta2016_score_function(param_db=param_db)

    def dunbrack_sampler(self, param_db, *, device=None):
        from tmol_jax.pack.samplers import DunbrackChiSampler

        return DunbrackChiSampler.from_database(param_db)

    def add_conjugated_group_sampler(self, task, pose_stack, sampler=None, exclude=()):
        from tmol_jax.pack.samplers import add_conjugated_group_sampler

        return add_conjugated_group_sampler(task, sampler=sampler, exclude=exclude)

    def pack_fill_dofs(self, kind: str, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "JAX build_rotamers does not use fill_dofs_for_samples"
        )

    def na_sampler(self, param_db, *, device=None):
        from tmol_jax.pack import NaChiRotamerSampler

        return NaChiRotamerSampler.from_database(param_db)

    def prepare_ligands_from_smiles(self, smiles, *, param_db=None):
        from tmol_core.ligand._preparation import _prepare_ligands_from_smiles
        from tmol_jax.ligand._execution import with_jax_execution

        return with_jax_execution(_prepare_ligands_from_smiles)(
            smiles, param_db=param_db
        )

    def packed_block_types_for_db(self, restype_set, *, device=None, default_db=False):
        from tmol_jax.io.structure import default_packed_block_types
        from tmol_jax.pose import PackedBlockTypes

        dev = self.resolve_device(device)
        with self.device_scope(dev):
            if default_db:
                return default_packed_block_types(dev)
            return PackedBlockTypes.from_restypes(
                restype_set.chem_db, restype_set.residue_types
            )

    def canonical_ordering_cls(self) -> type:
        from tmol_jax.io.structure import CanonicalOrdering

        return CanonicalOrdering

    pack_rotamers = lazy_method("tmol_jax.pack.packing", "pack_rotamers")
    apply_torsion_deltas = lazy_method(
        "tmol_jax.kinematics.pose", "_apply_torsion_deltas"
    )
    pose_stack_from_atom_array = lazy_method(
        "tmol_jax.io.structure", "pose_stack_from_atom_array"
    )
    canonical_ordering_default = lazy_method(
        "tmol_jax.io.structure", "default_canonical_ordering"
    )

    def run_relax_cartesian_min(
        self, minimizer, pose_stack, sfxn, *, rtol=None, verbose=False
    ):
        from tmol_jax.optimization import run_cart_min

        options = dict(minimizer.options)
        if minimizer.max_iter is not None:
            options.setdefault("max_iter", minimizer.max_iter)
        if options.get("optimizer", "armijo") != "strong_wolfe" and rtol is not None:
            options["optimizer_kwargs"] = {
                **(options.pop("optimizer_kwargs", {}) or {}),
                "rtol": rtol,
            }
        return run_cart_min(
            pose_stack,
            sfxn,
            minimizer.move_map.coord_mask,
            verbose=verbose,
            cuda_graph=minimizer.cuda_graph,
            **options,
        )

    def run_relax_kinematic_min(
        self, minimizer, pose_stack, sfxn, *, rtol=None, verbose=False
    ):
        from tmol_core.kinematics.fold_forest import FoldForest
        from tmol_core.relax import (
            KINEMATIC_RELAX_LBFGS_OPTIONS,
            default_kinematic_relax_args,
        )
        from tmol_jax.kinematics import MoveMap as JaxMoveMap
        from tmol_jax.optimization import run_kin_min

        move_map, fold_forest = default_kinematic_relax_args(
            pose_stack,
            minimizer.move_map,
            minimizer.fold_forest,
            JaxMoveMap,
            FoldForest,
        )
        options = dict(minimizer.options)
        if options.get("optimizer", "armijo") != "strong_wolfe":
            conv = {
                **KINEMATIC_RELAX_LBFGS_OPTIONS,
                **(options.pop("optimizer_kwargs", {}) or {}),
            }
            if rtol is not None:
                conv["rtol"] = rtol
            options["optimizer_kwargs"] = conv
        return run_kin_min(
            pose_stack,
            sfxn,
            fold_forest,
            move_map,
            verbose=verbose,
            cuda_graph=minimizer.cuda_graph,
            **options,
        )


register_pytree_hook(lambda cls, f, u: jax.tree_util.register_pytree_node(cls, f, u))
register_backend("jax", JaxBackend)
