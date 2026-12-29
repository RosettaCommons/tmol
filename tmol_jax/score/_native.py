"""Versioned Torch-free native registration and coordinate differentiation."""

import ctypes
from functools import lru_cache
from importlib import import_module
import math
import threading
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.scoring.na_torsion_params import NA_SCALAR_ATTRIBUTE_FIELDS

ABI_VERSION = 17
# Native DLPack code order matches ffi_dtypes in xla_bridge.hh.
_NATIVE_DTYPES = ("float32", "float64", "int32", "int64", "int8", "uint8", "bool")


@lru_cache(maxsize=1)
def libraries():
    """Retain loaded adapters for the lifetime of their registered symbols."""
    try:
        package = import_module("tmol_jax_native")
    except ImportError:
        return {}
    loaded = {}
    for platform in ("cpu", "cuda"):
        path = package.library_path(platform)
        if path is None:
            continue
        library = ctypes.CDLL(str(path))
        try:
            marker = library.tmol_jax_native_abi_version
        except AttributeError as error:
            raise RuntimeError(
                "tmol-jax-native has no ABI marker; rebuild it"
            ) from error
        marker.argtypes, marker.restype = [], ctypes.c_int
        version = marker()
        if version != ABI_VERSION:
            raise RuntimeError(
                f"tmol-jax-native ABI mismatch for {platform}: expected {ABI_VERSION}, "
                f"got {version}. Rebuild and reinstall all three JAX wheels together."
            )
        loaded[platform] = library
    return loaded


def native_symbol(platform, symbol, *, missing_message=None):
    """Report missing libraries and symbols consistently across native callers."""
    library = libraries().get(platform)
    if library is None:
        raise RuntimeError(
            missing_message or f"{symbol} requires tmol-jax-native {platform} support"
        )
    try:
        return getattr(library, symbol)
    except AttributeError as error:
        raise RuntimeError(
            missing_message or f"tmol-jax-native lacks {symbol}; rebuild it"
        ) from error


def cfunc(platform, symbol, argtypes, restype, *, missing_message=None):
    """Look up and bind a ctypes function on a loaded native adapter."""
    fn = native_symbol(platform, symbol, missing_message=missing_message)
    fn.argtypes, fn.restype = list(argtypes), restype
    return fn


@lru_cache(maxsize=None)
def register(target):
    platforms = tuple(libraries())
    if not platforms:
        raise RuntimeError(
            f"{target} requires tmol-jax-native; build and install the native adapter"
        )
    for plat in platforms:
        symbol = native_symbol(plat, target)
        jax.ffi.register_ffi_target(
            target,
            jax.ffi.pycapsule(symbol),
            platform=plat.upper() if plat == "cuda" else plat,
        )
    return platforms


def ffi_call(target, outputs, *, aliases=None):
    """Register the final target after selecting weights and precision."""
    register(target)
    return jax.ffi.ffi_call(
        target, outputs, input_output_aliases=aliases, vmap_method="sequential"
    )


class PreciseTermState(NamedTuple):
    parameters: tuple
    precise_gradient: bool = False
    reach: float | None = None


jax.tree_util.register_pytree_node(
    PreciseTermState,
    lambda state: ((state.parameters,), (state.precise_gradient, state.reach)),
    lambda metadata, children: PreciseTermState(children[0], *metadata),
)


def cast_float_params(params, dtype):
    """Match floating tables to coordinate precision in eager and traced calls."""
    return tuple(
        (
            p.astype(dtype)
            if p.dtype != dtype and jnp.issubdtype(p.dtype, jnp.floating)
            else p
        )
        for p in params
    )


def fixed_params(params, dtype):
    """Only coordinates carry derivatives."""
    return jax.lax.stop_gradient(cast_float_params(params, dtype))


def _workspace_spec(size):
    return jax.ShapeDtypeStruct((int(size),), np.uint8)


def coordinate_energy(
    target,
    coords,
    parameters,
    *,
    channels=1,
    always_gradient=False,
    attributes=None,
    workspace_bytes=None,
):
    """First coordinate derivative from the common analytic native kernels."""
    if coords.dtype not in (jnp.float32, jnp.float64):
        raise TypeError(
            "native molecular scoring requires float32 or float64 coordinates"
        )
    prefix = () if channels == 1 else (channels,)
    shape = jax.ShapeDtypeStruct(prefix + coords.shape[:1], coords.dtype)

    def evaluate(x, args, derivative):
        results = (shape,)
        if derivative:
            results += (jax.ShapeDtypeStruct(prefix + x.shape, x.dtype),)
        if workspace_bytes is not None:
            size = (
                workspace_bytes[derivative]
                if isinstance(workspace_bytes, tuple)
                else workspace_bytes
            )
            results += (_workspace_spec(size),)
        outputs = ffi_call(target, results if len(results) > 1 else shape)(
            x, *args, **(attributes or {})
        )
        if len(results) == 1:
            return outputs, None
        return outputs[0], outputs[1] if derivative else None

    @jax.custom_jvp
    def energy(x, *args):
        return evaluate(x, args, always_gradient)[0]

    @energy.defjvp
    def energy_jvp(primals, tangents):
        value, gradient = evaluate(primals[0], primals[1:], True)
        return value, jnp.sum(gradient * tangents[0], axis=(-2, -1))

    return energy(coords, *fixed_params(parameters, coords.dtype))


def precise_coordinate_energy(
    target,
    coords,
    parameters,
    *,
    precise=False,
    channels=1,
    workspace_target=None,
    dimensions=None,
    precise_dimensions=None,
    attributes=None,
    always_gradient=False,
):
    """Evaluate a native energy kernel with optional float32 GPU wide accumulation."""
    if precise and coords.dtype == jnp.float32:
        target += "_precise"
        workspace_target = target
        if precise_dimensions is not None:
            dimensions = precise_dimensions
    sizes = (
        workspace_sizes(
            workspace_target or target, dimensions, coords.dtype.itemsize * 8
        )
        if dimensions is not None
        else None
    )
    return coordinate_energy(
        target,
        coords,
        parameters,
        channels=channels,
        always_gradient=always_gradient,
        attributes=attributes,
        workspace_bytes=sizes,
    )


def pose_arguments(pose):
    """Flattened coordinate offsets and pose/block indices for native kernels."""
    pose = pose._snapshot_host_topology()
    return pose._cached("native_pose_arguments", lambda: _pose_arguments(pose))


def _pose_arguments(pose):
    bti = np.asarray(pose.block_type_ind)
    poses, blocks = bti.shape
    first = np.where(
        bti >= 0, np.arange(poses * blocks, dtype=np.int32).reshape(poses, blocks), -1
    )
    offsets = np.asarray(pose.block_coord_offset) + (
        np.arange(poses, dtype=np.int32)[:, None] * pose.coords.shape[1]
    )
    return jax.device_put(
        (
            offsets.reshape(-1),
            first,
            pose.block_type_ind,
            pose.inter_residue_connections,
        ),
        device=pose.coords.device,
    )


def _pad_axis1(arr, width, fill=-1):
    if arr.shape[1] >= width:
        return arr
    pad = [(0, 0)] * arr.ndim
    pad[1] = (0, width - arr.shape[1])
    return np.pad(arr, pad, constant_values=fill)


def bonded_pose_arguments(pose, pbt):
    """Runtime layout and common connection paths for whole-pose kernels."""
    paths = pbt.atom_paths_from_conn
    if paths is None:
        from tmol_core.chemical.packed import PackedBlockTypesData

        paths = jax.device_put(
            _pad_axis1(
                PackedBlockTypesData.join_atom_paths_from_conn(pbt.active_block_types),
                pbt.max_n_conn,
            ),
            device=pose.coords.device,
        )
    return (*pose_arguments(pose), paths)


def atom_downstream_of_conn(pbt):
    """Shared downstream atom paths padded to the frontend's connection width."""
    host = pbt.host_data
    if (
        host is not None
        and host.atom_downstream_of_conn is not None
        and host.atom_downstream_of_conn.shape[1] == pbt.max_n_conn
    ):
        return host.atom_downstream_of_conn
    from tmol_core.chemical.packed import PackedBlockTypesData
    from tmol_jax.score.energy_term import prepared_palette

    return prepared_palette(
        pbt,
        pbt.chem_db,
        "downstream",
        lambda: _pad_axis1(
            PackedBlockTypesData.join_atom_downstream_of_conn(pbt.active_block_types),
            pbt.max_n_conn,
        ),
    )


_I64_PTR = ctypes.POINTER(ctypes.c_int64)
_INT, _U64 = ctypes.c_int, ctypes.c_uint64
_ERROR_BUFFER = (ctypes.c_char_p, ctypes.c_size_t)
_HOST_SIGNATURES = {
    "workspace_bytes": ((ctypes.c_char_p, _I64_PTR, _INT, _INT, _INT), _U64),
    "whole_pose_plan_workspace_bytes": (
        (_U64,) + (ctypes.c_int64,) * 4 + (_INT,) * 3,
        _U64,
    ),
    "bspline_coefficients": (
        (ctypes.c_void_p, _INT, _INT, _I64_PTR, *_ERROR_BUFFER),
        _INT,
    ),
    "hbond_neighbor_reach": ((), ctypes.c_double),
}


@lru_cache(maxsize=None)
def _host_function(name):
    return cfunc("cpu", f"tmol_{name}", *_HOST_SIGNATURES[name])


def _workspace_query():
    return _host_function("workspace_bytes")


def _workspace_sizes(query, args, error, *tail):
    sizes = tuple(query(*args, derivative, *tail) for derivative in (0, 1))
    if max(sizes) == (1 << 64) - 1:
        raise ValueError(error)
    return sizes


@lru_cache(maxsize=None)
def workspace_sizes(target, dimensions, bits):
    """Query the native ABI's exact value/derivative workspace sizes on the host."""
    dims = (ctypes.c_int64 * len(dimensions))(*dimensions)
    args = target.encode("ascii"), dims, len(dimensions), bits
    return _workspace_sizes(
        _workspace_query(), args, f"invalid native workspace layout for {target}"
    )


@lru_cache(maxsize=None)
def whole_pose_plan_workspace_sizes(
    term_mask, poses, blocks, atoms, dun_dihedrals, bits, precise
):
    """Query exact forward and forward+gradient workspace sizes for WholePosePlan."""
    query = _host_function("whole_pose_plan_workspace_bytes")
    args = tuple(map(int, (term_mask, poses, blocks, atoms, dun_dihedrals, bits)))
    return _workspace_sizes(
        query, args, "invalid native WholePosePlan workspace layout", int(bool(precise))
    )


def _jax_na_torsion_payload(state, device, dtype=None):
    params, attrs = state.parameters, state.attributes
    if len(params) != 22:
        return None
    values = [float(attrs[k]) for k in NA_SCALAR_ATTRIBUTE_FIELDS]
    if not all(math.isfinite(v) and v > 0 for v in values):
        return None
    if dtype is None:
        dtype = np.float64 if jax.config.x64_enabled else np.float32
    return (*params, jax.device_put(np.asarray(values, dtype=dtype), device))


def whole_pose_plan_energy(
    coords, weights, parameters, *, term_mask, flags, shared_reach, precise
):
    """Evaluate all fused stock whole-pose terms in one native multi-stream call."""
    attributes, sizes = whole_pose_plan_options(
        coords.shape, coords.dtype, parameters, term_mask, flags, shared_reach, precise
    )
    return coordinate_energy(
        "tmol_whole_pose_plan",
        coords,
        (weights, *parameters),
        attributes=attributes,
        workspace_bytes=sizes,
    )


def whole_pose_plan_options(
    shape, dtype, parameters, term_mask, flags, shared_reach, precise
):
    """Use one native workspace layout for live and archived scorers."""
    from tmol_core.scoring.plan import PLAN_DUNBRACK, plan_dunbrack_dihedrals_index

    if dtype not in (jnp.float32, jnp.float64):
        raise TypeError("WholePosePlan requires float32 or float64 coordinates")
    use_precise = bool(precise and dtype == jnp.float32)
    dun_dihedrals = (
        int(parameters[plan_dunbrack_dihedrals_index(term_mask, flags)].shape[1])
        if term_mask & PLAN_DUNBRACK
        else 0
    )
    sizes = whole_pose_plan_workspace_sizes(
        term_mask,
        shape[0],
        int(parameters[2].shape[1]),
        shape[1],
        dun_dihedrals,
        dtype.itemsize * 8,
        use_precise,
    )
    return {
        "term_mask": np.int64(term_mask),
        "flags": np.int64(flags),
        "shared_reach": np.float64(shared_reach),
        "precise": use_precise,
    }, sizes


@lru_cache(maxsize=1)
def hbond_neighbor_reach():
    return float(_host_function("hbond_neighbor_reach")())


_BSPLINE_TLS = threading.local()


def fit_bspline_coefficients(values):
    """Fit shared periodic cubic coefficients during host parameter setup."""
    values = np.asarray(values)
    if values.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("spline values must be float32 or float64")
    if values.ndim not in (2, 3, 4) or any(size == 0 for size in values.shape):
        raise ValueError("spline tables require 2-4 nonempty dimensions")
    shape = getattr(_BSPLINE_TLS, "shape", None)
    if shape is None:
        shape = _BSPLINE_TLS.shape = (ctypes.c_int64 * 4)()
        _BSPLINE_TLS.error = ctypes.create_string_buffer(256)
    output = np.array(values, order="C", copy=True)
    for i, size in enumerate(output.shape):
        shape[i] = size
    status = _host_function("bspline_coefficients")(
        output.ctypes.data,
        output.dtype.itemsize * 8,
        output.ndim,
        shape,
        _BSPLINE_TLS.error,
        len(_BSPLINE_TLS.error),
    )
    if status:
        raise ValueError(_BSPLINE_TLS.error.value.decode("utf-8", errors="replace"))
    return output


def fit_bspline_tables(tables):
    """Fit the independent periodic tables used by the Dunbrack library."""
    return [fit_bspline_coefficients(table) for table in tables]
