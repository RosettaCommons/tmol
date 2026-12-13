"""Versioned Torch-free native registration and coordinate differentiation."""

import ctypes
from functools import lru_cache
from importlib import import_module
import threading
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

ABI_VERSION = 7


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
        if marker() != ABI_VERSION:
            raise RuntimeError(
                "tmol-jax-native ABI mismatch; install matching artifacts"
            )
        loaded[platform] = library
    return loaded


def cfunc(platform, symbol, argtypes, restype, *, missing_message=None):
    """Look up and bind a ctypes function on a loaded native adapter."""
    library = libraries().get(platform)
    if library is None:
        raise RuntimeError(
            missing_message or f"{symbol} requires tmol-jax-native {platform} support"
        )
    try:
        fn = getattr(library, symbol)
    except AttributeError as error:
        raise RuntimeError(
            missing_message or f"tmol-jax-native lacks {symbol}; rebuild it"
        ) from error
    fn.argtypes, fn.restype = list(argtypes), restype
    return fn


@lru_cache(maxsize=None)
def register(target, *, platform=None):
    loaded = libraries()
    platforms = (
        ((platform, loaded[platform]),)
        if platform is not None and platform in loaded
        else (() if platform is not None else loaded.items())
    )
    registered = []
    for plat, library in platforms:
        try:
            symbol = getattr(library, target)
        except AttributeError as error:
            raise RuntimeError(f"tmol-jax-native lacks {target}; rebuild it") from error
        jax.ffi.register_ffi_target(
            target,
            jax.ffi.pycapsule(symbol),
            platform=plat.upper() if plat == "cuda" else plat,
        )
        registered.append(plat)
    if not registered:
        raise RuntimeError(
            f"{target} requires tmol-jax-native; build and install the native adapter"
        )
    return tuple(registered)


class PreciseTermState(NamedTuple):
    parameters: tuple
    precise_gradient: bool = False


jax.tree_util.register_pytree_node(
    PreciseTermState,
    lambda state: ((state.parameters,), state.precise_gradient),
    lambda precise, children: PreciseTermState(children[0], precise),
)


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
    parameters = tuple(
        jax.lax.stop_gradient(
            p.astype(coords.dtype) if jnp.issubdtype(p.dtype, jnp.floating) else p
        )
        for p in parameters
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
            results += (jax.ShapeDtypeStruct((size,), np.uint8),)
        outputs = jax.ffi.ffi_call(
            target, results if len(results) > 1 else shape, vmap_method="sequential"
        )(x, *args, **(attributes or {}))
        if derivative:
            return outputs[0], outputs[1]
        return outputs[0] if len(results) > 1 else outputs

    @jax.custom_jvp
    def energy(x, *args):
        result = evaluate(x, args, always_gradient)
        return result[0] if always_gradient else result

    @energy.defjvp
    def energy_jvp(primals, tangents):
        value, gradient = evaluate(primals[0], primals[1:], True)
        return value, jnp.sum(gradient * tangents[0], axis=(-2, -1))

    return energy(coords, *parameters)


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
        register(target)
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
    cached = getattr(pose, "_native_pose_arguments", None)
    if cached is not None:
        return cached
    bti = np.asarray(pose.block_type_ind)
    poses, blocks = bti.shape
    first = np.where(
        bti >= 0, np.arange(poses * blocks, dtype=np.int32).reshape(poses, blocks), -1
    )
    offsets = np.asarray(pose.block_coord_offset) + (
        np.arange(poses, dtype=np.int32)[:, None] * pose.coords.shape[1]
    )
    arguments = jax.device_put(
        (
            offsets.reshape(-1),
            first,
            pose.block_type_ind,
            pose.inter_residue_connections,
        ),
        device=pose.coords.device,
    )
    object.__setattr__(pose, "_native_pose_arguments", arguments)
    return arguments


def _pad_axis1(arr, width):
    if arr.shape[1] >= width:
        return arr
    pad = [(0, 0)] * arr.ndim
    pad[1] = (0, width - arr.shape[1])
    return np.pad(arr, pad, constant_values=-1)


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


@lru_cache(maxsize=1)
def _workspace_query():
    return cfunc(
        "cpu",
        "tmol_workspace_bytes",
        (
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ),
        ctypes.c_uint64,
    )


@lru_cache(maxsize=None)
def workspace_sizes(target, dimensions, bits):
    """Query the native ABI's exact value/derivative workspace sizes on the host."""
    query = _workspace_query()
    key = target.encode("ascii")
    dims = (ctypes.c_int64 * len(dimensions))(*dimensions)
    sizes = tuple(query(key, dims, len(dimensions), bits, d) for d in (0, 1))
    if max(sizes) == (1 << 64) - 1:
        raise ValueError(f"invalid native workspace layout for {target}")
    return sizes


@lru_cache(maxsize=1)
def _plan_workspace_query():
    return cfunc(
        "cpu",
        "tmol_whole_pose_plan_workspace_bytes",
        (
            ctypes.c_uint64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ),
        ctypes.c_uint64,
    )


@lru_cache(maxsize=None)
def whole_pose_plan_workspace_sizes(
    term_mask, poses, blocks, atoms, dun_dihedrals, bits, precise
):
    """Query exact forward and forward+gradient workspace sizes for WholePosePlan."""
    query = _plan_workspace_query()
    sizes = tuple(
        int(
            query(
                int(term_mask),
                int(poses),
                int(blocks),
                int(atoms),
                int(dun_dihedrals),
                int(bits),
                d,
                int(bool(precise)),
            )
        )
        for d in (0, 1)
    )
    if max(sizes) == (1 << 64) - 1:
        raise ValueError("invalid native WholePosePlan workspace layout")
    return sizes


def whole_pose_plan_energy(
    coords,
    weights,
    parameters,
    *,
    term_mask,
    flags,
    shared_reach,
    precise,
):
    """Evaluate all fused stock whole-pose terms in one native multi-stream call."""
    from tmol_core.scoring.plan import PLAN_DUNBRACK, plan_dunbrack_dihedrals_index

    if coords.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("WholePosePlan requires float32 or float64 coordinates")
    register("tmol_whole_pose_plan")
    use_precise = bool(precise and coords.dtype == jnp.float32)
    blocks = int(parameters[2].shape[1])
    dun_dihedrals = (
        int(parameters[plan_dunbrack_dihedrals_index(term_mask, flags)].shape[1])
        if term_mask & PLAN_DUNBRACK
        else 0
    )
    sizes = whole_pose_plan_workspace_sizes(
        term_mask,
        coords.shape[0],
        blocks,
        coords.shape[1],
        dun_dihedrals,
        coords.dtype.itemsize * 8,
        use_precise,
    )
    weights = jax.lax.stop_gradient(weights.astype(coords.dtype))
    # Preserve uint8 HBond polynomial blobs; cast floating parameter arrays to coords.dtype.
    cast_params = tuple(
        jax.lax.stop_gradient(
            p.astype(coords.dtype) if jnp.issubdtype(p.dtype, jnp.floating) else p
        )
        for p in parameters
    )
    e_shape = jax.ShapeDtypeStruct((coords.shape[0],), coords.dtype)
    attrs = {
        "term_mask": np.int64(term_mask),
        "flags": np.int64(flags),
        "shared_reach": np.float64(shared_reach),
        "precise": use_precise,
    }

    def evaluate(x, w, args, derivative):
        ws = jax.ShapeDtypeStruct((sizes[derivative],), np.uint8)
        results = (
            (e_shape, jax.ShapeDtypeStruct(x.shape, x.dtype), ws)
            if derivative
            else (e_shape, ws)
        )
        outputs = jax.ffi.ffi_call(
            "tmol_whole_pose_plan", results, vmap_method="sequential"
        )(x, w, *args, **attrs)
        return (outputs[0], outputs[1]) if derivative else outputs[0]

    @jax.custom_jvp
    def energy(x, w, *args):
        return evaluate(x, w, args, False)

    @energy.defjvp
    def energy_jvp(primals, tangents):
        value, gradient = evaluate(primals[0], primals[1], primals[2:], True)
        return value, jnp.sum(gradient * tangents[0], axis=(-2, -1))

    return energy(coords, weights, *cast_params)


@lru_cache(maxsize=1)
def hbond_neighbor_reach():
    return float(cfunc("cpu", "tmol_hbond_neighbor_reach", (), ctypes.c_double)())


_BSPLINE_TLS = threading.local()


@lru_cache(maxsize=1)
def _bspline_fit_fn():
    return cfunc(
        "cpu",
        "tmol_bspline_coefficients",
        (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ),
        ctypes.c_int,
    )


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
    status = _bspline_fit_fn()(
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
