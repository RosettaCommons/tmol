"""Native array execution; forest preparation belongs to the shared core."""

import ctypes
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from tmol_jax.score._native import cfunc, libraries, register, workspace_sizes


@partial(
    jax.jit,
    static_argnames=("target", "outputs", "generations", "workspaces"),
)
def _execute_scan(arguments, *, target, outputs, generations, workspaces):
    branches = {
        platform: (
            lambda *args, s=size: jax.ffi.ffi_call(
                target,
                outputs + (jax.ShapeDtypeStruct((s,), np.uint8),),
                vmap_method="sequential",
            )(*args, generations=np.asarray(generations, np.int32))[:-1]
        )
        for platform, size in workspaces
    }
    return jax.lax.platform_dependent(*arguments, **branches)


def inverse_coordinates(coords, forest_arrays):
    if coords.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("kinematics requires float32 or float64 coordinates")
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("kinematic coordinates must have shape (nodes, 3)")
    count = coords.shape[0]
    if len(forest_arrays) != 5 or any(
        v.shape != (count,) or v.dtype != jnp.int32 for v in forest_arrays
    ):
        raise ValueError("kinematics requires five int32 arrays of length nodes")
    target = "tmol_inverse_kinematics"
    register(target)
    size = workspace_sizes(target, (count,), coords.dtype.itemsize * 8)[0]
    outputs = (
        jax.ShapeDtypeStruct((count, 9), coords.dtype),
        jax.ShapeDtypeStruct((size,), np.uint8),
    )

    @jax.custom_jvp
    def initialize(x):
        return jax.ffi.ffi_call(target, outputs, vmap_method="sequential")(
            x, *forest_arrays
        )[0]

    @initialize.defjvp
    def no_coordinate_derivative(primals, tangents):
        raise NotImplementedError(
            "inverse kinematics initializes independent DOFs; coordinate "
            "derivatives through initialization are not implemented"
        )

    return initialize(coords)


def forward_coordinates(dofs, tree, forward, backward):
    if dofs.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("kinematics requires float32 or float64 DOFs")
    if dofs.ndim != 2 or dofs.shape[1] != 9:
        raise ValueError("kinematic DOFs must have shape (nodes, 9)")
    count = dofs.shape[0]
    if tree.shape != (count, 6) or tree.dtype != jnp.int32:
        raise ValueError("kinematic tree must have shape (nodes, 6) and dtype int32")
    register("tmol_forward_kinematics")
    register("tmol_kinematic_vjp")

    def execute(x, tree, nodes, scans, generations, derivative, *residual):
        gens = np.asarray(generations)
        if gens.dtype != np.int32 or gens.ndim != 2 or gens.shape[1] != 2:
            raise ValueError("kinematic generations must be int32 pairs")
        if (
            nodes.dtype != jnp.int32
            or scans.dtype != jnp.int32
            or nodes.ndim != 1
            or scans.ndim != 1
        ):
            raise ValueError("kinematic nodes and scans must be one-dimensional int32")
        target = "tmol_kinematic_vjp" if derivative else "tmol_forward_kinematics"
        outputs = (jax.ShapeDtypeStruct((count, 9 if derivative else 3), x.dtype),)
        if not derivative:
            outputs += (jax.ShapeDtypeStruct((count, 16), x.dtype),)
        gen_flat = tuple(gens.ravel())
        workspaces = tuple(
            (
                plat,
                _scan_workspace_size(
                    plat, count, gen_flat, x.dtype.itemsize * 8, derivative
                ),
            )
            for plat in libraries()
        )
        return _execute_scan(
            (*residual, x, tree, nodes, scans),
            target=target,
            outputs=outputs,
            generations=gen_flat,
            workspaces=workspaces,
        )

    @jax.custom_vjp
    def transform(x, indices):
        return execute(x, indices[0], indices[1], indices[2], forward[2], False)[0]

    def transform_forward(x, indices):
        coords, hts = execute(x, indices[0], indices[1], indices[2], forward[2], False)
        return coords, (x, hts, indices[0], indices[3], indices[4])

    def transform_backward(res, dcoords):
        return (
            execute(res[0], res[2], res[3], res[4], backward[2], True, dcoords, res[1])[
                0
            ],
            None,
        )

    transform.defvjp(transform_forward, transform_backward)
    return transform(dofs, (tree, *forward[:2], *backward[:2]))


@lru_cache(maxsize=None)
def _scan_workspace_size(platform, count, generations, bits, derivative):
    query = cfunc(
        platform,
        "tmol_kinematic_scan_workspace_bytes",
        (
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
        ),
        ctypes.c_uint64,
    )
    gens = (ctypes.c_int32 * len(generations))(*generations)
    size = query(count, gens, len(generations) // 2, bits, derivative)
    if size == (1 << 64) - 1:
        raise ValueError("invalid native kinematic workspace layout")
    return size
