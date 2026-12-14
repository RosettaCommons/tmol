"""Shared static FFI transport and opaque int64 helpers for tmol_jax."""

from functools import partial

import jax
import numpy as np

from tmol_jax._compilation import jit_without_autotuning
from tmol_jax.score._native import register


def resolve_device(device=None):
    """Resolve an optional device string, object or default into a JAX device."""
    if device is None:
        return jax.config.jax_default_device or jax.devices()[0]
    if not isinstance(device, str) and hasattr(device, "type"):
        device = str(device)
    if isinstance(device, str):
        platform, _, index = device.partition(":")
        return jax.devices(platform)[int(index or 0)]
    return device


def encode_i64(values) -> np.ndarray:
    """Encode a host integer array into a uint8[..., 8] opaque int64 buffer."""
    arr = np.ascontiguousarray(values, dtype=np.int64)
    return arr.view(np.uint8).reshape((*arr.shape, 8))


def read_i64(value) -> np.ndarray:
    """Decode a uint8[..., 8] native int64 buffer into a host int64 ndarray."""
    arr = np.asarray(value).copy()
    return arr.view(np.int64).reshape(arr.shape[:-1])


def wide_shape(*dimensions) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct((*dimensions, 8), np.uint8)


def i32_shape(*dimensions) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(dimensions, np.int32)


def check_int32(value, message: str = "indices exceed int32") -> np.ndarray:
    """Validate signed int32 range and return an int32 NumPy view/copy."""
    arr = np.asarray(value)
    if arr.size and (arr.min() < -(1 << 31) or arr.max() >= (1 << 31)):
        raise OverflowError(message)
    return arr.astype(np.int32, copy=False)


def validate_positive_int32(value, message: str) -> int:
    """Ensure a scalar parameter is a positive signed int32."""
    if not isinstance(value, (int, np.integer)) or not 0 < value < (1 << 31):
        raise ValueError(message)
    return int(value)


def stage(arguments, target, outputs, operation, extent=0, width=0, **attributes):
    register(target)
    return jax.ffi.ffi_call(
        target,
        outputs,
        input_output_aliases=attributes.pop("aliases", None),
        vmap_method="sequential",
    )(
        *arguments,
        operation=np.int64(operation),
        extent=np.int64(extent),
        width=np.int64(width),
        **attributes,
    )


@partial(
    jit_without_autotuning,
    static_argnames=("target", "operation", "outputs", "extent", "width", "aliases"),
)
def jitted_stage(
    arguments, *, target, operation, outputs, extent=0, width=0, aliases=None
):
    return stage(arguments, target, outputs, operation, extent, width, aliases=aliases)
