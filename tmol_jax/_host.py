"""Typed host array transport; scientific algorithms belong to the common core."""

import ctypes
from functools import lru_cache
import math

import numpy as np

from tmol_jax.score._native import cfunc


class _Array(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("shape", ctypes.c_int64 * 5),
        ("rank", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
    ]


_SCALARS = {
    1: (ctypes.c_int32, np.int32),
    2: (ctypes.c_bool, np.bool_),
    3: (ctypes.c_float, np.float32),
    4: (ctypes.c_double, np.float64),
    5: (ctypes.c_int64, np.int64),
}


@lru_cache(maxsize=1)
def _bindings():
    if cfunc(
        "cpu", "tmol_kinematic_host_array_size", (), ctypes.c_size_t
    )() != ctypes.sizeof(_Array):
        raise RuntimeError("native host array ABI mismatch")
    return (
        cfunc(
            "cpu",
            "tmol_kinematic_host_prepare",
            (
                ctypes.c_int32,
                ctypes.POINTER(_Array),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_char_p,
                ctypes.c_size_t,
            ),
            ctypes.c_int,
        ),
        cfunc(
            "cpu",
            "tmol_kinematic_host_result_count",
            (ctypes.c_void_p,),
            ctypes.c_int64,
        ),
        cfunc(
            "cpu",
            "tmol_kinematic_host_result_array",
            (ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(_Array)),
            ctypes.c_int,
        ),
        cfunc("cpu", "tmol_kinematic_host_release", (ctypes.c_void_p,), None),
    )


def _prepare_array(argument, allow_real, preserve_int64=False):
    array = np.asarray(argument)
    if array.dtype.kind == "b":
        scalar_type = 2
    elif allow_real and array.dtype in (np.dtype("float32"), np.dtype("float64")):
        scalar_type = 3 if array.dtype.itemsize == 4 else 4
    elif preserve_int64 and array.dtype == np.dtype("int64"):
        scalar_type = 5
    elif array.dtype.kind in "iu":
        needs_check = array.dtype.itemsize > 4 or (
            array.dtype.kind == "u" and array.dtype.itemsize == 4
        )
        if (
            needs_check
            and array.size
            and (array.min() < -(1 << 31) or array.max() >= (1 << 31))
        ):
            raise OverflowError("native host indices exceed int32")
        array, scalar_type = array.astype(np.int32, copy=False), 1
    else:
        raise TypeError("native host arrays require int32, bool, float32 or float64")
    if not 1 <= array.ndim <= 5:
        raise ValueError("native host metadata requires rank one through five")
    return np.ascontiguousarray(array), scalar_type


def invoke(operation, *arguments):
    arrays, scalars, records = [], [], []
    for argument in arguments:
        if isinstance(argument, (int, bool, np.integer, np.bool_)):
            value = int(argument)
            if not -(1 << 63) <= value < (1 << 63):
                raise OverflowError("native host scalar exceeds int64")
            scalars.append(value)
            continue
        array, scalar_type = _prepare_array(
            argument, operation in (11, 12), preserve_int64=operation in (12, 13)
        )
        arrays.append(array)
        records.append(
            _Array(
                array.ctypes.data,
                (ctypes.c_int64 * 5)(*array.shape),
                array.ndim,
                scalar_type,
            )
        )
    prepare, count, get_array, release = _bindings()
    result, error = ctypes.c_void_p(), ctypes.create_string_buffer(1024)
    try:
        if prepare(
            operation,
            (_Array * len(records))(*records),
            len(records),
            (ctypes.c_int64 * len(scalars))(*scalars),
            len(scalars),
            ctypes.byref(result),
            error,
            len(error),
        ):
            raise ValueError(error.value.decode("utf-8", errors="replace"))
        size = count(result)
        if size < 1:
            raise RuntimeError("native host preparation returned no result")
        outputs = []
        for idx in range(size):
            rec = _Array()
            if get_array(result, idx, ctypes.byref(rec)):
                raise RuntimeError("invalid native host result descriptor")
            if rec.scalar_type not in _SCALARS or not 1 <= rec.rank <= 5:
                raise RuntimeError("invalid native host result dtype or rank")
            shape = tuple(rec.shape[: rec.rank])
            if any(d < 0 for d in shape):
                raise RuntimeError("invalid native host result extent")
            ctype, dtype = _SCALARS[rec.scalar_type]
            elements = math.prod(shape)
            if elements > (1 << 31) - 1:
                raise RuntimeError("native host result exceeds int32 indexing")
            if elements:
                if not rec.data:
                    raise RuntimeError("native host result has no data")
                value = (
                    np.ctypeslib.as_array(
                        ctypes.cast(rec.data, ctypes.POINTER(ctype)), shape=(elements,)
                    )
                    .copy()
                    .reshape(shape)
                )
            else:
                value = np.empty(shape, dtype=dtype)
            outputs.append(value)
        return outputs[0] if operation in (8, 11) else tuple(outputs)
    finally:
        if result.value:
            release(result)
