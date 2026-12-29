"""Typed host array transport; scientific algorithms belong to the common core."""

import ctypes as ct
from functools import lru_cache
import math

import numpy as np

from tmol_core.array import check_int32
from tmol_jax.score._native import cfunc


class _Array(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p),
        ("shape", ct.c_int64 * 5),
        ("rank", ct.c_int32),
        ("scalar_type", ct.c_int32),
    ]


_SCALARS = {
    1: (ct.c_int32, np.int32),
    2: (ct.c_bool, np.bool_),
    3: (ct.c_float, np.float32),
    4: (ct.c_double, np.float64),
    5: (ct.c_int64, np.int64),
}


@lru_cache(maxsize=1)
def _bindings():
    vp, i32, i64, pa = ct.c_void_p, ct.c_int32, ct.c_int64, ct.POINTER(_Array)
    if cfunc("cpu", "tmol_kinematic_host_array_size", (), ct.c_size_t)() != ct.sizeof(
        _Array
    ):
        raise RuntimeError("native host array ABI mismatch")
    prep = (
        i32,
        pa,
        i64,
        ct.POINTER(i64),
        i64,
        ct.POINTER(vp),
        ct.c_char_p,
        ct.c_size_t,
    )
    specs = (
        ("prepare", prep, ct.c_int),
        ("result_count", (vp,), i64),
        ("result_array", (vp, i64, pa), ct.c_int),
        ("release", (vp,), None),
    )
    return tuple(
        cfunc("cpu", f"tmol_kinematic_host_{name}", args, res)
        for name, args, res in specs
    )


def _prepare_array(argument, allow_real, preserve_int64=False):
    arr = np.asarray(argument)
    dt = arr.dtype
    if dt.kind == "b":
        st = 2
    elif allow_real and dt in (np.dtype("float32"), np.dtype("float64")):
        st = 3 if dt.itemsize == 4 else 4
    elif preserve_int64 and dt == np.dtype("int64"):
        st = 5
    elif dt.kind in "iu":
        arr, st = check_int32(arr, "native host indices exceed int32"), 1
    else:
        raise TypeError("native host arrays require int32, bool, float32 or float64")
    if not 1 <= arr.ndim <= 5:
        raise ValueError("native host metadata requires rank one through five")
    return np.ascontiguousarray(arr), st


def invoke(operation, *arguments):
    arrays, scalars, records = [], [], []
    for arg in arguments:
        if isinstance(arg, (int, bool, np.integer, np.bool_)):
            val = int(arg)
            if not -(1 << 63) <= val < (1 << 63):
                raise OverflowError("native host scalar exceeds int64")
            scalars.append(val)
            continue
        arr, st = _prepare_array(
            arg, operation in (11, 12), preserve_int64=operation in (12, 13)
        )
        arrays.append(arr)
        records.append(
            _Array(arr.ctypes.data, (ct.c_int64 * 5)(*arr.shape), arr.ndim, st)
        )
    prepare, count, get_array, release = _bindings()
    result, error = ct.c_void_p(), ct.create_string_buffer(1024)
    try:
        if prepare(
            operation,
            (_Array * len(records))(*records),
            len(records),
            (ct.c_int64 * len(scalars))(*scalars),
            len(scalars),
            ct.byref(result),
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
            if get_array(result, idx, ct.byref(rec)):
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
            if elements and not rec.data:
                raise RuntimeError("native host result has no data")
            outputs.append(
                np.ctypeslib.as_array(
                    ct.cast(rec.data, ct.POINTER(ctype)), shape=(elements,)
                )
                .copy()
                .reshape(shape)
                if elements
                else np.empty(shape, dtype=dtype)
            )
        return outputs[0] if operation in (8, 11) else tuple(outputs)
    finally:
        if result.value:
            release(result)
