"""Zero-compile eager DLPack invocation of native CPU/CUDA packing & FFI kernels."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from itertools import batched, groupby

import jax
import numpy as np

from tmol_jax.score._native import cfunc, native_symbol

_CAPSULE_NAME = b"dltensor"
_P_VOID = ctypes.POINTER(ctypes.c_void_p)
_P_I32 = ctypes.POINTER(ctypes.c_int32)
_P_I64 = ctypes.POINTER(ctypes.c_int64)
_P_F64 = ctypes.POINTER(ctypes.c_double)
_C_VOID, _C_I32, _C_I64, _C_CHARP, _C_SIZE = (
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_int64,
    ctypes.c_char_p,
    ctypes.c_size_t,
)

_PYDLL = ctypes.PyDLL(None)
_PyCapsule_GetPointer = _PYDLL.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, _C_CHARP]
_PyCapsule_GetPointer.restype = _C_VOID

_PyCapsule_IsValid = _PYDLL.PyCapsule_IsValid
_PyCapsule_IsValid.argtypes = [ctypes.py_object, _C_CHARP]
_PyCapsule_IsValid.restype = _C_I32

_PyCapsule_New = _PYDLL.PyCapsule_New
_PyCapsule_New.argtypes = [_C_VOID, _C_CHARP, _C_VOID]
_PyCapsule_New.restype = ctypes.py_object


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", _C_I32), ("device_id", _C_I32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", _C_VOID),
        ("device", _DLDevice),
        ("ndim", _C_I32),
        ("dtype", _DLDataType),
        ("shape", _P_I64),
        ("strides", _P_I64),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", _C_VOID),
    ("deleter", _DELETER_FN),
]

_DTYPE_CODE = {
    np.dtype(np.float32): 0,
    np.dtype(np.float64): 1,
    np.dtype(np.int32): 2,
    np.dtype(np.int64): 3,
    np.dtype(np.int8): 4,
    np.dtype(np.uint8): 5,
    np.dtype(np.bool_): 6,
}

_SIGNATURES = {
    "tmol_dlpack_build_ig": (_P_VOID, _C_I32, _P_VOID, _C_I64, _C_I64, _C_I64),
    "tmol_dlpack_stream_ig": (_C_I64, _P_VOID, _C_I32, _P_VOID, _P_I64, _C_I64),
    "tmol_dlpack_anneal": (_P_VOID, _C_I32, _P_VOID, _C_I64, _C_I64, _C_I64, _C_I64),
    "tmol_dlpack_rotamer_candidates": (
        _C_I64,
        _P_VOID,
        _C_I32,
        _P_VOID,
        _P_I64,
        _P_F64,
    ),
    "tmol_dlpack_combine_channels": (_P_VOID, _C_I32, _P_VOID, _C_I32, _P_I32, _P_F64),
    "tmol_dlpack_index_rows": (_C_I32, _P_VOID, _C_I32, _P_VOID, _C_I64, _C_I64),
    "tmol_dlpack_call_ffi": (
        _C_VOID,
        _P_VOID,
        _C_I32,
        _P_I32,
        _P_I32,
        _P_I64,
        _P_I32,
        _P_I32,
        _C_I32,
        _P_VOID,
        ctypes.POINTER(_C_CHARP),
        _P_I32,
        _P_I64,
        _P_F64,
        _P_I32,
        _P_I32,
        _C_I32,
    ),
}


class _DLPackExport:
    __slots__ = ("_cap", "_dev")

    def __init__(self, cap, dev):
        self._cap, self._dev = cap, dev

    def __dlpack__(self, stream=None):
        return self._cap

    def __dlpack_device__(self):
        return self._dev


def _platform_for(arrays) -> str:
    for a in arrays:
        if isinstance(a, jax.Array):
            return "cuda" if a.device.platform == "gpu" else "cpu"
    return "cpu"


@lru_cache(maxsize=32)
def _dlpack_fn(platform: str, name: str):
    return cfunc(platform, name, (*_SIGNATURES[name], _C_CHARP, _C_SIZE), _C_I32)


@lru_cache(maxsize=128)
def _ffi_handler_ptr(platform: str, target: str) -> int:
    return int(ctypes.cast(native_symbol(platform, target), _C_VOID).value)


def _c_arr(ctype, values):
    return (ctype * max(1, len(values)))(*values)


def _invoke(
    name: str,
    inputs,
    n_outputs: int,
    build_args,
    *,
    platform: str | None = None,
):
    platform = _platform_for(inputs) if platform is None else platform
    fn = _dlpack_fn(platform, name)
    is_cuda = platform == "cuda"
    device = None
    capsules = []
    in_ptrs = (_C_VOID * max(len(inputs), 1))()
    for i, a in enumerate(inputs):
        if isinstance(a, jax.Array):
            # DLPack reports CPU 0 for every logical JAX CPU device.
            if device is None:
                device = a.device
            cap = a.__dlpack__(stream=1) if is_cuda else a.__dlpack__()
        else:
            arr = np.ascontiguousarray(a)
            cap = arr.__dlpack__()
            capsules.append(arr)
        capsules.append(cap)
        in_ptrs[i] = _PyCapsule_GetPointer(cap, _CAPSULE_NAME)
    out_ptrs = (_C_VOID * max(n_outputs, 1))()
    err = ctypes.create_string_buffer(256)
    status = fn(*build_args(in_ptrs, len(inputs), out_ptrs), err, len(err))
    del capsules
    results, i, cap = [], 0, None
    try:
        # A native error may occur after earlier outputs transferred ownership.
        if status != 0:
            msg = err.value.decode("utf-8", errors="replace")
            if "exceed" in msg or "overflow" in msg:
                raise OverflowError(msg)
            raise ValueError(msg)
        for i in range(n_outputs):
            cap = None
            ptr = out_ptrs[i]
            mt = ctypes.cast(ptr, ctypes.POINTER(_DLManagedTensor))
            dev = (
                int(mt.contents.dl_tensor.device.device_type),
                int(mt.contents.dl_tensor.device.device_id),
            )
            cap = _PyCapsule_New(ptr, _CAPSULE_NAME, None)
            results.append(
                jax.dlpack.from_dlpack(_DLPackExport(cap, dev), device=device)
            )
    except BaseException:
        # The consumer may have taken ownership before conversion failed.
        if cap is not None and not _PyCapsule_IsValid(cap, _CAPSULE_NAME):
            i += 1
        for j in range(i, n_outputs):
            if out_ptrs[j]:
                mt = ctypes.cast(out_ptrs[j], ctypes.POINTER(_DLManagedTensor))
                if mt.contents.deleter:
                    mt.contents.deleter(mt)
        raise
    return tuple(results)


def dlpack_build_ig(inputs, *, bump_check: bool, chunk_size: int):
    # Export i64 buffers as uint8[..., 8] so read_i64 works under x64=False and x64=True.
    return _invoke(
        "tmol_dlpack_build_ig",
        inputs,
        15,
        lambda ip, n, op: (ip, n, op, int(bool(bump_check)), int(chunk_size), 1),
    )


def dlpack_stream_ig(op: int, inputs, *, n_outputs: int, iattrs=()):
    i_arr = _c_arr(_C_I64, iattrs)
    return _invoke(
        "tmol_dlpack_stream_ig",
        inputs,
        n_outputs,
        lambda ip, n, out: (int(op), ip, n, out, i_arr, 1),
    )


def dlpack_anneal(
    inputs,
    *,
    platform: str,
    chunk_size: int,
    max_rotamers: int,
    n_trajectories: int,
    threads: int = 1,
):
    return _invoke(
        "tmol_dlpack_anneal",
        inputs,
        2,
        lambda ip, n, op: (
            ip,
            n,
            op,
            int(chunk_size),
            int(max_rotamers),
            int(n_trajectories),
            int(threads),
        ),
        platform=platform,
    )


def dlpack_rotamer_candidates(op: int, inputs, *, n_outputs: int, iattrs=(), fattrs=()):
    i_arr, f_arr = _c_arr(_C_I64, iattrs), _c_arr(ctypes.c_double, fattrs)
    return _invoke(
        "tmol_dlpack_rotamer_candidates",
        inputs,
        n_outputs,
        lambda ip, n, out: (int(op), ip, n, out, i_arr, f_arr),
    )


@lru_cache(maxsize=128)
def _output_metadata(outputs, scratch, aliases):
    """Cache the native read-only descriptors, never the input or output data."""
    specs = outputs + scratch
    copies = [-1] * len(specs)
    for source, dest in aliases:
        copies[dest] = int(source)
    return (
        _c_arr(_C_I32, [_DTYPE_CODE[np.dtype(s.dtype)] for s in specs]),
        _c_arr(_C_I32, [len(s.shape) for s in specs]),
        _c_arr(_C_I64, [int(d) for s in specs for d in s.shape]),
        _c_arr(_C_I32, copies),
        _c_arr(_C_I32, (1,) * len(outputs) + (0,) * len(scratch)),
        len(specs),
    )


def dlpack_call_ffi(
    target: str,
    inputs,
    outputs,
    *,
    scratch=(),
    attrs=None,
    copy_aliases=None,
    platform: str | None = None,
):
    """Return the requested outputs and let native code release trailing scratch buffers."""
    platform = _platform_for(inputs) if platform is None else platform
    handler_ptr = _ffi_handler_ptr(platform, target)
    single = not isinstance(outputs, (tuple, list))
    outputs = (outputs,) if single else tuple(outputs)
    aliases = tuple(copy_aliases.items()) if copy_aliases else ()
    metadata = _output_metadata(outputs, scratch, aliases)

    attrs = attrs or {}
    n_attrs = len(attrs)
    a_names = (_C_CHARP * max(n_attrs, 1))()
    a_kinds = (_C_I32 * max(n_attrs, 1))()
    a_i64 = (_C_I64 * max(n_attrs, 1))()
    a_f64 = (ctypes.c_double * max(n_attrs, 1))()
    i32_flat, i32_offs = [], [0] * (n_attrs + 1)
    for i, (k, v) in enumerate(attrs.items()):
        a_names[i] = k.encode("utf-8")
        if isinstance(v, (bool, np.bool_)):
            a_kinds[i], a_i64[i] = 2, int(bool(v))
        elif isinstance(v, np.int32):
            a_kinds[i], a_i64[i] = 3, int(v)
        elif isinstance(v, (int, np.integer)):
            a_kinds[i], a_i64[i] = 0, int(v)
        elif isinstance(v, (float, np.floating)):
            a_kinds[i], a_f64[i] = 1, float(v)
        else:
            a_kinds[i] = 4
            i32_flat.extend(int(x) for x in np.asarray(v, dtype=np.int32).ravel())
        i32_offs[i + 1] = len(i32_flat)
    i32_arr_c, i32_offs_c = _c_arr(_C_I32, i32_flat), _c_arr(_C_I32, i32_offs)

    res = _invoke(
        "tmol_dlpack_call_ffi",
        inputs,
        len(outputs),
        lambda ip, n, op: (
            handler_ptr,
            ip,
            n,
            *metadata,
            op,
            a_names,
            a_kinds,
            a_i64,
            a_f64,
            i32_arr_c,
            i32_offs_c,
            n_attrs,
        ),
        platform=platform,
    )
    return res[0] if single else res


def dlpack_combine_channels(values, sel_idx, weights, accum=None):
    """Fused zero-compile weighted channel sum: out[j] = (accum[j]?) + sum_k w[k]*values[sel[k], j]."""
    if len(sel_idx) != len(weights):
        raise ValueError("each selected channel requires one weight")
    sel_c = _c_arr(_C_I32, [int(i) for i in sel_idx])
    w_c = _c_arr(ctypes.c_double, [float(w) for w in weights])
    return _invoke(
        "tmol_dlpack_combine_channels",
        (values,) if accum is None else (values, accum),
        1,
        lambda ip, n, op: (ip, n, op, len(sel_idx), sel_c, w_c),
    )[0]


def _index_rows(mode: int, inputs, p0: int = 0, p1: int = 0):
    return _invoke(
        "tmol_dlpack_index_rows",
        inputs,
        1,
        lambda ip, n, op: (mode, ip, n, op, int(p0), int(p1)),
    )[0]


def dlpack_gather_rows(src, idx, *, leading_zero: bool = False):
    """Zero-compile row gather: out[pad + i] = src[idx[i]]."""
    return _index_rows(0, (src, idx), int(bool(leading_zero)))


def dlpack_scatter_rows(src, dst_idx, out_rows: int, *, src_offset: int = 0):
    """Zero-compile row scatter: out[dst_idx[i]] = src[i + src_offset]."""
    return _index_rows(1, (src, dst_idx), out_rows, src_offset)


def dlpack_all_finite(src, *others) -> bool:
    """Check up to 32 same-dtype operands per native call (the DLPack limit)."""
    return all(
        np.asarray(_index_rows(2, group))[0]
        for _, arrays in groupby((src, *others), key=lambda x: x.dtype)
        for group in batched(arrays, 32)
    )
