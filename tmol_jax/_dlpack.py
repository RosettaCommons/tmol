"""Zero-compile eager DLPack invocation of native CPU/CUDA packing & FFI kernels."""

from __future__ import annotations

import ctypes
from functools import lru_cache

import jax
import numpy as np

from tmol_jax.score._native import libraries

_CAPSULE_NAME = b"dltensor"

_PYDLL = ctypes.PyDLL(None)
_PyCapsule_GetPointer = _PYDLL.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p

_PyCapsule_New = _PYDLL.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PyCapsule_New.restype = ctypes.py_object


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER_FN),
]


def _free_unconsumed(ptr):
    if ptr:
        mt = ctypes.cast(ptr, ctypes.POINTER(_DLManagedTensor))
        if mt.contents.deleter:
            mt.contents.deleter(mt)


class _DLPackExport:
    __slots__ = ("_cap", "_dev")

    def __init__(self, cap, dev):
        self._cap = cap
        self._dev = dev

    def __dlpack__(self, stream=None):
        return self._cap

    def __dlpack_device__(self):
        return self._dev


def _platform_for(arrays) -> str:
    for a in arrays:
        if isinstance(a, jax.Array):
            return "cuda" if a.device.platform == "gpu" else "cpu"
    return "cpu"


def _i64_as_u8() -> int:
    # Always export 64-bit integer buffers as uint8[..., 8] so tmol_jax._ffi.read_i64
    # and all JAX graph consumers work identically under both x64=False and x64=True.
    return 1


def _pack_inputs(arrays, platform: str):
    """Extract DLManagedTensor* pointers, keeping source capsules alive."""
    is_cuda = platform == "cuda"
    capsules = []
    ptrs = (ctypes.c_void_p * max(len(arrays), 1))()
    for i, a in enumerate(arrays):
        if isinstance(a, jax.Array):
            cap = a.__dlpack__(stream=1) if is_cuda else a.__dlpack__()
        else:
            arr = np.ascontiguousarray(a)
            cap = arr.__dlpack__()
            capsules.append(arr)
        capsules.append(cap)
        ptrs[i] = _PyCapsule_GetPointer(cap, _CAPSULE_NAME)
    return capsules, ptrs


def _wrap_outputs(out_ptrs, count: int):
    results = []
    i = 0
    try:
        for i in range(count):
            ptr = out_ptrs[i]
            mt = ctypes.cast(ptr, ctypes.POINTER(_DLManagedTensor))
            dev = (
                int(mt.contents.dl_tensor.device.device_type),
                int(mt.contents.dl_tensor.device.device_id),
            )
            cap = _PyCapsule_New(ptr, _CAPSULE_NAME, None)
            results.append(jax.dlpack.from_dlpack(_DLPackExport(cap, dev)))
    except BaseException:
        for j in range(i, count):
            _free_unconsumed(out_ptrs[j])
        raise
    return tuple(results)


@lru_cache(maxsize=32)
def _dlpack_fn(platform: str, name: str, argtypes: tuple):
    lib = libraries()[platform]
    fn = getattr(lib, name)
    fn.argtypes = list(argtypes)
    fn.restype = ctypes.c_int
    return fn


def _raise_on_error(status: int, err_buf):
    if status != 0:
        msg = err_buf.value.decode("utf-8", errors="replace")
        if "exceed" in msg or "overflow" in msg:
            raise OverflowError(msg)
        raise ValueError(msg)


def dlpack_build_ig(inputs, *, bump_check: bool, chunk_size: int):
    platform = _platform_for(inputs)
    fn = _dlpack_fn(
        platform,
        "tmol_dlpack_build_ig",
        (
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ),
    )
    caps, in_ptrs = _pack_inputs(inputs, platform)
    out_ptrs = (ctypes.c_void_p * 15)()
    err = ctypes.create_string_buffer(256)
    status = fn(
        in_ptrs,
        len(inputs),
        out_ptrs,
        int(bool(bump_check)),
        int(chunk_size),
        _i64_as_u8(),
        err,
        len(err),
    )
    del caps
    _raise_on_error(status, err)
    return _wrap_outputs(out_ptrs, 7 if len(inputs) == 15 else 15)


def dlpack_stream_ig(op: int, inputs, *, n_outputs: int, iattrs=()):
    platform = _platform_for(inputs)
    fn = _dlpack_fn(
        platform,
        "tmol_dlpack_stream_ig",
        (
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ),
    )
    caps, in_ptrs = _pack_inputs(inputs, platform)
    out_ptrs = (ctypes.c_void_p * max(n_outputs, 1))()
    i_arr = (ctypes.c_int64 * max(len(iattrs), 1))(*iattrs)
    err = ctypes.create_string_buffer(256)
    status = fn(
        int(op),
        in_ptrs,
        len(inputs),
        out_ptrs,
        i_arr,
        _i64_as_u8(),
        err,
        len(err),
    )
    del caps
    _raise_on_error(status, err)
    return _wrap_outputs(out_ptrs, n_outputs) if n_outputs else ()


def dlpack_anneal(
    inputs,
    *,
    platform: str,
    chunk_size: int,
    max_rotamers: int,
    n_trajectories: int,
    threads: int = 1,
):
    fn = _dlpack_fn(
        platform,
        "tmol_dlpack_anneal",
        (
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ),
    )
    caps, in_ptrs = _pack_inputs(inputs, platform)
    out_ptrs = (ctypes.c_void_p * 2)()
    err = ctypes.create_string_buffer(256)
    status = fn(
        in_ptrs,
        len(inputs),
        out_ptrs,
        int(chunk_size),
        int(max_rotamers),
        int(n_trajectories),
        int(threads),
        err,
        len(err),
    )
    del caps
    _raise_on_error(status, err)
    return _wrap_outputs(out_ptrs, 2)


def dlpack_rotamer_candidates(op: int, inputs, *, n_outputs: int, iattrs=(), fattrs=()):
    platform = _platform_for(inputs)
    fn = _dlpack_fn(
        platform,
        "tmol_dlpack_rotamer_candidates",
        (
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ),
    )
    caps, in_ptrs = _pack_inputs(inputs, platform)
    out_ptrs = (ctypes.c_void_p * max(n_outputs, 1))()
    i_arr = (ctypes.c_int64 * max(len(iattrs), 1))(*iattrs)
    f_arr = (ctypes.c_double * max(len(fattrs), 1))(*fattrs)
    err = ctypes.create_string_buffer(256)
    status = fn(
        int(op),
        in_ptrs,
        len(inputs),
        out_ptrs,
        i_arr,
        f_arr,
        err,
        len(err),
    )
    del caps
    _raise_on_error(status, err)
    return _wrap_outputs(out_ptrs, n_outputs)


_DTYPE_CODE = {
    np.dtype(np.float32): 0,
    np.dtype(np.float64): 1,
    np.dtype(np.int32): 2,
    np.dtype(np.int64): 3,
    np.dtype(np.int8): 4,
    np.dtype(np.uint8): 5,
    np.dtype(np.bool_): 6,
}


@lru_cache(maxsize=128)
def _ffi_handler_ptr(platform: str, target: str) -> int:
    lib = libraries()[platform]
    sym = getattr(lib, target)
    return int(ctypes.cast(sym, ctypes.c_void_p).value)


def dlpack_call_ffi(
    target: str,
    inputs,
    outputs,
    *,
    attrs=None,
    copy_aliases=None,
    keep_outputs=None,
    platform: str | None = None,
):
    """Invoke any registered XLA FFI handler eagerly on DLPack buffers (zero compile)."""
    platform = _platform_for(inputs) if platform is None else platform
    handler_ptr = _ffi_handler_ptr(platform, target)
    fn = _dlpack_fn(
        platform,
        "tmol_dlpack_call_ffi",
        (
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ),
    )
    single = not isinstance(outputs, (tuple, list))
    out_specs = (outputs,) if single else tuple(outputs)
    n_out = len(out_specs)
    out_dtypes = (ctypes.c_int32 * max(n_out, 1))()
    out_ndims = (ctypes.c_int32 * max(n_out, 1))()
    flat_shapes = []
    for i, spec in enumerate(out_specs):
        out_dtypes[i] = _DTYPE_CODE[np.dtype(spec.dtype)]
        out_ndims[i] = len(spec.shape)
        flat_shapes.extend(int(d) for d in spec.shape)
    out_shapes = (ctypes.c_int64 * max(len(flat_shapes), 1))(*flat_shapes)
    alias_arr = (ctypes.c_int32 * max(n_out, 1))(*((-1,) * max(n_out, 1)))
    if copy_aliases:
        for in_idx, out_idx in copy_aliases.items():
            alias_arr[out_idx] = int(in_idx)
    if keep_outputs is None:
        keep_flags = (1,) * n_out
    else:
        keep_flags = tuple(1 if k else 0 for k in keep_outputs)
    keep_arr = (ctypes.c_int32 * max(n_out, 1))(*keep_flags)
    n_kept = sum(keep_flags)

    attrs = attrs or {}
    n_attrs = len(attrs)
    a_names = (ctypes.c_char_p * max(n_attrs, 1))()
    a_kinds = (ctypes.c_int32 * max(n_attrs, 1))()
    a_i64 = (ctypes.c_int64 * max(n_attrs, 1))()
    a_f64 = (ctypes.c_double * max(n_attrs, 1))()
    i32_flat = []
    i32_offs = [0] * (n_attrs + 1)
    for i, (k, v) in enumerate(attrs.items()):
        a_names[i] = k.encode("utf-8")
        if isinstance(v, (bool, np.bool_)):
            a_kinds[i] = 2
            a_i64[i] = int(bool(v))
        elif isinstance(v, np.int32):
            a_kinds[i] = 3
            a_i64[i] = int(v)
        elif isinstance(v, (int, np.integer)):
            a_kinds[i] = 0
            a_i64[i] = int(v)
        elif isinstance(v, (float, np.floating)):
            a_kinds[i] = 1
            a_f64[i] = float(v)
        else:
            arr = np.asarray(v, dtype=np.int32).ravel()
            a_kinds[i] = 4
            i32_flat.extend(int(x) for x in arr)
        i32_offs[i + 1] = len(i32_flat)
    i32_arr_c = (ctypes.c_int32 * max(len(i32_flat), 1))(*i32_flat)
    i32_offs_c = (ctypes.c_int32 * len(i32_offs))(*i32_offs)

    caps, in_ptrs = _pack_inputs(inputs, platform)
    out_ptrs = (ctypes.c_void_p * max(n_kept, 1))()
    err = ctypes.create_string_buffer(256)
    status = fn(
        handler_ptr,
        in_ptrs,
        len(inputs),
        out_dtypes,
        out_ndims,
        out_shapes,
        alias_arr,
        keep_arr,
        n_out,
        out_ptrs,
        a_names,
        a_kinds,
        a_i64,
        a_f64,
        i32_arr_c,
        i32_offs_c,
        n_attrs,
        err,
        len(err),
    )
    del caps
    _raise_on_error(status, err)
    res = _wrap_outputs(out_ptrs, n_kept)
    return res[0] if (single and n_kept == 1) else res


def dlpack_combine_channels(values, sel_idx, weights, accum=None):
    """Fused zero-compile weighted channel sum: out[j] = (accum[j]?) + sum_k w[k]*values[sel[k], j]."""
    inputs = (values,) if accum is None else (values, accum)
    platform = _platform_for(inputs)
    fn = _dlpack_fn(
        platform,
        "tmol_dlpack_combine_channels",
        (
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ),
    )
    n_sel = len(sel_idx)
    sel_c = (ctypes.c_int32 * max(n_sel, 1))(*(int(i) for i in sel_idx))
    w_c = (ctypes.c_double * max(n_sel, 1))(*(float(w) for w in weights))
    caps, in_ptrs = _pack_inputs(inputs, platform)
    out_ptrs = (ctypes.c_void_p * 1)()
    err = ctypes.create_string_buffer(256)
    status = fn(in_ptrs, len(inputs), out_ptrs, n_sel, sel_c, w_c, err, len(err))
    del caps
    _raise_on_error(status, err)
    return _wrap_outputs(out_ptrs, 1)[0]


def _index_rows_fn(platform: str):
    return _dlpack_fn(
        platform,
        "tmol_dlpack_index_rows",
        (
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ),
    )


def dlpack_gather_rows(src, idx, *, leading_zero: bool = False):
    """Zero-compile row gather: out[pad + i] = src[idx[i]]."""
    platform = _platform_for((src, idx))
    caps, in_ptrs = _pack_inputs((src, idx), platform)
    out_ptrs = (ctypes.c_void_p * 1)()
    err = ctypes.create_string_buffer(256)
    status = _index_rows_fn(platform)(
        0, in_ptrs, 2, out_ptrs, int(bool(leading_zero)), 0, err, len(err)
    )
    del caps
    _raise_on_error(status, err)
    return _wrap_outputs(out_ptrs, 1)[0]


def dlpack_scatter_rows(src, dst_idx, out_rows: int, *, src_offset: int = 0):
    """Zero-compile row scatter: out[dst_idx[i]] = src[i + src_offset]."""
    platform = _platform_for((src, dst_idx))
    caps, in_ptrs = _pack_inputs((src, dst_idx), platform)
    out_ptrs = (ctypes.c_void_p * 1)()
    err = ctypes.create_string_buffer(256)
    status = _index_rows_fn(platform)(
        1, in_ptrs, 2, out_ptrs, int(out_rows), int(src_offset), err, len(err)
    )
    del caps
    _raise_on_error(status, err)
    return _wrap_outputs(out_ptrs, 1)[0]


def dlpack_all_finite(src) -> bool:
    """Zero-compile finiteness check on a 2D float32/float64 array."""
    platform = _platform_for((src,))
    caps, in_ptrs = _pack_inputs((src,), platform)
    out_ptrs = (ctypes.c_void_p * 1)()
    err = ctypes.create_string_buffer(256)
    status = _index_rows_fn(platform)(2, in_ptrs, 1, out_ptrs, 0, 0, err, len(err))
    del caps
    _raise_on_error(status, err)
    return bool(int(np.asarray(_wrap_outputs(out_ptrs, 1)[0])[0]))
