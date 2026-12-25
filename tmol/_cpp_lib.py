"""
Runtime loader for tmol's pre-compiled C++/CUDA extensions.

Loads a CPU or optional CUDA backend and registers its stable native bindings
in the existing ``torch.ops.tmol_*`` namespaces.

Usage::

    from tmol._cpp_lib import _ensure_loaded

    _ensure_loaded()
    # Now torch.ops.tmol_bridge.pose_ljlk etc. are available
"""

from __future__ import annotations

import importlib
import logging
import math
import re
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from threading import RLock

import torch

logger = logging.getLogger(__name__)

_loaded = False
_libraries = []
_registered_namespaces: set[str] = set()
_load_lock = RLock()
_native = None

_SOURCE_BUILD = (
    "Build tmol-core and the PyTorch extensions from the same checkout:\n"
    "    https://rosettacommons.github.io/tmol/latest/installation.html#build-from-source"
)


class TmolExtensionNotBuiltError(Exception):
    """Raised when tmol's C++/CUDA extensions are not available."""

    def __str__(self) -> str:
        return (
            "tmol C++/CUDA extensions are not built.\n"
            "  To use a release, run `python -m pip install tmol` outside the checkout.\n"
            f"  {_SOURCE_BUILD}\n"
            "  For JIT builds in a checkout, set TMOL_JIT_FALLBACK=1 "
            "(requires a C++ compiler, Ninja and, for CUDA, nvcc).\n"
        )


class TmolExtensionIncompatibleError(Exception):
    """Raised when the compiled extension is incompatible with the current environment."""

    def __init__(self, details: str = "") -> None:
        self.details = details

    def __str__(self) -> str:
        return (
            "tmol C++/CUDA extensions could not be loaded in this environment.\n"
            f"  {self.details}\n"
        )


def _extension_load_error_details(exc: OSError) -> str:
    """Turn a dynamic-loader failure into actionable guidance."""
    msg = str(exc).strip()
    lower = msg.lower()

    if "glibcxx_" in lower or "libstdc++.so" in lower:
        return (
            f"{msg}\n"
            "  System libstdc++ is too old for this pre-built wheel "
            "(C++ runtime ABI mismatch).\n"
            "  Fixes:\n"
            "    - Load a newer GCC module and export LD_LIBRARY_PATH to its libstdc++\n"
            "    - conda install -c conda-forge libstdcxx-ng (then set LD_LIBRARY_PATH)\n"
            "    - Use a container with a recent base image\n"
            f"    - {_SOURCE_BUILD}\n"
            "    - Use TMOL_JIT_FALLBACK=1 in a checkout with the build tools installed"
        )

    if "glibc_" in lower and "libc.so" in lower:
        return (
            f"{msg}\n"
            "  System glibc is too old for this pre-built wheel.\n"
            "  Use a newer OS/container or build locally.\n"
            f"  {_SOURCE_BUILD}"
        )

    if re.search(r"\bcuda\b|cudnn|cublas", lower):
        return (
            f"{msg}\n"
            "  CUDA runtime libraries may be missing or mismatched.\n"
            "  Fixes: install a PyTorch build with matching CUDA, set CUDA_HOME/LD_LIBRARY_PATH,\n"
            "  or build from source on this machine."
        )

    return (
        f"{msg}\n"
        "  If you installed a pre-built wheel, verify Python/platform tags, PyTorch >=2.11, and the CUDA major.\n"
        f"  {_SOURCE_BUILD}"
    )


_AFTER_BACKEND_SELECT_RAW = torch._C._dispatch_keyset_full_after(
    torch._C.DispatchKey.BackendSelect
).raw_repr()
_dispatch_keys = torch._C._dispatch_keys
_dispatch_keyset_from_raw = torch._C.DispatchKeySet.from_raw_repr
_tls_include_set = torch._C._dispatch_tls_local_include_set
_tls_exclude_set = torch._C._dispatch_tls_local_exclude_set
_is_inference_mode_enabled = torch.is_inference_mode_enabled
_is_grad_enabled = torch.is_grad_enabled
_increment_version = torch.autograd.graph.increment_version


def _redispatch_keyset(tensors) -> torch._C.DispatchKeySet:
    raw = _tls_include_set().raw_repr()
    for t in tensors:
        raw |= _dispatch_keys(t).raw_repr()
    return _dispatch_keyset_from_raw(
        raw & ~_tls_exclude_set().raw_repr() & _AFTER_BACKEND_SELECT_RAW
    )


# Variadic list-dispatched bridge ops select writable slots by opcode:
# (op_arg_idx, list_arg_idx, {opcode: (writable_tuple, writable_frozenset)}).
_LIST_WRITE_SLOTS = {
    ("tmol_bridge", "lbfgs_op"): (
        0,
        1,
        {
            op: (slots, frozenset(slots))
            for op, slots in {
                0: (4, 5, 6),
                1: (0, 1, 2, 3, 4, 5),
                2: (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20),
                3: (0, 3, 4, 6, 7, 8, 9, 10, 11, 12, 14, 15),
                4: (0, 3, 5, 7, 8, 9, 10, 11, 12, 13, 15, 16),
            }.items()
        },
    ),
    ("tmol_bridge", "pack_stream_ig"): (
        0,
        2,
        {
            op: (slots, frozenset(slots))
            for op, slots in {
                0: (),
                1: (2,),
                2: (),
                3: (7,),
                4: (3,),
                5: (12, 13, 14),
            }.items()
        },
    ),
}


def _list_writable_indices(list_write_spec, args, kwargs):
    if list_write_spec is None:
        return None
    op_idx, list_idx, op_map = list_write_spec
    if op_idx < len(args):
        op_val = args[op_idx]
    else:
        op_val = kwargs.get("op")
    try:
        op_int = op_val if type(op_val) is int else int(op_val)
    except (TypeError, ValueError):
        return (list_idx, frozenset())
    entry = op_map.get(op_int)
    return (list_idx, frozenset() if entry is None else entry[1])


def _iter_tensor_operands(write_args, list_write_spec, args, kwargs):
    list_spec = _list_writable_indices(list_write_spec, args, kwargs)
    list_idx = None if list_spec is None else list_spec[0]
    list_slots = None if list_spec is None else list_spec[1]
    for i, value in enumerate(args):
        if isinstance(value, torch.Tensor):
            yield ((i, None), value, i in write_args)
        elif isinstance(value, (list, tuple)):
            arg_writable = i in write_args
            for j, item in enumerate(value):
                if isinstance(item, torch.Tensor):
                    writable = (
                        j in list_slots
                        if list_idx is not None and i == list_idx
                        else arg_writable
                    )
                    yield ((i, j), item, writable)
    for name, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            yield ((name, None), value, name in write_args)
        elif isinstance(value, (list, tuple)):
            arg_writable = name in write_args
            for j, item in enumerate(value):
                if isinstance(item, torch.Tensor):
                    writable = (
                        j in list_slots
                        if list_idx is not None and name == "args"
                        else arg_writable
                    )
                    yield ((name, j), item, writable)


def _can_peel_outer_residue(block: list[tuple[int, int, int]]) -> bool:
    for outer_idx, (s_outer, _, _) in enumerate(block):
        inner_numel = 1
        for i, (_, sz, _) in enumerate(block):
            if i != outer_idx:
                inner_numel *= sz
                if inner_numel > 4096 or inner_numel > s_outer:
                    break
        if inner_numel <= 4096 and inner_numel <= s_outer:
            inner_offsets = [0]
            for i, (_, sz, st) in enumerate(block):
                if i != outer_idx:
                    inner_offsets = [
                        o + j * st for o in inner_offsets for j in range(sz)
                    ]
            if len({o % s_outer for o in inner_offsets}) == inner_numel:
                return True
    return False


def _peel_prefix_residues(block: list[tuple[int, int, int]]) -> int:
    n_dims = len(block)
    suffix_gcd = [0] * n_dims
    suffix_gcd[n_dims - 1] = block[n_dims - 1][0]
    for i in range(n_dims - 2, -1, -1):
        suffix_gcd[i] = math.gcd(block[i][0], suffix_gcd[i + 1])
    inner_offsets = [0]
    inner_numel = 1
    for k in range(1, n_dims):
        _, sz, st = block[k - 1]
        inner_numel *= sz
        if inner_numel > 4096:
            return 0
        inner_offsets = [o + j * st for o in inner_offsets for j in range(sz)]
        g = suffix_gcd[k]
        if inner_numel <= g and len({o % g for o in inner_offsets}) == inner_numel:
            return k
    return 0


def _block_has_internal_overlap(block: list[tuple[int, int, int]]) -> bool:
    n_dims = len(block)
    if n_dims <= 1:
        return False
    if n_dims == 2:
        (s0, n0, _), (s1, n1, _) = block
        g = math.gcd(s0, s1)
        return (s1 // g) < n0 and (s0 // g) < n1
    for i in range(n_dims):
        s0, n0, _ = block[i]
        for j in range(i + 1, n_dims):
            s1, n1, _ = block[j]
            g = math.gcd(s0, s1)
            if (s1 // g) < n0 and (s0 // g) < n1:
                return True
    peel_k = _peel_prefix_residues(block)
    if peel_k:
        return _block_has_internal_overlap(block[peel_k:])
    block_numel = 1
    for _, sz, _ in block:
        block_numel *= sz
        if block_numel > 65536:
            return not _can_peel_outer_residue(block)
    offsets = [0]
    for _, sz, st in block:
        offsets = [o + k * st for o in offsets for k in range(sz)]
    return len(set(offsets)) != len(offsets)


def _tensor_has_internal_overlap(t: torch.Tensor) -> bool:
    if t.numel() <= 1 or t.is_contiguous():
        return False
    dims = []
    for d in range(t.dim()):
        sz = t.size(d)
        if sz > 1:
            st = t.stride(d)
            if st == 0:
                return True
            dims.append((abs(st), sz, st))
    if len(dims) <= 1:
        return False
    dims.sort()
    m = len(dims)
    prefix_span = [0] * (m + 1)
    for i, (abs_st, sz, _) in enumerate(dims):
        prefix_span[i + 1] = prefix_span[i] + (sz - 1) * abs_st
    suffix_gcd = [0] * m
    suffix_gcd[m - 1] = dims[m - 1][0]
    for i in range(m - 2, -1, -1):
        suffix_gcd[i] = math.gcd(dims[i][0], suffix_gcd[i + 1])
    # Split wherever outer strides' GCD exceeds inner span (subsumes outer-dim peeling).
    start = 0
    for k in range(1, m):
        if suffix_gcd[k] > prefix_span[k]:
            if _block_has_internal_overlap(dims[start:k]):
                return True
            start = k
    return _block_has_internal_overlap(dims[start:m])


def _tensor_base_addr(t: torch.Tensor) -> int:
    # On PyTorch MPS, data_ptr() returns an id<MTLBuffer> Objective-C handle
    # rather than a flat byte address, so byte offsets within a shared storage
    # must be computed from storage_offset * element_size.
    if t.device.type == "mps":
        return t.storage_offset() * t.element_size()
    return t.data_ptr()


def _tensor_byte_span(t: torch.Tensor):
    numel = t.numel()
    if numel == 0:
        return None
    elem = t.element_size()
    base = _tensor_base_addr(t)
    if t.is_contiguous():
        return (base, base + numel * elem)
    lo = 0
    hi = 0
    for d in range(t.dim()):
        sz = t.size(d)
        if sz > 1:
            span = (sz - 1) * t.stride(d)
            if span < 0:
                lo += span
            else:
                hi += span
    return (base + lo * elem, base + (hi + 1) * elem)


def _collect_byte_dims(t: torch.Tensor):
    elem = t.element_size()
    dims = []
    pos_strides = set()
    for d in range(t.dim()):
        sz = t.size(d)
        if sz > 1:
            bs = t.stride(d) * elem
            abs_bs = abs(bs)
            dims.append((abs_bs, bs, sz))
            if abs_bs > 0:
                pos_strides.add(abs_bs)
    return elem, dims, pos_strides


def _periodic_slab_bounds(dims, elem: int, period: int) -> tuple[int, int]:
    inner_lo = 0
    inner_hi = elem
    for abs_bs, bs, sz in dims:
        if abs_bs % period != 0:
            span = (sz - 1) * bs
            if span < 0:
                inner_lo += span
            else:
                inner_hi += span
    return inner_lo, inner_hi - inner_lo


def _effective_byte_numel(dims) -> int:
    n = 1
    for abs_bs, _, sz in dims:
        if abs_bs > 0:
            n *= sz
            if n > 4096:
                return n
    return n


def _sorted_byte_ptrs(base: int, dims) -> list[int]:
    ptrs = [base]
    for abs_bs, bs, sz in dims:
        if abs_bs > 0:
            ptrs = [p + k * bs for p in ptrs for k in range(sz)]
    ptrs.sort()
    return ptrs


def _small_tensors_overlap(
    base_a: int, elem_a: int, dims_a, base_b: int, elem_b: int, dims_b
) -> bool:
    na = _effective_byte_numel(dims_a)
    nb = _effective_byte_numel(dims_b)
    if na > 4096 or nb > 4096 or na * nb > 4096:
        return True
    ptrs_a = _sorted_byte_ptrs(base_a, dims_a)
    ptrs_b = _sorted_byte_ptrs(base_b, dims_b)
    ia = 0
    ib = 0
    len_a = len(ptrs_a)
    len_b = len(ptrs_b)
    while ia < len_a and ib < len_b:
        a_lo = ptrs_a[ia]
        b_lo = ptrs_b[ib]
        if a_lo + elem_a <= b_lo:
            ia += 1
        elif b_lo + elem_b <= a_lo:
            ib += 1
        else:
            return True
    return False


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    if a.device.type == "mps" and (
        a.untyped_storage()._cdata != b.untyped_storage()._cdata
    ):
        return False
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    if not (span_a[0] < span_b[1] and span_b[0] < span_a[1]):
        return False
    elem_a, dims_a, strides_a = _collect_byte_dims(a)
    elem_b, dims_b, strides_b = _collect_byte_dims(b)
    sorted_strides = sorted(strides_a | strides_b)
    if not sorted_strides:
        return True
    base_a = _tensor_base_addr(a)
    base_b = _tensor_base_addr(b)
    tested = set()
    for idx in range(len(sorted_strides)):
        period = math.gcd(*sorted_strides[idx:])
        if period == 0 or period in tested:
            continue
        tested.add(period)
        inner_lo_a, width_a = _periodic_slab_bounds(dims_a, elem_a, period)
        if width_a >= period:
            continue
        inner_lo_b, width_b = _periodic_slab_bounds(dims_b, elem_b, period)
        if width_a + width_b > period:
            continue
        delta = ((base_b + inner_lo_b) - (base_a + inner_lo_a)) % period
        if delta >= width_a and (period - delta) >= width_b:
            return False
    return _small_tensors_overlap(base_a, elem_a, dims_a, base_b, elem_b, dims_b)


def _raise_grad_inplace(tensor: torch.Tensor) -> None:
    if tensor.is_leaf:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )
    if tensor._is_view():
        raise RuntimeError(
            "a view of a Variable that requires grad is being used in an in-place operation."
        )
    raise RuntimeError(
        "in-place native mutation is not supported on a tensor that requires grad."
    )


def _raise_if_overlapping(w: torch.Tensor, ro: torch.Tensor, inf_mode: bool) -> None:
    if _tensors_overlap(w, ro):
        if not inf_mode and ro.is_inference():
            raise RuntimeError(
                "Inplace update to inference tensor outside InferenceMode is not allowed."
            )
        raise RuntimeError("in-place native mutation aliases a read-only operand.")


def _check_ro_aliases(mutated: list[torch.Tensor], readonly, inf_mode: bool) -> None:
    w_spans = []
    for w in mutated:
        nb = w.nbytes
        if not nb:
            continue
        w_dev = w.device
        w_key = w.untyped_storage()._cdata if w_dev.type == "mps" else None
        if w.is_contiguous():
            lo = _tensor_base_addr(w)
            w_spans.append((w, w_dev, w_key, lo, lo + nb))
        else:
            lo, hi = _tensor_byte_span(w)
            w_spans.append((w, w_dev, w_key, lo, hi))
    if not w_spans:
        return
    if len(w_spans) == 1:
        w0, w_dev, w_key, w_lo, w_hi = w_spans[0]
        for ro in readonly:
            nb = ro.nbytes
            if not nb or ro.device != w_dev:
                continue
            if w_key is not None and ro.untyped_storage()._cdata != w_key:
                continue
            if ro.is_contiguous():
                ro_lo = _tensor_base_addr(ro)
                ro_hi = ro_lo + nb
            else:
                ro_lo, ro_hi = _tensor_byte_span(ro)
            if w_lo < ro_hi and ro_lo < w_hi:
                _raise_if_overlapping(w0, ro, inf_mode)
        return
    for ro in readonly:
        nb = ro.nbytes
        if not nb:
            continue
        ro_dev = ro.device
        ro_key = ro.untyped_storage()._cdata if ro_dev.type == "mps" else None
        if ro.is_contiguous():
            ro_lo = _tensor_base_addr(ro)
            ro_hi = ro_lo + nb
        else:
            ro_lo, ro_hi = _tensor_byte_span(ro)
        for w, w_dev, w_key, w_lo, w_hi in w_spans:
            if ro_dev != w_dev:
                continue
            if w_key is not None and ro_key != w_key:
                continue
            if w_lo < ro_hi and ro_lo < w_hi:
                _raise_if_overlapping(w, ro, inf_mode)


def _guard_inplace_general(operator, write_args, list_write_spec, *args, **kwargs):
    mutated = []
    readonly = []
    for _, t, writable in _iter_tensor_operands(
        write_args, list_write_spec, args, kwargs
    ):
        if writable:
            mutated.append(t)
        else:
            readonly.append(t)

    inf_mode = _is_inference_mode_enabled()
    if not inf_mode:
        grad_en = _is_grad_enabled()
        for tensor in mutated:
            if tensor.is_inference():
                raise RuntimeError(
                    "Inplace update to inference tensor outside InferenceMode is not allowed."
                )
            if grad_en and tensor.requires_grad:
                _raise_grad_inplace(tensor)
    if mutated and readonly:
        _check_ro_aliases(mutated, readonly, inf_mode)

    out = operator.redispatch(
        _redispatch_keyset((*mutated, *readonly)), *args, **kwargs
    )
    if mutated:
        if inf_mode:
            non_inf = [t for t in mutated if not t.is_inference()]
            if non_inf:
                _increment_version(non_inf)
        else:
            _increment_version(mutated)
    return out


def _guard_inplace_list(
    operator, op_idx, list_idx, op_map, write_args, list_write_spec, *args, **kwargs
):
    if kwargs or list_idx >= len(args):
        return _guard_inplace_general(
            operator, write_args, list_write_spec, *args, **kwargs
        )
    tensors = args[list_idx]
    op_val = args[op_idx]
    try:
        op_int = op_val if type(op_val) is int else int(op_val)
    except (TypeError, ValueError):
        return operator.redispatch(_redispatch_keyset(tensors), *args)
    entry = op_map.get(op_int)
    if entry is None:
        return operator.redispatch(_redispatch_keyset(tensors), *args)
    write_tuple, write_set = entry
    if not write_tuple:
        return operator.redispatch(_redispatch_keyset(tensors), *args)
    n = len(tensors)
    mutated = [tensors[j] for j in write_tuple if j < n]
    inf_mode = _is_inference_mode_enabled()
    if not inf_mode:
        grad_en = _is_grad_enabled()
        for tensor in mutated:
            if tensor.is_inference():
                raise RuntimeError(
                    "Inplace update to inference tensor outside InferenceMode is not allowed."
                )
            if grad_en and tensor.requires_grad:
                _raise_grad_inplace(tensor)
    if mutated:
        _check_ro_aliases(
            mutated,
            (ro for j, ro in enumerate(tensors) if j not in write_set),
            inf_mode,
        )

    out = operator.redispatch(_redispatch_keyset(tensors), *args)
    if mutated:
        if inf_mode:
            non_inf = [t for t in mutated if not t.is_inference()]
            if non_inf:
                _increment_version(non_inf)
        else:
            _increment_version(mutated)
    return out


def _guard_inplace_pos(
    operator, write_pos, ro_pos, min_args, write_args, *args, **kwargs
):
    if kwargs or len(args) < min_args:
        return _guard_inplace_general(operator, write_args, None, *args, **kwargs)
    mutated = [args[i] for i in write_pos]
    inf_mode = _is_inference_mode_enabled()
    if not inf_mode:
        grad_en = _is_grad_enabled()
        for tensor in mutated:
            if tensor.is_inference():
                raise RuntimeError(
                    "Inplace update to inference tensor outside InferenceMode is not allowed."
                )
            if grad_en and tensor.requires_grad:
                _raise_grad_inplace(tensor)
    if ro_pos:
        _check_ro_aliases(mutated, (args[i] for i in ro_pos), inf_mode)

    out = operator.redispatch(
        _redispatch_keyset((*mutated, *(args[i] for i in ro_pos))), *args
    )
    if inf_mode:
        non_inf = [t for t in mutated if not t.is_inference()]
        if non_inf:
            _increment_version(non_inf)
    else:
        _increment_version(mutated)
    return out


_guard_inplace = _guard_inplace_general


def _replace_resolved(out, resolved_to_orig):
    if isinstance(out, torch.Tensor):
        return resolved_to_orig.get(id(out), out)
    if isinstance(out, list):
        return [resolved_to_orig.get(id(item), item) for item in out]
    if isinstance(out, tuple):
        return tuple(resolved_to_orig.get(id(item), item) for item in out)
    return out


def _resolve_negative(operator, write_args, list_write_spec, *args, **kwargs):
    # Resolve views before native boxing so Torch owns the clone's gradient edge.
    operands = list(_iter_tensor_operands(write_args, list_write_spec, args, kwargs))
    neg_operands = [entry for entry in operands if entry[1].is_neg()]
    if not neg_operands:
        return operator(*args, **kwargs)

    # Validate writable layouts and cross-operand aliasing BEFORE cloning or
    # mutating anything so errors cannot leave partial unversioned state.
    inf_mode = _is_inference_mode_enabled()
    grad_en = _is_grad_enabled()
    for slot, tensor, writable in neg_operands:
        if writable:
            if not inf_mode:
                if tensor.is_inference():
                    raise RuntimeError(
                        "Inplace update to inference tensor outside InferenceMode is not allowed."
                    )
                if grad_en and tensor.requires_grad:
                    _raise_grad_inplace(tensor)
            if _tensor_has_internal_overlap(tensor):
                raise RuntimeError(
                    "more than one element of the written-to tensor refers to a single memory location"
                )
        for other_slot, other_tensor, other_writable in operands:
            if slot == other_slot:
                continue
            if (writable or other_writable) and _tensors_overlap(tensor, other_tensor):
                raise RuntimeError(
                    "in-place native op does not support aliased negative views"
                )

    writebacks = []
    resolved_by_slot = {}
    for slot, tensor, writable in neg_operands:
        resolved = tensor.resolve_neg()
        resolved_by_slot[slot] = resolved
        if writable:
            writebacks.append((tensor, resolved))

    def replace_arg(arg_key, value):
        if isinstance(value, torch.Tensor):
            return resolved_by_slot.get((arg_key, None), value)
        if isinstance(value, (list, tuple)):
            return type(value)(
                resolved_by_slot.get((arg_key, j), item) for j, item in enumerate(value)
            )
        return value

    out = operator(
        *(replace_arg(i, value) for i, value in enumerate(args)),
        **{name: replace_arg(name, value) for name, value in kwargs.items()},
    )
    if writebacks:
        resolved_to_orig = {id(resolved): orig for orig, resolved in writebacks}
        with torch.no_grad():
            for orig, resolved in writebacks:
                orig.copy_(resolved)
        out = _replace_resolved(out, resolved_to_orig)
    return out


def _make_inplace_guard(operation, schema, write_args, list_write_spec):
    overload = operation.default
    if list_write_spec is not None:
        op_idx, list_idx, op_map = list_write_spec
        return partial(
            _guard_inplace_list,
            overload,
            op_idx,
            list_idx,
            op_map,
            write_args,
            list_write_spec,
        )
    schema_args = schema.arguments
    if all(
        not ("Tensor" in str(arg.type) and str(arg.type) != "Tensor")
        for arg in schema_args
    ):
        write_pos = tuple(
            i
            for i, arg in enumerate(schema_args)
            if arg.is_write and str(arg.type) == "Tensor"
        )
        ro_pos = tuple(
            i
            for i, arg in enumerate(schema_args)
            if not arg.is_write and str(arg.type) == "Tensor"
        )
        if write_pos:
            min_args = max((*write_pos, *ro_pos)) + 1
            return partial(
                _guard_inplace_pos,
                overload,
                write_pos,
                ro_pos,
                min_args,
                write_args,
            )
    return partial(_guard_inplace_general, overload, write_args, None)


def _discover_namespace_operators(namespace: str) -> list[str]:
    """List operators registered in the C++ dispatcher for ``namespace``."""
    prefix = f"{namespace}::"
    found = set()
    for schema in torch._C._jit_get_all_schemas():
        if schema.name.startswith(prefix):
            found.add(schema.name[len(prefix) :])
    return sorted(found)


def _register_namespace_dispatch(
    namespace: str, operators: list[str] | None = None
) -> None:
    """Register Autograd, BackendSelect, and Negative handlers for a native namespace."""
    with _load_lock:
        if namespace in _registered_namespaces:
            return
        ops = getattr(torch.ops, namespace)
        if operators is None:
            operators = _discover_namespace_operators(namespace)
        # Native operators attach their own autograd nodes. A dispatcher
        # fallthrough (not a Python callback) lets view keys resolve first,
        # while mutable ops keep BackendSelect guards for inference/autograd/versions.
        library = torch.library.Library(namespace, "IMPL", "Autograd")
        negative = torch.library.Library(namespace, "IMPL", "Negative")
        backend_select = None
        for operator in operators:
            operation = getattr(ops, operator)
            schema = operation.default._schema
            write_args = frozenset(
                key
                for i, arg in enumerate(schema.arguments)
                if arg.is_write
                for key in (i, arg.name)
            )
            list_write_spec = _LIST_WRITE_SLOTS.get((namespace, operator))
            library.impl(operator, torch.library.fallthrough_kernel)
            negative.impl(
                operator,
                partial(_resolve_negative, operation, write_args, list_write_spec),
            )
            if write_args or list_write_spec is not None:
                if backend_select is None:
                    backend_select = torch.library.Library(
                        namespace, "IMPL", "BackendSelect"
                    )
                backend_select.impl(
                    operator,
                    _make_inplace_guard(operation, schema, write_args, list_write_spec),
                )
        _libraries.extend((library, negative))
        if backend_select is not None:
            _libraries.append(backend_select)
        _registered_namespaces.add(namespace)


def _native_module_name():
    cuda = torch.version.cuda
    if cuda:
        package = f"tmol_ops_cu{cuda.split('.')[0]}"
        if importlib.util.find_spec(package) is not None:
            try:
                if version(package) != version("tmol"):
                    raise TmolExtensionIncompatibleError(
                        f"{package} and tmol must have the same version; reinstall tmol[cu{cuda.split('.')[0]}]."
                    )
            except PackageNotFoundError:  # A developer source build.
                pass
            return f"{package}._C"
        other = "tmol_ops_cu12" if package.endswith("13") else "tmol_ops_cu13"
        if importlib.util.find_spec(other) is not None:
            raise TmolExtensionIncompatibleError(
                f"Installed {other} does not match PyTorch's CUDA {cuda}. "
                f"Install tmol[cu{cuda.split('.')[0]}] or a matching CUDA build of PyTorch."
            )
    return "tmol._C"


def _find_extension_library() -> str | None:
    """Locate the backend selected for the installed PyTorch CUDA major."""
    try:
        spec = importlib.util.find_spec(_native_module_name())
        if spec is not None:
            return spec.origin
    except (ModuleNotFoundError, ValueError):
        pass
    return None


def _ensure_loaded() -> None:
    """Load one native backend and register its operators."""
    global _loaded, _native
    with _load_lock:
        if _loaded:
            return
        module_name = _native_module_name()
        if _find_extension_library() is None:
            raise TmolExtensionNotBuiltError()
        try:
            native = importlib.import_module(module_name)
            for namespace, operators in native._operators.items():
                _register_namespace_dispatch(namespace, operators)
        except (ImportError, OSError) as exc:
            raise TmolExtensionIncompatibleError(
                _extension_load_error_details(exc)
            ) from exc
        _native = native
        _loaded = True
        logger.debug("Loaded native backend %s", module_name)


def has_cuda() -> bool:
    """Whether the TMol backend in use includes CUDA kernels (independent of GPU availability).

    In JIT mode (``TMOL_USE_JIT=1``, or the ``TMOL_JIT_FALLBACK`` fallback) the
    precompiled library must not be loaded: JIT builds have already registered
    the same operators, and loading it would register them a second time.
    JIT compiles CUDA sources exactly when ``torch.cuda.is_available()``, so
    that is the answer there.
    """
    # Imported here because _load_ext imports this module at load time.
    from tmol._load_ext import _ensure_compiled_or_jit

    if _ensure_compiled_or_jit():
        return torch.cuda.is_available()
    _ensure_loaded()
    return _native.has_cuda


def has_mps() -> bool:
    """Whether the TMol backend in use includes Metal kernels (independent of GPU availability).

    JIT builds compile only the CPU and CUDA operator sources; the Metal
    backend exists only in the CMake build (``TMOL_ENABLE_MPS``). So in JIT
    mode there are no Metal kernels, and the precompiled library must not be
    loaded to find out: its operators would be registered a second time.
    """
    # Imported here because _load_ext imports this module at load time.
    from tmol._load_ext import _ensure_compiled_or_jit

    if _ensure_compiled_or_jit():
        return False
    _ensure_loaded()
    return getattr(_native, "has_mps", False)
