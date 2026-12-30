"""Runtime loader for tmol's pre-compiled C++/CUDA extensions.

Loads a CPU or optional CUDA backend and registers native bindings in ``torch.ops.tmol_*``.
"""

from __future__ import annotations

import importlib
import logging
import math
import re
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from itertools import accumulate, chain, combinations
from threading import RLock

import torch

logger = logging.getLogger(__name__)

_loaded, _native = False, None
_libraries, _registered_namespaces, _load_lock = [], set(), RLock()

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
        hint = (
            "  System libstdc++ is too old for this pre-built wheel "
            "(C++ runtime ABI mismatch).\n"
            "  Fixes:\n"
            "    - Load a newer GCC module and export LD_LIBRARY_PATH to its libstdc++\n"
            "    - conda install -c conda-forge libstdcxx-ng (then set LD_LIBRARY_PATH)\n"
            "    - Use a container with a recent base image\n"
            f"    - {_SOURCE_BUILD}\n"
            "    - Use TMOL_JIT_FALLBACK=1 in a checkout with the build tools installed"
        )
    elif "glibc_" in lower and "libc.so" in lower:
        hint = (
            "  System glibc is too old for this pre-built wheel.\n"
            "  Use a newer OS/container or build locally.\n"
            f"  {_SOURCE_BUILD}"
        )
    elif re.search(r"\bcuda\b|cudnn|cublas", lower):
        hint = (
            "  CUDA runtime libraries may be missing or mismatched.\n"
            "  Fixes: install a PyTorch build with matching CUDA, set CUDA_HOME/LD_LIBRARY_PATH,\n"
            "  or build from source on this machine."
        )
    else:
        hint = (
            "  If you installed a pre-built wheel, verify Python/platform tags, PyTorch >=2.11, and the CUDA major.\n"
            f"  {_SOURCE_BUILD}"
        )
    return f"{msg}\n{hint}"


_AFTER_BACKEND_SELECT = torch._C._dispatch_keyset_full_after(
    torch._C.DispatchKey.BackendSelect
)

# Variadic list-dispatched bridge ops: (list arg index, writable slots per opcode).
_LIST_WRITE_SLOTS = {
    ("tmol_bridge", "lbfgs_op"): (
        1,
        (
            (4, 5, 6),
            (0, 1, 2, 3, 4, 5),
            (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20),
            (0, 3, 4, 6, 7, 8, 9, 10, 11, 12, 14, 15),
            (0, 3, 5, 7, 8, 9, 10, 11, 12, 13, 15, 16),
        ),
    ),
    ("tmol_bridge", "pack_stream_ig"): (2, ((), (2,), (), (7,), (3,), (12, 13, 14))),
}


def _write_slots(spec, args, kwargs):
    op = args[0] if args else kwargs["op"]
    return spec[1][op] if 0 <= op < len(spec[1]) else ()


def _iter_tensor_operands(write_args, list_write_spec, args, kwargs):
    for key, value in chain(enumerate(args), kwargs.items()):
        writable = key in write_args
        if isinstance(value, torch.Tensor):
            yield (key, None), value, writable
        elif isinstance(value, (list, tuple)):
            slots = (
                _write_slots(list_write_spec, args, kwargs)
                if list_write_spec and key in (list_write_spec[0], "args")
                else None
            )
            for j, item in enumerate(value):
                if isinstance(item, torch.Tensor):
                    yield (key, j), item, writable if slots is None else j in slots


def _suffix_gcds(values) -> list[int]:
    return list(accumulate(reversed(values), math.gcd))[::-1]


def _expand_offsets(dims, base: int = 0) -> list[int]:
    offsets = [base]
    for sz, st in dims:
        offsets = [o + k * st for o in offsets for k in range(sz)]
    return offsets


def _span_bounds(dims) -> tuple[int, int]:
    spans = [(sz - 1) * st for sz, st in dims]
    return sum(x for x in spans if x < 0), sum(x for x in spans if x > 0)


def _nonzero_dims(t: torch.Tensor, scale: int = 1) -> list[tuple[int, int, int]]:
    return [
        (abs(st := t.stride(d) * scale), sz, st)
        for d in range(t.dim())
        if (sz := t.size(d)) > 1
    ]


def _distinct_mod(offsets: list[int], mod: int) -> bool:
    return len(offsets) <= mod and len({o % mod for o in offsets}) == len(offsets)


def _block_has_internal_overlap(block: list[tuple[int, int, int]]) -> bool:
    if (n_dims := len(block)) <= 1:
        return False
    if any(
        s1 // (g := math.gcd(s0, s1)) < n0 and s0 // g < n1
        for (s0, n0, _), (s1, n1, _) in combinations(block, 2)
    ):
        return True
    if n_dims == 2:
        return False
    suffix_gcd, inner = _suffix_gcds([s for s, _, _ in block]), [0]
    for k in range(1, n_dims):
        _, sz, st = block[k - 1]
        if len(inner) * sz > 4096:
            break
        inner = [o + j * st for o in inner for j in range(sz)]
        if _distinct_mod(inner, suffix_gcd[k]):
            return _block_has_internal_overlap(block[k:])
    if (numel := math.prod(sz for _, sz, _ in block)) > 65536:
        return not any(
            numel // sz_o <= min(4096, s_o)
            and _distinct_mod(
                _expand_offsets(
                    (sz, st) for i, (_, sz, st) in enumerate(block) if i != idx
                ),
                s_o,
            )
            for idx, (s_o, sz_o, _) in enumerate(block)
        )
    offsets = _expand_offsets((sz, st) for _, sz, st in block)
    return len(set(offsets)) != len(offsets)


def _tensor_has_internal_overlap(t: torch.Tensor) -> bool:
    if t.numel() <= 1 or t.is_contiguous():
        return False
    dims = _nonzero_dims(t)
    if any(s == 0 for s, _, _ in dims):
        return True
    if len(dims) <= 1:
        return False
    dims.sort()
    suffix_gcd, start, span = _suffix_gcds([s for s, _, _ in dims]), 0, 0
    # Split wherever outer strides' GCD exceeds inner span.
    for k in range(1, len(dims)):
        abs_st, sz, _ = dims[k - 1]
        span += (sz - 1) * abs_st
        if suffix_gcd[k] > span:
            if _block_has_internal_overlap(dims[start:k]):
                return True
            start = k
    return _block_has_internal_overlap(dims[start:])


def _span_key(t: torch.Tensor):
    if (numel := t.numel()) == 0:
        return None
    dev, elem = t.device, t.element_size()
    # MPS data_ptr() is an MTLBuffer handle; use storage_offset within shared storage.
    mps = dev.type == "mps"
    base = t.storage_offset() * elem if mps else t.data_ptr()
    if t.is_contiguous():
        lo, hi = base, base + numel * elem
    else:
        dlo, dhi = _span_bounds(
            (sz, t.stride(d)) for d in range(t.dim()) if (sz := t.size(d)) > 1
        )
        lo, hi = base + dlo * elem, base + (dhi + 1) * elem
    return dev, t.untyped_storage()._cdata if mps else None, base, lo, hi


def _spans_overlap(ea, eb) -> bool:
    return (
        ea[0] == eb[0]
        and (ea[1] is None or ea[1] == eb[1])
        and ea[3] < eb[4]
        and eb[3] < ea[4]
    )


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    ea, eb = _span_key(a), _span_key(b)
    if ea is None or eb is None or not _spans_overlap(ea, eb):
        return False
    elem_a, elem_b = a.element_size(), b.element_size()
    dims_a, dims_b = _nonzero_dims(a, elem_a), _nonzero_dims(b, elem_b)
    if not (strides := sorted({s for s, _, _ in chain(dims_a, dims_b) if s})):
        return True
    base_a, base_b = ea[2], eb[2]
    for period in dict.fromkeys(_suffix_gcds(strides)):
        lo_a, hi_a = _span_bounds((sz, bs) for s, sz, bs in dims_a if s % period)
        if (wa := hi_a + elem_a - lo_a) >= period:
            continue
        lo_b, hi_b = _span_bounds((sz, bs) for s, sz, bs in dims_b if s % period)
        if wa + (wb := hi_b + elem_b - lo_b) > period:
            continue
        delta = ((base_b + lo_b) - (base_a + lo_a)) % period
        if delta >= wa and (period - delta) >= wb:
            return False
    nz_a = [(sz, bs) for s, sz, bs in dims_a if s]
    nz_b = [(sz, bs) for s, sz, bs in dims_b if s]
    if math.prod(sz for sz, _ in nz_a) * math.prod(sz for sz, _ in nz_b) > 4096:
        return True
    pa = sorted(_expand_offsets(nz_a, base_a))
    pb = sorted(_expand_offsets(nz_b, base_b))
    ia = ib = 0
    while ia < len(pa) and ib < len(pb):
        if pa[ia] + elem_a <= pb[ib]:
            ia += 1
        elif pb[ib] + elem_b <= pa[ia]:
            ib += 1
        else:
            return True
    return False


_INFERENCE_ERR = (
    "Inplace update to inference tensor outside InferenceMode is not allowed."
)


def _check_ro_aliases(mutated: list[torch.Tensor], readonly, inf_mode: bool) -> None:
    if not (w_spans := [(w, e) for w in mutated if (e := _span_key(w)) is not None]):
        return
    for ro in readonly:
        if (re_ := _span_key(ro)) is None:
            continue
        for w, we in w_spans:
            if _spans_overlap(we, re_) and _tensors_overlap(w, ro):
                raise RuntimeError(
                    _INFERENCE_ERR
                    if not inf_mode and ro.is_inference()
                    else "in-place native mutation aliases a read-only operand."
                )


def _check_mutable(tensor: torch.Tensor, inf_mode: bool, grad_enabled: bool) -> None:
    if inf_mode:
        return
    if tensor.is_inference():
        raise RuntimeError(_INFERENCE_ERR)
    if grad_enabled and tensor.requires_grad:
        kind = (
            "a leaf Variable"
            if tensor.is_leaf
            else ("a view of a Variable" if tensor._is_view() else None)
        )
        raise RuntimeError(
            f"{kind} that requires grad is being used in an in-place operation."
            if kind
            else "in-place native mutation is not supported on a tensor that requires grad."
        )


def _guard_inplace(operator, write_args, list_spec, keyset, *args, **kwargs):
    keyset = keyset & _AFTER_BACKEND_SELECT
    if list_spec and not kwargs:
        tensors, slots = args[list_spec[0]], _write_slots(list_spec, args, kwargs)
        if not slots:
            return operator.redispatch(keyset, *args)
        mutated = [tensors[i] for i in slots if i < len(tensors)]
        readonly = (t for i, t in enumerate(tensors) if i not in slots)
    else:
        mutated, readonly = [], []
        for _, t, write in _iter_tensor_operands(write_args, list_spec, args, kwargs):
            (mutated if write else readonly).append(t)
    inf_mode, grad_enabled = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
    for t in mutated:
        _check_mutable(t, inf_mode, grad_enabled)
    _check_ro_aliases(mutated, readonly, inf_mode)
    out = operator.redispatch(keyset, *args, **kwargs)
    torch.autograd.graph.increment_version(mutated)
    return out


def _map_tensors(value, fn, *, preserve_type: bool = False):
    if isinstance(value, torch.Tensor):
        return fn(None, value)
    if isinstance(value, (list, tuple)):
        if preserve_type:
            ctor = type(value)
        else:
            ctor = list if isinstance(value, list) else tuple
        return ctor(
            fn(j, x) if isinstance(x, torch.Tensor) else x for j, x in enumerate(value)
        )
    return value


def _resolve_negative(operator, write_args, list_write_spec, *args, **kwargs):
    # Resolve views before native boxing so Torch owns the clone's gradient edge.
    operands = list(_iter_tensor_operands(write_args, list_write_spec, args, kwargs))
    if not (neg_operands := [entry for entry in operands if entry[1].is_neg()]):
        return operator(*args, **kwargs)
    inf_mode, grad_en = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
    for slot, tensor, writable in neg_operands:
        if writable:
            _check_mutable(tensor, inf_mode, grad_en)
            if _tensor_has_internal_overlap(tensor):
                raise RuntimeError(
                    "more than one element of the written-to tensor refers to a single memory location"
                )
        if any(
            slot != s2 and (writable or w2) and _tensors_overlap(tensor, t2)
            for s2, t2, w2 in operands
        ):
            raise RuntimeError(
                "in-place native op does not support aliased negative views"
            )
    resolved = {slot: t.resolve_neg() for slot, t, _ in neg_operands}
    writebacks = [(t, resolved[slot]) for slot, t, w in neg_operands if w]

    def rep(k, v):
        return _map_tensors(v, lambda j, t: resolved.get((k, j), t), preserve_type=True)

    out = operator(
        *(rep(i, v) for i, v in enumerate(args)),
        **{k: rep(k, v) for k, v in kwargs.items()},
    )
    if writebacks:
        with torch.no_grad():
            for orig, res in writebacks:
                orig.copy_(res)
        by_id = {id(r): o for o, r in writebacks}
        out = _map_tensors(out, lambda _, t: by_id.get(id(t), t))
    return out


def _register_namespace_dispatch(
    namespace: str, operators: list[str] | None = None
) -> None:
    """Register Autograd, BackendSelect, and Negative handlers for a native namespace."""
    with _load_lock:
        if namespace in _registered_namespaces:
            return
        ops = getattr(torch.ops, namespace)
        if operators is None:
            prefix = f"{namespace}::"
            operators = sorted(
                {
                    s.name[len(prefix) :]
                    for s in torch._C._jit_get_all_schemas()
                    if s.name.startswith(prefix)
                }
            )
        library = torch.library.Library(namespace, "IMPL", "Autograd")
        negative = torch.library.Library(namespace, "IMPL", "Negative")
        backend_select = None
        for operator in operators:
            operation = getattr(ops, operator)
            write_args = frozenset(
                key
                for i, arg in enumerate(operation.default._schema.arguments)
                if arg.is_write
                for key in (i, arg.name)
            )
            list_spec = _LIST_WRITE_SLOTS.get((namespace, operator))
            library.impl(operator, torch.library.fallthrough_kernel)
            negative.impl(
                operator, partial(_resolve_negative, operation, write_args, list_spec)
            )
            if write_args or list_spec is not None:
                backend_select = backend_select or torch.library.Library(
                    namespace, "IMPL", "BackendSelect"
                )
                backend_select.impl(
                    operator,
                    partial(_guard_inplace, operation.default, write_args, list_spec),
                    with_keyset=True,
                )
        _libraries.extend(
            (library, negative, *((backend_select,) if backend_select else ()))
        )
        _registered_namespaces.add(namespace)


def _native_module_name():
    cuda = torch.version.cuda
    if cuda:
        major = cuda.split(".")[0]
        package = f"tmol_ops_cu{major}"
        if importlib.util.find_spec(package) is not None:
            try:
                if version(package) != version("tmol"):
                    raise TmolExtensionIncompatibleError(
                        f"{package} and tmol must have the same version; reinstall tmol[cu{major}]."
                    )
            except PackageNotFoundError:  # A developer source build.
                pass
            return f"{package}._C"
        other = "tmol_ops_cu12" if package.endswith("13") else "tmol_ops_cu13"
        if importlib.util.find_spec(other) is not None:
            raise TmolExtensionIncompatibleError(
                f"Installed {other} does not match PyTorch's CUDA {cuda}. "
                f"Install tmol[cu{major}] or a matching CUDA build of PyTorch."
            )
    return "tmol._C"


def _find_extension_library() -> str | None:
    """Locate the backend selected for the installed PyTorch CUDA major."""
    try:
        spec = importlib.util.find_spec(_native_module_name())
        return None if spec is None else spec.origin
    except (ModuleNotFoundError, ValueError):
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
        _native, _loaded = native, True
        logger.debug("Loaded native backend %s", module_name)


def _backend_flag(attr: str, jit_value, *, required: bool = False) -> bool:
    # Imported lazily because _load_ext imports this module at load time.
    from tmol._load_ext import _ensure_compiled_or_jit

    if _ensure_compiled_or_jit():
        return jit_value() if callable(jit_value) else jit_value
    _ensure_loaded()
    return getattr(_native, attr) if required else getattr(_native, attr, False)


def has_cuda() -> bool:
    """Whether the TMol backend in use includes CUDA kernels."""
    return _backend_flag("has_cuda", torch.cuda.is_available, required=True)


def has_mps() -> bool:
    """Whether the TMol backend in use includes Metal kernels."""
    return _backend_flag("has_mps", False)
