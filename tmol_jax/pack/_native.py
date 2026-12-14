"""Native execution for chi sampling and conformer initialization."""

import ctypes
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.pack.dunbrack import (
    DUNBRACK_SAMPLING_TABLE_ARGUMENTS as _TABLE_ARGUMENTS,
)
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._dlpack import dlpack_call_ffi
from tmol_jax._ffi import encode_i64
from tmol_jax._host import invoke
from tmol_jax.score._native import cfunc, register


@partial(jit_without_autotuning, static_argnames=("flip",))
def reset_opth_dofs(
    dofs, ideal, types, offsets, selected, atoms, downstream, counts, *, flip
):
    if not flip or not selected.size or not downstream.shape[1]:
        return dofs
    sel_types = types[selected]
    active = jnp.any(atoms >= 0, axis=1)
    slots = jnp.arange(downstream.shape[1], dtype=jnp.int32)[None, :]
    reset = active[:, None] & (slots < counts[sel_types][:, None])
    atom = jnp.where(reset, downstream[sel_types], -1)
    valid = atom >= 0
    source = jnp.where(valid, sel_types[:, None] * ideal.shape[1] + atom, 0).reshape(-1)
    target = jnp.where(
        valid, offsets[selected][:, None] + atom + 1, dofs.shape[0]
    ).reshape(-1)
    values = ideal.reshape(-1, 9)[source]
    return dofs.at[target].set(values, mode="drop", unique_indices=True)


def _conformer_dofs(
    dofs, arguments, *, target, sampler=None, n_rows=None, root_shift=0
):
    attrs = {} if sampler is None else {"sampler": np.int64(sampler)}
    if n_rows is not None:
        attrs.update(n_rows=np.int64(n_rows), root_shift=np.int64(root_shift))
    if not isinstance(dofs, jax.core.Tracer):
        return dlpack_call_ffi(
            target,
            (dofs, *arguments),
            jax.ShapeDtypeStruct(dofs.shape, dofs.dtype),
            attrs=attrs,
            copy_aliases={0: 0},
        )
    return _conformer_dofs_jit(
        dofs,
        arguments,
        target=target,
        sampler=sampler,
        n_rows=n_rows,
        root_shift=root_shift,
    )


@partial(
    jit_without_autotuning,
    static_argnames=("target", "sampler", "n_rows", "root_shift"),
)
def _conformer_dofs_jit(
    dofs, arguments, *, target, sampler=None, n_rows=None, root_shift=0
):
    register(target)
    attrs = {} if sampler is None else {"sampler": np.int64(sampler)}
    if n_rows is not None:
        attrs.update(n_rows=np.int64(n_rows), root_shift=np.int64(root_shift))
    return jax.ffi.ffi_call(
        target,
        jax.ShapeDtypeStruct(dofs.shape, dofs.dtype),
        input_output_aliases={0: 0},
        vmap_method="sequential",
    )(dofs, *arguments, **attrs)


def copy_conformer_dofs(dofs, source, *metadata, sampler):
    return _conformer_dofs(
        dofs, (source, *metadata), target="tmol_copy_conformer_dofs", sampler=sampler
    )


def assign_conformer_chi(dofs, chi, *metadata):
    return _conformer_dofs(dofs, (chi, *metadata), target="tmol_assign_conformer_chi")


def correct_conformer_chi(dofs, chi, trial_coordinates, *metadata):
    return _conformer_dofs(
        dofs, (chi, trial_coordinates, *metadata), target="tmol_correct_conformer_chi"
    )


def copy_conformer_rows(
    values,
    source,
    source_offsets,
    target_offsets,
    packed_offsets,
    *,
    n_rows,
    root_shift=0,
):
    return _conformer_dofs(
        values,
        (source, source_offsets, target_offsets, packed_offsets),
        target="tmol_copy_conformer_rows",
        n_rows=n_rows,
        root_shift=root_shift,
    )


_INT64_TABLES = frozenset(
    (
        "rotprob_table_sizes",
        "rotprob_table_strides",
        "rotmean_table_sizes",
        "rotmean_table_strides",
        "semirot_table_sizes",
        "semirot_table_strides",
        "n_rotamers_for_tableset",
        "sorted_rotamer_2_rotamer",
    )
)


def _sampling_array(value, dtype, wide=False):
    value = np.asarray(value)
    if value.dtype.kind == "f":
        return value.astype(dtype, copy=False)
    if value.dtype.kind == "b":
        return value
    if value.dtype.kind not in "iu":
        raise TypeError("sampling indices must be integers")
    return (
        value.astype(np.int64, copy=False)
        if wide
        else check_int32(value, "sampling indices exceed int32")
    )


def _sampling_buffer(value):
    value = np.ascontiguousarray(value)
    return encode_i64(value) if value.dtype == np.int64 else value


def _sampling_put(value, device):
    return jax.device_put(_sampling_buffer(value), device)


class SamplingStorage:
    """Typed runtime buffers owned by one immutable sampler parameter snapshot."""

    def __init__(self, tables):
        self.tables, self._host, self._device = tables, {}, {}

    def host(self, dtype):
        dtype = np.dtype(dtype)
        if dtype not in self._host:
            arrays = tuple(
                np.ascontiguousarray(
                    _sampling_array(
                        self.tables.sampling_db[n], dtype, n in _INT64_TABLES
                    )
                )
                for n in _TABLE_ARGUMENTS
            )
            for v in arrays:
                v.setflags(write=False)
            self._host[dtype] = arrays
        return self._host[dtype]

    def device(self, dtype, device):
        key = (np.dtype(dtype), device)
        if key not in self._device:
            t = self.host(dtype)
            self._device[key] = jax.device_put(
                tuple(map(_sampling_buffer, t[:13] + t[23:27])), device
            )
        return self._device[key]


def _sampling_inputs(tables, coordinates, request):
    if isinstance(coordinates, jax.core.Tracer):
        raise TypeError("dynamic chi sampling requires eager coordinates")
    coordinates = np.asarray(coordinates)
    if coordinates.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("sampling coordinates must be float32 or float64")
    if coordinates.dtype == np.float64 and not jax.config.x64_enabled:
        raise ValueError("float64 sampling requires JAX x64 to preserve output dtype")
    array = partial(_sampling_array, dtype=coordinates.dtype)
    arguments = (
        tables.host(coordinates.dtype)
        if isinstance(tables, SamplingStorage)
        else tuple(
            array(tables.sampling_db[n], wide=n in _INT64_TABLES)
            for n in _TABLE_ARGUMENTS
        )
    )
    return coordinates, arguments, tuple(array(v) for v in request)


@lru_cache(maxsize=1)
def _cuda_sampling():
    for target in ("tmol_sampling_plan", "tmol_sampling_emit"):
        register(target, platform="cuda")
    return cfunc(
        "cuda",
        "tmol_sampling_workspace_bytes",
        (ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int),
        ctypes.c_uint64,
    )


def sample_chi(tables, coordinates, *request, max_samples_per_restype=0):
    """Execute common sampling on the coordinates' device, without host fallback."""
    if isinstance(coordinates, jax.core.Tracer):
        raise TypeError("dynamic chi sampling requires eager coordinates")
    device = coordinates.device if isinstance(coordinates, jax.Array) else None
    if device is None or device.platform == "cpu":
        coords, arguments, req = _sampling_inputs(tables, coordinates, request)
        return jax.device_put(
            invoke(12, coords, *arguments, *req, max_samples_per_restype),
            device or jax.devices("cpu")[0],
        )
    if device.platform != "gpu":
        raise NotImplementedError("chi sampling supports native CPU and CUDA")
    if coordinates.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("sampling coordinates must be float32 or float64")
    _, all_tables, req = _sampling_inputs(
        tables, np.empty((0, 3), coordinates.dtype), request
    )
    if len(req) != 9:
        raise ValueError("native sampling requires nine prepared request arrays")
    counts, offsets, dimensions = invoke(
        13,
        req[3],
        all_tables[_TABLE_ARGUMENTS.index("n_rotamers_for_tableset")],
        req[8],
    )
    possible, width = map(int, dimensions)
    ntypes, nblocks = len(counts), len(req[0])
    size = _cuda_sampling()
    active = (
        tables.device(coordinates.dtype, device)
        if isinstance(tables, SamplingStorage)
        else jax.device_put(
            tuple(map(_sampling_buffer, all_tables[:13] + all_tables[23:27])), device
        )
    )
    req_bufs = jax.device_put(
        tuple(map(_sampling_buffer, (*req, counts, offsets))), device
    )
    inputs = (coordinates,) + active + req_bufs[:-2]
    with jax.default_device(device):
        plan = _sampling_plan_cuda(
            inputs,
            req_bufs[-2:],
            possible=possible,
            ntypes=ntypes,
            nblocks=nblocks,
            width=width,
            ws_bytes=size(possible, ntypes, coordinates.dtype.itemsize * 8, 0),
        )
        host_offsets, total = invoke(
            14, np.asarray(jax.device_get(plan[3])), max_samples_per_restype
        )
        device_offsets = _sampling_put(host_offsets, device)
        identities, chi = _sampling_emit_cuda(
            inputs,
            plan,
            device_offsets,
            count=int(total[0]),
            width=width,
            ws_bytes=size(int(total[0]), ntypes, coordinates.dtype.itemsize * 8, 1),
        )
    return plan[3], device_offsets, identities, chi


def _sampling_plan_cuda(inputs, extra, *, possible, ntypes, nblocks, width, ws_bytes):
    if ws_bytes == (1 << 64) - 1:
        raise ValueError("invalid sampling workspace extent")
    shape, dtype = jax.ShapeDtypeStruct, inputs[0].dtype
    return dlpack_call_ffi(
        "tmol_sampling_plan",
        (*inputs, *extra),
        (
            shape((2 * nblocks,), dtype),
            shape((ntypes,), np.int32),
            shape((ntypes, width), np.int32),
            shape((ntypes,), np.int32),
            shape((ws_bytes,), np.uint8),
        ),
        attrs={"count": np.int64(possible)},
        keep_outputs=(True, True, True, True, False),
        platform="cuda",
    )


def _sampling_emit_cuda(inputs, plan, device_offsets, *, count, width, ws_bytes):
    if ws_bytes == (1 << 64) - 1:
        raise ValueError("invalid sampling workspace extent")
    shape, dtype = jax.ShapeDtypeStruct, inputs[0].dtype
    return dlpack_call_ffi(
        "tmol_sampling_emit",
        (*inputs, *plan, device_offsets),
        (
            shape((count,), np.int32),
            shape((count, width), dtype),
            shape((ws_bytes,), np.uint8),
        ),
        attrs={"count": np.int64(count)},
        keep_outputs=(True, True, False),
        platform="cuda",
    )
