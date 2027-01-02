"""Private synchronous NumPy calls into the same-revision CPU runtime."""

import ctypes as ct
from enum import IntEnum
from functools import lru_cache
from importlib.metadata import distribution
from pathlib import Path
import sys
from threading import Lock
from weakref import finalize

import numpy as np

# TmolBuffer and the XLA/DLPack bridge use the same DType order.
NATIVE_DTYPES = ("float32", "float64", "int32", "int64", "int8", "uint8", "bool")
_DTYPES = tuple(map(np.dtype, NATIVE_DTYPES))


class HostOp(IntEnum):
    """Keep in sync with TmolHostOp in native/plan.h."""

    HISTIDINE = 0
    LEAF_ATOMS = 1
    HYDROGEN = 2
    HBOND_BASES = 3
    SPLINE = 4


class _Buffer(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p),
        ("bytes", ct.c_size_t),
        ("shape", ct.c_int64 * 6),
        ("rank", ct.c_uint8),
        ("dtype", ct.c_uint8),
    ]

    @classmethod
    def borrow(cls, value):
        if value.ndim > 6 or not value.flags.c_contiguous or not value.flags.aligned:
            raise ValueError("native arrays must be contiguous, aligned and rank <= 6")
        return cls(
            value.ctypes.data,
            value.nbytes,
            (ct.c_int64 * 6)(*value.shape),
            value.ndim,
            _DTYPES.index(value.dtype),
        )


def _buffers(arrays):
    return (_Buffer * len(arrays))(*map(_Buffer.borrow, arrays))


def _outputs(arrays):
    if any(not a.flags.writeable for a in arrays):
        raise ValueError("native outputs must be writable")
    return _buffers(arrays)


_PTR = ct.POINTER(_Buffer)
_SIZE = ct.c_size_t
_ERROR = (ct.c_char_p, _SIZE)
_STAGE = (_PTR, _SIZE, _PTR, _SIZE, *_ERROR)
_ReadPage = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_int, _PTR, _PTR)


class _Executor(ct.Structure):
    _fields_ = [
        ("stream", ct.c_void_p),
        ("parallel", ct.c_void_p),
        ("context", ct.c_void_p),
        ("threads", ct.c_int),
    ]


def runtime_path(target="cpu"):
    """Locate a matching installed runtime without importing a tensor library."""
    if target not in ("cpu", "cu12", "cu13"):
        raise ValueError("target must be cpu, cu12 or cu13")
    suffix = "" if target == "cpu" else f"_{target}"
    package = f"tmol_native{suffix}"
    ext = "dylib" if sys.platform == "darwin" else "so"
    name = f"libtmol_plan{suffix}.{ext}"
    return Path(distribution(package).locate_file(f"{package}/{name}")).resolve()


@lru_cache
def library(path=None):
    lib = ct.CDLL(str(runtime_path() if path is None else path))
    lib.tmol_cpu_prepare_v1.argtypes = [ct.c_int, *_STAGE]
    lib.tmol_cpu_prepare_v1.restype = ct.c_int
    lib.tmol_cpu_grid_buffers_v1.argtypes = [
        ct.c_int64,
        ct.c_double,
        ct.c_double,
        *_STAGE,
    ]
    lib.tmol_cpu_grid_buffers_v1.restype = ct.c_int
    lib.tmol_cpu_hbond_reach_v1.argtypes = []
    lib.tmol_cpu_hbond_reach_v1.restype = ct.c_double
    lib.tmol_plan_metal_submissions.argtypes = []
    lib.tmol_plan_metal_submissions.restype = ct.c_uint64
    lib.tmol_plan_metal_available.argtypes = []
    lib.tmol_plan_metal_available.restype = ct.c_int
    lib.tmol_plan_prepare.argtypes = [
        ct.c_uint32,
        _PTR,
        _SIZE,
        ct.c_uint64,
        ct.c_uint64,
        ct.c_double,
        ct.c_int,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_SIZE),
        *_ERROR,
    ]
    lib.tmol_plan_prepare.restype = ct.c_int
    lib.tmol_plan_run.argtypes = [
        ct.c_void_p,
        _Executor,
        _Buffer,
        _Buffer,
        _PTR,
        ct.c_void_p,
        _SIZE,
        *_ERROR,
    ]
    lib.tmol_plan_run.restype = ct.c_int
    lib.tmol_plan_destroy.argtypes = [ct.c_void_p]
    lib.tmol_plan_destroy.restype = None
    return lib


def checked(fn, *args):
    error = ct.create_string_buffer(512)
    if fn(*args, error, len(error)):
        raise ValueError(error.value.decode(errors="replace"))


class Host:
    """Keep preparation local to a single native library."""

    def __init__(self, path=None):
        self.lib = library(path)

    @staticmethod
    def _invoke(function, options, inputs, outputs):
        arrays = tuple(np.require(a, requirements=["C", "A"]) for a in inputs)
        checked(
            function,
            *options,
            _buffers(arrays),
            len(arrays),
            _outputs(outputs),
            len(outputs),
        )
        return outputs[0]

    def stage(self, op, inputs, *outputs):
        return self._invoke(self.lib.tmol_cpu_prepare_v1, (op,), inputs, outputs)

    def grid(self, op, spacing, penalty, inputs, *outputs):
        return self._invoke(
            self.lib.tmol_cpu_grid_buffers_v1, (op, spacing, penalty), inputs, outputs
        )

    def pack(
        self,
        counts,
        indices,
        values,
        seed,
        width,
        trajectories,
        prune,
        offload,
        *,
        pages=None,
    ):
        if pages is not None and (indices is not None or values is not None):
            raise ValueError("supply either sparse arrays or a page reader")
        iterator = current = failure = None
        end = object()

        def read(_, stage, ids, scores):
            nonlocal iterator, current, failure
            try:
                # The native reader borrows these arrays until the next call.
                current = None
                if iterator is None:
                    iterator = iter(pages(topology_only=stage != 2))
                current = next(iterator, end)
                if current is end:
                    iterator = None
                    return 0
                ids[0] = _Buffer.borrow(current[0])
                if stage == 2:
                    scores[0] = _Buffer.borrow(current[1])
                return 1
            except BaseException as exc:
                # ctypes cannot propagate exceptions across the C callback.
                failure = exc
                return -1

        pack = self.lib.tmol_cpu_pack_v1
        pack.argtypes = [
            _ReadPage,
            ct.c_void_p,
            ct.c_uint64,
            *([ct.c_int] * 4),
            *_STAGE,
        ]
        pack.restype = ct.c_int
        reader = _ReadPage(read) if pages is not None else _ReadPage()
        inputs = (counts,) if pages is not None else (counts, indices, values)
        options = (reader, None, seed, width, trajectories, prune, offload)
        outputs = (np.empty(len(counts), np.float32), np.empty(counts.shape, np.int32))
        try:
            self._invoke(pack, options, inputs, outputs)
        except ValueError:
            if failure is not None:
                raise failure from None
            raise
        return outputs

    def spline(self, values):
        return self.stage(HostOp.SPLINE, (), np.array(values, order="C", copy=True))

    def histidine(self, atom_indices, coords, types, variants, present, rows):
        remap = np.empty(present.shape, np.int64)
        output = np.empty(types.shape, np.int32)
        args = (coords, types, variants, *rows, present, atom_indices)
        self.stage(
            HostOp.HISTIDINE, args, output, remap, np.zeros(types.shape, np.int64)
        )
        return (
            output,
            np.take_along_axis(coords, remap[..., None], axis=2),
            np.take_along_axis(present, remap, axis=2),
        )


class GridPlan:
    """Keep immutable grid operands alive and reuse their native descriptors."""

    def __init__(self, host, spacing, penalty, params):
        self._run = host.lib.tmol_cpu_grid_buffers_v1
        self._options = spacing, penalty
        self.params = tuple(np.require(a, requirements=["C", "A"]) for a in params)
        self._inputs = (_Buffer * (1 + len(params)))(
            _Buffer(), *map(_Buffer.borrow, self.params)
        )

    def run(self, op, coords, *outputs):
        # A concurrent call can supply different coordinates to the same grid.
        inputs = type(self._inputs).from_buffer_copy(self._inputs)
        coords = np.require(coords, requirements=["C", "A"])
        inputs[0] = _Buffer.borrow(coords)
        checked(
            self._run,
            op,
            *self._options,
            inputs,
            len(inputs),
            _outputs(outputs),
            len(outputs),
        )


class CpuPlan:
    """Own a same-revision CPU plan, its immutable inputs and its workspace."""

    def __init__(self, host, prepared):
        # ctypes releases the GIL while the plan updates its coordinate pointer
        # and writes shared scratch. Serialize reuse and destruction per plan.
        self._lock = Lock()
        self._lib = host.lib
        self._prepared = prepared
        self._handle = ct.c_void_p()
        nbytes = _SIZE()
        inputs, terms, flags, reach, precise = prepared
        checked(
            self._lib.tmol_plan_prepare,
            1,
            _buffers(inputs),
            len(inputs),
            terms,
            flags,
            reach,
            precise,
            ct.byref(self._handle),
            ct.byref(nbytes),
        )
        self._destroy = finalize(self, self._lib.tmol_plan_destroy, self._handle)
        self._scratch = np.empty(nbytes.value + 255, np.uint8)
        self._scratch = self._scratch[-self._scratch.ctypes.data % 256 :][
            : nbytes.value
        ]

    def close(self):
        with self._lock:
            self._destroy()
            self._prepared = self._scratch = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __call__(self, coords):
        with self._lock:
            return self._run(coords, None)

    def value_and_grad(self, coords):
        with self._lock:
            gradient = np.empty_like(coords)
            return self._run(coords, gradient), gradient

    def _run(self, coords, gradient):
        if not self._destroy.alive:
            raise RuntimeError("plan is closed")
        template = self._prepared.inputs[0]
        if coords.shape != template.shape or coords.dtype != template.dtype:
            raise ValueError("coordinate shape and dtype must match the prepared plan")
        energy = np.empty(template.shape[:1], coords.dtype)
        checked(
            self._lib.tmol_plan_run,
            self._handle,
            _Executor(),
            _Buffer.borrow(coords),
            _Buffer.borrow(energy),
            None if gradient is None else ct.byref(_Buffer.borrow(gradient)),
            self._scratch.ctypes.data,
            self._scratch.nbytes,
        )
        return energy
