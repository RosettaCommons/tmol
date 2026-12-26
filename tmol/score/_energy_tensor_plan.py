"""Precompiled fixed-topology completion, OptH, and differentiable scoring plans."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch

from tmol.io.details._tensor_leaf_atoms import _TensorLeafPlan, _move_tensor_state
from tmol.score._energy_term import EnergyTerm, _score_bridge
from tmol.score._mps_offload import OffloadedWholePoseScoringModule
from tmol.score._score_function import (
    RotamerScoringModule,
    ScoreFunction,
    WholePoseScoringModule,
    _global_score_hooks,
    _score_module_has_custom_call,
)
from tmol.score.common._scoring_module import (
    _PoseInputs,
    _RotamerInputs,
    _reusable_setup,
    TermRotamerScoringModule,
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)
from tmol.utility import resolve_device
from tmol_core.pack.tensor_opth import validate_seed
from tmol_core.scoring.score_record import (
    ScoreRecord,
    score_term_class,
    score_topology,
)
from tmol_core.scoring.tensor_energy import (
    BaseEnergyTensorPlan,
    BaseBoundCoordinates,
    BaseTensorModule,
    BaseScoringTensorParameters,
    array_sha256_key,
    decode_tree as _decode_tree,
    is_zstd_tensor_record,
    read_record_into as _read_record_into,
    NP_DTYPES,
    validate_pose_coords,
)

_Scalar = int | float | bool | None
_dtypes = {name: getattr(torch, name) for name in (*NP_DTYPES, "bfloat16")}
_DEFAULT_TABLE_LOCK = threading.RLock()
_DEFAULT_TABLE_CACHE: OrderedDict[
    tuple[Any, ...], tuple[str, torch.Tensor, torch.Tensor, int]
] = OrderedDict()
_DEFAULT_TABLE_CACHE_MAXSIZE = 2048
_DEFAULT_TABLE_CACHE_MAX_BYTES = 256 * 2**20
_DEFAULT_TABLE_CACHE_BYTES = 0


def _canonical_bytes(t: torch.Tensor) -> torch.Tensor:
    if t.numel() == 0:
        return t.new_empty((0,), dtype=torch.uint8)
    flat = t.reshape(-1)
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8)


def _equal_canonical_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    n = a.numel()
    if n != b.numel():
        return False
    if n == 0 or (a.device == b.device and a.data_ptr() == b.data_ptr()):
        return True
    head = n & ~7
    if (
        head
        and (a.data_ptr() & 7) == 0
        and (b.data_ptr() & 7) == 0
        and (a.storage_offset() & 7) == 0
        and (b.storage_offset() & 7) == 0
    ):
        if not torch.equal(a[:head].view(torch.int64), b[:head].view(torch.int64)):
            return False
        return head == n or torch.equal(a[head:], b[head:])
    return torch.equal(a, b)


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.numel() == 0:
        return True
    return _equal_canonical_bytes(_canonical_bytes(a), _canonical_bytes(b))


def _matches_canonical_bytes(
    value: torch.Tensor,
    expected_shape: torch.Size,
    expected_dtype: torch.dtype,
    expected_bytes: torch.Tensor,
) -> bool:
    if value.dtype != expected_dtype or value.shape != expected_shape:
        return False
    if value.numel() == 0:
        return True
    return _equal_canonical_bytes(_canonical_bytes(value), expected_bytes)


def _store_default_table_entry(
    cache_key: tuple[Any, ...],
    key: str,
    stored: torch.Tensor,
    stored_bytes: torch.Tensor,
) -> None:
    global _DEFAULT_TABLE_CACHE_BYTES
    nbytes = int(stored_bytes.numel())
    if nbytes > _DEFAULT_TABLE_CACHE_MAX_BYTES:
        return
    with _DEFAULT_TABLE_LOCK:
        old = _DEFAULT_TABLE_CACHE.pop(cache_key, None)
        if old is not None:
            _DEFAULT_TABLE_CACHE_BYTES = max(0, _DEFAULT_TABLE_CACHE_BYTES - old[3])
        while _DEFAULT_TABLE_CACHE and (
            len(_DEFAULT_TABLE_CACHE) >= _DEFAULT_TABLE_CACHE_MAXSIZE
            or _DEFAULT_TABLE_CACHE_BYTES + nbytes > _DEFAULT_TABLE_CACHE_MAX_BYTES
        ):
            _, evicted = _DEFAULT_TABLE_CACHE.popitem(last=False)
            _DEFAULT_TABLE_CACHE_BYTES = max(0, _DEFAULT_TABLE_CACHE_BYTES - evicted[3])
        _DEFAULT_TABLE_CACHE[cache_key] = (key, stored, stored_bytes, nbytes)
        _DEFAULT_TABLE_CACHE_BYTES += nbytes


def _torch_to_numpy(val: Any) -> np.ndarray | None:
    if isinstance(val, torch.Tensor):
        if val.requires_grad:
            raise ValueError("Unsupported or live-gradient tensor in record")
        kind = str(val.dtype).removeprefix("torch.")
        if kind not in NP_DTYPES:
            raise ValueError("Unsupported or live-gradient tensor in record")
        return val.detach().cpu().contiguous().numpy()
    return None


# Autograd can save views of the record's indices after an inference-only
# first pass. Keep the backing buffer versioned on both host and device.
@_reusable_setup
def _read_record_host(
    path: Path,
    *,
    spec: dict[str, Any] | None = None,
    file_spec: Any = None,
    max_bytes: int = 256 * 2**20,
    pin_memory: bool = False,
) -> tuple[Any, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor]:
    def _alloc(size: int) -> tuple[torch.Tensor, memoryview]:
        # Typed views need unit byte stride, even for an empty weight vector.
        host = torch.empty(
            size,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=pin_memory and size > 0,
        )
        return host, memoryview(host.numpy())

    tree, raw_checked, host, _comp_len, _digest = _read_record_into(
        path,
        _alloc,
        spec=spec,
        file_spec=file_spec,
        max_bytes=max_bytes,
        allowed_dtypes=_dtypes,
    )
    checked = [(off, sz, _dtypes[kind], sh) for off, sz, kind, sh in raw_checked]
    return tree, checked, host


@_reusable_setup
def _materialize_record(
    parsed: tuple[Any, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor],
    *,
    device: torch.device,
    non_blocking: bool = False,
) -> tuple[Any, int | None]:
    tree, checked, host = parsed
    target = torch.device(device)
    buf = host.to(target, non_blocking=non_blocking)
    views = [buf.narrow(0, off, sz).view(dt).reshape(sh) for off, sz, dt, sh in checked]
    return _decode_tree(tree, views), (int(buf.nbytes) if target.type == "cuda" else 0)


class ScoringTensorParameters(BaseScoringTensorParameters):
    """Deduplicated global and block-type score tables loaded once per device."""

    _backend_name = "torch"

    @property
    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for tm in (self._tables, self._derived)
            for t in tm.values()
        )

    _to_numpy = staticmethod(_torch_to_numpy)

    @staticmethod
    def _resolve_device(device):
        target = resolve_device(device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("Tensor scoring currently supports CPU and CUDA")
        return target

    @staticmethod
    @_reusable_setup
    def _table(raw, device):
        if isinstance(raw, np.ndarray):
            raw = torch.from_numpy(np.asarray(raw, order="C"))
        if type(raw) is not torch.Tensor:
            raise ValueError("Corrupt shared scoring tensor")
        return raw.to(device)

    _move = _table

    def _cached_default_table(self, value: Any) -> tuple[str, torch.Tensor] | None:
        if (
            not isinstance(value, torch.Tensor)
            or value.requires_grad
            or value.is_inference()
            or self.device.type != "cpu"
        ):
            return None
        if str(value.dtype).removeprefix("torch.") not in NP_DTYPES:
            return None
        cache_key = (
            value.data_ptr(),
            tuple(value.shape),
            tuple(value.stride()),
            value.dtype,
            value.device,
        )
        with _DEFAULT_TABLE_LOCK:
            hit = _DEFAULT_TABLE_CACHE.get(cache_key)
            if hit is not None:
                _DEFAULT_TABLE_CACHE.move_to_end(cache_key)
        t_cpu = value.detach() if value.device.type == "cpu" else value.detach().cpu()
        if hit is not None:
            cached_key, cached_cpu, cached_cpu_bytes, _ = hit
            if _matches_canonical_bytes(
                t_cpu, cached_cpu.shape, cached_cpu.dtype, cached_cpu_bytes
            ):
                return cached_key, cached_cpu
        arr = _torch_to_numpy(t_cpu)
        if arr is None:
            return None
        key = array_sha256_key(arr)
        stored = self._table(arr.copy(), self.device)
        stored_bytes = _canonical_bytes(stored)
        _store_default_table_entry(cache_key, key, stored, stored_bytes)
        return key, stored

    @staticmethod
    @_reusable_setup
    def _copy_cached_table(stored: torch.Tensor) -> torch.Tensor:
        return stored.clone()

    def _same_stored_value(self, value: Any, stored: Any) -> bool | None:
        if (
            not isinstance(value, torch.Tensor)
            or value.requires_grad
            or not isinstance(stored, torch.Tensor)
            or stored.device.type != "cpu"
            or str(value.dtype).removeprefix("torch.") not in NP_DTYPES
        ):
            return None
        t_cpu = value.detach() if value.device.type == "cpu" else value.detach().cpu()
        return _same_bytes(t_cpu, stored)

    def _same_stored_table(self, arr: np.ndarray, stored: Any) -> bool:
        if (
            isinstance(stored, torch.Tensor)
            and stored.device.type == "cpu"
            and arr.flags.writeable
            and arr.dtype.byteorder in ("=", "|")
        ):
            c = np.asarray(arr, order="C")
            t_arr = torch.from_numpy(c)
            return _same_bytes(t_arr, stored)
        return super()._same_stored_table(arr, stored)

    @_reusable_setup
    def _resolve(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        table = self._tables[key]
        if not (
            (dtype == torch.float64 and table.dtype == torch.float32)
            or (dtype == torch.int32 and table.dtype == torch.int64)
        ):
            return table
        if key not in self._derived:
            converted = table.to(dtype)
            if dtype == torch.int32 and not torch.equal(converted, table):
                raise OverflowError("scoring index exceeds int32")
            self._derived[key] = converted
        return self._derived[key]

    @classmethod
    def _write(cls, target, payload, *, known_keys=None):
        if target.suffix == ".pt" or target.name.endswith(".pt.tmp"):
            payload["tables"] = {
                k: t.detach().cpu() for k, t in payload["tables"].items()
            }
            return torch.save(payload, target)
        return super()._write(target, payload, known_keys=known_keys)

    @staticmethod
    @_reusable_setup
    def _read(path, max_bytes):
        if not is_zstd_tensor_record(path):
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        parsed = _read_record_host(path, max_bytes=max_bytes)
        return _materialize_record(parsed, device=torch.device("cpu"))[0]

    @classmethod
    @_reusable_setup
    def _read_checked(cls, path, max_bytes, file_spec=None):
        if file_spec is None or not is_zstd_tensor_record(path):
            return super()._read_checked(path, max_bytes, file_spec=file_spec)
        parsed = _read_record_host(path, file_spec=file_spec, max_bytes=max_bytes)
        return _materialize_record(parsed, device=torch.device("cpu"))[0]


def _export_one_term(term, record):
    name = getattr(term, "classname", type(term).__name__)
    if _score_module_has_custom_call(term):
        raise ValueError(f"Unsupported custom scoring term: {name}")
    cls = score_term_class(EnergyTerm, name)
    if type(term) is ZeroTermPoseScoringModule:
        return {"name": name, "zero": True, "shape": term.shape}
    rotamers = record.rotamers
    expected_cls = TermRotamerScoringModule if rotamers else TermWholePoseScoringModule
    if type(term) is not expected_cls:
        raise ValueError(f"Unsupported scoring module: {type(term).__name__}")
    kernels = cls._prepared_kernels()
    kernel = kernels.rotamer if rotamers else kernels.pose
    if (
        type(term.term_score_poses) is not type(kernel)
        or term.term_score_poses != kernel
    ):
        raise ValueError(f"Unsupported score kernel: {name}")
    if rotamers and term.packing_score_iterator != kernels.packing:
        raise ValueError("Unsupported packing iterator")
    return record.term(
        name,
        term.n_score_types,
        term.common_parameters,
        term.term_parameters,
        term.block_neighbor_cutoff,
        None if rotamers else term._neighbor_block_type_n_atoms,
    )


def _export_scorer(
    scorer: WholePoseScoringModule | RotamerScoringModule,
    coordinate_shape: tuple[int, ...],
    parameters: ScoringTensorParameters,
    *,
    share_block_types: bool = False,
) -> dict[str, Any]:
    rotamers = type(scorer) is RotamerScoringModule
    if getattr(scorer, "movable_blocks", None) is not None:
        # A mask also controls neighbor selection and the frozen-energy offset.
        # Copying the per-term arguments alone would change the score.
        raise ValueError(
            "Cannot export a scorer with movable_blocks. Pass an unmasked "
            "ScoreFunction or use the masked scorer directly."
        )
    if (
        type(scorer) not in (WholePoseScoringModule, RotamerScoringModule)
        or _global_score_hooks()
        or scorer.weights.device.type not in ("cpu", "cuda")
        or len(coordinate_shape) != (2 if rotamers else 3)
        or coordinate_shape[-1] != 3
        or scorer.weights.requires_grad
    ):
        raise ValueError("Unsupported or trainable scorer for tensor export")
    record = ScoreRecord(parameters, rotamers=rotamers, share_blocks=share_block_types)
    terms = [_export_one_term(t, record) for t in scorer.term_modules]
    return record.finish(coordinate_shape, terms, scorer.weights.detach().flatten())


def _bind_one_term(
    term: dict[str, Any],
    *,
    rotamers: bool,
    cshape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    topology,
    decode: Any,
) -> Any:
    name = term["name"]
    if term["zero"]:
        lanes, poses = term["shape"]
        mod = ZeroTermPoseScoringModule(name, lanes, poses, device)
        mod.n_score_types = lanes
        return mod
    cls = score_term_class(EnergyTerm, name)
    common = tuple(decode(p) for p in term["common"])
    if len(common) != (13 if rotamers else 12):
        raise ValueError("Incompatible common scoring layout")
    args = tuple(decode(p, dtype) for p in term["arguments"])
    if rotamers:
        family = cls._execution_family
        # Bonded terms share a layout. Each connection term has its own
        # identities, fixed by the same archived rotamer order.
        key = family if family == "bonded" else name
        if family in ("bonded", "connection") and key not in topology:
            empty = torch.empty((0, 3), device=device, dtype=dtype)
            _, *dispatch = cls._native_rotamer(
                empty, *common, *args, True, topology_only=True
            )
            topology[key] = tuple(dispatch)
        inputs = _RotamerInputs(common, topology.get(key, ()))
    else:
        if common[3].shape[0] != cshape[0]:
            raise ValueError("Incompatible common scoring layout")
        inputs = _PoseInputs(common, decode(term["n_atoms"]), *topology)
    mod = cls._bind_prepared(inputs, args, term["cutoff"])
    if not rotamers and cls._execution_family == "dunbrack":
        # Direct Dunbrack calls use int64 sizes and strides. The fused kernel
        # uses int32, so share those conversions across poses in the store.
        mod._plan_parameters = tuple(
            (
                decode(ref, torch.int32)
                if ref[0] == "shared" and t.dtype == torch.int64
                else t
            )
            for ref, t in zip(term["arguments"], mod.term_parameters, strict=True)
        )
    if not rotamers and dtype == torch.float64:
        mod._static_tail_for_coords(torch.empty(0, dtype=torch.float64, device=device))
    return mod


class _BoundWholePoseScorer(WholePoseScoringModule):
    """The bound tables are specific to one coordinate layout and precision."""

    def __init__(self, weights, terms, shape, dtype):
        super().__init__(weights, terms)
        self.coordinate_shape = shape
        self._score_dtype = dtype

    def _fork(self):
        scorer = copy(self)
        scorer._init_weights(self.weights)
        scorer._reset_cuda_state()
        if self._whole_pose_plan is not None:
            scorer._whole_pose_plan = self._whole_pose_plan._fork()
        return scorer

    def __call__(self, coords, sum_terms=True, apply_weights=True):
        validate_pose_coords(
            coords, self.coordinate_shape, self.weights.device, self._score_dtype
        )
        return super().__call__(coords, sum_terms, apply_weights)


def _gpu_storage_bytes(tensors, *, borrowed=()):
    """Count distinct allocations in a group of tensors on one device."""
    if not tensors or not tensors[0].is_cuda:
        return 0
    owned = {t.untyped_storage() for t in tensors}
    owned.difference_update(t.untyped_storage() for t in borrowed)
    return sum(storage.nbytes() for storage in owned)


@_reusable_setup
def _bind_scorer(
    st: dict[str, Any], parameters: ScoringTensorParameters, dtype: torch.dtype
) -> tuple[WholePoseScoringModule | RotamerScoringModule, tuple[int, ...], int]:
    rotamers = st.get("rotamers")
    if type(rotamers) is not bool or dtype not in (torch.float32, torch.float64):
        raise ValueError("Invalid tensor scoring kind or dtype")
    ScoreRecord.validate(st, parameters, rotamers=rotamers)
    device = parameters.device
    local = {k: t.to(device) for k, t in st["tensors"].items()}
    local_f64: dict[str, torch.Tensor] = {}
    # The record and parameter bundle have separate budgets. Only the tables
    # this scorer uses matter, even in a store with many different palettes.
    borrowed = list(local.values())
    derived = []

    def decode(val: tuple[str, Any], target=torch.float32) -> torch.Tensor | _Scalar:
        kind, item = val
        if kind == "local":
            if target == torch.float64 and local[item].dtype == torch.float32:
                if item not in local_f64:
                    local_f64[item] = local[item].double()
                return local_f64[item]
            return local[item]
        if kind == "shared":
            table = parameters._resolve(item, target)
            borrowed.append(table)
            return table
        if kind == "scalar" and type(item) in (int, float, bool, type(None)):
            return item
        raise ValueError("Invalid scoring tensor reference")

    cshape = tuple(st["coordinate_shape"])
    topology = {}
    if not rotamers:
        from tmol_core.pose.bond_separation import InterBlockBondsep

        ports, conn, sep = score_topology(st["terms"], decode)
        conns = decode(conn) if conn is not None else None
        if conns is None and sep:
            shape = (*decode(sep[0]).shape[:2], ports, 2)
            conns = torch.full(shape, -1, dtype=torch.int32, device=device)
            derived.append(conns)
        topology = conns, InterBlockBondsep(*map(decode, sep)) if sep else None
    mods = [
        _bind_one_term(
            t,
            rotamers=rotamers,
            cshape=cshape,
            device=device,
            dtype=dtype,
            topology=topology,
            decode=decode,
        )
        for t in st["terms"]
    ]
    w = decode(st["weights"])
    if (
        not isinstance(w, torch.Tensor)
        or w.ndim != 1
        or w.numel() != sum(m.n_score_types for m in mods)
    ):
        raise ValueError("Incompatible scoring weights")
    if rotamers:
        scorer = RotamerScoringModule(w, mods)
        for dispatch in topology.values():
            derived.extend(dispatch)
    else:
        scorer = _BoundWholePoseScorer(w, mods, cshape, dtype)
        if (plan := scorer._prepare_whole_pose_plan()) is not None:
            derived.extend(plan._binding_tensors(scorer.weights, dtype))
    derived.append(scorer.weights)
    derived.extend(local_f64.values())
    for mod in mods:
        if isinstance(mod, ZeroTermPoseScoringModule):
            derived.extend(mod.buffers())
    return scorer, cshape, _gpu_storage_bytes(derived, borrowed=borrowed)


def _resolve_torch_score_dtype(dtype: torch.dtype | None) -> torch.dtype:
    if dtype is None:
        return torch.float64
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    return dtype


class _BoundCoordinates(BaseBoundCoordinates):
    _float_dtypes = (torch.float32, torch.float64)

    @staticmethod
    @_reusable_setup
    def _bind_leaf(state, device):
        return _TensorLeafPlan(**_move_tensor_state(state, device))

    @staticmethod
    def _bind_opth(state, parameters):
        from tmol.pack._tensor_opth import _BoundTensorOptH

        return _BoundTensorOptH(state, parameters)

    @_reusable_setup
    def _make_hydrogen_mask(self, hydrogen):
        mask = torch.zeros_like(self._leaf.leaf_args[1])
        mask[0, hydrogen.to(mask.device)] = True
        return mask

    def complete(self, heavy_coords: torch.Tensor) -> torch.Tensor:
        return self._leaf(self.heavy_coords(heavy_coords).to(torch.float32))

    def optimize_hydrogens(self, coords: torch.Tensor, seed: int = 0) -> torch.Tensor:
        seed = validate_seed(seed)
        self._check_opth_layout(coords)
        if self._hydrogen_mask is None:
            if not bool(torch.isfinite(coords).all()):
                raise ValueError("OptH coordinates differ from the prepared layout")
            return coords.clone()
        res = self._apply_opth(coords, seed)
        if not bool(torch.isfinite(coords).all() & torch.isfinite(res).all()):
            raise ValueError("Nonfinite coordinates in tensor OptH")
        return res

    def _rebuild_selected(self, coords, packed, pullbacks=None):

        args = self._leaf.leaf_args
        return _score_bridge("leaf_atoms")(
            coords, [args[0], self._hydrogen_mask, *args[2:], packed]
        )


class TensorModule(BaseTensorModule):
    """Reusable leaf, OptH or scoring module with portable parameter tables."""

    _param_cls = ScoringTensorParameters
    _coordinates_cls = _BoundCoordinates
    _prepare_leaf = staticmethod(_TensorLeafPlan.prepare)

    @classmethod
    def _default_scorer_dtype(cls, backend):
        return str(torch.get_default_dtype())

    @classmethod
    @_reusable_setup
    def _build_default_scorer(cls, backend, kind, db, device):
        return super()._build_default_scorer(backend, kind, db, device)

    @staticmethod
    @_reusable_setup
    def _prepare_pose(pose):
        # PreparedOptHTask tracks in-place edits using tensor version counters.
        return pose._snapshot_host_topology(versioned=True)

    @staticmethod
    @_reusable_setup
    def _host_state(state):
        return _move_tensor_state(state, torch.device("cpu"))

    @staticmethod
    @torch.no_grad()
    def _export_opth(pose, orientation_score, parameters, *, share_block_types):
        from tmol.pack._tensor_opth import _export_opth

        return _export_opth(
            pose, orientation_score, parameters, share_block_types=share_block_types
        )

    @staticmethod
    @torch.no_grad()
    def _prepare_scorer(scorer, pose, parameters, *, share_block_types=False):
        if type(scorer) is OffloadedWholePoseScoringModule:
            if any(
                part.weights.requires_grad or part._has_trainable_term_parameters
                for part in (scorer.host, scorer.gpu)
                if part is not None
            ):
                raise ValueError("Cannot export trainable score parameters")
            # The CPU scorer owns the original term order, weights and topology.
            # Its fallback check guards against edits visible only on Metal.
            scorer = scorer._cpu_fallback()
        if isinstance(scorer, ScoreFunction):
            scorer = scorer.render_whole_pose_scoring_module(
                pose, _allow_mps_offload=False
            )
        elif type(scorer) is WholePoseScoringModule and scorer.movable_blocks is None:
            layout = getattr(scorer, "_rendered_topology", None)
            if layout is None or not layout.matches(pose):
                raise ValueError(
                    "Scorer topology does not match the pose. Pass a ScoreFunction "
                    "or render a new scorer for this pose."
                )
        return _export_scorer(
            scorer,
            tuple(pose.coords.shape),
            parameters,
            share_block_types=share_block_types,
        )

    @staticmethod
    def _bind_scorer(state, parameters, dtype=torch.float32):
        scorer, shape, local_bytes = _bind_scorer(state, parameters, dtype)
        if not isinstance(scorer, WholePoseScoringModule):
            raise ValueError("Whole-pose tensor scorer expected")
        return scorer, shape, local_bytes


render_leaf_atom_module = TensorModule.render_leaf_atom_module
render_opt_h_module = TensorModule.render_opt_h_module
render_scoring_module = TensorModule.render_scoring_module


class EnergyTensorPlan(BaseEnergyTensorPlan):
    """Precompiled fixed-topology completion, ``OptH``, and whole-pose scoring plan."""

    _module_cls = TensorModule
    _param_cls = ScoringTensorParameters

    @_reusable_setup
    def to(self, device: torch.device | str) -> EnergyTensorPlan:
        target = self._param_cls._resolve_device(device)
        return type(self)(
            _move_tensor_state(self._state, target), _default_device=target
        )

    @classmethod
    def _load_host(
        cls,
        root: str | Path,
        spec: dict[str, Any] | None,
        runtime_id: str | None = None,
        max_bytes: int = 256 * 2**20,
        *,
        pin_memory: bool = False,
    ) -> tuple[Any, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor]:
        parsed = _read_record_host(
            Path(root), spec=spec, max_bytes=max_bytes, pin_memory=pin_memory
        )
        cls._verify_header(
            parsed[0].get("dict") if type(parsed[0]) is dict else None, runtime_id
        )
        return parsed

    @classmethod
    def _from_host(
        cls,
        parsed: tuple[Any, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor],
        runtime_id: str | None = None,
        *,
        non_blocking: bool = False,
        device: torch.device | None = None,
    ) -> EnergyTensorPlan:
        target = resolve_device(device)
        state, buf_b = _materialize_record(
            parsed, device=target, non_blocking=non_blocking
        )
        cls._verify_header(state, runtime_id)
        return cls(state, _decoded_bytes=buf_b, _default_device=target)

    @classmethod
    def _load_plan(
        cls,
        root: str | Path,
        spec: dict[str, Any] | None,
        runtime_id: str | None = None,
        max_bytes: int = 256 * 2**20,
        *,
        device: torch.device | None = None,
    ) -> EnergyTensorPlan:
        return cls._from_host(
            cls._load_host(root, spec, runtime_id, max_bytes=max_bytes),
            runtime_id,
            device=device,
        )

    def bind(
        self,
        parameters: ScoringTensorParameters | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> BoundEnergyTensors:
        """Return a reusable scorer on the requested device.

        Scoring defaults to ``torch.float64``; pass ``dtype=torch.float32`` for
        single-precision scoring. Pass a shared ``ScoringTensorParameters``
        already on the target device to avoid copying inline tables per bind.
        """
        score_dtype = _resolve_torch_score_dtype(dtype)
        params = self._parameters(parameters, device)
        gpu_bytes = None
        if params.device.type == "cuda":
            gpu_bytes = 0
            if parameters is params and self._state["hydrogen"].device == params.device:
                gpu_bytes = self._decoded_bytes or 0
        return self._bind(BoundEnergyTensors, params, score_dtype, gpu_bytes)


class _AttachHeavyGrad(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, heavy: torch.Tensor, energy: torch.Tensor, grad: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(grad)
        ctx.input_dtype = heavy.dtype
        # Batch stacking already copies the result into independent storage.
        return energy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (grad,) = ctx.saved_tensors
        return (
            (grad * grad_out.to(grad.dtype).reshape(())).to(ctx.input_dtype),
            None,
            None,
        )


class BoundEnergyTensors(_BoundCoordinates):
    """Callable fixed-topology completion, OptH and differentiable scorer."""

    def fork(self) -> BoundEnergyTensors:
        """Share prepared terms and topology, with independent weights and execution."""
        res = copy(self)
        res.scorer = self.scorer._fork()
        return res

    def _score_input(self, heavy, sum_terms):
        track = sum_terms and torch.is_grad_enabled() and heavy.requires_grad
        # A compact coordinate gradient cannot carry the weight derivative.
        # Keep the whole computation on the caller's graph for joint training.
        if track and self.scorer.weights.requires_grad:
            return heavy
        return heavy.detach().requires_grad_(track)

    def _score_pose_unchecked(
        self,
        heavy: torch.Tensor,
        seed: int,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
        completed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if completed is None:
            heavy = self._score_input(heavy, sum_terms)
            completed = self._leaf(heavy.float(), _check_finite=False)
            completed = self._apply_opth(completed, seed)

        live = completed.to(self._score_dtype)
        if live.dtype == heavy.dtype == torch.float64:
            live[0, self.source_heavy_to_packed] = heavy
        energy = self.scorer(live, sum_terms=sum_terms, apply_weights=apply_weights)
        if not heavy.requires_grad or self.scorer.weights.requires_grad:
            return energy, None
        # WholePosePlan already computes all-atom gradients. Let the leaf
        # backward accumulate each hydrogen's contribution on its frame.
        (grad,) = torch.autograd.grad(energy, heavy, materialize_grads=True)
        return energy.detach(), grad.detach()

    def score(
        self,
        heavy_coords: torch.Tensor,
        seed: int = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        """Score float32 or float64 heavy coordinates [n_heavy, 3] in angstroms.

        Returns [1] with coordinate gradients for the total score. Enable
        gradients on ``self.scorer.weights`` to train the weights too. Use
        ``sum_terms=False`` for [n_score_types, 1] diagnostics without coordinate
        gradients.
        """
        h = self.heavy_coords(heavy_coords)
        e, g = self._score_pose_unchecked(
            h,
            validate_seed(seed),
            sum_terms=sum_terms,
            apply_weights=apply_weights,
        )
        if not bool(
            torch.isfinite(h).all()
            & torch.isfinite(e).all()
            & (True if g is None else torch.isfinite(g).all())
        ):
            raise ValueError(
                "Nonfinite coordinates, energy, or gradient in tensor score"
            )
        return _AttachHeavyGrad.apply(h, e, g).clone() if g is not None else e

    __call__ = score
