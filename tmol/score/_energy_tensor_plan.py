"""Precompiled fixed-topology completion, OptH, and differentiable scoring plans."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
import math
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
    TermRotamerScoringModule,
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
    _PoseInputs,
    _RotamerInputs,
    _reusable_setup,
)
from tmol.utility import resolve_device
from tmol_core.pack.tensor_opth import validate_seed
from tmol_core.scoring.score_record import ScoreRecord, score_term_class, score_topology
from tmol_core.scoring.tensor_energy import (
    NP_DTYPES,
    BaseBoundCoordinates,
    BaseEnergyTensorPlan,
    BaseScoringTensorParameters,
    BaseTensorModule,
    array_sha256_key,
    decode_tree as _decode_tree,
    is_zstd_tensor_record,
    read_record_into as _read_record_into,
    validate_pose_coords,
)

_ParsedRecord = tuple[Any, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor]
_Scalar = int | float | bool | None
_NP_TORCH_DTYPES = frozenset(getattr(torch, name) for name in NP_DTYPES)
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
        and (
            (a.data_ptr() | b.data_ptr() | a.storage_offset() | b.storage_offset()) & 7
        )
        == 0
    ):
        return torch.equal(a[:head].view(torch.int64), b[:head].view(torch.int64)) and (
            head == n or torch.equal(a[head:], b[head:])
        )
    return torch.equal(a, b)


def _same_bytes(
    a: torch.Tensor, b: torch.Tensor, b_bytes: torch.Tensor | None = None
) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and (
            a.numel() == 0
            or _equal_canonical_bytes(
                _canonical_bytes(a),
                _canonical_bytes(b) if b_bytes is None else b_bytes,
            )
        )
    )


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
        if (old := _DEFAULT_TABLE_CACHE.pop(cache_key, None)) is not None:
            _DEFAULT_TABLE_CACHE_BYTES = max(0, _DEFAULT_TABLE_CACHE_BYTES - old[3])
        while _DEFAULT_TABLE_CACHE and (
            len(_DEFAULT_TABLE_CACHE) >= _DEFAULT_TABLE_CACHE_MAXSIZE
            or _DEFAULT_TABLE_CACHE_BYTES + nbytes > _DEFAULT_TABLE_CACHE_MAX_BYTES
        ):
            _DEFAULT_TABLE_CACHE_BYTES = max(
                0,
                _DEFAULT_TABLE_CACHE_BYTES
                - _DEFAULT_TABLE_CACHE.popitem(last=False)[1][3],
            )
        _DEFAULT_TABLE_CACHE[cache_key] = (key, stored, stored_bytes, nbytes)
        _DEFAULT_TABLE_CACHE_BYTES += nbytes


def _torch_to_numpy(val: Any) -> np.ndarray | None:
    if not isinstance(val, torch.Tensor):
        return None
    if val.requires_grad or val.dtype not in _NP_TORCH_DTYPES:
        raise ValueError("Unsupported or live-gradient tensor in record")
    return val.detach().cpu().contiguous().numpy()


def _cpu_tensor(val: torch.Tensor) -> torch.Tensor:
    return val.detach() if val.device.type == "cpu" else val.detach().cpu()


def _all_finite_cpu(t: torch.Tensor) -> bool:
    if t.numel() == 1:
        return math.isfinite(t.item())
    return math.isfinite(t.sum().item()) or bool(torch.isfinite(t).all())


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
) -> _ParsedRecord:
    def _alloc(size: int) -> tuple[torch.Tensor, memoryview]:
        # Typed views need unit byte stride, even for an empty weight vector.
        host = torch.empty(
            size, dtype=torch.uint8, device="cpu", pin_memory=pin_memory and size > 0
        )
        return host, memoryview(host.numpy())

    tree, raw, host, _, _ = _read_record_into(
        path,
        _alloc,
        spec=spec,
        file_spec=file_spec,
        max_bytes=max_bytes,
        allowed_dtypes=_dtypes,
    )
    return tree, [(o, s, _dtypes[k], sh) for o, s, k, sh in raw], host


@_reusable_setup
def _materialize_record(
    parsed: _ParsedRecord,
    *,
    device: torch.device,
    non_blocking: bool = False,
) -> tuple[Any, int | None]:
    tree, checked, host = parsed
    target = torch.device(device)
    buf = host.to(target, non_blocking=non_blocking)
    views = [buf.narrow(0, o, s).view(dt).reshape(sh) for o, s, dt, sh in checked]
    return _decode_tree(tree, views), (int(buf.nbytes) if target.type == "cuda" else 0)


class ScoringTensorParameters(BaseScoringTensorParameters):
    """Deduplicated global and block-type score tables loaded once per device."""

    _backend_name = "torch"
    _to_numpy = staticmethod(_torch_to_numpy)

    @property
    def nbytes(self) -> int:
        return sum(
            t.nbytes for tm in (self._tables, self._derived) for t in tm.values()
        )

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
        return raw if raw.device == device else raw.to(device)

    _move = _table
    _copy_cached_table = staticmethod(_reusable_setup(lambda stored: stored.clone()))

    def _cached_default_table(self, value: Any) -> tuple[str, torch.Tensor] | None:
        if (
            not isinstance(value, torch.Tensor)
            or value.requires_grad
            or value.is_inference()
            or self.device.type != "cpu"
            or value.dtype not in _NP_TORCH_DTYPES
        ):
            return None
        ck = (
            value.data_ptr(),
            tuple(value.shape),
            tuple(value.stride()),
            value.dtype,
            value.device,
        )
        with _DEFAULT_TABLE_LOCK:
            if (hit := _DEFAULT_TABLE_CACHE.get(ck)) is not None:
                _DEFAULT_TABLE_CACHE.move_to_end(ck)
        t_cpu = _cpu_tensor(value)
        if hit is not None and _same_bytes(t_cpu, hit[1], hit[2]):
            return hit[0], hit[1]
        if (arr := _torch_to_numpy(t_cpu)) is None:
            return None
        key = array_sha256_key(arr)
        stored = self._table(arr.copy(), self.device)
        _store_default_table_entry(ck, key, stored, _canonical_bytes(stored))
        return key, stored

    def _same_stored_value(self, value: Any, stored: Any) -> bool | None:
        if (
            not isinstance(value, torch.Tensor)
            or value.requires_grad
            or not isinstance(stored, torch.Tensor)
            or stored.device.type != "cpu"
            or value.dtype not in _NP_TORCH_DTYPES
        ):
            return None
        return _same_bytes(_cpu_tensor(value), stored)

    def _same_stored_table(self, arr: np.ndarray, stored: Any) -> bool:
        if (
            isinstance(stored, torch.Tensor)
            and stored.device.type == "cpu"
            and arr.flags.writeable
            and arr.dtype.byteorder in ("=", "|")
        ):
            return _same_bytes(torch.from_numpy(np.asarray(arr, order="C")), stored)
        return super()._same_stored_table(arr, stored)

    @_reusable_setup
    def _resolve(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        table = self._tables[key]
        if not (
            (dtype == torch.float64 and table.dtype == torch.float32)
            or (dtype == torch.int32 and table.dtype == torch.int64)
        ):
            return table
        if (conv := self._derived.get(key)) is None:
            conv = table.to(dtype)
            if dtype == torch.int32 and not torch.equal(conv, table):
                raise OverflowError("scoring index exceeds int32")
            self._derived[key] = conv
        return conv

    @classmethod
    def _write(cls, target, payload, *, known_keys=None):
        if target.suffix == ".pt" or target.name.endswith(".pt.tmp"):
            payload["tables"] = {
                k: t.detach().cpu() for k, t in payload["tables"].items()
            }
            return torch.save(payload, target)
        return super()._write(target, payload, known_keys=known_keys)

    @classmethod
    @_reusable_setup
    def _read(cls, path, max_bytes, file_spec=None):
        if not is_zstd_tensor_record(path):
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return _materialize_record(
            _read_record_host(path, file_spec=file_spec, max_bytes=max_bytes),
            device=torch.device("cpu"),
        )[0]

    @classmethod
    @_reusable_setup
    def _read_checked(cls, path, max_bytes, file_spec=None):
        if file_spec is None or not is_zstd_tensor_record(path):
            return super()._read_checked(path, max_bytes, file_spec=file_spec)
        return cls._read(path, max_bytes, file_spec=file_spec)


def _export_one_term(term, record):
    name = getattr(term, "classname", type(term).__name__)
    if _score_module_has_custom_call(term):
        raise ValueError(f"Unsupported custom scoring term: {name}")
    cls = score_term_class(EnergyTerm, name)
    if type(term) is ZeroTermPoseScoringModule:
        return {"name": name, "zero": True, "shape": term.shape}
    rot = record.rotamers
    if type(term) is not (
        TermRotamerScoringModule if rot else TermWholePoseScoringModule
    ):
        raise ValueError(f"Unsupported scoring module: {type(term).__name__}")
    kernels = cls._prepared_kernels()
    k = kernels.rotamer if rot else kernels.pose
    if type(term.term_score_poses) is not type(k) or term.term_score_poses != k:
        raise ValueError(f"Unsupported score kernel: {name}")
    if rot and term.packing_score_iterator != kernels.packing:
        raise ValueError("Unsupported packing iterator")
    return record.term(
        name,
        term.n_score_types,
        term.common_parameters,
        term.term_parameters,
        term.block_neighbor_cutoff,
        None if rot else term._neighbor_block_type_n_atoms,
    )


def _export_scorer(
    scorer: WholePoseScoringModule | RotamerScoringModule,
    coordinate_shape: tuple[int, ...],
    parameters: ScoringTensorParameters,
    *,
    share_block_types: bool = False,
) -> dict[str, Any]:
    rot = type(scorer) is RotamerScoringModule
    if getattr(scorer, "movable_blocks", None) is not None:
        raise ValueError(
            "Cannot export a scorer with movable_blocks. Pass an unmasked "
            "ScoreFunction or use the masked scorer directly."
        )
    if (
        type(scorer) not in (WholePoseScoringModule, RotamerScoringModule)
        or _global_score_hooks()
        or scorer.weights.device.type not in ("cpu", "cuda")
        or len(coordinate_shape) != (2 if rot else 3)
        or coordinate_shape[-1] != 3
        or scorer.weights.requires_grad
    ):
        raise ValueError("Unsupported or trainable scorer for tensor export")
    record = ScoreRecord(parameters, rotamers=rot, share_blocks=share_block_types)
    return record.finish(
        coordinate_shape,
        [_export_one_term(t, record) for t in scorer.term_modules],
        scorer.weights.detach().flatten(),
    )


def _bind_one_term(term, *, rotamers, cshape, device, dtype, topology, decode):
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
        fam = cls._execution_family
        key = fam if fam == "bonded" else name
        if fam in ("bonded", "connection") and key not in topology:
            _, *disp = cls._native_rotamer(
                torch.empty((0, 3), device=device, dtype=dtype),
                *common,
                *args,
                True,
                topology_only=True,
            )
            topology[key] = tuple(disp)
        inputs = _RotamerInputs(common, topology.get(key, ()))
    else:
        if common[3].shape[0] != cshape[0]:
            raise ValueError("Incompatible common scoring layout")
        inputs = _PoseInputs(common, decode(term["n_atoms"]), *topology)
    mod = cls._bind_prepared(inputs, args, term["cutoff"])
    if not rotamers and cls._execution_family == "dunbrack":
        # Share int32 Dunbrack sizes/strides across poses in the store.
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
        self._expected_coord_shape = torch.Size(shape)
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
    return sum(s.nbytes() for s in owned)


def _bind_pose_topology(terms, decode, dev, derived):
    from tmol_core.pose.bond_separation import InterBlockBondsep

    ports, conn, sep = score_topology(terms, decode)
    conns = decode(conn) if conn is not None else None
    if conns is None and sep:
        conns = torch.full(
            (*decode(sep[0]).shape[:2], ports, 2), -1, dtype=torch.int32, device=dev
        )
        if derived is not None:
            derived.append(conns)
    return conns, InterBlockBondsep(*map(decode, sep)) if sep else None


@_reusable_setup
def _bind_scorer(
    st: dict[str, Any], parameters: ScoringTensorParameters, dtype: torch.dtype
) -> tuple[WholePoseScoringModule | RotamerScoringModule, tuple[int, ...], int]:
    rotamers = st.get("rotamers")
    if type(rotamers) is not bool or dtype not in (torch.float32, torch.float64):
        raise ValueError("Invalid tensor scoring kind or dtype")
    ScoreRecord.validate(st, parameters, rotamers=rotamers)
    dev = parameters.device
    is_cuda = dev.type == "cuda"
    local = {k: (t if t.device == dev else t.to(dev)) for k, t in st["tensors"].items()}
    local_f64: dict[str, torch.Tensor] = {}
    borrowed = list(local.values()) if is_cuda else None
    derived = [] if is_cuda else None
    resolve = parameters._resolve

    def decode(val: tuple[str, Any], target=torch.float32) -> torch.Tensor | _Scalar:
        kind, item = val
        if kind == "shared":
            tbl = resolve(item, target)
            if borrowed is not None:
                borrowed.append(tbl)
            return tbl
        if kind == "local":
            t = local[item]
            if target == torch.float64 and t.dtype == torch.float32:
                if (t64 := local_f64.get(item)) is None:
                    t64 = local_f64[item] = t.double()
                return t64
            return t
        if kind == "scalar" and type(item) in (int, float, bool, type(None)):
            return item
        raise ValueError("Invalid scoring tensor reference")

    cshape = tuple(st["coordinate_shape"])
    topology: Any = (
        {} if rotamers else _bind_pose_topology(st["terms"], decode, dev, derived)
    )
    mods = [
        _bind_one_term(
            t,
            rotamers=rotamers,
            cshape=cshape,
            device=dev,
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
        scorer: WholePoseScoringModule | RotamerScoringModule = RotamerScoringModule(
            w, mods
        )
        if derived is not None:
            for disp in topology.values():
                derived.extend(disp)
    else:
        scorer = _BoundWholePoseScorer(w, mods, cshape, dtype)
        if (plan := scorer._prepare_whole_pose_plan()) is not None:
            bt = list(plan._binding_tensors(scorer.weights, dtype))
            if derived is not None:
                derived.extend(bt)
    if not is_cuda:
        return scorer, cshape, 0
    assert derived is not None and borrowed is not None
    derived.extend((scorer.weights, *local_f64.values()))
    for m in mods:
        if isinstance(m, ZeroTermPoseScoringModule):
            derived.extend(m.buffers())
    return scorer, cshape, _gpu_storage_bytes(derived, borrowed=borrowed)


def _resolve_torch_score_dtype(dtype: torch.dtype | None) -> torch.dtype:
    if dtype is None:
        return torch.float64
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    return dtype


class _BoundCoordinates(BaseBoundCoordinates):
    _float_dtypes = (torch.float32, torch.float64)
    _bind_leaf = staticmethod(
        _reusable_setup(
            lambda state, dev: _TensorLeafPlan(**_move_tensor_state(state, dev))
        )
    )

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
        h = self.heavy_coords(heavy_coords)
        return self._leaf(h if h.dtype == torch.float32 else h.to(torch.float32))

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
    _default_scorer_dtype = classmethod(
        lambda cls, backend: str(torch.get_default_dtype())
    )
    _prepare_pose = staticmethod(
        _reusable_setup(lambda pose: pose._snapshot_host_topology(versioned=True))
    )
    _host_state = staticmethod(
        _reusable_setup(lambda state: _move_tensor_state(state, torch.device("cpu")))
    )

    @classmethod
    @_reusable_setup
    def _build_default_scorer(cls, backend, kind, db, device):
        return super()._build_default_scorer(backend, kind, db, device)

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
                p.weights.requires_grad or p._has_trainable_term_parameters
                for p in (scorer.host, scorer.gpu)
                if p is not None
            ):
                raise ValueError("Cannot export trainable score parameters")
            scorer = scorer._cpu_fallback()
        if isinstance(scorer, ScoreFunction):
            scorer = scorer._render_whole_pose_for_export(pose)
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
    ) -> _ParsedRecord:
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
        parsed: _ParsedRecord,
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
        same = parameters is params and self._state["hydrogen"].device == params.device
        gpu_b = (
            None if params.device.type != "cuda" else (self._decoded_bytes or 0) * same
        )
        return self._bind(BoundEnergyTensors, params, score_dtype, gpu_b)


class _AttachHeavyGrad(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, heavy: torch.Tensor, energy: torch.Tensor, grad: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(grad)
        ctx.input_dtype = heavy.dtype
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
        if (track and self.scorer.weights.requires_grad) or (
            not track and not heavy.requires_grad
        ):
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
            completed = self._apply_opth(
                self._leaf(
                    heavy if heavy.dtype == torch.float32 else heavy.float(),
                    _check_finite=False,
                ),
                seed,
            )
        live = (
            completed
            if completed.dtype == self._score_dtype
            else completed.to(self._score_dtype)
        )
        if live.dtype == heavy.dtype == torch.float64:
            live[0, self.source_heavy_to_packed] = heavy
        energy = self.scorer(live, sum_terms=sum_terms, apply_weights=apply_weights)
        if not heavy.requires_grad or self.scorer.weights.requires_grad:
            return energy, None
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
            h, validate_seed(seed), sum_terms=sum_terms, apply_weights=apply_weights
        )
        tensors = (h, e) if g is None else (h, e, g)
        ok = (
            all(_all_finite_cpu(t) for t in tensors)
            if h.device.type == "cpu"
            else bool(torch.stack([torch.isfinite(t).all() for t in tensors]).all())
        )
        if not ok:
            raise ValueError(
                "Nonfinite coordinates, energy, or gradient in tensor score"
            )
        return _AttachHeavyGrad.apply(h, e, g).clone() if g is not None else e

    __call__ = score
