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
from tmol.score import _score_function as _sf
from tmol.score._energy_term import EnergyTerm, _score_bridge
from tmol.score._mps_offload import OffloadedWholePoseScoringModule
from tmol.score.common import _scoring_module as _sm
from tmol.utility import resolve_device
from tmol_core.pack.tensor_opth import validate_seed
from tmol_core.scoring import tensor_energy as _te
from tmol_core.scoring.score_record import ScoreRecord, score_term_class, score_topology

array_sha256_key = _te.array_sha256_key
_ParsedRecord = tuple[Any, list[tuple[int, int, str, list[int]]], torch.Tensor]
_NP_DTYPES = frozenset(getattr(torch, n) for n in _te.NP_DTYPES)
_DTYPES = {n: getattr(torch, n) for n in (*_te.NP_DTYPES, "bfloat16")}
_FLOAT_DTYPES = (torch.float32, torch.float64)
_MAX_REC_BYTES = 256 * 2**20
_TABLE_LOCK = threading.RLock()
_TABLE_CACHE: OrderedDict = OrderedDict()
_TABLE_CACHE_MAXSIZE = 2048
_TABLE_CACHE_BYTES = 0


def _canon_bytes(t: torch.Tensor) -> torch.Tensor:
    if not t.numel():
        return t.new_empty((0,), dtype=torch.uint8)
    flat = t.reshape(-1)
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8)


def _same_bytes(a: torch.Tensor, b: torch.Tensor, b_bytes=None) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if not a.numel():
        return True
    ab, bb = _canon_bytes(a), _canon_bytes(b) if b_bytes is None else b_bytes
    n = ab.numel()
    if n != bb.numel():
        return False
    if not n or (ab.device == bb.device and ab.data_ptr() == bb.data_ptr()):
        return True
    h = n & ~7
    al = ab.data_ptr() | bb.data_ptr() | ab.storage_offset() | bb.storage_offset()
    if h and not (al & 7):
        eq_h = torch.equal(ab[:h].view(torch.int64), bb[:h].view(torch.int64))
        return eq_h and (h == n or torch.equal(ab[h:], bb[h:]))
    return torch.equal(ab, bb)


def _store_default_table_entry(ck, key, stored, sbytes) -> None:
    global _TABLE_CACHE_BYTES
    nb, cache = int(sbytes.numel()), _TABLE_CACHE
    if nb > _MAX_REC_BYTES:
        return
    with _TABLE_LOCK:
        if (old := cache.pop(ck, None)) is not None:
            _TABLE_CACHE_BYTES = max(0, _TABLE_CACHE_BYTES - old[3])
        while cache and (
            len(cache) >= _TABLE_CACHE_MAXSIZE
            or _TABLE_CACHE_BYTES + nb > _MAX_REC_BYTES
        ):
            _, (_, _, _, eb) = cache.popitem(last=False)
            _TABLE_CACHE_BYTES = max(0, _TABLE_CACHE_BYTES - eb)
        cache[ck] = (key, stored, sbytes, nb)
        _TABLE_CACHE_BYTES += nb


def _is_cpu_tensor(v: Any) -> bool:
    return isinstance(v, torch.Tensor) and v.device.type == "cpu"


def _is_static_np(val: Any) -> bool:
    return (
        isinstance(val, torch.Tensor)
        and not val.requires_grad
        and val.dtype in _NP_DTYPES
    )


def _torch_to_numpy(val: Any) -> np.ndarray | None:
    if not isinstance(val, torch.Tensor):
        return None
    if not _is_static_np(val):
        raise ValueError("Unsupported or live-gradient tensor in record")
    return val.detach().cpu().contiguous().numpy()


def _cpu_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.detach() if t.device.type == "cpu" else t.detach().cpu()


def _all_finite_cpu(t: torch.Tensor) -> bool:
    if t.numel() == 1:
        return math.isfinite(t.item())
    return math.isfinite(t.sum().item()) or bool(torch.isfinite(t).all())


@_sm._reusable_setup
def _read_record_host(
    path: Path, *, spec=None, file_spec=None, max_bytes=_MAX_REC_BYTES, pin_memory=False
) -> _ParsedRecord:
    def _alloc(sz: int):
        h = torch.empty(
            sz, dtype=torch.uint8, device="cpu", pin_memory=pin_memory and sz > 0
        )
        return h, memoryview(h.numpy())

    return _te.read_record_into(
        path,
        _alloc,
        spec=spec,
        file_spec=file_spec,
        max_bytes=max_bytes,
        allowed_dtypes=_DTYPES,
    )[:3]


@_sm._reusable_setup
def _materialize_record(
    parsed: _ParsedRecord, *, device: torch.device, non_blocking: bool = False
) -> tuple[Any, int | None]:
    tree, checked, host = parsed
    target = torch.device(device)
    buf = host.to(target, non_blocking=non_blocking)
    views = [
        buf.narrow(0, o, s).view(_DTYPES[k]).reshape(sh) for o, s, k, sh in checked
    ]
    return _te.decode_tree(tree, views), int(buf.nbytes) if target.type == "cuda" else 0


class ScoringTensorParameters(_te.BaseScoringTensorParameters):
    """Deduplicated global and block-type score tables loaded once per device."""

    _backend_name = "torch"
    _to_numpy = staticmethod(_torch_to_numpy)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for m in (self._tables, self._derived) for t in m.values())

    @staticmethod
    def _resolve_device(device):
        t = resolve_device(device)
        if t.type not in ("cpu", "cuda"):
            raise ValueError("Tensor scoring currently supports CPU and CUDA")
        return t

    @staticmethod
    @_sm._reusable_setup
    def _table(raw, device):
        if isinstance(raw, np.ndarray):
            raw = torch.from_numpy(np.asarray(raw, order="C"))
        if type(raw) is not torch.Tensor:
            raise ValueError("Corrupt shared scoring tensor")
        return raw if raw.device == device else raw.to(device)

    _move = _table
    _copy_cached_table = staticmethod(_sm._reusable_setup(lambda s: s.clone()))

    def _cached_default_table(self, v: Any) -> tuple[str, torch.Tensor] | None:
        if self.device.type != "cpu" or not _is_static_np(v) or v.is_inference():
            return None
        ck = (v.data_ptr(), tuple(v.shape), tuple(v.stride()), v.dtype, v.device)
        with _TABLE_LOCK:
            if (hit := _TABLE_CACHE.get(ck)) is not None:
                _TABLE_CACHE.move_to_end(ck)
        t_cpu = _cpu_tensor(v)
        if hit is not None and _same_bytes(t_cpu, hit[1], hit[2]):
            return hit[0], hit[1]
        arr = t_cpu.contiguous().numpy()
        key, stored = array_sha256_key(arr), self._table(arr.copy(), self.device)
        _store_default_table_entry(ck, key, stored, _canon_bytes(stored))
        return key, stored

    def _same_stored_value(self, v: Any, stored: Any) -> bool | None:
        if _is_static_np(v) and _is_cpu_tensor(stored):
            return _same_bytes(_cpu_tensor(v), stored)
        return None

    def _same_stored_table(self, arr: np.ndarray, stored: Any) -> bool:
        if (
            _is_cpu_tensor(stored)
            and arr.flags.writeable
            and arr.dtype.byteorder in ("=", "|")
        ):
            return _same_bytes(torch.from_numpy(np.asarray(arr, order="C")), stored)
        return super()._same_stored_table(arr, stored)

    @_sm._reusable_setup
    def _resolve(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        t = self._tables[key]
        if (dtype, t.dtype) not in (
            (torch.float64, torch.float32),
            (torch.int32, torch.int64),
        ):
            return t
        if (conv := self._derived.get(key)) is None:
            conv = t.to(dtype)
            if dtype == torch.int32 and not torch.equal(conv, t):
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
    @_sm._reusable_setup
    def _read(cls, path, max_bytes, file_spec=None):
        if not _te.is_zstd_tensor_record(path):
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        parsed = _read_record_host(path, file_spec=file_spec, max_bytes=max_bytes)
        return _materialize_record(parsed, device=torch.device("cpu"))[0]

    @classmethod
    @_sm._reusable_setup
    def _read_checked(cls, path, max_bytes, file_spec=None):
        if file_spec is None or not _te.is_zstd_tensor_record(path):
            return super()._read_checked(path, max_bytes, file_spec=file_spec)
        return cls._read(path, max_bytes, file_spec=file_spec)


def _export_one_term(term, rec):
    name = getattr(term, "classname", type(term).__name__)
    if _sf._score_module_has_custom_call(term):
        raise ValueError(f"Unsupported custom scoring term: {name}")
    cls = score_term_class(EnergyTerm, name)
    if type(term) is _sm.ZeroTermPoseScoringModule:
        return {"name": name, "zero": True, "shape": term.shape}
    rot = rec.rotamers
    want = _sm.TermRotamerScoringModule if rot else _sm.TermWholePoseScoringModule
    if type(term) is not want:
        raise ValueError(f"Unsupported scoring module: {type(term).__name__}")
    ks = cls._prepared_kernels()
    k = ks.rotamer if rot else ks.pose
    if type(term.term_score_poses) is not type(k) or term.term_score_poses != k:
        raise ValueError(f"Unsupported score kernel: {name}")
    if rot and term.packing_score_iterator != ks.packing:
        raise ValueError("Unsupported packing iterator")
    return rec.term(
        name,
        term.n_score_types,
        term.common_parameters,
        term.term_parameters,
        term.block_neighbor_cutoff,
        None if rot else term._neighbor_block_type_n_atoms,
    )


def _export_scorer(
    scorer: _sf.WholePoseScoringModule | _sf.RotamerScoringModule,
    coordinate_shape: tuple[int, ...],
    parameters: ScoringTensorParameters,
    *,
    share_block_types: bool = False,
) -> dict[str, Any]:
    rot = type(scorer) is _sf.RotamerScoringModule
    if getattr(scorer, "movable_blocks", None) is not None:
        raise ValueError(
            "Cannot export a scorer with movable_blocks. Pass an unmasked "
            "ScoreFunction or use the masked scorer directly."
        )
    if (
        type(scorer) not in (_sf.WholePoseScoringModule, _sf.RotamerScoringModule)
        or _sf._global_score_hooks()
        or scorer.weights.device.type not in ("cpu", "cuda")
        or len(coordinate_shape) != (2 if rot else 3)
        or coordinate_shape[-1] != 3
        or scorer.weights.requires_grad
    ):
        raise ValueError("Unsupported or trainable scorer for tensor export")
    rec = ScoreRecord(parameters, rotamers=rot, share_blocks=share_block_types)
    terms = [_export_one_term(t, rec) for t in scorer.term_modules]
    return rec.finish(coordinate_shape, terms, scorer.weights.detach().flatten())


def _bind_one_term(term, rot, cshape, dev, dtype, topo, decode):
    name = term["name"]
    if term["zero"]:
        lanes, poses = term["shape"]
        mod = _sm.ZeroTermPoseScoringModule(name, lanes, poses, dev)
        mod.n_score_types = lanes
        return mod
    cls = score_term_class(EnergyTerm, name)
    common = tuple(decode(p) for p in term["common"])
    if len(common) != (13 if rot else 12):
        raise ValueError("Incompatible common scoring layout")
    args = tuple(decode(p, dtype) for p in term["arguments"])
    if rot:
        fam = cls._execution_family
        key = fam if fam == "bonded" else name
        if fam in ("bonded", "connection") and key not in topo:
            e = torch.empty((0, 3), device=dev, dtype=dtype)
            topo[key] = tuple(
                cls._native_rotamer(e, *common, *args, True, topology_only=True)[1:]
            )
        ins = _sm._RotamerInputs(common, topo.get(key, ()))
    else:
        if common[3].shape[0] != cshape[0]:
            raise ValueError("Incompatible common scoring layout")
        ins = _sm._PoseInputs(common, decode(term["n_atoms"]), *topo)
    mod = cls._bind_prepared(ins, args, term["cutoff"])
    if not rot:
        if cls._execution_family == "dunbrack":
            mod._plan_parameters = tuple(
                (
                    decode(r, torch.int32)
                    if r[0] == "shared" and t.dtype == torch.int64
                    else t
                )
                for r, t in zip(term["arguments"], mod.term_parameters, strict=True)
            )
        if dtype == torch.float64:
            mod._static_tail_for_coords(torch.empty(0, dtype=torch.float64, device=dev))
    return mod


class _BoundWholePoseScorer(_sf.WholePoseScoringModule):
    """The bound tables are specific to one coordinate layout and precision."""

    def __init__(self, weights, terms, shape, dtype):
        super().__init__(weights, terms)
        self.coordinate_shape, self._score_dtype = shape, dtype
        self._expected_coord_shape = torch.Size(shape)

    def _fork(self):
        s = copy(self)
        s._init_weights(self.weights)
        s._reset_cuda_state()
        if self._whole_pose_plan is not None:
            s._whole_pose_plan = self._whole_pose_plan._fork()
        return s

    def __call__(self, coords, sum_terms=True, apply_weights=True):
        _te.validate_pose_coords(
            coords, self.coordinate_shape, self.weights.device, self._score_dtype
        )
        return super().__call__(coords, sum_terms, apply_weights)


def _gpu_storage_bytes(tensors, *, borrowed=()):
    if not tensors or not tensors[0].is_cuda:
        return 0
    owned = {t.untyped_storage() for t in tensors}
    owned.difference_update(t.untyped_storage() for t in borrowed)
    return sum(s.nbytes() for s in owned)


@_sm._reusable_setup
def _bind_scorer(
    st: dict[str, Any], parameters: ScoringTensorParameters, dtype: torch.dtype
) -> tuple[_sf.WholePoseScoringModule | _sf.RotamerScoringModule, tuple[int, ...], int]:
    rot = st.get("rotamers")
    if type(rot) is not bool or dtype not in _FLOAT_DTYPES:
        raise ValueError("Invalid tensor scoring kind or dtype")
    ScoreRecord.validate(st, parameters, rotamers=rot)
    dev = parameters.device
    is_cuda = dev.type == "cuda"
    local = {k: (t if t.device == dev else t.to(dev)) for k, t in st["tensors"].items()}
    local_f64: dict[str, torch.Tensor] = {}
    borrowed, derived = (list(local.values()), []) if is_cuda else (None, None)

    def decode(val, target=torch.float32):
        kind, item = val
        if kind == "shared":
            tbl = parameters._resolve(item, target)
            if borrowed is not None:
                borrowed.append(tbl)
            return tbl
        if kind == "local":
            t = local[item]
            if target == torch.float64 and t.dtype == torch.float32:
                if item not in local_f64:
                    local_f64[item] = t.double()
                return local_f64[item]
            return t
        if kind == "scalar" and type(item) in (int, float, bool, type(None)):
            return item
        raise ValueError("Invalid scoring tensor reference")

    cshape = tuple(st["coordinate_shape"])
    if rot:
        topo: Any = {}
    else:
        from tmol_core.pose.bond_separation import InterBlockBondsep

        ports, conn, sep = score_topology(st["terms"], decode)
        conns = None if conn is None else decode(conn)
        if conns is None and sep:
            sh = (*decode(sep[0]).shape[:2], ports, 2)
            conns = torch.full(sh, -1, dtype=torch.int32, device=dev)
            if derived is not None:
                derived.append(conns)
        topo = (conns, InterBlockBondsep(*map(decode, sep)) if sep else None)
    mods = [
        _bind_one_term(t, rot, cshape, dev, dtype, topo, decode) for t in st["terms"]
    ]
    w = decode(st["weights"])
    total_st = sum(m.n_score_types for m in mods)
    if not isinstance(w, torch.Tensor) or w.ndim != 1 or w.numel() != total_st:
        raise ValueError("Incompatible scoring weights")
    if rot:
        scorer: Any = _sf.RotamerScoringModule(w, mods)
        extra = [t for d in topo.values() for t in d] if is_cuda else ()
    else:
        scorer = _BoundWholePoseScorer(w, mods, cshape, dtype)
        plan = scorer._prepare_whole_pose_plan()
        extra = (
            list(plan._binding_tensors(scorer.weights, dtype))
            if plan is not None
            else ()
        )
    if not is_cuda:
        return scorer, cshape, 0
    assert derived is not None and borrowed is not None
    derived.extend((*extra, scorer.weights, *local_f64.values()))
    for m in mods:
        if isinstance(m, _sm.ZeroTermPoseScoringModule):
            derived.extend(m.buffers())
    return scorer, cshape, _gpu_storage_bytes(derived, borrowed=borrowed)


def _resolve_torch_score_dtype(dtype: torch.dtype | None) -> torch.dtype:
    if dtype is None:
        return torch.float64
    if dtype not in _FLOAT_DTYPES:
        raise ValueError("dtype must be torch.float32 or torch.float64")
    return dtype


class _BoundCoordinates(_te.BaseBoundCoordinates):
    _float_dtypes = _FLOAT_DTYPES
    _bind_leaf = staticmethod(
        _sm._reusable_setup(lambda s, d: _TensorLeafPlan(**_move_tensor_state(s, d)))
    )

    @staticmethod
    def _bind_opth(state, parameters):
        from tmol.pack._tensor_opth import _BoundTensorOptH

        return _BoundTensorOptH(state, parameters)

    @_sm._reusable_setup
    def _make_hydrogen_mask(self, hydrogen):
        mask = torch.zeros_like(self._leaf.leaf_args[1])
        mask[0, hydrogen.to(mask.device)] = True
        return mask

    def complete(self, heavy_coords: torch.Tensor) -> torch.Tensor:
        return self._leaf(self.heavy_coords(heavy_coords).float())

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
        a = self._leaf.leaf_args
        return _score_bridge("leaf_atoms")(
            coords, [a[0], self._hydrogen_mask, *a[2:], packed]
        )


class TensorModule(_te.BaseTensorModule):
    """Reusable leaf, OptH or scoring module with portable parameter tables."""

    def __init__(
        self, state: dict[str, Any], *, device: torch.device | str | None = None
    ) -> None:
        super().__init__(state, device=device)

    _param_cls = ScoringTensorParameters
    _coordinates_cls = _BoundCoordinates
    _prepare_leaf = staticmethod(_TensorLeafPlan.prepare)
    _default_scorer_dtype = classmethod(
        lambda cls, backend: str(torch.get_default_dtype())
    )
    _prepare_pose = staticmethod(
        _sm._reusable_setup(lambda p: p._snapshot_host_topology(versioned=True))
    )
    _host_state = staticmethod(
        _sm._reusable_setup(lambda s: _move_tensor_state(s, torch.device("cpu")))
    )

    @classmethod
    @_sm._reusable_setup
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
            parts = (p for p in (scorer.host, scorer.gpu) if p is not None)
            if any(
                p.weights.requires_grad or p._has_trainable_term_parameters
                for p in parts
            ):
                raise ValueError("Cannot export trainable score parameters")
            scorer = scorer._cpu_fallback()
        if isinstance(scorer, _sf.ScoreFunction):
            scorer = scorer._render_whole_pose_for_export(pose)
        elif (
            type(scorer) is _sf.WholePoseScoringModule and scorer.movable_blocks is None
        ):
            layout = getattr(scorer, "_rendered_topology", None)
            if layout is None or not layout.matches(pose):
                raise ValueError(
                    "Scorer topology does not match the pose. Pass a ScoreFunction "
                    "or render a new scorer for this pose."
                )
        sh = tuple(pose.coords.shape)
        return _export_scorer(
            scorer, sh, parameters, share_block_types=share_block_types
        )

    @staticmethod
    def _bind_scorer(state, parameters, dtype=torch.float32):
        scorer, shape, local_bytes = _bind_scorer(state, parameters, dtype)
        if not isinstance(scorer, _sf.WholePoseScoringModule):
            raise ValueError("Whole-pose tensor scorer expected")
        return scorer, shape, local_bytes


render_leaf_atom_module = TensorModule.render_leaf_atom_module
render_opt_h_module = TensorModule.render_opt_h_module
render_scoring_module = TensorModule.render_scoring_module


class EnergyTensorPlan(_te.BaseEnergyTensorPlan):
    """Precompiled fixed-topology completion, ``OptH``, and whole-pose scoring plan."""

    _module_cls = TensorModule
    _param_cls = ScoringTensorParameters

    @_sm._reusable_setup
    def to(self, device: torch.device | str) -> EnergyTensorPlan:
        t = self._param_cls._resolve_device(device)
        return type(self)(_move_tensor_state(self._state, t), _default_device=t)

    @classmethod
    def _load_host(
        cls, root, spec, runtime_id=None, max_bytes=_MAX_REC_BYTES, *, pin_memory=False
    ) -> _ParsedRecord:
        p = _read_record_host(
            Path(root), spec=spec, max_bytes=max_bytes, pin_memory=pin_memory
        )
        cls._verify_header(p[0].get("dict") if type(p[0]) is dict else None, runtime_id)
        return p

    @classmethod
    def _from_host(cls, parsed, runtime_id=None, *, non_blocking=False, device=None):
        t = resolve_device(device)
        st, b = _materialize_record(parsed, device=t, non_blocking=non_blocking)
        cls._verify_header(st, runtime_id)
        return cls(st, _decoded_bytes=b, _default_device=t)

    @classmethod
    def _load_plan(
        cls, root, spec, runtime_id=None, max_bytes=_MAX_REC_BYTES, *, device=None
    ):
        h = cls._load_host(root, spec, runtime_id, max_bytes=max_bytes)
        return cls._from_host(h, runtime_id, device=device)

    def bind(
        self,
        parameters: ScoringTensorParameters | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> BoundEnergyTensors:
        """Return a reusable scorer on the requested device (defaults to float64)."""
        dt, params = _resolve_torch_score_dtype(dtype), self._parameters(
            parameters, device
        )
        same = parameters is params and self._state["hydrogen"].device == params.device
        gpu_b = (
            None if params.device.type != "cuda" else (self._decoded_bytes or 0) * same
        )
        return self._bind(BoundEnergyTensors, params, dt, gpu_b)


class _AttachHeavyGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, heavy, energy, grad):
        ctx.save_for_backward(grad)
        ctx.input_dtype = heavy.dtype
        return energy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        (g,) = ctx.saved_tensors
        return (g * grad_out.to(g.dtype).reshape(())).to(ctx.input_dtype), None, None


class BoundEnergyTensors(_BoundCoordinates):
    """Callable fixed-topology completion, OptH and differentiable scorer."""

    def __init__(
        self,
        state: dict[str, Any],
        parameters: ScoringTensorParameters,
        gpu_bytes: int | None = None,
    ) -> None:
        super().__init__(state, parameters, gpu_bytes)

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
                self._leaf(heavy.float(), _check_finite=False), seed
            )
        live = completed.to(self._score_dtype)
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
        """Score float32 or float64 heavy coordinates [n_heavy, 3] in angstroms."""
        h = self.heavy_coords(heavy_coords)
        e, g = self._score_pose_unchecked(
            h, validate_seed(seed), sum_terms=sum_terms, apply_weights=apply_weights
        )
        ts = (h, e) if g is None else (h, e, g)
        if h.device.type == "cpu":
            ok = all(_all_finite_cpu(t) for t in ts)
        else:
            ok = bool(torch.stack([torch.isfinite(t).all() for t in ts]).all())
        if not ok:
            raise ValueError(
                "Nonfinite coordinates, energy, or gradient in tensor score"
            )
        return _AttachHeavyGrad.apply(h, e, g).clone() if g is not None else e

    __call__ = score
