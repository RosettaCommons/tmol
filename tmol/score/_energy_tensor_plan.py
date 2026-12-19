"""Precompiled fixed-topology completion, OptH, and differentiable scoring plans."""

from __future__ import annotations

import copy
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tmol.io.details._tensor_leaf_atoms import _TensorLeafPlan, _move_tensor_state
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
    TermRotamerScoringModule,
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)
from tmol.utility import resolve_device
from tmol_core.scoring.channels import (
    RESIDUE_SCORES,
    MOVABLE_BLOCK_TERMS,
    TERM_CLASSES,
    term_name,
)
from tmol_core.scoring.tensor_store import (
    BaseEnergyTensorPlan,
    BaseBoundCoordinates,
    BaseTensorModule,
    BaseScoringTensorParameters,
    ScoreRecord,
    native_term_classes,
    score_topology,
    decode_tree as _decode_tree,
    decompress_record_bytes as _decompress_record_bytes,
    is_zstd_tensor_record,
    parse_record_header,
    NP_DTYPES,
)

_MOVABLE_NAMES = frozenset(map(term_name, MOVABLE_BLOCK_TERMS))
_Scalar = int | float | bool | None
_dtypes = {name: getattr(torch, name) for name in (*NP_DTYPES, "bfloat16")}


def _torch_to_numpy(val: Any) -> np.ndarray | None:
    if isinstance(val, torch.Tensor):
        if val.requires_grad:
            raise ValueError("Unsupported or live-gradient tensor in record")
        kind = str(val.dtype).removeprefix("torch.")
        if kind not in NP_DTYPES:
            raise ValueError("Unsupported or live-gradient tensor in record")
        return val.detach().cpu().contiguous().numpy()
    return None


def _read_record_host(
    path: Path,
    *,
    spec: dict[str, Any] | None = None,
    max_bytes: int = 256 * 2**20,
    pin_memory: bool = False,
) -> tuple[Any, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor]:
    data = _decompress_record_bytes(path, spec=spec, max_bytes=max_bytes)
    tree, raw_checked, start = parse_record_header(data, allowed_dtypes=_dtypes)
    checked = [(off, sz, _dtypes[kind], sh) for off, sz, kind, sh in raw_checked]
    width = len(data) - start
    if not width:
        host = torch.empty(0, dtype=torch.uint8)
    elif pin_memory:
        host = torch.empty(width, dtype=torch.uint8, pin_memory=True)
        host.numpy()[:] = np.frombuffer(data, dtype=np.uint8, offset=start)
    else:
        host = torch.from_numpy(
            np.frombuffer(data, dtype=np.uint8, offset=start).copy()
        )
    return tree, checked, host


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


@cache
def _term_classes():
    """Resolve the same stock kernels used by ordinary rendered modules."""
    import tmol.score as score

    classes = native_term_classes(score)
    for key in (*RESIDUE_SCORES, "na_torsion"):
        classes[term_name(key)] = getattr(score, TERM_CLASSES[key])
    return classes


class ScoringTensorParameters(BaseScoringTensorParameters):
    """Deduplicated global and block-type score tables loaded once per device."""

    _move = staticmethod(torch.Tensor.to)

    @property
    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for tm in (self._tables, self._derived)
            for t in tm.values()
        )

    _to_numpy = staticmethod(_torch_to_numpy)

    @staticmethod
    def _local(value):
        if not isinstance(value, torch.Tensor) or value.requires_grad:
            raise ValueError("Unsupported or trainable scoring argument")
        return value.detach().cpu().contiguous()

    @staticmethod
    def _resolve_device(device):
        target = resolve_device(device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("Tensor scoring currently supports CPU and CUDA")
        return target

    @staticmethod
    def _table(raw, device):
        if isinstance(raw, np.ndarray):
            raw = torch.from_numpy(np.ascontiguousarray(raw))
        if type(raw) is not torch.Tensor:
            raise ValueError("Corrupt shared scoring tensor")
        return raw.to(device)

    def _resolve(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        table = self._tables[key]
        if dtype == torch.float64 and table.dtype == torch.float32:
            if key not in self._derived:
                self._derived[key] = table.double()
            return self._derived[key]
        return table

    @classmethod
    def _write(cls, target, payload):
        if target.suffix == ".pt" or target.name.endswith(".pt.tmp"):
            payload["tables"] = {
                k: t.detach().cpu() for k, t in payload["tables"].items()
            }
            return torch.save(payload, target)
        return super()._write(target, payload)

    @staticmethod
    def _read(path, max_bytes):
        if not is_zstd_tensor_record(path):
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        parsed = _read_record_host(path, max_bytes=max_bytes)
        return _materialize_record(parsed, device=torch.device("cpu"))[0]


def _export_one_term(term, record):
    specs, rotamers = _term_classes(), record.rotamers
    if _score_module_has_custom_call(term) or term.classname not in specs:
        raise ValueError(f"Unsupported custom scoring term: {term.classname}")
    if type(term) is ZeroTermPoseScoringModule:
        return {"name": term.classname, "zero": True, "shape": term.shape}
    expected_cls = TermRotamerScoringModule if rotamers else TermWholePoseScoringModule
    if type(term) is not expected_cls:
        raise ValueError(f"Unsupported scoring module: {type(term).__name__}")
    cls = specs[term.classname]
    kernel = (
        cls.get_rotamer_score_term_function()
        if rotamers
        else cls.get_pose_score_term_function()
    )
    if (
        type(term.term_score_poses) is not type(kernel)
        or term.term_score_poses != kernel
    ):
        raise ValueError(f"Unsupported score kernel: {term.classname}")
    entry = record.term(
        term.classname,
        term.n_score_types,
        term.common_parameters,
        term.term_parameters,
        term.block_neighbor_cutoff,
    )
    if rotamers:
        if term.packing_score_iterator != cls.get_packing_rotamer_score_term_function():
            raise ValueError("Unsupported packing iterator")
    else:
        entry["n_atoms"] = record.encode(
            term._neighbor_block_type_n_atoms, record.share_blocks
        )
    return entry


def _offloaded_host_terms(scorer):
    """Reassemble original term order using the same CPU twin as float64."""
    for part in (scorer.host, scorer.gpu):
        if part is None:
            continue
        if (
            type(part) is not WholePoseScoringModule
            or part.movable_blocks is not None
            or part.weights.requires_grad
            or any(_score_module_has_custom_call(m) for m in part.term_modules)
            # Native argument lists also contain tensors outside nn.Module.parameters().
            or any(p.requires_grad for p in part._score_parameters)
        ):
            raise ValueError("Unsupported or trainable scorer for tensor export")

    ordered = []
    for part, lanes in (
        (scorer.host, scorer.plan.host_lanes),
        (scorer._get_host_twin(), scorer.plan.gpu_lanes),
    ):
        if part is None:
            continue
        offset = 0
        for term in part.term_modules:
            ordered.append((int(lanes[offset]), term))
            offset += term.n_score_types
    return [term for _, term in sorted(ordered)]


def _export_scorer(
    scorer: (
        WholePoseScoringModule | RotamerScoringModule | OffloadedWholePoseScoringModule
    ),
    coordinate_shape: tuple[int, ...],
    parameters: ScoringTensorParameters,
    *,
    share_block_types: bool = False,
) -> dict[str, Any]:
    rotamers = type(scorer) is RotamerScoringModule
    if (
        type(scorer)
        not in (
            WholePoseScoringModule,
            RotamerScoringModule,
            OffloadedWholePoseScoringModule,
        )
        or _global_score_hooks()
        or scorer.weights.device.type not in ("cpu", "cuda")
        or len(coordinate_shape) != (2 if rotamers else 3)
        or coordinate_shape[-1] != 3
        or scorer.weights.requires_grad
    ):
        raise ValueError("Unsupported or trainable scorer for tensor export")
    record = ScoreRecord(parameters, rotamers=rotamers, share_blocks=share_block_types)
    modules = (
        _offloaded_host_terms(scorer)
        if type(scorer) is OffloadedWholePoseScoringModule
        else scorer.term_modules
    )
    terms = [_export_one_term(t, record) for t in modules]
    return record.finish(coordinate_shape, terms, scorer.weights.detach().flatten())


def _bind_one_term(
    term: dict[str, Any],
    *,
    rotamers: bool,
    cshape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    specs: dict[str, Any],
    topology,
    decode: Any,
) -> Any:
    name = term["name"]
    if name not in specs:
        raise ValueError(f"Unsupported score kernel: {name}")
    cls = specs[name]
    if term["zero"]:
        lanes, poses = term["shape"]
        mod = ZeroTermPoseScoringModule(name, lanes, poses, device)
        mod.n_score_types = lanes
        return mod
    common = tuple(decode(p) for p in term["common"])
    if len(common) != (13 if rotamers else 12):
        raise ValueError("Incompatible common scoring layout")
    args = tuple(decode(p, True) for p in term["arguments"])
    if rotamers:
        mod = TermRotamerScoringModule(
            name,
            _RotamerInputs(common),
            args,
            cls.get_rotamer_score_term_function(),
            None,
            term["cutoff"],
            cls._shared_rotamer_dispatch,
            cls._rotamer_dispatch_key,
            cls.get_packing_rotamer_score_term_function(),
        )
    else:
        if common[3].shape[0] != cshape[0]:
            raise ValueError("Incompatible common scoring layout")
        # WholePoseScoringModule handles torch.no_grad() at call time.
        mod = TermWholePoseScoringModule(
            name,
            _PoseInputs(common, decode(term["n_atoms"]), *topology),
            args,
            cls.get_pose_score_term_function(),
            term["cutoff"],
        )
        if name in _MOVABLE_NAMES:
            mod._movable_blocks_slot = len(args) - 1
        if dtype == torch.float64:
            mod._static_tail_for_coords(
                torch.empty(0, dtype=torch.float64, device=device)
            )
    mod.n_score_types = term["n_score_types"]
    return mod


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

    def decode(val: tuple[str, Any], convert: bool = False) -> torch.Tensor | _Scalar:
        kind, item = val
        if kind == "local":
            if (
                convert
                and dtype == torch.float64
                and local[item].dtype == torch.float32
            ):
                if item not in local_f64:
                    local_f64[item] = local[item].double()
                return local_f64[item]
            return local[item]
        if kind == "shared":
            return parameters._resolve(item, dtype if convert else torch.float32)
        if kind == "scalar" and type(item) in (int, float, bool, type(None)):
            return item
        raise ValueError("Invalid scoring tensor reference")

    specs, cshape = _term_classes(), tuple(st["coordinate_shape"])
    topology = None
    if not rotamers:
        from tmol_core.pose.bond_separation import InterBlockBondsep

        ports, conn, sep = score_topology(st["terms"], decode)
        conns = decode(conn) if conn is not None else None
        if conns is None and sep:
            shape = (*decode(sep[0]).shape[:2], ports, 2)
            conns = torch.full(shape, -1, dtype=torch.int32, device=device)
        topology = conns, InterBlockBondsep(*map(decode, sep)) if sep else None
    mods = [
        _bind_one_term(
            t,
            rotamers=rotamers,
            cshape=cshape,
            device=device,
            dtype=dtype,
            specs=specs,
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
        return RotamerScoringModule(w, mods), cshape, 0
    wsm = WholePoseScoringModule(w, mods)
    probe = torch.empty((int(cshape[0]), int(cshape[1]), 3), dtype=dtype, device=device)
    plan = wsm._get_whole_pose_plan(probe)
    if plan is not None and dtype == torch.float64:
        plan._tensors_for_dtype(torch.float64)
    f64_b = sum(t.nbytes for t in local_f64.values()) if device.type == "cuda" else 0
    return wsm, cshape, f64_b


def _resolve_torch_score_dtype(dtype: torch.dtype | None) -> torch.dtype:
    if dtype is None:
        return torch.float64
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    return dtype


class _BoundCoordinates(BaseBoundCoordinates):
    _float_dtypes = (torch.float32, torch.float64)

    @staticmethod
    def _bind_leaf(state, device):
        return _TensorLeafPlan(**_move_tensor_state(state, device))

    @staticmethod
    def _bind_opth(state, parameters):
        from tmol.pack._tensor_opth import _BoundTensorOptH

        return _BoundTensorOptH(state, parameters)

    def _make_hydrogen_mask(self, hydrogen):
        mask = torch.zeros_like(self._leaf.leaf_args[1])
        mask[0, hydrogen.to(mask.device)] = True
        return mask

    def complete(self, heavy_coords: torch.Tensor) -> torch.Tensor:
        return self._leaf(self.heavy_coords(heavy_coords).to(torch.float32))

    def optimize_hydrogens(self, coords: torch.Tensor, seed: int = 0) -> torch.Tensor:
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
        from tmol._construction_ops import _gen_pose_leaf_atoms

        args = self._leaf.leaf_args
        return _gen_pose_leaf_atoms(
            coords, args[0], self._hydrogen_mask, *args[2:], packed
        )


class TensorModule(BaseTensorModule):
    """Reusable leaf, OptH or scoring module with portable parameter tables."""

    _param_cls = ScoringTensorParameters
    _coordinates_cls = _BoundCoordinates
    _prepare_leaf = staticmethod(_TensorLeafPlan.prepare)

    @staticmethod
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
        if isinstance(scorer, ScoreFunction):
            scorer = scorer.render_whole_pose_scoring_module(
                pose, _allow_mps_offload=False
            )
        return _export_scorer(
            scorer,
            tuple(pose.coords.shape),
            parameters,
            share_block_types=share_block_types,
        )

    @staticmethod
    def _bind_scorer(state, parameters, dtype=torch.float32):
        scorer, shape, f64_bytes = _bind_scorer(state, parameters, dtype)
        if not isinstance(scorer, WholePoseScoringModule):
            raise ValueError("Whole-pose tensor scorer expected")
        return scorer, shape, f64_bytes


render_leaf_atom_module = TensorModule.render_leaf_atom_module
render_opt_h_module = TensorModule.render_opt_h_module
render_scoring_module = TensorModule.render_scoring_module


class EnergyTensorPlan(BaseEnergyTensorPlan):
    """Precompiled fixed-topology completion, ``OptH``, and whole-pose scoring plan."""

    _module_cls = TensorModule
    _param_cls = ScoringTensorParameters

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
        """Return a reusable scorer on the requested device. Scoring defaults to float64."""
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
        res = copy.copy(self)
        res.scorer = WholePoseScoringModule(
            self.scorer.weights.flatten(), self.scorer.term_modules
        )
        return res

    @staticmethod
    def _score_input(heavy, sum_terms):
        # Differentiate only the local reconstruction. The caller gets a
        # compact first-order gradient, independent of the scorer's workspaces.
        track = sum_terms and torch.is_grad_enabled() and heavy.requires_grad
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
        if not heavy.requires_grad:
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

        Returns [1] with coordinate gradients for the total score. Use
        ``sum_terms=False`` for [n_score_types, 1] diagnostics without gradients.
        """
        h = self.heavy_coords(heavy_coords)
        e, g = self._score_pose_unchecked(
            h,
            int(seed),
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
