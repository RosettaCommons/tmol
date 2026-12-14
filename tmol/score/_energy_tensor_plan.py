"""Precompiled fixed-topology completion, OptH, and differentiable scoring plans."""

from __future__ import annotations

import copy
from functools import cache
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch

from tmol.io.details._tensor_leaf_atoms import _TensorLeafPlan, _move_tensor_state
from tmol.pack._prepared_opth import PreparedOptHTask
from tmol_core.pose.pose_stack import PoseStack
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
)
from tmol.utility import resolve_device
from tmol_core.pack.annealing import DEFAULT_ANNEAL_TRAJECTORIES
from tmol_core.scoring.tensor_leaf import (
    default_physical_heavy_indices_numpy,
    pose_atom_masks_numpy,
)
from tmol_core.scoring.tensor_store import (
    BaseEnergyTensorPlan,
    BaseBoundEnergyTensors,
    BaseScoringTensorParameters,
    OPTH_ZERO_TERMS as _OPTH_ZERO_TERMS,
    TENSOR_PLAN_SCHEMA as _PLAN_SCHEMA,
    TENSOR_SCORE_SCHEMA as _SCORE_SCHEMA,
    ScoreRecord,
    decode_tree as _decode_tree,
    decompress_record_bytes as _decompress_record_bytes,
    encode_tensor_record,
    is_zstd_tensor_record,
    parse_record_header,
    write_tensor_record,
)

_Scalar = int | float | bool | None
_DTYPE_NAMES = "bool uint8 int8 int16 int32 int64 float16 bfloat16 float32 float64"
_dtypes = {name: getattr(torch, name) for name in _DTYPE_NAMES.split()}
_PBT_BOND_ATTRS = (
    "n_atoms n_conn conn_atom n_all_bonds all_bonds atom_all_bond_ranges".split()
)
_HB_POSE_ATTRS = (
    "tile_n_donH tile_n_acc tile_donH_inds tile_acc_inds tile_donorH_type "
    "tile_acceptor_type tile_acceptor_hybridization is_hydrogen"
).split()
_HB_WATER_ATTRS = (
    "tile_n_donH tile_n_acc tile_donH_inds tile_donH_hvy_inds "
    "tile_which_donH_of_donH_hvy tile_acc_inds tile_acceptor_hybridization "
    "tile_acceptor_n_attached_H is_hydrogen"
).split()
_LK_TILE_ATTRS = (
    "tile_n_polar_atoms tile_n_occluder_atoms tile_pol_occ_inds tile_lk_ball_params"
).split()


def _torch_to_numpy(val: Any) -> np.ndarray | None:
    if isinstance(val, torch.Tensor):
        if val.requires_grad:
            raise ValueError("Unsupported or live-gradient tensor in record")
        kind = str(val.dtype).removeprefix("torch.")
        if kind not in _dtypes or kind == "bfloat16":
            raise ValueError("Unsupported or live-gradient tensor in record")
        return val.detach().cpu().contiguous().numpy()
    return None


def _encode_tensor_record(state: Any) -> bytes:
    return encode_tensor_record(state, to_numpy=_torch_to_numpy)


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


def _hbond_arguments(term: Any) -> tuple[Any, ...]:
    from tmol.score.hbond.potentials._compiled import _gen_hbond_base_indices

    pose, hb, base_inds = term.term_parameters[:3]
    pbt, bs = pose.packed_block_types, pose.inter_block_bondsep
    owner = term.term_score_poses.__self__
    tables = owner._param_tables(torch.float32)
    if base_inds is None:
        cp = term.common_parameters
        dummy = torch.zeros(
            (int(cp[1].shape[0]), 3), dtype=torch.float32, device=cp[0].device
        )
        with torch.no_grad():
            base_inds = _gen_hbond_base_indices(
                dummy,
                cp[0],
                *cp[3:8],
                pose.inter_residue_connections,
                *(getattr(pbt, a) for a in _PBT_BOND_ATTRS),
                hb.tile_n_donH,
                hb.tile_n_acc,
                hb.tile_donH_inds,
                hb.tile_acc_inds,
                hb.tile_acceptor_hybridization,
                hb.is_hydrogen,
            )[1]
    return (
        pose.inter_residue_connections,
        bs.near_blocks,
        bs.bondsep,
        *(getattr(pbt, a) for a in _PBT_BOND_ATTRS),
        pbt.bond_separation,
        *(getattr(hb, a) for a in _HB_POSE_ATTRS),
        *tables,
        getattr(pose, "_hbond_allow_split_pairs", False),
        base_inds.to(torch.int32).contiguous(),
    )


def _hbond_score_args(
    c: tuple[Any, ...], p: tuple[Any, ...], block_pairs: bool
) -> tuple[Any, ...]:
    from tmol.score.hbond.potentials._compiled import (
        _gather_hbond_bases,
        _gen_hbond_bases,
    )

    with torch.no_grad():
        if len(p) >= 23 and isinstance(p[22], torch.Tensor):
            idx = p[22]
            d = _gather_hbond_bases(c[0], idx)
        else:
            d, idx = _gen_hbond_bases(
                c[0], c[1], *c[3:8], p[0], *p[3:9], *p[10:14], *p[16:18]
            )
    return (*c, *p[:21], d, idx, block_pairs)


def _tensor_hbond(*args: Any):
    from tmol.score.hbond.potentials._compiled import _hbond_pose_scores

    c, p, (bp, nb) = args[:13], args[13:-2], args[-2:]
    return _hbond_pose_scores(*_hbond_score_args(c, p, bp), nb, p[21])


def _tensor_hbond_rotamers(*args: Any):
    from tmol.score.hbond.potentials._compiled import (
        _hbond_rotamer_scores,
        _hbond_rotamer_scores_shared,
    )

    c, p, (bp, disp) = args[:14], args[14:-2], args[-2:]
    prep = _hbond_score_args(c, p, bp)
    fn = _hbond_rotamer_scores_shared if disp.numel() else _hbond_rotamer_scores
    return fn(*prep, disp) if disp.numel() else fn(*prep)


def _iter_tensor_hbond_rotamers(*args: Any):
    from tmol.score._standard_terms import _PACK_HBOND_ROTAMER_CANDIDATE_WINDOW as win
    from tmol.score.hbond.potentials._compiled import (
        _hbond_rotamer_dispatch_page,
        _hbond_rotamer_scores_shared,
        _hbond_rotamer_spheres,
    )

    c, p, (bp, topo_only) = args[:14], args[14:-2], args[-2:]
    sph, blk = _hbond_rotamer_spheres(c[0], c[1], c[4], c[7], c[10], c[11], p[3])
    n_poses, n_blocks = c[4].shape
    n_cand = n_poses * n_blocks * (n_blocks + 1) // 2
    prep = None if topo_only else _hbond_score_args(c, p, bp)
    for begin in range(0, n_cand, win):
        idx = _hbond_rotamer_dispatch_page(
            c[4], blk, c[10], c[11], sph, c[12], 5.5, begin, min(begin + win, n_cand)
        )
        yield (None, idx) if topo_only else _hbond_rotamer_scores_shared(*prep, idx)


def _lk_ball_arguments(term: Any) -> tuple[Any, ...]:
    pose, hb, lk = term.term_parameters
    pbt, bs = pose.packed_block_types, pose.inter_block_bondsep
    owner = term.term_score_poses.__self__
    gp = owner.ljlk_param_resolver.global_params
    return (
        pose.inter_residue_connections,
        *(getattr(pbt, a) for a in _PBT_BOND_ATTRS),
        *(getattr(hb, a) for a in _HB_WATER_ATTRS),
        owner._lk_ball_water_gen_global_params,
        gp.lkb_water_tors_sp2,
        gp.lkb_water_tors_sp3,
        gp.lkb_water_tors_ring,
        bs.near_blocks,
        bs.bondsep,
        *(getattr(lk, a) for a in _LK_TILE_ATTRS),
        pbt.bond_separation,
        owner._lk_ball_global_params,
        owner._max_dis,
        getattr(pose, "_lk_ball_no_lockstep", False),
        getattr(pose, "_lk_ball_allow_split_backward", False),
    )


def _tensor_lk_ball(*args: Any):
    from tmol.score.lk_ball.potentials._compiled import (
        _gen_pose_waters,
        _lk_ball_pose_score,
    )

    c, p, (bp, nb) = args[:13], args[13:-2], args[-2:]
    w = _gen_pose_waters(*c[:12], p[29], c[12], *p[:20])
    return _lk_ball_pose_score(
        *c, p[0], *p[20:22], *p[1:4], *p[22:29], w, bp, nb, p[30]
    )


def _tensor_lk_ball_rotamers(*args: Any):
    from tmol.score.lk_ball.potentials._compiled import (
        _gen_pose_waters,
        _lk_ball_rotamer_score_shared,
    )

    c, p, (bp, disp) = args[:14], args[14:-2], args[-2:]
    w = _gen_pose_waters(*c, *p[:20])
    return _lk_ball_rotamer_score_shared(
        *c, p[0], *p[20:22], *p[1:4], *p[22:29], w, bp, disp
    )


@cache
def _term_specs() -> dict[str, tuple[Any, Any, Any]]:
    from tmol.score import _standard_terms
    from tmol.score.elec.potentials._compiled import (
        _elec_pose_scores,
        _elec_rotamer_scores_shared,
    )
    from tmol.score.ljlk.potentials._compiled import (
        _ljlk_pose_scores,
        _ljlk_rotamer_scores,
    )
    from tmol.score.na_torsion import _na_torsion_energy_term as na
    from tmol_core.scoring.channels import TERM_CLASSES
    from tmol.score._standard_terms import (
        _eval_ref_energy_for_pose,
        _eval_ref_energy_for_rotamers,
    )

    specs = {
        "HBond": (_tensor_hbond, _tensor_hbond_rotamers, _iter_tensor_hbond_rotamers),
        "LKBall": (_tensor_lk_ball, _tensor_lk_ball_rotamers, None),
        "Elec": (_elec_pose_scores, _elec_rotamer_scores_shared, None),
        "LJLK": (_ljlk_pose_scores, _ljlk_rotamer_scores, None),
        "NaTorsion": (
            na._eval_na_torsion_for_pose,
            na._eval_na_torsion_for_rotamers,
            None,
        ),
        "Ref": (_eval_ref_energy_for_pose, _eval_ref_energy_for_rotamers, None),
    }
    for cls_name in TERM_CLASSES.values():
        cls = getattr(_standard_terms, cls_name, None)
        if (ops := getattr(cls, "_exact_ops", None)) is not None:
            specs[cls.class_name()] = (
                ops.pose,
                ops.rotamer,
                ops.packing if ops.lockstep else None,
            )
    return specs


def _same_kernel(fn: Any, expected: Any) -> bool:
    # Accessing an adapter method produces a fresh bound method each time.
    return fn is expected or (
        isinstance(fn, MethodType)
        and isinstance(expected, MethodType)
        and fn.__self__ is expected.__self__
        and fn.__func__ is expected.__func__
    )


def _export_term_arguments(term: Any, *, rotamers: bool) -> tuple[Any, ...]:
    from tmol.score._standard_terms import HBondEnergyTerm, LKBallEnergyTerm

    pose_fn, rot_fn, _ = _term_specs()[term.classname]
    custom = {
        "HBond": (
            HBondEnergyTerm,
            HBondEnergyTerm.pose_score_hbond,
            HBondEnergyTerm.rotamer_score_hbond,
            _hbond_arguments,
        ),
        "LKBall": (
            LKBallEnergyTerm,
            LKBallEnergyTerm.pose_score_lk_ball,
            LKBallEnergyTerm.rotamer_score_lk_ball,
            _lk_ball_arguments,
        ),
    }
    if item := custom.get(term.classname):
        cls, p_want, r_want, arg_fn = item
        want = r_want if rotamers else p_want
        if (
            getattr(term.term_score_poses, "__func__", None) is not want
            or type(term.term_score_poses.__self__) is not cls
        ):
            raise ValueError(f"Unsupported custom score kernel: {term.classname}")
        args = arg_fn(term)
    else:
        if not _same_kernel(term.term_score_poses, rot_fn if rotamers else pose_fn):
            raise ValueError(f"Unsupported score kernel: {term.classname}")
        args = tuple(term.term_parameters)
    return args


class ScoringTensorParameters(BaseScoringTensorParameters):
    """Deduplicated global and block-type score tables loaded once per device."""

    def __init__(self, runtime_id: str | None = None) -> None:
        super().__init__(runtime_id)
        self._tables_f64: dict[str, torch.Tensor] = {}

    @property
    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for tm in (self._tables, self._tables_f64)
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
        target = torch.empty(0, device=resolve_device(device)).device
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
            if key not in self._tables_f64:
                self._tables_f64[key] = table.double()
            return self._tables_f64[key]
        return table

    def to(self, device: torch.device | str) -> ScoringTensorParameters:
        target = self._resolve_device(device)
        res = type(self)(self.runtime_id)
        res.device, res._sealed = target, self._sealed
        res._tables = {k: t.to(target) for k, t in self._tables.items()}
        res._tables_f64 = {k: t.to(target) for k, t in self._tables_f64.items()}
        return res

    @staticmethod
    def _write(target, payload):
        if target.suffix == ".pt" or target.name.endswith(".pt.tmp"):
            payload["tables"] = {
                k: t.detach().cpu() for k, t in payload["tables"].items()
            }
            return torch.save(payload, target)
        return write_tensor_record(target, payload, to_numpy=_torch_to_numpy)

    @staticmethod
    def _read(path, max_bytes):
        if not is_zstd_tensor_record(path):
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        parsed = _read_record_host(path, max_bytes=max_bytes)
        return _materialize_record(parsed, device=torch.device("cpu"))[0]


def _export_one_term(term, record):
    specs, rotamers = _term_specs(), record.rotamers
    if _score_module_has_custom_call(term) or term.classname not in specs:
        raise ValueError(f"Unsupported custom scoring term: {term.classname}")
    if type(term) is ZeroTermPoseScoringModule:
        return {"name": term.classname, "zero": True, "shape": term.shape}
    expected_cls = TermRotamerScoringModule if rotamers else TermWholePoseScoringModule
    if type(term) is not expected_cls:
        raise ValueError(f"Unsupported scoring module: {type(term).__name__}")
    args = _export_term_arguments(term, rotamers=rotamers)
    entry = record.term(
        term.classname,
        term.n_score_types,
        term.common_parameters,
        args,
        term.block_neighbor_cutoff,
    )
    if rotamers:
        it = term.packing_score_iterator
        if term.classname == "HBond":
            from tmol.score._standard_terms import HBondEnergyTerm

            if (
                getattr(it, "__func__", None)
                is not HBondEnergyTerm.iter_packing_rotamer_scores
            ):
                raise ValueError("Unsupported H-bond packing iterator")
        elif it is not None and not _same_kernel(it, specs[term.classname][2]):
            raise ValueError("Unsupported packing iterator")
        entry.update(
            accepts_shared_dispatch=term.accepts_shared_dispatch,
            dispatch_key=term.rotamer_dispatch_key,
            packing_iterator=it is not None,
        )
    else:
        entry["n_atoms"] = record.encode(
            term._neighbor_block_type_n_atoms, record.share_blocks
        )
        entry["score_only_in_no_grad"] = term.score_only_in_no_grad
    return entry


def _export_scorer(
    scorer: WholePoseScoringModule | RotamerScoringModule,
    coordinate_shape: tuple[int, ...],
    parameters: ScoringTensorParameters,
    *,
    share_block_types: bool = False,
) -> dict[str, Any]:
    rotamers = type(scorer) is RotamerScoringModule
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
    specs: dict[str, Any],
    decode: Any,
) -> Any:
    name = term["name"]
    if name not in specs:
        raise ValueError(f"Unsupported score kernel: {name}")
    pose_fn, rot_fn, iter_fn = specs[name]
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
        it = iter_fn if term["packing_iterator"] else None
        mod = TermRotamerScoringModule._from_tensors(
            name,
            common,
            args,
            rot_fn,
            term["cutoff"],
            term["accepts_shared_dispatch"],
            term["dispatch_key"],
            it,
        )
    else:
        if common[3].shape[0] != cshape[0]:
            raise ValueError("Incompatible common scoring layout")
        mod = TermWholePoseScoringModule._from_tensors(
            name,
            common,
            args,
            pose_fn,
            decode(term["n_atoms"]),
            term["cutoff"],
            term["score_only_in_no_grad"],
        )
        if dtype == torch.float64:
            mod._static_tail_for_coords(
                torch.empty(0, dtype=torch.float64, device=device)
            )
    mod.n_score_types = term["n_score_types"]
    return mod


def _bind_scorer(
    st: dict[str, Any], parameters: ScoringTensorParameters, dtype: torch.dtype
) -> tuple[WholePoseScoringModule | RotamerScoringModule, tuple[int, ...], int]:
    if (
        st.get("schema") != _SCORE_SCHEMA
        or st.get("runtime_id") != parameters.runtime_id
        or st.get("kind") != "plan"
        or dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Tensor scoring schema, runtime, or dtype differs")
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

    rotamers, specs, cshape = (
        st["rotamers"],
        _term_specs(),
        tuple(st["coordinate_shape"]),
    )
    mods = [
        _bind_one_term(
            t,
            rotamers=rotamers,
            cshape=cshape,
            device=device,
            dtype=dtype,
            specs=specs,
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


def _default_physical_heavy_indices(pose_stack: PoseStack) -> torch.Tensor:
    idx = default_physical_heavy_indices_numpy(pose_stack)
    return torch.from_numpy(idx).to(device=pose_stack.device, dtype=torch.long)


def _default_opth_score_function(
    pose_stack: PoseStack, base_score: ScoreFunction | None = None
) -> ScoreFunction:
    from tmol.database import ParameterDatabase
    from tmol.score import beta2016_score_function
    from tmol.score._score_types import ScoreType

    db = (
        base_score._param_db
        if base_score is not None
        else ParameterDatabase.get_default()
    )
    sfxn = beta2016_score_function(db, device=pose_stack.device)
    for name in _OPTH_ZERO_TERMS:
        if hasattr(ScoreType, name):
            sfxn.set_weight(getattr(ScoreType, name), 0.0)
    return sfxn


class EnergyTensorPlan(BaseEnergyTensorPlan):
    """Precompiled fixed-topology completion, ``OptH``, and whole-pose scoring plan."""

    _param_cls = ScoringTensorParameters

    @staticmethod
    @torch.no_grad()
    def _pose_from_file(path, device):
        from tmol.io._pose_stack_from_biotite import pose_stack_from_file

        return pose_stack_from_file(
            path, optimize_hydrogens=False, device=resolve_device(device)
        )

    @classmethod
    @torch.no_grad()
    def from_pose(
        cls,
        pose_stack: PoseStack,
        parameters: ScoringTensorParameters | None = None,
        source_heavy_to_packed: torch.Tensor | None = None,
        scorer: WholePoseScoringModule | None = None,
        orientation_score: ScoreFunction | None = None,
        *,
        optimize_hydrogens: bool = True,
    ) -> EnergyTensorPlan:
        """Export a singleton :class:`~tmol.PoseStack` into a compact tensor plan."""
        from tmol.database import ParameterDatabase
        from tmol.pack._tensor_opth import _TensorOptHPlan
        from tmol.score import beta2016_score_function

        inline = parameters is None
        active = ScoringTensorParameters() if parameters is None else parameters
        if source_heavy_to_packed is None:
            source_heavy_to_packed = _default_physical_heavy_indices(pose_stack)
        base_sfxn: ScoreFunction | None = None
        if scorer is None:
            db = orientation_score._param_db if orientation_score is not None else None
            base_sfxn = beta2016_score_function(db, device=pose_stack.device)
            # Export requires all terms in one module, including on Apple Silicon.
            scorer = base_sfxn.render_whole_pose_scoring_module(
                pose_stack, _allow_mps_offload=False
            )
        leaf = _TensorLeafPlan.from_pose(pose_stack, source_heavy_to_packed)
        packing = None
        if (
            optimize_hydrogens
            and (prepared := PreparedOptHTask(pose_stack, flip_NHQ=False)).enabled
        ):
            if orientation_score is None:
                orientation_score = _default_opth_score_function(pose_stack, base_sfxn)
            packing = _TensorOptHPlan.from_pose(
                pose_stack, orientation_score, active, prepared=prepared
            ).tensor_state()
        share_bt = (
            not inline
            and pose_stack.packed_block_types.chem_db
            is ParameterDatabase.get_default().chemical
        )
        real_np, is_h_np = pose_atom_masks_numpy(pose_stack)
        hydrogen_idx = torch.from_numpy(
            np.flatnonzero(is_h_np[real_np]).astype(np.int64)
        )
        scoring_st = _export_scorer(
            scorer, tuple(pose_stack.coords.shape), active, share_block_types=share_bt
        )
        state = {
            "schema": _PLAN_SCHEMA,
            "runtime_id": active.runtime_id,
            "scoring": scoring_st,
            "packing": packing,
            "leaf": vars(leaf),
            "hydrogen": hydrogen_idx,
            "inline_tables": dict(active._tables) if inline else None,
        }
        return cls(
            _move_tensor_state(state, torch.device("cpu")),
            _default_device=pose_stack.device,
        )

    def to(self, device: torch.device | str) -> EnergyTensorPlan:
        target = torch.empty(0, device=device).device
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
        max_cached_opth_entry_bytes: int = 32 * 2**20,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> BoundEnergyTensors:
        from tmol.pack._tensor_opth import _OptHConformerPlan, _TensorOptHPlan

        score_dtype = torch.float64 if dtype is None else dtype
        if score_dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        st, buf_b = self._state, self._decoded_bytes
        bound_params = self._parameters(parameters, device)
        if parameters is not bound_params:
            buf_b = None
        parameters = bound_params
        target = parameters.device
        if st["hydrogen"].device != target:
            buf_b = None
        leaf = _TensorLeafPlan(**_move_tensor_state(st["leaf"], target))
        scorer, cshape, f64_b = _bind_scorer(st["scoring"], parameters, score_dtype)
        if not isinstance(scorer, WholePoseScoringModule):
            raise ValueError("Whole-pose tensor scorer expected")
        pk, opth = st["packing"], None
        if pk is not None:
            opth = _TensorOptHPlan(
                _OptHConformerPlan.from_state(pk["conformers"], target),
                pk["scoring"],
                **_move_tensor_state(pk["topology"], target),
            ).bind(parameters, max_cached_entry_bytes=max_cached_opth_entry_bytes)
        return BoundEnergyTensors(
            leaf,
            opth,
            scorer,
            st["hydrogen"].to(target),
            coordinate_shape=(int(cshape[0]), int(cshape[1]), int(cshape[2])),
            score_dtype=score_dtype,
            _buffer_gpu_bytes=buf_b,
            _f64_gpu_bytes=f64_b,
        )


class _AttachHeavyGrad(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, heavy: torch.Tensor, energy: torch.Tensor, grad: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(grad)
        ctx.input_dtype = heavy.dtype
        return energy.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (grad,) = ctx.saved_tensors
        return (
            (grad * grad_out.to(grad.dtype).reshape(())).to(ctx.input_dtype),
            None,
            None,
        )


class BoundEnergyTensors(BaseBoundEnergyTensors):
    """Callable fixed-topology completion, ``OptH``, and differentiable scorer."""

    def __init__(
        self,
        leaf: _TensorLeafPlan,
        opth: Any,
        scorer: WholePoseScoringModule,
        hydrogen: torch.Tensor,
        *,
        coordinate_shape: tuple[int, int, int] = (1, 0, 3),
        score_dtype: torch.dtype = torch.float64,
        _buffer_gpu_bytes: int | None = None,
        _f64_gpu_bytes: int = 0,
    ) -> None:
        self._leaf = leaf
        self._opth = opth
        self.scorer = scorer
        self._hydrogen = hydrogen
        self._score_dtype = score_dtype
        self._buffer_gpu_bytes = _buffer_gpu_bytes
        self._f64_gpu_bytes = _f64_gpu_bytes
        self.source_heavy_to_packed = leaf.source
        self.coordinate_shape = coordinate_shape

    _float_dtypes = (torch.float32, torch.float64)

    def _owned_gpu_bytes(self) -> int:
        if self.source_heavy_to_packed.device.type != "cuda":
            return 0
        return (
            (self._buffer_gpu_bytes or 0)
            + self._f64_gpu_bytes
            + (self._opth._owned_static_gpu_bytes if self._opth is not None else 0)
        )

    def fork(self) -> BoundEnergyTensors:
        res = copy.copy(self)
        res.scorer = WholePoseScoringModule(
            self.scorer.weights.flatten(), self.scorer.term_modules
        )
        return res

    @torch.no_grad()
    def complete(self, heavy_coords: torch.Tensor) -> torch.Tensor:
        return self._leaf(self.heavy_coords(heavy_coords).to(torch.float32))

    @torch.no_grad()
    def optimize_hydrogens(self, coords: torch.Tensor, seed: int = 0) -> torch.Tensor:
        if (
            tuple(coords.shape) != self.coordinate_shape
            or coords.device != self.source_heavy_to_packed.device
            or coords.dtype != torch.float32
        ):
            raise ValueError("OptH coordinates differ from the prepared layout")
        if self._opth is None:
            if not bool(torch.isfinite(coords).all()):
                raise ValueError("OptH coordinates differ from the prepared layout")
            return coords.clone()
        res = coords.clone()
        self._apply_opth(res, seed)
        if not bool(torch.isfinite(coords).all() & torch.isfinite(res).all()):
            raise ValueError("Nonfinite coordinates in tensor OptH")
        return res

    def _apply_opth(self, coords, seed):
        packed = self._opth(
            coords, seed=seed, n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
        )
        coords[0, self._hydrogen] = packed[0, self._hydrogen]

    def _eval_whole_pose(
        self,
        live: torch.Tensor,
        *,
        needs_grad: bool,
        sum_terms: bool,
        apply_weights: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if sum_terms and apply_weights:
            plan = self.scorer._get_whole_pose_plan(live)
            if plan is not None and not plan._extra_terms:
                with torch.no_grad():
                    if needs_grad:
                        vg = plan.value_and_grad(
                            live, self.scorer.weights, copy_grad=False
                        )
                        assert vg is not None
                        e, g_full = vg
                        return (
                            e.detach(),
                            g_full[0]
                            .index_select(0, self.source_heavy_to_packed)
                            .detach(),
                        )
                    return plan(live, self.scorer.weights).detach(), None
        if needs_grad and sum_terms:
            with torch.enable_grad():
                leaf_in = live.requires_grad_(True)
                e = self.scorer(leaf_in, sum_terms=True, apply_weights=apply_weights)
                (g,) = torch.autograd.grad(e.sum(), leaf_in)
            return (
                e.detach(),
                g[0].index_select(0, self.source_heavy_to_packed).detach(),
            )
        return (
            self.scorer(live, sum_terms=sum_terms, apply_weights=apply_weights),
            None,
        )

    def _score_pose_unchecked(
        self,
        heavy: torch.Tensor,
        seed: int,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
        completed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        needs_grad = torch.is_grad_enabled() and heavy.requires_grad
        with torch.no_grad():
            if completed is None:
                completed = self._leaf(heavy.detach().float(), _check_finite=False)
                if self._opth is not None:
                    self._apply_opth(completed, seed)
            live = completed.to(self._score_dtype)
            live[0, self.source_heavy_to_packed] = heavy.detach().to(self._score_dtype)
        return self._eval_whole_pose(
            live,
            needs_grad=needs_grad,
            sum_terms=sum_terms,
            apply_weights=apply_weights,
        )

    def score(
        self,
        heavy_coords: torch.Tensor,
        seed: int = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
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
        return _AttachHeavyGrad.apply(h, e, g) if g is not None else e

    __call__ = score
