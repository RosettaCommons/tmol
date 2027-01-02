from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
from dataclasses import dataclass  # noqa: F401
from functools import cache, partial
import itertools
import os
import sys
import threading
from typing import Self, Sequence
import weakref

import numpy
import torch
from torch.nn.modules import module as nn_module

from tmol._load_ext import _load_bridge
from tmol.database import ParameterDatabase
from tmol.score import _mps_offload as _mps
from tmol.score._energy_term import EnergyTerm
from tmol.score._mps_offload import (
    OffloadedRotamerScoringModule,
    OffloadedWholePoseScoringModule,
    OffloadPlan,
    mps_offload_enabled,
)
from tmol.score._score_types import ScoreType
from tmol.score.common import _scoring_module as _sm
from tmol.score.common._cuda_graph import (
    capture_scoring_graphs,
    in_capture_guard,
    replay_scoring_graph,
)
from tmol.score.common._scoring_module import (
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol.utility._device import _check_same_device
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.streaming import (
    PACK_FUSED_ROTAMER_SCORE_WINDOW as _PACK_FUSED_ROTAMER_SCORE_WINDOW,
    PACK_ROTAMER_BLOCK_PAIR_WINDOW as _PACK_ROTAMER_BLOCK_PAIR_WINDOW,
    packing_windows,
)
from tmol_core.pose.constraints import ConstraintSet
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring import score_function as _csf
from tmol_core.scoring.channels import (
    FUSED_PAIR_TERMS,
    NATIVE_SCORES,
    TERM_CHANNELS,
    TERM_KEY_BY_NAME,
)
from tmol_core.scoring.elec import charge_override_settings
from tmol_core.scoring.plan import FUSED_PAIR_NAMES, ljlk_elec_payload
from tmol_core.scoring.score_function import (
    ScoreTermLifecycle,
    normalized_movable_blocks,
)

_commit_mps, _has_ad = _mps._commit_mps, _sm._has_forward_ad_or_functorch
_params_changed = _sm._parameters_changed
_FDT = (torch.float32, torch.float64)
_TermMod, _ZeroMod = TermWholePoseScoringModule, ZeroTermPoseScoringModule
_STOCK_POSE_MODULES = (_TermMod, _ZeroMod)
_PAIR_WIDTHS = tuple(len(TERM_CHANNELS[k]) for k in FUSED_PAIR_TERMS)
_WHOLE_POSE_CACHE_MAXSIZE = 16
_CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES = 16 << 20
_CPU_ROTAMER_SORTED_LAYOUT_MIN_NNZ = 4096
_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS = 8192
_CUDA_PAR_GRAD = 100 << 10

_CPU_SCORE_TERM_EXECUTORS: dict[tuple[int, int | None], ThreadPoolExecutor] = {}
_CPU_SCORE_TERM_EXECUTOR_LOCK = threading.Lock()
_BOUND_WORKER_STARTS = itertools.count()
_CAP_CPU_SCORE_WORKER_THREADS = sys.platform != "darwin"
_UNSHARDED_PAIR_TERMS = frozenset(
    ("HBond", "LKBall") if sys.platform == "darwin" else ()
)
_MISSING_PARAM_DB_HINT = (
    " (if this pose contains prepared ligands or custom residue types, construct "
    "the score function with param_db=context.parameter_database)"
)
_MOD_HOOKS = (
    "_forward_pre_hooks _forward_hooks _backward_pre_hooks _backward_hooks "
    "_forward_hooks_with_kwargs _forward_hooks_always_called "
    "_forward_pre_hooks_with_kwargs _state_dict_hooks _state_dict_pre_hooks "
    "_load_state_dict_pre_hooks _load_state_dict_post_hooks"
).split()
_CALL_HOOKS = _MOD_HOOKS[:4]
_GLOBAL_CALL_HOOKS = tuple(f"_global{h}" for h in _CALL_HOOKS)
_CS_ATTRS = (
    "constraint_function_inds constraint_atoms constraint_params "
    "constraint_num_unique_blocks constraint_unique_blocks"
).split()
_TOPO_ATTRS = ("block_type_ind", "block_coord_offset", "inter_residue_connections")
_SHARED_PARAM_DB_TERMS = frozenset(("BackboneTorsion", "CartBonded", "Dunbrack"))
_EXPORT_STATE = threading.local()
_CUDA_RESET_STATE = {
    "_cuda_term_streams": None,
    "_deferred_cuda_graph_mode": None,
    "_use_plan_cuda_graph": False,
    "_cuda_forward_graph_uses_fused_execution": False,
    "_cuda_forward_graph_uses_weighted_fusion": False,
}


def _ver(t: torch.Tensor) -> int | None:
    return None if t.is_inference() else t._version


def _as_param(t: torch.Tensor) -> torch.nn.Parameter:
    return torch.Tensor._make_subclass(torch.nn.Parameter, t, False)


def _copy_opts(opts) -> dict:
    return copy.deepcopy(opts) if opts else {}


def _is_grad(t: torch.Tensor) -> bool:
    return torch.is_grad_enabled() and t.requires_grad


def _is_inf(*ts: torch.Tensor | None) -> bool:
    return torch.is_inference_mode_enabled() or any(
        t is not None and t.is_inference() for t in ts
    )


def _is_cuda_capturing(dev: torch.device) -> bool:
    if dev.index == torch.cuda.current_device():
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(dev):
        return torch.cuda.is_current_stream_capturing()


def _use_weighted_fused_score(
    coords: torch.Tensor,
    *,
    force_for_cuda_graph: bool = False,
    needs_gradient: bool | None = None,
) -> bool:
    """Select weighted native reduction without latency or stability regressions."""
    if force_for_cuda_graph:
        return True
    dt = coords.device.type
    if dt == "mps":
        return False
    ng = _is_grad(coords) if needs_gradient is None else needs_gradient
    if dt == "cpu":
        return not ng or sys.platform != "darwin"
    lim = 15_000 if coords.shape[0] == 1 else 2_000
    return (ng and coords.numel() >= (64 << 10)) or coords.shape[-2] >= lim


def _rotamer_dispatch_cutoff_compatible(dev: str, prod: float, cons: float) -> bool:
    return prod == cons or (dev in ("cuda", "mps") and prod > cons)


@cache
def _openmp_runtime() -> ctypes.CDLL | None:
    try:
        with open("/proc/self/maps") as maps:
            paths = {line.split()[-1] for line in maps if ".so" in line}
    except OSError:
        if sys.platform != "darwin":
            return None
        lc = ctypes.CDLL(None)
        lc._dyld_image_count.restype = ctypes.c_uint32
        gn = lc._dyld_get_image_name
        gn.argtypes, gn.restype = [ctypes.c_uint32], ctypes.c_char_p
        paths = {os.fsdecode(gn(i)) for i in range(lc._dyld_image_count())}
    for path in sorted(paths):
        if os.path.basename(path).startswith(("libgomp", "libiomp", "libomp")):
            return ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
    return None


@cache
def _openmp_place_cpus() -> frozenset[int]:
    rt = _openmp_runtime()
    if rt is None or not hasattr(rt, "omp_get_num_places"):
        return frozenset()
    cpus = set()
    for p in range(rt.omp_get_num_places()):
        ids = (ctypes.c_int * rt.omp_get_place_num_procs(p))()
        rt.omp_get_place_proc_ids(p, ids)
        cpus.update(ids)
    return frozenset(cpus)


def _init_cpu_score_worker(n_threads: int | None) -> None:
    if cpus := _openmp_place_cpus():
        if hasattr(os, "sched_setaffinity"):
            ordered = sorted(cpus)
            slot = ordered[-1 - next(_BOUND_WORKER_STARTS) % len(ordered)]
            os.sched_setaffinity(0, {slot})
            os.sched_setaffinity(0, cpus)
        n_threads = 1
    if n_threads is not None:
        torch.get_num_threads()
        if (rt := _openmp_runtime()) is not None:
            rt.omp_set_num_threads(n_threads)


def _cpu_score_term_executor(
    n_workers: int, share_threads: bool = True
) -> ThreadPoolExecutor:
    cap = share_threads and _CAP_CPU_SCORE_WORKER_THREADS
    n_thr = max(1, torch.get_num_threads() // n_workers) if cap else None
    key = (n_workers, n_thr)
    with _CPU_SCORE_TERM_EXECUTOR_LOCK:
        if (ex := _CPU_SCORE_TERM_EXECUTORS.get(key)) is None:
            ex = _CPU_SCORE_TERM_EXECUTORS[key] = ThreadPoolExecutor(
                n_workers, "tmol-score", _init_cpu_score_worker, (n_thr,)
            )
        return ex


def _cpu_score_term_worker_count(n_terms: int, device: torch.device) -> int:
    return min(4, torch.get_num_threads(), n_terms) if device.type == "cpu" else 0


def _reset_executors_after_fork() -> None:
    global _CPU_SCORE_TERM_EXECUTORS, _CPU_SCORE_TERM_EXECUTOR_LOCK
    _CPU_SCORE_TERM_EXECUTORS, _CPU_SCORE_TERM_EXECUTOR_LOCK = {}, threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_executors_after_fork)


def _score_call_in_thread(call, coords, ctx, *extra):
    g, inf, ac, dt, ce = ctx
    with (
        torch.inference_mode(inf),
        torch.set_grad_enabled(g),
        torch.autocast("cpu", enabled=ac, dtype=dt, cache_enabled=ce),
    ):
        return call(coords, *extra)


def _cpu_ac():
    return (
        torch.is_autocast_enabled("cpu"),
        torch.get_autocast_dtype("cpu"),
        torch.is_autocast_cache_enabled(),
    )


def _run_cpu(ex, calls, coords, nbrs=None, ctx=None, ws=None):
    if ctx is None:
        ctx = (torch.is_grad_enabled(), torch.is_inference_mode_enabled(), *_cpu_ac())
    futs = []
    for i, c in enumerate(calls):
        ea = (nbrs,) if nbrs is not None and _has_cutoff(c) else ()
        if ws is not None and ws[i] is not None:
            ea = (*ea, ws[i])
        futs.append(ex.submit(_score_call_in_thread, c, coords, ctx, *ea))
    return (f.result() for f in futs)


def _eval_cpu_parallel(workers, calls, coords, ng, nbrs=None):
    ex = _cpu_score_term_executor(workers)
    if ng:
        return _ParallelScoreTerms.apply(coords, nbrs, ex, calls, _cpu_ac())
    return torch.cat(tuple(_run_cpu(ex, calls, coords, nbrs)), dim=0)


def _score_grad_in_thread(scores, edge, gs, cg):
    if not scores.requires_grad:
        return None
    with torch.set_grad_enabled(cg):
        return torch.autograd.grad(scores, edge, gs, True, cg, allow_unused=True)[0]


class _ParallelScoreTerms(torch.autograd.Function):
    """Run CPU term forwards concurrently with deterministic accumulation."""

    @staticmethod
    def forward(ctx, coords, nbrs, ex, mods, ac_ctx):
        scores = tuple(_run_cpu(ex, mods, coords, nbrs, (True, False, *ac_ctx)))
        ctx.term_edge = torch.autograd.graph.get_gradient_edge(coords)
        ctx.term_scores, ctx.ex = scores, ex
        ctx.term_sizes = tuple(s.shape[0] for s in scores)
        ctx.par_bwd = coords.numel() >= _CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS
        return torch.cat(scores, dim=0).detach()

    @staticmethod
    def backward(ctx, gs: torch.Tensor):
        cg, jobs, off = torch.is_grad_enabled(), [], sum(ctx.term_sizes)
        for ts, sz in zip(reversed(ctx.term_scores), reversed(ctx.term_sizes)):
            off -= sz
            jobs.append((ts, ctx.term_edge, gs[off : off + sz], cg))
        if ctx.par_bwd:
            futs = [ctx.ex.submit(_score_grad_in_thread, *j) for j in jobs]
            grads = [f.result() for f in futs]
        else:
            grads = [_score_grad_in_thread(*j) for j in jobs]
        gc, rt = None, _openmp_runtime()
        n_thr = torch.get_num_threads() if rt is not None else 0
        if rt is not None:
            rt.omp_set_num_threads(1)
        try:
            for g in grads:
                if g is not None:
                    gc = g if gc is None else gc + g
        finally:
            if rt is not None:
                rt.omp_set_num_threads(n_thr)
        return gc, None, None, None, None


def _sparse_coo(idx, vals, sz, c):
    kw = {"device": vals.device, "is_coalesced": c, "check_invariants": False}
    return torch.sparse_coo_tensor(idx, vals, sz, **kw)


def _try_coalesce_cpu_rotamer_layouts(indices, values, n_poses: int, n_rots: int):
    if len(indices) < 2:
        return None
    hi = max(range(len(indices)), key=lambda i: indices[i].shape[1])
    if indices[hi].shape[1] < _CPU_ROTAMER_SORTED_LAYOUT_MIN_NNZ:
        return None
    keys = [(a[0].to(torch.int64) * n_rots + a[1]) * n_rots + a[2] for a in indices]
    skeys, order = torch.sort(keys[hi])
    if skeys.numel() > 1 and bool(torch.any(skeys[1:] == skeys[:-1])):
        return None
    comb = values[hi][order].clone()
    for i, lk in enumerate(keys):
        if i != hi and lk.numel() != 0:
            pos = torch.searchsorted(skeys, lk)
            if bool(torch.any(pos == skeys.numel())) or not torch.equal(skeys[pos], lk):
                return None
            comb.index_add_(0, pos, values[i])
    return _sparse_coo(indices[hi][:, order], comb, (n_poses, n_rots, n_rots), True)


def _reduce_scores(mod, scores, sum_terms, apply_weights):
    if apply_weights:
        scores = scores.mul_(mod.weights)
    return torch.sum(scores, dim=0) if sum_terms else scores


def _weighted_score_sum(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.matmul(w.to(dtype=s.dtype, device=s.device), s)


def _reduce_wf(lanes: torch.Tensor, w: torch.Tensor, r: tuple[int, int]):
    op = _load_bridge().weighted_fused_score_sum
    return op(lanes, w.to(dtype=lanes.dtype), r[0], r[1] - r[0])[0]


def _has_cutoff(term) -> bool:
    return getattr(term, "block_neighbor_cutoff", None) is not None


def _score_module_has_custom_call(mod) -> bool:
    d = mod.__dict__
    return bool(
        mod._compiled_call_impl is not None
        or "_custom_score_term" in d
        or "forward" in d
        or any(getattr(mod, h) for h in _CALL_HOOKS)
    )


def _global_score_hooks() -> bool:
    return any(getattr(nn_module, h) for h in _GLOBAL_CALL_HOOKS)


def _call_term(term, coords, nbrs=None, fw=None, *, flat=None):
    if fw is not None:
        return term.forward(coords, nbrs, fw, flat_coords=flat)
    if (
        flat is not None
        and type(term) in (_TermMod, _FusedLJLKAndElecWholePoseModule)
        and not _score_module_has_custom_call(term)
    ):
        return term.forward(coords, nbrs, flat_coords=flat)
    return (
        term(coords, nbrs) if nbrs is not None and _has_cutoff(term) else term(coords)
    )


def _constraint_snapshot(cs):
    return cs, (p := cs.constraint_params), _ver(p)


def _constraint_snapshots_changed(snapshots, *, check_ad=False):
    return any(
        (live := cs.constraint_params) is not orig
        or ver is None
        or live._version != ver
        or live.requires_grad
        or (check_ad and _has_ad(live))
        for cs, orig, ver in snapshots
    )


def _constraint_snaps(mods):
    seen = {
        id(p): p
        for m in mods
        for p in (
            *getattr(m, "term_parameters", ()),
            *getattr(m, "_static_tail_f32", ()),
        )
        if isinstance(p, ConstraintSet)
        and isinstance(p.constraint_params, torch.Tensor)
    }
    return tuple(_constraint_snapshot(p) for p in seen.values())


class _RenderedTerms:
    """Own score weights, coordinate contract, neighbor sharing, and param tracking."""

    _expected_coord_shape: torch.Size | None = None

    @_sm._reusable_setup
    def _init_weights(self, weights):
        self._weights = torch.nn.Parameter(
            weights.detach().clone(), requires_grad=False
        )

    def _init_terms(self, weights, term_modules, movable_blocks=None, shared=False):
        self._init_weights(weights)
        self.term_modules, exp = tuple(term_modules), None
        for m in self.term_modules:
            cp = getattr(m, "common_parameters", None)
            if cp is not None and len(cp) >= 4:
                np_, tot = int(cp[3].shape[0]), int(cp[1].shape[0])
                if np_ == 0 or tot % np_ == 0:
                    exp = torch.Size((0, 0, 3) if np_ == 0 else (np_, tot // np_, 3))
                    break
        self._expected_coord_shape = exp
        self._score_parameters = _sm._parameter_versions(
            p.constraint_params if isinstance(p, ConstraintSet) else p
            for t in self.term_modules
            for p in (*t.parameters(), *getattr(t, "_static_tail_f32", ()))
        )
        self._constraint_param_snapshots = _constraint_snaps(self.term_modules)
        if shared:
            self.movable_blocks = movable_blocks
            idx = tuple(i for i, t in enumerate(self.term_modules) if _has_cutoff(t))
            self._shared_neighbor_term_indices = idx
            self._shared_neighbor_cutoff = max(
                (self.term_modules[i].block_neighbor_cutoff for i in idx), default=None
            )

    def _shares_block_neighbors(self) -> bool:
        n = len(self._shared_neighbor_term_indices)
        return n >= 2 or (self.movable_blocks is not None and n > 0)

    def _shared_neighbor_fn(self):
        if not self._shares_block_neighbors():
            return None
        m = self.term_modules[self._shared_neighbor_term_indices[0]]
        return partial(
            m.build_compact_block_neighbors,
            reach=self._shared_neighbor_cutoff,
            movable_blocks=self.movable_blocks,
        )

    def _build_shared_block_neighbors(self, coords: torch.Tensor):
        if not self._shares_block_neighbors():
            return None
        m = self.term_modules[self._shared_neighbor_term_indices[0]]
        return m.build_compact_block_neighbors(
            coords, self._shared_neighbor_cutoff, movable_blocks=self.movable_blocks
        )

    def _validate_coords(self, coords: torch.Tensor) -> None:
        exp, dev = self._expected_coord_shape, self._weights.device
        if not isinstance(coords, torch.Tensor):
            raise TypeError(
                f"expected torch.Tensor coordinates, got {type(coords).__name__}"
            )
        if coords.dtype not in _FDT:
            s = f" with shape {tuple(exp)}" if exp is not None else ""
            raise ValueError(
                f"expected floating coordinates{s} and dtype float32 or float64, "
                f"got tensor with dtype {coords.dtype}"
            )
        if exp is not None and coords.shape != exp:
            raise ValueError(
                f"expected floating coordinates with shape {tuple(exp)}, "
                f"got shape {tuple(coords.shape)}"
            )
        if coords.device != dev:
            raise ValueError(
                f"expected coordinates on device {dev}, got device {coords.device}"
            )

    @property
    def weights(self):
        return self._weights

    @weights.setter
    def weights(self, value):
        # Plans and Metal transfers check the version; inference tensors lack one.
        if value.is_inference():
            with torch.inference_mode(False):
                value = value.clone()
        self._weights = value

    def _tracked_params(self):
        return (
            *self._score_parameters,
            *(cs.constraint_params for cs, _, _ in self._constraint_param_snapshots),
        )

    def _has_custom_calls(self):
        return _global_score_hooks() or any(
            _score_module_has_custom_call(m) for m in self.term_modules
        )

    def _requires_eager_terms(self):
        return self._has_custom_calls() or _params_changed(self._score_parameters)

    def _is_diff(self, coords, check_w=False) -> bool:
        return torch.is_grad_enabled() and (
            coords.requires_grad
            or (check_w and self.weights.requires_grad)
            or self._has_trainable_term_parameters
        )

    @property
    def _has_trainable_term_parameters(self):
        return any(p.requires_grad for p in self._tracked_params())

    def _constraint_params_changed(self) -> bool:
        return _constraint_snapshots_changed(self._constraint_param_snapshots)

    def _has_forward_ad_or_functorch_state(
        self, coords: torch.Tensor | None = None, *, frozen_offset=None
    ) -> bool:
        ts = (coords, frozen_offset, self.weights, *self._tracked_params())
        return any(t is not None and _has_ad(t) for t in ts)


def _uses_registered_op(mod, key, *, rotamers=False) -> bool:
    ops = EnergyTerm._registered_term_class(key)._prepared_kernels()
    return getattr(mod, "term_score_poses", None) == (
        ops.rotamer if rotamers else ops.pose
    )


def _is_ljlk_elec_pair(first, second, *, rotamers=False) -> bool:
    return all(
        getattr(m, "classname", None) == name
        and _has_cutoff(m)
        and _uses_registered_op(m, key, rotamers=rotamers)
        for m, key, name in zip((first, second), FUSED_PAIR_TERMS, FUSED_PAIR_NAMES)
    ) and not any(p.requires_grad for t in (first, second) for p in t.parameters())


class _RenderedTopology:
    """Track original index tensors without retaining the pose or coordinates."""

    def __init__(self, pose, *, distances=()):
        self.palette = weakref.ref(pose.packed_block_types)
        self.shape, self.device = pose.coords.shape, pose.coords.device
        ver_fn, self.indices = pose._backend().array_version, {}
        for n in (*_TOPO_ATTRS, *distances):
            idx = getattr(pose, n)
            v = ver_fn(idx)
            cpu = (
                v is not None
                and isinstance(idx, torch.Tensor)
                and idx.device.type == "cpu"
            )
            self.indices[n] = (idx, v, idx.detach().clone() if cpu else None)

    def matches(self, pose) -> bool:
        if (
            self.palette() is not pose.packed_block_types
            or self.shape != pose.coords.shape
            or self.device != pose.coords.device
        ):
            return False
        for n, (old, ver, snap) in self.indices.items():
            if ver is None or old._version != ver:
                return False
            new, ref = getattr(pose, n), (old if snap is None else snap)
            if (snap is not None or old is not new) and (
                not isinstance(new, torch.Tensor)
                or new.device != ref.device
                or new.dtype != ref.dtype
                or not torch.equal(ref, new)
            ):
                return False
        return True


class _ConstraintSnapshot:
    """Validate an immutable ConstraintSet, its callback registry, and tensors."""

    __slots__ = ("constraint_set", "functions", "tensors", "valid")

    def __init__(self, cs: ConstraintSet):
        self.constraint_set, self.functions = cs, tuple(cs.constraint_functions)
        ts = [getattr(cs, n) for n in _CS_ATTRS]
        ok = all(
            isinstance(t, torch.Tensor)
            and not (t.is_inference() or t.requires_grad or _has_ad(t))
            for t in ts
        )
        self.valid = ok
        self.tensors = (
            tuple((t, t._version, t.detach().clone()) for t in ts) if ok else ()
        )

    def matches(self, cs: ConstraintSet | None) -> bool:
        if not self.valid or cs is not self.constraint_set:
            return False
        cur = tuple(cs.constraint_functions)
        return (
            len(cur) == len(self.functions)
            and all(a is b for a, b in zip(cur, self.functions))
            and all(
                getattr(cs, n) is t
                and not t.requires_grad
                and t._version == v
                and not _has_ad(t)
                and torch.equal(t.detach(), s)
                for n, (t, v, s) in zip(_CS_ATTRS, self.tensors)
            )
        )


def _real_block_atom_indices(p: PoseStack) -> torch.Tensor:
    max_ba, dev, i64 = int(p.packed_block_types.max_n_atoms), p.device, torch.int64
    if max_ba == 0:
        return torch.empty((0,), dtype=i64, device=dev)
    np_, max_pa = p.coords.shape[:2]
    n_at = torch.where(p.block_type_ind.to(dev) >= 0, p.n_ats_per_block.to(dev, i64), 0)
    loc = torch.arange(max_ba, device=dev, dtype=i64)
    pbase = torch.arange(np_, device=dev, dtype=i64)[:, None] * max_pa
    offs = (p.block_coord_offset.to(dev, i64) + pbase)[..., None].add(loc)
    return offs[loc < n_at[..., None]]


def _sel_coords(coords: torch.Tensor, idx: torch.Tensor | None):
    if idx is None or idx.numel() == 0:
        return None
    return coords.detach().reshape(-1, 3).index_select(0, idx)


def _ov_snap(terms) -> tuple:
    return tuple(
        (type(t), t.value_source()) for t in terms if hasattr(t, "value_source")
    )


def _is_stock_pose_mod(mod) -> bool:
    return not mod._has_trainable_term_parameters and all(
        type(m) in _STOCK_POSE_MODULES for m in mod.term_modules
    )


class _CachedWholePose:
    """Topology-validated cached template for repeated whole-pose rendering."""

    __slots__ = (
        "topology template override_snapshot live_term_versions charge_overrides "
        "constraint_snapshot full_template term_offsets coord_indices cached_coords"
    ).split()

    def __init__(self, topo, tpl, ov, live, ch_ov, cs=None, full=None, idx=None):
        self.topology, self.template, self.override_snapshot = topo, tpl, ov
        self.live_term_versions, self.charge_overrides = live, ch_ov
        self.constraint_snapshot, self.full_template, self.coord_indices = cs, full, idx
        self.term_offsets = self.cached_coords = None

    def matches(self, ps, terms, cs, ch_ov) -> bool:
        s = self.constraint_snapshot
        return (
            (cs is None if s is None else s.matches(cs))
            and self.topology.matches(ps)
            and not _params_changed(self.template._score_parameters)
            and not _params_changed(self.live_term_versions)
            and self.override_snapshot == _ov_snap(terms)
            and self.charge_overrides == ch_ov
        )

    def _store_offset(self, off: torch.Tensor, sel: torch.Tensor | None) -> None:
        ok = bool(torch.isfinite(off).all())
        self.term_offsets = off.detach().clone() if ok else None
        self.cached_coords = None if not ok or sel is None else sel.clone()

    def materialize(self, weights: torch.Tensor, coords: torch.Tensor, isolate=True):
        c = _clone_whole_pose_module(self.template, weights, isolate)
        if self.full_template is None:
            return c
        sel, cc = _sel_coords(coords, self.coord_indices), self.cached_coords
        if self.term_offsets is not None and (
            sel is None or (cc is not None and torch.equal(sel, cc))
        ):
            return FrozenContextScoringModule(c, self.term_offsets.clone())
        with torch.no_grad():
            det = coords.detach()
            off = self.full_template.unweighted_scores(det) - c.unweighted_scores(det)
        self._store_offset(off, sel)
        return FrozenContextScoringModule(c, off.clone())


def _clone_shell(src: torch.nn.Module) -> tuple[torch.nn.Module, dict]:
    dst, d = object.__new__(type(src)), src.__dict__.copy()
    for k in ("_parameters", "_buffers", "_non_persistent_buffers_set", "_modules"):
        d[k] = d[k].copy()
    for k in _MOD_HOOKS:
        d[k] = OrderedDict()
    object.__setattr__(dst, "__dict__", d)
    return dst, d


def _clone_term_module(src, movable_blocks=None, isolate=True, in_inf=False):
    dst, d = _clone_shell(src)
    if type(src) is not _TermMod:
        return dst
    if (plan := src.__dict__.get("_clone_plan")) is None:
        slot, tp = getattr(src, "_movable_blocks_slot", None), src.term_parameters
        fi = tuple(
            i
            for i, p in enumerate(tp)
            if i != slot and isinstance(p, torch.nn.Parameter) and p.is_floating_point()
        )
        ci = tuple(
            i for i, p in enumerate(tp) if i != slot and isinstance(p, ConstraintSet)
        )
        cd = src.classname not in _SHARED_PARAM_DB_TERMS
        hi = any(tp[i].is_inference() for i in fi)
        plan = src.__dict__["_clone_plan"] = (slot, cd, fi, ci, hi)
    slot, clone_data, fi, ci, has_inf = plan
    do_clone, inf = clone_data and isolate, in_inf or has_inf
    params, vers = list(src.term_parameters), {}
    if slot is not None:
        mb = params[slot].data.clone() if movable_blocks is None else movable_blocks
        params[slot] = _as_param(mb)
    for i in fi:
        p = params[i]
        params[i] = w = _as_param(p.clone() if do_clone else p)
        vers[w] = 0 if do_clone and not inf else (_ver(w) if inf else p._version)
    for i in ci:
        cp = params[i].constraint_params
        if isinstance(cp, torch.Tensor) and cp.is_floating_point():
            vers[cp] = _ver(cp)
    # Write directly into dst.__dict__ to bypass nn.Module.__setattr__ overhead.
    d.update(
        term_parameters=params,
        _static_tail_f32=(*src.common_parameters, *params, False),
        _static_tail_f64=None,
        _parameter_versions=vers,
    )
    return dst


def _clone_whole_pose_module(tpl, weights: torch.Tensor, isolate=True):
    in_inf, mb = torch.is_inference_mode_enabled(), tpl.movable_blocks
    mask = None if mb is None else mb.detach().to(torch.int32).clone()
    cmap, cterms, sparams = {}, [], {}
    for term in tpl.term_modules:
        cmap[id(term)] = c = _clone_term_module(term, mask, isolate, in_inf)
        cterms.append(c)
        if vers := c.__dict__.get("_parameter_versions"):
            sparams.update(vers)
    cexec = []
    for mod in tpl._execution_modules:
        if type(mod) is _FusedLJLKAndElecWholePoseModule:
            c, _ = _clone_shell(mod)
            c._modules["ljlk_module"] = cmap[id(mod.ljlk_module)]
            c._modules["elec_module"] = cmap[id(mod.elec_module)]
            cexec.append(c)
        else:
            cexec.append(cmap[id(mod)])
    dst, d = object.__new__(type(tpl)), tpl.__dict__.copy()
    csn = _constraint_snaps(cterms) if tpl._constraint_param_snapshots else ()
    d.update(
        _CUDA_RESET_STATE,
        _weights=_as_param(weights.unsqueeze(1).detach().clone()),
        term_modules=tuple(cterms),
        _execution_modules=tuple(cexec),
        _score_parameters=sparams,
        _constraint_param_snapshots=csn,
        movable_blocks=mask,
        _whole_pose_plan=None,
        _whole_pose_plan_checked=False,
        _cuda_graphs={},
    )
    object.__setattr__(dst, "__dict__", d)
    return dst


class _RenderCacheState:
    __slots__ = ("cache", "pbt", "versions", "bt_ids", "ann_names", "token")

    def __init__(self, ann_names=()):
        self.cache, self.pbt = OrderedDict(), None
        self.versions = self.bt_ids = None
        self.ann_names, self.token = ann_names, object()


def _live_term_versions(terms):
    return _sm._parameter_versions(
        v
        for t in terms
        if (gp := getattr(t, "global_params", None)) is not None
        and (d := getattr(gp, "__dict__", None)) is not None
        for v in d.values()
        if isinstance(v, torch.Tensor) and v.is_floating_point()
    )


class ScoreFunction(ScoreTermLifecycle):
    """Weighted collection of energy terms rendered for a pose topology."""

    _score_type = ScoreType

    @_sm._reusable_setup
    def __init__(
        self,
        param_db: ParameterDatabase | None = None,
        *,
        offload: bool | None = None,
        device: torch.device | None = None,
    ):
        device = resolve_device(device)
        if param_db is None:
            param_db = ParameterDatabase.get_default()
        n = ScoreType.n_score_types.value
        self._weights = torch.zeros((n,), dtype=torch.float32, device=device)
        super().__init__(param_db, offload=offload)
        self._trainable_weights, self._synced_options = {}, {}
        self._weights_tensor = self._weight_indices_tensor = None
        self._device, self._render_state = device, _RenderCacheState()

    device = property(
        lambda self: self._device, doc="Device holding the score weights."
    )
    _whole_pose_cache = property(lambda self: self._render_state.cache)

    def _reset_render_state(self) -> None:
        self._render_state = _RenderCacheState(self._render_state.ann_names)

    def _sync_options(self) -> None:
        opts = self.term_options
        if not (opts or self._synced_options):
            return
        try:
            if opts == self._synced_options:
                return
        except Exception:
            pass
        self._synced_options = _copy_opts(opts)
        self._options_version += 1
        self._reset_render_state()

    @_sm._reusable_setup
    def _clone_weights(self):
        if type(self) is ScoreFunction:
            c = object.__new__(ScoreFunction)
            c.__dict__ = self.__dict__.copy()
            c._by_body = None
        else:
            c = type(self)(self._param_db, device=self._device)
            c._offload = self.offload
        tw, wt = self._trainable_weights, self._weights_tensor
        c._weights = self._weights.clone()
        c._weights_tensor = None if tw or wt is None else wt.clone()
        c._trainable_weights = {k: w.clone() for k, w in tw.items()}
        return c

    @_sm._reusable_setup
    def clone(self) -> Self:
        """Copy the score configuration while sharing immutable prepared data."""
        self._sync_options()
        terms, channels = self._ordered_terms()
        stock = all(getattr(t, "_is_stock", False) for t in terms)
        c, opts = self._clone_weights(), self.term_options
        c._options_version = self._options_version
        c._terms_version = self._terms_version
        c._retain_zero_weight_terms = self._retain_zero_weight_terms
        c._weight_indices_tensor = self._weight_indices_tensor
        rs = self._render_state
        c._render_state = rs if stock and not opts else _RenderCacheState()
        c.term_options, c._synced_options = _copy_opts(opts), _copy_opts(opts)
        copied = {}
        for t in terms:
            if not stock or hasattr(type(t), "__copy__"):
                other = copy.copy(t)
            else:
                other = object.__new__(type(t))
                other.__dict__ = t.__dict__.copy()
            if hasattr(t, "_preparations"):
                other._preparations = t._preparations.copy()
            copied[id(t)] = other
        bc = self._by_channel
        c._by_channel = [None if e is None else (copied[id(e[0])], e[1]) for e in bc]
        c._ordered = ([copied[id(t)] for t in terms], list(channels))
        return c

    def set_options(self, options: dict) -> None:
        """Replace all term options for the next render."""
        super().set_options(options)
        self._synced_options = _copy_opts(options)
        self._reset_render_state()

    def _prepare_weight(self, weight):
        dt = self._weights.dtype
        if isinstance(weight, torch.Tensor):
            w = weight.reshape(()).to(dtype=dt)
            return w, w.item()
        if dt == torch.float32:
            v = ctypes.c_float(weight).value
        else:
            v = torch.as_tensor(weight, dtype=dt, device="cpu").item()
        return v, v

    def _store_weight(self, channel, weight):
        # In-place assignment of a trainable scalar retains a single-use CopySlices graph.
        if isinstance(weight, torch.Tensor) and _is_grad(weight):
            self._trainable_weights[channel] = weight.to(self._device, copy=True)
        else:
            self._trainable_weights.pop(channel, None)
            self._weights[channel.value] = weight
        self._weights_tensor = None

    def _read_weight(self, channel):
        return self._trainable_weights.get(channel, self._weights[channel.value])

    @_sm._reusable_setup
    def _create_term_for_score_type(self, st):
        from tmol.score.terms import ScoreTermFactory

        return ScoreTermFactory.create_term_for_score_type(
            st, self._param_db, device=self._device
        )

    def _term_membership_changed(self):
        self._weights_tensor = self._weight_indices_tensor = None
        self._reset_render_state()

    @staticmethod
    def _render_terms(terms, render_fn):
        mods = []
        for t in terms:
            m = render_fn(t)
            m.n_score_types = len(t.score_types())
            if not getattr(t, "_is_stock", False):
                m._custom_score_term = True
            mods.append(m)
        return mods

    def _prepare_pose(self, pose_stack):
        pose_stack = pose_stack._snapshot_host_topology(versioned=True)
        self.pre_work_initialization(pose_stack)
        return pose_stack

    def _render_whole_pose_for_export(self, pose_stack: PoseStack):
        prev = getattr(_EXPORT_STATE, "readonly", False)
        _EXPORT_STATE.readonly = True
        try:
            return self.render_whole_pose_scoring_module(
                pose_stack, _allow_mps_offload=False
            )
        finally:
            _EXPORT_STATE.readonly = prev

    def _whole_pose_cache_key(self, ps, eff_cs, m_np, include_frozen):
        coords, dev = ps.coords, ps.coords.device
        rf = m_np is not None and bool(include_frozen)
        mb = None if m_np is None else (m_np.shape, numpy.packbits(m_np != 0).tobytes())
        nthr = torch.get_num_threads() if dev.type == "cpu" else 0
        cs_id = None if eff_cs is None else id(eff_cs)
        k1 = (id(ps.packed_block_types), id(ps.block_type_ind), coords.shape, dev, nthr)
        k2 = (self._terms_version, self._options_version, cs_id, mb, rf)
        return (k1, k2, coords.dtype if rf else None)

    @_sm._reusable_setup
    def render_whole_pose_scoring_module(
        self,
        pose_stack: PoseStack,
        cuda_graph: bool | str = False,
        movable_blocks: torch.Tensor | None = None,
        *,
        include_frozen_energy: bool = True,
        _allow_mps_offload: bool = True,
    ) -> "WholePoseScoringModule":
        """Render a callable that repeatedly scores one fixed pose topology.

        Pass coordinates shaped like ``pose_stack.coords`` to get one weighted
        total per pose, or ``sum_terms=False`` for per-term contributions in
        ``all_score_types()`` order. ``movable_blocks`` marks movable blocks
        (including frozen-context energy by default). For fixed CUDA shapes,
        ``cuda_graph`` accepts ``"forward"``, ``"forward_backward"``, or ``True``.
        """
        iso = not getattr(_EXPORT_STATE, "readonly", False)
        ps = self._prepare_pose(pose_stack)
        pbt, coords, dev = ps.packed_block_types, ps.coords, ps.coords.device
        off = _allow_mps_offload and not cuda_graph
        plan = self._mps_offload_plan(ps) if off else None
        m_np, i32 = _csf._normalized_movable_blocks_np(ps, movable_blocks), torch.int32
        mask = None if m_np is None else torch.as_tensor(m_np, device=dev, dtype=i32)
        terms, cs, cst = self.all_terms(), ps.get_constraint_set(), ScoreType.constraint
        has_cs = cs is not None and any(cst in t.score_types() for t in terms)
        eff_cs = cs if has_cs else None
        ckey = ch_ov = None
        cache = self._whole_pose_cache
        if (
            not (cuda_graph or plan or self._trainable_weights or _global_score_hooks())
            and dev.type in ("cpu", "cuda")
            and all(getattr(t, "_is_stock", False) for t in terms)
        ):
            ch_ov = charge_override_settings(pbt.active_block_types)
            ckey = self._whole_pose_cache_key(ps, eff_cs, m_np, include_frozen_energy)
            if (entry := cache.get(ckey)) is not None:
                if entry.matches(ps, terms, eff_cs, ch_ov):
                    cache.move_to_end(ckey)
                    return entry.materialize(self.weights_tensor(), coords, iso)
                cache.pop(ckey, None)

        mods = self._render_terms(
            terms, lambda t: t.render_whole_pose_scoring_module(ps)
        )
        w = self.weights_tensor()
        scorer, unm = _whole_pose_module(
            w, mods, ps, mask, include_frozen_energy, return_unmasked=ckey is not None
        )
        is_f = type(scorer) is FrozenContextScoringModule
        base, topo = (scorer._masked if is_f else scorer), None
        if dev.type in ("cpu", "cuda"):
            d = ("near_blocks", "bondsep") if base._shared_neighbor_term_indices else ()
            topo = _RenderedTopology(ps, distances=d)
            if mask is None:
                scorer._rendered_topology = topo
        if plan is not None and not scorer._has_trainable_term_parameters:
            from tmol_core.scoring.plan import PLAN_ALLOW_METAL

            if (
                plan.native
                and (native := base._get_whole_pose_plan(coords)) is not None
                and not native._extra_terms
            ):
                native._base_flags |= PLAN_ALLOW_METAL
            else:
                if plan.native:
                    plan = OffloadPlan.for_terms(terms, _mps.WHOLE_POSE_SCORE_TYPES)
                if plan is not None:
                    scorer = _offload_whole_pose(plan, terms, scorer)
        elif cuda_graph:
            scorer.enable_cuda_graphs(
                coords, mode="both" if cuda_graph is True else cuda_graph
            )
        if mask is None and self._param_db is not None:
            scorer._param_db_ref = weakref.ref(self._param_db)
        cs_snap = None if eff_cs is None else _ConstraintSnapshot(eff_cs)
        if (
            ckey is not None
            and topo is not None
            and (cs_snap is None or cs_snap.valid)
            and type(base) is WholePoseScoringModule
            and _is_stock_pose_mod(base)
        ):
            c_idx = _real_block_atom_indices(ps) if is_f else None
            ov, lv = _ov_snap(terms), _live_term_versions(terms)
            full = unm if is_f else None
            entry = _CachedWholePose(topo, base, ov, lv, ch_ov, cs_snap, full, c_idx)
            r_off = scorer._term_offsets.detach() if is_f else None
            if is_f:
                entry._store_offset(r_off, _sel_coords(coords, c_idx))
            cache[ckey] = entry
            if len(cache) > _WHOLE_POSE_CACHE_MAXSIZE:
                cache.popitem(last=False)
            cloned = _clone_whole_pose_module(base, w, iso)
            return FrozenContextScoringModule(cloned, r_off.clone()) if is_f else cloned
        return scorer

    @_sm._reusable_setup
    def render_block_pair_scoring_module(
        self,
        pose_stack: PoseStack,
        *,
        movable_blocks: torch.Tensor | None = None,
        interaction_only: bool = False,
    ) -> "BlockPairScoringModule":
        """Render a scorer returning weighted block-pair energies [P, B, B].

        ``interaction_only=True`` skips diagonal-only terms when reading
        off-diagonal entries. With ``movable_blocks``, fixed blocks can omit
        constant terms.
        """
        ps, io = self._prepare_pose(pose_stack), interaction_only
        mods = self._render_terms(
            self.all_terms(),
            lambda t: t.render_block_pair_scoring_module(ps, interaction_only=io),
        )
        m_b = normalized_movable_blocks(ps, movable_blocks)
        mask = _declare_movable_blocks(mods, m_b)
        mod = BlockPairScoringModule(
            self.weights_tensor(), mods, mask, max_n_blocks=ps.max_n_blocks
        )
        mod._expected_coord_shape = ps.coords.shape
        if io and ps.device.type == "cuda" and mod._active_term_modules:
            owners = (m for m in mods for _ in range(m.n_score_types))
            lanes = [i for i, o in enumerate(owners) if not isinstance(o, _ZeroMod)]
            if len(lanes) < mod.weights.shape[0]:
                t = torch.tensor(lanes, device="cpu")
                mod._interaction_lanes = t.to(ps.device, non_blocking=True)
        return mod

    @_sm._reusable_setup
    def render_rotamer_scoring_module(
        self,
        pose_stack: PoseStack,
        rotamer_set: RotamerSet,
        *,
        _allow_mps_offload: bool = True,
    ) -> "RotamerScoringModule":
        """Render a weighted sparse COO scorer for candidate conformers."""
        ps, rs, op = self._prepare_pose(pose_stack), rotamer_set, self._mps_offload_plan
        plan = op(ps, rotamer_set=rs) if _allow_mps_offload else None
        terms = self.all_terms()
        mods = self._render_terms(
            terms, lambda t: t.render_rotamer_scoring_module(ps, rs)
        )
        w = self.weights_tensor()
        cpu = RotamerScoringModule(w, mods)
        if plan is None or cpu._has_trainable_term_parameters:
            return cpu
        host, gpu = plan.split_modules(terms, mods)
        hmod = RotamerScoringModule(w[plan.host_lanes], host) if host else None
        gmod = RotamerScoringModule(w[plan.gpu_lanes].to("mps"), gpu)
        return OffloadedRotamerScoringModule(plan, cpu, hmod, gmod)

    def _mps_offload_plan(self, ps, *, rotamer_set=None):
        if (
            self.offload is False
            or self._device.type != "cpu"
            or ps.device.type != "cpu"
            or self._trainable_weights
            or not mps_offload_enabled()
            or _global_score_hooks()
            or ps.coords.dtype == torch.float64
            or (rotamer_set is not None and rotamer_set.coords.dtype == torch.float64)
        ):
            return None
        from tmol._cpp_lib import _native
        from tmol_core.scoring.plan import use_native_metal

        native = (
            rotamer_set is None
            and getattr(_native, "has_native_metal", False)
            # With multiple Torch workers, overlapping CPU LK-ball with
            # persistent MPS inputs wins over staging the full plan each call.
            and (self.offload is True or torch.get_num_threads() == 1)
            and use_native_metal(self.offload, ps.block_type_ind.shape)
        )
        types = _mps.PAIR_SCORE_TYPES
        if rotamer_set is None and not native:
            types = _mps.WHOLE_POSE_SCORE_TYPES
        return OffloadPlan.for_terms(self.all_terms(), types, native=native)

    @_sm._reusable_setup
    def pre_work_initialization(self, pose_stack: PoseStack) -> None:
        """Prepare active terms for the pose, reusing compatible block annotations."""
        _check_same_device(("pose_stack", pose_stack), ("score function", self))
        self._sync_options()
        terms, pbt = self.configured_terms(), pose_stack.packed_block_types
        vers, st = (self._terms_version, self._options_version), self._render_state
        prev = st.pbt
        same_v = (
            vers == st.versions
            and getattr(prev, "_score_setup_token", None) is st.token
        )
        try:
            if not (pbt is prev and same_v):
                bt_ids = tuple(id(bt) for bt in pbt.active_block_types)
                if prev is not None and same_v and bt_ids == st.bt_ids:
                    for n in st.ann_names:
                        setattr(pbt, n, getattr(prev, n))
                else:
                    for term in terms:
                        if getattr(term, "_native", None) is None:
                            for bt in pbt.active_block_types:
                                term.setup_block_type(bt)
                before = dict(vars(pbt))
                for term in terms:
                    term.setup_packed_block_types(pbt)
                ann = {
                    n
                    for n, v in vars(pbt).items()
                    if n not in before or before[n] is not v
                } | {n for n in st.ann_names if hasattr(pbt, n)}
                st.ann_names, st.bt_ids = tuple(sorted(ann)), bt_ids
                st.pbt, st.versions = pbt, vers
                pbt._score_setup_token = st.token
            for term in terms:
                term.setup_poses(pose_stack)
        except KeyError as exc:
            a = exc.args
            msg = a[0] if len(a) == 1 and isinstance(a[0], str) else str(exc)
            if "param_db=" not in msg:
                raise KeyError(f"{msg}{_MISSING_PARAM_DB_HINT}") from exc
            raise

    @_sm._reusable_setup
    def weights_tensor(self) -> Tensor[torch.float32][:]:
        """Return active weights in kernel order, with fresh edges for autograd."""
        if self._weights_tensor is None:
            ch = self.all_score_types()
            if self._trainable_weights and ch:
                return torch.stack([self._read_weight(st) for st in ch])
            if self._weight_indices_tensor is None:
                self._weight_indices_tensor = torch.tensor(
                    [st.value for st in ch], dtype=torch.int64, device=self._device
                )
            self._weights_tensor = self._weights[self._weight_indices_tensor]
        return self._weights_tensor

    @classmethod
    def from_sfxn_file(
        cls,
        path: str | os.PathLike[str],
        param_db: ParameterDatabase | None = None,
        *,
        offload: bool | None = None,
        device: torch.device | None = None,
    ) -> "ScoreFunction":
        """Read a YAML ``.sfxn`` file with ``version``, ``weights`` and ``options``."""
        return cls(param_db, device=device, offload=offload)._load_weights(path)


def _ljlk_elec_native_arguments(ljlk, elec, coords, flat_coords=None):
    lt, et = ljlk._static_tail_for_coords(coords), elec._static_tail_for_coords(coords)
    nc = len(ljlk.common_parameters)
    lp, ep = lt[nc:-1], et[len(elec.common_parameters) : -1]
    flat = coords.flatten(0, -2) if flat_coords is None else flat_coords
    return flat, [*lt[: nc - 1], *lp[:3], *ljlk_elec_payload(lp, ep)]


class _FusedLJLKAndElec(torch.nn.Module):
    """Register both source modules and their shared neighbor reach."""

    def __init__(self, ljlk_module, elec_module):
        super().__init__()
        self.ljlk_module, self.elec_module = ljlk_module, elec_module
        self.classname = "+".join(FUSED_PAIR_NAMES)
        self.block_neighbor_cutoff = max(
            ljlk_module.block_neighbor_cutoff, elec_module.block_neighbor_cutoff
        )


class _FusedLJLKAndElecWholePoseModule(_FusedLJLKAndElec):
    """Internal execution group retaining four independent score lanes."""

    def __init__(self, ljlk_module, elec_module):
        super().__init__(ljlk_module, elec_module)
        self.n_score_types = ljlk_module.n_score_types + elec_module.n_score_types
        bt = ljlk_module.common_parameters[3]
        self.n_valid_rots = (
            int((bt >= 0).sum().item()) if bt.is_cuda and bt.numel() >= 1024 else -1
        )

    def build_compact_block_neighbors(self, coords, reach, movable_blocks=None):
        fn = self.ljlk_module.build_compact_block_neighbors
        return fn(coords, reach, movable_blocks)

    def forward(self, coords, nbrs=None, score_weights=None, *, flat_coords=None):
        a, b = self.ljlk_module, self.elec_module
        if nbrs is None or coords.device.type == "mps":
            return torch.cat((a(coords, nbrs), b(coords, nbrs)), dim=0)
        flat, tensors = _ljlk_elec_native_arguments(a, b, coords, flat_coords)
        tensors.append(nbrs)
        weighted = score_weights is not None
        w = score_weights.to(dtype=coords.dtype) if weighted else coords.new_empty(0)
        op = _load_bridge().ljlk_elec_pose_score
        return op(flat, tensors, w, weighted, self.n_valid_rots)[0]


def _whole_pose_exec_mods(mods):
    out, i, fi, wr, off, typed = [], 0, None, None, 0, True
    while i < len(mods):
        if i + 1 < len(mods) and _is_ljlk_elec_pair(mods[i], mods[i + 1]):
            m, i = _FusedLJLKAndElecWholePoseModule(mods[i], mods[i + 1]), i + 2
            if fi is None:
                fi, wr = len(out), ((off, off + m.n_score_types) if typed else None)
        else:
            m, i = mods[i], i + 1
        out.append(m)
        if hasattr(m, "n_score_types"):
            off += m.n_score_types
        else:
            typed = False
    return tuple(out), fi, wr


def _serial_lanes(mods, c, n, fi=None, fw=None, *, flat=None):
    return torch.cat(
        [
            _call_term(m, c, n, fw if i == fi else None, flat=flat)
            for i, m in enumerate(mods)
        ],
        dim=0,
    )


def _can_capture_score_term(term) -> bool:
    if _score_module_has_custom_call(term):
        return False
    if type(term) is _FusedLJLKAndElecWholePoseModule:
        return True
    if type(term) is not _TermMod:
        return False
    spec = NATIVE_SCORES.get(key := TERM_KEY_BY_NAME.get(term.classname))
    return (
        spec is not None and spec.family != "lk_ball" and _uses_registered_op(term, key)
    )


class _WholePoseScore(torch.autograd.Function):
    """Share one autograd context and reduction for precomputed term derivatives."""

    @staticmethod
    def forward(ctx, coords, total, scorer, capture):
        ctx.offsets, ctx.shape = capture.offsets, coords.shape
        ctx.native = scorer._native_score_gradient
        ctx.save_for_backward(scorer.weights, *capture.derivatives)
        return total.detach()

    @staticmethod
    def backward(ctx, up):
        w, *derivs = ctx.saved_tensors
        if derivs and up.is_cuda and not torch.is_grad_enabled():
            g = ctx.native(derivs, ctx.offsets, w, up).reshape(ctx.shape)
            return g, up, None, None
        grad = None
        for off, d in zip(reversed(ctx.offsets), reversed(derivs)):
            ch = d.shape[0]
            scale = (w[off : off + ch] * up)[:, :, None, None]
            wd = d.reshape(ch, *ctx.shape) * scale
            c = wd[0] if ch == 1 else wd.sum(0)
            grad = c if grad is None else grad + c
        return grad, up, None, None


def _declare_movable_blocks(mods, mask) -> torch.Tensor | None:
    if mask is None:
        return None
    val = mask.detach().to(torch.int32).clone()
    for m in mods:
        if (slot := getattr(m, "_movable_blocks_slot", None)) is not None:
            m.term_parameters[slot] = torch.nn.Parameter(val, requires_grad=False)
            m._build_static_tails(bool(m._static_tail_f32[-1]))
    return val


def _empty_lanes(coords, *dims):
    return coords[:0].reshape(0, coords.shape[0], *dims).clone()


def _whole_pose_module(
    weights, mods, ps, mask, include_frozen=True, *, return_unmasked=False
):
    restore, tpl, cshape = mask is not None and include_frozen, None, ps.coords.shape
    if restore:
        unm = WholePoseScoringModule(weights, mods)
        unm._expected_coord_shape = cshape
        if return_unmasked and _is_stock_pose_mod(unm):
            tpl = _clone_whole_pose_module(unm, weights)
        with torch.no_grad():
            coords = ps.coords.detach()
            ref = unm.unweighted_scores(coords)
    masked = WholePoseScoringModule(weights, mods, _declare_movable_blocks(mods, mask))
    masked._expected_coord_shape = cshape
    if not restore:
        return masked, None
    with torch.no_grad():
        off = ref - masked.unweighted_scores(coords)
    return FrozenContextScoringModule(masked, off), tpl


def _offload_whole_pose(plan, terms, cpu):
    host, gpu = plan.split_modules(terms, cpu.term_modules)
    is_f, m = isinstance(cpu, FrozenContextScoringModule), cpu.movable_blocks

    def part(mods, lanes, dev):
        mb = None if m is None else m.to(dev)
        s = WholePoseScoringModule(cpu.weights[lanes, 0].to(dev), mods, mb)
        s._expected_coord_shape = cpu._expected_coord_shape
        if is_f:
            return FrozenContextScoringModule(s, cpu._term_offsets[lanes].to(dev))
        return s

    h = part(host, plan.host_lanes, "cpu") if host else None
    return OffloadedWholePoseScoringModule(
        plan, cpu, h, part(gpu, plan.gpu_lanes, "mps")
    )


def _detach_no_grad(c):
    if not torch.is_grad_enabled() and c.requires_grad and not _has_ad(c):
        return c.detach()
    return c


class _WholePoseValueAndGrad:
    """Direct scoring for both ordinary and frozen-context whole-pose plans."""

    offset = None

    def _call_graph_or_plan(
        self, target, coords, *, detaching=False, frozen_offset=None
    ):
        if target._deferred_cuda_graph_mode is not None:
            target._validate_coords(coords)
            target._maybe_capture_deferred_cuda_graphs(
                coords, frozen_offset=frozen_offset
            )
        if target._cuda_graphs:
            cap = replay_scoring_graph(target._cuda_graphs, target, coords)
            if cap is not None:
                return cap if self.offset is None else cap + self.offset, coords
        target._validate_coords(coords)
        if detaching:
            coords = _detach_no_grad(coords)
        if (plan := target._get_whole_pose_plan(coords)) is not None:
            kw = {
                "frozen_offset": self.offset,
                "shared_block_neighbors_fn": target._build_shared_block_neighbors,
            }
            return plan(coords, self.weights, **kw), coords
        return None, coords

    def value_and_grad(
        self,
        coords: torch.Tensor,
        *,
        copy_grad: bool = True,
        use_graph: bool | None = None,
    ):
        self._validate_coords(coords)
        if (plan := self._get_whole_pose_plan(coords)) is None:
            return None
        if use_graph is None:
            use_graph = "autograd" in self._cuda_graphs or self._use_plan_cuda_graph
        return plan.value_and_grad(
            coords,
            self.weights,
            frozen_offset=self.offset,
            use_graph=use_graph,
            copy_grad=copy_grad,
        )


class FrozenContextScoringModule(_WholePoseValueAndGrad):
    """A masked whole-pose scorer that restores the frozen-pair constant."""

    def __init__(self, masked, offset: torch.Tensor):
        self._masked, self._term_offsets = masked, offset
        self._cached_offset = self._cached_weights_key = None

    weights = property(
        lambda self: self._masked.weights,
        lambda self, v: setattr(self._masked, "weights", v),
    )

    @property
    def offset(self):
        w, off = self.weights, self._term_offsets
        if (
            _is_grad(w)
            or _is_inf(w, off)
            or _has_ad(w)
            or _has_ad(off)
            or (w.is_cuda and _is_cuda_capturing(w.device))
        ):
            return (w * off).sum(dim=0)
        ver, cached = w._version, self._cached_weights_key
        if cached is None or cached[0] is not w or cached[1] != ver:
            self._cached_offset, self._cached_weights_key = (w * off).sum(0), (w, ver)
        return self._cached_offset

    def __getattr__(self, name):
        return getattr(self._masked, name)

    def unweighted_scores(self, coords):
        return self._masked.unweighted_scores(coords) + self._term_offsets

    def __call__(self, coords, sum_terms=True, apply_weights=True):
        if sum_terms and apply_weights:
            res, _ = self._call_graph_or_plan(
                self._masked, coords, frozen_offset=self._term_offsets
            )
            return self._masked(coords) + self.offset if res is None else res
        scores = self.unweighted_scores(coords)
        if apply_weights:
            scores = scores * self.weights
        return scores.sum(dim=0) if sum_terms else scores

    def enable_cuda_graphs(self, example_coords: torch.Tensor, mode: str = "both"):
        self._masked._enable_cuda_graphs(
            example_coords, mode=mode, frozen_offset=self._term_offsets
        )
        return self

    def _graph_capturable_module(self, ex):
        return self._masked._graph_capturable_module(ex, self._term_offsets)


class WholePoseScoringModule(_WholePoseValueAndGrad, _RenderedTerms):
    """Rendered energy modules that score complete poses."""

    def __init__(
        self,
        weights: Tensor[torch.float32][:],
        term_modules: Sequence[torch.nn.Module],
        movable_blocks: torch.Tensor | None = None,
    ):
        self._init_terms(weights.unsqueeze(1), term_modules, movable_blocks, True)
        em, fi, fr = _whole_pose_exec_mods(self.term_modules)
        self._execution_modules = em
        self._fused_ljlk_elec_module_index, self._fused_ljlk_elec_weight_range = fi, fr
        from tmol._cpp_lib import _native

        self._native_score_capture = getattr(_native, "_ScoreCapture", None)
        self._native_score_gradient = getattr(_native, "_score_gradient", None)
        self._native_whole_pose_plan_op = getattr(_native, "_whole_pose_plan", None)
        self._whole_pose_plan, self._whole_pose_plan_checked = None, False
        self._capture_score_terms = sum(map(_can_capture_score_term, em)) >= 2
        self._cpu_term_workers = _cpu_score_term_worker_count(len(em), weights.device)
        thr = torch.get_num_threads() if weights.device.type == "cpu" else 1
        sh = tuple(
            i
            for i, t in enumerate(em)
            if _has_cutoff(t)
            and getattr(t, "classname", None) not in _UNSHARDED_PAIR_TERMS
        )
        ps = min(8, max(2, thr // 2)) if sh and thr >= 2 else 0
        self._cpu_sharded_term_indices, self._cpu_pair_shards = sh, ps
        self._cpu_sharded_workers = min(thr, len(sh) * ps + len(em) - len(sh))
        self._reset_cuda_state()

    def _reset_cuda_state(self):
        self.__dict__.update(_CUDA_RESET_STATE, _cuda_graphs={})

    def _score_with_gradients(self, coords):
        flat, nbrs = coords.flatten(0, -2), self._build_shared_block_neighbors(coords)
        terms = self._execution_modules if nbrs is not None else self.term_modules
        scores, off = [], 0
        with self._native_score_capture() as cap:
            for t in terms:
                if type(t) is _ZeroMod and not _score_module_has_custom_call(t):
                    s = t.forward(coords.detach())
                else:
                    cap.select_term(off, _can_capture_score_term(t))
                    s = _call_term(t, coords, nbrs, flat=flat)
                scores.append(s)
                off += s.shape[0]
        return _WholePoseScore.apply(
            coords, torch.cat(scores).mul_(self.weights).sum(0), self, cap
        )

    def _can_use_weighted_fused_default(self, coords: torch.Tensor) -> bool:
        ng = _is_grad(coords)
        force = getattr(self, "_force_weighted_fusion_for_cuda_graph", False)
        if (
            _is_grad(self.weights)
            or not self._shares_block_neighbors()
            or self._fused_ljlk_elec_weight_range is None
            or not _use_weighted_fused_score(
                coords, force_for_cuda_graph=force, needs_gradient=ng
            )
        ):
            return False
        if coords.device.type == "cuda" or self._cpu_term_workers < 2:
            return True
        return self._cpu_pair_shards >= 2 and (ng or self._cpu_pair_shards <= 2)

    def _get_whole_pose_plan(self, coords: torch.Tensor):
        if (
            self._native_whole_pose_plan_op is None
            or coords.device.type not in ("cpu", "cuda")
            or coords.dim() != 3
            or coords.dtype not in _FDT
            or _is_grad(self.weights)
            or self._requires_eager_terms()
        ):
            return None
        return self._prepare_whole_pose_plan()

    def _prepare_whole_pose_plan(self):
        if not self._whole_pose_plan_checked:
            from tmol.score._whole_pose_plan import WholePosePlan

            self._whole_pose_plan = WholePosePlan.try_build(
                self.term_modules,
                self.movable_blocks,
                plan_op=self._native_whole_pose_plan_op,
            )
            self._whole_pose_plan_checked = True
        return self._whole_pose_plan

    def enable_plan_cuda_graph(self, example_coords: torch.Tensor) -> bool:
        plan = self._get_whole_pose_plan(example_coords)
        ok = plan is not None and not plan._extra_terms
        if ok:
            self._use_plan_cuda_graph = True
        return ok

    def __call__(
        self, coords: torch.Tensor, sum_terms: bool = True, apply_weights: bool = True
    ) -> torch.Tensor:
        fw = None
        if sum_terms and apply_weights:
            res, coords = self._call_graph_or_plan(self, coords, detaching=True)
            if res is not None:
                return res
            if self.weights.shape[0] == 1 and self.movable_blocks is None:
                return self.term_modules[0](coords)[0] * self.weights[0]
            if self._requires_eager_terms():
                return (self.unweighted_scores(coords) * self.weights).sum(dim=0)
            use_wf = self._can_use_weighted_fused_default(coords)
            if (
                not use_wf
                and _is_grad(coords)
                and self._native_score_capture is not None
                and self._capture_score_terms
                and coords.dim() == 3
                and coords.dtype == torch.float32 == self.weights.dtype
                and not self.weights.requires_grad
                and (
                    (coords.is_cuda and coords.numel() < _CUDA_PAR_GRAD)
                    or (coords.device.type == "cpu" and self._cpu_term_workers < 2)
                )
            ):
                return self._score_with_gradients(coords)
            if use_wf:
                wb, we = self._fused_ljlk_elec_weight_range
                fw = self.weights[wb:we, 0]
        else:
            self._validate_coords(coords)
            coords = _detach_no_grad(coords)
        unw = self.unweighted_scores(coords, fused_score_weights=fw)
        if fw is not None:
            return _reduce_wf(unw, self.weights, self._fused_ljlk_elec_weight_range)
        return _reduce_scores(self, unw, sum_terms, apply_weights)

    def unweighted_scores(
        self, coords: torch.Tensor, *, fused_score_weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._validate_coords(coords)
        if not self.term_modules:
            return _empty_lanes(coords)
        ng, fw = _is_grad(coords), fused_score_weights
        nbrs = self._build_shared_block_neighbors(coords)
        if self._requires_eager_terms():
            return torch.cat([_call_term(m, coords, nbrs) for m in self.term_modules])
        mods = self._execution_modules if nbrs is not None else self.term_modules
        act = tuple(i for i, m in enumerate(mods) if not isinstance(m, _ZeroMod))
        if (
            coords.device.type == "cuda"
            and len(act) >= 2
            and coords.numel() >= (_CUDA_PAR_GRAD if ng else (20 << 10))
        ):
            cs = self._parallel_cuda_scores(coords, ng, nbrs, mods, act, fw)
            if cs is not None:
                return torch.cat(cs, dim=0)
        workers = self._cpu_term_workers
        if mods is not self._execution_modules:
            workers = min(
                workers, _cpu_score_term_worker_count(len(mods), coords.device)
            )
        if self._cpu_pair_shards >= 2 and nbrs is not None:
            sh = self._parallel_cpu_sharded_scores(coords, ng, nbrs, fw)
            if sh is not None:
                return sh
        if workers < 2:
            flat = None if coords.dim() < 2 else coords.flatten(0, -2)
            fi = self._fused_ljlk_elec_module_index
            return _serial_lanes(mods, coords, nbrs, fi, fw, flat=flat)
        return _eval_cpu_parallel(workers, mods, coords, ng, nbrs)

    def _parallel_cpu_sharded_scores(self, coords, ng, nbrs, fw=None):
        if self._cpu_sharded_workers < 2:
            return None
        ps, n = self._cpu_pair_shards, int(nbrs[0])
        ns = min(min(ps, 4) if coords.numel() < (16 << 10) else ps, max(1, n))
        if ns < 2 and fw is None:
            return None
        shards = [
            torch.cat((nbrs.new_tensor([hi - lo]), nbrs[1 + lo : 1 + hi]))
            for lo, hi in ((n * s // ns, n * (s + 1) // ns) for s in range(ns))
        ]
        calls, n_p, fi = [], [], self._fused_ljlk_elec_module_index
        for i, t in enumerate(self._execution_modules):
            pcs = shards if i in self._cpu_sharded_term_indices else (nbrs,)
            w = fw if i == fi else None
            calls.extend(partial(_call_term, t, nbrs=p, fw=w) for p in pcs)
            n_p.append(len(pcs))
        comb = _eval_cpu_parallel(self._cpu_sharded_workers, calls, coords, ng)
        out, row = [], 0
        for i, (t, pcs) in enumerate(zip(self._execution_modules, n_p)):
            span = pcs * (w := 1 if fw is not None and i == fi else t.n_score_types)
            out.append(comb[row : row + span].reshape(pcs, w, -1).sum(0))
            row += span
        return torch.cat(out, dim=0)

    def _parallel_cuda_scores(self, coords, ng, nbrs, mods, active, fw=None):
        streams, dev = self._cuda_term_streams, coords.device
        if streams is None or len(streams) != len(active):
            if _is_cuda_capturing(dev):
                return None
            streams = tuple(torch.cuda.Stream(device=dev) for _ in active)
            self._cuda_term_streams = streams
        cur = torch.cuda.current_stream(dev)
        scores = [m(coords) if isinstance(m, _ZeroMod) else None for m in mods]
        n = len(active)
        views = tuple(coords.view_as(coords) for _ in active) if ng else (coords,) * n
        fi = self._fused_ljlk_elec_module_index
        for stream, i, x in zip(streams, active, views):
            stream.wait_stream(cur)
            x.record_stream(stream)
            t = mods[i]
            tn = nbrs if nbrs is not None and _has_cutoff(t) else None
            if tn is not None:
                tn.record_stream(stream)
            with torch.cuda.stream(stream):
                scores[i] = _call_term(t, x, tn, fw if i == fi else None)
        for stream, i in zip(streams, active):
            cur.wait_stream(stream)
            assert scores[i] is not None
            scores[i].record_stream(cur)
        return tuple(scores)

    def enable_cuda_graphs(
        self, example_coords: torch.Tensor, mode: str = "both"
    ) -> "WholePoseScoringModule":
        return self._enable_cuda_graphs(example_coords, mode=mode)

    def _enable_cuda_graphs(self, ex, *, mode="both", frozen_offset=None):
        if not ex.is_cuda:
            raise ValueError("CUDA graphs require CUDA coordinates")
        if mode not in ("forward", "forward_backward", "both"):
            raise ValueError(f"unsupported CUDA graph mode: {mode!r}")
        self._check_graph_capture()
        if self._has_forward_ad_or_functorch_state(ex, frozen_offset=frozen_offset):
            self._deferred_cuda_graph_mode = mode
            return self
        self._deferred_cuda_graph_mode = None
        if mode in ("forward", "both"):
            has_f = self._fused_ljlk_elec_module_index is not None
            self._cuda_forward_graph_uses_fused_execution = has_f
            self._cuda_forward_graph_uses_weighted_fusion = has_f
        self._force_weighted_fusion_for_cuda_graph = True
        try:
            ag = None if mode == "forward" else self._graph_capturable_module(ex)
            capture_scoring_graphs(
                self._cuda_graphs, self.weights, ex, mode, forward=self, autograd=ag
            )
        finally:
            del self._force_weighted_fusion_for_cuda_graph
        return self

    def _maybe_capture_deferred_cuda_graphs(
        self, coords, *, frozen_offset=None
    ) -> None:
        mode = self._deferred_cuda_graph_mode
        if (
            mode is None
            or not coords.is_cuda
            or _is_inf(coords, self.weights, frozen_offset)
            or in_capture_guard()
            or self._requires_eager_terms()
            or self._constraint_params_changed()
            or self._has_forward_ad_or_functorch_state(
                coords, frozen_offset=frozen_offset
            )
            or _is_cuda_capturing(coords.device)
        ):
            return
        self._whole_pose_plan, self._whole_pose_plan_checked = None, False
        self._enable_cuda_graphs(coords, mode=mode, frozen_offset=frozen_offset)

    def _check_graph_capture(self):
        if self._requires_eager_terms() or self._constraint_params_changed():
            raise ValueError(
                "CUDA graph capture requires fixed parameters and unmodified "
                "score terms without hooks"
            )

    def _graph_capturable_module(self, example_coords, frozen_offset=None):
        self._check_graph_capture()
        with torch.enable_grad():
            plan = self._get_whole_pose_plan(example_coords)
        fi, fr = self._fused_ljlk_elec_module_index, self._fused_ljlk_elec_weight_range
        nbr = self._shared_neighbor_fn()
        return _DefaultWholePoseScoringModule(
            self.weights, self._execution_modules, nbr, fi, fr, frozen_offset, plan
        )


def score_and_grad(
    scorer: (
        WholePoseScoringModule
        | FrozenContextScoringModule
        | _mps.OffloadedWholePoseScoringModule
    ),
    coords: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one energy per pose and the gradient of their sum w.r.t. coords.

    Reuse a rendered whole-pose scorer for the same topology. For gradients
    through other inputs or higher derivatives use the scorer with autograd.
    """
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False):
            return _score_and_grad(
                scorer, coords.clone() if coords.is_inference() else coords
            )
    return _score_and_grad(scorer, coords)


def _score_and_grad(scorer, coords):
    if (result := scorer.value_and_grad(coords)) is not None:
        return result
    # Some terms only support the ordinary differentiable forward path.
    with torch.enable_grad():
        x = (
            coords.clone() if coords.is_inference() else coords.detach()
        ).requires_grad_()
        energy = scorer(x)
        grad = None
        if energy.requires_grad:
            (grad,) = torch.autograd.grad(energy.sum(), x, allow_unused=True)
        return energy.detach(), torch.zeros_like(x) if grad is None else grad


class _DefaultWholePoseScoringModule(torch.nn.Module):
    """Graph-capturable default reduction without retaining the enclosing scorer."""

    def __init__(self, weights, exec_mods, nbr_fn, fi, fr, frozen_offset, plan):
        super().__init__()
        self.weights = weights
        self.term_modules = torch.nn.ModuleList(exec_mods)
        self._nbr_fn, self._fi, self._fr = nbr_fn, fi, fr
        self.frozen_offset, self._plan = frozen_offset, plan

    def forward(self, coords):
        fo, w = self.frozen_offset, self.weights
        off = None if fo is None else (w * fo).sum(dim=0)
        if self._plan is not None:
            kw = {"frozen_offset": off, "shared_block_neighbors_fn": self._nbr_fn}
            return self._plan(coords, w, **kw)
        if not self.term_modules:
            scores = _empty_lanes(coords).sum(dim=0)
        else:
            nbrs = None if self._nbr_fn is None else self._nbr_fn(coords)
            fr = self._fr
            use_wf = fr is not None and nbrs is not None and not _is_grad(w)
            fw = w[fr[0] : fr[1], 0] if use_wf else None
            lanes = _serial_lanes(self.term_modules, coords, nbrs, self._fi, fw)
            scores = _reduce_wf(lanes, w, fr) if use_wf else (w * lanes).sum(0)
        return scores if off is None else scores + off


class BlockPairScoringModule(_RenderedTerms):
    """Rendered energy modules that retain per-block-pair scores."""

    def __init__(
        self,
        weights: Tensor[torch.float32][:],
        term_modules: Sequence[torch.nn.Module],
        movable_blocks: torch.Tensor | None = None,
        *,
        max_n_blocks: int = 0,
    ):
        self.max_n_blocks, self._interaction_lanes = max_n_blocks, None
        self._init_terms(weights.view(-1, 1, 1, 1), term_modules, movable_blocks, True)
        tms = self.term_modules
        self._active_term_modules = tuple(m for m in tms if not isinstance(m, _ZeroMod))
        self._cpu_term_workers = _cpu_score_term_worker_count(len(tms), weights.device)

    def _eval_terms(self, coords, nbrs):
        it = None
        if (
            self._cpu_term_workers >= 2
            and not self._is_diff(coords)
            and len(self._active_term_modules) >= 2
        ):
            ex = _cpu_score_term_executor(self._cpu_term_workers)
            it = iter(list(_run_cpu(ex, self._active_term_modules, coords, nbrs)))
        for t in self.term_modules:
            z = isinstance(t, _ZeroMod)
            yield t, z, (_call_term(t, coords, nbrs) if it is None or z else next(it))

    def __call__(
        self, coords: torch.Tensor, sum_terms: bool = True, apply_weights: bool = True
    ) -> torch.Tensor:
        self._validate_coords(coords)
        if not torch.is_grad_enabled() and coords.requires_grad:
            coords = coords.detach()
        nbrs = self._build_shared_block_neighbors(coords)
        if sum_terms and apply_weights and not self._has_custom_calls():
            scores, ws, off = [], [], 0
            for t, z, s in self._eval_terms(coords, nbrs):
                n = t.shape[0] if z else s.shape[0]
                if not z:
                    scores.append(s)
                    ws.append(self.weights[off : off + n])
                off += n
            if scores:
                return torch.cat(scores).mul_(torch.cat(ws)).sum(dim=0)
        return _reduce_scores(
            self, self.unweighted_scores(coords, nbrs), sum_terms, apply_weights
        )

    def score_interactions(
        self,
        coords: torch.Tensor,
        block_pair_indices: torch.Tensor,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        self._validate_coords(coords)
        bpi = block_pair_indices
        if bpi.ndim != 2 or bpi.shape[1] != 2:
            raise ValueError("block_pair_indices must have shape [n_pairs, 2]")
        if bpi.device != coords.device:
            raise ValueError(
                "block_pair_indices must be on the same device as coordinates"
            )
        if bpi.dtype not in (torch.int32, torch.int64):
            raise TypeError("block_pair_indices must have an integer dtype")
        bi, bj = bpi.to(torch.int64).unbind(dim=1)
        if (
            not sum_terms
            and self._interaction_lanes is not None
            and bi.numel() < self._active_term_modules[0].max_n_blocks ** 2
            and not self._has_custom_calls()
        ):
            nbrs = self._build_shared_block_neighbors(coords)
            vals = [_call_term(t, coords, nbrs) for t in self._active_term_modules]
            ent = (
                torch.cat(vals)[..., bi, bj]
                if self._is_diff(coords)
                else torch.cat([v[..., bi, bj] for v in vals])
            )
            out = ent.new_zeros((self.weights.shape[0], *ent.shape[1:]))
            out.index_copy_(0, self._interaction_lanes, ent)
            if apply_weights:
                out.mul_(self.weights[..., 0])
            return out.sum(dim=2)
        scores = self(coords, sum_terms=sum_terms, apply_weights=apply_weights)
        return scores[..., bi, bj].sum(dim=1 if sum_terms else 2)

    def unweighted_scores(self, coords: torch.Tensor, shared_block_neighbors=None):
        self._validate_coords(coords)
        if not self.term_modules:
            return _empty_lanes(coords, self.max_n_blocks, self.max_n_blocks)
        nbrs = shared_block_neighbors
        if nbrs is None:
            nbrs = self._build_shared_block_neighbors(coords)
        return torch.cat([s for _, _, s in self._eval_terms(coords, nbrs)])


def _fused_rotamer_op(*args):
    return _load_bridge().ljlk_elec_weighted_rotamer_scores(*args)


class _FusedLJLKAndElecRotamerFunction(torch.autograd.Function):
    """Differentiate the compact fused table by one fused recomputation."""

    @staticmethod
    def forward(ctx, coords, tensors, max_dis, w, dispatch):
        scores, idx, _ = _fused_rotamer_op(
            coords, tensors, max_dis, w, w.new_empty(0), dispatch
        )
        ctx.max_dis = max_dis
        ctx.save_for_backward(coords, *tensors, w, idx)
        ctx.mark_non_differentiable(idx)
        return scores, idx

    @staticmethod
    def backward(ctx, grad_out, _):
        coords, *tensors, w, idx = ctx.saved_tensors
        _, _, grad = _fused_rotamer_op(
            coords, tensors, ctx.max_dis, w, grad_out.reshape(-1), idx
        )
        return grad, None, None, None, None


class _FusedLJLKAndElecRotamerModule(_FusedLJLKAndElec):
    """Internal group that emits one live-weighted sparse lane."""

    def __init__(self, ljlk_module, elec_module):
        super().__init__(ljlk_module, elec_module)
        self.n_score_types = sum(_PAIR_WIDTHS)
        self.n_poses, self.n_rots = ljlk_module.n_poses, ljlk_module.n_rots
        self.rotamer_dispatch_key = ljlk_module.rotamer_dispatch_key

    def is_compatible(self) -> bool:
        a, b = self.ljlk_module, self.elec_module
        return a.block_neighbor_cutoff == 6.0 and b.block_neighbor_cutoff == 5.5

    def _native_arguments(self, coords):
        a, b = self.ljlk_module, self.elec_module
        return (*_ljlk_elec_native_arguments(a, b, coords), self.block_neighbor_cutoff)

    def forward(self, coords, score_weights):
        w = score_weights.to(dtype=coords.dtype)
        flat, tensors, cut = self._native_arguments(coords)
        disp = self.ljlk_module._empty_dispatch_indices
        if _is_grad(coords):
            return _FusedLJLKAndElecRotamerFunction.apply(flat, tensors, cut, w, disp)
        scores, idx, _ = _fused_rotamer_op(flat, tensors, cut, w, w.new_empty(0), disp)
        return scores, idx

    def iter_packing_dispatches(self, coords):
        ljlk = self.ljlk_module
        return _sm._iter_rotamer_dispatches(
            (coords.reshape(-1, 3), *ljlk.common_parameters),
            ljlk.term_parameters[2],
            self.block_neighbor_cutoff,
            _PACK_ROTAMER_BLOCK_PAIR_WINDOW,
        )

    def _iter_dispatch_windows(self, coords):
        win = _PACK_FUSED_ROTAMER_SCORE_WINDOW
        for disp in self.iter_packing_dispatches(coords):
            for b, c in packing_windows(disp.shape[1], win):
                yield disp[:, b : b + c]
            del disp

    def iter_packing_entries(self, coords, score_weights, *, topology_only):
        sw = score_weights.to(dtype=coords.dtype)
        na = None if topology_only else self._native_arguments(coords)
        empty = sw.new_empty(0)
        for idx in self._iter_dispatch_windows(coords):
            if topology_only:
                yield idx, empty
            else:
                scores, idx, _ = _fused_rotamer_op(*na, sw, empty, idx)
                yield idx, scores[0]
                del scores
            del idx


def _fused_rotamer_mod(mods):
    off = 0
    for i, a in enumerate(mods[:-1]):
        b = mods[i + 1]
        w1, w2 = getattr(a, "n_score_types", None), getattr(b, "n_score_types", None)
        if w1 is None or w2 is None:
            return None
        if (w1, w2) == _PAIR_WIDTHS and _is_ljlk_elec_pair(a, b, rotamers=True):
            if (f := _FusedLJLKAndElecRotamerModule(a, b)).is_compatible():
                return f, i, off
        off += w1
    return None


def _empty_sparse(dev):
    return (
        torch.zeros((3, 0), dtype=torch.int32, device=dev),
        torch.zeros(0, dtype=torch.float32, device=dev),
    )


class RotamerScoringModule(_RenderedTerms):
    """Rendered energy modules that build sparse rotamer-pair energy tables."""

    def __init__(
        self, weights: Tensor[torch.float32][:], term_modules: Sequence[torch.nn.Module]
    ):
        self._init_terms(weights.view(-1, 1, 1, 1), term_modules)
        f, fi, fo = _fused_rotamer_mod(self.term_modules) or (None, None, None)
        self._fused_ljlk_elec, self._fused_ljlk_elec_index = f, fi
        self._fused_ljlk_elec_weight_offset = fo
        n = len(self.term_modules)
        self._cpu_term_workers = _cpu_score_term_worker_count(n, weights.device)

    def _use_fused_ljlk_elec(self, coords: torch.Tensor) -> bool:
        f = self._fused_ljlk_elec
        return not (
            f is None
            or not f.is_compatible()
            or self.weights.requires_grad
            or _params_changed(self._score_parameters)
            or _global_score_hooks()
            or _score_module_has_custom_call(f.ljlk_module)
            or _score_module_has_custom_call(f.elec_module)
            or (coords.device.type == "mps" and _is_grad(coords))
        )

    def _execution_terms(self, use_fused):
        terms = [(t, None, False) for t in self.term_modules]
        if use_fused and (i := self._fused_ljlk_elec_index) is not None:
            wb, f = self._fused_ljlk_elec_weight_offset, self._fused_ljlk_elec
            w = self.weights[wb : wb + f.n_score_types, 0, 0, 0]
            terms[i : i + len(_PAIR_WIDTHS)] = [(f, w, True)]
        return terms

    @staticmethod
    def _compatible_dispatch(term, by_key, dev):
        cut = getattr(term, "block_neighbor_cutoff", None)
        key = getattr(term, "rotamer_dispatch_key", None)
        if (
            not getattr(term, "accepts_shared_dispatch", False)
            or key is None
            or cut is None
        ):
            return None
        cand = [
            (pc, idx)
            for pc, idx in by_key.get(key, ())
            if _rotamer_dispatch_cutoff_compatible(dev, pc, cut)
        ]
        return min(cand, key=lambda x: x[0])[1] if cand else None

    @staticmethod
    def _native_sparse_indices(idx: torch.Tensor) -> torch.Tensor:
        if idx.dtype == torch.int32:
            return idx
        if idx.dtype != torch.int64:
            raise TypeError("rotamer score indices must have dtype int32 or int64")
        if idx.numel() != 0:
            lo, hi = torch.aminmax(idx)
            if bool((lo < 0) | (hi > torch.iinfo(torch.int32).max)):
                raise OverflowError(
                    "rotamer score indices exceed the native int32 range"
                )
        return idx.to(torch.int32)

    def _yield_weighted(self, results):
        off = 0
        for term, (scores, idx), aw in results:
            n_sub = term.n_score_types if aw else scores.shape[0]
            idx = self._native_sparse_indices(idx)
            w = self.weights[off : off + n_sub, 0, 0, 0]
            vals = scores[0] if aw else _weighted_score_sum(w, scores)
            off += n_sub
            yield term, idx, vals
            del scores, idx, vals

    def _packing_term_results(self, term, coords, topology_only, can_share):
        if term.packing_score_iterator is not None:
            has_h = _global_score_hooks() or _score_module_has_custom_call(term)
            if topology_only or not has_h:
                yield from term.iter_packing_entries(
                    coords, topology_only=topology_only
                )
                return
            if getattr(term, "accepts_shared_dispatch", False):
                for _, idx in term.iter_packing_entries(coords, topology_only=True):
                    yield term(coords, idx)
                    del idx
                return
        if not can_share:
            yield term(coords)
            return
        for idx in self._fused_ljlk_elec._iter_dispatch_windows(coords):
            yield (None, idx) if topology_only else term(coords, idx)
            del idx

    def _iter_weighted_sparse_entries(
        self,
        coords: torch.Tensor,
        *,
        retain_shared_dispatch: bool = True,
        topology_only: bool = False,
    ):
        if not torch.is_grad_enabled() and coords.requires_grad:
            coords = coords.detach()
        use_f = self._use_fused_ljlk_elec(coords)
        exec_t, dev = self._execution_terms(use_f), coords.device.type
        if retain_shared_dispatch:
            by_key, results = {}, []
            for t, sw, aw in exec_t:
                sh = self._compatible_dispatch(t, by_key, dev)
                if aw:
                    res = t(coords, sw)
                elif sh is not None:
                    if dev == "mps" and sh.shape[1] > _PACK_FUSED_ROTAMER_SCORE_WINDOW:
                        _commit_mps()
                    res = t(coords, sh)
                else:
                    res = t(coords)
                key = getattr(t, "rotamer_dispatch_key", None)
                cut = getattr(t, "block_neighbor_cutoff", None)
                if key is not None and cut is not None:
                    by_key.setdefault(key, []).append((cut, res[1]))
                results.append((t, res, aw))
            yield from self._yield_weighted(results)
            return
        off, f = 0, self._fused_ljlk_elec
        fmap = (
            {}
            if f is None
            else {f.rotamer_dispatch_key: [(f.block_neighbor_cutoff, True)]}
        )
        for t, sw, aw in exec_t:
            off += t.n_score_types
            if aw:
                it = t.iter_packing_entries(coords, sw, topology_only=topology_only)
                for idx, vals in it:
                    yield t, idx, vals
                    del idx, vals
                continue
            can_sh = dev in ("cuda", "mps") and self._compatible_dispatch(t, fmap, dev)
            if topology_only and use_f and can_sh:
                continue
            w = self.weights[off - t.n_score_types : off, 0, 0, 0]
            empty = w.new_empty(0)
            it = self._packing_term_results(t, coords, topology_only, can_sh)
            for scores, idx in it:
                idx = self._native_sparse_indices(idx)
                vals = empty if topology_only else _weighted_score_sum(w, scores)
                del scores
                yield t, idx, vals
                del idx, vals

    def _weighted_entries_by_layout(self, coords: torch.Tensor):
        all_vals, all_idx, by_nnz = [], [], {}
        n_poses = n_rots = None
        diff = self._is_diff(coords, check_w=True)
        if self._cpu_term_workers >= 2 and not diff and not _openmp_place_cpus():
            exec_t = self._execution_terms(self._use_fused_ljlk_elec(coords))
            ex = _cpu_score_term_executor(self._cpu_term_workers, share_threads=False)
            ts, ws = [t for t, _, _ in exec_t], [w for _, w, _ in exec_t]
            res = _run_cpu(ex, ts, coords, ws=ws)
            entries = self._yield_weighted(
                (t, r, aw) for (t, _, aw), r in zip(exec_t, res)
            )
        else:
            entries = self._iter_weighted_sparse_entries(coords)
        min_b = _CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES
        for term, idx, vals in entries:
            li = next((i for i, p in enumerate(all_idx) if idx.is_set_to(p)), None)
            cmp = idx.device.type == "cpu" or idx.nbytes >= min_b
            if li is None and cmp:
                for i in by_nnz.get(idx.shape[1], ()):
                    if torch.equal(idx, all_idx[i]):
                        li = i
                        break
            if li is None:
                if cmp:
                    by_nnz.setdefault(idx.shape[1], []).append(len(all_idx))
                all_vals.append(vals)
                all_idx.append(idx)
            else:
                all_vals[li] = all_vals[li] + vals
            if n_poses is None:
                n_poses, n_rots = term.n_poses, term.n_rots
        return all_idx, all_vals, n_poses, n_rots

    def forward_sparse_entries(
        self, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        all_idx, all_vals, _, _ = self._weighted_entries_by_layout(coords)
        if not all_idx:
            return _empty_sparse(coords.device)
        return torch.cat(all_idx, dim=1), torch.cat(all_vals)

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        all_idx, all_vals, n_poses, n_rots = self._weighted_entries_by_layout(coords)
        if n_poses is None:
            return _sparse_coo(*_empty_sparse(coords.device), (0, 0, 0), True)
        assert n_rots is not None
        if coords.device.type == "cpu":
            c = _try_coalesce_cpu_rotamer_layouts(all_idx, all_vals, n_poses, n_rots)
            if c is not None:
                return c
        sz = (n_poses, n_rots, n_rots)
        return _sparse_coo(torch.cat(all_idx, 1), torch.cat(all_vals), sz, False)
