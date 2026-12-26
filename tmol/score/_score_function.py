from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
from dataclasses import dataclass
from functools import cache, partial
import itertools
import os
import sys
import threading
from typing import Callable, Self, Sequence, TypeVar
import weakref

import numpy
import torch
from torch.nn.modules import module as nn_module

from tmol._load_ext import _load_bridge
from tmol.database import ParameterDatabase
from tmol.score._energy_term import EnergyTerm
from tmol.score._mps_offload import (
    ROTAMER_SCORE_TYPES as _MPS_ROTAMER_SCORE_TYPES,
    WHOLE_POSE_SCORE_TYPES as _MPS_WHOLE_POSE_SCORE_TYPES,
    OffloadedRotamerScoringModule,
    OffloadedWholePoseScoringModule,
    OffloadPlan,
    _commit_mps,
    mps_offload_enabled,
)
from tmol.score._score_types import ScoreType
from tmol.score.common._cuda_graph import (
    capture_scoring_graphs,
    in_capture_guard,
    replay_scoring_graph,
)
from tmol.score.common._scoring_module import (
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
    _has_forward_ad_or_functorch,
    _iter_rotamer_dispatches,
    _parameter_versions,
    _parameters_changed,
    _reusable_setup,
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
    _normalized_movable_blocks_np,
    normalized_movable_blocks,
)

_PAIR_WIDTHS = tuple(len(TERM_CHANNELS[k]) for k in FUSED_PAIR_TERMS)
_WHOLE_POSE_CACHE_MAXSIZE = 16
_CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES = 16 * 1024 * 1024
_CPU_ROTAMER_SORTED_LAYOUT_MIN_NNZ = 4096
_MAX_CPU_SCORE_TERM_WORKERS = 4
_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS = 8192
_CUDA_PARALLEL_MIN_ELEMS = 20 * 1024
_CUDA_PARALLEL_GRAD_MIN_ELEMS = 100 * 1024
_CUDA_WF_MIN_SINGLE_ATOMS = 15_000
_CUDA_WF_MIN_BATCH_ATOMS = 2_000
_CUDA_WF_MIN_GRAD_ELEMS = 64 * 1024

_CPU_SCORE_TERM_EXECUTORS: dict[tuple[int, int | None], ThreadPoolExecutor] = {}
_CPU_SCORE_TERM_EXECUTOR_LOCK = threading.Lock()
_BOUND_WORKER_STARTS = itertools.count()
_CAP_CPU_SCORE_WORKER_THREADS = sys.platform != "darwin"
_UNSHARDED_PAIR_TERMS = (
    frozenset(("HBond", "LKBall")) if sys.platform == "darwin" else frozenset()
)
_MISSING_PARAM_DB_HINT = (
    " (if this pose contains prepared ligands or custom residue types, construct "
    "the score function with param_db=context.parameter_database)"
)
_MODULE_HOOK_ATTRS = (
    "_backward_pre_hooks _backward_hooks _forward_hooks _forward_hooks_with_kwargs "
    "_forward_hooks_always_called _forward_pre_hooks _forward_pre_hooks_with_kwargs "
    "_state_dict_hooks _state_dict_pre_hooks _load_state_dict_pre_hooks "
    "_load_state_dict_post_hooks"
).split()
_CONSTRAINT_TENSOR_ATTRS = (
    "constraint_function_inds constraint_atoms constraint_params "
    "constraint_num_unique_blocks constraint_unique_blocks"
).split()
_STOCK_POSE_MODULES = (TermWholePoseScoringModule, ZeroTermPoseScoringModule)
_CUDA_RESET_STATE = {
    "_cuda_term_streams": None,
    "_deferred_cuda_graph_mode": None,
    "_use_plan_cuda_graph": False,
    "_cuda_forward_graph_uses_fused_execution": False,
    "_cuda_forward_graph_uses_weighted_fusion": False,
}
_ScoreCallResult = TypeVar("_ScoreCallResult")


def _use_weighted_fused_score(
    coords: torch.Tensor,
    *,
    force_for_cuda_graph: bool = False,
    needs_gradient: bool | None = None,
) -> bool:
    """Select weighted native reduction without latency or stability regressions."""
    if force_for_cuda_graph:
        return True
    if coords.device.type == "mps":
        return False
    if needs_gradient is None:
        needs_gradient = torch.is_grad_enabled() and coords.requires_grad
    if coords.device.type == "cpu":
        return not needs_gradient or sys.platform != "darwin"
    if needs_gradient and coords.numel() >= _CUDA_WF_MIN_GRAD_ELEMS:
        return True
    limit = (
        _CUDA_WF_MIN_SINGLE_ATOMS if coords.shape[0] == 1 else _CUDA_WF_MIN_BATCH_ATOMS
    )
    return coords.shape[-2] >= limit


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
        libc = ctypes.CDLL(None)
        libc._dyld_image_count.restype = ctypes.c_uint32
        libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        libc._dyld_get_image_name.restype = ctypes.c_char_p
        paths = {
            os.fsdecode(libc._dyld_get_image_name(i))
            for i in range(libc._dyld_image_count())
        }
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
            os.sched_setaffinity(
                0, {ordered[-1 - next(_BOUND_WORKER_STARTS) % len(ordered)]}
            )
            os.sched_setaffinity(0, cpus)
        n_threads = 1
    if n_threads is not None:
        torch.get_num_threads()
        if (rt := _openmp_runtime()) is not None:
            rt.omp_set_num_threads(n_threads)


def _cpu_score_term_executor(
    n_workers: int, share_threads: bool = True
) -> ThreadPoolExecutor:
    n_thr = (
        max(1, torch.get_num_threads() // n_workers)
        if share_threads and _CAP_CPU_SCORE_WORKER_THREADS
        else None
    )
    key = (n_workers, n_thr)
    with _CPU_SCORE_TERM_EXECUTOR_LOCK:
        ex = _CPU_SCORE_TERM_EXECUTORS.get(key)
        if ex is None:
            ex = _CPU_SCORE_TERM_EXECUTORS[key] = ThreadPoolExecutor(
                max_workers=n_workers,
                thread_name_prefix="tmol-score",
                initializer=_init_cpu_score_worker,
                initargs=(n_thr,),
            )
        return ex


def _cpu_autocast_context():
    return (
        torch.is_autocast_enabled("cpu"),
        torch.get_autocast_dtype("cpu"),
        torch.is_autocast_cache_enabled(),
    )


def _cpu_score_term_worker_count(n_terms: int, device: torch.device) -> int:
    if device.type != "cpu":
        return 0
    return min(_MAX_CPU_SCORE_TERM_WORKERS, torch.get_num_threads(), n_terms)


def _reset_executors_after_fork() -> None:
    global _CPU_SCORE_TERM_EXECUTORS, _CPU_SCORE_TERM_EXECUTOR_LOCK
    _CPU_SCORE_TERM_EXECUTORS = {}
    _CPU_SCORE_TERM_EXECUTOR_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_executors_after_fork)


def _score_call_in_thread(
    call: Callable[..., _ScoreCallResult],
    coords: torch.Tensor,
    ctx: tuple[bool, bool, bool, torch.dtype, bool],
    nbrs: torch.Tensor | None = None,
    w: torch.Tensor | None = None,
) -> _ScoreCallResult:
    grad_en, inf_en, ac_en, ac_dt, ac_cache = ctx
    with (
        torch.inference_mode(inf_en),
        torch.set_grad_enabled(grad_en),
        torch.autocast("cpu", enabled=ac_en, dtype=ac_dt, cache_enabled=ac_cache),
    ):
        return call(coords, *(a for a in (nbrs, w) if a is not None))


def _submit_cpu_calls(ex, calls, coords, ctx=None, nbrs=None, weights=None):
    ctx = ctx or (
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        *_cpu_autocast_context(),
    )
    return [
        ex.submit(
            _score_call_in_thread,
            call,
            coords,
            ctx,
            nbrs if nbrs is not None and _has_cutoff(call) else None,
            None if weights is None else weights[i],
        )
        for i, call in enumerate(calls)
    ]


def _run_cpu_calls(ex, calls, coords, nbrs=None):
    return tuple(f.result() for f in _submit_cpu_calls(ex, calls, coords, nbrs=nbrs))


def _score_grad_in_thread(scores, coords, grad_scores, create_graph):
    if not scores.requires_grad:
        return None
    with torch.set_grad_enabled(create_graph):
        return torch.autograd.grad(
            scores, coords, grad_scores, True, create_graph, allow_unused=True
        )[0]


class _ParallelScoreTerms(torch.autograd.Function):
    """Run CPU term forwards concurrently with deterministic accumulation."""

    @staticmethod
    def forward(ctx, coords, nbrs, ex, mods, ac_ctx):
        futs = _submit_cpu_calls(ex, mods, coords, (True, False, *ac_ctx), nbrs)
        scores = tuple(f.result() for f in futs)
        ctx.term_edge = torch.autograd.graph.get_gradient_edge(coords)
        ctx.term_scores, ctx.term_sizes, ctx.ex = (
            scores,
            tuple(s.shape[0] for s in scores),
            ex,
        )
        ctx.par_bwd = coords.numel() >= _CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS
        return torch.cat(scores, dim=0).detach()

    @staticmethod
    def backward(ctx, grad_scores: torch.Tensor):
        cg, jobs, off = torch.is_grad_enabled(), [], sum(ctx.term_sizes)
        for ts, sz in zip(reversed(ctx.term_scores), reversed(ctx.term_sizes)):
            off -= sz
            jobs.append((ts, ctx.term_edge, grad_scores[off : off + sz], cg))
        if ctx.par_bwd:
            grads = [
                f.result()
                for f in [ctx.ex.submit(_score_grad_in_thread, *j) for j in jobs]
            ]
        else:
            grads = [_score_grad_in_thread(*j) for j in jobs]
        grad_coords, rt = None, _openmp_runtime()
        n_thr = torch.get_num_threads() if rt is not None else 0
        if rt is not None:
            rt.omp_set_num_threads(1)
        try:
            for g in grads:
                if g is not None:
                    grad_coords = g if grad_coords is None else grad_coords + g
        finally:
            if rt is not None:
                rt.omp_set_num_threads(n_thr)
        return grad_coords, None, None, None, None


def _try_coalesce_cpu_rotamer_layouts(
    indices: Sequence[torch.Tensor],
    values: Sequence[torch.Tensor],
    n_poses: int,
    n_rots: int,
) -> torch.Tensor | None:
    if len(indices) < 2:
        return None
    hi = max(range(len(indices)), key=lambda i: indices[i].shape[1])
    if indices[hi].shape[1] < _CPU_ROTAMER_SORTED_LAYOUT_MIN_NNZ:
        return None
    keys = [
        (x[0] * n_rots + x[1]) * n_rots + x[2]
        for lay in indices
        for x in (lay.to(torch.int64),)
    ]
    skeys, order = torch.sort(keys[hi])
    if skeys.numel() > 1 and bool(torch.any(skeys[1:] == skeys[:-1])):
        return None
    combined = values[hi][order].clone()
    for i, lk in enumerate(keys):
        if i == hi or lk.numel() == 0:
            continue
        pos = torch.searchsorted(skeys, lk)
        if bool(torch.any(pos == skeys.numel())) or not torch.equal(skeys[pos], lk):
            return None
        combined.index_add_(0, pos, values[i])
    return torch.sparse_coo_tensor(
        indices[hi][:, order],
        combined,
        size=(n_poses, n_rots, n_rots),
        is_coalesced=True,
        check_invariants=False,
        device=combined.device,
    )


def _weighted_score_sum(weights: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    return torch.matmul(weights.to(dtype=scores.dtype, device=scores.device), scores)


def _reduce_weighted_fused(
    lanes: torch.Tensor, weights: torch.Tensor, w_range: tuple[int, int]
) -> torch.Tensor:
    wb, we = w_range
    return _load_bridge().weighted_fused_score_sum(
        lanes, weights.to(dtype=lanes.dtype), wb, we - wb
    )[0]


def _has_cutoff(term) -> bool:
    return getattr(term, "block_neighbor_cutoff", None) is not None


def _score_module_has_custom_call(mod) -> bool:
    d = mod.__dict__
    return bool(
        mod._compiled_call_impl is not None
        or "_custom_score_term" in d
        or "forward" in d
        or mod._forward_pre_hooks
        or mod._forward_hooks
        or mod._backward_pre_hooks
        or mod._backward_hooks
    )


def _global_score_hooks() -> bool:
    return bool(
        nn_module._global_forward_pre_hooks
        or nn_module._global_forward_hooks
        or nn_module._global_backward_pre_hooks
        or nn_module._global_backward_hooks
    )


def _call_score_term(term, coords, nbrs=None, fused_w=None, *, flat_coords=None):
    if fused_w is not None:
        return term.forward(coords, nbrs, fused_w, flat_coords=flat_coords)
    if (
        flat_coords is not None
        and type(term) in (TermWholePoseScoringModule, _FusedLJLKAndElecWholePoseModule)
        and not _score_module_has_custom_call(term)
    ):
        return term.forward(coords, nbrs, flat_coords=flat_coords)
    return (
        term(coords, nbrs) if nbrs is not None and _has_cutoff(term) else term(coords)
    )


def _infer_coord_shape(term_modules: Sequence[torch.nn.Module]) -> torch.Size | None:
    """Infer expected [n_poses, max_n_atoms, 3] shape from stock pose term modules."""
    for term in term_modules:
        cp = getattr(term, "common_parameters", None)
        if cp is not None and len(cp) >= 4:
            n_poses, total = int(cp[3].shape[0]), int(cp[1].shape[0])
            if n_poses == 0:
                return torch.Size((0, 0, 3))
            if total % n_poses == 0:
                return torch.Size((n_poses, total // n_poses, 3))
    return None


def _constraint_param_snapshots_for(term_modules):
    snapshots = []
    seen: set[int] = set()
    for term in term_modules:
        for p in (
            *getattr(term, "term_parameters", ()),
            *getattr(term, "_static_tail_f32", ()),
        ):
            if (
                isinstance(p, ConstraintSet)
                and isinstance(p.constraint_params, torch.Tensor)
                and id(p) not in seen
            ):
                seen.add(id(p))
                snapshots.append(
                    (
                        p,
                        p.constraint_params,
                        (
                            None
                            if p.constraint_params.is_inference()
                            else p.constraint_params._version
                        ),
                    )
                )
    return tuple(snapshots)


class _RenderedTerms:
    """Own the score weights, coordinate contract, and term parameter tracking."""

    _expected_coord_shape: torch.Size | None = None

    @_reusable_setup
    def _init_weights(self, weights):
        self._weights = torch.nn.Parameter(
            weights.detach().clone(), requires_grad=False
        )

    def _init_terms(self, weights, term_modules, coord_shape=None):
        self._init_weights(weights)
        self.term_modules = tuple(term_modules)
        self._expected_coord_shape = (
            torch.Size(coord_shape)
            if coord_shape is not None
            else _infer_coord_shape(self.term_modules)
        )
        self._score_parameters = _parameter_versions(
            p.constraint_params if isinstance(p, ConstraintSet) else p
            for term in self.term_modules
            for p in (*term.parameters(), *getattr(term, "_static_tail_f32", ()))
        )
        self._constraint_param_snapshots = _constraint_param_snapshots_for(
            self.term_modules
        )
        self._score_param_items = tuple(self._score_parameters.items())

    def _validate_coords(self, coords: torch.Tensor) -> None:
        exp, dev = self._expected_coord_shape, self._weights.device
        if (
            isinstance(coords, torch.Tensor)
            and (coords.dtype is torch.float32 or coords.dtype is torch.float64)
            and (exp is None or coords.shape == exp)
            and coords.device == dev
        ):
            return
        if not isinstance(coords, torch.Tensor):
            raise TypeError(
                f"expected torch.Tensor coordinates, got {type(coords).__name__}"
            )
        if coords.dtype not in (torch.float32, torch.float64):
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

    def _has_custom_calls(self):
        return _global_score_hooks() or any(
            _score_module_has_custom_call(m) for m in self.term_modules
        )

    def _requires_eager_terms(self):
        return self._has_custom_calls() or any(
            v is None or p.requires_grad or p._version != v
            for p, v in self._score_param_items
        )

    @property
    def _has_trainable_term_parameters(self):
        return any(p.requires_grad for p in self._score_parameters) or any(
            cs.constraint_params.requires_grad
            for cs, _, _ in self._constraint_param_snapshots
        )

    def _constraint_params_changed(self) -> bool:
        for cs, orig, orig_ver in self._constraint_param_snapshots:
            live = cs.constraint_params
            if (
                live is not orig
                or orig_ver is None
                or live._version != orig_ver
                or live.requires_grad
            ):
                return True
        return False

    def _has_forward_ad_or_functorch_parameters(self) -> bool:
        return (
            _has_forward_ad_or_functorch(self.weights)
            or any(_has_forward_ad_or_functorch(p) for p in self._score_parameters)
            or any(
                _has_forward_ad_or_functorch(cs.constraint_params)
                for cs, _, _ in self._constraint_param_snapshots
            )
        )

    def _has_forward_ad_or_functorch_state(
        self, coords: torch.Tensor | None = None, *, frozen_offset=None
    ) -> bool:
        return (
            (coords is not None and _has_forward_ad_or_functorch(coords))
            or (
                frozen_offset is not None
                and _has_forward_ad_or_functorch(frozen_offset)
            )
            or self._has_forward_ad_or_functorch_parameters()
        )


class _SharedBlockNeighbors:
    """Build one neighbor list for active pair terms or a movable subset."""

    def _init_shared_block_neighbors(self):
        self._shared_neighbor_term_indices = tuple(
            i for i, t in enumerate(self.term_modules) if _has_cutoff(t)
        )
        self._shared_neighbor_cutoff = max(
            (
                self.term_modules[i].block_neighbor_cutoff
                for i in self._shared_neighbor_term_indices
            ),
            default=None,
        )

    def _shares_block_neighbors(self) -> bool:
        n = len(self._shared_neighbor_term_indices)
        return n >= 2 or (self.movable_blocks is not None and n > 0)

    def _build_shared_block_neighbors(self, coords: torch.Tensor):
        if not self._shares_block_neighbors():
            return None
        first = self.term_modules[self._shared_neighbor_term_indices[0]]
        return first.build_compact_block_neighbors(
            coords, self._shared_neighbor_cutoff, movable_blocks=self.movable_blocks
        )


def _uses_registered_op(mod, key, *, rotamers=False) -> bool:
    ops = EnergyTerm._registered_term_class(key)._prepared_kernels()
    return getattr(mod, "term_score_poses", None) == (
        ops.rotamer if rotamers else ops.pose
    )


def _is_ljlk_elec_pair(first, second, *, rotamers=False) -> bool:
    for mod, key, name in zip((first, second), FUSED_PAIR_TERMS, FUSED_PAIR_NAMES):
        if (
            getattr(mod, "classname", None) != name
            or not _has_cutoff(mod)
            or not _uses_registered_op(mod, key, rotamers=rotamers)
        ):
            return False
    return not any(p.requires_grad for t in (first, second) for p in t.parameters())


class _RenderedTopology:
    """Track original index tensors without retaining the pose or coordinates."""

    def __init__(self, pose, *, distances=()):
        self.palette = weakref.ref(pose.packed_block_types)
        self.shape, self.device = pose.coords.shape, pose.coords.device
        version = pose._backend().array_version
        self.indices = {}
        for name in (
            "block_type_ind",
            "block_coord_offset",
            "inter_residue_connections",
            *distances,
        ):
            idx = getattr(pose, name)
            ver = version(idx)
            cpu = (
                ver is not None
                and isinstance(idx, torch.Tensor)
                and idx.device.type == "cpu"
            )
            self.indices[name] = (idx, ver, idx.detach().clone() if cpu else None)

    def matches(self, pose) -> bool:
        if (
            self.palette() is not pose.packed_block_types
            or self.shape != pose.coords.shape
            or self.device != pose.coords.device
        ):
            return False
        for name, (old, ver, snap) in self.indices.items():
            if ver is None or old._version != ver:
                return False
            new, ref = getattr(pose, name), (old if snap is None else snap)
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
        snaps = []
        for name in _CONSTRAINT_TENSOR_ATTRS:
            t = getattr(cs, name)
            if (
                not isinstance(t, torch.Tensor)
                or t.is_inference()
                or t.requires_grad
                or _has_forward_ad_or_functorch(t)
            ):
                self.tensors, self.valid = (), False
                return
            snaps.append((t, t._version, t.detach().clone()))
        self.tensors, self.valid = tuple(snaps), True

    def matches(self, cs: ConstraintSet | None) -> bool:
        if not self.valid or cs is not self.constraint_set:
            return False
        cur = tuple(cs.constraint_functions)
        if len(cur) != len(self.functions) or any(
            a is not b for a, b in zip(cur, self.functions)
        ):
            return False
        return all(
            getattr(cs, name) is t
            and not t.requires_grad
            and t._version == v
            and not _has_forward_ad_or_functorch(t)
            and torch.equal(t.detach(), s)
            for name, (t, v, s) in zip(_CONSTRAINT_TENSOR_ATTRS, self.tensors)
        )


def _real_block_atom_indices(pose_stack: PoseStack) -> torch.Tensor:
    max_ba, dev = int(pose_stack.packed_block_types.max_n_atoms), pose_stack.device
    if max_ba == 0:
        return torch.empty((0,), dtype=torch.int64, device=dev)
    n_poses, max_pa = pose_stack.coords.shape[:2]
    n_atoms = torch.where(
        pose_stack.block_type_ind.to(device=dev) >= 0,
        pose_stack.n_ats_per_block.to(dtype=torch.int64, device=dev),
        0,
    )
    local = torch.arange(max_ba, device=dev, dtype=torch.int64)
    pbase = torch.arange(n_poses, device=dev, dtype=torch.int64)[:, None] * max_pa
    fbase = pose_stack.block_coord_offset.to(dtype=torch.int64, device=dev) + pbase
    return (fbase[..., None] + local)[local < n_atoms[..., None]]


def _select_coords(coords: torch.Tensor, idx: torch.Tensor | None):
    if idx is None or idx.numel() == 0:
        return None
    return coords.detach().reshape(-1, 3).index_select(0, idx)


def _override_snapshot(terms) -> tuple:
    return tuple(
        (type(t), t.value_source()) for t in terms if hasattr(t, "value_source")
    )


def _live_term_param_versions(terms) -> dict:
    return _parameter_versions(
        v
        for t in terms
        if (gp := getattr(t, "global_params", None)) is not None
        and (d := getattr(gp, "__dict__", None)) is not None
        for v in d.values()
        if isinstance(v, torch.Tensor) and v.is_floating_point()
    )


@dataclass(slots=True)
class _CachedWholePose:
    """Topology-validated cached template for repeated whole-pose rendering."""

    topology: _RenderedTopology
    template: "WholePoseScoringModule"
    override_snapshot: tuple
    live_term_versions: dict
    charge_overrides: tuple
    constraint_snapshot: _ConstraintSnapshot | None = None
    full_template: "WholePoseScoringModule | None" = None
    term_offsets: torch.Tensor | None = None
    coord_indices: torch.Tensor | None = None
    cached_coords: torch.Tensor | None = None

    def matches(self, pose_stack, terms, cs, charge_overrides) -> bool:
        cs_ok = (self.constraint_snapshot is None and cs is None) or (
            self.constraint_snapshot is not None
            and self.constraint_snapshot.matches(cs)
        )
        return (
            cs_ok
            and self.topology.matches(pose_stack)
            and not _parameters_changed(self.template._score_parameters)
            and not _parameters_changed(self.live_term_versions)
            and self.override_snapshot == _override_snapshot(terms)
            and self.charge_overrides == charge_overrides
        )

    def _store_offset(self, off: torch.Tensor, sel: torch.Tensor | None) -> None:
        if bool(torch.isfinite(off).all()):
            self.term_offsets = off.detach().clone()
            self.cached_coords = None if sel is None else sel.clone()
        else:
            self.term_offsets = self.cached_coords = None

    def materialize(self, weights: torch.Tensor, coords: torch.Tensor, isolate=True):
        cloned = _clone_whole_pose_module(self.template, weights, isolate)
        if self.full_template is None:
            return cloned
        sel = _select_coords(coords, self.coord_indices)
        if self.term_offsets is not None and (
            sel is None
            or (self.cached_coords is not None and torch.equal(sel, self.cached_coords))
        ):
            return FrozenContextScoringModule(cloned, self.term_offsets.clone())
        with torch.no_grad():
            det = coords.detach()
            off = self.full_template.unweighted_scores(det) - cloned.unweighted_scores(
                det
            )
        self._store_offset(off, sel)
        return FrozenContextScoringModule(cloned, off.clone())


def _clone_nn_module_shell(src: torch.nn.Module) -> tuple[torch.nn.Module, dict]:
    dst, d = object.__new__(type(src)), src.__dict__.copy()
    for k in ("_parameters", "_buffers", "_non_persistent_buffers_set", "_modules"):
        d[k] = d[k].copy()
    for k in _MODULE_HOOK_ATTRS:
        d[k] = OrderedDict()
    object.__setattr__(dst, "__dict__", d)
    return dst, d


_SHARED_PARAM_DB_TERMS = frozenset({"BackboneTorsion", "CartBonded", "Dunbrack"})
_EXPORT_STATE = threading.local()


def _clone_term_module(src, movable_blocks=None, isolate=True, in_inf=False):
    dst, d = _clone_nn_module_shell(src)
    if type(src) is not TermWholePoseScoringModule:
        return dst
    if (plan := src.__dict__.get("_clone_plan")) is None:
        slot = getattr(src, "_movable_blocks_slot", None)
        tp = src.term_parameters
        floats = tuple(
            i
            for i, p in enumerate(tp)
            if i != slot and isinstance(p, torch.nn.Parameter) and p.is_floating_point()
        )
        c_idx = tuple(
            i for i, p in enumerate(tp) if i != slot and isinstance(p, ConstraintSet)
        )
        plan = src.__dict__["_clone_plan"] = (
            slot,
            src.classname not in _SHARED_PARAM_DB_TERMS,
            floats,
            c_idx,
            any(tp[i].is_inference() for i in floats),
        )
    slot, clone_data, float_indices, constraint_indices, has_inf = plan
    do_clone, inf = clone_data and isolate, in_inf or has_inf
    params, versions = list(src.term_parameters), {}
    mk, param_cls = torch.Tensor._make_subclass, torch.nn.Parameter
    if slot is not None:
        mdata = params[slot].data.clone() if movable_blocks is None else movable_blocks
        params[slot] = mk(param_cls, mdata, False)
    for idx in float_indices:
        p = params[idx]
        params[idx] = w = mk(param_cls, p.clone() if do_clone else p, False)
        versions[w] = (
            0
            if do_clone and not inf
            else (None if inf and w.is_inference() else p._version)
        )
    for idx in constraint_indices:
        cp = params[idx].constraint_params
        if isinstance(cp, torch.Tensor) and cp.is_floating_point():
            versions[cp] = None if cp.is_inference() else cp._version
    # Write directly into dst.__dict__ to bypass nn.Module.__setattr__ overhead.
    d.update(
        term_parameters=params,
        _static_tail_f32=(*src.common_parameters, *params, False),
        _static_tail_f64=None,
        _parameter_versions=versions,
    )
    return dst


def _clone_whole_pose_module(template, weights: torch.Tensor, isolate=True):
    in_inf, mb = torch.is_inference_mode_enabled(), template.movable_blocks
    mask = None if mb is None else mb.detach().to(torch.int32).clone()
    cmap, cterms, sparams = {}, [], {}
    for term in template.term_modules:
        c = _clone_term_module(term, mask, isolate, in_inf)
        cmap[id(term)] = c
        cterms.append(c)
        if vers := c.__dict__.get("_parameter_versions"):
            sparams.update(vers)
    cexec = []
    for mod in template._execution_modules:
        if type(mod) is _FusedLJLKAndElecWholePoseModule:
            c, _ = _clone_nn_module_shell(mod)
            c._modules["ljlk_module"] = cmap[id(mod.ljlk_module)]
            c._modules["elec_module"] = cmap[id(mod.elec_module)]
            cexec.append(c)
        else:
            cexec.append(cmap[id(mod)])
    dst, d = object.__new__(type(template)), template.__dict__.copy()
    d.update(
        _CUDA_RESET_STATE,
        _weights=torch.Tensor._make_subclass(
            torch.nn.Parameter, weights.unsqueeze(1).detach().clone(), False
        ),
        term_modules=tuple(cterms),
        _execution_modules=tuple(cexec),
        _score_parameters=sparams,
        _score_param_items=tuple(sparams.items()),
        _constraint_param_snapshots=(
            _constraint_param_snapshots_for(cterms)
            if template._constraint_param_snapshots
            else ()
        ),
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
        self.cache: OrderedDict[tuple, _CachedWholePose] = OrderedDict()
        self.pbt = self.versions = self.bt_ids = None
        self.ann_names = ann_names
        self.token = object()


class ScoreFunction(ScoreTermLifecycle):
    """Weighted collection of energy terms rendered for a pose topology."""

    _score_type = ScoreType

    @_reusable_setup
    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        self._weights = torch.zeros(
            (ScoreType.n_score_types.value,), dtype=torch.float32, device=device
        )
        super().__init__(param_db)
        self._trainable_weights = {}
        self._weights_tensor = self._weight_indices_tensor = None
        self._device = device
        self._synced_options = {}
        self._render_state = _RenderCacheState()

    device = property(
        lambda self: self._device, doc="Device holding the score weights."
    )
    _whole_pose_cache = property(lambda self: self._render_state.cache)

    def _sync_options(self) -> None:
        opts = self.term_options
        if not (opts or self._synced_options):
            return
        try:
            if opts == self._synced_options:
                return
        except Exception:
            pass
        self._synced_options = copy.deepcopy(opts) if opts else {}
        self._options_version += 1
        self._render_state = _RenderCacheState(self._render_state.ann_names)

    @_reusable_setup
    def _clone_weights(self):
        if type(self) is ScoreFunction:
            cloned = object.__new__(ScoreFunction)
            cloned.__dict__ = self.__dict__.copy()
            cloned._by_body = None
        else:
            cloned = type(self)(self._param_db, device=self._device)
        cloned._weights = self._weights.clone()
        wt = self._weights_tensor
        cloned._weights_tensor = (
            None if self._trainable_weights or wt is None else wt.clone()
        )
        cloned._trainable_weights = {
            ch: w.clone() for ch, w in self._trainable_weights.items()
        }
        return cloned

    @_reusable_setup
    def clone(self) -> Self:
        """Copy the score configuration while sharing immutable prepared data."""
        self._sync_options()
        terms, channels = self._ordered_terms()
        all_stock = all(getattr(t, "_is_stock", False) for t in terms)
        cloned = self._clone_weights()
        cloned._options_version, cloned._terms_version = (
            self._options_version,
            self._terms_version,
        )
        cloned._retain_zero_weight_terms = self._retain_zero_weight_terms
        cloned._weight_indices_tensor = self._weight_indices_tensor
        opts = self.term_options
        cloned._render_state = (
            self._render_state if all_stock and not opts else _RenderCacheState()
        )
        cloned.term_options = copy.deepcopy(opts) if opts else {}
        cloned._synced_options = copy.deepcopy(opts) if opts else {}
        copied = {}
        for term in terms:
            if not all_stock:
                other = copy.copy(term)
            elif hasattr(cls := type(term), "__copy__"):
                other = term.__copy__()
            else:
                other = object.__new__(cls)
                other.__dict__ = term.__dict__.copy()
            if hasattr(term, "_preparations"):
                other._preparations = term._preparations.copy()
            copied[id(term)] = other
        cloned._by_channel = [
            None if e is None else (copied[id(e[0])], e[1]) for e in self._by_channel
        ]
        cloned._ordered = ([copied[id(t)] for t in terms], list(channels))
        return cloned

    def set_options(self, options: dict) -> None:
        """Replace all term options for the next render."""
        super().set_options(options)
        self._synced_options = copy.deepcopy(options) if options else {}
        self._render_state = _RenderCacheState(self._render_state.ann_names)

    def _prepare_weight(self, weight):
        dtype = self._weights.dtype
        if isinstance(weight, torch.Tensor):
            weight = weight.reshape(()).to(dtype=dtype)
            return weight, weight.item()
        val = (
            ctypes.c_float(weight).value
            if dtype == torch.float32
            else torch.as_tensor(weight, dtype=dtype, device="cpu").item()
        )
        return val, val

    def _store_weight(self, channel, weight):
        # In-place assignment of a trainable scalar retains a single-use CopySlices graph.
        if (
            isinstance(weight, torch.Tensor)
            and weight.requires_grad
            and torch.is_grad_enabled()
        ):
            self._trainable_weights[channel] = weight.to(self._device, copy=True)
        else:
            self._trainable_weights.pop(channel, None)
            self._weights[channel.value] = weight
        self._weights_tensor = None

    def _read_weight(self, channel):
        return self._trainable_weights.get(channel, self._weights[channel.value])

    @_reusable_setup
    def _create_term_for_score_type(self, st):
        from tmol.score.terms import ScoreTermFactory

        return ScoreTermFactory.create_term_for_score_type(
            st, self._param_db, device=self._device
        )

    def _term_membership_changed(self):
        self._weights_tensor = self._weight_indices_tensor = None
        self._render_state = _RenderCacheState(self._render_state.ann_names)

    @staticmethod
    def _render_terms(terms, render_fn):
        mods = []
        for term in terms:
            m = render_fn(term)
            m.n_score_types = len(term.score_types())
            if not getattr(term, "_is_stock", False):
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

    @_reusable_setup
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
        isolate = not getattr(_EXPORT_STATE, "readonly", False)
        pose_stack = self._prepare_pose(pose_stack)
        pbt, coords = pose_stack.packed_block_types, pose_stack.coords
        dev = coords.device
        plan = (
            None
            if cuda_graph or not _allow_mps_offload
            else self._mps_offload_plan(pose_stack, _MPS_WHOLE_POSE_SCORE_TYPES)
        )
        mask_np = _normalized_movable_blocks_np(pose_stack, movable_blocks)
        mask = (
            None
            if mask_np is None
            else torch.as_tensor(mask_np, device=dev, dtype=torch.int32)
        )
        terms, cs = self.all_terms(), pose_stack.get_constraint_set()
        eff_cs = (
            cs
            if cs is not None
            and any(ScoreType.constraint in t.score_types() for t in terms)
            else None
        )
        cache_key = charge_overrides = None
        cache = self._whole_pose_cache
        if (
            not (cuda_graph or plan or self._trainable_weights or _global_score_hooks())
            and dev.type in ("cpu", "cuda")
            and all(getattr(t, "_is_stock", False) for t in terms)
        ):
            charge_overrides = charge_override_settings(pbt.active_block_types)
            rf = mask is not None and bool(include_frozen_energy)
            mkey = (
                None
                if mask_np is None
                else (mask_np.shape, numpy.packbits(mask_np != 0).tobytes())
            )
            cache_key = (
                id(pbt),
                id(pose_stack.block_type_ind),
                coords.shape,
                dev,
                self._terms_version,
                self._options_version,
                torch.get_num_threads() if dev.type == "cpu" else 0,
                None if eff_cs is None else id(eff_cs),
                mkey,
                rf,
                coords.dtype if rf else None,
            )
            if (entry := cache.get(cache_key)) is not None:
                if entry.matches(pose_stack, terms, eff_cs, charge_overrides):
                    cache.move_to_end(cache_key)
                    return entry.materialize(self.weights_tensor(), coords, isolate)
                cache.pop(cache_key, None)

        mods = self._render_terms(
            terms, lambda t: t.render_whole_pose_scoring_module(pose_stack)
        )
        scorer, unmasked_tpl = _whole_pose_module(
            self.weights_tensor(),
            mods,
            pose_stack,
            mask,
            include_frozen_energy,
            return_unmasked=cache_key is not None,
        )
        is_frozen = type(scorer) is FrozenContextScoringModule
        base, topo = (scorer._masked if is_frozen else scorer), None
        if dev.type in ("cpu", "cuda"):
            dists = (
                ("near_blocks", "bondsep") if base._shared_neighbor_term_indices else ()
            )
            topo = _RenderedTopology(pose_stack, distances=dists)
            if mask is None:
                scorer._rendered_topology = topo
        if plan is not None and not scorer._has_trainable_term_parameters:
            scorer = _offload_whole_pose(plan, terms, scorer)
        elif cuda_graph:
            scorer.enable_cuda_graphs(
                coords, mode="both" if cuda_graph is True else cuda_graph
            )
        if mask is None and self._param_db is not None:
            scorer._param_db_ref = weakref.ref(self._param_db)
        cs_snap = None if eff_cs is None else _ConstraintSnapshot(eff_cs)
        if (
            cache_key is not None
            and topo is not None
            and (cs_snap is None or cs_snap.valid)
            and type(base) is WholePoseScoringModule
            and not base._has_trainable_term_parameters
            and all(type(m) in _STOCK_POSE_MODULES for m in base.term_modules)
        ):
            c_idx = _real_block_atom_indices(pose_stack) if is_frozen else None
            entry = _CachedWholePose(
                topo,
                base,
                _override_snapshot(terms),
                _live_term_param_versions(terms),
                charge_overrides,
                cs_snap,
                unmasked_tpl if is_frozen else None,
                coord_indices=c_idx,
            )
            r_off = scorer._term_offsets.detach() if is_frozen else None
            if is_frozen:
                entry._store_offset(r_off, _select_coords(coords, c_idx))
            cache[cache_key] = entry
            if len(cache) > _WHOLE_POSE_CACHE_MAXSIZE:
                cache.popitem(last=False)
            cloned = _clone_whole_pose_module(base, self.weights_tensor(), isolate)
            if is_frozen:
                return FrozenContextScoringModule(cloned, r_off.clone())
            return cloned
        return scorer

    @_reusable_setup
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
        pose_stack = self._prepare_pose(pose_stack)
        mods = self._render_terms(
            self.all_terms(),
            lambda t: t.render_block_pair_scoring_module(
                pose_stack, interaction_only=interaction_only
            ),
        )
        mask = normalized_movable_blocks(pose_stack, movable_blocks)
        _declare_movable_blocks(mods, mask)
        mod = BlockPairScoringModule(
            self.weights_tensor(), mods, mask, max_n_blocks=pose_stack.max_n_blocks
        )
        mod._expected_coord_shape = pose_stack.coords.shape
        if (
            interaction_only
            and pose_stack.device.type == "cuda"
            and mod._active_term_modules
        ):
            lanes = [
                i
                for i, o in enumerate(m for m in mods for _ in range(m.n_score_types))
                if not isinstance(o, ZeroTermPoseScoringModule)
            ]
            if len(lanes) < mod.weights.shape[0]:
                mod._interaction_lanes = torch.tensor(lanes, device="cpu").to(
                    pose_stack.device, non_blocking=True
                )
        return mod

    @_reusable_setup
    def render_rotamer_scoring_module(
        self,
        pose_stack: PoseStack,
        rotamer_set: RotamerSet,
        *,
        _allow_mps_offload: bool = True,
    ) -> "RotamerScoringModule":
        """Render a weighted sparse COO scorer for candidate conformers."""
        pose_stack = self._prepare_pose(pose_stack)
        plan = (
            self._mps_offload_plan(
                pose_stack, _MPS_ROTAMER_SCORE_TYPES, rotamer_set=rotamer_set
            )
            if _allow_mps_offload
            else None
        )
        terms = self.all_terms()
        mods = self._render_terms(
            terms, lambda t: t.render_rotamer_scoring_module(pose_stack, rotamer_set)
        )
        w = self.weights_tensor()
        cpu = RotamerScoringModule(w, mods)
        if plan is None or cpu._has_trainable_term_parameters:
            return cpu
        host, gpu = plan.split_modules(terms, mods)
        return OffloadedRotamerScoringModule(
            plan,
            cpu,
            RotamerScoringModule(w[plan.host_lanes], host) if host else None,
            RotamerScoringModule(w[plan.gpu_lanes].to("mps"), gpu),
        )

    def _mps_offload_plan(self, pose_stack, offloadable, *, rotamer_set=None):
        if (
            self._device.type != "cpu"
            or pose_stack.device.type != "cpu"
            or self._trainable_weights
            or not mps_offload_enabled()
            or _global_score_hooks()
            or pose_stack.coords.dtype == torch.float64
            or (rotamer_set is not None and rotamer_set.coords.dtype == torch.float64)
        ):
            return None
        return OffloadPlan.for_terms(self.all_terms(), offloadable)

    @_reusable_setup
    def pre_work_initialization(self, pose_stack: PoseStack) -> None:
        """Prepare active terms for the pose, reusing compatible block annotations."""
        _check_same_device(("pose_stack", pose_stack), ("score function", self))
        self._sync_options()
        terms, pbt = self.configured_terms(), pose_stack.packed_block_types
        vers, st = (self._terms_version, self._options_version), self._render_state
        prev, same_tok = st.pbt, getattr(st.pbt, "_score_setup_token", None) is st.token
        try:
            if not (pbt is prev and vers == st.versions and same_tok):
                bt_ids = tuple(id(bt) for bt in pbt.active_block_types)
                if (
                    prev is not None
                    and same_tok
                    and vers == st.versions
                    and bt_ids == st.bt_ids
                ):
                    for name in st.ann_names:
                        setattr(pbt, name, getattr(prev, name))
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
                }
                ann.update(n for n in st.ann_names if hasattr(pbt, n))
                st.ann_names, st.bt_ids, st.pbt, st.versions = (
                    tuple(sorted(ann)),
                    bt_ids,
                    pbt,
                    vers,
                )
                pbt._score_setup_token = st.token
            for term in terms:
                term.setup_poses(pose_stack)
        except KeyError as exc:
            msg = (
                exc.args[0]
                if len(exc.args) == 1 and isinstance(exc.args[0], str)
                else str(exc)
            )
            if "param_db=" not in msg:
                raise KeyError(f"{msg}{_MISSING_PARAM_DB_HINT}") from exc
            raise

    @_reusable_setup
    def weights_tensor(self) -> Tensor[torch.float32][:]:
        """Return active weights in kernel order, with fresh edges for autograd."""
        if self._weights_tensor is None:
            channels = self.all_score_types()
            if self._trainable_weights and channels:
                return torch.stack([self._read_weight(st) for st in channels])
            if self._weight_indices_tensor is None:
                self._weight_indices_tensor = torch.tensor(
                    [st.value for st in channels],
                    dtype=torch.int64,
                    device=self._device,
                )
            self._weights_tensor = self._weights[self._weight_indices_tensor]
        return self._weights_tensor

    @classmethod
    def from_sfxn_file(
        cls,
        path: str | os.PathLike[str],
        param_db: ParameterDatabase,
        *,
        device: torch.device | None = None,
    ) -> "ScoreFunction":
        """Read a YAML ``.sfxn`` file with ``version``, ``weights`` and ``options``."""
        return cls(param_db, device=device)._load_weights(path)


def _ljlk_elec_native_arguments(ljlk, elec, coords, flat_coords=None):
    ltail = ljlk._static_tail_for_coords(coords)
    etail = elec._static_tail_for_coords(coords)
    nc = len(ljlk.common_parameters)
    lp, ep = ltail[nc:-1], etail[len(elec.common_parameters) : -1]
    return (
        coords.flatten(0, -2) if flat_coords is None else flat_coords,
        [*ltail[: nc - 1], *lp[:3], *ljlk_elec_payload(lp, ep)],
    )


class _FusedLJLKAndElecWholePoseModule(torch.nn.Module):
    """Internal execution group retaining four independent score lanes."""

    def __init__(self, ljlk_module, elec_module):
        super().__init__()
        self.ljlk_module, self.elec_module = ljlk_module, elec_module
        self.classname = "+".join(FUSED_PAIR_NAMES)
        self.block_neighbor_cutoff = max(
            ljlk_module.block_neighbor_cutoff, elec_module.block_neighbor_cutoff
        )
        self.n_score_types = ljlk_module.n_score_types + elec_module.n_score_types
        bt = ljlk_module.common_parameters[3]
        self.n_valid_rots = (
            int((bt >= 0).sum().item()) if bt.is_cuda and bt.numel() >= 1024 else -1
        )

    def build_compact_block_neighbors(self, coords, reach, movable_blocks=None):
        return self.ljlk_module.build_compact_block_neighbors(
            coords, reach, movable_blocks
        )

    def forward(self, coords, nbrs=None, score_weights=None, *, flat_coords=None):
        if nbrs is None or coords.device.type == "mps":
            return torch.cat(
                (self.ljlk_module(coords, nbrs), self.elec_module(coords, nbrs)), dim=0
            )
        flat, tensors = _ljlk_elec_native_arguments(
            self.ljlk_module, self.elec_module, coords, flat_coords
        )
        tensors.append(nbrs)
        weighted = score_weights is not None
        w = score_weights.to(dtype=coords.dtype) if weighted else coords.new_empty(0)
        return _load_bridge().ljlk_elec_pose_score(
            flat, tensors, w, weighted, self.n_valid_rots
        )[0]


def _whole_pose_execution_modules(term_modules):
    out, i, fi, wr, off, typed = [], 0, None, None, 0, True
    while i < len(term_modules):
        if i + 1 < len(term_modules) and _is_ljlk_elec_pair(
            term_modules[i], term_modules[i + 1]
        ):
            m = _FusedLJLKAndElecWholePoseModule(term_modules[i], term_modules[i + 1])
            if fi is None:
                fi = len(out)
                wr = (off, off + m.n_score_types) if typed else None
            i += 2
        else:
            m, i = term_modules[i], i + 1
        out.append(m)
        if hasattr(m, "n_score_types"):
            off += m.n_score_types
        else:
            typed = False
    return tuple(out), fi, wr


def _eval_serial_lanes(mods, coords, nbrs, fi=None, fused_w=None, *, flat=None):
    return torch.cat(
        [
            _call_score_term(
                m, coords, nbrs, fused_w if i == fi else None, flat_coords=flat
            )
            for i, m in enumerate(mods)
        ],
        dim=0,
    )


def _can_capture_score_term(term) -> bool:
    if _score_module_has_custom_call(term):
        return False
    if type(term) is _FusedLJLKAndElecWholePoseModule:
        return True
    if type(term) is not TermWholePoseScoringModule:
        return False
    spec = NATIVE_SCORES.get(key := TERM_KEY_BY_NAME.get(term.classname))
    return (
        spec is not None and spec.family != "lk_ball" and _uses_registered_op(term, key)
    )


class _WholePoseScore(torch.autograd.Function):
    """Share one autograd context and reduction for precomputed term derivatives."""

    @staticmethod
    def forward(ctx, coords, total, scorer, capture):
        ctx.offsets = capture.offsets
        ctx.shape = coords.shape
        ctx.native = scorer._native_score_gradient
        ctx.save_for_backward(scorer.weights, *capture.derivatives)
        return total.detach()

    @staticmethod
    def backward(ctx, upstream):
        weights, *derivs = ctx.saved_tensors
        if derivs and upstream.is_cuda and not torch.is_grad_enabled():
            g = ctx.native(derivs, ctx.offsets, weights, upstream).reshape(ctx.shape)
            return g, upstream, None, None
        grad = None
        for off, d in reversed(list(zip(ctx.offsets, derivs))):
            ch = d.shape[0]
            w = d.reshape(ch, *ctx.shape) * (
                (weights[off : off + ch] * upstream)[:, :, None, None]
            )
            c = w[0] if ch == 1 else w.sum(0)
            grad = c if grad is None else grad + c
        return grad, upstream, None, None


def _declare_movable_blocks(term_modules, mask) -> torch.Tensor | None:
    if mask is None:
        return None
    val = mask.detach().to(torch.int32).clone()
    for m in term_modules:
        if (slot := getattr(m, "_movable_blocks_slot", None)) is not None:
            m.term_parameters[slot] = torch.nn.Parameter(val, requires_grad=False)
            m._build_static_tails(bool(m._static_tail_f32[-1]))
    return val


def _empty_score_lanes(coords, *dims):
    return coords[:0].reshape(0, coords.shape[0], *dims).clone()


def _whole_pose_module(
    weights,
    term_modules,
    pose_stack,
    mask,
    include_frozen=True,
    *,
    return_unmasked=False,
):
    restore = mask is not None and include_frozen
    unmasked_tpl, cshape = None, pose_stack.coords.shape
    if restore:
        unmasked = WholePoseScoringModule(weights, term_modules)
        unmasked._expected_coord_shape = cshape
        if (
            return_unmasked
            and not unmasked._has_trainable_term_parameters
            and all(type(m) in _STOCK_POSE_MODULES for m in term_modules)
        ):
            unmasked_tpl = _clone_whole_pose_module(unmasked, weights)
        with torch.no_grad():
            coords = pose_stack.coords.detach()
            ref = unmasked.unweighted_scores(coords)
    owned = _declare_movable_blocks(term_modules, mask)
    masked = WholePoseScoringModule(weights, term_modules, movable_blocks=owned)
    masked._expected_coord_shape = cshape
    if not restore:
        return masked, None
    with torch.no_grad():
        offset = ref - masked.unweighted_scores(coords)
    return FrozenContextScoringModule(masked, offset), unmasked_tpl


def _offload_whole_pose(plan, terms, cpu):
    host, gpu = plan.split_modules(terms, cpu.term_modules)

    def part(mods, lanes, dev):
        m = cpu.movable_blocks
        s = WholePoseScoringModule(
            cpu.weights[lanes, 0].to(dev),
            mods,
            movable_blocks=None if m is None else m.to(dev),
        )
        s._expected_coord_shape = cpu._expected_coord_shape
        if isinstance(cpu, FrozenContextScoringModule):
            return FrozenContextScoringModule(s, cpu._term_offsets[lanes].to(dev))
        return s

    return OffloadedWholePoseScoringModule(
        plan,
        cpu,
        part(host, plan.host_lanes, "cpu") if host else None,
        part(gpu, plan.gpu_lanes, "mps"),
    )


class _WholePoseValueAndGrad:
    """Direct scoring for both ordinary and frozen-context whole-pose plans."""

    offset = None

    def _call_graph_or_plan(
        self,
        target,
        coords: torch.Tensor,
        *,
        detaching: bool = False,
        frozen_offset=None,
    ):
        if target._deferred_cuda_graph_mode is not None:
            target._validate_coords(coords)
            target._maybe_capture_deferred_cuda_graphs(
                coords, frozen_offset=frozen_offset
            )
        if (
            target._cuda_graphs
            and (cap := replay_scoring_graph(target._cuda_graphs, target, coords))
            is not None
        ):
            return cap if self.offset is None else cap + self.offset, coords
        target._validate_coords(coords)
        if (
            detaching
            and not torch.is_grad_enabled()
            and coords.requires_grad
            and not _has_forward_ad_or_functorch(coords)
        ):
            coords = coords.detach()
        if (plan := target._get_whole_pose_plan(coords)) is not None:
            return (
                plan(
                    coords,
                    self.weights,
                    frozen_offset=self.offset,
                    shared_block_neighbors_fn=target._build_shared_block_neighbors,
                ),
                coords,
            )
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

    @property
    def weights(self):
        return self._masked.weights

    @weights.setter
    def weights(self, value):
        self._masked.weights = value

    @property
    def offset(self):
        w = self.weights
        cacheable = not (
            (torch.is_grad_enabled() and w.requires_grad)
            or torch.is_inference_mode_enabled()
            or w.is_inference()
            or self._term_offsets.is_inference()
            or _has_forward_ad_or_functorch(w)
            or _has_forward_ad_or_functorch(self._term_offsets)
        )
        if cacheable and w.is_cuda:
            with torch.cuda.device(w.device):
                cacheable = not torch.cuda.is_current_stream_capturing()
        if not cacheable:
            return (w * self._term_offsets).sum(dim=0)
        ver, cached = w._version, self._cached_weights_key
        if cached is None or cached[0] is not w or cached[1] != ver:
            self._cached_offset = (w * self._term_offsets).sum(dim=0)
            self._cached_weights_key = (w, ver)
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

    def _graph_capturable_module(self, example_coords):
        return self._masked._graph_capturable_module(
            example_coords, frozen_offset=self._term_offsets
        )


class WholePoseScoringModule(
    _WholePoseValueAndGrad, _SharedBlockNeighbors, _RenderedTerms
):
    """Rendered energy modules that score complete poses."""

    def __init__(
        self,
        weights: Tensor[torch.float32][:],
        term_modules: Sequence[torch.nn.Module],
        movable_blocks: torch.Tensor | None = None,
    ):
        self._init_terms(weights.unsqueeze(1), term_modules)
        self.movable_blocks = movable_blocks
        (
            self._execution_modules,
            self._fused_ljlk_elec_module_index,
            self._fused_ljlk_elec_weight_range,
        ) = _whole_pose_execution_modules(self.term_modules)
        from tmol._cpp_lib import _native

        self._native_score_capture = getattr(_native, "_ScoreCapture", None)
        self._native_score_gradient = getattr(_native, "_score_gradient", None)
        self._native_whole_pose_plan_op = getattr(_native, "_whole_pose_plan", None)
        self._whole_pose_plan, self._whole_pose_plan_checked = None, False
        exec_mods = self._execution_modules
        self._capture_score_terms = (
            sum(_can_capture_score_term(t) for t in exec_mods) >= 2
        )
        self._cpu_term_workers = _cpu_score_term_worker_count(
            len(exec_mods), weights.device
        )
        cpu_thr = torch.get_num_threads() if weights.device.type == "cpu" else 1
        self._cpu_sharded_term_indices = tuple(
            i
            for i, t in enumerate(exec_mods)
            if _has_cutoff(t)
            and getattr(t, "classname", None) not in _UNSHARDED_PAIR_TERMS
        )
        n_sh = len(self._cpu_sharded_term_indices)
        self._cpu_pair_shards = (
            min(8, max(2, cpu_thr // 2)) if n_sh and cpu_thr >= 2 else 0
        )
        self._cpu_sharded_workers = min(
            cpu_thr, n_sh * self._cpu_pair_shards + len(exec_mods) - n_sh
        )
        self._init_shared_block_neighbors()
        self._reset_cuda_state()

    def _reset_cuda_state(self):
        self.__dict__.update(_CUDA_RESET_STATE, _cuda_graphs={})

    def _score_with_gradients(self, coords):
        flat = coords.flatten(0, -2)
        nbrs = self._build_shared_block_neighbors(coords)
        terms = self._execution_modules if nbrs is not None else self.term_modules
        scores, off = [], 0
        with self._native_score_capture() as capture:
            for term in terms:
                if type(
                    term
                ) is ZeroTermPoseScoringModule and not _score_module_has_custom_call(
                    term
                ):
                    s = term.forward(coords.detach())
                else:
                    capture.select_term(off, _can_capture_score_term(term))
                    s = _call_score_term(term, coords, nbrs, flat_coords=flat)
                scores.append(s)
                off += s.shape[0]
        return _WholePoseScore.apply(
            coords, torch.cat(scores).mul_(self.weights).sum(0), self, capture
        )

    def _can_use_weighted_fused_default(self, coords: torch.Tensor) -> bool:
        grad = torch.is_grad_enabled()
        ng = grad and coords.requires_grad
        force = getattr(self, "_force_weighted_fusion_for_cuda_graph", False)
        if (
            (grad and self.weights.requires_grad)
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
            or coords.dtype not in (torch.float32, torch.float64)
            or (torch.is_grad_enabled() and self.weights.requires_grad)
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
        self,
        coords: torch.Tensor,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        if sum_terms and apply_weights:
            res, coords = self._call_graph_or_plan(self, coords, detaching=True)
            if res is not None:
                return res
            if self.weights.shape[0] == 1 and self.movable_blocks is None:
                return self.term_modules[0](coords)[0] * self.weights[0]
            if self._requires_eager_terms():
                return (self.unweighted_scores(coords) * self.weights).sum(dim=0)
            if (
                torch.is_grad_enabled()
                and coords.requires_grad
                and self._native_score_capture is not None
                and self._capture_score_terms
                and coords.dim() == 3
                and coords.dtype == torch.float32 == self.weights.dtype
                and not self.weights.requires_grad
                and not self._can_use_weighted_fused_default(coords)
                and (
                    (coords.is_cuda and coords.numel() < _CUDA_PARALLEL_GRAD_MIN_ELEMS)
                    or (coords.device.type == "cpu" and self._cpu_term_workers < 2)
                )
            ):
                return self._score_with_gradients(coords)
        else:
            self._validate_coords(coords)
            if (
                not torch.is_grad_enabled()
                and coords.requires_grad
                and not _has_forward_ad_or_functorch(coords)
            ):
                coords = coords.detach()
        fused_w = None
        if sum_terms and apply_weights and self._can_use_weighted_fused_default(coords):
            wb, we = self._fused_ljlk_elec_weight_range
            fused_w = self.weights[wb:we, 0]
        unweighted = self.unweighted_scores(coords, fused_score_weights=fused_w)
        if fused_w is not None:
            return _reduce_weighted_fused(
                unweighted, self.weights, self._fused_ljlk_elec_weight_range
            )
        weighted = unweighted.mul_(self.weights) if apply_weights else unweighted
        return torch.sum(weighted, dim=0) if sum_terms else weighted

    def unweighted_scores(
        self,
        coords: torch.Tensor,
        *,
        fused_score_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._validate_coords(coords)
        if not self.term_modules:
            return _empty_score_lanes(coords)
        ng = torch.is_grad_enabled() and coords.requires_grad
        nbrs = self._build_shared_block_neighbors(coords)
        if self._requires_eager_terms():
            return torch.cat(
                [_call_score_term(m, coords, nbrs) for m in self.term_modules]
            )
        mods = self._execution_modules if nbrs is not None else self.term_modules
        active = tuple(
            i
            for i, m in enumerate(mods)
            if not isinstance(m, ZeroTermPoseScoringModule)
        )
        min_el = _CUDA_PARALLEL_GRAD_MIN_ELEMS if ng else _CUDA_PARALLEL_MIN_ELEMS
        if (
            coords.device.type == "cuda"
            and len(active) >= 2
            and coords.numel() >= min_el
        ):
            if (
                cs := self._parallel_cuda_scores(
                    coords, ng, nbrs, mods, active, fused_score_weights
                )
            ) is not None:
                return torch.cat(cs, dim=0)
        workers = self._cpu_term_workers
        if mods is not self._execution_modules:
            workers = min(
                workers, _cpu_score_term_worker_count(len(mods), coords.device)
            )
        if self._cpu_pair_shards >= 2 and nbrs is not None:
            if (
                sh := self._parallel_cpu_sharded_scores(
                    coords, ng, nbrs, fused_score_weights
                )
            ) is not None:
                return sh
        if workers < 2:
            return _eval_serial_lanes(
                mods,
                coords,
                nbrs,
                self._fused_ljlk_elec_module_index,
                fused_score_weights,
                flat=None if coords.dim() < 2 else coords.flatten(0, -2),
            )
        ex = _cpu_score_term_executor(workers)
        if ng:
            return _ParallelScoreTerms.apply(
                coords, nbrs, ex, mods, _cpu_autocast_context()
            )
        return torch.cat(_run_cpu_calls(ex, mods, coords, nbrs), dim=0)

    def _parallel_cpu_sharded_scores(
        self,
        coords: torch.Tensor,
        ng: bool,
        nbrs: torch.Tensor,
        fused_w: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self._cpu_sharded_workers < 2:
            return None
        desired = (
            min(self._cpu_pair_shards, 4)
            if coords.numel() < 16 * 1024
            else self._cpu_pair_shards
        )
        n_shards = min(desired, max(1, int(nbrs[0])))
        if n_shards < 2 and fused_w is None:
            return None
        n = int(nbrs[0])
        shards = [
            torch.cat((nbrs.new_tensor([hi - lo]), nbrs[1 + lo : 1 + hi]))
            for s in range(n_shards)
            for lo, hi in ((n * s // n_shards, n * (s + 1) // n_shards),)
        ]
        calls, n_pieces, fi = [], [], self._fused_ljlk_elec_module_index
        for i, term in enumerate(self._execution_modules):
            pieces = shards if i in self._cpu_sharded_term_indices else (nbrs,)
            w = fused_w if i == fi else None
            calls.extend(
                partial(_call_score_term, term, nbrs=p, fused_w=w) for p in pieces
            )
            n_pieces.append(len(pieces))
        ex = _cpu_score_term_executor(self._cpu_sharded_workers)
        combined = (
            _ParallelScoreTerms.apply(coords, None, ex, calls, _cpu_autocast_context())
            if ng
            else torch.cat(_run_cpu_calls(ex, calls, coords), dim=0)
        )
        out, row = [], 0
        for i, (term, pieces) in enumerate(zip(self._execution_modules, n_pieces)):
            width = 1 if fused_w is not None and i == fi else term.n_score_types
            span = pieces * width
            out.append(combined[row : row + span].reshape(pieces, width, -1).sum(0))
            row += span
        return torch.cat(out, dim=0)

    def _parallel_cuda_scores(
        self, coords, ng, nbrs, mods, active, fused_w=None
    ) -> tuple[torch.Tensor, ...] | None:
        if self._cuda_term_streams is None or len(self._cuda_term_streams) != len(
            active
        ):
            with torch.cuda.device(coords.device):
                if torch.cuda.is_current_stream_capturing():
                    return None
            self._cuda_term_streams = tuple(
                torch.cuda.Stream(device=coords.device) for _ in active
            )
        cur = torch.cuda.current_stream(coords.device)
        scores: list[torch.Tensor | None] = [
            m(coords) if isinstance(m, ZeroTermPoseScoringModule) else None
            for m in mods
        ]
        t_in = (
            tuple(coords.view_as(coords) for _ in active)
            if ng
            else (coords,) * len(active)
        )
        fi = self._fused_ljlk_elec_module_index
        for stream, i, x in zip(self._cuda_term_streams, active, t_in):
            stream.wait_stream(cur)
            x.record_stream(stream)
            term = mods[i]
            tnbrs = nbrs if nbrs is not None and _has_cutoff(term) else None
            if tnbrs is not None:
                tnbrs.record_stream(stream)
            with torch.cuda.stream(stream):
                scores[i] = _call_score_term(
                    term, x, tnbrs, fused_w if i == fi else None
                )
        for stream, i in zip(self._cuda_term_streams, active):
            cur.wait_stream(stream)
            assert scores[i] is not None
            scores[i].record_stream(cur)
        return tuple(scores)

    def enable_cuda_graphs(
        self, example_coords: torch.Tensor, mode: str = "both"
    ) -> "WholePoseScoringModule":
        return self._enable_cuda_graphs(example_coords, mode=mode)

    def _enable_cuda_graphs(
        self,
        example_coords: torch.Tensor,
        *,
        mode: str = "both",
        frozen_offset: torch.Tensor | None = None,
    ) -> "WholePoseScoringModule":
        if not example_coords.is_cuda:
            raise ValueError("CUDA graphs require CUDA coordinates")
        if mode not in ("forward", "forward_backward", "both"):
            raise ValueError(f"unsupported CUDA graph mode: {mode!r}")
        self._check_graph_capture()
        if self._has_forward_ad_or_functorch_state(
            example_coords, frozen_offset=frozen_offset
        ):
            self._deferred_cuda_graph_mode = mode
            return self
        self._deferred_cuda_graph_mode = None
        if mode in ("forward", "both"):
            fused = self._fused_ljlk_elec_module_index is not None
            self._cuda_forward_graph_uses_fused_execution = (
                self._cuda_forward_graph_uses_weighted_fusion
            ) = fused
        self._force_weighted_fusion_for_cuda_graph = True
        try:
            capture_scoring_graphs(
                self._cuda_graphs,
                self.weights,
                example_coords,
                mode,
                forward=self,
                autograd=(
                    self._graph_capturable_module(example_coords)
                    if mode != "forward"
                    else None
                ),
            )
        finally:
            del self._force_weighted_fusion_for_cuda_graph
        return self

    def _maybe_capture_deferred_cuda_graphs(
        self, coords: torch.Tensor, *, frozen_offset: torch.Tensor | None = None
    ) -> None:
        mode = self._deferred_cuda_graph_mode
        if mode is None:
            return
        if (
            not coords.is_cuda
            or torch.is_inference_mode_enabled()
            or coords.is_inference()
            or self.weights.is_inference()
            or (frozen_offset is not None and frozen_offset.is_inference())
            or in_capture_guard()
            or self._requires_eager_terms()
            or self._constraint_params_changed()
            or self._has_forward_ad_or_functorch_state(
                coords, frozen_offset=frozen_offset
            )
        ):
            return
        if coords.device.index == torch.cuda.current_device():
            capturing = torch.cuda.is_current_stream_capturing()
        else:
            with torch.cuda.device(coords.device):
                capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            return
        self._whole_pose_plan = None
        self._whole_pose_plan_checked = False
        self._enable_cuda_graphs(coords, mode=mode, frozen_offset=frozen_offset)

    def _check_graph_capture(self):
        if self._requires_eager_terms() or self._constraint_params_changed():
            raise ValueError(
                "CUDA graph capture requires fixed parameters and unmodified "
                "score terms without hooks"
            )

    def _graph_capturable_module(
        self, example_coords, frozen_offset=None
    ) -> "_DefaultWholePoseScoringModule":
        self._check_graph_capture()
        with torch.enable_grad():
            plan = self._get_whole_pose_plan(example_coords)
        nbr_fn = None
        if self._shares_block_neighbors():
            m = self.term_modules[self._shared_neighbor_term_indices[0]]
            nbr_fn = partial(
                m.build_compact_block_neighbors,
                reach=self._shared_neighbor_cutoff,
                movable_blocks=self.movable_blocks,
            )
        return _DefaultWholePoseScoringModule(
            self.weights,
            self._execution_modules,
            nbr_fn,
            self._fused_ljlk_elec_module_index,
            self._fused_ljlk_elec_weight_range,
            frozen_offset,
            plan,
        )


class _DefaultWholePoseScoringModule(torch.nn.Module):
    """Graph-capturable default reduction without retaining the enclosing scorer."""

    def __init__(self, weights, exec_mods, nbr_fn, fi, fr, frozen_offset, plan):
        super().__init__()
        self.weights = weights
        self.term_modules = torch.nn.ModuleList(exec_mods)
        self._nbr_fn, self._fi, self._fr = nbr_fn, fi, fr
        self.frozen_offset, self._plan = frozen_offset, plan

    def forward(self, coords):
        off = (
            None
            if self.frozen_offset is None
            else (self.weights * self.frozen_offset).sum(dim=0)
        )
        if self._plan is not None:
            return self._plan(
                coords,
                self.weights,
                frozen_offset=off,
                shared_block_neighbors_fn=self._nbr_fn,
            )
        if not self.term_modules:
            scores = _empty_score_lanes(coords).sum(dim=0)
        else:
            nbrs = None if self._nbr_fn is None else self._nbr_fn(coords)
            fr = self._fr
            use_wf = (
                fr is not None
                and nbrs is not None
                and not (torch.is_grad_enabled() and self.weights.requires_grad)
            )
            lanes = _eval_serial_lanes(
                self.term_modules,
                coords,
                nbrs,
                self._fi,
                self.weights[fr[0] : fr[1], 0] if use_wf else None,
            )
            scores = (
                _reduce_weighted_fused(lanes, self.weights, fr)
                if use_wf
                else torch.sum(self.weights * lanes, dim=0)
            )
        return scores if off is None else scores + off


class BlockPairScoringModule(_SharedBlockNeighbors, _RenderedTerms):
    """Rendered energy modules that retain per-block-pair scores."""

    def __init__(
        self,
        weights: Tensor[torch.float32][:],
        term_modules: Sequence[torch.nn.Module],
        movable_blocks: torch.Tensor | None = None,
        *,
        max_n_blocks: int = 0,
    ):
        self.max_n_blocks = max_n_blocks
        self._init_terms(weights.view(-1, 1, 1, 1), term_modules)
        self.movable_blocks, self._interaction_lanes = movable_blocks, None
        self._init_shared_block_neighbors()
        self._active_term_modules = tuple(
            m for m in self.term_modules if not isinstance(m, ZeroTermPoseScoringModule)
        )
        self._cpu_term_workers = _cpu_score_term_worker_count(
            len(self.term_modules), weights.device
        )

    def _eval_terms(self, coords, nbrs):
        diff = torch.is_grad_enabled() and (
            coords.requires_grad or self._has_trainable_term_parameters
        )
        it = None
        if (
            self._cpu_term_workers >= 2
            and not diff
            and len(self._active_term_modules) >= 2
        ):
            ex = _cpu_score_term_executor(self._cpu_term_workers)
            it = iter(_run_cpu_calls(ex, self._active_term_modules, coords, nbrs))
        for term in self.term_modules:
            is_z = isinstance(term, ZeroTermPoseScoringModule)
            yield term, is_z, (
                _call_score_term(term, coords, nbrs) if it is None or is_z else next(it)
            )

    def __call__(
        self,
        coords: torch.Tensor,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        self._validate_coords(coords)
        if not torch.is_grad_enabled() and coords.requires_grad:
            coords = coords.detach()
        nbrs = self._build_shared_block_neighbors(coords)
        if sum_terms and apply_weights and not self._has_custom_calls():
            scores, ws, off = [], [], 0
            for term, is_z, s in self._eval_terms(coords, nbrs):
                if is_z:
                    off += term.shape[0]
                else:
                    scores.append(s)
                    ws.append(self.weights[off : off + s.shape[0]])
                    off += s.shape[0]
            if scores:
                return torch.cat(scores).mul_(torch.cat(ws)).sum(dim=0)
        unweighted = self.unweighted_scores(coords, nbrs)
        weighted = unweighted.mul_(self.weights) if apply_weights else unweighted
        return torch.sum(weighted, dim=0) if sum_terms else weighted

    def score_interactions(
        self,
        coords: torch.Tensor,
        block_pair_indices: torch.Tensor,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        self._validate_coords(coords)
        if block_pair_indices.ndim != 2 or block_pair_indices.shape[1] != 2:
            raise ValueError("block_pair_indices must have shape [n_pairs, 2]")
        if block_pair_indices.device != coords.device:
            raise ValueError(
                "block_pair_indices must be on the same device as coordinates"
            )
        if block_pair_indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("block_pair_indices must have an integer dtype")
        bi, bj = block_pair_indices.to(torch.int64).unbind(dim=1)
        if (
            not sum_terms
            and self._interaction_lanes is not None
            and bi.numel() < self._active_term_modules[0].max_n_blocks ** 2
            and not self._has_custom_calls()
        ):
            nbrs = self._build_shared_block_neighbors(coords)
            diff = torch.is_grad_enabled() and (
                coords.requires_grad or self._has_trainable_term_parameters
            )
            vals = [
                _call_score_term(t, coords, nbrs) for t in self._active_term_modules
            ]
            entries = (
                torch.cat(vals)[..., bi, bj]
                if diff
                else torch.cat([v[..., bi, bj] for v in vals])
            )
            out = entries.new_zeros((self.weights.shape[0], *entries.shape[1:]))
            out.index_copy_(0, self._interaction_lanes, entries)
            if apply_weights:
                out.mul_(self.weights[..., 0])
            return out.sum(dim=2)
        return self(coords, sum_terms=sum_terms, apply_weights=apply_weights)[
            ..., bi, bj
        ].sum(dim=1 if sum_terms else 2)

    def unweighted_scores(self, coords: torch.Tensor, shared_block_neighbors=None):
        self._validate_coords(coords)
        if not self.term_modules:
            return _empty_score_lanes(coords, self.max_n_blocks, self.max_n_blocks)
        nbrs = (
            self._build_shared_block_neighbors(coords)
            if shared_block_neighbors is None
            else shared_block_neighbors
        )
        return torch.cat([s for _, _, s in self._eval_terms(coords, nbrs)])


class _FusedLJLKAndElecRotamerFunction(torch.autograd.Function):
    """Differentiate the compact fused table by one fused recomputation."""

    @staticmethod
    def forward(ctx, coords, tensors, max_dis, score_weights, dispatch):
        scores, idx, _ = _load_bridge().ljlk_elec_weighted_rotamer_scores(
            coords,
            tensors,
            max_dis,
            score_weights,
            score_weights.new_empty(0),
            dispatch,
        )
        ctx.max_dis = max_dis
        ctx.save_for_backward(coords, *tensors, score_weights, idx)
        ctx.mark_non_differentiable(idx)
        return scores, idx

    @staticmethod
    def backward(ctx, grad_out, _):
        coords, *tensors, w, idx = ctx.saved_tensors
        _, _, grad = _load_bridge().ljlk_elec_weighted_rotamer_scores(
            coords, tensors, ctx.max_dis, w, grad_out.reshape(-1), idx
        )
        return grad, None, None, None, None


class _FusedLJLKAndElecRotamerModule(torch.nn.Module):
    """Internal group that emits one live-weighted sparse lane."""

    def __init__(self, ljlk_module, elec_module):
        super().__init__()
        self.ljlk_module, self.elec_module = ljlk_module, elec_module
        self.classname = "+".join(FUSED_PAIR_NAMES)
        self.n_score_types = sum(_PAIR_WIDTHS)
        self.n_poses, self.n_rots = ljlk_module.n_poses, ljlk_module.n_rots
        self.block_neighbor_cutoff = max(
            ljlk_module.block_neighbor_cutoff, elec_module.block_neighbor_cutoff
        )
        self.rotamer_dispatch_key = ljlk_module.rotamer_dispatch_key

    def is_compatible(self) -> bool:
        return (
            self.ljlk_module.block_neighbor_cutoff == 6.0
            and self.elec_module.block_neighbor_cutoff == 5.5
        )

    def _native_arguments(self, coords):
        return (
            *_ljlk_elec_native_arguments(self.ljlk_module, self.elec_module, coords),
            self.block_neighbor_cutoff,
        )

    def forward(self, coords, score_weights):
        w = score_weights.to(dtype=coords.dtype)
        args = (
            *self._native_arguments(coords),
            w,
            self.ljlk_module._empty_dispatch_indices,
        )
        if torch.is_grad_enabled() and coords.requires_grad:
            return _FusedLJLKAndElecRotamerFunction.apply(*args)
        scores, idx, _ = _load_bridge().ljlk_elec_weighted_rotamer_scores(
            *args[:4], w.new_empty(0), args[4]
        )
        return scores, idx

    def iter_packing_dispatches(self, coords):
        ljlk = self.ljlk_module
        return _iter_rotamer_dispatches(
            (coords.reshape(-1, 3), *ljlk.common_parameters),
            ljlk.term_parameters[2],
            self.block_neighbor_cutoff,
            _PACK_ROTAMER_BLOCK_PAIR_WINDOW,
        )

    def _iter_dispatch_windows(self, coords):
        for disp in self.iter_packing_dispatches(coords):
            for b, c in packing_windows(
                disp.shape[1], _PACK_FUSED_ROTAMER_SCORE_WINDOW
            ):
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
                scores, idx, _ = _load_bridge().ljlk_elec_weighted_rotamer_scores(
                    *na, sw, empty, idx
                )
                yield idx, scores[0]
                del scores
            del idx


def _fused_ljlk_elec_rotamer_module(term_modules):
    off = 0
    for i, first in enumerate(term_modules[:-1]):
        second = term_modules[i + 1]
        w1, w2 = getattr(first, "n_score_types", None), getattr(
            second, "n_score_types", None
        )
        if w1 is None or w2 is None:
            return None
        if (w1, w2) == _PAIR_WIDTHS and _is_ljlk_elec_pair(
            first, second, rotamers=True
        ):
            fused = _FusedLJLKAndElecRotamerModule(first, second)
            if fused.is_compatible():
                return fused, i, off
        off += w1
    return None


def _empty_sparse_entries(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.zeros((3, 0), dtype=torch.int32, device=device),
        torch.zeros(0, dtype=torch.float32, device=device),
    )


class RotamerScoringModule(_RenderedTerms):
    """Rendered energy modules that build sparse rotamer-pair energy tables."""

    def __init__(
        self,
        weights: Tensor[torch.float32][:],
        term_modules: Sequence[torch.nn.Module],
    ):
        self._init_terms(weights.view(-1, 1, 1, 1), term_modules)
        (
            self._fused_ljlk_elec,
            self._fused_ljlk_elec_index,
            self._fused_ljlk_elec_weight_offset,
        ) = _fused_ljlk_elec_rotamer_module(self.term_modules) or (None, None, None)
        self._cpu_term_workers = _cpu_score_term_worker_count(
            len(self.term_modules), weights.device
        )

    def _use_fused_ljlk_elec(self, coords: torch.Tensor) -> bool:
        fused = self._fused_ljlk_elec
        return not (
            fused is None
            or not fused.is_compatible()
            or self.weights.requires_grad
            or _parameters_changed(self._score_parameters)
            or _global_score_hooks()
            or _score_module_has_custom_call(fused.ljlk_module)
            or _score_module_has_custom_call(fused.elec_module)
            or (
                coords.device.type == "mps"
                and torch.is_grad_enabled()
                and coords.requires_grad
            )
        )

    def _execution_terms(self, use_fused):
        terms, i = [], 0
        while i < len(self.term_modules):
            if use_fused and i == self._fused_ljlk_elec_index:
                wb, f = self._fused_ljlk_elec_weight_offset, self._fused_ljlk_elec
                assert wb is not None
                terms.append(
                    (f, self.weights[wb : wb + f.n_score_types, 0, 0, 0], True)
                )
                i += len(_PAIR_WIDTHS)
            else:
                terms.append((self.term_modules[i], None, False))
                i += 1
        return terms

    @staticmethod
    def _compatible_dispatch(term, by_key, dev):
        cutoff = getattr(term, "block_neighbor_cutoff", None)
        key = getattr(term, "rotamer_dispatch_key", None)
        if (
            not getattr(term, "accepts_shared_dispatch", False)
            or key is None
            or cutoff is None
        ):
            return None
        return min(
            (
                (pc, idx)
                for pc, idx in by_key.get(key, ())
                if _rotamer_dispatch_cutoff_compatible(dev, pc, cutoff)
            ),
            key=lambda x: x[0],
            default=(None, None),
        )[1]

    @staticmethod
    def _native_sparse_indices(idx: torch.Tensor) -> torch.Tensor:
        if idx.dtype == torch.int32:
            return idx
        if idx.dtype != torch.int64:
            raise TypeError("rotamer score indices must have dtype int32 or int64")
        if idx.numel() != 0:
            lo, hi = torch.aminmax(idx)
            if int(lo) < 0 or int(hi) > torch.iinfo(torch.int32).max:
                raise OverflowError(
                    "rotamer score indices exceed the native int32 range"
                )
        return idx.to(torch.int32)

    def _yield_weighted_results(self, results):
        off = 0
        for term, (scores, idx), already_w in results:
            n_sub = term.n_score_types if already_w else scores.shape[0]
            idx = self._native_sparse_indices(idx)
            vals = (
                scores[0]
                if already_w
                else _weighted_score_sum(
                    self.weights[off : off + n_sub, 0, 0, 0], scores
                )
            )
            off += n_sub
            yield term, idx, vals
            del scores, idx, vals

    def _packing_term_results(self, term, coords, topology_only, can_share):
        if term.packing_score_iterator is not None:
            if topology_only or not (
                _global_score_hooks() or _score_module_has_custom_call(term)
            ):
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
        use_fused = self._use_fused_ljlk_elec(coords)
        exec_terms = self._execution_terms(use_fused)
        dev = coords.device.type
        if retain_shared_dispatch:
            by_key, results = {}, []
            for term, sw, aw in exec_terms:
                shared = self._compatible_dispatch(term, by_key, dev)
                if aw:
                    res = term(coords, sw)
                elif shared is not None:
                    if (
                        dev == "mps"
                        and shared.shape[1] > _PACK_FUSED_ROTAMER_SCORE_WINDOW
                    ):
                        _commit_mps()
                    res = term(coords, shared)
                else:
                    res = term(coords)
                key = getattr(term, "rotamer_dispatch_key", None)
                cut = getattr(term, "block_neighbor_cutoff", None)
                if key is not None and cut is not None:
                    by_key.setdefault(key, []).append((cut, res[1]))
                results.append((term, res, aw))
            yield from self._yield_weighted_results(results)
            return
        off, f = 0, self._fused_ljlk_elec
        fmap = (
            {}
            if f is None
            else {f.rotamer_dispatch_key: [(f.block_neighbor_cutoff, True)]}
        )
        for term, sw, aw in exec_terms:
            off += term.n_score_types
            if aw:
                for idx, vals in term.iter_packing_entries(
                    coords, sw, topology_only=topology_only
                ):
                    yield term, idx, vals
                    del idx, vals
                continue
            can_share = (
                dev in ("cuda", "mps")
                and self._compatible_dispatch(term, fmap, dev) is not None
            )
            if topology_only and use_fused and can_share:
                continue
            w = self.weights[off - term.n_score_types : off, 0, 0, 0]
            empty = w.new_empty(0)
            for scores, idx in self._packing_term_results(
                term, coords, topology_only, can_share
            ):
                idx = self._native_sparse_indices(idx)
                vals = empty if topology_only else _weighted_score_sum(w, scores)
                del scores
                yield term, idx, vals
                del idx, vals

    def _weighted_entries_by_layout(self, coords: torch.Tensor):
        all_vals, all_idx, by_nnz = [], [], {}
        n_poses = n_rots = None
        diff = torch.is_grad_enabled() and (
            coords.requires_grad
            or self.weights.requires_grad
            or self._has_trainable_term_parameters
        )
        if self._cpu_term_workers >= 2 and not diff and not _openmp_place_cpus():
            exec_terms = self._execution_terms(self._use_fused_ljlk_elec(coords))
            futs = _submit_cpu_calls(
                _cpu_score_term_executor(self._cpu_term_workers, share_threads=False),
                [t for t, _, _ in exec_terms],
                coords,
                weights=[sw for _, sw, _ in exec_terms],
            )
            entries = self._yield_weighted_results(
                (t, f.result(), aw) for (t, _, aw), f in zip(exec_terms, futs)
            )
        else:
            entries = self._iter_weighted_sparse_entries(coords)

        for term, idx, vals in entries:
            li = next((i for i, p in enumerate(all_idx) if idx.is_set_to(p)), None)
            cmp = (
                idx.device.type == "cpu"
                or idx.nbytes >= _CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES
            )
            if li is None and cmp:
                li = next(
                    (
                        i
                        for i in by_nnz.get(idx.shape[1], ())
                        if torch.equal(idx, all_idx[i])
                    ),
                    None,
                )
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
            return _empty_sparse_entries(coords.device)
        return torch.cat(all_idx, dim=1), torch.cat(all_vals)

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        all_idx, all_vals, n_poses, n_rots = self._weighted_entries_by_layout(coords)
        if n_poses is None:
            idx, vals = _empty_sparse_entries(coords.device)
            size, coalesced = (0, 0, 0), True
        else:
            assert n_rots is not None
            if coords.device.type == "cpu":
                c = _try_coalesce_cpu_rotamer_layouts(
                    all_idx, all_vals, n_poses, n_rots
                )
                if c is not None:
                    return c
            idx, vals = torch.cat(all_idx, dim=1), torch.cat(all_vals)
            size, coalesced = (n_poses, n_rots, n_rots), False
        return torch.sparse_coo_tensor(
            idx,
            vals,
            size=size,
            is_coalesced=coalesced,
            check_invariants=False,
            device=vals.device,
        )
