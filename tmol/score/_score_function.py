from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
import ctypes
import functools
from functools import partial
import itertools
import os
import sys
import threading
from typing import Callable, Sequence, TypeVar
import weakref

import numpy
import torch
from torch.nn.modules import module as nn_module

from tmol._load_ext import _load_bridge
from tmol.database import ParameterDatabase
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pose.constraints import ConstraintSet
from tmol_core.pose.pose_stack import PoseStack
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
from tmol.score._energy_term import EnergyTerm
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol.utility._device import _check_same_device
from tmol_core.pack.streaming import (
    PACK_FUSED_ROTAMER_SCORE_WINDOW as _PACK_FUSED_ROTAMER_SCORE_WINDOW,
    PACK_ROTAMER_BLOCK_PAIR_WINDOW as _PACK_ROTAMER_BLOCK_PAIR_WINDOW,
    packing_windows,
)
from tmol_core.scoring.elec import charge_override_settings
from tmol_core.scoring.channels import (
    FUSED_PAIR_TERMS,
    NATIVE_SCORES,
    TERM_CHANNELS,
    TERM_KEY_BY_NAME,
)
from tmol_core.scoring.plan import FUSED_PAIR_NAMES, ljlk_elec_payload
from tmol_core.scoring.score_function import (
    ScoreTermLifecycle,
    _normalized_movable_blocks_np,
    normalized_movable_blocks,
)

_PAIR_WIDTHS = tuple(len(TERM_CHANNELS[key]) for key in FUSED_PAIR_TERMS)

_CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES = 16 * 1024 * 1024
_CPU_ROTAMER_SORTED_LAYOUT_MIN_NNZ = 4096
_MAX_CPU_SCORE_TERM_WORKERS = 4
_CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS = 8192
_CUDA_PARALLEL_SCORE_MIN_COORD_ELEMENTS = 20 * 1024
_CUDA_PARALLEL_GRAD_SCORE_MIN_COORD_ELEMENTS = 100 * 1024
_CUDA_WEIGHTED_FUSED_MIN_SINGLE_POSE_ATOMS = 15_000
_CUDA_WEIGHTED_FUSED_MIN_BATCH_ATOMS_PER_POSE = 2_000
_CUDA_WEIGHTED_FUSED_MIN_GRAD_COORD_ELEMENTS = 64 * 1024

_CPU_SCORE_TERM_EXECUTORS: dict[tuple[int, int | None], ThreadPoolExecutor] = {}
_CPU_SCORE_TERM_EXECUTOR_LOCK = threading.Lock()
_BOUND_WORKER_STARTS = itertools.count()
_CAP_CPU_SCORE_WORKER_THREADS = sys.platform != "darwin"
_UNSHARDED_PAIR_TERMS = (
    frozenset(("HBond", "LKBall")) if sys.platform == "darwin" else frozenset()
)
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
    if (
        needs_gradient
        and coords.numel() >= _CUDA_WEIGHTED_FUSED_MIN_GRAD_COORD_ELEMENTS
    ):
        return True
    atoms_per_pose = coords.shape[-2]
    return atoms_per_pose >= (
        _CUDA_WEIGHTED_FUSED_MIN_SINGLE_POSE_ATOMS
        if coords.shape[0] == 1
        else _CUDA_WEIGHTED_FUSED_MIN_BATCH_ATOMS_PER_POSE
    )


def _rotamer_dispatch_cutoff_compatible(
    device_type: str, producer_cutoff: float, consumer_cutoff: float
) -> bool:
    return producer_cutoff == consumer_cutoff or (
        device_type in ("cuda", "mps") and producer_cutoff > consumer_cutoff
    )


def _loaded_library_paths() -> set[str]:
    try:
        with open("/proc/self/maps") as maps:
            return {line.split()[-1] for line in maps if ".so" in line}
    except OSError:
        pass
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None)
        libc._dyld_image_count.restype = ctypes.c_uint32
        libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        libc._dyld_get_image_name.restype = ctypes.c_char_p
        return {
            os.fsdecode(libc._dyld_get_image_name(i))
            for i in range(libc._dyld_image_count())
        }
    return set()


@functools.cache
def _openmp_runtime() -> ctypes.CDLL | None:
    for path in sorted(_loaded_library_paths()):
        if os.path.basename(path).startswith(("libgomp", "libiomp", "libomp")):
            return ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
    return None


@functools.cache
def _openmp_place_cpus() -> frozenset[int]:
    runtime = _openmp_runtime()
    if runtime is None or not hasattr(runtime, "omp_get_num_places"):
        return frozenset()
    cpus = set()
    for place in range(runtime.omp_get_num_places()):
        ids = (ctypes.c_int * runtime.omp_get_place_num_procs(place))()
        runtime.omp_get_place_proc_ids(place, ids)
        cpus.update(ids)
    return frozenset(cpus)


def _init_cpu_score_worker(n_threads: int | None) -> None:
    cpus = _openmp_place_cpus()
    if cpus:
        if hasattr(os, "sched_setaffinity"):
            ordered = sorted(cpus)
            start = ordered[-1 - next(_BOUND_WORKER_STARTS) % len(ordered)]
            os.sched_setaffinity(0, {start})
            os.sched_setaffinity(0, cpus)
        n_threads = 1
    if n_threads is None:
        return
    torch.get_num_threads()
    runtime = _openmp_runtime()
    if runtime is not None:
        runtime.omp_set_num_threads(n_threads)


@contextlib.contextmanager
def _single_openmp_thread():
    runtime = _openmp_runtime()
    if runtime is None:
        yield
        return
    n_threads = torch.get_num_threads()
    runtime.omp_set_num_threads(1)
    try:
        yield
    finally:
        runtime.omp_set_num_threads(n_threads)


def _cpu_score_term_executor(
    n_workers: int, share_threads: bool = True
) -> ThreadPoolExecutor:
    threads_per_worker = (
        max(1, torch.get_num_threads() // n_workers)
        if share_threads and _CAP_CPU_SCORE_WORKER_THREADS
        else None
    )
    key = (n_workers, threads_per_worker)
    with _CPU_SCORE_TERM_EXECUTOR_LOCK:
        executor = _CPU_SCORE_TERM_EXECUTORS.get(key)
        if executor is None:
            executor = _CPU_SCORE_TERM_EXECUTORS[key] = ThreadPoolExecutor(
                max_workers=n_workers,
                thread_name_prefix="tmol-score",
                initializer=_init_cpu_score_worker,
                initargs=(threads_per_worker,),
            )
        return executor


def _cpu_autocast_context():
    return (
        torch.is_autocast_enabled("cpu"),
        torch.get_autocast_dtype("cpu"),
        torch.is_autocast_cache_enabled(),
    )


def _cpu_thread_context():
    return (
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        *_cpu_autocast_context(),
    )


def _split_block_neighbors(
    block_neighbors: torch.Tensor, n_shards: int
) -> list[torch.Tensor]:
    n = int(block_neighbors[0])
    return [
        torch.cat(
            (
                block_neighbors.new_tensor(
                    [n * (s + 1) // n_shards - n * s // n_shards]
                ),
                block_neighbors[1 + n * s // n_shards : 1 + n * (s + 1) // n_shards],
            )
        )
        for s in range(n_shards)
    ]


def _cpu_score_term_worker_count(n_terms: int, device: torch.device) -> int:
    if device.type != "cpu":
        return 0
    return min(_MAX_CPU_SCORE_TERM_WORKERS, torch.get_num_threads(), n_terms)


def _reset_cpu_score_term_executors_after_fork() -> None:
    global _CPU_SCORE_TERM_EXECUTORS, _CPU_SCORE_TERM_EXECUTOR_LOCK
    _CPU_SCORE_TERM_EXECUTORS = {}
    _CPU_SCORE_TERM_EXECUTOR_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_cpu_score_term_executors_after_fork)


def _score_call_in_thread(
    score_call: Callable[[torch.Tensor], _ScoreCallResult],
    coords: torch.Tensor,
    grad_enabled: bool,
    inference_mode_enabled: bool,
    autocast_enabled: bool,
    autocast_dtype: torch.dtype,
    autocast_cache_enabled: bool,
    shared_block_neighbors: torch.Tensor | None = None,
    fused_score_weights: torch.Tensor | None = None,
) -> _ScoreCallResult:
    with (
        torch.inference_mode(inference_mode_enabled),
        torch.set_grad_enabled(grad_enabled),
        torch.autocast(
            "cpu",
            enabled=autocast_enabled,
            dtype=autocast_dtype,
            cache_enabled=autocast_cache_enabled,
        ),
    ):
        if fused_score_weights is not None:
            return (
                score_call(coords, fused_score_weights)
                if shared_block_neighbors is None
                else score_call(coords, shared_block_neighbors, fused_score_weights)
            )
        return (
            score_call(coords)
            if shared_block_neighbors is None
            else score_call(coords, shared_block_neighbors)
        )


def _run_cpu_score_calls(executor, calls, coords, shared_nbrs=None):
    ctx = _cpu_thread_context()
    futures = [
        executor.submit(
            _score_call_in_thread,
            call,
            coords,
            *ctx,
            (
                shared_nbrs
                if shared_nbrs is not None
                and getattr(call, "block_neighbor_cutoff", None) is not None
                else None
            ),
        )
        for call in calls
    ]
    return tuple(f.result() for f in futures)


def _score_grad_in_thread(
    scores: torch.Tensor,
    coords: torch.Tensor | torch.autograd.graph.GradientEdge,
    grad_scores: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor | None:
    if not scores.requires_grad:
        return None
    with torch.set_grad_enabled(create_graph):
        return torch.autograd.grad(
            scores,
            coords,
            grad_scores,
            retain_graph=True,
            create_graph=create_graph,
            allow_unused=True,
        )[0]


class _ParallelScoreTerms(torch.autograd.Function):
    """Run CPU term forwards concurrently with deterministic accumulation."""

    @staticmethod
    def forward(
        ctx,
        coords: torch.Tensor,
        shared_block_neighbors: torch.Tensor | None,
        executor: ThreadPoolExecutor,
        term_modules: Sequence[torch.nn.Module],
        autocast_enabled: bool,
        autocast_dtype: torch.dtype,
        autocast_cache_enabled: bool,
    ) -> torch.Tensor:
        futures = [
            executor.submit(
                _score_call_in_thread,
                term,
                coords,
                True,
                False,
                autocast_enabled,
                autocast_dtype,
                autocast_cache_enabled,
                (
                    shared_block_neighbors
                    if getattr(term, "block_neighbor_cutoff", None) is not None
                    else None
                ),
            )
            for term in term_modules
        ]
        term_scores = tuple(f.result() for f in futures)
        ctx.term_edge = torch.autograd.graph.get_gradient_edge(coords)
        ctx.term_scores = term_scores
        ctx.term_sizes = tuple(s.shape[0] for s in term_scores)
        ctx.executor = executor
        ctx.parallel_backward = (
            coords.numel() >= _CPU_PARALLEL_SCORE_BACKWARD_MIN_COORD_ELEMENTS
        )
        return torch.cat(term_scores, dim=0).detach()

    @staticmethod
    def backward(ctx, grad_scores: torch.Tensor):
        create_graph = torch.is_grad_enabled()
        inputs, offset = [], sum(ctx.term_sizes)
        for ts, sz in zip(reversed(ctx.term_scores), reversed(ctx.term_sizes)):
            offset -= sz
            inputs.append(
                (ts, ctx.term_edge, grad_scores[offset : offset + sz], create_graph)
            )
        if ctx.parallel_backward:
            grads = [
                f.result()
                for f in [
                    ctx.executor.submit(_score_grad_in_thread, *inp) for inp in inputs
                ]
            ]
        else:
            grads = [_score_grad_in_thread(*inp) for inp in inputs]
        grad_coords = None
        with _single_openmp_thread():
            for g in grads:
                if g is not None:
                    grad_coords = g if grad_coords is None else grad_coords + g
        return grad_coords, None, None, None, None, None, None


def _linearize_rotamer_indices(indices: torch.Tensor, n_rots: int) -> torch.Tensor:
    i64 = indices.to(torch.int64)
    return (i64[0] * n_rots + i64[1]) * n_rots + i64[2]


def _try_coalesce_cpu_rotamer_layouts(
    indices: Sequence[torch.Tensor],
    values: Sequence[torch.Tensor],
    n_poses: int,
    n_rots: int,
) -> torch.Tensor | None:
    if len(indices) < 2:
        return None
    largest = max(range(len(indices)), key=lambda i: indices[i].shape[1])
    if indices[largest].shape[1] < _CPU_ROTAMER_SORTED_LAYOUT_MIN_NNZ:
        return None
    keys = [_linearize_rotamer_indices(layout, n_rots) for layout in indices]
    sorted_keys, order = torch.sort(keys[largest])
    if sorted_keys.numel() > 1 and bool(torch.any(sorted_keys[1:] == sorted_keys[:-1])):
        return None
    combined_values = values[largest][order].clone()
    for i, layout_keys in enumerate(keys):
        if i == largest or layout_keys.numel() == 0:
            continue
        pos = torch.searchsorted(sorted_keys, layout_keys)
        if bool(torch.any(pos == sorted_keys.numel())) or not torch.equal(
            sorted_keys[pos], layout_keys
        ):
            return None
        combined_values.index_add_(0, pos, values[i])
    return torch.sparse_coo_tensor(
        indices[largest][:, order],
        combined_values,
        size=(n_poses, n_rots, n_rots),
        is_coalesced=True,
        check_invariants=False,
        device=combined_values.device,
    )


def _weighted_score_sum(weights: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    return torch.matmul(weights.to(dtype=scores.dtype, device=scores.device), scores)


def _reduce_weighted_fused(
    score_lanes: torch.Tensor, weights: torch.Tensor, weight_range: tuple[int, int]
) -> torch.Tensor:
    wb, we = weight_range
    sw = weights.to(dtype=score_lanes.dtype)
    return _load_bridge().weighted_fused_score_sum(score_lanes, sw, wb, we - wb)[0]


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
    """Own the score weights and track edits to rendered term parameters."""

    @_reusable_setup
    def _init_weights(self, weights):
        self._weights = torch.nn.Parameter(
            weights.detach().clone(), requires_grad=False
        )

    def _init_terms(self, weights, term_modules):
        self._init_weights(weights)
        self.term_modules = tuple(term_modules)
        self._score_parameters = _parameter_versions(
            p.constraint_params if isinstance(p, ConstraintSet) else p
            for term in self.term_modules
            for p in (*term.parameters(), *getattr(term, "_static_tail_f32", ()))
        )
        self._constraint_param_snapshots = _constraint_param_snapshots_for(
            self.term_modules
        )

    @property
    def weights(self):
        return self._weights

    @weights.setter
    def weights(self, value):
        # Plans and Metal transfers check the version. An inference tensor has
        # no counter and cannot be saved for coordinate gradients either.
        if value.is_inference():
            with torch.inference_mode(False):
                value = value.clone()
        self._weights = value

    def _has_custom_calls(self):
        # Hooks can be installed on individual terms after rendering or capture.
        return _global_score_hooks() or any(
            map(_score_module_has_custom_call, self.term_modules)
        )

    def _requires_eager_terms(self):
        # A caller can enable gradients after rendering. Native plans cache
        # casts even in inference, and parallel backward returns only dE/dxyz.
        return self._has_custom_calls() or _parameters_changed(self._score_parameters)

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
            i
            for i, term in enumerate(self.term_modules)
            if getattr(term, "block_neighbor_cutoff", None) is not None
        )
        self._shared_neighbor_cutoff = max(
            (
                self.term_modules[i].block_neighbor_cutoff
                for i in self._shared_neighbor_term_indices
            ),
            default=None,
        )

    def _shares_block_neighbors(self) -> bool:
        return len(self._shared_neighbor_term_indices) >= 2 or (
            self.movable_blocks is not None and bool(self._shared_neighbor_term_indices)
        )

    def _build_shared_block_neighbors(
        self, coords: torch.Tensor
    ) -> torch.Tensor | None:
        if not self._shares_block_neighbors():
            return None
        return self.term_modules[
            self._shared_neighbor_term_indices[0]
        ].build_compact_block_neighbors(
            coords, self._shared_neighbor_cutoff, movable_blocks=self.movable_blocks
        )


def _fused_ljlk_elec_range(modules):
    idx = next(
        (
            i
            for i, m in enumerate(modules)
            if isinstance(m, _FusedLJLKAndElecWholePoseModule)
        ),
        None,
    )
    if idx is None or not all(hasattr(m, "n_score_types") for m in modules[: idx + 1]):
        return idx, None
    wb = sum(m.n_score_types for m in modules[:idx])
    return idx, (wb, wb + modules[idx].n_score_types)


def _uses_registered_op(module, key, *, rotamers=False):
    ops = EnergyTerm._registered_term_class(key)._prepared_kernels()
    expected = ops.rotamer if rotamers else ops.pose
    return getattr(module, "term_score_poses", None) == expected


def _is_ljlk_elec_pair(first, second, *, rotamers=False):
    for module, key, name in zip((first, second), FUSED_PAIR_TERMS, FUSED_PAIR_NAMES):
        if (
            getattr(module, "classname", None) != name
            or getattr(module, "block_neighbor_cutoff", None) is None
            or not _uses_registered_op(module, key, rotamers=rotamers)
        ):
            return False
    return not any(p.requires_grad for t in (first, second) for p in t.parameters())


class _RenderedTopology:
    """Track the original index tensors without retaining the pose or coordinates."""

    def __init__(self, pose, *, distances=()):
        self.palette = weakref.ref(pose.packed_block_types)
        self.shape = pose.coords.shape
        self.device = pose.coords.device
        fields = ("block_type_ind", "block_coord_offset", "inter_residue_connections")
        version = pose._backend().array_version
        self.indices = {}
        for name in (*fields, *distances):
            index = getattr(pose, name)
            ver = version(index)
            snap = (
                index.detach().clone()
                if ver is not None
                and isinstance(index, torch.Tensor)
                and index.device.type == "cpu"
                else None
            )
            self.indices[name] = index, ver, snap

    def matches(self, pose):
        if (
            self.palette() is not pose.packed_block_types
            or self.shape != pose.coords.shape
            or self.device != pose.coords.device
        ):
            return False
        for name, (old, version, snap) in self.indices.items():
            if version is None or old._version != version:
                return False
            new = getattr(pose, name)
            if snap is not None:
                if (
                    not isinstance(new, torch.Tensor)
                    or new.device != snap.device
                    or new.dtype != snap.dtype
                    or not torch.equal(snap, new)
                ):
                    return False
            elif old is not new and (
                not isinstance(new, torch.Tensor)
                or old.device != new.device
                or old.dtype != new.dtype
                or not torch.equal(old, new)
            ):
                return False
        return True


_WHOLE_POSE_CACHE_MAXSIZE = 16


class _ConstraintSnapshot:
    """Validate an immutable ConstraintSet, its callback registry, and tensor contents."""

    __slots__ = ("constraint_set", "functions", "tensors", "valid")

    def __init__(self, cs: ConstraintSet):
        self.constraint_set = cs
        self.functions = tuple(cs.constraint_functions)
        raw_tensors = (
            cs.constraint_function_inds,
            cs.constraint_atoms,
            cs.constraint_params,
            cs.constraint_num_unique_blocks,
            cs.constraint_unique_blocks,
        )
        snapshots = []
        valid = True
        for t in raw_tensors:
            if (
                not isinstance(t, torch.Tensor)
                or t.is_inference()
                or t.requires_grad
                or _has_forward_ad_or_functorch(t)
            ):
                valid = False
                break
            snapshots.append((t, t._version, t.detach().clone()))
        self.tensors = tuple(snapshots)
        self.valid = valid

    def matches(self, cs: ConstraintSet | None) -> bool:
        if not self.valid or cs is not self.constraint_set:
            return False
        cur_functions = tuple(cs.constraint_functions)
        if len(cur_functions) != len(self.functions) or any(
            a is not b for a, b in zip(cur_functions, self.functions)
        ):
            return False
        cur_tensors = (
            cs.constraint_function_inds,
            cs.constraint_atoms,
            cs.constraint_params,
            cs.constraint_num_unique_blocks,
            cs.constraint_unique_blocks,
        )
        for cur, (t, ver, snap) in zip(cur_tensors, self.tensors):
            if (
                cur is not t
                or cur.requires_grad
                or cur._version != ver
                or _has_forward_ad_or_functorch(cur)
            ):
                return False
            if not torch.equal(cur.detach(), snap):
                return False
        return True


def _movable_mask_key(mask_np: numpy.ndarray) -> tuple:
    return (mask_np.shape, numpy.packbits(mask_np != 0).tobytes())


def _block_atom_indices(
    pose_stack: PoseStack, block_mask: torch.Tensor
) -> torch.Tensor:
    """Flat coordinate indices for real atoms in blocks selected by ``block_mask``."""
    max_block_atoms = int(pose_stack.packed_block_types.max_n_atoms)
    device = pose_stack.device
    if max_block_atoms == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    n_poses, max_pose_atoms = pose_stack.coords.shape[:2]
    selected = block_mask.to(dtype=torch.bool, device=device) & (
        pose_stack.block_type_ind.to(device=device) >= 0
    )
    n_atoms = torch.where(
        selected,
        pose_stack.n_ats_per_block.to(dtype=torch.int64, device=device),
        0,
    )
    local = torch.arange(max_block_atoms, device=device, dtype=torch.int64)
    valid = local < n_atoms[..., None]
    pose_base = (
        torch.arange(n_poses, device=device, dtype=torch.int64)[:, None]
        * max_pose_atoms
    )
    flat_base = (
        pose_stack.block_coord_offset.to(dtype=torch.int64, device=device) + pose_base
    )
    return (flat_base[..., None] + local)[valid]


def _real_block_atom_indices(pose_stack: PoseStack) -> torch.Tensor:
    return _block_atom_indices(pose_stack, pose_stack.block_type_ind >= 0)


def _indexed_coords_match(
    atom_indices: torch.Tensor | None,
    cached_coords: torch.Tensor | None,
    coords: torch.Tensor,
) -> bool:
    if atom_indices is None or atom_indices.numel() == 0:
        return True
    if cached_coords is None:
        return False
    return torch.equal(
        coords.detach().reshape(-1, 3).index_select(0, atom_indices),
        cached_coords,
    )


class _CachedWholePose:
    """Topology-validated cached template for repeated whole-pose rendering."""

    __slots__ = (
        "topology",
        "template",
        "full_template",
        "override_snapshot",
        "live_term_versions",
        "charge_overrides",
        "constraint_snapshot",
        "term_offsets",
        "coord_indices",
        "cached_coords",
    )

    def __init__(
        self,
        topology,
        template,
        override_snapshot,
        live_term_versions,
        charge_overrides,
        constraint_snapshot=None,
        full_template=None,
        term_offsets=None,
        coord_indices=None,
        cached_coords=None,
    ):
        self.topology = topology
        self.template = template
        self.full_template = full_template
        self.override_snapshot = override_snapshot
        self.live_term_versions = live_term_versions
        self.charge_overrides = charge_overrides
        self.constraint_snapshot = constraint_snapshot
        self.term_offsets = term_offsets
        self.coord_indices = coord_indices
        self.cached_coords = cached_coords


def _override_snapshot(terms) -> tuple:
    """Capture mutable term option mappings (e.g. ref_weights) for cache validation."""
    snapshots = []
    for term in terms:
        override = getattr(term, "weights_override", None)
        if override is not None:
            snapshots.append((id(term), term.value_source()))
    return tuple(snapshots)


def _live_term_param_versions(terms) -> dict:
    """Track mutable global parameter tensors read live at render time."""
    tensors = []
    for term in terms:
        gp = getattr(term, "global_params", None)
        if gp is None:
            continue
        gp_dict = getattr(gp, "__dict__", None)
        if gp_dict is None:
            continue
        for val in gp_dict.values():
            if isinstance(val, torch.Tensor) and val.is_floating_point():
                tensors.append(val)
    return _parameter_versions(tensors)


def _clone_nn_module_shell(src: torch.nn.Module) -> torch.nn.Module:
    dst = object.__new__(type(src))
    d = src.__dict__.copy()
    d["_parameters"] = src._parameters.copy()
    d["_buffers"] = src._buffers.copy()
    d["_non_persistent_buffers_set"] = src._non_persistent_buffers_set.copy()
    d["_modules"] = src._modules.copy()
    d["_backward_pre_hooks"] = OrderedDict()
    d["_backward_hooks"] = OrderedDict()
    d["_forward_hooks"] = OrderedDict()
    d["_forward_hooks_with_kwargs"] = OrderedDict()
    d["_forward_hooks_always_called"] = OrderedDict()
    d["_forward_pre_hooks"] = OrderedDict()
    d["_forward_pre_hooks_with_kwargs"] = OrderedDict()
    d["_state_dict_hooks"] = OrderedDict()
    d["_state_dict_pre_hooks"] = OrderedDict()
    d["_load_state_dict_pre_hooks"] = OrderedDict()
    d["_load_state_dict_post_hooks"] = OrderedDict()
    dst.__dict__ = d
    return dst


def _clone_term_module(
    src: torch.nn.Module, *, movable_blocks: torch.Tensor | None = None
) -> torch.nn.Module:
    dst = _clone_nn_module_shell(src)
    if type(src) is TermWholePoseScoringModule:
        is_ref = src.classname == "Ref"
        slot = getattr(src, "_movable_blocks_slot", None)
        new_params = []
        param_versions = {}
        for idx, p in enumerate(src.term_parameters):
            if slot is not None and idx == slot:
                mask_data = p.data.clone() if movable_blocks is None else movable_blocks
                new_params.append(torch.nn.Parameter(mask_data, requires_grad=False))
            elif isinstance(p, torch.nn.Parameter) and p.is_floating_point():
                # Clone tiny per-pose Ref buffers so caller in-place edits
                # never affect cached templates or sibling clones; wrap other
                # floating tables in fresh Parameter objects to isolate requires_grad_().
                data = p.data.clone() if (is_ref and idx < 2) else p.data
                wrapped = torch.nn.Parameter(data, requires_grad=False)
                new_params.append(wrapped)
                param_versions[wrapped] = (
                    None if wrapped.is_inference() else wrapped._version
                )
            elif isinstance(p, ConstraintSet):
                new_params.append(p)
                cp = p.constraint_params
                if isinstance(cp, torch.Tensor) and cp.is_floating_point():
                    param_versions[cp] = None if cp.is_inference() else cp._version
            else:
                new_params.append(p)
        dst.term_parameters = new_params
        dst._static_tail_f32 = (*dst.common_parameters, *new_params, False)
        dst._static_tail_f64 = None
        dst._parameter_versions = param_versions
    return dst


def _clone_whole_pose_module(
    template: "WholePoseScoringModule", weights: torch.Tensor
) -> "WholePoseScoringModule":
    cloned_mask = (
        None
        if template.movable_blocks is None
        else template.movable_blocks.detach().to(torch.int32).clone()
    )
    cloned_map = {}
    cloned_terms = []
    score_parameters = {}
    for term in template.term_modules:
        c = _clone_term_module(term, movable_blocks=cloned_mask)
        cloned_map[id(term)] = c
        cloned_terms.append(c)
        versions = getattr(c, "_parameter_versions", None)
        if versions:
            score_parameters.update(versions)
    cloned_terms_tuple = tuple(cloned_terms)

    cloned_exec = []
    for mod in template._execution_modules:
        if type(mod) is _FusedLJLKAndElecWholePoseModule:
            c = _clone_nn_module_shell(mod)
            c._modules["ljlk_module"] = cloned_map[id(mod.ljlk_module)]
            c._modules["elec_module"] = cloned_map[id(mod.elec_module)]
            cloned_exec.append(c)
        else:
            cloned_exec.append(cloned_map[id(mod)])

    dst = object.__new__(type(template))
    d = template.__dict__.copy()
    d["_weights"] = torch.nn.Parameter(
        weights.unsqueeze(1).detach().clone(), requires_grad=False
    )
    d["term_modules"] = cloned_terms_tuple
    d["_execution_modules"] = tuple(cloned_exec)
    d["_score_parameters"] = score_parameters
    d["_constraint_param_snapshots"] = _constraint_param_snapshots_for(
        cloned_terms_tuple
    )
    d["movable_blocks"] = cloned_mask
    d["_whole_pose_plan"] = None
    d["_whole_pose_plan_checked"] = False
    dst.__dict__ = d
    dst._reset_cuda_state()
    return dst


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
        self._prepared_packed_block_types = None
        self._prepared_versions = self._prepared_block_type_ids = None
        self._prepared_packed_annotation_names = ()
        self._setup_token = object()
        self._whole_pose_cache: OrderedDict[tuple, _CachedWholePose] = OrderedDict()

    device = property(
        lambda self: self._device, doc="Device holding the score weights."
    )

    def _clone_weights(self):
        cloned = type(self)(self._param_db, device=self._device)
        cloned._weights = self._weights.clone()
        cloned._trainable_weights = {
            channel: weight.clone()
            for channel, weight in self._trainable_weights.items()
        }
        return cloned

    def _prepare_weight(self, weight):
        dtype = self._weights.dtype
        if isinstance(weight, torch.Tensor):
            # Keep the autograd edge when storing a trainable scalar.
            weight = weight.reshape(()).to(dtype=dtype)
            return weight, weight.item()
        if dtype == torch.float32:
            value = ctypes.c_float(weight).value
        else:
            value = torch.as_tensor(weight, dtype=dtype, device="cpu").item()
        return value, value

    def _store_weight(self, channel, weight):
        # An in-place assignment of a trainable scalar would retain a CopySlices
        # graph that can only be differentiated once, even after reweighting.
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
        if channel in self._trainable_weights:
            return self._trainable_weights[channel]
        return self._weights[channel.value]

    @_reusable_setup
    def _create_term_for_score_type(self, st):
        from tmol.score.terms import ScoreTermFactory

        return ScoreTermFactory.create_term_for_score_type(
            st, self._param_db, device=self._device
        )

    def _term_membership_changed(self):
        self._weights_tensor = self._weight_indices_tensor = None
        self._whole_pose_cache.clear()

    @staticmethod
    def _render_terms(terms, render_fn):
        modules = []
        for term in terms:
            m = render_fn(term)
            m.n_score_types = len(term.score_types())
            if not getattr(term, "_is_stock", False):
                # The module can have a standard name but a different kernel.
                m._custom_score_term = True
            modules.append(m)
        return modules

    def _prepare_pose(self, pose_stack):
        # All terms must see the same layout, including during a later backward.
        pose_stack = pose_stack._snapshot_host_topology(versioned=True)
        self.pre_work_initialization(pose_stack)
        return pose_stack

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
        total per pose. Use ``sum_terms=False`` for individual contributions in
        ``all_score_types()`` order. Render again after changing the topology.

        ``movable_blocks`` marks blocks that can change. By default the scorer
        includes the constant energy of the frozen context at render time.
        Set ``include_frozen_energy=False`` to omit that offset.

        For a fixed CUDA layout, ``cuda_graph`` accepts ``"forward"`` for
        inference, ``"forward_backward"`` for gradients, or ``True`` for both.
        Replay reuses buffers. Clone inference outputs you need to keep and
        use ``cuda_graph=False`` for multiple forwards before backward.
        """
        pose_stack = self._prepare_pose(pose_stack)
        plan = (
            None
            if cuda_graph or not _allow_mps_offload
            else self._mps_offload_plan(pose_stack, _MPS_WHOLE_POSE_SCORE_TYPES)
        )
        mask_np = _normalized_movable_blocks_np(pose_stack, movable_blocks)
        mask = (
            None
            if mask_np is None
            else torch.as_tensor(mask_np, device=pose_stack.device, dtype=torch.int32)
        )
        terms = self.all_terms()
        cs = pose_stack.get_constraint_set()
        effective_cs = (
            cs
            if cs is not None
            and any(ScoreType.constraint in t.score_types() for t in terms)
            else None
        )
        cacheable = (
            not cuda_graph
            and plan is None
            and not self._trainable_weights
            and not _global_score_hooks()
            and pose_stack.device.type in ("cpu", "cuda")
            and all(getattr(t, "_is_stock", False) for t in terms)
        )
        cache_key = None
        charge_overrides = None
        if cacheable:
            charge_overrides = charge_override_settings(
                pose_stack.packed_block_types.active_block_types
            )
            cpu_threads = (
                torch.get_num_threads() if pose_stack.device.type == "cpu" else 0
            )
            mask_key = None if mask_np is None else _movable_mask_key(mask_np)
            restore_frozen = mask is not None and bool(include_frozen_energy)
            cache_key = (
                id(pose_stack.packed_block_types),
                id(pose_stack.block_type_ind),
                pose_stack.coords.shape,
                pose_stack.coords.device,
                self._terms_version,
                self._options_version,
                cpu_threads,
                None if effective_cs is None else id(effective_cs),
                mask_key,
                restore_frozen,
                pose_stack.coords.dtype if restore_frozen else None,
            )
            entry = self._whole_pose_cache.get(cache_key)
            if entry is not None:
                cs_ok = (
                    entry.constraint_snapshot is None and effective_cs is None
                ) or (
                    entry.constraint_snapshot is not None
                    and entry.constraint_snapshot.matches(effective_cs)
                )
                if (
                    cs_ok
                    and entry.topology.matches(pose_stack)
                    and not _parameters_changed(entry.template._score_parameters)
                    and not _parameters_changed(entry.live_term_versions)
                    and entry.override_snapshot == _override_snapshot(terms)
                    and entry.charge_overrides == charge_overrides
                ):
                    self._whole_pose_cache.move_to_end(cache_key)
                    cloned = _clone_whole_pose_module(
                        entry.template, self.weights_tensor()
                    )
                    if entry.full_template is not None:
                        term_offsets = _resolve_frozen_term_offsets(
                            entry, cloned, pose_stack.coords
                        )
                        return FrozenContextScoringModule(cloned, term_offsets)
                    return cloned
                self._whole_pose_cache.pop(cache_key, None)

        modules = self._render_terms(
            terms, lambda t: t.render_whole_pose_scoring_module(pose_stack)
        )
        scoring_module, unmasked_template = _whole_pose_module(
            self.weights_tensor(),
            modules,
            pose_stack,
            mask,
            include_frozen_energy,
            return_unmasked=cache_key is not None,
        )
        is_frozen_ctx = type(scoring_module) is FrozenContextScoringModule
        base_module = scoring_module._masked if is_frozen_ctx else scoring_module
        rendered_topology = None
        if pose_stack.device.type in ("cpu", "cuda"):
            spatial = base_module._shared_neighbor_term_indices
            rendered_topology = _RenderedTopology(
                pose_stack, distances=("near_blocks", "bondsep") if spatial else ()
            )
            if mask is None:
                scoring_module._rendered_topology = rendered_topology
        if plan is not None and not scoring_module._has_trainable_term_parameters:
            scoring_module = _offload_whole_pose(plan, terms, scoring_module)
        elif cuda_graph:
            scoring_module.enable_cuda_graphs(
                pose_stack.coords, mode="both" if cuda_graph is True else cuda_graph
            )
        if mask is None and self._param_db is not None:
            # OptH can reuse this context at export without extending its lifetime.
            scoring_module._param_db_ref = weakref.ref(self._param_db)
        cs_snapshot = (
            None if effective_cs is None else _ConstraintSnapshot(effective_cs)
        )
        if (
            cache_key is not None
            and rendered_topology is not None
            and (cs_snapshot is None or cs_snapshot.valid)
            and type(base_module) is WholePoseScoringModule
            and not base_module._has_trainable_term_parameters
            and all(
                type(m) in (TermWholePoseScoringModule, ZeroTermPoseScoringModule)
                for m in base_module.term_modules
            )
        ):
            term_offsets = None
            returned_offsets = None
            coord_indices = None
            cached_coords = None
            if is_frozen_ctx:
                returned_offsets = scoring_module._term_offsets.detach()
                coord_indices = _real_block_atom_indices(pose_stack)
                if bool(torch.isfinite(returned_offsets).all()):
                    term_offsets = returned_offsets.clone()
                    if coord_indices.numel() > 0:
                        cached_coords = (
                            pose_stack.coords.detach()
                            .reshape(-1, 3)
                            .index_select(0, coord_indices)
                            .clone()
                        )
            self._whole_pose_cache[cache_key] = _CachedWholePose(
                topology=rendered_topology,
                template=base_module,
                override_snapshot=_override_snapshot(terms),
                live_term_versions=_live_term_param_versions(terms),
                charge_overrides=charge_overrides,
                constraint_snapshot=cs_snapshot,
                full_template=unmasked_template if is_frozen_ctx else None,
                term_offsets=term_offsets,
                coord_indices=coord_indices,
                cached_coords=cached_coords,
            )
            if len(self._whole_pose_cache) > _WHOLE_POSE_CACHE_MAXSIZE:
                self._whole_pose_cache.popitem(last=False)
            cloned = _clone_whole_pose_module(base_module, self.weights_tensor())
            if is_frozen_ctx:
                return FrozenContextScoringModule(cloned, returned_offsets.clone())
            return cloned
        return scoring_module

    @_reusable_setup
    def render_block_pair_scoring_module(
        self,
        pose_stack: PoseStack,
        *,
        movable_blocks: torch.Tensor | None = None,
        interaction_only: bool = False,
    ) -> "BlockPairScoringModule":
        """Render a scorer returning weighted block-pair energies.

        The result has shape ``[n_poses, max_n_blocks, max_n_blocks]``.
        Use ``interaction_only=True`` when reading only off-diagonal entries:
        this skips terms that contribute only to the diagonal. With
        ``movable_blocks``, entries for fixed blocks can omit constant terms.
        """
        pose_stack = self._prepare_pose(pose_stack)
        term_modules = self._render_terms(
            self.all_terms(),
            lambda t: t.render_block_pair_scoring_module(
                pose_stack, interaction_only=interaction_only
            ),
        )
        mask = normalized_movable_blocks(pose_stack, movable_blocks)
        _declare_movable_blocks(term_modules, mask)
        module = BlockPairScoringModule(
            self.weights_tensor(),
            term_modules,
            mask,
            max_n_blocks=pose_stack.max_n_blocks,
        )
        if (
            interaction_only
            and pose_stack.device.type == "cuda"
            and module._active_term_modules
        ):
            owners = (
                rendered
                for rendered in term_modules
                for _ in range(rendered.n_score_types)
            )
            lanes = [
                i
                for i, owner in enumerate(owners)
                if not isinstance(owner, ZeroTermPoseScoringModule)
            ]
            if len(lanes) < module.weights.shape[0]:
                module._interaction_lanes = torch.tensor(lanes, device="cpu").to(
                    pose_stack.device, non_blocking=True
                )
        return module

    @_reusable_setup
    def render_rotamer_scoring_module(
        self,
        pose_stack: PoseStack,
        rotamer_set: RotamerSet,
        *,
        _allow_mps_offload: bool = True,
    ) -> "RotamerScoringModule":
        """Render a weighted scorer for the candidate conformers in ``rotamer_set``.

        Pass rotamer coordinates to get a sparse COO tensor of pair energies.
        Call ``coalesce()`` before reading its indices or values.
        """
        pose_stack = self._prepare_pose(pose_stack)
        plan = (
            self._mps_offload_plan(
                pose_stack, _MPS_ROTAMER_SCORE_TYPES, rotamer_set=rotamer_set
            )
            if _allow_mps_offload
            else None
        )
        terms = self.all_terms()
        modules = self._render_terms(
            terms, lambda t: t.render_rotamer_scoring_module(pose_stack, rotamer_set)
        )
        weights = self.weights_tensor()
        cpu = RotamerScoringModule(weights, modules)
        if plan is None or cpu._has_trainable_term_parameters:
            return cpu
        host, gpu = plan.split_modules(terms, modules)
        return OffloadedRotamerScoringModule(
            plan,
            cpu,
            RotamerScoringModule(weights[plan.host_lanes], host) if host else None,
            RotamerScoringModule(weights[plan.gpu_lanes].to("mps"), gpu),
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
        terms = self.configured_terms()

        pbt = pose_stack.packed_block_types
        versions = (self._terms_version, self._options_version)
        same_object = (
            pbt is self._prepared_packed_block_types
            and versions == self._prepared_versions
            and getattr(pbt, "_score_setup_token", None) is self._setup_token
        )
        if not same_object:
            bt_ids = tuple(id(bt) for bt in pbt.active_block_types)
            prev = self._prepared_packed_block_types
            same_bts = (
                prev is not None
                and versions == self._prepared_versions
                and bt_ids == self._prepared_block_type_ids
                and getattr(prev, "_score_setup_token", None) is self._setup_token
            )
            if same_bts:
                for name in self._prepared_packed_annotation_names:
                    setattr(pbt, name, getattr(prev, name))
            else:
                # Native terms prepare or restore their residue annotations in
                # packed setup. Preserve the separate hook for legacy terms.
                for term in terms:
                    if getattr(term, "_native", None) is None:
                        for bt in pbt.active_block_types:
                            term.setup_block_type(bt)

            before = dict(vars(pbt))
            for energy_term in terms:
                energy_term.setup_packed_block_types(pbt)
            annotations = {
                n for n, v in vars(pbt).items() if n not in before or before[n] is not v
            } | {n for n in self._prepared_packed_annotation_names if hasattr(pbt, n)}
            self._prepared_packed_annotation_names = tuple(sorted(annotations))
            self._prepared_block_type_ids = bt_ids
            self._prepared_packed_block_types = pbt
            self._prepared_versions = versions
            pbt._score_setup_token = self._setup_token
        for energy_term in terms:
            energy_term.setup_poses(pose_stack)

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
        """Read a YAML ``.sfxn`` file with ``version``, ``weights`` and optional ``options``.

        Map score type names to numeric weights in ``weights``. Use the same
        ``param_db`` and device as the pose you intend to score.
        """
        return cls(param_db, device=device)._load_weights(path)


def _ljlk_elec_native_arguments(ljlk, elec, coords, flat_coords=None):
    ljlk_tail = ljlk._static_tail_for_coords(coords)
    elec_tail = elec._static_tail_for_coords(coords)
    n_common = len(ljlk.common_parameters)
    lp = ljlk_tail[n_common:-1]
    ep = elec_tail[len(elec.common_parameters) : -1]
    return (
        coords.flatten(start_dim=0, end_dim=-2) if flat_coords is None else flat_coords,
        # The final common parameter is max_n_rots_per_pose, not a tensor.
        [*ljlk_tail[: n_common - 1], *lp[:3], *ljlk_elec_payload(lp, ep)],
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
        block_types = ljlk_module.common_parameters[3]
        self.n_valid_rots = (
            int((block_types >= 0).sum().item())
            if block_types.is_cuda and block_types.numel() >= 1024
            else -1
        )

    def build_compact_block_neighbors(self, coords, reach, movable_blocks=None):
        return self.ljlk_module.build_compact_block_neighbors(
            coords, reach, movable_blocks
        )

    def forward(
        self,
        coords,
        shared_block_neighbors=None,
        score_weights=None,
        *,
        flat_coords=None,
    ):
        if shared_block_neighbors is None or coords.device.type == "mps":
            return torch.cat(
                (
                    self.ljlk_module(coords, shared_block_neighbors),
                    self.elec_module(coords, shared_block_neighbors),
                ),
                dim=0,
            )
        flat, tensors = _ljlk_elec_native_arguments(
            self.ljlk_module, self.elec_module, coords, flat_coords
        )
        tensors.append(shared_block_neighbors)
        weighted = score_weights is not None
        weights = (
            score_weights.to(dtype=coords.dtype) if weighted else coords.new_empty(0)
        )
        return _load_bridge().ljlk_elec_pose_score(
            flat, tensors, weights, weighted, self.n_valid_rots
        )[0]


def _whole_pose_execution_modules(term_modules):
    grouped, index = [], 0
    while index < len(term_modules):
        if index + 1 < len(term_modules):
            first, second = term_modules[index], term_modules[index + 1]
            if _is_ljlk_elec_pair(first, second):
                grouped.append(_FusedLJLKAndElecWholePoseModule(first, second))
                index += 2
                continue
        grouped.append(term_modules[index])
        index += 1
    return tuple(grouped)


def _score_module_has_custom_call(module):
    return bool(
        module._compiled_call_impl is not None
        or "_custom_score_term" in module.__dict__
        or "forward" in module.__dict__
        or module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
    )


def _global_score_hooks():
    return bool(
        nn_module._global_forward_pre_hooks
        or nn_module._global_forward_hooks
        or nn_module._global_backward_pre_hooks
        or nn_module._global_backward_hooks
    )


def _can_capture_score_term(term):
    # Hooks can change the derivative of a native score.
    if _score_module_has_custom_call(term):
        return False
    if type(term) is _FusedLJLKAndElecWholePoseModule:
        return True
    if type(term) is not TermWholePoseScoringModule:
        return False
    key = TERM_KEY_BY_NAME.get(term.classname)
    spec = NATIVE_SCORES.get(key)
    # The water stage retains its own backward pass.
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
    def backward(ctx, upstream):
        weights, *derivatives = ctx.saved_tensors
        if derivatives and upstream.is_cuda and not torch.is_grad_enabled():
            return (
                ctx.native(derivatives, ctx.offsets, weights, upstream).reshape(
                    ctx.shape
                ),
                upstream,
                None,
                None,
            )
        gradient = None
        for offset, deriv in reversed(list(zip(ctx.offsets, derivatives))):
            ch = deriv.shape[0]
            scale = weights[offset : offset + ch] * upstream
            w = deriv.reshape(ch, *ctx.shape) * scale[:, :, None, None]
            contrib = w[0] if ch == 1 else w.sum(0)
            gradient = contrib if gradient is None else gradient + contrib
        return gradient, upstream, None, None


def _declare_movable_blocks(term_modules, mask) -> torch.Tensor | None:
    # Newly rendered terms already have an empty mask.
    if mask is None:
        return None
    value = mask.detach().to(torch.int32).clone()
    for m in term_modules:
        slot = getattr(m, "_movable_blocks_slot", None)
        if slot is not None:
            m.term_parameters[slot] = torch.nn.Parameter(value, requires_grad=False)
            m._build_static_tails(bool(m._static_tail_f32[-1]))
    return value


def _empty_score_lanes(coords, *dims):
    # Keep a zero coordinate derivative. The caller weights the result in place.
    return coords[:0].reshape(0, coords.shape[0], *dims).clone()


def _resolve_frozen_term_offsets(
    entry: _CachedWholePose,
    cloned: "WholePoseScoringModule",
    coords: torch.Tensor,
) -> torch.Tensor:
    """Return cached finite frozen-context offsets or recompute and update cache."""
    if entry.term_offsets is not None and _indexed_coords_match(
        entry.coord_indices,
        entry.cached_coords,
        coords,
    ):
        return entry.term_offsets.clone()
    with torch.no_grad():
        detached = coords.detach()
        term_offsets = entry.full_template.unweighted_scores(
            detached
        ) - cloned.unweighted_scores(detached)
    if bool(torch.isfinite(term_offsets).all()):
        entry.term_offsets = term_offsets.detach().clone()
        if entry.coord_indices is not None and entry.coord_indices.numel() > 0:
            entry.cached_coords = (
                detached.reshape(-1, 3).index_select(0, entry.coord_indices).clone()
            )
    else:
        entry.term_offsets = None
        entry.cached_coords = None
    return term_offsets.clone()


def _whole_pose_module(
    weights,
    term_modules,
    pose_stack,
    mask,
    include_frozen_energy=True,
    *,
    return_unmasked: bool = False,
):
    restore_frozen = mask is not None and include_frozen_energy
    unmasked_template = None
    if restore_frozen:
        unmasked = WholePoseScoringModule(weights, term_modules)
        if (
            return_unmasked
            and not unmasked._has_trainable_term_parameters
            and all(
                type(m) in (TermWholePoseScoringModule, ZeroTermPoseScoringModule)
                for m in term_modules
            )
        ):
            unmasked_template = _clone_whole_pose_module(unmasked, weights)
        with torch.no_grad():
            coords = pose_stack.coords.detach()
            reference = unmasked.unweighted_scores(coords)
    owned_mask = _declare_movable_blocks(term_modules, mask)
    masked = WholePoseScoringModule(weights, term_modules, movable_blocks=owned_mask)
    if not restore_frozen:
        return masked, None
    with torch.no_grad():
        offset = reference - masked.unweighted_scores(coords)
    return FrozenContextScoringModule(masked, offset), unmasked_template


def _offload_whole_pose(plan, terms, cpu):
    """Split a finished scorer so both devices use the same frozen reference."""
    host, gpu = plan.split_modules(terms, cpu.term_modules)

    def part(modules, lanes, device):
        mask = cpu.movable_blocks
        scorer = WholePoseScoringModule(
            cpu.weights[lanes, 0].to(device),
            modules,
            movable_blocks=None if mask is None else mask.to(device),
        )
        if isinstance(cpu, FrozenContextScoringModule):
            return FrozenContextScoringModule(
                scorer, cpu._term_offsets[lanes].to(device)
            )
        return scorer

    return OffloadedWholePoseScoringModule(
        plan,
        cpu,
        part(host, plan.host_lanes, "cpu") if host else None,
        part(gpu, plan.gpu_lanes, "mps"),
    )


class _WholePoseValueAndGrad:
    """Direct scoring for both ordinary and frozen-context whole-pose plans."""

    offset = None

    def value_and_grad(
        self,
        coords: torch.Tensor,
        *,
        copy_grad: bool = True,
        use_graph: bool | None = None,
    ):
        plan = self._get_whole_pose_plan(coords)
        if plan is None:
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
        # A replacement must reach both the movable score and the frozen offset.
        self._masked.weights = value

    @property
    def offset(self):
        weights = self.weights
        cacheable = not (
            (torch.is_grad_enabled() and weights.requires_grad)
            or torch.is_inference_mode_enabled()
            or weights.is_inference()
            or self._term_offsets.is_inference()
            or _has_forward_ad_or_functorch(weights)
            or _has_forward_ad_or_functorch(self._term_offsets)
        )
        if cacheable and weights.is_cuda:
            if weights.device.index == torch.cuda.current_device():
                cacheable = not torch.cuda.is_current_stream_capturing()
            else:
                with torch.cuda.device(weights.device):
                    cacheable = not torch.cuda.is_current_stream_capturing()
        if not cacheable:
            return (weights * self._term_offsets).sum(dim=0)
        ver, cached = weights._version, self._cached_weights_key
        if cached is None or cached[0] is not weights or cached[1] != ver:
            self._cached_offset = (weights * self._term_offsets).sum(dim=0)
            self._cached_weights_key = (weights, ver)
        return self._cached_offset

    def __getattr__(self, name):
        return getattr(self._masked, name)

    def unweighted_scores(self, coords):
        return self._masked.unweighted_scores(coords) + self._term_offsets

    def __call__(self, coords, sum_terms=True, apply_weights=True):
        if sum_terms and apply_weights:
            self._masked._maybe_capture_deferred_cuda_graphs(
                coords, frozen_offset=self._term_offsets
            )
            captured = replay_scoring_graph(
                self._masked._cuda_graphs, self._masked, coords
            )
            if captured is not None:
                return captured + self.offset
            plan = self._masked._get_whole_pose_plan(coords)
            if plan is not None:
                return plan(
                    coords,
                    self.weights,
                    frozen_offset=self.offset,
                    shared_block_neighbors_fn=self._masked._build_shared_block_neighbors,
                )
            return self._masked(coords) + self.offset
        scores = self.unweighted_scores(coords)
        if apply_weights:
            scores = scores * self.weights
        return scores.sum(dim=0) if sum_terms else scores

    def enable_plan_cuda_graph(self, example_coords: torch.Tensor) -> bool:
        return self._masked.enable_plan_cuda_graph(example_coords)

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
        self._execution_modules = _whole_pose_execution_modules(self.term_modules)
        from tmol._cpp_lib import _native

        self._native_score_capture = getattr(_native, "_ScoreCapture", None)
        self._native_score_gradient = getattr(_native, "_score_gradient", None)
        self._native_whole_pose_plan_op = getattr(_native, "_whole_pose_plan", None)
        self._whole_pose_plan = None
        self._whole_pose_plan_checked = False
        self._capture_score_terms = (
            sum(_can_capture_score_term(t) for t in self._execution_modules) >= 2
        )
        self._cpu_term_workers = _cpu_score_term_worker_count(
            len(self._execution_modules), weights.device
        )
        self._fused_ljlk_elec_module_index, self._fused_ljlk_elec_weight_range = (
            _fused_ljlk_elec_range(self._execution_modules)
        )
        cpu_threads = torch.get_num_threads() if weights.device.type == "cpu" else 1
        self._cpu_sharded_term_indices = tuple(
            i
            for i, term in enumerate(self._execution_modules)
            if getattr(term, "block_neighbor_cutoff", None) is not None
            and getattr(term, "classname", None) not in _UNSHARDED_PAIR_TERMS
        )
        self._cpu_pair_shards = (
            min(8, max(2, cpu_threads // 2))
            if self._cpu_sharded_term_indices and cpu_threads >= 2
            else 0
        )
        n_sharded = len(self._cpu_sharded_term_indices) * self._cpu_pair_shards
        self._cpu_sharded_workers = min(
            cpu_threads,
            n_sharded
            + len(self._execution_modules)
            - len(self._cpu_sharded_term_indices),
        )
        self._init_shared_block_neighbors()
        self._reset_cuda_state()

    def _reset_cuda_state(self):
        self._cuda_term_streams: tuple[torch.cuda.Stream, ...] | None = None
        self._cuda_graphs = {}
        self._deferred_cuda_graph_mode: str | None = None
        self._use_plan_cuda_graph = False
        self._cuda_forward_graph_uses_fused_execution = False
        self._cuda_forward_graph_uses_weighted_fusion = False

    def _score_with_gradients(self, coords):
        flat = coords.flatten(0, -2)
        neighbors = self._build_shared_block_neighbors(coords)
        terms = self._execution_modules if neighbors is not None else self.term_modules
        scores, offset = [], 0
        with self._native_score_capture() as capture:
            for term in terms:
                if type(
                    term
                ) is ZeroTermPoseScoringModule and not _score_module_has_custom_call(
                    term
                ):
                    score = term.forward(coords.detach())
                else:
                    capture.select_term(offset, _can_capture_score_term(term))
                    score = self._call_term(term, coords, neighbors, flat_coords=flat)
                scores.append(score)
                offset += score.shape[0]
        return _WholePoseScore.apply(
            coords, torch.cat(scores).mul_(self.weights).sum(0), self, capture
        )

    @staticmethod
    def _call_term(
        term,
        coords,
        shared_block_neighbors,
        fused_score_weights=None,
        *,
        flat_coords=None,
    ):
        if fused_score_weights is not None:
            return term.forward(
                coords,
                shared_block_neighbors,
                fused_score_weights,
                flat_coords=flat_coords,
            )
        if (
            flat_coords is not None
            and type(term)
            in (TermWholePoseScoringModule, _FusedLJLKAndElecWholePoseModule)
            and not _score_module_has_custom_call(term)
        ):
            return term.forward(coords, shared_block_neighbors, flat_coords=flat_coords)
        if (
            shared_block_neighbors is not None
            and getattr(term, "block_neighbor_cutoff", None) is not None
        ):
            return term(coords, shared_block_neighbors)
        return term(coords)

    def _can_use_weighted_fused_default(self, coords: torch.Tensor) -> bool:
        needs_gradient = torch.is_grad_enabled() and coords.requires_grad
        if (
            (torch.is_grad_enabled() and self.weights.requires_grad)
            or not self._shares_block_neighbors()
            or self._fused_ljlk_elec_weight_range is None
            or not _use_weighted_fused_score(
                coords,
                force_for_cuda_graph=getattr(
                    self, "_force_weighted_fusion_for_cuda_graph", False
                ),
                needs_gradient=needs_gradient,
            )
        ):
            return False
        if coords.device.type == "cuda" or self._cpu_term_workers < 2:
            return True
        return self._cpu_pair_shards >= 2 and (
            needs_gradient or self._cpu_pair_shards <= 2
        )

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
        """Build the fixed operands independently of the current call's hooks."""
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
        if plan is not None and not plan._extra_terms:
            self._use_plan_cuda_graph = True
            return True
        return False

    def __call__(
        self,
        coords: torch.Tensor,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        if sum_terms and apply_weights:
            self._maybe_capture_deferred_cuda_graphs(coords)
        if self._cuda_graphs and sum_terms and apply_weights:
            captured = replay_scoring_graph(self._cuda_graphs, self, coords)
            if captured is not None:
                return captured
        if (
            not torch.is_grad_enabled()
            and coords.requires_grad
            and not _has_forward_ad_or_functorch(coords)
        ):
            coords = coords.detach()
        if sum_terms and apply_weights:
            plan = self._get_whole_pose_plan(coords)
            if plan is not None:
                return plan(
                    coords,
                    self.weights,
                    shared_block_neighbors_fn=self._build_shared_block_neighbors,
                )
            # A single channel needs neither concatenation nor reduction.
            if self.weights.shape[0] == 1 and self.movable_blocks is None:
                return self.term_modules[0](coords)[0] * self.weights[0]
            if self._requires_eager_terms():
                return (self.unweighted_scores(coords) * self.weights).sum(dim=0)
        if (
            sum_terms
            and apply_weights
            and torch.is_grad_enabled()
            and coords.requires_grad
            and self._native_score_capture is not None
            and self._capture_score_terms
            and coords.dim() == 3
            and coords.dtype == torch.float32
            and coords.dtype == self.weights.dtype
            and not self.weights.requires_grad
            and not self._can_use_weighted_fused_default(coords)
            and (
                coords.is_cuda
                and coords.numel() < _CUDA_PARALLEL_GRAD_SCORE_MIN_COORD_ELEMENTS
                or coords.device.type == "cpu"
                and self._cpu_term_workers < 2
            )
        ):
            return self._score_with_gradients(coords)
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
        if not self.term_modules:
            return _empty_score_lanes(coords)
        needs_grad = torch.is_grad_enabled() and coords.requires_grad
        shared_nbrs = self._build_shared_block_neighbors(coords)
        if self._requires_eager_terms():
            # Call each original module once, without pair fusion or sharding.
            return torch.cat(
                [self._call_term(m, coords, shared_nbrs) for m in self.term_modules]
            )
        exec_mods = (
            self._execution_modules if shared_nbrs is not None else self.term_modules
        )
        active = tuple(
            i
            for i, m in enumerate(exec_mods)
            if not isinstance(m, ZeroTermPoseScoringModule)
        )
        min_elems = (
            _CUDA_PARALLEL_GRAD_SCORE_MIN_COORD_ELEMENTS
            if needs_grad
            else _CUDA_PARALLEL_SCORE_MIN_COORD_ELEMENTS
        )
        if (
            coords.device.type == "cuda"
            and len(active) >= 2
            and coords.numel() >= min_elems
        ):
            cuda_scores = self._parallel_cuda_scores(
                coords, needs_grad, shared_nbrs, exec_mods, active, fused_score_weights
            )
            if cuda_scores is not None:
                return torch.cat(cuda_scores, dim=0)

        cpu_workers = self._cpu_term_workers
        if exec_mods is not self._execution_modules:
            cpu_workers = min(
                cpu_workers, _cpu_score_term_worker_count(len(exec_mods), coords.device)
            )
        if self._cpu_pair_shards >= 2 and shared_nbrs is not None:
            sharded = self._parallel_cpu_sharded_scores(
                coords, needs_grad, shared_nbrs, fused_score_weights
            )
            if sharded is not None:
                return sharded
        if cpu_workers < 2:
            flat = None if coords.dim() < 2 else coords.flatten(0, -2)
            return torch.cat(
                [
                    self._call_term(
                        term,
                        coords,
                        shared_nbrs,
                        (
                            fused_score_weights
                            if i == self._fused_ljlk_elec_module_index
                            else None
                        ),
                        flat_coords=flat,
                    )
                    for i, term in enumerate(exec_mods)
                ],
                dim=0,
            )

        executor = _cpu_score_term_executor(cpu_workers)
        if needs_grad:
            return _ParallelScoreTerms.apply(
                coords, shared_nbrs, executor, exec_mods, *_cpu_autocast_context()
            )
        return torch.cat(
            _run_cpu_score_calls(executor, exec_mods, coords, shared_nbrs), dim=0
        )

    def _parallel_cpu_sharded_scores(
        self,
        coords: torch.Tensor,
        needs_grad: bool,
        shared_block_neighbors: torch.Tensor,
        fused_score_weights: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self._cpu_sharded_workers < 2:
            return None
        desired = (
            min(self._cpu_pair_shards, 4)
            if coords.numel() < 16 * 1024
            else self._cpu_pair_shards
        )
        n_shards = min(desired, max(1, int(shared_block_neighbors[0])))
        if n_shards < 2 and fused_score_weights is None:
            return None
        shards = _split_block_neighbors(shared_block_neighbors, n_shards)
        calls, n_pieces = [], []
        for i, term in enumerate(self._execution_modules):
            pieces = (
                shards
                if i in self._cpu_sharded_term_indices
                else [shared_block_neighbors]
            )
            w = fused_score_weights if i == self._fused_ljlk_elec_module_index else None
            calls.extend(
                partial(
                    self._call_term,
                    term,
                    shared_block_neighbors=piece,
                    fused_score_weights=w,
                )
                for piece in pieces
            )
            n_pieces.append(len(pieces))

        executor = _cpu_score_term_executor(self._cpu_sharded_workers)
        if needs_grad:
            combined = _ParallelScoreTerms.apply(
                coords, None, executor, calls, *_cpu_autocast_context()
            )
        else:
            combined = torch.cat(_run_cpu_score_calls(executor, calls, coords), dim=0)

        term_scores, row = [], 0
        for i, (term, pieces) in enumerate(zip(self._execution_modules, n_pieces)):
            width = (
                1
                if fused_score_weights is not None
                and i == self._fused_ljlk_elec_module_index
                else term.n_score_types
            )
            term_scores.append(
                combined[row : row + pieces * width].reshape(pieces, width, -1).sum(0)
            )
            row += pieces * width
        return torch.cat(term_scores, dim=0)

    def _parallel_cuda_scores(
        self,
        coords: torch.Tensor,
        needs_grad: bool,
        shared_block_neighbors: torch.Tensor | None,
        execution_modules: Sequence[torch.nn.Module],
        active_term_indices: Sequence[int],
        fused_score_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...] | None:
        if self._cuda_term_streams is None or len(self._cuda_term_streams) != len(
            active_term_indices
        ):
            with torch.cuda.device(coords.device):
                if torch.cuda.is_current_stream_capturing():
                    return None
            self._cuda_term_streams = tuple(
                torch.cuda.Stream(device=coords.device) for _ in active_term_indices
            )

        current = torch.cuda.current_stream(coords.device)
        scores: list[torch.Tensor | None] = [
            m(coords) if isinstance(m, ZeroTermPoseScoringModule) else None
            for m in execution_modules
        ]
        term_coords = (
            tuple(coords.view_as(coords) for _ in active_term_indices)
            if needs_grad
            else (coords,) * len(active_term_indices)
        )
        for stream, i, term_in in zip(
            self._cuda_term_streams, active_term_indices, term_coords
        ):
            stream.wait_stream(current)
            term_in.record_stream(stream)
            term = execution_modules[i]
            nbrs = (
                shared_block_neighbors
                if shared_block_neighbors is not None
                and getattr(term, "block_neighbor_cutoff", None) is not None
                else None
            )
            if nbrs is not None:
                nbrs.record_stream(stream)
            with torch.cuda.stream(stream):
                scores[i] = self._call_term(
                    term,
                    term_in,
                    nbrs,
                    (
                        fused_score_weights
                        if i == self._fused_ljlk_elec_module_index
                        else None
                    ),
                )
        for stream, i in zip(self._cuda_term_streams, active_term_indices):
            current.wait_stream(stream)
            assert scores[i] is not None
            scores[i].record_stream(current)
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
            self._cuda_forward_graph_uses_fused_execution = fused
            self._cuda_forward_graph_uses_weighted_fusion = fused
        # Forward capture retains parallel term streams. The backward graph
        # needs a separate module that can outlive the enclosing scorer.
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
        # The scorer owns the capture. Retain the plan and its tensors here,
        # since retaining the scorer would also keep both graphs alive.
        with torch.enable_grad():
            plan = self._get_whole_pose_plan(example_coords)
        return _DefaultWholePoseScoringModule(
            self.weights,
            self._execution_modules,
            movable_blocks=self.movable_blocks,
            frozen_offset=frozen_offset,
            force_weighted_fusion_for_cuda_graph=True,
            plan=plan,
        )


class _DefaultWholePoseScoringModule(torch.nn.Module, _SharedBlockNeighbors):
    """Graph-capturable default reduction for a whole-pose scorer."""

    def __init__(
        self,
        weights,
        term_modules,
        *,
        movable_blocks=None,
        frozen_offset=None,
        force_weighted_fusion_for_cuda_graph=False,
        plan=None,
    ):
        super().__init__()
        self.movable_blocks, self.frozen_offset, self.weights = (
            movable_blocks,
            frozen_offset,
            weights,
        )
        self.term_modules = torch.nn.ModuleList(term_modules)
        self._plan = plan
        self._force_weighted_fusion_for_cuda_graph = (
            force_weighted_fusion_for_cuda_graph
        )
        self._init_shared_block_neighbors()
        self._fused_module_index, self._fused_weight_range = _fused_ljlk_elec_range(
            self.term_modules
        )

    def forward(self, coords):
        if self._plan is not None:
            weighted_off = (
                (self.weights * self.frozen_offset).sum(dim=0)
                if self.frozen_offset is not None
                else None
            )
            return self._plan(
                coords,
                self.weights,
                frozen_offset=weighted_off,
                shared_block_neighbors_fn=self._build_shared_block_neighbors,
            )
        scores = self._score(coords)
        if self.frozen_offset is not None:
            scores = scores + (self.weights * self.frozen_offset).sum(dim=0)
        return scores

    def _score(self, coords):
        if not self.term_modules:
            return _empty_score_lanes(coords).sum(dim=0)
        shared_nbrs = self._build_shared_block_neighbors(coords)
        use_wf = (
            self._fused_weight_range is not None
            and shared_nbrs is not None
            and not (torch.is_grad_enabled() and self.weights.requires_grad)
            and _use_weighted_fused_score(
                coords, force_for_cuda_graph=self._force_weighted_fusion_for_cuda_graph
            )
        )
        score_lanes = torch.cat(
            [
                WholePoseScoringModule._call_term(
                    term,
                    coords,
                    shared_nbrs,
                    (
                        self.weights[
                            self._fused_weight_range[0] : self._fused_weight_range[1], 0
                        ]
                        if use_wf and i == self._fused_module_index
                        else None
                    ),
                )
                for i, term in enumerate(self.term_modules)
            ],
            dim=0,
        )
        if not use_wf:
            return torch.sum(self.weights * score_lanes, dim=0)
        return _reduce_weighted_fused(
            score_lanes, self.weights, self._fused_weight_range
        )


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

    @staticmethod
    def _term_score(term, coords, shared_nbrs):
        if (
            shared_nbrs is not None
            and getattr(term, "block_neighbor_cutoff", None) is not None
        ):
            return term(coords, shared_nbrs)
        return term(coords)

    def _parallel_forward_scores(self, coords, shared_nbrs=None):
        differentiable = torch.is_grad_enabled() and (
            coords.requires_grad or self._has_trainable_term_parameters
        )
        if (
            self._cpu_term_workers < 2
            or differentiable
            or len(self._active_term_modules) < 2
        ):
            return None
        executor = _cpu_score_term_executor(self._cpu_term_workers)
        return _run_cpu_score_calls(
            executor, self._active_term_modules, coords, shared_nbrs
        )

    def __call__(
        self,
        coords: torch.Tensor,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        if not torch.is_grad_enabled() and coords.requires_grad:
            coords = coords.detach()
        shared_nbrs = self._build_shared_block_neighbors(coords)
        if sum_terms and apply_weights and not self._has_custom_calls():
            parallel = self._parallel_forward_scores(coords, shared_nbrs)
            active_it = iter(parallel) if parallel is not None else None
            active_scores, active_weights, off = [], [], 0
            for term in self.term_modules:
                if isinstance(term, ZeroTermPoseScoringModule):
                    off += term.shape[0]
                    continue
                s = (
                    self._term_score(term, coords, shared_nbrs)
                    if active_it is None
                    else next(active_it)
                )
                active_scores.append(s)
                active_weights.append(self.weights[off : off + s.shape[0]])
                off += s.shape[0]
            if active_scores:
                return (
                    torch.cat(active_scores, dim=0)
                    .mul_(torch.cat(active_weights, dim=0))
                    .sum(dim=0)
                )
        unweighted = self.unweighted_scores(coords, shared_nbrs)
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
        if block_pair_indices.ndim != 2 or block_pair_indices.shape[1] != 2:
            raise ValueError("block_pair_indices must have shape [n_pairs, 2]")
        if block_pair_indices.device != coords.device:
            raise ValueError(
                "block_pair_indices must be on the same device as coordinates"
            )
        if block_pair_indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("block_pair_indices must have an integer dtype")
        block_i, block_j = block_pair_indices.to(torch.int64).unbind(dim=1)
        if (
            not sum_terms
            and self._interaction_lanes is not None
            and block_i.numel() < self._active_term_modules[0].max_n_blocks ** 2
            and not self._has_custom_calls()
        ):
            nbrs = self._build_shared_block_neighbors(coords)
            terms = self._active_term_modules
            if torch.is_grad_enabled() and (
                coords.requires_grad or self._has_trainable_term_parameters
            ):
                entries = torch.cat([self._term_score(t, coords, nbrs) for t in terms])[
                    ..., block_i, block_j
                ]
            else:
                entries = torch.cat(
                    [
                        self._term_score(t, coords, nbrs)[..., block_i, block_j]
                        for t in terms
                    ]
                )
            selected = entries.new_zeros((self.weights.shape[0], *entries.shape[1:]))
            selected.index_copy_(0, self._interaction_lanes, entries)
            if apply_weights:
                selected.mul_(self.weights[..., 0])
            return selected.sum(dim=2)
        scores = self(coords, sum_terms=sum_terms, apply_weights=apply_weights)
        return scores[..., block_i, block_j].sum(dim=1 if sum_terms else 2)

    def unweighted_scores(self, coords: torch.Tensor, shared_block_neighbors=None):
        if not self.term_modules:
            return _empty_score_lanes(coords, self.max_n_blocks, self.max_n_blocks)
        if shared_block_neighbors is None:
            shared_block_neighbors = self._build_shared_block_neighbors(coords)
        parallel = self._parallel_forward_scores(coords, shared_block_neighbors)
        active = iter(parallel) if parallel is not None else None
        return torch.cat(
            [
                (
                    self._term_score(term, coords, shared_block_neighbors)
                    if active is None or isinstance(term, ZeroTermPoseScoringModule)
                    else next(active)
                )
                for term in self.term_modules
            ]
        )


class _FusedLJLKAndElecRotamerFunction(torch.autograd.Function):
    """Differentiate the compact fused table by one fused recomputation."""

    @staticmethod
    def forward(ctx, coords, tensors, max_dis, score_weights, dispatch):
        scores, indices, _ = _load_bridge().ljlk_elec_weighted_rotamer_scores(
            coords,
            tensors,
            max_dis,
            score_weights,
            score_weights.new_empty(0),
            dispatch,
        )
        ctx.max_dis = max_dis
        ctx.save_for_backward(coords, *tensors, score_weights, indices)
        ctx.mark_non_differentiable(indices)
        return scores, indices

    @staticmethod
    def backward(ctx, score_gradients, _):
        coords, *tensors, weights, indices = ctx.saved_tensors
        _, _, grad = _load_bridge().ljlk_elec_weighted_rotamer_scores(
            coords, tensors, ctx.max_dis, weights, score_gradients.reshape(-1), indices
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
        weights = score_weights.to(dtype=coords.dtype)
        dispatch = self.ljlk_module._empty_dispatch_indices
        args = self._native_arguments(coords)
        if torch.is_grad_enabled() and coords.requires_grad:
            return _FusedLJLKAndElecRotamerFunction.apply(*args, weights, dispatch)
        scores, indices, _ = _load_bridge().ljlk_elec_weighted_rotamer_scores(
            *args, weights, weights.new_empty(0), dispatch
        )
        return scores, indices

    def iter_packing_dispatches(self, coords):
        # Topology passes only need coordinates, residue indices and atom counts.
        ljlk = self.ljlk_module
        return _iter_rotamer_dispatches(
            (coords.reshape(-1, 3), *ljlk.common_parameters),
            ljlk.term_parameters[2],
            self.block_neighbor_cutoff,
            _PACK_ROTAMER_BLOCK_PAIR_WINDOW,
        )

    def iter_packing_entries(self, coords, score_weights, *, topology_only):
        score_weights = score_weights.to(dtype=coords.dtype)
        na = None if topology_only else self._native_arguments(coords)
        empty = score_weights.new_empty(0)
        for dispatch in self.iter_packing_dispatches(coords):
            for begin, count in packing_windows(
                dispatch.shape[1], _PACK_FUSED_ROTAMER_SCORE_WINDOW
            ):
                idx = dispatch[:, begin : begin + count]
                if topology_only:
                    yield idx, empty
                else:
                    scores, idx, _ = _load_bridge().ljlk_elec_weighted_rotamer_scores(
                        *na, score_weights, empty, idx
                    )
                    yield idx, scores[0]
                    del scores
                del idx
            del dispatch


def _fused_ljlk_elec_rotamer_module(term_modules):
    weight_offset = 0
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
                return fused, i, weight_offset
        weight_offset += w1
    return None


class RotamerScoringModule(_RenderedTerms):
    """Rendered energy modules that build sparse rotamer-pair energy tables."""

    def __init__(
        self,
        weights: Tensor[torch.float32][:],
        term_modules: Sequence[torch.nn.Module],
    ):
        self._init_terms(weights.view(-1, 1, 1, 1), term_modules)
        fused = _fused_ljlk_elec_rotamer_module(self.term_modules)
        (
            self._fused_ljlk_elec,
            self._fused_ljlk_elec_index,
            self._fused_ljlk_elec_weight_offset,
        ) = (
            fused if fused is not None else (None, None, None)
        )
        self._cpu_term_workers = _cpu_score_term_worker_count(
            len(self.term_modules), weights.device
        )

    def _use_fused_ljlk_elec(self, coords: torch.Tensor) -> bool:
        fused = self._fused_ljlk_elec
        if (
            fused is None
            or not fused.is_compatible()
            or self.weights.requires_grad
            or _parameters_changed(self._score_parameters)
            # Only these two calls are replaced. Other terms keep their hooks
            # and can still reuse the pair's dispatch during packing.
            or _global_score_hooks()
            or _score_module_has_custom_call(fused.ljlk_module)
            or _score_module_has_custom_call(fused.elec_module)
        ):
            return False
        return coords.device.type != "mps" or not (
            torch.is_grad_enabled() and coords.requires_grad
        )

    def _execution_terms(self, use_fused):
        terms, i = [], 0
        while i < len(self.term_modules):
            if use_fused and i == self._fused_ljlk_elec_index:
                wb = self._fused_ljlk_elec_weight_offset
                assert wb is not None
                fused = self._fused_ljlk_elec
                weights = self.weights[wb : wb + fused.n_score_types, 0, 0, 0]
                terms.append((fused, weights, True))
                i += len(_PAIR_WIDTHS)
            else:
                terms.append((self.term_modules[i], None, False))
                i += 1
        return terms

    @staticmethod
    def _compatible_dispatch(term, dispatch_by_key, device_type):
        cutoff = getattr(term, "block_neighbor_cutoff", None)
        key = getattr(term, "rotamer_dispatch_key", None)
        if (
            not getattr(term, "accepts_shared_dispatch", False)
            or key is None
            or cutoff is None
        ):
            return None
        compatible = [
            (pc, idx)
            for pc, idx in dispatch_by_key.get(key, ())
            if _rotamer_dispatch_cutoff_compatible(device_type, pc, cutoff)
        ]
        return min(compatible, key=lambda item: item[0])[1] if compatible else None

    def _sequential_term_results(
        self, coords, execution_terms, retain_shared_dispatch=True
    ):
        dispatch_by_key = {}
        for term, score_weights, already_weighted in execution_terms:
            shared = (
                self._compatible_dispatch(term, dispatch_by_key, coords.device.type)
                if retain_shared_dispatch
                else None
            )
            if already_weighted:
                assert score_weights is not None
                result = term(coords, score_weights)
            elif shared is not None:
                # Submit large Metal terms separately without waiting for the
                # GPU or rebuilding the shared pair indices.
                if (
                    coords.device.type == "mps"
                    and shared.shape[1] > _PACK_FUSED_ROTAMER_SCORE_WINDOW
                ):
                    _commit_mps()
                result = term(coords, shared)
            else:
                result = term(coords)
            cutoff = getattr(term, "block_neighbor_cutoff", None)
            key = getattr(term, "rotamer_dispatch_key", None)
            if retain_shared_dispatch and key is not None and cutoff is not None:
                dispatch_by_key.setdefault(key, []).append((cutoff, result[1]))
            yield term, result, already_weighted
            del result

    @staticmethod
    def _matching_layout(indices, all_indices, layouts_by_nnz):
        layout_index = next(
            (i for i, prev in enumerate(all_indices) if indices.is_set_to(prev)), None
        )
        compare = (
            indices.device.type == "cpu"
            or indices.numel() * indices.element_size()
            >= _CUDA_ROTAMER_LAYOUT_DEDUP_MIN_BYTES
        )
        if layout_index is None and compare:
            layout_index = next(
                (
                    i
                    for i in layouts_by_nnz.get(indices.shape[1], ())
                    if torch.equal(indices, all_indices[i])
                ),
                None,
            )
        return layout_index, compare

    @staticmethod
    def _native_sparse_indices(indices: torch.Tensor) -> torch.Tensor:
        if indices.dtype == torch.int32:
            return indices
        if indices.dtype != torch.int64:
            raise TypeError("rotamer score indices must have dtype int32 or int64")
        if indices.numel() != 0:
            lo, hi = torch.aminmax(indices)
            if int(lo) < 0 or int(hi) > torch.iinfo(torch.int32).max:
                raise OverflowError(
                    "rotamer score indices exceed the native int32 range"
                )
        return indices.to(torch.int32)

    def _yield_weighted_results(self, term_results):
        off = 0
        for term, (scores, indices), already_weighted in term_results:
            n_sub = term.n_score_types if already_weighted else scores.shape[0]
            indices = self._native_sparse_indices(indices)
            vals = (
                scores[0]
                if already_weighted
                else _weighted_score_sum(
                    self.weights[off : off + n_sub, 0, 0, 0], scores
                )
            )
            off += n_sub
            yield term, indices, vals
            del scores, indices, vals

    def _packing_term_results(self, term, coords, topology_only, can_share):
        """Keep dispatch pages bounded when a hook needs the original module."""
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
        for dispatch in self._fused_ljlk_elec.iter_packing_dispatches(coords):
            for begin, count in packing_windows(
                dispatch.shape[1], _PACK_FUSED_ROTAMER_SCORE_WINDOW
            ):
                idx = dispatch[:, begin : begin + count]
                yield (None, idx) if topology_only else term(coords, idx)
                del idx
            del dispatch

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
        if not retain_shared_dispatch:
            off = 0
            for term, score_weights, already_weighted in exec_terms:
                off += term.n_score_types
                if already_weighted:
                    assert score_weights is not None
                    for idx, vals in term.iter_packing_entries(
                        coords, score_weights, topology_only=topology_only
                    ):
                        yield term, idx, vals
                        del idx, vals
                    continue
                # The widest compatible dispatch already covers topology for
                # terms that score their own (possibly narrower) pages.
                can_share = (
                    self._fused_ljlk_elec is not None
                    and coords.device.type in ("cuda", "mps")
                    and getattr(term, "accepts_shared_dispatch", False)
                    and getattr(term, "rotamer_dispatch_key", None)
                    == self._fused_ljlk_elec.rotamer_dispatch_key
                    and getattr(term, "block_neighbor_cutoff", None) is not None
                    and _rotamer_dispatch_cutoff_compatible(
                        coords.device.type,
                        self._fused_ljlk_elec.block_neighbor_cutoff,
                        term.block_neighbor_cutoff,
                    )
                )
                if topology_only and use_fused and can_share:
                    continue
                weights = self.weights[off - term.n_score_types : off, 0, 0, 0]
                empty = weights.new_empty(0)
                for scores, idx in self._packing_term_results(
                    term, coords, topology_only, can_share
                ):
                    idx = self._native_sparse_indices(idx)
                    vals = (
                        empty if topology_only else _weighted_score_sum(weights, scores)
                    )
                    del scores
                    yield term, idx, vals
                    del idx, vals
            return

        yield from self._yield_weighted_results(
            self._sequential_term_results(
                coords, exec_terms, retain_shared_dispatch=True
            )
        )

    def _weighted_entries_by_layout(self, coords: torch.Tensor):
        all_values, all_indices, layouts_by_nnz = [], [], {}
        n_poses = n_rots = None
        differentiable = torch.is_grad_enabled() and (
            coords.requires_grad
            or self.weights.requires_grad
            or self._has_trainable_term_parameters
        )
        if (
            self._cpu_term_workers >= 2
            and not differentiable
            and not _openmp_place_cpus()
        ):
            exec_terms = self._execution_terms(self._use_fused_ljlk_elec(coords))
            executor = _cpu_score_term_executor(
                self._cpu_term_workers, share_threads=False
            )
            ctx = _cpu_thread_context()
            futures = [
                executor.submit(_score_call_in_thread, term, coords, *ctx, None, sw)
                for term, sw, _ in exec_terms
            ]
            weighted_entries = self._yield_weighted_results(
                (term, f.result(), aw) for (term, _, aw), f in zip(exec_terms, futures)
            )
        else:
            weighted_entries = self._iter_weighted_sparse_entries(coords)

        for term, indices, vals in weighted_entries:
            li, compare = self._matching_layout(indices, all_indices, layouts_by_nnz)
            if li is None:
                li = len(all_indices)
                all_values.append(vals)
                all_indices.append(indices)
                if compare:
                    layouts_by_nnz.setdefault(indices.shape[1], []).append(li)
            else:
                all_values[li] = all_values[li] + vals
            if n_poses is None:
                n_poses, n_rots = term.n_poses, term.n_rots
            del vals
        return all_indices, all_values, n_poses, n_rots

    def forward_sparse_entries(
        self, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        all_indices, all_values, _, _ = self._weighted_entries_by_layout(coords)
        if not all_indices:
            return (
                torch.zeros((3, 0), dtype=torch.int32, device=coords.device),
                torch.zeros(0, dtype=torch.float32, device=coords.device),
            )
        return torch.cat(all_indices, dim=1), torch.cat(all_values)

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        all_indices, all_values, n_poses, n_rots = self._weighted_entries_by_layout(
            coords
        )
        if n_poses is None:
            return torch.sparse_coo_tensor(
                torch.zeros((3, 0), dtype=torch.int32, device=coords.device),
                torch.zeros(0, dtype=torch.float32, device=coords.device),
                size=(0, 0, 0),
                is_coalesced=True,
                check_invariants=False,
                device=coords.device,
            )
        assert n_rots is not None
        if coords.device.type == "cpu":
            coalesced = _try_coalesce_cpu_rotamer_layouts(
                all_indices, all_values, n_poses, n_rots
            )
            if coalesced is not None:
                return coalesced
        return torch.sparse_coo_tensor(
            torch.cat(all_indices, dim=1),
            torch.cat(all_values),
            size=(n_poses, n_rots, n_rots),
            is_coalesced=False,
            check_invariants=False,
            device=all_values[0].device,
        )
