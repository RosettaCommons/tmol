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
import warnings
import weakref

import torch

from tmol.database import ParameterDatabase
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._mps_offload import (
    ROTAMER_SCORE_TYPES as _MPS_ROTAMER_SCORE_TYPES,
    WHOLE_POSE_SCORE_TYPES as _MPS_WHOLE_POSE_SCORE_TYPES,
    OffloadedRotamerScoringModule,
    OffloadedWholePoseScoringModule,
    OffloadPlan,
    mps_offload_enabled,
    to_mps,
)
from tmol.score._score_types import ScoreType
from tmol.score.common._cuda_graph import CapturedScoringGraph, capture_guard
from tmol.score.common._scoring_module import (
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
    _iter_rotamer_dispatches,
    _scoring_weights,
)
from tmol.score._standard_terms import ElecEnergyTerm, HBondEnergyTerm, LJLKEnergyTerm
from tmol.score.terms import ScoreTermFactory
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol.utility._device import _check_same_device
from tmol_core.pack.streaming import (
    PACK_FUSED_ROTAMER_SCORE_WINDOW as _PACK_FUSED_ROTAMER_SCORE_WINDOW,
    PACK_ROTAMER_BLOCK_PAIR_WINDOW as _PACK_ROTAMER_BLOCK_PAIR_WINDOW,
    packing_windows,
)
from tmol_core.scoring.channels import FUSED_PAIR_TERMS, TERM_CHANNELS, term_name
from tmol_core.scoring.plan import ljlk_elec_payload
from tmol_core.scoring.score_function import (  # noqa: F401
    SFXN_FORMAT_VERSION,
    ScoreTermLifecycle,
    normalized_movable_blocks,
)

_PAIR_NAMES = tuple(term_name(key) for key in FUSED_PAIR_TERMS)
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
    from tmol.score.ljlk.potentials._compiled import _weighted_fused_score_sum

    wb, we = weight_range
    sw = (
        weights.to(dtype=score_lanes.dtype)
        if weights.dtype != score_lanes.dtype
        else weights
    )
    return _weighted_fused_score_sum(score_lanes, sw, wb, we - wb)[0]


class _SharedBlockNeighbors:
    """Build one neighbor list for active pair terms or a movable subset."""

    def _has_custom_calls(self):
        # Hooks can be installed on individual terms after rendering or capture.
        return _global_score_hooks() or any(
            _score_module_has_custom_call(m) for m in self.term_modules
        )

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


def _is_ljlk_elec_pair(first, second):
    return (
        getattr(first, "classname", None),
        getattr(second, "classname", None),
    ) == _PAIR_NAMES


def _uses_builtin_ops(first, second, *, rotamers=False) -> bool:
    for module, term in ((first, LJLKEnergyTerm), (second, ElecEnergyTerm)):
        ops = term._score_ops
        expected = ops.rotamer if rotamers else ops.pose
        if getattr(module, "term_score_poses", None) is not expected:
            return False
    return not any(p.requires_grad for t in (first, second) for p in t.parameters())


def _reusable_setup(fn):
    """Keep cached parameters and block annotations usable by later autograd calls."""

    @functools.wraps(fn)
    def setup(*args, **kwargs):
        if not torch.is_inference_mode_enabled():
            return fn(*args, **kwargs)
        with torch.inference_mode(False), torch.no_grad():
            return fn(*args, **kwargs)

    return setup


class _RenderedTopology:
    """Keep the layout needed to validate export without retaining coordinates."""

    @_reusable_setup
    def __init__(self, pose, *, spatial):
        self.palette = weakref.ref(pose.packed_block_types)
        self.shape = pose.coords.shape
        fields = ("block_type_ind", "block_coord_offset", "inter_residue_connections")
        if spatial:
            fields += ("near_blocks", "bondsep")
        self.indices = {}
        for name in fields:
            index = getattr(pose, name)
            # Inference tensors have no mutation counter.
            if index.is_inference():
                index = index.clone()
            self.indices[name] = index, index._version

    def matches(self, pose):
        if (
            self.palette() is not pose.packed_block_types
            or self.shape != pose.coords.shape
        ):
            return False
        for name, (old, version) in self.indices.items():
            if old._version != version:
                return False
            new = getattr(pose, name)
            if old is not new and not torch.equal(old, new):
                return False
        return True


class ScoreFunction(ScoreTermLifecycle):
    """Weighted collection of energy terms rendered for a pose topology."""

    _score_type = ScoreType

    @_reusable_setup
    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        self._weights = torch.zeros((ScoreType.n_score_types.value,), device=device)
        super().__init__(param_db)
        self._trainable_weights = {}
        self._weights_tensor = self._weight_indices_tensor = None
        self._device = device
        self._prepared_packed_block_types = None
        self._prepared_versions = self._prepared_block_type_ids = None
        self._prepared_packed_annotation_names = ()
        self._setup_token = object()
        self._mps_twins = {}

    device = property(lambda self: self._device)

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
        return ScoreTermFactory.create_term_for_score_type(
            st, self._param_db, device=self._device
        )

    def _term_membership_changed(self):
        self._weights_tensor = self._weight_indices_tensor = None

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

    def render_whole_pose_scoring_module(
        self,
        pose_stack: PoseStack,
        cuda_graph: bool | str = False,
        movable_blocks: torch.Tensor | None = None,
        *,
        include_frozen_energy: bool = True,
        _allow_mps_offload: bool = True,
    ) -> "WholePoseScoringModule":
        """Render a callable that repeatedly scores one fixed pose topology."""
        self.pre_work_initialization(pose_stack)
        plan = (
            None
            if cuda_graph or not _allow_mps_offload
            else self._mps_offload_plan(pose_stack, _MPS_WHOLE_POSE_SCORE_TYPES)
        )
        mask = normalized_movable_blocks(pose_stack, movable_blocks)
        term_modules = self._render_terms(
            plan.host_terms if plan else self.all_terms(),
            lambda t: t.render_whole_pose_scoring_module(pose_stack),
        )
        if plan is not None:
            weights = self.weights_tensor()
            host = (
                _whole_pose_module(
                    weights[plan.host_lanes],
                    term_modules,
                    pose_stack,
                    mask,
                    include_frozen_energy,
                )
                if term_modules
                else None
            )
            gpu = self._mps_twin(plan).render_whole_pose_scoring_module(
                to_mps(pose_stack),
                movable_blocks=None if mask is None else to_mps(mask),
                include_frozen_energy=include_frozen_energy,
            )

            def render_host_twin():
                self.pre_work_initialization(pose_stack)
                modules = self._render_terms(
                    plan.gpu_terms,
                    lambda t: t.render_whole_pose_scoring_module(pose_stack),
                )
                return _whole_pose_module(
                    weights[plan.gpu_lanes],
                    modules,
                    pose_stack,
                    mask,
                    include_frozen_energy,
                )

            return OffloadedWholePoseScoringModule(
                plan, weights, host, gpu, render_host_twin
            )
        scoring_module = _whole_pose_module(
            self.weights_tensor(), term_modules, pose_stack, mask, include_frozen_energy
        )
        if mask is None and pose_stack.device.type in ("cpu", "cuda"):
            scoring_module._rendered_topology = _RenderedTopology(
                pose_stack, spatial=bool(scoring_module._shared_neighbor_term_indices)
            )
        if cuda_graph:
            scoring_module.enable_cuda_graphs(
                pose_stack.coords, mode="both" if cuda_graph is True else cuda_graph
            )
        return scoring_module

    def render_block_pair_scoring_module(
        self,
        pose_stack: PoseStack,
        *,
        movable_blocks: torch.Tensor | None = None,
        interaction_only: bool = False,
    ) -> "BlockPairScoringModule":
        self.pre_work_initialization(pose_stack)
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

    def render_rotamer_scoring_module(
        self,
        pose_stack: PoseStack,
        rotamer_set: "RotamerSet",  # noqa: F821
        *,
        _allow_mps_offload: bool = True,
    ) -> "RotamerScoringModule":
        self.pre_work_initialization(pose_stack)
        plan = (
            self._mps_offload_plan(
                pose_stack, _MPS_ROTAMER_SCORE_TYPES, rotamer_set=rotamer_set
            )
            if _allow_mps_offload
            else None
        )
        term_modules = self._render_terms(
            plan.host_terms if plan else self.all_terms(),
            lambda t: t.render_rotamer_scoring_module(pose_stack, rotamer_set),
        )
        if plan is not None:
            weights = self.weights_tensor()
            host = (
                RotamerScoringModule(weights[plan.host_lanes], term_modules)
                if term_modules
                else None
            )
            gpu = self._mps_twin(plan).render_rotamer_scoring_module(
                *to_mps((pose_stack, rotamer_set))
            )
            return OffloadedRotamerScoringModule(host, gpu)
        return RotamerScoringModule(self.weights_tensor(), term_modules)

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

    def _mps_twin(self, plan):
        score_types = tuple(st for t in plan.gpu_terms for st in t.score_types())
        twin = self._mps_twins.get(score_types)
        if twin is None:
            twin = self._mps_twins[score_types] = ScoreFunction(
                self._param_db, device=torch.device("mps")
            )
            twin._source_options_version = None
        for st in score_types:
            twin.set_weight(st, float(self._weights[st.value]))
        if twin._source_options_version != self._options_version:
            twin.set_options(dict(self.term_options))
            twin._source_options_version = self._options_version
        assert tuple(twin.all_score_types()) == score_types
        return twin

    @_reusable_setup
    def pre_work_initialization(self, pose_stack: PoseStack) -> None:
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
        return cls(param_db, device=device)._load_weights(path)


def _ljlk_elec_native_arguments(ljlk, elec, coords, flat_coords=None):
    ljlk_tail = ljlk._static_tail_for_coords(coords)
    elec_tail = elec._static_tail_for_coords(coords)
    n_common = len(ljlk.common_parameters)
    common = ljlk_tail[:n_common]
    lp = ljlk_tail[n_common:-1]
    ep = elec_tail[len(elec.common_parameters) : -1]
    return (
        coords.flatten(start_dim=0, end_dim=-2) if flat_coords is None else flat_coords,
        *common,
        *lp[:3],
        *ljlk_elec_payload(lp, ep),
    )


class _FusedLJLKAndElecWholePoseModule(torch.nn.Module):
    """Internal execution group retaining four independent score lanes."""

    def __init__(self, ljlk_module, elec_module):
        super().__init__()
        self.ljlk_module, self.elec_module = ljlk_module, elec_module
        self.classname = "+".join(_PAIR_NAMES)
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

    def _native_arguments(self, coords, shared_block_neighbors, flat_coords=None):
        return (
            *_ljlk_elec_native_arguments(
                self.ljlk_module, self.elec_module, coords, flat_coords
            ),
            shared_block_neighbors,
        )

    def forward(self, coords, shared_block_neighbors=None, *, flat_coords=None):
        if shared_block_neighbors is None:
            return torch.cat(
                (self.ljlk_module(coords), self.elec_module(coords)), dim=0
            )
        if coords.device.type == "mps":
            return torch.cat(
                (
                    self.ljlk_module(coords, shared_block_neighbors),
                    self.elec_module(coords, shared_block_neighbors),
                ),
                dim=0,
            )
        from tmol.score.ljlk.potentials._compiled import _ljlk_elec_pose_scores

        return _ljlk_elec_pose_scores(
            *self._native_arguments(coords, shared_block_neighbors, flat_coords),
            self.n_valid_rots,
        )[0]

    def forward_weighted(
        self, coords, shared_block_neighbors, score_weights, *, flat_coords=None
    ):
        from tmol.score.ljlk.potentials._compiled import _ljlk_elec_weighted_pose_scores

        if score_weights.dtype != coords.dtype:
            score_weights = score_weights.to(dtype=coords.dtype)
        return _ljlk_elec_weighted_pose_scores(
            *self._native_arguments(coords, shared_block_neighbors, flat_coords),
            score_weights,
            self.n_valid_rots,
        )[0]


def _whole_pose_execution_modules(term_modules):
    grouped, index = [], 0
    while index < len(term_modules):
        if index + 1 < len(term_modules):
            first, second = term_modules[index], term_modules[index + 1]
            if (
                _is_ljlk_elec_pair(first, second)
                and getattr(first, "block_neighbor_cutoff", None) is not None
                and getattr(second, "block_neighbor_cutoff", None) is not None
                and _uses_builtin_ops(first, second)
            ):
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
    from torch.nn.modules import module

    return bool(
        module._global_forward_pre_hooks
        or module._global_forward_hooks
        or module._global_backward_pre_hooks
        or module._global_backward_hooks
    )


def _can_capture_score_term(term):
    # Custom wrappers and hooks may transform native energies. Preserve their
    # complete autograd graph instead of assuming its derivative is unchanged.
    return not _score_module_has_custom_call(term) and (
        type(term) is _FusedLJLKAndElecWholePoseModule
        or (
            type(term) is TermWholePoseScoringModule
            and (
                isinstance(term.term_score_poses, torch._ops.OpOverloadPacket)
                or term.term_score_poses == HBondEnergyTerm.pose_score_hbond
            )
        )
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


def _declare_movable_blocks(term_modules, mask) -> None:
    # Newly rendered terms already have an empty mask.
    if mask is None:
        return
    value = mask.to(torch.int32)
    for m in term_modules:
        slot = getattr(m, "_movable_blocks_slot", None)
        if slot is not None:
            m.term_parameters[slot] = torch.nn.Parameter(value, requires_grad=False)
            m._build_static_tails(bool(m._static_tail_f32[-1]))


def _empty_score_lanes(coords, *dims):
    # Keep a zero coordinate derivative. The caller weights the result in place.
    return coords[:0].reshape(0, coords.shape[0], *dims).clone()


def _whole_pose_module(
    weights, term_modules, pose_stack, mask, include_frozen_energy=True
):
    restore_frozen = mask is not None and include_frozen_energy
    if restore_frozen:
        unmasked = WholePoseScoringModule(weights, term_modules)
        with torch.no_grad():
            coords = pose_stack.coords.detach()
            reference = unmasked.unweighted_scores(coords)
    _declare_movable_blocks(term_modules, mask)
    masked = WholePoseScoringModule(weights, term_modules, movable_blocks=mask)
    if not restore_frozen:
        return masked
    with torch.no_grad():
        offset = reference - masked.unweighted_scores(coords)
    return FrozenContextScoringModule(masked, offset)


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
            use_graph = hasattr(self, "_cuda_graphed_autograd") or getattr(
                self, "_use_plan_cuda_graph", False
            )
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
    def offset(self):
        weights = self.weights
        if (torch.is_grad_enabled() and weights.requires_grad) or (
            weights.is_cuda and torch.cuda.is_current_stream_capturing()
        ):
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
            captured = self._masked._score_with_cuda_graph(coords)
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
        self._masked.enable_cuda_graphs(example_coords, mode=mode)
        return self

    def _graph_capturable_module(self, example_coords):
        return self._masked._graph_capturable_module(
            example_coords, frozen_offset=self._term_offsets
        )


class WholePoseScoringModule(_WholePoseValueAndGrad, _SharedBlockNeighbors):
    """Rendered energy modules that score complete poses."""

    def __init__(
        self,
        weights: Tensor[torch.float32][:],
        term_modules: Sequence[torch.nn.Module],
        movable_blocks: torch.Tensor | None = None,
    ):
        self.weights = _scoring_weights(weights.unsqueeze(1))
        self.term_modules = tuple(term_modules)
        self.movable_blocks = movable_blocks
        self._execution_modules = _whole_pose_execution_modules(self.term_modules)
        from tmol._cpp_lib import _native

        self._native_score_capture = getattr(_native, "_ScoreCapture", None)
        self._native_score_gradient = getattr(_native, "_score_gradient", None)
        self._native_whole_pose_plan_op = getattr(_native, "_whole_pose_plan", None)
        self._whole_pose_plan = None
        self._whole_pose_plan_checked = False
        self._score_parameters = tuple(
            {
                id(p): p
                for term in self.term_modules
                for p in (*term.parameters(), *getattr(term, "_static_tail_f32", ()))
                if isinstance(p, torch.Tensor) and p.is_floating_point()
            }.values()
        )
        self._capture_score_terms = (
            sum(_can_capture_score_term(t) for t in self._execution_modules) >= 2
        )
        self._has_trainable_term_parameters = any(
            p.requires_grad for t in self.term_modules for p in t.parameters()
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
        self._cuda_term_streams: tuple[torch.cuda.Stream, ...] | None = None
        self._init_shared_block_neighbors()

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
        if (
            flat_coords is not None
            and type(term)
            in (TermWholePoseScoringModule, _FusedLJLKAndElecWholePoseModule)
            and not _score_module_has_custom_call(term)
        ):
            if fused_score_weights is not None:
                return term.forward_weighted(
                    coords,
                    shared_block_neighbors,
                    fused_score_weights,
                    flat_coords=flat_coords,
                )
            return term.forward(coords, shared_block_neighbors, flat_coords=flat_coords)
        if fused_score_weights is not None:
            return term.forward_weighted(
                coords, shared_block_neighbors, fused_score_weights
            )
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

    def _reduce_weighted_fused_lanes(self, score_lanes: torch.Tensor) -> torch.Tensor:
        return _reduce_weighted_fused(
            score_lanes, self.weights, self._fused_ljlk_elec_weight_range
        )

    def _get_whole_pose_plan(self, coords: torch.Tensor):
        if (
            self._native_whole_pose_plan_op is None
            or coords.device.type not in ("cpu", "cuda")
            or coords.dim() != 3
            or coords.dtype not in (torch.float32, torch.float64)
            or (
                torch.is_grad_enabled()
                and (
                    self.weights.requires_grad
                    or any(p.requires_grad for p in self._score_parameters)
                )
            )
            or self._has_custom_calls()
        ):
            return None
        if not self._whole_pose_plan_checked:
            from tmol.score._whole_pose_plan import WholePosePlan

            self._whole_pose_plan = WholePosePlan.try_build(
                self.term_modules,
                self.movable_blocks,
                plan_op=self._native_whole_pose_plan_op,
                is_custom_call=_score_module_has_custom_call,
            )
            self._whole_pose_plan_checked = True
        return self._whole_pose_plan

    def _score_with_cuda_graph(self, coords: torch.Tensor) -> torch.Tensor | None:
        forward = getattr(self, "_cuda_graphed_forward", None)
        autograd = getattr(self, "_cuda_graphed_autograd", None)
        if (forward is None and autograd is None) or self._has_custom_calls():
            return None
        if torch.is_grad_enabled() and (
            coords.requires_grad
            or self.weights.requires_grad
            or self._has_trainable_term_parameters
            or any(p.requires_grad for p in self._score_parameters)
        ):
            if autograd is not None and autograd.matches_trainable():
                return autograd(coords).clone()
            return None
        return forward(coords) if forward is not None else None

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
            captured = self._score_with_cuda_graph(coords)
            if captured is not None:
                return captured
        if not torch.is_grad_enabled() and coords.requires_grad:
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
            if self._has_custom_calls():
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
            and not any(p.requires_grad for p in self._score_parameters)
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
            return self._reduce_weighted_fused_lanes(unweighted)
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
        if self._has_custom_calls():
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
            and not (torch.is_grad_enabled() and self._has_trainable_term_parameters)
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
        if torch.is_grad_enabled() and self._has_trainable_term_parameters:
            cpu_workers = 0
        if (
            self._cpu_pair_shards >= 2
            and not self._has_trainable_term_parameters
            and shared_nbrs is not None
        ):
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
        ctx = _cpu_thread_context()
        futures = [
            executor.submit(
                _score_call_in_thread,
                term,
                coords,
                *ctx,
                (
                    shared_nbrs
                    if getattr(term, "block_neighbor_cutoff", None) is not None
                    else None
                ),
            )
            for term in exec_mods
        ]
        return torch.cat([f.result() for f in futures], dim=0)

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
            ctx = _cpu_thread_context()
            combined = torch.cat(
                [
                    f.result()
                    for f in [
                        executor.submit(_score_call_in_thread, call, coords, *ctx)
                        for call in calls
                    ]
                ],
                dim=0,
            )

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
        if not example_coords.is_cuda:
            raise ValueError("CUDA graphs require CUDA coordinates")
        if mode not in ("forward", "forward_backward", "both"):
            raise ValueError(f"unsupported CUDA graph mode: {mode!r}")
        self._check_graph_capture()

        if mode in ("forward", "both") and not hasattr(self, "_cuda_graphed_forward"):
            fused = self._fused_ljlk_elec_module_index is not None
            self._cuda_forward_graph_uses_fused_execution = fused
            self._cuda_forward_graph_uses_weighted_fusion = fused
            self._force_weighted_fusion_for_cuda_graph = True
            try:
                self._cuda_graphed_forward = _InferenceCUDAGraph(self, example_coords)
            finally:
                del self._force_weighted_fusion_for_cuda_graph

        if mode in ("forward_backward", "both") and not hasattr(
            self, "_cuda_graphed_autograd"
        ):
            sample = example_coords.detach().clone().requires_grad_(True)
            with (
                torch.cuda.device(example_coords.device),
                torch.enable_grad(),
                warnings.catch_warnings(),
            ):
                warnings.filterwarnings(
                    "ignore",
                    message="The AccumulateGrad node's stream does not match",
                )
                self._cuda_graphed_autograd = CapturedScoringGraph(
                    self._graph_capturable_module(sample), sample
                )
        return self

    def _check_graph_capture(self):
        if self._has_custom_calls():
            raise ValueError(
                "CUDA graph capture requires unmodified score terms without hooks"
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


class _InferenceCUDAGraph:
    """Forward-only graph replay with a fixed-address input buffer."""

    def __init__(self, module, example_coords):
        self._coords = example_coords.detach().clone()
        with capture_guard(), torch.cuda.device(example_coords.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(3):
                    module(self._coords)
            torch.cuda.current_stream().wait_stream(stream)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream), torch.no_grad():
                self._output = module(self._coords)

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.shape != self._coords.shape:
            raise ValueError(
                f"CUDA graph coordinates must have shape {tuple(self._coords.shape)}; got {tuple(coords.shape)}"
            )
        if coords.dtype != self._coords.dtype:
            raise TypeError(
                f"CUDA graph coordinates must have dtype {self._coords.dtype}; got {coords.dtype}"
            )
        if coords.device != self._coords.device:
            raise ValueError(
                f"CUDA graph coordinates must be on {self._coords.device}; got {coords.device}"
            )
        self._coords.copy_(coords)
        self._graph.replay()
        return self._output


class BlockPairScoringModule(_SharedBlockNeighbors):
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
        self.weights = _scoring_weights(weights.view(-1, 1, 1, 1))
        self.term_modules = tuple(term_modules)
        self.movable_blocks, self._interaction_lanes = movable_blocks, None
        self._init_shared_block_neighbors()
        self._active_term_modules = tuple(
            m for m in self.term_modules if not isinstance(m, ZeroTermPoseScoringModule)
        )
        self._has_trainable_term_parameters = any(
            p.requires_grad for m in self.term_modules for p in m.parameters()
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
        ctx = _cpu_thread_context()
        return tuple(
            f.result()
            for f in [
                executor.submit(
                    _score_call_in_thread,
                    term,
                    coords,
                    *ctx,
                    (
                        shared_nbrs
                        if getattr(term, "block_neighbor_cutoff", None) is not None
                        else None
                    ),
                )
                for term in self._active_term_modules
            ]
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
    def forward(ctx, *args):
        from tmol.score.ljlk.potentials._compiled import (
            _ljlk_elec_weighted_rotamer_scores,
        )

        max_dis, score_weights, empty_dispatch = args[-3:]
        scores, indices, _ = _ljlk_elec_weighted_rotamer_scores(
            *args[:-3],
            max_dis,
            score_weights,
            score_weights.new_empty(0),
            empty_dispatch,
        )
        saved, ctx.scalar_args = [], {}
        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                saved.append(arg)
            else:
                ctx.scalar_args[i] = arg
        ctx.save_for_backward(*saved, indices)
        ctx.n_inputs = len(args)
        ctx.mark_non_differentiable(indices)
        return scores, indices

    @staticmethod
    def backward(ctx, score_gradients, _):
        from tmol.score.ljlk.potentials._compiled import (
            _ljlk_elec_weighted_rotamer_scores,
        )

        saved = iter(ctx.saved_tensors[:-1])
        args = [
            ctx.scalar_args[i] if i in ctx.scalar_args else next(saved)
            for i in range(ctx.n_inputs)
        ]
        _, _, grad = _ljlk_elec_weighted_rotamer_scores(
            *args[:-1], score_gradients.reshape(-1), ctx.saved_tensors[-1]
        )
        return (grad,) + (None,) * (ctx.n_inputs - 1)


class _FusedLJLKAndElecRotamerModule(torch.nn.Module):
    """Internal group that emits one live-weighted sparse lane."""

    def __init__(self, ljlk_module, elec_module):
        super().__init__()
        self.ljlk_module, self.elec_module = ljlk_module, elec_module
        self.classname, self.n_score_types = "+".join(_PAIR_NAMES), sum(_PAIR_WIDTHS)
        self.n_poses, self.n_rots = ljlk_module.n_poses, ljlk_module.n_rots
        self.block_neighbor_cutoff = max(
            ljlk_module.block_neighbor_cutoff, elec_module.block_neighbor_cutoff
        )
        self.rotamer_dispatch_key = ljlk_module.rotamer_dispatch_key

    def is_compatible(self) -> bool:
        return (
            self.ljlk_module.block_neighbor_cutoff == 6.0
            and self.elec_module.block_neighbor_cutoff == 5.5
            and not _global_score_hooks()
            and not _score_module_has_custom_call(self.ljlk_module)
            and not _score_module_has_custom_call(self.elec_module)
            and not any(
                p.requires_grad
                for t in (self.ljlk_module, self.elec_module)
                for p in t.parameters()
            )
        )

    def _native_arguments(self, coords):
        ljlk, elec = self.ljlk_module, self.elec_module
        return (
            *_ljlk_elec_native_arguments(ljlk, elec, coords),
            max(ljlk.block_neighbor_cutoff, elec.block_neighbor_cutoff),
        )

    def forward(self, coords, score_weights):
        from tmol.score.ljlk.potentials._compiled import (
            _ljlk_elec_weighted_rotamer_scores,
        )

        if score_weights.dtype != coords.dtype:
            score_weights = score_weights.to(dtype=coords.dtype)
        args = (
            *self._native_arguments(coords),
            score_weights,
            self.ljlk_module._empty_dispatch_indices,
        )
        if torch.is_grad_enabled() and coords.requires_grad:
            return _FusedLJLKAndElecRotamerFunction.apply(*args)
        scores, indices, _ = _ljlk_elec_weighted_rotamer_scores(
            *args[:-1], score_weights.new_empty(0), args[-1]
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
        from tmol.score.ljlk.potentials._compiled import (
            _ljlk_elec_weighted_rotamer_scores,
        )

        if score_weights.dtype != coords.dtype:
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
                    scores, idx, _ = _ljlk_elec_weighted_rotamer_scores(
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
        if (
            _is_ljlk_elec_pair(first, second)
            and (w1, w2) == _PAIR_WIDTHS
            and first.block_neighbor_cutoff == 6.0
            and second.block_neighbor_cutoff == 5.5
            and _uses_builtin_ops(first, second, rotamers=True)
        ):
            return _FusedLJLKAndElecRotamerModule(first, second), i, weight_offset
        weight_offset += w1
    return None


class RotamerScoringModule:
    """Rendered energy modules that build sparse rotamer-pair energy tables."""

    def __init__(
        self,
        weights: Tensor[torch.float32][:],
        term_modules: Sequence[torch.nn.Module],
    ):
        self.weights = _scoring_weights(weights.view(-1, 1, 1, 1))
        self.term_modules = tuple(term_modules)
        fused = _fused_ljlk_elec_rotamer_module(self.term_modules)
        (
            self._fused_ljlk_elec,
            self._fused_ljlk_elec_index,
            self._fused_ljlk_elec_weight_offset,
        ) = (
            fused if fused is not None else (None, None, None)
        )
        self._has_trainable_term_parameters = any(
            p.requires_grad for m in self.term_modules for p in m.parameters()
        )
        self._cpu_term_workers = _cpu_score_term_worker_count(
            len(self.term_modules), weights.device
        )

    def _use_fused_ljlk_elec(self, coords: torch.Tensor) -> bool:
        if (
            self._fused_ljlk_elec is None
            or not self._fused_ljlk_elec.is_compatible()
            or self.weights.requires_grad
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
