"""Run a CPU score function's Metal-capable terms on the Apple GPU.

Set ``TMOL_MPS_OFFLOAD=0`` to keep everything on the host.
"""

import os

import attr
import torch

from tmol.score._score_types import ScoreType
from tmol.score.common._scoring_module import (
    TermRotamerScoringModule,
    _PoseInputs,
    _RotamerInputs,
)
from tmol.score.hbond._params import _metal_polynomials
from tmol_core.scoring.channels import NATIVE_SCORES, PAIR_LAYOUTS, TERM_CHANNELS
from tmol_core.scoring.plan import HBOND_POLY_TABLE

WHOLE_POSE_SCORE_TYPES = frozenset(
    ScoreType[lane]
    for key in PAIR_LAYOUTS
    if NATIVE_SCORES[key].family == "atom_pair"
    for lane in TERM_CHANNELS[key]
)
PAIR_SCORE_TYPES = frozenset(
    ScoreType[lane] for key in PAIR_LAYOUTS for lane in TERM_CHANNELS[key]
)
_MPS = torch.device("mps")


def mps_offload_enabled() -> bool:
    """Whether CPU scoring should hand its Metal-capable terms to the GPU."""
    if os.environ.get("TMOL_MPS_OFFLOAD", "1").lower() in ("0", "false", "off"):
        return False
    if not torch.backends.mps.is_available():
        return False
    from tmol._cpp_lib import has_mps

    return has_mps()


def _commit_mps():
    """Start queued Metal work without waiting so host and GPU overlap."""
    torch.mps.Event().record()


@attr.s(auto_attribs=True, frozen=True)
class OffloadPlan:
    """Which of a score function's terms, and weight lanes, go to the GPU."""

    host_indices: tuple[int, ...]
    gpu_indices: tuple[int, ...]
    host_lanes: torch.Tensor
    gpu_lanes: torch.Tensor
    native: bool = False

    @classmethod
    def for_terms(cls, terms, offloadable, *, native=False):
        host, gpu, host_lanes, gpu_lanes = [], [], [], []
        lane = 0
        for i, term in enumerate(terms):
            types = term.score_types()
            n = len(types)
            on_gpu = getattr(term, "_is_stock", False) and all(
                st in offloadable for st in types
            )
            (gpu if on_gpu else host).append(i)
            (gpu_lanes if on_gpu else host_lanes).extend(range(lane, lane + n))
            lane += n
        if not gpu:
            return None
        return cls(
            tuple(host),
            tuple(gpu),
            torch.tensor(host_lanes, dtype=torch.int64, device="cpu"),
            torch.tensor(gpu_lanes, dtype=torch.int64, device="cpu"),
            native,
        )

    def split_modules(self, terms, modules):
        """Keep host modules and copy only the selected native arguments to Metal."""
        topology = {}

        def move(value):
            if not isinstance(value, torch.Tensor):
                return value
            if value.is_floating_point():
                return value.to(_MPS)
            key = (value.data_ptr(), value.dtype, value.shape, value.stride())
            if key not in topology:
                topology[key] = value.to(_MPS)
            return topology[key]

        first = modules[self.gpu_indices[0]]
        common = tuple(map(move, first.common_parameters))
        inputs = (
            _RotamerInputs(common)
            if isinstance(first, TermRotamerScoringModule)
            else _PoseInputs(
                common, move(first._neighbor_block_type_n_atoms), None, None
            )
        )
        gpu = []
        for i in self.gpu_indices:
            term, module = terms[i], modules[i]
            args = list(module.term_parameters)
            if term._native.pair_layout == "hbond":
                args[HBOND_POLY_TABLE] = _metal_polynomials(args[HBOND_POLY_TABLE])
            gpu.append(
                term._bind_prepared(
                    inputs,
                    list(map(move, args)),
                    module.block_neighbor_cutoff,
                    score_only_in_no_grad=term.score_only_in_no_grad,
                )
            )
        return [modules[i] for i in self.host_indices], gpu

    def unsplit_lanes(self, host, gpu):
        """Reassemble per-lane results into the score function's lane order."""
        if host is None:
            return gpu
        order = torch.argsort(torch.cat([self.host_lanes, self.gpu_lanes]))
        return torch.cat([host, gpu])[order.to(host.device)]


class _OffloadedScorer:
    """Keep the original term and weight order, including for CPU fallback."""

    def __init__(self, plan, cpu, host_module, gpu_module):
        self.plan, self._cpu, self.host, self.gpu = plan, cpu, host_module, gpu_module
        modules = list(cpu.term_modules)
        for i, m in zip(plan.gpu_indices, gpu_module.term_modules, strict=True):
            modules[i] = m
        self.term_modules = tuple(modules)
        self._synced_weights_key = (cpu.weights, cpu.weights._version)

    @property
    def weights(self):
        return self._cpu.weights

    @weights.setter
    def weights(self, value):
        self._cpu.weights = value

    def _cpu_fallback(self):
        if self.gpu._requires_eager_terms():
            raise ValueError(
                "A CPU fallback cannot apply Metal score hooks or parameter edits. "
                "Set TMOL_MPS_OFFLOAD=0 before rendering on CPU."
            )
        return self._cpu

    def _sync_weights(self):
        weights = self.weights
        version = weights._version
        cached = self._synced_weights_key
        if cached[0] is weights and cached[1] == version:
            return
        with torch.no_grad():
            if self.host is not None:
                self.host.weights.copy_(weights[self.plan.host_lanes])
            self.gpu.weights.copy_(weights[self.plan.gpu_lanes])
        self._synced_weights_key = (weights, version)


class OffloadedWholePoseScoringModule(_OffloadedScorer):
    """Offload float32 scoring while keeping the original CPU frozen reference."""

    movable_blocks = property(lambda self: self._cpu.movable_blocks)
    offset = property(lambda self: self._cpu.offset)

    def _run(self, coords, call):
        self._cpu._validate_coords(coords)
        train_weights = torch.is_grad_enabled() and self.weights.requires_grad
        if coords.dtype != torch.float32 or train_weights:
            return None, call(self._cpu_fallback(), coords)
        self._sync_weights()
        coords = coords.contiguous()
        gpu = call(self.gpu, coords.to(_MPS))
        _commit_mps()
        host = call(self.host, coords) if self.host is not None else None
        return host, gpu.to(coords.device)

    def __call__(self, coords, sum_terms=True, apply_weights=True):
        host, gpu = self._run(
            coords,
            lambda module, c: module(
                c, sum_terms=sum_terms, apply_weights=apply_weights
            ),
        )
        if sum_terms:
            return gpu if host is None else host + gpu
        return self.plan.unsplit_lanes(host, gpu)

    def unweighted_scores(self, coords):
        return self.plan.unsplit_lanes(
            *self._run(coords, lambda module, c: module.unweighted_scores(c))
        )

    def value_and_grad(
        self,
        coords: torch.Tensor,
        *,
        copy_grad: bool = True,
        use_graph: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return the full score and coordinate gradient, or None if unavailable.

        The float32 Metal lane needs autograd, so it declines in inference mode.
        """
        self._cpu._validate_coords(coords)
        if self.weights.requires_grad:
            return None
        if coords.dtype != torch.float32:
            res = self._cpu_fallback().value_and_grad(
                coords, copy_grad=copy_grad, use_graph=use_graph
            )
            return None if res is None else tuple(res)
        if torch.is_inference_mode_enabled():
            return None
        if self.host is not None:
            plan = self.host._get_whole_pose_plan(coords)
            if plan is None or plan._extra_terms or plan._constraints_dirty():
                return None
        self._sync_weights()
        with torch.enable_grad():
            c_mps = coords.detach().contiguous().to(_MPS).requires_grad_(True)
            e_mps = self.gpu(c_mps)
            (g_mps,) = torch.autograd.grad(e_mps.sum(), c_mps)
        _commit_mps()
        host_res = None
        if self.host is not None:
            host_res = self.host.value_and_grad(
                coords, copy_grad=False, use_graph=use_graph
            )
            if host_res is None:
                return None
        e_gpu, g_gpu = e_mps.detach().to(coords.device), g_mps.detach().to(
            coords.device
        )
        return (
            (e_gpu, g_gpu)
            if host_res is None
            else (host_res[0] + e_gpu, host_res[1] + g_gpu)
        )


class OffloadedRotamerScoringModule(_OffloadedScorer):
    """A RotamerScoringModule split between the host and the GPU."""

    def __init__(self, plan, cpu, host_module, gpu_module):
        super().__init__(plan, cpu, host_module, gpu_module)
        t = gpu_module.term_modules[0]
        self.shape = (t.n_poses, t.n_rots, t.n_rots)
        self.unique_prefix_nnz = None

    def _layouts(self, coords):
        self.unique_prefix_nnz = None
        if coords.dtype != torch.float32 or (
            torch.is_grad_enabled()
            and (coords.requires_grad or self.weights.requires_grad)
        ):
            idx, vals, _, _ = self._cpu_fallback()._weighted_entries_by_layout(coords)
            return list(zip(idx, vals))
        self._sync_weights()
        idx, vals, _, _ = self.gpu._weighted_entries_by_layout(
            coords.contiguous().to(_MPS)
        )
        _commit_mps()
        if len(idx) == 1:
            self.unique_prefix_nnz = idx[0].shape[1]
        entries = list(zip(idx, vals))
        if self.host is not None:
            host = self.host(coords).coalesce()
            entries.append((host.indices().int(), host.values()))
        return entries

    def forward_sparse_entries(self, coords):
        """Return int32 indices and scores on the host, with distinct entries first."""
        entries = self._layouts(coords)
        if not entries:
            return (
                torch.empty((3, 0), device="cpu", dtype=torch.int32),
                coords.new_empty(0),
            )
        return (
            torch.cat([idx.cpu() for idx, _ in entries], dim=1),
            torch.cat([vals.cpu() for _, vals in entries]),
        )

    def forward_device_entries(self, coords):
        """Return the table as ``[(indices, values)]`` layouts on the GPU."""
        if coords.dtype != torch.float32:
            raise TypeError("Metal interaction graphs require float32 coordinates")
        return [(i.to(_MPS), v.to(_MPS)) for i, v in self._layouts(coords)]

    def __call__(self, coords):
        indices, values = self.forward_sparse_entries(coords)
        return torch.sparse_coo_tensor(
            indices,
            values,
            size=self.shape,
            is_coalesced=False,
            check_invariants=False,
            device=values.device,
        )
