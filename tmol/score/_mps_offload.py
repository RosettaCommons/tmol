"""Run a CPU score function's Metal-capable terms on the Apple GPU.

MPS is an overlay on the CPU backend, not a device poses are placed on. The
caller works with CPU tensors throughout: poses, coordinates, rotamer sets,
the packer's bookkeeping and the minimizer's degrees of freedom all live on
the host, and every result handed back is a host tensor. Only the expensive
operations run on Metal -- the pairwise score terms, the interaction-graph
energy accumulation and simulated annealing -- and their inputs are copied to
the GPU when each one runs, with only results copied back. Nothing asks the
caller to move anything, and ``TMOL_MPS_OFFLOAD=0`` removes the overlay
without changing a result's device or shape.

The pairwise terms that dominate scoring have Metal kernels; the rest of the
machinery does not. A CPU ``ScoreFunction`` prepares each term once, copies
the selected terms' native arguments to Metal and sums the two halves.
Memory is unified, so moving coordinates across costs little, and the
halves run concurrently: the Metal work is committed before the host half
starts.

Placement is per term and per use, because a Metal kernel is not always the
faster one. Whole-pose scoring offloads LJ/LK and electrostatics only: lk_ball's
backward and hbond's pose kernel measure slower on Metal than on the host.
For packing, lk_ball and hbond win too. Differentiable rotamer scoring stays
on the CPU because Metal lacks the sparse backward kernels.

Set ``TMOL_MPS_OFFLOAD=0`` to keep everything on the host.
"""

import os

import attr
import torch

from tmol.score._score_types import ScoreType
from tmol_core.scoring.channels import NATIVE_SCORES, PAIR_LAYOUTS, TERM_CHANNELS
from tmol_core.scoring.plan import HBOND_POLY_TABLE
from tmol.score.common._scoring_module import (
    _PoseInputs,
    _RotamerInputs,
    TermRotamerScoringModule,
)
from tmol.score.hbond._params import _metal_polynomials

WHOLE_POSE_SCORE_TYPES = frozenset(
    ScoreType[lane]
    for key in PAIR_LAYOUTS
    if NATIVE_SCORES[key].family == "atom_pair"
    for lane in TERM_CHANNELS[key]
)
ROTAMER_SCORE_TYPES = frozenset(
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
    """Start the queued Metal work without waiting for it.

    PyTorch holds the MPS command buffer open until something forces it, so
    without this the GPU half would only start once its result is read and
    would overlap nothing. Recording an event commits the buffer.
    """
    torch.mps.Event().record()


@attr.s(auto_attribs=True, frozen=True)
class OffloadPlan:
    """Which of a score function's terms, and weight lanes, go to the GPU."""

    host_indices: tuple[int, ...]
    gpu_indices: tuple[int, ...]
    host_lanes: torch.Tensor
    gpu_lanes: torch.Tensor

    @classmethod
    def for_terms(cls, terms, offloadable):
        host, gpu, host_lanes, gpu_lanes = [], [], [], []
        lane = 0
        for i, term in enumerate(terms):
            types = term.score_types()
            n = len(types)
            # Only stock terms have a known native Metal argument layout.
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
        )

    def split_modules(self, terms, modules):
        """Keep host modules and copy only the selected native arguments to Metal."""
        topology = {}

        def move(value):
            if not isinstance(value, torch.Tensor):
                return value
            if value.is_floating_point():
                return value.to(_MPS)
            # Separate Parameter wrappers can refer to the same integer view.
            key = (value.data_ptr(), value.dtype, value.shape, value.stride())
            if key not in topology:
                topology[key] = value.to(_MPS)
            return topology[key]

        first = modules[self.gpu_indices[0]]
        common = tuple(map(move, first.common_parameters))
        if isinstance(first, TermRotamerScoringModule):
            inputs = _RotamerInputs(common)
        else:
            # Only CPU/CUDA plans need the extra connection and distance tables.
            inputs = _PoseInputs(
                common, move(first._neighbor_block_type_n_atoms), None, None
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
        self.plan = plan
        self._cpu = cpu
        self.host = host_module
        self.gpu = gpu_module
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
        """A separate CPU term cannot see changes made to a rendered GPU term."""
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
        train_weights = torch.is_grad_enabled() and self.weights.requires_grad
        if coords.dtype != torch.float32 or train_weights:
            return None, call(self._cpu_fallback(), coords)
        self._sync_weights()
        gpu = call(self.gpu, coords.to(_MPS))
        _commit_mps()
        host = call(self.host, coords) if self.host is not None else None
        return host, gpu.to(coords.device)

    def __call__(self, coords, sum_terms=True, apply_weights=True):
        def call(module, c):
            return module(c, sum_terms=sum_terms, apply_weights=apply_weights)

        host, gpu = self._run(coords, call)
        if sum_terms:
            return gpu if host is None else host + gpu
        return self.plan.unsplit_lanes(host, gpu)

    def unweighted_scores(self, coords):
        def call(module, c):
            return module.unweighted_scores(c)

        return self.plan.unsplit_lanes(*self._run(coords, call))

    def value_and_grad(
        self,
        coords: torch.Tensor,
        *,
        copy_grad: bool = True,
        use_graph: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.weights.requires_grad:
            return None
        if coords.dtype != torch.float32:
            return self._cpu_fallback().value_and_grad(
                coords, copy_grad=copy_grad, use_graph=use_graph
            )
        if self.host is not None:
            plan = self.host._get_whole_pose_plan(coords)
            if plan is None or plan._extra_terms:
                return None
        self._sync_weights()
        with torch.enable_grad():
            c_mps = coords.detach().to(_MPS).requires_grad_(True)
            e_mps = self.gpu(c_mps)
            (g_mps,) = torch.autograd.grad(e_mps.sum(), c_mps)
        _commit_mps()
        host_res = (
            self.host.value_and_grad(coords, copy_grad=False, use_graph=use_graph)
            if self.host is not None
            else None
        )
        e_gpu = e_mps.detach().to(coords.device)
        g_gpu = g_mps.detach().to(coords.device)
        if host_res is None:
            return e_gpu, g_gpu
        return host_res[0] + e_gpu, host_res[1] + g_gpu


class OffloadedRotamerScoringModule(_OffloadedScorer):
    """A RotamerScoringModule split between the host and the GPU.

    The packer's CPU interaction-graph builder accumulates without atomics, so
    it runs in parallel only over entries with distinct (pose, rot1, rot2)
    keys and serially over the rest. ``unique_prefix_nnz`` tells it how many
    leading entries are distinct. The GPU terms share one rotamer-pair
    dispatch, which visits each pair once, so when the GPU half comes back as
    a single layout it is distinct throughout. It goes first, and it is
    nearly the whole table: the host terms only add entries at pairs it
    already holds. The host half, coalesced and small, is the tail.
    """

    def __init__(self, plan, cpu, host_module, gpu_module):
        super().__init__(plan, cpu, host_module, gpu_module)
        term = gpu_module.term_modules[0]
        self.shape = (term.n_poses, term.n_rots, term.n_rots)
        self.unique_prefix_nnz = None

    def _layouts(self, coords):
        self.unique_prefix_nnz = None
        if coords.dtype != torch.float32 or (
            torch.is_grad_enabled()
            and (coords.requires_grad or self.weights.requires_grad)
        ):
            indices, values, _, _ = self._cpu_fallback()._weighted_entries_by_layout(
                coords
            )
            return list(zip(indices, values))

        self._sync_weights()
        indices, values, _, _ = self.gpu._weighted_entries_by_layout(coords.to(_MPS))
        _commit_mps()
        if len(indices) == 1:
            self.unique_prefix_nnz = indices[0].shape[1]
        entries = list(zip(indices, values))
        if self.host is not None:
            # Run and coalesce the host terms before reading any GPU result.
            host = self.host(coords).coalesce()
            entries.append((host.indices().int(), host.values()))
        return entries

    def forward_sparse_entries(self, coords):
        """Return int32 indices and scores on the host, with distinct entries first."""
        entries = self._layouts(coords)
        if not entries:
            return torch.empty(
                (3, 0), device="cpu", dtype=torch.int32
            ), coords.new_empty(0)
        return (
            torch.cat([idx.cpu() for idx, _ in entries], dim=1),
            torch.cat([vals.cpu() for _, vals in entries]),
        )

    def forward_device_entries(self, coords):
        """Return the table as ``[(indices, values)]`` layouts on the GPU.

        For a packer that builds its interaction graph on the GPU. The GPU
        half stays where it was computed, one layout per dispatch; the host
        half is coalesced and copied up, so no (pose, rot1, rot2) key gets
        more than one entry from each half -- which keeps the graph builder's
        atomic sums independent of thread order.
        """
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
