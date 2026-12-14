"""Prepared fixed-chemistry OptH conformer, 1-pass static-IG, and batched annealing plans."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, fields, replace
import threading
from typing import Any

import numpy as np
import torch

from tmol.numeric import coord_dihedrals
from tmol.io.details._tensor_leaf_atoms import _move_tensor_state
from tmol.pack._prepared_opth import PreparedOptHTask
from tmol_core.io.tensor_plan import conformer_record, packing_topology
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._energy_tensor_plan import (
    ScoringTensorParameters,
    _bind_scorer,
    _export_scorer,
)
from tmol.score._score_function import RotamerScoringModule, ScoreFunction
from tmol_core.pack.annealing import validate_anneal_trajectories
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.streaming import interaction_graph_chunk_size
from tmol_core.scoring.tensor_store import (
    ANNEAL_INPUTS,
    IG_INPUTS,
    precompute_static_retained_ig,
)

_RNG_TLS = threading.local()


def _local_generator(device: torch.device) -> torch.Generator:
    if not hasattr(_RNG_TLS, "gens"):
        _RNG_TLS.gens = {}
    if device not in _RNG_TLS.gens:
        _RNG_TLS.gens[device] = torch.Generator(device=device)
    return _RNG_TLS.gens[device]


def _phase_seed_tensor(device: torch.device, seeds: Sequence[int]) -> torch.Tensor:
    gen = _local_generator(device)
    if device.type != "cuda":
        gen.manual_seed(int(seeds[0]))
        return torch.empty((), dtype=torch.int64, device=device).random_(
            -(1 << 63), None, generator=gen
        )
    # Draw just one row for a broadcast seed, preserving the single-pose RNG stream.
    shared = len(set(seeds)) == 1
    rows = torch.empty(
        (1 if shared else len(seeds), 3), dtype=torch.int64, device=device
    )
    for i in range(len(rows)):
        gen.manual_seed(int(seeds[i]))
        rows[i].random_(-(1 << 63), None, generator=gen)
    return rows[0] if len(seeds) == 1 else rows.expand(len(seeds), 3).contiguous()


@dataclass(frozen=True)
class _OptHConformerPlan:
    original_forest: tuple[torch.Tensor, ...]
    conformer_forest: torch.Tensor
    nodes: torch.Tensor
    scans: torch.Tensor
    generations: torch.Tensor
    dof_source: torch.Tensor
    chi_target: torch.Tensor
    chi_initial: torch.Tensor
    correction_target: torch.Tensor
    correction_atoms: torch.Tensor
    correction_valid: torch.Tensor
    chi_intended: torch.Tensor
    copy_target: torch.Tensor
    copy_source: torch.Tensor
    rotamer_indices: dict[str, torch.Tensor | int]
    coordinate_shape: tuple[int, int, int]

    def __post_init__(self) -> None:
        cids = self.conformer_forest[1:, 0].long()
        object.__setattr__(self, "_original_ids_long", self.original_forest[0].long())
        object.__setattr__(self, "_conformer_ids_long", cids)
        dev, sel = cids.device, self.correction_valid
        if self.correction_atoms.numel() > 0 and bool(sel.any()):
            r2k = torch.zeros(len(self.dof_source), dtype=torch.long, device=dev)
            r2k[cids] = torch.arange(1, cids.numel() + 1, dtype=torch.long, device=dev)
            ct, ca, ci = (
                self.correction_target[sel],
                r2k[self.correction_atoms[sel]],
                self.chi_intended[sel],
            )
        else:
            empty = torch.empty(0, dtype=torch.long, device=dev)
            ct, ca = empty, empty.reshape(0, 4)
            ci = torch.empty(0, dtype=torch.float64, device=dev)
        object.__setattr__(self, "_corr_target", ct)
        object.__setattr__(self, "_corr_kto_atoms", ca)
        object.__setattr__(self, "_corr_intended", ci)

    def tensor_state(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_state(cls, state, device):
        # Scan generations are host metadata, even when the forest lives on CUDA.
        state = state.copy()
        gen = torch.as_tensor(state.pop("generations"), device="cpu")
        return cls(**_move_tensor_state(state, device), generations=gen)

    def to(self, device: torch.device) -> _OptHConformerPlan:
        return self.from_state(self.tensor_state(), device)

    @classmethod
    @torch.no_grad()
    def prepare(
        cls, pose: PoseStack, prepared: PreparedOptHTask
    ) -> tuple[_OptHConformerPlan, RotamerSet]:
        """Keep the initial rotamers for scoring setup to avoid rebuilding them."""
        from tmol.pack.rotamer._build_rotamers import build_rotamers
        from tmol.pack.rotamer._samplers import (
            FallbackSampler,
            IncludeCurrentSampler,
            OptHSampler,
        )

        if prepared._flip_NHQ:
            raise ValueError("Tensor OptH currently requires flip_NHQ=False")
        task = prepared.bind(pose)
        samplers = tuple(task.conformer_samplers)
        if task.bump_check or any(
            type(s) not in (OptHSampler, IncludeCurrentSampler, FallbackSampler)
            for s in samplers
        ):
            raise ValueError("Unsupported tensor OptH task or conformer sampler")
        _, rotamers = build_rotamers(
            pose, task, pose.packed_block_types.chem_db, _annotation_plan=prepared
        )
        pbt, types = pose.packed_block_types, rotamers.block_type_ind_for_rot
        expected_bt = pose.block_type_ind64[
            rotamers.pose_for_rot, rotamers.block_ind_for_rot.long()
        ]
        if rotamers.correlated_groups or not torch.equal(types, expected_bt):
            raise ValueError(
                "Tensor OptH requires independent fixed-residue proton groups"
            )

        state = conformer_record(
            pose, task, rotamers, pbt.rotamer_kinforest, copy_counts=torch.clone
        )
        return cls.from_state(state, pose.device), rotamers

    @torch.no_grad()
    def build(self, coords: torch.Tensor) -> RotamerSet:
        from tmol.kinematics.compiled._compiled_ops import (
            _forward_only_op,
            _inverse_kin,
        )

        if (
            tuple(coords.shape) != self.coordinate_shape
            or coords.dtype != torch.float32
            or coords.device != self.conformer_forest.device
        ):
            raise ValueError(
                "Tensor OptH requires its prepared float32 coordinate layout and device"
            )
        _, doftype, parent, x, y, z = self.original_forest
        flat = coords.reshape(-1, 3)
        orig = flat[self._original_ids_long]  # type: ignore[attr-defined]
        orig[0] = 0
        dofs = torch.empty(
            (len(self.dof_source) + 1, 9), dtype=torch.float32, device=coords.device
        )
        dofs[0].zero_()
        dofs[1:] = _inverse_kin(orig, parent, x, y, z, doftype)[self.dof_source]
        dofs[self.chi_target, 3] = self.chi_initial

        corr_kto: torch.Tensor = self._corr_kto_atoms  # type: ignore[attr-defined]
        if corr_kto.numel() > 0:
            kto = _forward_only_op(
                dofs, self.nodes, self.scans, self.generations, self.conformer_forest
            )
            xyz = kto[corr_kto].double()
            measured = coord_dihedrals(xyz[:, 0], xyz[:, 1], xyz[:, 2], xyz[:, 3])
            delta = (
                self._corr_intended - measured + np.pi  # type: ignore[attr-defined]
            ) % (2 * np.pi) - np.pi
            dofs[:, 3].index_add_(
                0, self._corr_target, delta.float()  # type: ignore[attr-defined]
            )
        res = torch.zeros(
            (len(self.dof_source), 3), dtype=torch.float32, device=coords.device
        )
        res[self._conformer_ids_long] = _forward_only_op(  # type: ignore[attr-defined]
            dofs, self.nodes, self.scans, self.generations, self.conformer_forest
        )[1:]
        if self.copy_target.numel() > 0:
            res[self.copy_target] = flat[self.copy_source]
        return RotamerSet(coords=res, **self.rotamer_indices)


@dataclass(frozen=True)
class _TensorOptHPlan:
    conformers: _OptHConformerPlan
    scoring: dict[str, Any]
    block_types: torch.Tensor
    n_types: int
    destination: torch.Tensor
    pose_for_atom: torch.Tensor
    block_for_atom: torch.Tensor
    atom_in_block: torch.Tensor

    @classmethod
    @torch.no_grad()
    def from_pose(
        cls,
        pose: PoseStack,
        score: ScoreFunction,
        parameters: ScoringTensorParameters,
        *,
        prepared=None,
    ) -> _TensorOptHPlan:
        from tmol.database import ParameterDatabase
        from tmol.pack._pack_rotamers import _max_poses_per_packing_chunk

        if pose.n_poses > _max_poses_per_packing_chunk(pose):
            raise ValueError("Prepare each qualified OptH packing chunk separately")
        if prepared is None:
            prepared = PreparedOptHTask(pose, flip_NHQ=False)
        conformers, rotamers = _OptHConformerPlan.prepare(pose, prepared)
        pbt = pose.packed_block_types
        scoring = _export_scorer(
            score.render_rotamer_scoring_module(
                pose, rotamers, _allow_mps_offload=False
            ),
            tuple(rotamers.coords.shape),
            parameters,
            share_block_types=(pbt.chem_db is ParameterDatabase.get_default().chemical),
        )
        return cls(
            conformers,
            scoring,
            **_move_tensor_state(packing_topology(pose), pose.device),
        )

    def tensor_state(self):
        return {
            "conformers": self.conformers.tensor_state(),
            "scoring": self.scoring,
            "topology": {
                k: v
                for k, v in vars(self).items()
                if k not in ("conformers", "scoring")
            },
        }

    def to(self, device: torch.device) -> _TensorOptHPlan:
        moved = {
            f.name: getattr(self, f.name).to(device)
            for f in fields(self)
            if isinstance(getattr(self, f.name), torch.Tensor)
        }
        return replace(self, conformers=self.conformers.to(device), **moved)

    def bind(
        self, parameters: ScoringTensorParameters, *, max_cached_entry_bytes: int = 0
    ) -> _BoundTensorOptH:
        if parameters.device != self.block_types.device:
            raise ValueError("Stage the OptH plan on the parameter bundle's device")
        scorer, _, _ = _bind_scorer(self.scoring, parameters, torch.float32)
        if not isinstance(scorer, RotamerScoringModule):
            raise ValueError("OptH requires a rotamer scoring plan")
        return _BoundTensorOptH(self, scorer, max_cached_entry_bytes)


class _BoundTensorOptH:
    def __init__(
        self,
        plan: _TensorOptHPlan,
        scorer: RotamerScoringModule,
        max_cached_entry_bytes: int = 0,
    ) -> None:
        if type(max_cached_entry_bytes) is not int or max_cached_entry_bytes < 0:
            raise ValueError(
                "The sparse entry cache budget must be a nonnegative integer"
            )
        self.plan = plan
        self.scorer = scorer
        self.max_cached_entry_bytes = max_cached_entry_bytes
        device = plan.block_types.device
        self.device = device
        self.chunk_size = interaction_graph_chunk_size(device.type)
        rot_idx = plan.conformers.rotamer_indices

        self._rot_np = {k: rot_idx[k].detach().cpu().numpy() for k in IG_INPUTS}
        ret = precompute_static_retained_ig(
            self._rot_np, plan.block_types.detach().cpu().numpy()
        )
        self._has_molten_blocks = bool(ret["has_molten"])
        self._max_n_rots = int(ret["max_n_rotamers_per_pose"])
        self._coord_offset_for_rot_long = rot_idx["coord_offset_for_rot"].long()  # type: ignore[union-attr]
        cshape = plan.conformers.coordinate_shape
        self._unpadded_destination = plan.destination.numel() == int(
            cshape[0] * cshape[1]
        )

        self._ig_prefix: tuple[torch.Tensor, ...] = ()
        self._static_ig_tail: tuple[torch.Tensor, ...] = ()
        self._anneal_prefix: tuple[torch.Tensor, ...] = ()
        if self._has_molten_blocks:

            self._ig_prefix, self._static_ig_tail, self._anneal_prefix = _ig_tensors(
                rot_idx, ret, device
            )
            self._fixed, self._to_original = self._static_ig_tail[7:9]
            self._molten = tuple(
                torch.as_tensor(ret[k], device=device)
                for k in ("molten_pose_idx", "molten_block_idx")
            )
            self._real_molten = tuple(
                torch.as_tensor(ret[k], device=device)
                for k in ("real_molten_pose_idx", "real_molten_slot_idx")
            )
            self._real_molten_offsets = torch.as_tensor(
                ret["real_molten_offsets"], device=device
            )

    @property
    def _owned_static_gpu_bytes(self) -> int:
        if self.device.type != "cuda":
            return 0
        extra = sum(
            t.nbytes
            for group in (
                self._ig_prefix,
                self._static_ig_tail[1:],
                self._anneal_prefix,
            )
            for t in group
        )
        return self._coord_offset_for_rot_long.nbytes + extra

    def _scatter_chosen(
        self, rotamer_coords: torch.Tensor, top_assignment: torch.Tensor
    ) -> torch.Tensor:
        bc = top_assignment[self._real_molten] + self._real_molten_offsets
        chosen = self._fixed.clone()
        chosen[self._molten] = self._to_original[bc]
        p = self.plan
        src = (
            self._coord_offset_for_rot_long[chosen[p.pose_for_atom, p.block_for_atom]]
            + p.atom_in_block
        )
        alloc = torch.empty if self._unpadded_destination else torch.zeros
        res = alloc(
            p.conformers.coordinate_shape, dtype=torch.float32, device=self.device
        )
        res.reshape(-1, 3)[p.destination] = rotamer_coords[src]
        return res

    @torch.no_grad()
    def __call__(
        self,
        coords: torch.Tensor,
        *,
        seed: int,
        n_anneal_trajectories: int,
    ) -> torch.Tensor:
        if not self._has_molten_blocks:
            if (
                tuple(coords.shape) != self.plan.conformers.coordinate_shape
                or coords.dtype != torch.float32
                or coords.device != self.device
            ):
                raise ValueError(
                    "Tensor OptH requires its prepared float32 coordinate layout"
                )
            return coords.clone()

        n_traj = validate_anneal_trajectories(n_anneal_trajectories)
        rotamers = self.plan.conformers.build(coords)
        inds, vals = self.scorer.forward_sparse_entries(rotamers.coords)
        top = self._anneal(
            self._ig_prefix,
            self._static_ig_tail,
            self._anneal_prefix,
            self._max_n_rots,
            inds,
            vals,
            (seed,),
            n_traj,
        )
        return self._scatter_chosen(rotamers.coords, top)

    def _anneal(
        self, prefix, tail, counts, max_rots, indices, values, seeds, trajectories
    ):
        from tmol.pack.compiled._compiled import _bridge

        ig = _bridge.pack_build_ig(
            0,
            self.chunk_size,
            -1,
            [*prefix, indices.contiguous(), values.contiguous(), *tail],
        )
        e1b, *neighbors, e2b = ig[10:16]
        phase_seeds = _phase_seed_tensor(self.device, seeds)
        _, assignment = _bridge.pack_anneal(
            max_rots,
            self.chunk_size,
            trajectories,
            [*counts, *neighbors, e1b, e2b, phase_seeds],
        )
        return assignment[:, 0, :]


def _ig_tensors(rot, retained, device):
    """Torch bridge layout for a singleton or a merged batch."""

    def upload(values, key, dtype=torch.int64):
        return torch.as_tensor(values[key], device=device, dtype=dtype).contiguous()

    prefix = (
        *(upload(rot, k) for k in IG_INPUTS[:-1]),
        torch.empty(0, dtype=torch.int64, device=device),
        upload(rot, "block_ind_for_rot", torch.int32),
    )
    maps = ("fixed", "inverse_rotamers", "old_to_new_rot", "keep_rotamer", "keep_block")
    tail = (
        torch.tensor(
            [retained["max_n_rotamers_per_pose"]], dtype=torch.int64, device="cpu"
        ),
        *(upload(retained, k) for k in (*ANNEAL_INPUTS, *maps)),
    )
    return prefix, tail, tuple(upload(retained, k, torch.int32) for k in ANNEAL_INPUTS)


def _batch_static_pack(data, device):
    rot, retained, shifts = data
    return (
        *_ig_tensors(rot, retained, device),
        torch.as_tensor(shifts, device=device),
        retained["max_n_rotamers_per_pose"],
        retained["block_pose_counts"].tolist(),
    )


@torch.no_grad()
def _run_batch_opth_inplace(
    opths: Sequence[_BoundTensorOptH | None],
    coords_list: Sequence[torch.Tensor],
    hydrogens: Sequence[torch.Tensor],
    seeds: Sequence[int],
    n_anneal_trajectories: int,
    streams: Sequence[torch.cuda.Stream | None],
    pack_batch: Callable,
) -> None:
    """Execute OptH across a batch using 1-pass IG + 1 unified multi-pose anneal."""
    active = [
        (i, o) for i, o in enumerate(opths) if o is not None and o._has_molten_blocks
    ]
    if not active:
        return
    first = active[0][1]
    device = first.device
    if len(active) == 1 or device.type != "cuda":
        for i, opth in active:
            with (
                torch.cuda.stream(streams[i])
                if streams[i] is not None
                else nullcontext()
            ):
                pk = opth(
                    coords_list[i],
                    seed=seeds[i],
                    n_anneal_trajectories=n_anneal_trajectories,
                )
                coords_list[i][0, hydrogens[i]] = pk[0, hydrogens[i]]
        return

    caller = torch.cuda.current_stream(device)
    rot_coords_list, inds_list, vals_list = [], [], []
    for i, opth in active:
        with torch.cuda.stream(streams[i]):
            rot = opth.plan.conformers.build(coords_list[i])
            inds, vals = opth.scorer.forward_sparse_entries(rot.coords)
            rot_coords_list.append(rot.coords)
            inds_list.append(inds)
            vals_list.append(vals)

    active_streams = {streams[i] for i, _ in active} - {None}
    for s in active_streams:
        caller.wait_stream(s)
    for rc, ii, vv in zip(rot_coords_list, inds_list, vals_list, strict=True):
        rc.record_stream(caller)
        ii.record_stream(caller)
        vv.record_stream(caller)

    ig_prefix, static_tail, anneal_prefix, ind_shifts, max_rots_pose, mb_widths = (
        pack_batch(_batch_static_pack, [opth for _, opth in active])
    )
    shifted_inds = [
        ii + ind_shifts[m] if m > 0 else ii for m, ii in enumerate(inds_list)
    ]
    assignment = first._anneal(
        ig_prefix,
        static_tail,
        anneal_prefix,
        max_rots_pose,
        torch.cat(shifted_inds, dim=1),
        torch.cat(vals_list),
        [seeds[i] for i, _ in active],
        validate_anneal_trajectories(n_anneal_trajectories),
    )

    for s in active_streams:
        s.wait_stream(caller)
    for m, (idx, o) in enumerate(active):
        es = streams[idx]
        top_m = assignment[m : m + 1, : mb_widths[m]]
        if es is not None:
            top_m.record_stream(es)
            rot_coords_list[m].record_stream(es)
        with torch.cuda.stream(es):
            pk = o._scatter_chosen(rot_coords_list[m], top_m)
            coords_list[idx][0, hydrogens[idx]] = pk[0, hydrogens[idx]]
