"""Prepared fixed-chemistry OptH conformer, 1-pass static-IG, and batched annealing plans."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import threading
from typing import Any

import torch

from tmol.io.details._tensor_leaf_atoms import _move_tensor_state
from tmol.pack._prepared_opth import PreparedOptHTask
from tmol_core.io.tensor_plan import (
    conformer_record,
    flat_chi_correction,
    packing_topology,
)
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._energy_tensor_plan import (
    BoundEnergyTensors,
    ScoringTensorParameters,
    _bind_scorer,
    _export_scorer,
)
from tmol.score._score_function import RotamerScoringModule, ScoreFunction
from tmol_core.pack.annealing import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    validate_anneal_trajectories,
)
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.streaming import interaction_graph_chunk_size
from tmol_core.scoring.tensor_store import (
    ANNEAL_INPUTS,
    IG_INPUTS,
    precompute_static_retained_ig,
    opth_atom_layout,
    validate_opth_coords,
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


class _OptHConformerPlan:
    def __init__(self, state, device):
        # Scan generations are host metadata even for CUDA forests.
        state = state.copy()
        generations = torch.as_tensor(state.pop("generations"), device="cpu")
        st = _move_tensor_state(state, device)
        self.coordinate_shape = st["coordinate_shape"]
        self.rotamer_indices = st["rotamer_indices"]
        ids, types, parent, x, y, z = st["original_forest"]
        self._original_ids = ids.long().clamp_min(0)  # forest root is -1
        self._inverse = (parent, x, y, z, types)
        forest = st["conformer_forest"]
        self._forward = (st["nodes"], st["scans"], generations, forest)
        self._conformer_ids = forest[1:, 0].long()
        self.dof_source = st["dof_source"]
        self.chi_target, self.chi_initial = st["chi_target"], st["chi_initial"]
        self.copy_target, self.copy_source = st["copy_target"], st["copy_source"]
        self._correction = None
        sel = st["correction_valid"]
        target = st["correction_target"][sel]
        if target.numel():
            r2k = torch.zeros(len(self.dof_source), dtype=torch.long, device=device)
            r2k[self._conformer_ids] = torch.arange(
                1, self._conformer_ids.numel() + 1, device=device
            )
            layout = flat_chi_correction(
                target,
                r2k[st["correction_atoms"][sel]],
                len(r2k),
                target.new_zeros(1),
                torch.arange(len(target), device=device, dtype=torch.int32),
            )
            self._correction = (st["chi_intended"][sel].float()[None], layout)

    @torch.no_grad()
    def build(self, coords: torch.Tensor) -> torch.Tensor:
        from tmol.kinematics.compiled._compiled_ops import (
            _forward_only_op,
            _inverse_kin,
        )

        validate_opth_coords(
            coords, self.coordinate_shape, self.dof_source.device, torch.float32
        )
        flat = coords.reshape(-1, 3)
        orig = flat.index_select(0, self._original_ids)
        orig[0] = 0
        dofs = torch.empty(
            (len(self.dof_source) + 1, 9), dtype=torch.float32, device=coords.device
        )
        dofs[0].zero_()
        torch.index_select(
            _inverse_kin(orig, *self._inverse), 0, self.dof_source, out=dofs[1:]
        )
        dofs[self.chi_target, 3] = self.chi_initial

        if self._correction is not None:
            from tmol.pack.rotamer._conformer_compiled import correct_chi_dofs

            chi, layout = self._correction
            trial = _forward_only_op(dofs, *self._forward)
            correct_chi_dofs(*layout[:4], chi, trial, *layout[4:], dofs)
        res = torch.zeros(
            (len(self.dof_source), 3), dtype=torch.float32, device=coords.device
        )
        res[self._conformer_ids] = _forward_only_op(dofs, *self._forward)[1:]
        if self.copy_target.numel() > 0:
            res[self.copy_target] = flat[self.copy_source]
        return res


@torch.no_grad()
def _prepare_conformers(
    pose: PoseStack, prepared: PreparedOptHTask
) -> tuple[dict[str, Any], RotamerSet]:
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
        raise ValueError("Tensor OptH requires independent fixed-residue proton groups")

    state = conformer_record(
        pose, task, rotamers, pbt.rotamer_kinforest, copy_counts=torch.clone
    )
    return state, rotamers


@torch.no_grad()
def _export_opth(
    pose: PoseStack,
    score: ScoreFunction,
    parameters: ScoringTensorParameters,
    *,
    prepared=None,
) -> dict[str, Any]:
    from tmol.database import ParameterDatabase
    from tmol.pack._pack_rotamers import _max_poses_per_packing_chunk

    if pose.n_poses > _max_poses_per_packing_chunk(pose):
        raise ValueError("Prepare each qualified OptH packing chunk separately")
    if prepared is None:
        prepared = PreparedOptHTask(pose, flip_NHQ=False)
    conformers, rotamers = _prepare_conformers(pose, prepared)
    pbt = pose.packed_block_types
    scoring = _export_scorer(
        score.render_rotamer_scoring_module(pose, rotamers, _allow_mps_offload=False),
        tuple(rotamers.coords.shape),
        parameters,
        share_block_types=(pbt.chem_db is ParameterDatabase.get_default().chemical),
    )
    return {
        "conformers": conformers,
        "scoring": scoring,
        "topology": packing_topology(pose),
    }


class _BoundTensorOptH:
    def __init__(self, state, parameters: ScoringTensorParameters) -> None:
        self.device = device = parameters.device
        self.conformers = _OptHConformerPlan(state["conformers"], device)
        self.scorer, _, _ = _bind_scorer(state["scoring"], parameters, torch.float32)
        if not isinstance(self.scorer, RotamerScoringModule):
            raise ValueError("OptH requires a rotamer scoring plan")
        self.chunk_size = interaction_graph_chunk_size(device.type)
        rot_idx = self.conformers.rotamer_indices

        # Transfer the integer topology once, including on cold CUDA binds.
        inputs = {k: rot_idx[k] for k in (*IG_INPUTS, "coord_offset_for_rot")}
        for k in ("destination", "block_for_atom", "atom_in_block"):
            inputs[k] = torch.as_tensor(state["topology"][k], device=device)
        flat = torch.cat([x.reshape(-1) for x in inputs.values()]).cpu()
        chunks = flat.split([x.numel() for x in inputs.values()])
        host = {
            k: x.view(inputs[k].shape).numpy()
            for k, x in zip(inputs, chunks, strict=True)
        }
        self._rot_np = {k: host[k] for k in IG_INPUTS}
        ret = precompute_static_retained_ig(self._rot_np)
        self._has_molten_blocks = ret["has_molten"]
        self._max_n_rots = ret["max_n_rotamers_per_pose"]
        if self._has_molten_blocks:
            self._ig_prefix, self._static_ig_tail, self._anneal_prefix = _ig_tensors(
                rot_idx, ret, device
            )
            layout = opth_atom_layout(self._rot_np, host["coord_offset_for_rot"], host)
            self._layout = torch.as_tensor(layout, device=device)

    @property
    def _owned_static_gpu_bytes(self) -> int:
        if self.device.type != "cuda" or not self._has_molten_blocks:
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
        return extra + self._layout.nbytes

    def _gather_chosen(
        self, rotamer_coords: torch.Tensor, top_assignment: torch.Tensor
    ) -> torch.Tensor:
        base, stride, slot = self._layout
        src = torch.addcmul(base, stride, top_assignment[0].index_select(0, slot))
        return rotamer_coords.index_select(0, src).unsqueeze(0)

    @torch.no_grad()
    def __call__(
        self,
        coords: torch.Tensor,
        *,
        seed: int,
        n_anneal_trajectories: int,
    ) -> torch.Tensor:
        if not self._has_molten_blocks:
            return coords.clone()

        n_traj = validate_anneal_trajectories(n_anneal_trajectories)
        rot_coords = self.conformers.build(coords)
        inds, vals = self.scorer.forward_sparse_entries(rot_coords)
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
        return self._gather_chosen(rot_coords, top)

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
    bounds: Sequence[BoundEnergyTensors],
    coords_list: Sequence[torch.Tensor],
    seeds: Sequence[int],
    streams: Sequence[torch.cuda.Stream | None],
    pack_batch: Callable,
) -> None:
    """Run one CUDA anneal for all poses with movable hydrogens."""
    active = [
        (i, b._opth)
        for i, b in enumerate(bounds)
        if b._opth is not None and b._opth._has_molten_blocks
    ]
    if not active:
        return
    if len(active) == 1:
        i, _ = active[0]
        with torch.cuda.stream(streams[i]):
            bounds[i]._apply_opth(coords_list[i], seeds[i])
        return

    first = active[0][1]
    caller = torch.cuda.current_stream(first.device)
    rot_coords_list, inds_list, vals_list = [], [], []
    for i, opth in active:
        with torch.cuda.stream(streams[i]):
            rot = opth.conformers.build(coords_list[i])
            inds, vals = opth.scorer.forward_sparse_entries(rot)
            rot_coords_list.append(rot)
            inds_list.append(inds)
            vals_list.append(vals)

    active_streams = {streams[i] for i, _ in active} - {None}
    for s in active_streams:
        caller.wait_stream(s)
    # Only sparse entries cross to the caller. Rotamers stay on their pose stream.
    if active_streams:
        for tensor in (*inds_list, *vals_list):
            tensor.record_stream(caller)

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
        DEFAULT_ANNEAL_TRAJECTORIES,
    )

    for s in active_streams:
        s.wait_stream(caller)
        assignment.record_stream(s)
    for m, (idx, o) in enumerate(active):
        es = streams[idx]
        top_m = assignment[m : m + 1, : mb_widths[m]]
        with torch.cuda.stream(es):
            pk = o._gather_chosen(rot_coords_list[m], top_m)
            h = bounds[idx]._hydrogen
            coords_list[idx][0, h] = pk[0, h]
