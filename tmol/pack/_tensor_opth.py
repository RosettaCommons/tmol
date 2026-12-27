"""Prepared fixed-chemistry OptH conformer, interaction graph, and batched annealing plans."""

from __future__ import annotations

from collections.abc import Sequence
import threading
from typing import Any

import numpy as np
import torch

from tmol.io.details._tensor_leaf_atoms import _move_tensor_state
from tmol.kinematics._kinematics import KinForest
from tmol.pack._prepared_opth import PreparedOptHTask
from tmol_core.io.tensor_plan import (
    conformer_record,
    flat_chi_correction,
    packing_topology,
)
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._energy_tensor_plan import (
    ScoringTensorParameters,
    _bind_scorer,
    _export_scorer,
    _gpu_storage_bytes,
)
from tmol.score._score_function import RotamerScoringModule, ScoreFunction
from tmol.utility._device import _numpy_from_tensors
from tmol_core.pack.tensor_opth import BaseTensorOptH
from tmol_core.scoring.tensor_energy import validate_pose_coords

_RNG_TLS = threading.local()


def _local_generator(device: torch.device) -> torch.Generator:
    gens = _RNG_TLS.__dict__.setdefault("gens", {})
    if (gen := gens.get(device)) is None:
        gens[device] = gen = torch.Generator(device=device)
    return gen


def _phase_seed_tensor(device: torch.device, seeds: Sequence[int]) -> torch.Tensor:
    gen = _local_generator(device)
    if device.type != "cuda":
        gen.manual_seed(int(seeds[0]))
        return torch.empty((), dtype=torch.int64, device=device).random_(
            -(1 << 63), None, generator=gen
        )
    # Draw just one row for a broadcast seed, preserving the single-pose RNG stream.
    rows = torch.empty(
        (1 if len(set(seeds)) == 1 else len(seeds), 3), dtype=torch.int64, device=device
    )
    for i in range(len(rows)):
        gen.manual_seed(int(seeds[i]))
        rows[i].random_(-(1 << 63), None, generator=gen)
    return rows[0] if len(seeds) == 1 else rows.expand(len(seeds), 3).contiguous()


def _as_tensor(val: Any, **kwargs: Any) -> torch.Tensor:
    if isinstance(val, np.ndarray) and not val.flags.c_contiguous:
        val = np.ascontiguousarray(val)
    return torch.as_tensor(val, **kwargs)


class _OptHConformerPlan:
    def __init__(self, state: dict[str, Any], device: torch.device) -> None:
        # Scan generations are host metadata even for CUDA forests.
        state = state.copy()
        generations = _as_tensor(state.pop("generations"), device="cpu")
        state.pop("rotamer_indices")
        # Filter chi corrections on CPU when possible to avoid CUDA boolean-mask syncs.
        corr = {
            k: state.pop(k)
            for k in (
                "correction_valid",
                "correction_target",
                "correction_atoms",
                "chi_intended",
            )
        }
        st = _move_tensor_state(state, device)
        self.coordinate_shape = st["coordinate_shape"]
        self._original = KinForest(*st["original_forest"])
        self._original_ids = self._original.id.clamp_min(0)  # forest root is -1
        forest = st["conformer_forest"]
        self._forward = (st["nodes"], st["scans"], generations, forest)
        self._conformer_ids = forest[1:, 0].long()
        self.dof_source = st["dof_source"]
        self.chi_target, self.chi_initial = st["chi_target"], st["chi_initial"]
        self.copy_target, self.copy_source = st["copy_target"], st["copy_source"]
        self._correction = None
        sel = _as_tensor(corr["correction_valid"], dtype=torch.bool)
        if sel.is_cuda:
            sel = sel.nonzero(as_tuple=False).squeeze(-1)
        work = sel.device
        target = _as_tensor(corr["correction_target"], device=work)[sel]
        if target.numel():
            cids = (
                self._conformer_ids.to(work)
                if work.type == "cuda"
                else _as_tensor(state["conformer_forest"], device="cpu")[1:, 0].long()
            )
            r2k = torch.zeros(len(self.dof_source), dtype=torch.long, device=work)
            r2k[cids] = torch.arange(1, cids.numel() + 1, device=work)
            layout = flat_chi_correction(
                target,
                r2k[_as_tensor(corr["correction_atoms"], device=work)[sel]],
                len(r2k),
                target.new_zeros(1),
                torch.arange(len(target), device=work, dtype=torch.int32),
            )
            chi = _as_tensor(corr["chi_intended"], device=work)[sel].float()[None]
            if work != device:
                zero = layout[0].to(device)
                layout = (zero, zero, zero, *(t.to(device) for t in layout[3:]))
                chi = chi.to(device)
            self._correction = (chi, layout)

    def build(self, coords: torch.Tensor) -> torch.Tensor:
        from tmol.kinematics.compiled._compiled_ops import _forward_with_ht_op

        validate_pose_coords(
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
            self._original.inverse(orig), 0, self.dof_source, out=dofs[1:]
        )
        dofs[self.chi_target, 3] = self.chi_initial

        if self._correction is not None:
            from tmol.pack.rotamer._conformer_compiled import correct_chi_dofs

            chi, layout = self._correction
            trial = _forward_with_ht_op(dofs, *self._forward)[0]
            correct_chi_dofs(*layout[:4], chi, trial, *layout[4:], dofs)
        res = torch.zeros(
            (len(self.dof_source), 3), dtype=torch.float32, device=coords.device
        )
        res[self._conformer_ids] = _forward_with_ht_op(dofs, *self._forward)[0][1:]
        if self.copy_target.numel() > 0:
            res[self.copy_target] = flat[self.copy_source]
        return res


@torch.no_grad()
def _export_opth(
    pose: PoseStack,
    score: ScoreFunction,
    parameters: ScoringTensorParameters,
    *,
    share_block_types: bool,
) -> dict[str, Any] | None:
    from tmol.pack.rotamer._build_rotamers import build_rotamers

    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    if not prepared.enabled:
        return None
    task = prepared.bind(pose)
    _, rotamers = build_rotamers(
        pose, task, pose.packed_block_types.chem_db, _annotation_plan=prepared
    )
    pbt, types = pose.packed_block_types, rotamers.block_type_ind_for_rot
    expected_bt = pose.block_type_ind64[
        rotamers.pose_for_rot, rotamers.block_ind_for_rot.long()
    ]
    if rotamers.correlated_groups or not torch.equal(types, expected_bt):
        raise ValueError("Tensor OptH requires independent fixed-residue proton groups")

    return {
        "conformers": conformer_record(
            pose, task, rotamers, pbt.rotamer_kinforest, copy_counts=torch.clone
        ),
        "scoring": _export_scorer(
            score.render_rotamer_scoring_module(
                pose, rotamers, _allow_mps_offload=False
            ),
            tuple(rotamers.coords.shape),
            parameters,
            share_block_types=share_block_types,
        ),
        "topology": packing_topology(pose),
    }


class _BoundTensorOptH(BaseTensorOptH):
    _cat = staticmethod(torch.cat)
    _stream = staticmethod(torch.cuda.stream)
    # Search is discrete. Rebuild the selected hydrogens with gradients enabled.
    _entries = torch.no_grad()(BaseTensorOptH._entries)

    def __init__(
        self, state: dict[str, Any], parameters: ScoringTensorParameters
    ) -> None:
        self.device = device = parameters.device
        self.plat = device.type
        rot_idx, topology = state["conformers"]["rotamer_indices"], state["topology"]
        keys = (
            *((rot_idx, k) for k in (*self._layout_fields, "coord_offset_for_rot")),
            *(
                (topology, k)
                for k in ("destination", "block_for_atom", "atom_in_block")
            ),
        )
        if cuda_items := [
            (k, src[k]) for src, k in keys if torch.is_tensor(src[k]) and src[k].is_cuda
        ]:
            host = dict(
                zip(
                    (k for k, _ in cuda_items),
                    _numpy_from_tensors(*(t for _, t in cuda_items)),
                    strict=True,
                )
            )
            rot_idx, topology = {**rot_idx, **host}, {**topology, **host}
        self._prepare_topology(rot_idx, topology, self.plat)
        if self._has_molten_blocks:
            self._layout = torch.as_tensor(self._layout, device=device)
            self.conformers = _OptHConformerPlan(state["conformers"], device)
            self.scorer, _, self._scorer_bytes = _bind_scorer(
                state["scoring"], parameters, torch.float32
            )
            if not isinstance(self.scorer, RotamerScoringModule):
                raise ValueError("OptH requires a rotamer scoring plan")

    @property
    def _owned_static_gpu_bytes(self) -> int:
        if not self._has_molten_blocks:
            return 0
        conf = self.conformers
        tensors = [self._layout, *self._ig, conf._original_ids, conf._conformer_ids]
        if conf._correction is not None:
            tensors.extend((conf._correction[0], *conf._correction[1]))
        return self._scorer_bytes + _gpu_storage_bytes(tensors)

    def _gather_chosen(
        self, rotamer_coords: torch.Tensor, top_assignment: torch.Tensor
    ) -> torch.Tensor:
        base, stride, slot = self._layout
        src = torch.addcmul(base, stride, top_assignment.index_select(0, slot))
        return rotamer_coords.index_select(0, src).unsqueeze(0)

    def _anneal_batch(self, active, indices, values, seeds, pack_batch, streams):
        # Sparse entries cross to the caller. Rotamers stay on their pose stream.
        caller = torch.cuda.current_stream(self.device)
        workers = set(streams) - {None}
        for stream in workers:
            caller.wait_stream(stream)
        if workers:
            for tensor in (*indices, *values):
                tensor.record_stream(caller)
        assignment = super()._anneal_batch(
            active, indices, values, seeds, pack_batch, streams
        )
        for stream in workers:
            stream.wait_stream(caller)
            assignment.record_stream(stream)
        return assignment

    def _anneal(self, layout, indices, values, seeds, trajectories):
        from tmol.pack.compiled._compiled import (
            _annealing_inputs,
            _bridge,
            _build_interaction_graph,
        )

        ig = _build_interaction_graph(
            False, self.chunk_size, layout, indices.contiguous(), values.contiguous()
        )
        maximum, arrays = _annealing_inputs(ig)
        _, assignment = _bridge.pack_anneal(
            maximum,
            self.chunk_size,
            trajectories,
            [*arrays, _phase_seed_tensor(self.device, seeds)],
        )
        return assignment[:, 0, :]

    @staticmethod
    def _put_shifts(shifts, device):
        return torch.as_tensor(shifts, device=device).unbind()

    @classmethod
    def _ig_tensors(cls, rot, device):
        """Upload the six native graph inputs in two integer-width groups."""
        rows = [
            torch.as_tensor(rot[k], dtype=torch.long, device="cpu")
            for k in cls._layout_fields[:-1]
        ]
        parts = (
            torch.cat([r.flatten() for r in rows])
            .to(device)
            .split([r.numel() for r in rows])
        )
        blocks = torch.as_tensor(
            rot["block_ind_for_rot"], dtype=torch.int32, device=device
        )
        return (*(t.view_as(r) for t, r in zip(parts, rows, strict=True)), blocks)
