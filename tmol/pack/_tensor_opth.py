"""Prepared fixed-chemistry OptH conformer, 1-pass static-IG, and batched annealing plans."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, fields, replace
import threading
from typing import Any

import numpy as np
import torch

from tmol.numeric import coord_dihedrals
from tmol.pack._prepared_opth import PreparedOptHTask
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._energy_tensor_plan import (
    ScoringTensorParameters,
    _bind_scorer,
    _export_scorer,
    _move_tensor_state,
)
from tmol.score._score_function import RotamerScoringModule, ScoreFunction
from tmol_core.pack.annealing import validate_anneal_trajectories
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.streaming import interaction_graph_chunk_size
from tmol_core.scoring.tensor_store import (
    pack_batch_static_ig_numpy,
    precompute_static_retained_ig,
)

_ROTAMER_IDX_FIELDS = tuple(
    "n_rots_for_pose rot_offset_for_pose n_rots_for_block rot_offset_for_block "
    "pose_for_rot block_type_ind_for_rot block_ind_for_rot coord_offset_for_rot "
    "group_for_block first_rot_block_type max_n_rots_per_pose pose_ind_for_atom".split()
)
_KIN_FIELDS = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")
_BATCH_STATIC_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
_BATCH_CACHE_LOCK = threading.Lock()
_RNG_TLS = threading.local()


def _local_generator(device: torch.device) -> torch.Generator:
    gens: dict[tuple[str, int], torch.Generator] = getattr(_RNG_TLS, "gens", None) or {}
    _RNG_TLS.gens = gens
    key = (device.type, -1 if device.index is None else int(device.index))
    gen = gens.get(key)
    if gen is None:
        gen = torch.Generator(device=device)
        gens[key] = gen
    return gen


def _phase_seed_tensor(device: torch.device, seeds: Sequence[int]) -> torch.Tensor:
    gen = _local_generator(device)
    n = len(seeds)
    if device.type == "cuda":
        if n == 1:
            gen.manual_seed(int(seeds[0]))
            out = torch.empty(3, dtype=torch.int64, device=device)
            out.random_(-(1 << 63), None, generator=gen)
            return out
        if len(set(seeds)) == 1:
            gen.manual_seed(int(seeds[0]))
            row = torch.empty(3, dtype=torch.int64, device=device)
            row.random_(-(1 << 63), None, generator=gen)
            return row.unsqueeze(0).expand(n, 3).contiguous()
        out = torch.empty((n, 3), dtype=torch.int64, device=device)
        for i, s in enumerate(seeds):
            gen.manual_seed(int(s))
            out[i].random_(-(1 << 63), None, generator=gen)
        return out
    gen.manual_seed(int(seeds[0]))
    out_cpu = torch.empty((), dtype=torch.int64, device="cpu")
    out_cpu.random_(-(1 << 63), None, generator=gen)
    return out_cpu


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

    def to(self, device: torch.device) -> _OptHConformerPlan:
        state = self.tensor_state()
        gen = state.pop("generations")
        return type(self)(**_move_tensor_state(state, device), generations=gen.cpu())

    @classmethod
    @torch.no_grad()
    def from_pose(
        cls, pose: PoseStack, prepared: PreparedOptHTask
    ) -> _OptHConformerPlan:
        from tmol.pack.rotamer._build_rotamers import (
            _build_ring_chi_phi_c_corrections,
            _chi4_and_kfo_device_tables,
            _construct_kinforest_for_conformers,
            _construct_scans_for_conformers,
            _measure_pose_dofs,
            _merge_conformer_samples,
            build_rotamers,
        )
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

        samples: list[Any] = [
            (
                None
                if s.samples_after_other_samplers
                else s.create_samples_for_poses(pose, task)
            )
            for s in samplers
        ]
        counts = sum(
            (s[0] for s in samples if s is not None),
            torch.zeros_like(task.cons_bt_block_type),
        )
        for i, s in enumerate(samplers):
            if s.samples_after_other_samplers:
                samples[i] = s.create_samples_for_poses(
                    pose, task, built_rotamer_counts=counts
                )
        _, _, considered, _, destinations = _merge_conformer_samples(samples)
        if not torch.equal(task.cons_bt_block_type[considered.long()], types):
            raise ValueError("OptH sample layout changed during preparation")

        n_atoms = pbt.n_atoms[types]
        offsets = rotamers.coord_offset_for_rot.long()
        n_total = rotamers.coords.shape[0]
        types_np, off_np = (
            types.cpu().numpy().astype(np.int32),
            offsets.cpu().numpy(),
        )
        forest = _construct_kinforest_for_conformers(
            pbt, types_np, n_total, n_atoms, off_np, pose.device
        )
        nodes, scans, generations = _construct_scans_for_conformers(
            pbt, types_np, n_atoms, off_np
        )
        original, _ = _measure_pose_dofs(pose)

        bt_clamped = pose.block_type_ind64.clamp_min(0)
        src_counts = (
            torch.where(pose.block_type_ind64 >= 0, pbt.n_atoms[bt_clamped], 0)
            .flatten()
            .long()
        )
        src_offsets = src_counts.cumsum(0) - src_counts
        owners = torch.repeat_interleave(n_atoms.long())
        atom = torch.arange(n_total, device=pose.device) - offsets[owners]
        src_blocks = (
            rotamers.pose_for_rot * pose.max_n_blocks
            + rotamers.block_ind_for_rot.long()
        )
        dof_source = src_offsets[src_blocks[owners]] + atom + 1

        chi4, kfidx = _chi4_and_kfo_device_tables(pbt, pose.device)
        ring = _build_ring_chi_phi_c_corrections(pbt)
        chi_t, chi_i, copied = [], [], []
        corr_t, corr_a, corr_v, chi_int = [], [], [], []
        for sample, idx in zip(samples, destinations, strict=True):
            vals = sample[2]
            if vals.get("copy_input_coordinates"):
                copied.append(idx)
            if "chi_for_rotamers" not in vals:
                continue
            defining = vals["chi_defining_atom_for_rotamer"]
            intended = vals["chi_for_rotamers"]
            bt, off, safe = (
                types[idx, None],
                offsets[idx, None],
                defining.clamp_min(0).long(),
            )
            target, sel, four = (
                kfidx[bt, safe] + off + 1,
                defining >= 0,
                chi4[bt, safe],
            )
            valid = (sel & (four >= 0).all(dim=-1)).flatten()
            chi_t.append(target[sel])
            chi_i.append((intended - ring[bt, safe])[sel])
            corr_t.append(torch.where(valid, target.flatten(), 0))
            corr_a.append(
                torch.where(four >= 0, four + off[..., None], 0).reshape(-1, 4)
            )
            corr_v.append(valid)
            chi_int.append(intended.flatten().double())

        def cat(
            rows: list[torch.Tensor], shape: tuple[int, ...], dt: torch.dtype
        ) -> torch.Tensor:
            return (
                torch.cat(rows)
                if rows
                else torch.empty(shape, dtype=dt, device=pose.device)
            )

        is_copied = torch.zeros(len(types), dtype=torch.bool, device=pose.device)
        is_copied[cat(copied, (0,), torch.int64)] = True
        copy_t = torch.arange(n_total, device=pose.device)[is_copied[owners]]
        co = owners[copy_t]
        copy_s = (
            rotamers.pose_for_rot[co] * pose.max_n_pose_atoms
            + pose.block_coord_offset64[
                rotamers.pose_for_rot[co], rotamers.block_ind_for_rot[co].long()
            ]
            + atom[copy_t]
        )
        return cls(
            tuple(getattr(original, k) for k in _KIN_FIELDS),
            torch.stack(tuple(getattr(forest, k) for k in _KIN_FIELDS), dim=1),
            torch.as_tensor(nodes, dtype=torch.int32, device=pose.device),
            torch.as_tensor(scans, dtype=torch.int32, device=pose.device),
            torch.as_tensor(generations, dtype=torch.int32, device="cpu"),
            dof_source,
            cat(chi_t, (0,), torch.int64),
            cat(chi_i, (0,), torch.float32),
            cat(corr_t, (0,), torch.int64),
            cat(corr_a, (0, 4), torch.int64),
            cat(corr_v, (0,), torch.bool),
            cat(chi_int, (0,), torch.float64),
            copy_t,
            copy_s,
            {k: getattr(rotamers, k) for k in _ROTAMER_IDX_FIELDS},
            tuple(pose.coords.shape),
        )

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
        cls, pose: PoseStack, score: ScoreFunction, parameters: ScoringTensorParameters
    ) -> _TensorOptHPlan:
        from tmol.database import ParameterDatabase
        from tmol.pack._pack_rotamers import _max_poses_per_packing_chunk

        if pose.n_poses > _max_poses_per_packing_chunk(pose):
            raise ValueError("Prepare each qualified OptH packing chunk separately")
        conformers = _OptHConformerPlan.from_pose(
            pose, PreparedOptHTask(pose, flip_NHQ=False)
        )
        rotamers = conformers.build(pose.coords)
        pbt = pose.packed_block_types
        scoring = _export_scorer(
            score.render_rotamer_scoring_module(
                pose, rotamers, _allow_mps_offload=False
            ),
            tuple(rotamers.coords.shape),
            parameters,
            share_block_types=(pbt.chem_db is ParameterDatabase.get_default().chemical),
        )
        counts = pbt.n_atoms[pose.block_type_ind64.clamp_min(0)]
        atom_grid = torch.arange(pbt.max_n_atoms, device=pose.device)[None, None, :]
        poses, blocks, atoms = torch.where(
            (pose.block_type_ind64 >= 0)[..., None] & (atom_grid < counts[..., None])
        )
        dest = (
            poses * pose.max_n_pose_atoms
            + pose.block_coord_offset64[poses, blocks]
            + atoms
        )
        return cls(
            conformers,
            scoring,
            pose.block_type_ind64.clone(),
            pbt.n_types,
            dest,
            poses,
            blocks,
            atoms,
        )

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

        def as_np(k: str) -> np.ndarray:
            v = rot_idx[k]
            assert isinstance(v, torch.Tensor)
            return v.detach().cpu().numpy()

        self._rot_np = {
            k: as_np(k)
            for k in (
                "n_rots_for_pose",
                "rot_offset_for_pose",
                "n_rots_for_block",
                "rot_offset_for_block",
                "pose_for_rot",
                "block_ind_for_rot",
            )
        }
        ret = precompute_static_retained_ig(
            self._rot_np["n_rots_for_block"],
            self._rot_np["rot_offset_for_block"],
            self._rot_np["rot_offset_for_pose"],
            self._rot_np["pose_for_rot"],
            self._rot_np["block_ind_for_rot"],
            plan.block_types.detach().cpu().numpy(),
        )
        self._ret_np = ret
        self._has_molten_blocks = bool(ret["has_molten"])
        self._max_n_rots = int(ret["max_n_rotamers_per_pose"])
        self._n_rots_total = int(self._rot_np["pose_for_rot"].shape[0])
        self._coord_offset_for_rot_long = rot_idx["coord_offset_for_rot"].long()  # type: ignore[union-attr]
        cshape = plan.conformers.coordinate_shape
        self._unpadded_destination = plan.destination.numel() == int(
            cshape[0] * cshape[1]
        )

        self._ig_prefix: tuple[torch.Tensor, ...] = ()
        self._static_ig_tail: tuple[torch.Tensor, ...] = ()
        self._anneal_prefix: tuple[torch.Tensor, ...] = ()
        if self._has_molten_blocks:

            def dev_i64(arr: np.ndarray) -> torch.Tensor:
                return torch.from_numpy(np.ascontiguousarray(arr, np.int64)).to(device)

            def dev_i32(arr: np.ndarray) -> torch.Tensor:
                return torch.from_numpy(np.ascontiguousarray(arr, np.int32)).to(device)

            self._ig_prefix = (
                rot_idx["n_rots_for_pose"].to(torch.int64).contiguous(),  # type: ignore[union-attr]
                rot_idx["rot_offset_for_pose"].to(torch.int64).contiguous(),  # type: ignore[union-attr]
                rot_idx["n_rots_for_block"].to(torch.int64).contiguous(),  # type: ignore[union-attr]
                rot_idx["rot_offset_for_block"].to(torch.int64).contiguous(),  # type: ignore[union-attr]
                rot_idx["pose_for_rot"].to(torch.int64).contiguous(),  # type: ignore[union-attr]
                torch.empty(0, dtype=torch.int64, device=device),
                rot_idx["block_ind_for_rot"].to(torch.int32).contiguous(),  # type: ignore[union-attr]
            )
            max_bc_cpu = torch.tensor([self._max_n_rots], dtype=torch.int64)
            n_mb_i64 = dev_i64(ret["block_pose_counts"])
            n_bc_i64 = dev_i64(ret["rotamer_pose_counts"])
            bc_off_p_i64 = dev_i64(ret["rotamer_pose_offsets"])
            n_bc_mb_i64 = dev_i64(ret["block_rotamer_counts"])
            bc_off_mb_i64 = dev_i64(ret["block_rotamer_offsets"])
            mb_rot_i64 = dev_i64(ret["block_for_rotamer"])
            fixed_i64 = dev_i64(ret["fixed"])
            n2o_i64 = dev_i64(ret["inverse_rotamers"])
            o2n_i64 = dev_i64(ret["old_to_new_rot"])
            keep_rot_i64 = dev_i64(ret["keep_rotamer"])
            keep_blk_i64 = dev_i64(ret["keep_block"])
            self._static_ig_tail = (
                max_bc_cpu,
                n_mb_i64,
                n_bc_i64,
                bc_off_p_i64,
                n_bc_mb_i64,
                bc_off_mb_i64,
                mb_rot_i64,
                fixed_i64,
                n2o_i64,
                o2n_i64,
                keep_rot_i64,
                keep_blk_i64,
            )
            self._anneal_prefix = (
                dev_i32(ret["block_pose_counts"]),
                dev_i32(ret["rotamer_pose_counts"]),
                dev_i32(ret["rotamer_pose_offsets"]),
                dev_i32(ret["block_rotamer_counts"]),
                dev_i32(ret["block_rotamer_offsets"]),
                dev_i32(ret["block_for_rotamer"]),
            )
            self._fixed = fixed_i64
            self._to_original = n2o_i64
            self._molten_pose_idx = dev_i64(ret["molten_pose_idx"])
            self._molten_block_idx = dev_i64(ret["molten_block_idx"])
            self._real_molten_pose_idx = dev_i64(ret["real_molten_pose_idx"])
            self._real_molten_slot_idx = dev_i64(ret["real_molten_slot_idx"])
            self._real_molten_offsets = dev_i64(ret["real_molten_offsets"])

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
        bc = (
            top_assignment[self._real_molten_pose_idx, self._real_molten_slot_idx]
            + self._real_molten_offsets
        )
        chosen = self._fixed.clone()
        chosen[self._molten_pose_idx, self._molten_block_idx] = self._to_original[bc]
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
        _fork_rng: bool = True,
    ) -> torch.Tensor:
        from tmol.pack.compiled._compiled import _bridge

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
        ig_out = _bridge.pack_build_ig(
            0,
            self.chunk_size,
            -1,
            [
                *self._ig_prefix,
                inds.contiguous(),
                vals.contiguous(),
                *self._static_ig_tail,
            ],
        )
        e1b, nb_row, nb_blk, nb_ch_off, ch_off, e2b = ig_out[10:16]
        phase_seeds = _phase_seed_tensor(self.device, (int(seed),))
        _, assignment = _bridge.pack_anneal(
            self._max_n_rots,
            self.chunk_size,
            n_traj,
            [
                *self._anneal_prefix,
                nb_row,
                nb_blk,
                nb_ch_off,
                ch_off,
                e1b,
                e2b,
                phase_seeds,
            ],
        )
        return self._scatter_chosen(rotamers.coords, assignment[:, 0, :])


def _batch_static_pack(
    opths: Sequence[_BoundTensorOptH], device: torch.device
) -> tuple[
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
    torch.Tensor,
    int,
    list[int],
]:
    cache_key = (
        device.type,
        -1 if device.index is None else int(device.index),
        *(id(o) for o in opths),
    )
    with _BATCH_CACHE_LOCK:
        hit = _BATCH_STATIC_CACHE.get(cache_key)
        if hit is not None:
            _BATCH_STATIC_CACHE.move_to_end(cache_key)
            return hit  # type: ignore[return-value]

    m = pack_batch_static_ig_numpy(
        [o._rot_np for o in opths], [o._ret_np for o in opths]
    )

    def up(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device)

    ig_prefix = (
        up(m["n_rots_pose"]),
        up(m["rot_off_pose"]),
        up(m["n_rots_blk"]),
        up(m["rot_off_blk"]),
        up(m["pose_for_rot"]),
        torch.empty(0, dtype=torch.int64, device=device),
        up(m["blk_for_rot"]),
    )
    static_tail = (
        torch.tensor([m["max_rots_pose"]], dtype=torch.int64),
        up(m["n_mb_pose"]),
        up(m["n_bc_pose"]),
        up(m["bc_off_pose"]),
        up(m["n_bc_mb"]),
        up(m["bc_off_mb"]),
        up(m["mb_for_rot"]),
        up(m["fixed"]),
        up(m["n2o"]),
        up(m["o2n"]),
        up(m["keep_rot"]),
        up(m["keep_blk"]),
    )
    anneal_prefix = (
        up(m["n_mb_pose"].astype(np.int32)),
        up(m["n_bc_pose"].astype(np.int32)),
        up(m["bc_off_pose"].astype(np.int32)),
        up(m["n_bc_mb"].astype(np.int32)),
        up(m["bc_off_mb"].astype(np.int32)),
        up(m["mb_for_rot"].astype(np.int32)),
    )
    packed = (
        ig_prefix,
        static_tail,
        anneal_prefix,
        up(m["ind_shifts"]),
        int(m["max_rots_pose"]),
        m["mb_widths"],
    )
    with _BATCH_CACHE_LOCK:
        _BATCH_STATIC_CACHE[cache_key] = packed
        while len(_BATCH_STATIC_CACHE) > 256:
            _BATCH_STATIC_CACHE.popitem(last=False)
    return packed


@torch.no_grad()
def _run_batch_opth_inplace(
    opths: Sequence[_BoundTensorOptH | None],
    coords_list: Sequence[torch.Tensor],
    hydrogens: Sequence[torch.Tensor],
    seeds: Sequence[int],
    n_anneal_trajectories: int,
    streams: Sequence[torch.cuda.Stream],
) -> None:
    """Execute OptH across a batch using 1-pass IG + 1 unified multi-pose anneal."""
    from tmol.pack.compiled._compiled import _bridge

    molten_idx = [
        i for i, o in enumerate(opths) if o is not None and o._has_molten_blocks
    ]
    if not molten_idx:
        return
    device = coords_list[molten_idx[0]].device
    if len(molten_idx) == 1 or device.type != "cuda":
        for idx in molten_idx:
            o = opths[idx]
            assert o is not None
            es = streams[idx % len(streams)] if streams else None
            with (
                torch.cuda.device(device) if es is not None else nullcontext(),
                torch.cuda.stream(es) if es is not None else nullcontext(),
            ):
                pk = o(
                    coords_list[idx],
                    seed=seeds[idx],
                    n_anneal_trajectories=n_anneal_trajectories,
                    _fork_rng=False,
                )
                coords_list[idx][0, hydrogens[idx]] = pk[0, hydrogens[idx]]
        return

    active_opths = [opths[i] for i in molten_idx]  # type: ignore[misc]
    rot_coords_list: list[torch.Tensor] = [None] * len(molten_idx)  # type: ignore[list-item]
    inds_list: list[torch.Tensor] = [None] * len(molten_idx)  # type: ignore[list-item]
    vals_list: list[torch.Tensor] = [None] * len(molten_idx)  # type: ignore[list-item]

    caller = torch.cuda.current_stream(device)
    for m, idx in enumerate(molten_idx):
        o = active_opths[m]
        assert o is not None
        es = streams[m % len(streams)] if streams else None
        with (
            torch.cuda.device(device) if es is not None else nullcontext(),
            torch.cuda.stream(es) if es is not None else nullcontext(),
        ):
            rot = o.plan.conformers.build(coords_list[idx])
            inds, vals = o.scorer.forward_sparse_entries(rot.coords)
            rot_coords_list[m] = rot.coords
            inds_list[m] = inds
            vals_list[m] = vals

    for s in streams:
        caller.wait_stream(s)
    for rc, ii, vv in zip(rot_coords_list, inds_list, vals_list, strict=True):
        rc.record_stream(caller)
        ii.record_stream(caller)
        vv.record_stream(caller)

    ig_prefix, static_tail, anneal_prefix, ind_shifts, max_rots_pose, mb_widths = (
        _batch_static_pack(active_opths, device)  # type: ignore[arg-type]
    )
    shifted_inds = [
        ii + ind_shifts[m] if m > 0 else ii for m, ii in enumerate(inds_list)
    ]
    all_inds = torch.cat(shifted_inds, dim=1).contiguous()
    all_vals = torch.cat(vals_list, dim=0).contiguous()
    chunk_size = active_opths[0].chunk_size  # type: ignore[union-attr]
    n_traj = validate_anneal_trajectories(n_anneal_trajectories)

    ig_out = _bridge.pack_build_ig(
        0,
        chunk_size,
        -1,
        [*ig_prefix, all_inds, all_vals, *static_tail],
    )
    e1b, nb_row, nb_blk, nb_ch_off, ch_off, e2b = ig_out[10:16]
    phase_seeds = _phase_seed_tensor(device, [seeds[i] for i in molten_idx])
    _, assignment = _bridge.pack_anneal(
        max_rots_pose,
        chunk_size,
        n_traj,
        [
            *anneal_prefix,
            nb_row,
            nb_blk,
            nb_ch_off,
            ch_off,
            e1b,
            e2b,
            phase_seeds,
        ],
    )

    for s in streams:
        s.wait_stream(caller)
    for m, idx in enumerate(molten_idx):
        o = active_opths[m]
        assert o is not None
        es = streams[m % len(streams)] if streams else None
        top_m = assignment[m : m + 1, 0, : mb_widths[m]]
        if es is not None:
            top_m.record_stream(es)
            rot_coords_list[m].record_stream(es)
        with (
            torch.cuda.device(device) if es is not None else nullcontext(),
            torch.cuda.stream(es) if es is not None else nullcontext(),
        ):
            pk = o._scatter_chosen(rot_coords_list[m], top_m)
            coords_list[idx][0, hydrogens[idx]] = pk[0, hydrogens[idx]]
