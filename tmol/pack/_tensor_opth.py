"""Prepared fixed-chemistry OptH conformer and packing plans."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from types import SimpleNamespace
from typing import Any

import numpy
import torch

from tmol.numeric import coord_dihedrals
from tmol.pack._prepared_opth import PreparedOptHTask
from tmol.pack.rotamer._rotamer_set import RotamerSet
from tmol.pose._pose_stack import PoseStack
from tmol.score._energy_tensor_plan import (
    ScoringTensorParameters,
    _bind_scorer,
    _export_scorer,
    _move_tensor_state,
)
from tmol.score._score_function import RotamerScoringModule, ScoreFunction

_ROTAMER_IDX_FIELDS = tuple(
    "n_rots_for_pose rot_offset_for_pose n_rots_for_block rot_offset_for_block "
    "pose_for_rot block_type_ind_for_rot block_ind_for_rot coord_offset_for_rot "
    "group_for_block first_rot_block_type max_n_rots_per_pose pose_ind_for_atom".split()
)
_KIN_FIELDS = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")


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
        from tmol.pack.rotamer._fallback_sampler import FallbackSampler
        from tmol.pack.rotamer._include_current_sampler import IncludeCurrentSampler
        from tmol.pack.rotamer._opth_sampler import OptHSampler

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
            types.cpu().numpy().astype(numpy.int32),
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
            target, sel, four = kfidx[bt, safe] + off + 1, defining >= 0, chi4[bt, safe]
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
            rows: list[torch.Tensor], shape: tuple, dt: torch.dtype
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
                self._corr_intended - measured + numpy.pi  # type: ignore[attr-defined]
            ) % (2 * numpy.pi) - numpy.pi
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
            score.render_rotamer_scoring_module(pose, rotamers),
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
        from tmol.pack._pack_rotamers import (
            _interaction_graph_chunk_size,
            _prepare_static_interaction_graph_base,
        )

        if type(max_cached_entry_bytes) is not int or max_cached_entry_bytes < 0:
            raise ValueError(
                "The sparse entry cache budget must be a nonnegative integer"
            )
        self.plan = plan
        self.scorer = scorer
        self.max_cached_entry_bytes = max_cached_entry_bytes
        device = plan.block_types.device
        self.topology = SimpleNamespace(
            packed_block_types=SimpleNamespace(n_types=plan.n_types),
            block_type_ind64=plan.block_types,
            device=device,
        )
        self._protocol = SimpleNamespace(bump_check=False)
        rot_idx = plan.conformers.rotamer_indices
        n_rots = rot_idx["n_rots_for_block"]
        assert isinstance(n_rots, torch.Tensor)
        self._has_molten_blocks = bool((n_rots > 1).any())
        self._static_base = None
        if self._has_molten_blocks and device.type == "cuda":
            sb = _prepare_static_interaction_graph_base(
                _interaction_graph_chunk_size(device),
                (plan.n_types, *(rot_idx[k] for k in _ROTAMER_IDX_FIELDS[:7])),
                device,
            )
            self._static_base = sb
            self._molten_pose_idx, self._molten_block_idx = torch.where(
                (sb.base_prefix[7] == -1) & (plan.block_types != -1)
            )
            slots = torch.arange(
                sb.base_prefix[4].shape[1], dtype=torch.int64, device=device
            )[None, :]
            self._real_molten_pose_idx, self._real_molten_slot_idx = torch.where(
                slots < sb.base_prefix[1].view(-1, 1)
            )
            self._real_molten_offsets = sb.base_prefix[5][
                self._real_molten_pose_idx, self._real_molten_slot_idx
            ]
        self._coord_offset_for_rot_long = rot_idx["coord_offset_for_rot"].long()  # type: ignore[union-attr]
        cshape = plan.conformers.coordinate_shape
        self._unpadded_destination = plan.destination.numel() == int(
            cshape[0] * cshape[1]
        )

    @property
    def _owned_static_gpu_bytes(self) -> int:
        if self.plan.block_types.device.type != "cuda":
            return 0
        sb = self._static_base
        extra = (
            sum(t.nbytes for t in sb.base_prefix) + sb.orig_block_to_molten.nbytes
            if sb is not None
            else 0
        )
        return self._coord_offset_for_rot_long.nbytes + extra

    @torch.no_grad()
    def _run_seeded(
        self, coords: torch.Tensor, *, seed: int, n_anneal_trajectories: int
    ) -> torch.Tensor:
        from tmol.pack._impose_rotamers import _chosen_rotamer_for_block
        from tmol.pack._pack_rotamers import _anneal_on, _calculate_packer_energies

        torch.random.default_generator.manual_seed(seed)
        if coords.device.type == "cuda":
            with torch.cuda.device(coords.device):
                torch.cuda.manual_seed(seed)
        rotamers = self.plan.conformers.build(coords)
        tables, fixed, molten_count, offsets, to_original, collapse, *_ = (
            _calculate_packer_energies(
                self.topology,
                None,
                rotamers,
                self._protocol,
                rotamer_scoring_module=self.scorer,
                max_cached_entry_bytes=self.max_cached_entry_bytes,
                _static_base=self._static_base,
            )
        )
        if collapse is not None:
            raise ValueError("Tensor OptH unexpectedly produced correlated groups")
        _, assignment = _anneal_on(
            tables, coords.device, coords.device, n_anneal_trajectories
        )
        if self._static_base is not None:
            bc = (
                assignment[:, 0, :][
                    self._real_molten_pose_idx, self._real_molten_slot_idx
                ]
                + self._real_molten_offsets
            )
            chosen = fixed.clone()
            chosen[self._molten_pose_idx, self._molten_block_idx] = to_original[bc]
        else:
            chosen = _chosen_rotamer_for_block(
                self.topology,
                fixed,
                molten_count,
                offsets,
                to_original,
                assignment[:, 0, :],
            )
        p = self.plan
        src = (
            self._coord_offset_for_rot_long[chosen[p.pose_for_atom, p.block_for_atom]]
            + p.atom_in_block
        )
        alloc = torch.empty if self._unpadded_destination else torch.zeros
        res = alloc(coords.shape, dtype=torch.float32, device=coords.device)
        res.reshape(-1, 3)[p.destination] = rotamers.coords[src]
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
        if not self._has_molten_blocks:
            if (
                tuple(coords.shape) != self.plan.conformers.coordinate_shape
                or coords.dtype != torch.float32
                or coords.device != self.plan.block_types.device
            ):
                raise ValueError(
                    "Tensor OptH requires its prepared float32 coordinate layout"
                )
            return coords.clone()
        if not _fork_rng:
            return self._run_seeded(
                coords, seed=seed, n_anneal_trajectories=n_anneal_trajectories
            )
        with torch.random.fork_rng(
            devices=[coords.device] if coords.device.type == "cuda" else []
        ):
            return self._run_seeded(
                coords, seed=seed, n_anneal_trajectories=n_anneal_trajectories
            )
