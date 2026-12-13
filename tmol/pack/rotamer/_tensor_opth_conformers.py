"""Static tensor indices for fixed-chemistry, proton-only OptH conformers."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy
import torch

from tmol.numeric import coord_dihedrals
from tmol.pack._prepared_opth import PreparedOptHTask
from tmol.pack.rotamer._rotamer_set import RotamerSet
from tmol.pose._pose_stack import PoseStack


@dataclass(frozen=True)
class _OptHConformerPlan:
    """Immutable topology tensors; no coordinates or chemical objects survive."""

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
        object.__setattr__(self, "_original_ids_long", self.original_forest[0].long())
        object.__setattr__(
            self, "_conformer_ids_long", self.conformer_forest[1:, 0].long()
        )

    def tensor_state(self) -> dict[str, Any]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def to(self, device: torch.device) -> _OptHConformerPlan:
        state = self.tensor_state()
        # The native scan dispatcher reads generation boundaries on the host.
        generations = state.pop("generations")
        state = _move_tensor_state(state, device)
        state["generations"] = generations.cpu()
        return type(self)(**state)

    @classmethod
    @torch.no_grad()
    def from_pose(
        cls, pose: PoseStack, prepared: PreparedOptHTask
    ) -> _OptHConformerPlan:
        """Compile the existing sample order and kinematic maps offline."""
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
        if task.bump_check:
            raise ValueError("Tensor OptH requires the qualified no-bump-check task")
        samplers = tuple(task.conformer_samplers)
        if any(
            type(s) not in (OptHSampler, IncludeCurrentSampler, FallbackSampler)
            for s in samplers
        ):
            raise ValueError("Unsupported tensor OptH conformer sampler")
        _, rotamers = build_rotamers(
            pose, task, pose.packed_block_types.chem_db, _annotation_plan=prepared
        )
        if rotamers.correlated_groups:
            raise ValueError("Tensor OptH requires independently sampled proton groups")
        pbt = pose.packed_block_types
        types = rotamers.block_type_ind_for_rot
        if not torch.equal(
            types,
            pose.block_type_ind64[
                rotamers.pose_for_rot, rotamers.block_ind_for_rot.long()
            ],
        ):
            raise ValueError("Tensor OptH cannot change residue types")
        samples: list[Any] = [None] * len(samplers)
        for i, sampler in enumerate(samplers):
            if not sampler.samples_after_other_samplers:
                samples[i] = sampler.create_samples_for_poses(pose, task)
        counts = sum(
            (s[0] for s in samples if s is not None),
            torch.zeros_like(task.cons_bt_block_type),
        )
        for i, sampler in enumerate(samplers):
            if sampler.samples_after_other_samplers:
                samples[i] = sampler.create_samples_for_poses(
                    pose, task, built_rotamer_counts=counts
                )
        _, _, considered, _, destinations = _merge_conformer_samples(samples)
        if not torch.equal(task.cons_bt_block_type[considered.long()], types):
            raise ValueError("OptH sample layout changed during preparation")

        n_atoms = pbt.n_atoms[types]
        offsets = rotamers.coord_offset_for_rot.long()
        n_total = rotamers.coords.shape[0]
        types_numpy = types.cpu().numpy().astype(numpy.int32)
        forest = _construct_kinforest_for_conformers(
            pbt,
            types_numpy,
            n_total,
            n_atoms,
            offsets.cpu().numpy(),
            pose.device,
        )
        nodes, scans, generations = _construct_scans_for_conformers(
            pbt, types_numpy, n_atoms, offsets.cpu().numpy()
        )
        original, _ = _measure_pose_dofs(pose)
        kin_fields = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")
        original_forest = tuple(getattr(original, name) for name in kin_fields)
        conformer_forest = torch.stack(
            tuple(getattr(forest, name) for name in kin_fields), dim=1
        )

        # Every allowed conformer has the input block type. Copy each original
        # residue's measured DOFs, then apply exactly the existing proton chis.
        source_counts = pbt.n_atoms[pose.block_type_ind64.clamp_min(0)]
        source_counts = (
            torch.where(pose.block_type_ind64 >= 0, source_counts, 0).flatten().long()
        )
        source_offsets = source_counts.cumsum(0) - source_counts
        source_blocks = (
            rotamers.pose_for_rot * pose.max_n_blocks
            + rotamers.block_ind_for_rot.long()
        )
        owners = torch.repeat_interleave(n_atoms.long())
        atom = torch.arange(n_total, device=pose.device) - offsets[owners]
        dof_source = source_offsets[source_blocks[owners]] + atom + 1

        chi4, kfidx = _chi4_and_kfo_device_tables(pbt, pose.device)
        ring = _build_ring_chi_phi_c_corrections(pbt)
        chi_target, chi_initial, correction_target = [], [], []
        correction_atoms, correction_valid, chi_intended = [], [], []
        copied_rows = []
        for sample, indices in zip(samples, destinations):
            values = sample[2]
            if "copy_input_coordinates" in values and values["copy_input_coordinates"]:
                copied_rows.append(indices)
            if "chi_for_rotamers" not in values:
                continue
            defining = values["chi_defining_atom_for_rotamer"]
            intended = values["chi_for_rotamers"]
            bt, offset = types[indices, None], offsets[indices, None]
            safe = defining.clamp_min(0).long()
            target = kfidx[bt, safe] + offset + 1
            selected = defining >= 0
            chi_target.append(target[selected])
            chi_initial.append((intended - ring[bt, safe])[selected])
            four = chi4[bt, safe]
            valid = ((defining >= 0) & (four >= 0).all(dim=-1)).flatten()
            correction_target.append(torch.where(valid, target.flatten(), 0))
            correction_atoms.append(
                torch.where(four >= 0, four + offset[..., None], 0).reshape(-1, 4)
            )
            correction_valid.append(valid)
            chi_intended.append(intended.flatten().double())

        def concatenate(
            rows: list[torch.Tensor], shape: tuple, dtype: torch.dtype
        ) -> torch.Tensor:
            return (
                torch.cat(rows)
                if rows
                else torch.empty(shape, dtype=dtype, device=pose.device)
            )

        copied = concatenate(copied_rows, (0,), torch.int64)
        is_copied = torch.zeros(len(types), dtype=torch.bool, device=pose.device)
        is_copied[copied] = True
        copy_target = torch.arange(n_total, device=pose.device)[is_copied[owners]]
        copied_owners = owners[copy_target]
        copy_source = (
            rotamers.pose_for_rot[copied_owners] * pose.max_n_pose_atoms
            + pose.block_coord_offset64[
                rotamers.pose_for_rot[copied_owners],
                rotamers.block_ind_for_rot[copied_owners].long(),
            ]
            + atom[copy_target]
        )
        index_fields = (
            "n_rots_for_pose",
            "rot_offset_for_pose",
            "n_rots_for_block",
            "rot_offset_for_block",
            "pose_for_rot",
            "block_type_ind_for_rot",
            "block_ind_for_rot",
            "coord_offset_for_rot",
            "group_for_block",
            "first_rot_block_type",
            "max_n_rots_per_pose",
            "pose_ind_for_atom",
        )
        return cls(
            original_forest,
            conformer_forest,
            torch.as_tensor(nodes, dtype=torch.int32, device=pose.device),
            torch.as_tensor(scans, dtype=torch.int32, device=pose.device),
            torch.as_tensor(generations, dtype=torch.int32, device="cpu"),
            dof_source,
            concatenate(chi_target, (0,), torch.int64),
            concatenate(chi_initial, (0,), torch.float32),
            concatenate(correction_target, (0,), torch.int64),
            concatenate(correction_atoms, (0, 4), torch.int64),
            concatenate(correction_valid, (0,), torch.bool),
            concatenate(chi_intended, (0,), torch.float64),
            copy_target,
            copy_source,
            {name: getattr(rotamers, name) for name in index_fields},
            tuple(pose.coords.shape),
        )

    @torch.no_grad()
    def build(self, coords: torch.Tensor) -> RotamerSet:
        """Build fresh conformers with native inverse/forward kinematics."""
        from tmol.kinematics.compiled._compiled_ops import (
            _forward_only_op,
            _inverse_kin,
        )

        if (
            tuple(coords.shape) != self.coordinate_shape
            or coords.dtype != torch.float32
        ):
            raise ValueError(
                "Tensor OptH requires its prepared float32 coordinate layout"
            )
        if coords.device != self.conformer_forest.device:
            raise ValueError("Tensor OptH coordinate and plan devices differ")
        _, doftype, parent, x, y, z = self.original_forest
        flat_coords = coords.reshape(-1, 3)
        original = flat_coords[self._original_ids_long]  # type: ignore[attr-defined]
        original[0] = 0
        measured = _inverse_kin(original, parent, x, y, z, doftype)
        dofs = torch.empty(
            (len(self.dof_source) + 1, 9), dtype=torch.float32, device=coords.device
        )
        dofs[0].zero_()
        dofs[1:] = measured[self.dof_source]
        dofs[self.chi_target, 3] = self.chi_initial

        def fold() -> torch.Tensor:
            folded = _forward_only_op(
                dofs, self.nodes, self.scans, self.generations, self.conformer_forest
            )
            out = torch.zeros(
                (len(self.dof_source), 3), dtype=torch.float32, device=coords.device
            )
            out[self._conformer_ids_long] = folded[1:]  # type: ignore[attr-defined]
            return out

        result = fold()
        if self.correction_atoms.numel() > 0:
            xyz = result[self.correction_atoms].double()
            measured_chi = coord_dihedrals(xyz[:, 0], xyz[:, 1], xyz[:, 2], xyz[:, 3])
            delta = (self.chi_intended - measured_chi + numpy.pi) % (
                2 * numpy.pi
            ) - numpy.pi
            dofs[:, 3].index_add_(
                0,
                self.correction_target,
                torch.where(self.correction_valid, delta, 0).float(),
            )
            result = fold()
        if self.copy_target.numel() > 0:
            result[self.copy_target] = flat_coords[self.copy_source]
        return RotamerSet(coords=result, **self.rotamer_indices)


def _move_tensor_state(value: Any, device: torch.device) -> Any:
    """Move only the tensor/primitive schema, rejecting chemical objects."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if type(value) in (tuple, list):
        return type(value)(_move_tensor_state(item, device) for item in value)
    if type(value) is dict:
        return {key: _move_tensor_state(item, device) for key, item in value.items()}
    if type(value) in (int, float, bool, str, type(None)):
        return value
    raise ValueError(f"Unexpected OptH tensor state: {type(value).__name__}")
