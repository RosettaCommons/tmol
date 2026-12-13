"""Prepared fixed-chemistry OptH with a coordinate-only execution boundary."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
from pathlib import Path
from typing import Any

import torch

from tmol.pack._prepared_opth import PreparedOptHTask
from tmol.pack.rotamer._tensor_opth_conformers import (
    _OptHConformerPlan,
    _move_tensor_state,
)
from tmol.pose._pose_stack import PoseStack
from tmol.score._score_function import RotamerScoringModule, ScoreFunction
from tmol.score._tensor_scoring import (
    ScoringTensorParameters,
    TensorScoringPlan,
    _tensor_key,
)


def _state_digest(value: Any) -> str:
    digest = hashlib.sha256()

    def add(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            digest.update(_tensor_key(item).encode())
        elif type(item) is dict:
            digest.update(b"dict")
            for key in sorted(item):
                add(key)
                add(item[key])
        elif type(item) in (list, tuple):
            digest.update(f"{type(item).__name__}:{len(item)}:".encode())
            for element in item:
                add(element)
        elif type(item) in (int, float, bool, str, type(None)):
            data = repr(item).encode()
            digest.update(f"{type(item).__name__}:{len(data)}:".encode())
            digest.update(data)
        else:
            raise ValueError("OptH artifacts may contain only tensors and primitives")

    add(value)
    return digest.hexdigest()


@dataclass(frozen=True)
class _PackingTypes:
    n_types: int


@dataclass(frozen=True)
class _PackingTopology:
    packed_block_types: _PackingTypes
    block_type_ind64: torch.Tensor
    device: torch.device


@dataclass(frozen=True)
class _PackingProtocol:
    bump_check: bool = False


@dataclass(frozen=True)
class _TensorOptHPlan:
    conformers: _OptHConformerPlan
    scoring: TensorScoringPlan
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
        task = PreparedOptHTask(pose, flip_NHQ=False)
        conformers = _OptHConformerPlan.from_pose(pose, task)
        rotamers = conformers.build(pose.coords)
        share_block_types = (
            pose.packed_block_types.chem_db is ParameterDatabase.get_default().chemical
        )
        scoring = TensorScoringPlan.from_scorer(
            score.render_rotamer_scoring_module(pose, rotamers),
            coordinate_shape=tuple(rotamers.coords.shape),
            parameters=parameters,
            share_block_types=share_block_types,
        )
        pbt = pose.packed_block_types
        atom = torch.arange(pbt.max_n_atoms, device=pose.device)[None, None, :]
        counts = pbt.n_atoms[pose.block_type_ind64.clamp_min(0)]
        real = (pose.block_type_ind64 >= 0)[..., None] & (atom < counts[..., None])
        poses, blocks, atoms = torch.where(real)
        destination = (
            poses * pose.max_n_pose_atoms
            + pose.block_coord_offset64[poses, blocks]
            + atoms
        )
        return cls(
            conformers,
            scoring,
            pose.block_type_ind64.clone(),
            pbt.n_types,
            destination,
            poses,
            blocks,
            atoms,
        )

    def to(self, device: torch.device) -> _TensorOptHPlan:
        moved = {
            field.name: getattr(self, field.name).to(device)
            for field in fields(self)
            if isinstance(getattr(self, field.name), torch.Tensor)
        }
        return replace(self, conformers=self.conformers.to(device), **moved)

    def save(self, path: str | Path) -> None:
        state = {
            "schema": "tmol.tensor-opth.v1",
            "runtime_id": self.scoring._state["runtime_id"],
            "conformers": self.conformers.to(torch.device("cpu")).tensor_state(),
            "scoring": self.scoring._state,
            "topology": {
                field.name: _move_tensor_state(
                    getattr(self, field.name), torch.device("cpu")
                )
                for field in fields(self)
                if field.name not in ("conformers", "scoring")
            },
        }
        torch.save({"state": state, "sha256": _state_digest(state)}, path)

    @classmethod
    def load(cls, path: str | Path, *, runtime_id: str) -> _TensorOptHPlan:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state = payload["state"]
        if (
            state["schema"] != "tmol.tensor-opth.v1"
            or state["runtime_id"] != runtime_id
        ):
            raise ValueError("OptH tensor schema or runtime differs")
        if _state_digest(state) != payload["sha256"]:
            raise ValueError("Corrupt OptH tensor artifact")
        return cls(
            _OptHConformerPlan(**state["conformers"]),
            TensorScoringPlan(state["scoring"]),
            **state["topology"],
        )

    def bind(
        self, parameters: ScoringTensorParameters, *, max_cached_entry_bytes: int = 0
    ) -> _BoundTensorOptH:
        if parameters.device != self.block_types.device:
            raise ValueError("Stage the OptH plan on the parameter bundle's device")
        scorer = self.scoring.bind(parameters, dtype=torch.float32)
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
        self.topology = _PackingTopology(
            _PackingTypes(plan.n_types), plan.block_types, device
        )
        rot_idx = plan.conformers.rotamer_indices
        n_rots_for_block = rot_idx["n_rots_for_block"]
        assert isinstance(n_rots_for_block, torch.Tensor)
        self._has_molten_blocks = bool((n_rots_for_block > 1).any())
        self._static_base = None
        if self._has_molten_blocks and device.type == "cuda":
            chunk_size = _interaction_graph_chunk_size(device)
            graph_inputs = (
                plan.n_types,
                rot_idx["n_rots_for_pose"],
                rot_idx["rot_offset_for_pose"],
                n_rots_for_block,
                rot_idx["rot_offset_for_block"],
                rot_idx["pose_for_rot"],
                rot_idx["block_type_ind_for_rot"],
                rot_idx["block_ind_for_rot"],
            )
            static_base = _prepare_static_interaction_graph_base(
                chunk_size, graph_inputs, device
            )
            self._static_base = static_base
            fixed = static_base.base_prefix[7]
            is_molten_block = (fixed == -1) & (plan.block_types != -1)
            self._molten_pose_idx, self._molten_block_idx = torch.where(is_molten_block)
            max_n_molten = static_base.base_prefix[4].shape[1]
            is_real_molten = torch.arange(
                max_n_molten, dtype=torch.int64, device=device
            )[None, :] < static_base.base_prefix[1].view(-1, 1)
            self._real_molten_pose_idx, self._real_molten_slot_idx = torch.where(
                is_real_molten
            )
            self._real_molten_offsets = static_base.base_prefix[5][
                self._real_molten_pose_idx, self._real_molten_slot_idx
            ]
        self._coord_offset_for_rot_long = rot_idx[
            "coord_offset_for_rot"
        ].long()  # type: ignore[union-attr]
        self._unpadded_destination = plan.destination.numel() == int(
            plan.conformers.coordinate_shape[0] * plan.conformers.coordinate_shape[1]
        )

    @torch.no_grad()
    def _run_seeded(
        self,
        coords: torch.Tensor,
        *,
        seed: int,
        n_anneal_trajectories: int,
    ) -> torch.Tensor:
        from tmol.pack._impose_rotamers import _chosen_rotamer_for_block
        from tmol.pack._pack_rotamers import _anneal_on, _calculate_packer_energies

        cuda = coords.device.type == "cuda"
        torch.random.default_generator.manual_seed(seed)
        if cuda:
            with torch.cuda.device(coords.device):
                torch.cuda.manual_seed(seed)
        rotamers = self.plan.conformers.build(coords)
        (
            tables,
            fixed,
            molten_count,
            offsets,
            to_original,
            collapse,
            _background,
            _time2,
            _time3,
        ) = _calculate_packer_energies(
            self.topology,
            None,
            rotamers,
            _PackingProtocol(),
            rotamer_scoring_module=self.scorer,
            max_cached_entry_bytes=self.max_cached_entry_bytes,
            _static_base=self._static_base,
        )
        if collapse is not None:
            raise ValueError("Tensor OptH unexpectedly produced correlated groups")
        _, assignment = _anneal_on(
            tables, coords.device, coords.device, n_anneal_trajectories
        )
        if self._static_base is not None:
            top = assignment[:, 0, :]
            bc_global = (
                top[self._real_molten_pose_idx, self._real_molten_slot_idx]
                + self._real_molten_offsets
            )
            chosen = fixed.clone()
            chosen[self._molten_pose_idx, self._molten_block_idx] = to_original[
                bc_global
            ]
        else:
            chosen = _chosen_rotamer_for_block(
                self.topology,
                fixed,
                molten_count,
                offsets,
                to_original,
                assignment[:, 0, :],
            )
        plan = self.plan
        source = (
            self._coord_offset_for_rot_long[
                chosen[plan.pose_for_atom, plan.block_for_atom]
            ]
            + plan.atom_in_block
        )
        alloc = torch.empty if self._unpadded_destination else torch.zeros
        result = alloc(coords.shape, dtype=torch.float32, device=coords.device)
        result.reshape(-1, 3)[plan.destination] = rotamers.coords[source]
        return result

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
                coords,
                seed=seed,
                n_anneal_trajectories=n_anneal_trajectories,
            )
        cuda = coords.device.type == "cuda"
        with torch.random.fork_rng(devices=[coords.device] if cuda else []):
            return self._run_seeded(
                coords,
                seed=seed,
                n_anneal_trajectories=n_anneal_trajectories,
            )
