"""Offline fixed-topology completion, OptH and scoring for live predictions."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import torch

from tmol.io.details._tensor_leaf_atoms import _TensorLeafPlan
from tmol.pack._prepared_opth import PreparedOptHTask
from tmol.pack._tensor_opth import _BoundTensorOptH, _TensorOptHPlan
from tmol.pack.rotamer._tensor_opth_conformers import (
    _OptHConformerPlan,
    _move_tensor_state,
)
from tmol.pose._pose_stack import PoseStack
from tmol.score._score_function import ScoreFunction, WholePoseScoringModule
from tmol.score._tensor_scoring import (
    BoundTensorScorer,
    ScoringTensorParameters,
    TensorScoringPlan,
)
from tmol.utility import resolve_device
from tmol.utility._tensor_record import (
    _materialize_tensor_record,
    _read_tensor_record_host,
    read_tensor_record,
    write_tensor_record,
)

_SCHEMA = "tmol.energy-tensors.v1"


class EnergyTensorPlan:
    """A fixed-chemistry plan with no stored reference coordinates.

    Export after validating chemistry. Bind before generating coordinates, then
    complete and optimize hydrogens afresh for every prediction. Only the
    singleton, fixed-H, no-NHQ-flip protocol is supported. Unresolved context
    geometry raises during export instead of falling back to online chemistry.
    """

    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    @classmethod
    @torch.no_grad()
    def from_pose(
        cls,
        pose_stack: PoseStack,
        source_heavy_to_packed: torch.Tensor,
        scorer: WholePoseScoringModule,
        orientation_score: ScoreFunction,
        parameters: ScoringTensorParameters,
    ) -> EnergyTensorPlan:
        """Export an already prepared pose using its exact score functions."""
        leaf = _TensorLeafPlan.from_pose(pose_stack, source_heavy_to_packed)
        task = PreparedOptHTask(pose_stack, flip_NHQ=False)
        opth = (
            _TensorOptHPlan.from_pose(pose_stack, orientation_score, parameters)
            if task.enabled
            else None
        )
        from tmol.database import ParameterDatabase

        pbt = pose_stack.packed_block_types
        share_block_types = pbt.chem_db is ParameterDatabase.get_default().chemical
        block_h = pbt.atom_is_hydrogen[pose_stack.block_type_ind64.clamp_min(0)].bool()
        atom = torch.arange(pbt.max_n_atoms, device=pose_stack.device)
        real = (pose_stack.block_type_ind64 >= 0)[..., None] & (
            atom < pbt.n_atoms[pose_stack.block_type_ind64.clamp_min(0)][..., None]
        )
        packing = None
        if opth is not None:
            packing = {
                "conformers": opth.conformers.tensor_state(),
                "scoring": opth.scoring._state,
                "topology": {
                    f.name: getattr(opth, f.name)
                    for f in fields(opth)
                    if f.name not in ("conformers", "scoring")
                },
            }
        state = {
            "schema": _SCHEMA,
            "runtime_id": parameters.runtime_id,
            "scoring": TensorScoringPlan.from_scorer(
                scorer,
                coordinate_shape=tuple(pose_stack.coords.shape),
                parameters=parameters,
                share_block_types=share_block_types,
            )._state,
            "packing": packing,
            "leaf": {f.name: getattr(leaf, f.name) for f in fields(leaf)},
            "hydrogen": torch.where(block_h[real])[0],
        }
        return cls(_move_tensor_state(state, torch.device("cpu")))

    def to(self, device: torch.device | str) -> EnergyTensorPlan:
        """Return a copy with every plan tensor moved to ``device``."""
        target = torch.empty(0, device=device).device
        return type(self)(_move_tensor_state(self._state, target))

    def save(self, path: str | Path) -> dict[str, Any]:
        """Write a compact record and return its checksum/size specification.

        Keep the returned specification in the qualified dataset manifest.
        Records are runtime artifacts; they are not a portable chemistry format.
        """
        return write_tensor_record(Path(path), self._state)

    @classmethod
    def _load_host(
        cls,
        root: str | Path,
        spec: dict[str, Any],
        runtime_id: str,
        max_bytes: int = 256 * 2**20,
        *,
        pin_memory: bool = False,
    ) -> tuple[object, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor]:
        """Decode and validate one record on CPU (optionally into pinned memory)."""
        parsed = _read_tensor_record_host(
            Path(root), spec, max_bytes=max_bytes, pin_memory=pin_memory
        )
        tree = parsed[0]
        if (
            type(tree) is not dict
            or type(tree.get("dict")) is not dict
            or tree["dict"].get("schema") != _SCHEMA
            or tree["dict"].get("runtime_id") != runtime_id
        ):
            raise ValueError("Energy tensor schema or runtime differs")
        return parsed

    @classmethod
    def _from_host(
        cls,
        parsed: tuple[
            object, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor
        ],
        runtime_id: str,
        *,
        device: torch.device,
        non_blocking: bool = False,
    ) -> EnergyTensorPlan:
        """Stage a validated host record onto ``device`` in one copy."""
        state = _materialize_tensor_record(
            parsed, device=device, non_blocking=non_blocking
        )
        if state["schema"] != _SCHEMA or state["runtime_id"] != runtime_id:
            raise ValueError("Energy tensor schema or runtime differs")
        return cls(state)

    @classmethod
    def load(
        cls,
        root: str | Path,
        spec: dict[str, Any],
        runtime_id: str,
        max_bytes: int = 256 * 2**20,
        *,
        device: torch.device | None = None,
    ) -> EnergyTensorPlan:
        """Verify and stage one record with a single device transfer.

        Use the device of the shared parameter bundle to avoid per-tensor
        transfers during bind. The caller must authenticate the manifest and
        qualify its exact chemistry, native runtime and scoring protocol.
        """
        resolved = resolve_device(device)
        state = read_tensor_record(
            Path(root), spec, device=resolved, max_bytes=max_bytes
        )
        if state["schema"] != _SCHEMA or state["runtime_id"] != runtime_id:
            raise ValueError("Energy tensor schema or runtime differs")
        return cls(state)

    def bind(
        self,
        parameters: ScoringTensorParameters,
        max_cached_opth_entry_bytes: int = 32 * 2**20,
    ) -> BoundEnergyTensors:
        """Stage one topology and bind a float64 final scorer before forward."""
        state = self._state
        if state["schema"] != _SCHEMA or state["runtime_id"] != parameters.runtime_id:
            raise ValueError("Energy tensor schema or runtime differs")
        device = parameters.device
        leaf = _TensorLeafPlan(**_move_tensor_state(state["leaf"], device))
        scorer = TensorScoringPlan(state["scoring"]).bind(
            parameters, dtype=torch.float64
        )
        if not isinstance(scorer, BoundTensorScorer):
            raise ValueError("Whole-pose tensor scorer expected")
        packing = state["packing"]
        opth = None
        if packing is not None:
            plan = _TensorOptHPlan(
                _OptHConformerPlan(**packing["conformers"]).to(device),
                TensorScoringPlan(packing["scoring"]),
                **_move_tensor_state(packing["topology"], device),
            )
            opth = plan.bind(
                parameters, max_cached_entry_bytes=max_cached_opth_entry_bytes
            )
        return BoundEnergyTensors(leaf, opth, scorer, state["hydrogen"].to(device))


class BoundEnergyTensors:
    """Live-coordinate operations with separate scoring state for each head."""

    def __init__(
        self,
        leaf: _TensorLeafPlan,
        opth: _BoundTensorOptH | None,
        scorer: BoundTensorScorer,
        hydrogen: torch.Tensor,
    ) -> None:
        self._leaf = leaf
        self._opth = opth
        self.scorer = scorer
        self._hydrogen = hydrogen
        self.source_heavy_to_packed = leaf.source
        self.coordinate_shape = scorer._shape

    def fork(self) -> BoundEnergyTensors:
        """Share immutable plans while retaining independent final-score state."""
        return type(self)(self._leaf, self._opth, self.scorer.fork(), self._hydrogen)

    @torch.no_grad()
    def complete(self, heavy: torch.Tensor) -> torch.Tensor:
        """Place missing atoms from the current heavy coordinates."""
        return self._leaf(heavy)

    @torch.no_grad()
    def optimize_hydrogens(self, coords: torch.Tensor, *, seed: int) -> torch.Tensor:
        """Run the existing seeded OptH search, preserving every heavy atom."""
        from tmol.pack._simulated_annealing import DEFAULT_ANNEAL_TRAJECTORIES

        if (
            tuple(coords.shape) != self.coordinate_shape
            or coords.device != self.source_heavy_to_packed.device
            or coords.dtype != torch.float32
        ):
            raise ValueError("OptH coordinates differ from the prepared layout")
        if self._opth is None:
            if not bool(torch.isfinite(coords).all()):
                raise ValueError("OptH coordinates differ from the prepared layout")
            return coords.clone()
        packed = self._opth(
            coords, seed=seed, n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
        )
        result = coords.clone()
        result[0, self._hydrogen] = packed[0, self._hydrogen]
        if not bool(torch.isfinite(coords).all() & torch.isfinite(result).all()):
            raise ValueError("Nonfinite coordinates in tensor OptH")
        return result
