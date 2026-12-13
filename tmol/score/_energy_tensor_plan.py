"""Offline fixed-topology completion, OptH and scoring for live predictions."""

from __future__ import annotations

from dataclasses import fields
from functools import cache
import hashlib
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
_OPTH_CONSTANT_TERMS = (
    "disulfide",
    "omega",
    "rama",
    "ref",
    "na_torsion",
    "na_torsion_well",
)


@cache
def tensor_runtime_id() -> str:
    """Return a deterministic SHA-256 digest of the active TMol scoring runtime.

    Covers TMol Python sources (excluding tests/extern), packaged default
    parameter-database files, and the loaded native C++/CUDA extension binary.
    Pass this identifier to :class:`ScoringTensorParameters` and
    :class:`EnergyTensorPlan` so stale artifacts from an older build are
    rejected automatically at load time.
    """
    pkg_root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(b"tmol.tensor-runtime.v1\0")
    for py_path in sorted(pkg_root.rglob("*.py")):
        rel = py_path.relative_to(pkg_root)
        if rel.parts[0] in {"tests", "extern"}:
            continue
        digest.update(rel.as_posix().encode())
        digest.update(b"\0")
        digest.update(py_path.read_bytes())
        digest.update(b"\0")
    db_root = pkg_root / "database" / "default"
    if db_root.is_dir():
        for db_file in sorted(p for p in db_root.rglob("*") if p.is_file()):
            rel = db_file.relative_to(pkg_root)
            digest.update(rel.as_posix().encode())
            digest.update(b"\0")
            digest.update(db_file.read_bytes())
            digest.update(b"\0")
    try:
        from tmol import _cpp_lib

        native = getattr(_cpp_lib, "_C", None)
        native_file = getattr(native, "__file__", None)
        if native_file and Path(native_file).is_file():
            digest.update(b"native\0")
            digest.update(Path(native_file).read_bytes())
    except Exception:
        pass
    return digest.hexdigest()


def _default_physical_heavy_indices(pose_stack: PoseStack) -> torch.Tensor:
    """Return packed indices of all real non-hydrogen, non-virtual atoms in pose 0."""
    if pose_stack.coords.shape[0] != 1:
        raise ValueError(
            "EnergyTensorPlan requires a singleton PoseStack (n_poses == 1)"
        )
    pbt = pose_stack.packed_block_types
    types = pose_stack.block_type_ind64
    atom = torch.arange(pbt.max_n_atoms, device=pose_stack.device)
    real = (types >= 0)[..., None] & (atom < pbt.n_atoms[types.clamp_min(0)][..., None])
    block_h = pbt.atom_is_hydrogen[types.clamp_min(0)].bool() & real
    block_virtual = torch.zeros_like(real)
    for block_idx, type_idx in enumerate(types[0].tolist()):
        if type_idx < 0:
            continue
        bt = pbt.active_block_types[type_idx]
        for vname in bt.properties.virtual:
            block_virtual[0, block_idx, bt.atom_to_idx[vname]] = True
    keep_real = ~(block_h | block_virtual)[real]
    packed_real = torch.where(pose_stack.real_atoms[0])[0]
    return packed_real[keep_real]


def _default_opth_score_function(
    pose_stack: PoseStack, base_score: ScoreFunction | None = None
) -> ScoreFunction:
    """Build an OptH orientation ScoreFunction matching ``pose_stack``'s database."""
    from tmol.database import ParameterDatabase
    from tmol.score import beta2016_score_function
    from tmol.score._score_types import ScoreType

    param_db = (
        base_score._param_db
        if base_score is not None
        else ParameterDatabase.get_default()
    )
    sfxn = beta2016_score_function(param_db, device=pose_stack.device)
    for name in _OPTH_CONSTANT_TERMS:
        if hasattr(ScoreType, name):
            sfxn.set_weight(getattr(ScoreType, name), 0.0)
    return sfxn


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
        source_heavy_to_packed: torch.Tensor | None = None,
        scorer: WholePoseScoringModule | None = None,
        orientation_score: ScoreFunction | None = None,
        parameters: ScoringTensorParameters | None = None,
    ) -> EnergyTensorPlan:
        """Export an already prepared pose into a compact, version-bound tensor plan.

        For general usage, only ``pose_stack`` and ``parameters`` are required:
        ``source_heavy_to_packed`` defaults to all physical heavy atoms in
        packed order, ``scorer`` defaults to ``beta2016_score_function`` rendered
        on ``pose_stack``, and ``orientation_score`` defaults to ``beta2016``
        with heavy-atom-only OptH-constant terms zeroed.
        """
        if parameters is None:
            raise ValueError(
                "EnergyTensorPlan.from_pose requires a ScoringTensorParameters bundle"
            )
        if source_heavy_to_packed is None:
            source_heavy_to_packed = _default_physical_heavy_indices(pose_stack)
        base_sfxn: ScoreFunction | None = None
        if scorer is None:
            from tmol.score import beta2016_score_function

            base_sfxn = (
                beta2016_score_function(
                    orientation_score._param_db, device=pose_stack.device
                )
                if orientation_score is not None
                else beta2016_score_function(device=pose_stack.device)
            )
            scorer = base_sfxn.render_whole_pose_scoring_module(pose_stack)
        if orientation_score is None:
            orientation_score = _default_opth_score_function(pose_stack, base_sfxn)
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
    def load_host(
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

    _load_host = load_host

    @classmethod
    def from_host(
        cls,
        parsed: tuple[
            object, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor
        ],
        runtime_id: str,
        *,
        non_blocking: bool = False,
        device: torch.device | None = None,
    ) -> EnergyTensorPlan:
        """Stage a validated host record onto ``device`` in one copy."""
        resolved = resolve_device(device)
        state = _materialize_tensor_record(
            parsed, device=resolved, non_blocking=non_blocking
        )
        if state["schema"] != _SCHEMA or state["runtime_id"] != runtime_id:
            raise ValueError("Energy tensor schema or runtime differs")
        return cls(state)

    _from_host = from_host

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

    def score(
        self,
        heavy_coords: torch.Tensor,
        seed: int = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        """Complete atoms, run detached seeded OptH, and return differentiable score.

        Args:
            heavy_coords: Live heavy-atom coordinates of shape ``[n_heavy, 3]``
                or ``[1, n_heavy, 3]`` on the bound device. Gradients flow back
                to ``heavy_coords`` with hydrogen placements treated as fixed
                at the OptH minimum for the current geometry.
            seed: Deterministic simulated-annealing seed for OptH.
            sum_terms: Sum across score terms when ``True``; otherwise return
                per-term energies.
            apply_weights: Multiply by score-function weights when ``True``.
        """
        heavy = (
            heavy_coords.squeeze(0)
            if heavy_coords.ndim == 3 and heavy_coords.shape[0] == 1
            else heavy_coords
        )
        if (
            heavy.ndim != 2
            or heavy.shape != (self.source_heavy_to_packed.numel(), 3)
            or heavy.device != self.source_heavy_to_packed.device
            or heavy.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError(
                "heavy_coords must match [n_heavy, 3] on the bound device in float32/float64"
            )
        with torch.no_grad():
            completed = self.complete(heavy.detach().to(torch.float32))
            oriented = self.optimize_hydrogens(completed, seed=seed)
        target_dtype = self.scorer._dtype
        pose_idx = torch.zeros_like(self.source_heavy_to_packed)
        live = oriented.to(target_dtype).index_put(
            (pose_idx, self.source_heavy_to_packed),
            heavy.to(target_dtype),
        )
        return self.scorer(live, sum_terms=sum_terms, apply_weights=apply_weights)

    __call__ = score
