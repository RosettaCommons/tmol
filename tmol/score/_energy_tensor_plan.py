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
    _tensor_key,
)
from tmol.utility import resolve_device
from tmol.utility._tensor_record import (
    _materialize_tensor_record,
    _read_tensor_record_host,
    decode_tensor_record,
    read_tensor_record,
    write_tensor_record,
)
import zstandard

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
def _tensor_runtime_id() -> str:
    """Return a deterministic SHA-256 digest of the active TMol scoring runtime."""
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
    """Precompiled fixed-topology atom completion, OptH and scoring plan.

    Use :class:`EnergyTensorPlan` directly for a single structure, or
    :class:`EnergyTensorStore` to preprocess and stream an entire dataset with
    shared parameter tables, bounded GPU LRU caching, and async side-stream
    DMA prefetching.
    """

    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    @classmethod
    @torch.no_grad()
    def from_pose(
        cls,
        pose_stack: PoseStack,
        parameters: ScoringTensorParameters | None = None,
        source_heavy_to_packed: torch.Tensor | None = None,
        scorer: WholePoseScoringModule | None = None,
        orientation_score: ScoreFunction | None = None,
        *,
        optimize_hydrogens: bool = True,
    ) -> EnergyTensorPlan:
        """Export a prepared singleton ``PoseStack`` into a compact tensor plan.

        Args:
            pose_stack: Singleton ``PoseStack`` defining fixed chemistry.
            parameters: Optional shared :class:`ScoringTensorParameters` bundle.
                When omitted, shared tables are embedded inline so the saved
                record is self-contained.
            source_heavy_to_packed: Optional ``Tensor[int64]`` of shape
                ``[n_heavy]`` mapping input heavy-atom rows into packed pose
                coordinates. Defaults to all physical non-hydrogen, non-virtual
                atoms in packed order.
            scorer: Optional rendered :class:`WholePoseScoringModule`. Defaults
                to ``beta2016_score_function`` rendered on ``pose_stack``.
            orientation_score: Optional :class:`ScoreFunction` for ``OptH``.
                Defaults to ``beta2016`` with heavy-atom-only terms zeroed.
            optimize_hydrogens: Run detached ``OptH`` before scoring when
                ``True`` (default).
        """
        inline_params = parameters is None
        active_params = ScoringTensorParameters() if parameters is None else parameters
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
        if orientation_score is None and optimize_hydrogens:
            orientation_score = _default_opth_score_function(pose_stack, base_sfxn)
        leaf = _TensorLeafPlan.from_pose(pose_stack, source_heavy_to_packed)
        opth = None
        if optimize_hydrogens:
            task = PreparedOptHTask(pose_stack, flip_NHQ=False)
            if task.enabled:
                assert orientation_score is not None
                opth = _TensorOptHPlan.from_pose(
                    pose_stack, orientation_score, active_params
                )
        from tmol.database import ParameterDatabase

        pbt = pose_stack.packed_block_types
        share_block_types = (
            not inline_params
            and pbt.chem_db is ParameterDatabase.get_default().chemical
        )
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
        scoring_state = TensorScoringPlan.from_scorer(
            scorer,
            coordinate_shape=tuple(pose_stack.coords.shape),
            parameters=active_params,
            share_block_types=share_block_types,
        )._state
        state: dict[str, Any] = {
            "schema": _SCHEMA,
            "runtime_id": active_params.runtime_id,
            "scoring": scoring_state,
            "packing": packing,
            "leaf": {f.name: getattr(leaf, f.name) for f in fields(leaf)},
            "hydrogen": torch.where(block_h[real])[0],
            "inline_tables": (dict(active_params._tables) if inline_params else None),
        }
        return cls(_move_tensor_state(state, torch.device("cpu")))

    def to(self, device: torch.device | str) -> EnergyTensorPlan:
        """Return a copy with every plan tensor moved to ``device``."""
        target = torch.empty(0, device=device).device
        return type(self)(_move_tensor_state(self._state, target))

    def save(self, path: str | Path) -> dict[str, Any]:
        """Write a compressed ``zstandard`` tensor record and return its spec."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return write_tensor_record(target, self._state)

    @classmethod
    def load_host(
        cls,
        root: str | Path,
        spec: dict[str, Any],
        runtime_id: str | None = None,
        max_bytes: int = 256 * 2**20,
        *,
        pin_memory: bool = False,
    ) -> tuple[object, list[tuple[int, int, torch.dtype, list[int]]], torch.Tensor]:
        """Decode and validate one manifest-described record on CPU."""
        expected_rid = _tensor_runtime_id() if runtime_id is None else runtime_id
        parsed = _read_tensor_record_host(
            Path(root), spec, max_bytes=max_bytes, pin_memory=pin_memory
        )
        tree = parsed[0]
        if (
            type(tree) is not dict
            or type(tree.get("dict")) is not dict
            or tree["dict"].get("schema") != _SCHEMA
            or tree["dict"].get("runtime_id") != expected_rid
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
        runtime_id: str | None = None,
        *,
        non_blocking: bool = False,
        device: torch.device | None = None,
    ) -> EnergyTensorPlan:
        """Stage a validated host record onto ``device`` in one copy."""
        expected_rid = _tensor_runtime_id() if runtime_id is None else runtime_id
        resolved = resolve_device(device)
        state = _materialize_tensor_record(
            parsed, device=resolved, non_blocking=non_blocking
        )
        if state["schema"] != _SCHEMA or state["runtime_id"] != expected_rid:
            raise ValueError("Energy tensor schema or runtime differs")
        return cls(state)

    _from_host = from_host

    @classmethod
    def _load_plan(
        cls,
        root: str | Path,
        spec: dict[str, Any],
        runtime_id: str | None = None,
        max_bytes: int = 256 * 2**20,
        *,
        device: torch.device | None = None,
    ) -> EnergyTensorPlan:
        """Load an unbound plan verified against a manifest ``spec`` dict."""
        expected_rid = _tensor_runtime_id() if runtime_id is None else runtime_id
        resolved = resolve_device(device)
        state = read_tensor_record(
            Path(root), spec, device=resolved, max_bytes=max_bytes
        )
        if state["schema"] != _SCHEMA or state["runtime_id"] != expected_rid:
            raise ValueError("Energy tensor schema or runtime differs")
        return cls(state)

    @classmethod
    def load(
        cls,
        path: str | Path,
        parameters: ScoringTensorParameters | None = None,
        *,
        max_bytes: int = 256 * 2**20,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> BoundEnergyTensors:
        """Load a saved ``.bin`` plan from ``path`` and return a bound callable scorer.

        Args:
            path: Path to the ``.bin`` plan written by :meth:`save`.
            parameters: Shared :class:`ScoringTensorParameters` bundle (if the
                plan was exported with one). When provided and ``device`` is
                omitted, stages directly onto ``parameters.device``.
            max_bytes: Maximum allowed compressed or decoded record size.
            dtype: Final whole-pose scoring precision (defaults to ``torch.float64``).
            device: Target torch device when ``parameters`` is omitted or on a
                different device.
        """
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
        if device is not None:
            target_device = resolve_device(device)
        elif parameters is not None:
            target_device = parameters.device
        else:
            target_device = resolve_device(None)
        expected_rid = (
            parameters.runtime_id if parameters is not None else _tensor_runtime_id()
        )
        size = file_path.stat().st_size
        if not 0 < size <= max_bytes:
            raise ValueError("Tensor record exceeds its byte budget")
        compressed = file_path.read_bytes()
        try:
            frame = zstandard.get_frame_parameters(compressed)
            if (
                not 8 <= frame.content_size <= max_bytes
                or frame.window_size > max_bytes
            ):
                raise ValueError("Tensor record decoded size or window differs")
            raw = zstandard.ZstdDecompressor().decompress(
                compressed, max_output_size=frame.content_size, allow_extra_data=False
            )
        except zstandard.ZstdError as error:
            raise ValueError("Invalid compressed tensor record") from error
        state = decode_tensor_record(raw, device=target_device, max_bytes=max_bytes)
        if state.get("schema") != _SCHEMA or state.get("runtime_id") != expected_rid:
            raise ValueError("Energy tensor schema or runtime differs")
        active_params = parameters
        if active_params is not None and active_params.device != target_device:
            active_params = active_params.to(target_device)
        return cls(state).bind(active_params, dtype=dtype, device=target_device)

    def bind(
        self,
        parameters: ScoringTensorParameters | None = None,
        max_cached_opth_entry_bytes: int = 32 * 2**20,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> BoundEnergyTensors:
        """Bind parameters and return a callable :class:`BoundEnergyTensors` scorer."""
        score_dtype = torch.float64 if dtype is None else dtype
        if score_dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        state = self._state
        if parameters is None:
            inline = state.get("inline_tables")
            if inline is None:
                raise ValueError(
                    "Plan was exported with shared ScoringTensorParameters; pass parameters to bind/load"
                )
            target_device = (
                resolve_device(device)
                if device is not None
                else state["hydrogen"].device
            )
            parameters = ScoringTensorParameters(state["runtime_id"])
            for key, tensor in inline.items():
                if type(tensor) is not torch.Tensor or _tensor_key(tensor) != key:
                    raise ValueError("Corrupt inline scoring tensor")
                parameters._tables[key] = tensor.to(target_device)
            parameters.device = target_device
            parameters._sealed = True
        elif device is not None and parameters.device != resolve_device(device):
            parameters = parameters.to(resolve_device(device))

        if state["schema"] != _SCHEMA or state["runtime_id"] != parameters.runtime_id:
            raise ValueError("Energy tensor schema or runtime differs")
        target = parameters.device
        leaf = _TensorLeafPlan(**_move_tensor_state(state["leaf"], target))
        scorer = TensorScoringPlan(state["scoring"]).bind(parameters, dtype=score_dtype)
        if not isinstance(scorer, BoundTensorScorer):
            raise ValueError("Whole-pose tensor scorer expected")
        packing = state["packing"]
        opth = None
        if packing is not None:
            plan = _TensorOptHPlan(
                _OptHConformerPlan(**packing["conformers"]).to(target),
                TensorScoringPlan(packing["scoring"]),
                **_move_tensor_state(packing["topology"], target),
            )
            opth = plan.bind(
                parameters, max_cached_entry_bytes=max_cached_opth_entry_bytes
            )
        return BoundEnergyTensors(leaf, opth, scorer, state["hydrogen"].to(target))


class _AttachHeavyGrad(torch.autograd.Function):
    """Own eager first-order heavy-atom derivatives without retaining term graphs."""

    @staticmethod
    def forward(
        ctx: Any,
        heavy: torch.Tensor,
        energy: torch.Tensor,
        grad_heavy: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(grad_heavy)
        ctx.input_dtype = heavy.dtype
        return energy.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        (grad_heavy,) = ctx.saved_tensors
        scaled = grad_heavy * grad_output.to(grad_heavy.dtype).reshape(())
        return scaled.to(ctx.input_dtype), None, None


class BoundEnergyTensors:
    """Callable fixed-topology completion, OptH and differentiable scorer."""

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

    def _normalize_heavy(self, heavy_coords: torch.Tensor) -> torch.Tensor:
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
        return heavy

    def _score_pose_unchecked(
        self,
        heavy: torch.Tensor,
        seed: int,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
        _fork_rng: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute completion + OptH + score with zero host synchronizations."""
        from tmol.pack._simulated_annealing import DEFAULT_ANNEAL_TRAJECTORIES

        with torch.no_grad():
            completed = self._leaf(
                heavy.detach().to(torch.float32), _check_finite=False
            )
            if self._opth is None:
                oriented = completed
            else:
                packed = self._opth(
                    completed,
                    seed=seed,
                    n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
                    _fork_rng=_fork_rng,
                )
                oriented = completed.clone()
                oriented[0, self._hydrogen] = packed[0, self._hydrogen]

        target_dtype = self.scorer._dtype
        needs_grad = torch.is_grad_enabled() and heavy.requires_grad
        if needs_grad and sum_terms:
            with torch.enable_grad():
                heavy_leaf = heavy.detach().to(target_dtype).requires_grad_(True)
                live = oriented.to(target_dtype).index_copy(
                    1, self.source_heavy_to_packed, heavy_leaf.unsqueeze(0)
                )
                energy = self.scorer(live, sum_terms=True, apply_weights=apply_weights)
                (grad_heavy,) = torch.autograd.grad(energy.sum(), heavy_leaf)
            return energy.detach(), grad_heavy.detach()

        live = oriented.to(target_dtype).index_copy(
            1, self.source_heavy_to_packed, heavy.to(target_dtype).unsqueeze(0)
        )
        return self.scorer(live, sum_terms=sum_terms, apply_weights=apply_weights), None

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
            heavy_coords: ``Tensor[float32 | float64]`` of shape ``[n_heavy, 3]``
                or ``[1, n_heavy, 3]`` on the bound device.
            seed: Deterministic simulated-annealing seed for OptH.
            sum_terms: Sum across score terms when ``True``; otherwise return
                per-term energies.
            apply_weights: Multiply by score-function weights when ``True``.
        """
        heavy = self._normalize_heavy(heavy_coords)
        energy, grad_heavy = self._score_pose_unchecked(
            heavy,
            int(seed),
            sum_terms=sum_terms,
            apply_weights=apply_weights,
            _fork_rng=True,
        )
        finite = torch.isfinite(heavy).all() & torch.isfinite(energy).all()
        if grad_heavy is not None:
            finite = finite & torch.isfinite(grad_heavy).all()
        if not bool(finite):
            raise ValueError(
                "Nonfinite coordinates, energy, or gradient in tensor score"
            )
        if grad_heavy is not None:
            return _AttachHeavyGrad.apply(heavy, energy, grad_heavy)
        return energy

    __call__ = score
