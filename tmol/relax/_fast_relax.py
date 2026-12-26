"""PyTorch FastRelax entrypoints and minimizers over shared ``tmol_core.relax``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
import math

import numpy
import torch

from tmol.kinematics._kinematics import CartesianMoveMap, MoveMap
from tmol.optimization._minimizers import _ReusableMinimizer
from tmol.pack._pack_rotamers import pack_rotamers
from tmol_core.pack.task import PackerPalette, PackerTask
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._score_function import (
    ScoreFunction,
    WholePoseScoringModule,
    _global_score_hooks,
)
from tmol.utility._device import _check_same_device, _synchronize_device
from tmol_core.relax import (  # noqa: F401
    CartesianRelaxMinimizer,
    DEFAULT_RELAX_SCHEDULE,
    KinematicRelaxMinimizer,
    RelaxMinimizer,
    RelaxScheduleEntry,
    _RelaxMinimizer,
    default_relax_task_operation,
    fast_relax as _shared_fast_relax,
)

PackerTaskOperation = Callable[[PackerTask], None]


def _move_map_device(minimizer: RelaxMinimizer | None) -> torch.device | None:
    move_map = getattr(minimizer, "move_map", None)
    if isinstance(move_map, MoveMap):
        return move_map.device
    if isinstance(move_map, CartesianMoveMap) and move_map.coord_mask is not None:
        return move_map.coord_mask.device
    return None


def fast_relax(
    pose_stack: PoseStack,
    sfxn: ScoreFunction,
    *,
    seed: int | None = None,
    minimizer: RelaxMinimizer | None = None,
    packer_palette: PackerPalette | None = None,
    task_operations: Sequence[PackerTaskOperation] | None = None,
    schedule: Sequence[RelaxScheduleEntry] | None = None,
    num_repeats: int = 2,
    ramp_constraints: bool | None = None,
    release_between_stages: bool = True,
    verbose: bool = False,
) -> PoseStack:
    """Alternate side-chain packing and minimization, keeping the best pose per input.

    Each repeat runs the full ``schedule``. A number scales the initial
    repulsive weight for both packing and minimization. A dictionary can set
    ``fa_rep_pack_frac`` and ``fa_rep_min_frac`` separately, with optional
    ``cst_frac`` and ``min_rtol``. Acceptance uses the original weights.

    The default task repacks the input sequence. Supplying ``task_operations``
    replaces that setup. Use ``seed`` for reproducible packing and ``minimizer``
    to choose Cartesian or kinematic moves. Set ``release_between_stages=False``
    to retain minimizer state between stages when memory permits.

    Packing and minimization use a private copy of the score configuration.
    The supplied score function keeps its original weights throughout.
    """
    _check_same_device(
        ("pose_stack", pose_stack),
        ("sfxn", sfxn),
        ("minimizer.move_map", _move_map_device(minimizer)),
    )
    return _shared_fast_relax(
        pose_stack,
        sfxn,
        execution=_TorchRelaxExecution(seed=seed),
        minimizer=minimizer,
        packer_palette=packer_palette,
        task_operations=task_operations,
        num_repeats=num_repeats,
        ramp_constraints=ramp_constraints,
        schedule=schedule,
        release_between_stages=release_between_stages,
        verbose=verbose,
    )


def _coerce_weight_float(weight: float, dtype: torch.dtype) -> float:
    if dtype == torch.float32:
        return ctypes.c_float(weight).value
    return float(torch.as_tensor(weight, dtype=dtype, device="cpu").item())


def _tensor_version(tensor: torch.Tensor) -> int | None:
    if tensor.is_inference():
        return None
    try:
        return tensor._version
    except RuntimeError:
        return None


def _options_equal(left: object, right: object) -> bool:
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return (
            left.device == right.device
            and left.dtype == right.dtype
            and left.shape == right.shape
            and torch.equal(left, right)
        )
    if isinstance(left, numpy.ndarray):
        return left.dtype == right.dtype and numpy.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _options_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _options_equal(a, b) for a, b in zip(left, right)
        )
    try:
        return bool(left == right)
    except (RuntimeError, ValueError, TypeError):
        return False


def _has_stock_release_retained_state(minimizer, inner) -> bool:
    if "release_retained_state" in getattr(minimizer, "__dict__", {}) or getattr(
        type(minimizer), "release_retained_state", None
    ) not in (
        _RelaxMinimizer.release_retained_state,
        KinematicRelaxMinimizer.release_retained_state,
    ):
        return False
    if inner is None:
        return True
    return (
        "release_retained_state" not in getattr(inner, "__dict__", {})
        and getattr(type(inner), "release_retained_state", None)
        is _ReusableMinimizer.release_retained_state
    )


class _TorchRelaxExecution:
    def __init__(self, seed: int | None = None):
        self._rng = (
            None
            if seed is None
            else numpy.random.Generator(numpy.random.PCG64(int(seed) & ((1 << 64) - 1)))
        )
        self._stage_weights: dict[int, list] = {}

    @staticmethod
    def synchronize(pose):
        _synchronize_device(pose.device)

    @staticmethod
    def read_initial_weights(sfxn) -> tuple[float, float]:
        st = sfxn._score_type
        if type(sfxn) is ScoreFunction and not sfxn._trainable_weights:
            weights_cpu = sfxn._weights.detach().cpu()
            return (
                float(weights_cpu[st.constraint.value]),
                float(weights_cpu[st.fa_ljrep.value]),
            )
        return (
            float(sfxn.get_weight(st.constraint)),
            float(sfxn.get_weight(st.fa_ljrep)),
        )

    def init_stage_weights(
        self, sfxn, constraint_weight: float, fa_rep_weight: float
    ) -> None:
        if type(sfxn) is ScoreFunction and not sfxn._trainable_weights:
            w_ver = _tensor_version(sfxn._weights)
            if w_ver is None:
                return
            st = sfxn._score_type
            dtype = sfxn._weights.dtype
            self._stage_weights[id(sfxn)] = [
                w_ver,
                sfxn._terms_version,
                {
                    st.constraint: _coerce_weight_float(constraint_weight, dtype),
                    st.fa_ljrep: _coerce_weight_float(fa_rep_weight, dtype),
                },
            ]

    def set_stage_weight(self, sfxn, channel, weight: float) -> None:
        if (
            type(sfxn) is ScoreFunction
            and sfxn._retain_zero_weight_terms
            and not sfxn._trainable_weights
            and isinstance(weight, (int, float))
        ):
            val = _coerce_weight_float(weight, sfxn._weights.dtype)
            if not math.isfinite(val):
                sfxn.set_weight(channel, weight)
                self._stage_weights.pop(id(sfxn), None)
                return
            if val != 0.0 and not sfxn.score_type_covered_by_contained_term(channel):
                sfxn.set_weight(channel, weight)
                self._stage_weights.pop(id(sfxn), None)
                return
            w_ver = _tensor_version(sfxn._weights)
            if w_ver is not None:
                entry = self._stage_weights.get(id(sfxn))
                t_ver = sfxn._terms_version
                if entry is not None and entry[0] == w_ver and entry[1] == t_ver:
                    values = entry[2]
                    if values.get(channel) == val:
                        return
                else:
                    values = {}
                    entry = [w_ver, t_ver, values]
                    self._stage_weights[id(sfxn)] = entry
                sfxn._weights[channel.value].fill_(val)
                sfxn._weights_tensor = None
                values[channel] = val
                next_ver = _tensor_version(sfxn._weights)
                if next_ver is None:
                    self._stage_weights.pop(id(sfxn), None)
                else:
                    entry[0] = next_ver
                    entry[1] = sfxn._terms_version
                return
        sfxn.set_weight(channel, weight)
        self._stage_weights.pop(id(sfxn), None)

    @staticmethod
    def score_with_minimizer(
        sfxn,
        stage_sfxn,
        minimizer,
        pose_stack,
        *,
        release_between_stages: bool,
    ) -> torch.Tensor | None:
        if (
            type(sfxn) is not ScoreFunction
            or type(stage_sfxn) is not ScoreFunction
            or not isinstance(minimizer, _RelaxMinimizer)
            or sfxn._trainable_weights
            or stage_sfxn._trainable_weights
            or _global_score_hooks()
            or pose_stack.coords.requires_grad
            or sfxn.device != pose_stack.device
            or stage_sfxn.device != pose_stack.device
            or sfxn.param_db is not stage_sfxn.param_db
            or not _options_equal(sfxn.term_options, stage_sfxn.term_options)
            or sfxn.all_score_types() != stage_sfxn.all_score_types()
            or not all(getattr(t, "_is_stock", False) for t in sfxn.all_terms())
        ):
            return None
        inner = getattr(minimizer, "_minimizer", None)
        if release_between_stages and not _has_stock_release_retained_state(
            minimizer, inner
        ):
            return None
        net = getattr(inner, "network", None)
        wpsm = getattr(net, "whole_pose_scoring_module", None)
        if (
            type(wpsm) is not WholePoseScoringModule
            or wpsm.movable_blocks is not None
            or wpsm._has_trainable_term_parameters
            or wpsm._requires_eager_terms()
            or not hasattr(net, "_has_compatible_topology")
            or not net._has_compatible_topology(stage_sfxn, pose_stack)
        ):
            return None
        orig_weights = sfxn.weights_tensor().unsqueeze(1)
        if wpsm.weights.shape != orig_weights.shape:
            return None
        coords = pose_stack.coords
        plan = wpsm._get_whole_pose_plan(coords)
        if plan is not None:
            return plan(
                coords,
                orig_weights,
                shared_block_neighbors_fn=wpsm._build_shared_block_neighbors,
            )
        if wpsm._cuda_graphs or (
            wpsm.weights.is_inference() and not torch.is_inference_mode_enabled()
        ):
            return None
        if release_between_stages:
            with torch.no_grad():
                wpsm.weights.copy_(orig_weights)
            return wpsm(coords)
        with torch.no_grad():
            saved = wpsm.weights.clone()
        try:
            with torch.no_grad():
                wpsm.weights.copy_(orig_weights)
            return wpsm(coords)
        finally:
            with torch.no_grad():
                wpsm.weights.copy_(saved)

    def pack(self, pose, sfxn, task, verbose):
        if self._rng is None:
            return pack_rotamers(pose, sfxn, task, verbose=verbose)
        stage_seed = int(self._rng.integers(0, 1 << 63, dtype=numpy.int64))
        return pack_rotamers(pose, sfxn, task, verbose=verbose, seed=stage_seed)
