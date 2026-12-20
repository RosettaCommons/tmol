"""PyTorch FastRelax entrypoints and minimizers over shared ``tmol_core.relax``."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy
import torch

from tmol.kinematics._kinematics import CartesianMoveMap, MoveMap
from tmol.pack._pack_rotamers import pack_rotamers
from tmol_core.pack.task import PackerPalette, PackerTask
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._score_function import ScoreFunction
from tmol.utility._device import _check_same_device, _synchronize_device
from tmol_core.relax import (  # noqa: F401
    CartesianRelaxMinimizer,
    DEFAULT_RELAX_SCHEDULE,
    KinematicRelaxMinimizer,
    RelaxMinimizer,
    RelaxScheduleEntry,
    _resolve_graph_mode as _graph_mode,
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

    Relaxation temporarily changes the score weights. For concurrent calls,
    create a separate score function for each call by passing its parameter
    database explicitly to ``beta2016_score_function``.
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


class _TorchRelaxExecution:
    def __init__(self, seed: int | None = None):
        self._rng = (
            None
            if seed is None
            else numpy.random.Generator(numpy.random.PCG64(int(seed) & ((1 << 64) - 1)))
        )

    @staticmethod
    def synchronize(pose):
        _synchronize_device(pose.device)

    def pack(self, pose, sfxn, task, verbose):
        if self._rng is None:
            return pack_rotamers(pose, sfxn, task, verbose=verbose)
        stage_seed = int(self._rng.integers(0, 1 << 63, dtype=numpy.int64))
        return pack_rotamers(pose, sfxn, task, verbose=verbose, seed=stage_seed)
