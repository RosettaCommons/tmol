"""PyTorch FastRelax entrypoints and minimizers over shared ``tmol_core.relax``."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy
import torch

from tmol.kinematics._kinematics import CartesianMoveMap, MoveMap
from tmol.pack import FixedAAChiSampler, IncludeCurrentSampler, NaChiRotamerSampler
from tmol.pack._pack_rotamers import pack_rotamers
from tmol_core.pack.task import PackerPalette, PackerTask
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._score_function import ScoreFunction
from tmol.score._score_types import ScoreType
from tmol.utility._device import _check_same_device, _synchronize_device
from tmol_core.relax import (  # noqa: F401
    CartesianRelaxMinimizer,
    DEFAULT_RELAX_SCHEDULE,
    KINEMATIC_RELAX_LBFGS_OPTIONS,
    KinematicRelaxMinimizer,
    RelaxMinimizer,
    _normalize_schedule,
    _resolve_graph_mode as _graph_mode,
    accept_best as _shared_accept_best,
    default_task_operation,
    fast_relax as _shared_fast_relax,
    has_nucleic_acid_blocks,
    relax_pack_min_step as _shared_relax_step,
    select_better_pose as _select_better_pose,
    select_better_scores as _select_better_scores,
)

RelaxScheduleEntry = float | int | dict[str, float]
PackerTaskOperation = Callable[[PackerTask], None]


def _move_map_device(minimizer: RelaxMinimizer | None) -> torch.device | None:
    move_map = getattr(minimizer, "move_map", None)
    if isinstance(move_map, MoveMap):
        return move_map.device
    if isinstance(move_map, CartesianMoveMap) and move_map.coord_mask is not None:
        return move_map.coord_mask.device
    return None


def _default_samplers(pose_stack: PoseStack, sfxn: ScoreFunction):
    from tmol.pack import create_dunbrack_sampler_from_database

    samplers = [
        create_dunbrack_sampler_from_database(sfxn.param_db, device=pose_stack.device),
        FixedAAChiSampler(),
        IncludeCurrentSampler(),
    ]
    if has_nucleic_acid_blocks(pose_stack):
        samplers.append(
            NaChiRotamerSampler.from_database(sfxn.param_db, device=pose_stack.device)
        )
    return samplers


def default_relax_task_operation(
    pose_stack: PoseStack, sfxn: ScoreFunction
) -> PackerTaskOperation:
    """FastRelax's own repacking task: Dunbrack, fixed-AA, current and NA rotamers."""
    from tmol.pack.rotamer._samplers import _add_conjugated_group_sampler

    return default_task_operation(
        pose_stack, _default_samplers(pose_stack, sfxn), _add_conjugated_group_sampler
    )[0]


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
    """Relax poses through repeated side-chain packing and minimization."""
    _check_same_device(
        ("pose_stack", pose_stack),
        ("sfxn", sfxn),
        ("minimizer.move_map", _move_map_device(minimizer)),
    )
    step_fn = (
        None
        if _relax_pack_min_step is _default_relax_pack_min_step
        else _relax_pack_min_step
    )
    accept_fn = None if _accept_best is _default_accept_best else _accept_best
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
        _step_fn=step_fn,
        _accept_fn=accept_fn,
    )


def _default_relax_pack_min_step(*args, **kwargs):
    return _shared_relax_step(*args, execution=_TorchRelaxExecution(), **kwargs)


_relax_pack_min_step = _default_relax_pack_min_step


def _default_accept_best(
    sfxn, best_pose_stack, best_pose_score, candidate_pose_stack, verbose=False
):
    return _shared_accept_best(
        _TorchRelaxExecution(),
        sfxn,
        best_pose_stack,
        best_pose_score,
        candidate_pose_stack,
        verbose,
    )


_accept_best = _default_accept_best


class _TorchRelaxExecution:
    score_type = ScoreType
    task = staticmethod(PackerTask)
    select_pose = staticmethod(_select_better_pose)
    select_scores = staticmethod(_select_better_scores)
    default_palette = staticmethod(PackerPalette)

    def __init__(self, seed: int | None = None):
        self._rng = (
            None
            if seed is None
            else numpy.random.Generator(numpy.random.PCG64(int(seed) & ((1 << 64) - 1)))
        )

    @staticmethod
    def clone(pose):
        return pose.clone_sharing_topology()

    @staticmethod
    def synchronize(pose):
        _synchronize_device(pose.device)

    @staticmethod
    def default_minimizer():
        return CartesianRelaxMinimizer()

    def pack(self, pose, sfxn, task, verbose):
        if self._rng is None:
            return pack_rotamers(pose, sfxn, task, verbose=verbose)
        stage_seed = int(self._rng.integers(0, 1 << 63, dtype=numpy.int64))
        return pack_rotamers(pose, sfxn, task, verbose=verbose, seed=stage_seed)

    @staticmethod
    def default_task_operations(pose, sfxn):
        return [default_relax_task_operation(pose, sfxn)]
