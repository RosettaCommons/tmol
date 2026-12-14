"""Mature FastRelax schedule and protocol; frontends supply execution only."""

from __future__ import annotations

import time
import warnings
from math import pi
from typing import Any, Protocol, TypeVar
from collections.abc import Sequence

PoseT = TypeVar("PoseT")
ScoreT = TypeVar("ScoreT", contravariant=True)


class RelaxMinimizer(Protocol[PoseT, ScoreT]):
    """Framework-neutral callable contract for a FastRelax minimization stage."""

    def __call__(
        self,
        pose_stack: PoseT,
        sfxn: ScoreT,
        *,
        rtol: float | None = None,
        verbose: bool = False,
    ) -> PoseT:
        """Minimize and return poses, accepting an optional stage tolerance."""


RelaxScheduleEntry = float | int | dict[str, float]

# Jack Maguire's tuned MonomerRelax2019 schedule. Fractions scale the score
# function's initial fa_rep and constraint weights at each pack-minimize stage;
# min_rtol is the stage's minimizer relative tolerance.
DEFAULT_RELAX_SCHEDULE = [
    {
        "fa_rep_pack_frac": 0.040,
        "fa_rep_min_frac": 0.051,
        "cst_frac": 1.0,
        "min_rtol": 0.01,
    },
    {
        "fa_rep_pack_frac": 0.265,
        "fa_rep_min_frac": 0.280,
        "cst_frac": 0.5,
        "min_rtol": 0.01,
    },
    {
        "fa_rep_pack_frac": 0.559,
        "fa_rep_min_frac": 0.581,
        "cst_frac": 0.0,
        "min_rtol": 0.01,
    },
    {
        "fa_rep_pack_frac": 1.000,
        "fa_rep_min_frac": 1.000,
        "cst_frac": 0.0,
        "min_rtol": 5e-4,
    },
]


def _normalize_schedule(
    schedule: Sequence[RelaxScheduleEntry],
    constrain: bool = False,
    ramp_constraints: bool = False,
) -> list[tuple[float, float, float, float | None]]:
    """Normalize user schedule entries into pack, minimize, and constraint weights.

    Args:
        schedule: Numbers, used for both fa_rep stages, or dictionaries with
            ``fa_rep_pack_frac``, ``fa_rep_min_frac``, and optional
            ``cst_frac`` and ``min_rtol``.
        constrain: Whether the score function has an active constraint term.
        ramp_constraints: Whether to ramp its weight to zero.

    Returns:
        ``(pack_fraction, minimize_fraction, constraint_fraction, min_rtol)``
        per step.

    Raises:
        ValueError: If an entry is neither a float/int nor a dict with the
            required keys.
    """

    def constraint_fraction(step_index: int) -> float:
        """Determine the constraint fraction for a particular step.

        If ramping, ramp constraint frations down from 1.0 to 0.0 over
        the first half of the schedule, then keep at 0.0.
        """
        if not constrain:
            return 0.0
        if not ramp_constraints:
            return 1.0
        n_steps = len(schedule)
        if step_index > n_steps // 2:
            return 0.0
        return 1 - step_index / (n_steps / 2)

    normalized = []
    for i, entry in enumerate(schedule):
        if isinstance(entry, (int, float)):
            constraint = constraint_fraction(i)
            normalized.append((float(entry), float(entry), constraint, None))
        elif isinstance(entry, dict):
            pack_frac = float(entry["fa_rep_pack_frac"])
            min_frac = float(entry["fa_rep_min_frac"])
            constraint = (
                constraint_fraction(i)
                if "cst_frac" not in entry
                else float(entry["cst_frac"])
            )
            min_rtol = entry.get("min_rtol")
            min_rtol = None if min_rtol is None else float(min_rtol)
            normalized.append((pack_frac, min_frac, constraint, min_rtol))
        else:
            raise ValueError(
                f"Schedule entry must be a number or a dict with keys"
                f" 'fa_rep_pack_frac', 'fa_rep_min_frac', and optionally 'cst_frac'"
                f" and 'min_rtol', got {type(entry)}"
            )
    return normalized


KINEMATIC_RELAX_LBFGS_OPTIONS = {
    "rtol": 0.01,
    "atol": None,
    "patience": 1,
    "gradtol": 180.0 / pi,
}


def fast_relax(
    pose_stack,
    sfxn,
    *,
    execution,
    minimizer=None,
    packer_palette=None,
    task_operations=None,
    schedule=None,
    num_repeats=2,
    ramp_constraints=None,
    release_between_stages=True,
    verbose=False,
    _step_fn=None,
    _accept_fn=None,
):
    """Run the shared schedule, releasing stage state and accepting per pose."""
    if schedule is None:
        schedule = DEFAULT_RELAX_SCHEDULE

    constraint_weight_start = float(sfxn.get_weight(execution.score_type.constraint))
    use_constraints = constraint_weight_start != 0
    if not use_constraints and ramp_constraints:
        print(
            "Warning: ramp_constraints is True but sfxn's 'constraint' weight is 0; no constraints will be used."
        )
    if ramp_constraints is None:
        ramp_constraints = True

    steps = _normalize_schedule(schedule, use_constraints, ramp_constraints)

    if not steps:
        raise ValueError("Relax schedule must contain at least one step.")

    # Warn if the final step doesn't restore fa_rep to its full weight.
    final_min_frac = steps[-1][1]
    if abs(final_min_frac - 1.0) > 1e-6:
        warnings.warn(
            f"Final schedule step has fa_rep min fraction {final_min_frac:.4f},"
            f" not 1.0!",
            stacklevel=2,
        )

    if task_operations is None:
        task_operations = execution.default_task_operations(pose_stack, sfxn)

    fa_rep_start = float(sfxn.get_weight(execution.score_type.fa_ljrep))

    wpsm = sfxn.render_whole_pose_scoring_module(pose_stack)
    best_score = wpsm(pose_stack.coords)
    del wpsm
    best_ps = execution.clone(pose_stack)

    if minimizer is None:
        minimizer = execution.default_minimizer()
    if packer_palette is None:
        packer_palette = execution.default_palette()

    ps = pose_stack
    try:
        for _ in range(num_repeats):
            for pack_frac, min_frac, cst_frac, min_rtol in steps:
                if _step_fn is not None:
                    ps = _step_fn(
                        pose_stack=ps,
                        sfxn=sfxn,
                        packer_palette=packer_palette,
                        fa_rep_pack_weight=pack_frac * fa_rep_start,
                        fa_rep_min_weight=min_frac * fa_rep_start,
                        cst_weight=cst_frac * constraint_weight_start,
                        task_operations=task_operations,
                        minimizer=minimizer,
                        min_rtol=min_rtol,
                        verbose=verbose,
                        release_between_stages=release_between_stages,
                    )
                else:
                    ps = relax_pack_min_step(
                        execution=execution,
                        pose_stack=ps,
                        sfxn=sfxn,
                        packer_palette=packer_palette,
                        fa_rep_pack_weight=pack_frac * fa_rep_start,
                        fa_rep_min_weight=min_frac * fa_rep_start,
                        cst_weight=cst_frac * constraint_weight_start,
                        task_operations=task_operations,
                        minimizer=minimizer,
                        min_rtol=min_rtol,
                        verbose=verbose,
                        release_between_stages=release_between_stages,
                    )
            sfxn.set_weight(execution.score_type.fa_ljrep, fa_rep_start)
            if use_constraints:
                sfxn.set_weight(
                    execution.score_type.constraint, constraint_weight_start
                )

            if _accept_fn is not None:
                best_ps, best_score = _accept_fn(sfxn, best_ps, best_score, ps, verbose)
            else:
                best_ps, best_score = accept_best(
                    execution, sfxn, best_ps, best_score, ps, verbose
                )
            ps = execution.clone(best_ps)
    finally:
        sfxn.set_weight(execution.score_type.fa_ljrep, fa_rep_start)
        if use_constraints:
            sfxn.set_weight(execution.score_type.constraint, constraint_weight_start)
    return ps


def relax_pack_min_step(
    pose_stack,
    sfxn,
    packer_palette,
    fa_rep_pack_weight,
    fa_rep_min_weight,
    cst_weight,
    task_operations,
    minimizer,
    verbose,
    release_between_stages=True,
    min_rtol=None,
    *,
    execution,
):
    """Pack then minimize with the mature stage weights and lifetime hooks."""
    if verbose:
        execution.synchronize(pose_stack)
    start_time = time.perf_counter()
    task = execution.task(pose_stack, packer_palette)
    for op in task_operations:
        op(task)

    sfxn.set_weight(execution.score_type.fa_ljrep, fa_rep_pack_weight)
    sfxn.set_weight(execution.score_type.constraint, cst_weight)
    if verbose:
        print(
            f"packing with fa_rep of {fa_rep_pack_weight: .2f} and constraint weight of {cst_weight: .2f}"
        )
    if verbose:
        execution.synchronize(pose_stack)
    end_time1 = time.perf_counter()
    packed_pose_stack = execution.pack(pose_stack, sfxn, task, verbose)

    sfxn.set_weight(execution.score_type.fa_ljrep, fa_rep_min_weight)
    if verbose:
        print(
            f"minimizing with fa_rep of {fa_rep_min_weight: .2f} and constraint weight of {cst_weight: .2f}"
        )
    if verbose:
        execution.synchronize(pose_stack)
    end_time2 = time.perf_counter()
    stage_kwargs = {} if min_rtol is None else {"rtol": min_rtol}
    minimized_pose_stack = minimizer(
        packed_pose_stack,
        sfxn,
        verbose=verbose,
        **stage_kwargs,
    )
    # Releasing costs a network construction and, with cuda_graph, a capture at
    # every stage; retaining costs the scorer and L-BFGS history through the
    # next packing phase. Large systems are bound by the second -- it is why
    # this release exists -- and small ones by the first.
    if release_between_stages:
        release_retained_state = getattr(minimizer, "release_retained_state", None)
        if release_retained_state is not None:
            release_retained_state()
    if verbose:
        execution.synchronize(pose_stack)
    end_time3 = time.perf_counter()

    if verbose:
        print(
            f"pack-min {end_time3 - start_time: .2f} task-init {end_time1 - start_time: .2f}"
            + f" packing {end_time2 - end_time1: .2f} min {end_time3 - end_time2: .2f}"
        )

    return minimized_pose_stack


def accept_best(
    execution,
    sfxn,
    best_pose_stack,
    best_pose_score,
    candidate_pose_stack,
    verbose=False,
):
    """Compare the rendered objective and accept independently for each pose."""
    scorer = sfxn.render_whole_pose_scoring_module(candidate_pose_stack)
    candidate_score = scorer(candidate_pose_stack.coords)
    better = candidate_score < best_pose_score
    if not bool(better.any()):
        return best_pose_stack, best_pose_score
    if verbose:
        print("accepting new best scores")
        print(f" old best score: {best_pose_score[better]}")
        print(f" new best score: {candidate_score[better]}")
    return (
        execution.select_pose(best_pose_stack, candidate_pose_stack, better),
        execution.select_scores(best_pose_score, candidate_score, better),
    )


def default_task_operation(pose, samplers, add_group_sampler):
    """Use the same repacking and covalent-group registration policy."""

    def apply(task):
        task.restrict_to_repacking()
        for sampler in samplers:
            task.add_conformer_sampler(sampler)
        add_group_sampler(task, pose)

    return [apply]


def has_nucleic_acid_blocks(pose) -> bool:
    """Return whether ``pose``'s palette includes DNA or RNA block types."""
    return any(
        bt.properties.polymer.backbone_type in ("dna", "rna")
        for bt in pose.packed_block_types.active_block_types
    )


def default_kinematic_relax_args(
    pose, move_map, fold_forest, move_map_cls, fold_forest_cls
):
    """Resolve default all-movable MoveMap and reasonable FoldForest for FastRelax."""
    if move_map is None:
        move_map = move_map_cls.from_pose_stack(pose)
        move_map.move_all_mc = True
        move_map.move_all_sc = True
        move_map.move_all_jumps = True
    if fold_forest is None:
        fold_forest = fold_forest_cls.reasonable_fold_forest(pose)
    return move_map, fold_forest


def validate_relax_move_map(move_map, expected_cls, owner_name: str, alt_msg: str):
    if not isinstance(move_map, expected_cls):
        raise TypeError(
            f"{owner_name} needs a {expected_cls.__name__}, got "
            f"{type(move_map).__name__}{alt_msg}"
        )


def select_better_pose(best_pose_stack, candidate_pose_stack, better_mask):
    """Merge per-pose improved conformations across Torch or JAX PoseStacks."""
    import attr
    import numpy as np

    from tmol_core.pose.bond_separation import InterBlockBondsep
    from tmol_core.runtime import backend_for_array

    if (
        best_pose_stack.packed_block_types
        is not candidate_pose_stack.packed_block_types
    ):
        raise ValueError("FastRelax candidates must share their chemistry palette")
    backend = backend_for_array(best_pose_stack.coords)
    better_np = np.asarray(backend.to_numpy(better_mask), dtype=bool)
    if not backend.is_mutable:
        if not better_np.any():
            return best_pose_stack
        if better_np.all():
            return candidate_pose_stack

    def pick(name: str):
        left = getattr(best_pose_stack, name)
        right = getattr(candidate_pose_stack, name)
        if name == "coords" and left.shape[1] != right.shape[1]:
            width = max(left.shape[1], right.shape[1])
            left = backend.pad(left, ((0, 0), (0, width - left.shape[1]), (0, 0)))
            right = backend.pad(right, ((0, 0), (0, width - right.shape[1]), (0, 0)))
        cond = better_mask.reshape((-1,) + (1,) * (left.ndim - 1))
        return backend.where(cond, right, backend.detach(left))

    new_coords = pick("coords")
    if best_pose_stack.pdb_info is not None:
        new_pdb_info = best_pose_stack.pdb_info.select_poses_from(
            candidate_pose_stack.pdb_info,
            better_np,
            atom_width=new_coords.shape[1],
        )
    elif candidate_pose_stack.pdb_info is not None:
        raise ValueError("FastRelax candidates have incompatible pose metadata")
    else:
        new_pdb_info = None

    types = pick("block_type_ind")
    updates = dict(
        coords=new_coords,
        pdb_info=new_pdb_info,
        block_coord_offset=pick("block_coord_offset"),
        block_type_ind=types,
    )
    if (
        best_pose_stack.inter_residue_connections
        is not candidate_pose_stack.inter_residue_connections
    ):
        conns = pick("inter_residue_connections")
        updates["inter_residue_connections"] = conns
        updates["inter_block_bondsep"] = InterBlockBondsep.from_pbt(
            best_pose_stack.packed_block_types,
            types,
            conns,
            device=best_pose_stack.device,
        )
    with backend.device_scope(best_pose_stack.device):
        return attr.evolve(best_pose_stack, **updates)


def select_better_scores(best, candidate, better):
    from tmol_core.runtime import backend_for_array

    backend = backend_for_array(best)
    return backend.where(better, candidate, backend.detach(best))


def _resolve_graph_mode(cuda_graph: bool | None, pose_stack: Any) -> bool:
    from tmol_core.runtime import backend_for_pose

    be = backend_for_pose(pose_stack)
    return (
        be.device_kind(pose_stack.device) == "cuda"
        if cuda_graph is None
        else cuda_graph
    )


class CartesianRelaxMinimizer:
    """FastRelax minimization of atom coordinates across PyTorch and JAX."""

    def __init__(
        self,
        move_map: Any = None,
        *,
        max_iter: int | None = None,
        cuda_graph: bool | None = None,
        **options: Any,
    ):
        from tmol_core.kinematics.move_map import CartesianMoveMap

        if move_map is None:
            move_map = CartesianMoveMap()
        validate_relax_move_map(
            move_map,
            CartesianMoveMap,
            "CartesianRelaxMinimizer",
            "; use KinematicRelaxMinimizer for a MoveMap",
        )
        self.move_map = move_map
        self.cuda_graph = cuda_graph
        self.max_iter = max_iter
        self.options = options
        self._minimizer: Any = None

    @property
    def minimizer(self) -> Any:
        """Lazily materialized backend minimizer (reusable CartesianMinimizer on Torch)."""
        if self._minimizer is None:
            from tmol.optimization._minimizers import CartesianMinimizer

            self._minimizer = CartesianMinimizer()
        return self._minimizer

    @minimizer.setter
    def minimizer(self, value: Any) -> None:
        self._minimizer = value

    def release_retained_state(self) -> None:
        """Release scorer and optimizer storage between relax stages."""
        if self._minimizer is not None and hasattr(
            self._minimizer, "release_retained_state"
        ):
            self._minimizer.release_retained_state()

    def __call__(
        self,
        pose_stack: Any,
        sfxn: Any,
        *,
        rtol: float | None = None,
        verbose: bool = False,
    ) -> Any:
        from tmol_core.runtime import backend_for_pose

        if backend_for_pose(pose_stack).name == "jax":
            from tmol_jax.optimization import run_cart_min

            options = dict(self.options)
            if self.max_iter is not None:
                options.setdefault("max_iter", self.max_iter)
            if (
                options.get("optimizer", "armijo") != "strong_wolfe"
                and rtol is not None
            ):
                conv = dict(options.pop("optimizer_kwargs", {}) or {})
                conv["rtol"] = rtol
                options["optimizer_kwargs"] = conv
            return run_cart_min(
                pose_stack,
                sfxn,
                self.move_map.coord_mask,
                verbose=verbose,
                cuda_graph=self.cuda_graph,
                **options,
            )
        optimizer_kwargs: dict[str, object] = {"verbose": verbose}
        if rtol is not None:
            optimizer_kwargs["rtol"] = rtol
        if self.max_iter is not None:
            optimizer_kwargs["max_iter"] = self.max_iter
        runner = self.minimizer
        runner.cuda_graph = _resolve_graph_mode(self.cuda_graph, pose_stack)
        return runner(
            pose_stack,
            sfxn,
            coord_mask=self.move_map.coord_mask,
            verbose=verbose,
            optimizer_kwargs=optimizer_kwargs,
        )


class KinematicRelaxMinimizer:
    """FastRelax minimization of kinematic DOFs (torsions and jumps)."""

    def __init__(
        self,
        fold_forest: Any = None,
        move_map: Any = None,
        *,
        cuda_graph: bool | None = None,
        **options: Any,
    ):
        from tmol_core.kinematics.move_map import MoveMap as CoreMoveMap

        if move_map is not None:
            validate_relax_move_map(
                move_map,
                CoreMoveMap,
                "KinematicRelaxMinimizer",
                "; use CartesianRelaxMinimizer for a CartesianMoveMap",
            )
        self.move_map = move_map
        self.fold_forest = fold_forest
        self.cuda_graph = cuda_graph
        self.options = options
        self._minimizer: Any = None

    @property
    def minimizer(self) -> Any:
        """Lazily materialized backend minimizer (reusable KinematicMinimizer on Torch)."""
        if self._minimizer is None:
            from tmol.optimization._minimizers import KinematicMinimizer

            self._minimizer = KinematicMinimizer()
        return self._minimizer

    @minimizer.setter
    def minimizer(self, value: Any) -> None:
        self._minimizer = value

    def release_retained_state(self) -> None:
        """Release scorer and optimizer storage between relax stages."""
        if self._minimizer is not None and hasattr(
            self._minimizer, "release_retained_state"
        ):
            self._minimizer.release_retained_state()

    def __call__(
        self,
        pose_stack: Any,
        sfxn: Any,
        *,
        rtol: float | None = None,
        verbose: bool = False,
    ) -> Any:
        from tmol_core.kinematics.fold_forest import FoldForest
        from tmol_core.runtime import backend_for_pose

        if backend_for_pose(pose_stack).name == "jax":
            from tmol_jax.kinematics import MoveMap as JaxMoveMap
            from tmol_jax.optimization import run_kin_min

            move_map, fold_forest = default_kinematic_relax_args(
                pose_stack, self.move_map, self.fold_forest, JaxMoveMap, FoldForest
            )
            options = dict(self.options)
            if options.get("optimizer", "armijo") != "strong_wolfe":
                conv = {
                    **KINEMATIC_RELAX_LBFGS_OPTIONS,
                    **(options.pop("optimizer_kwargs", {}) or {}),
                }
                if rtol is not None:
                    conv["rtol"] = rtol
                options["optimizer_kwargs"] = conv
            return run_kin_min(
                pose_stack,
                sfxn,
                fold_forest,
                move_map,
                verbose=verbose,
                cuda_graph=self.cuda_graph,
                **options,
            )
        from tmol.kinematics._kinematics import MoveMap as TorchMoveMap

        move_map, fold_forest = default_kinematic_relax_args(
            pose_stack, self.move_map, self.fold_forest, TorchMoveMap, FoldForest
        )
        runner = self.minimizer
        runner.cuda_graph = _resolve_graph_mode(self.cuda_graph, pose_stack)
        options = dict(KINEMATIC_RELAX_LBFGS_OPTIONS, verbose=verbose)
        if rtol is not None:
            options["rtol"] = rtol
        return runner(
            pose_stack,
            sfxn,
            fold_forest,
            move_map,
            verbose=verbose,
            optimizer_kwargs=options,
        )
