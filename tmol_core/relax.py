"""Mature FastRelax schedule and protocol; frontends supply execution only."""

from __future__ import annotations

import inspect
import numbers
import time
import warnings
from math import pi
from typing import Any, Protocol, TypeVar
from collections.abc import Sequence

from tmol_core.pack.task import PackerPalette, PackerTask
from tmol_core.cache import PoseTopologySignature
from tmol_core.runtime import backend_for_pose, get_runtime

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
        "min_rtol": 0.01,
    },
    {
        "fa_rep_pack_frac": 0.265,
        "fa_rep_min_frac": 0.280,
        "min_rtol": 0.01,
    },
    {
        "fa_rep_pack_frac": 0.559,
        "fa_rep_min_frac": 0.581,
        "min_rtol": 0.01,
    },
    {
        "fa_rep_pack_frac": 1.000,
        "fa_rep_min_frac": 1.000,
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

        If ramping, ramp constraint fractions down from 1.0 to 0.0 over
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
                0.0
                if not constrain
                else (
                    constraint_fraction(i)
                    if "cst_frac" not in entry
                    else float(entry["cst_frac"])
                )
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


def _prepare_relax_schedule(
    sfxn,
    execution,
    schedule,
    num_repeats,
    ramp_constraints,
) -> tuple[list[tuple[float, float, float, float | None]], float, float]:
    if (
        isinstance(num_repeats, bool)
        or not isinstance(num_repeats, numbers.Integral)
        or num_repeats < 0
    ):
        raise ValueError(f"num_repeats must be a non-negative int, got {num_repeats!r}")
    if schedule is None:
        schedule = DEFAULT_RELAX_SCHEDULE

    score_type = sfxn._score_type
    read_weights = getattr(execution, "read_initial_weights", None)
    if read_weights is not None:
        constraint_weight_start, fa_rep_start = read_weights(sfxn)
    else:
        constraint_weight_start = float(sfxn.get_weight(score_type.constraint))
        fa_rep_start = float(sfxn.get_weight(score_type.fa_ljrep))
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
            stacklevel=3,
        )
    return steps, constraint_weight_start, fa_rep_start


def _accept_repeat_candidate(
    sfxn,
    best_ps,
    best_score,
    ps,
    candidate_score,
    accept_scorer,
    accept_scorer_refs,
    verbose,
    *,
    is_default_accept: bool,
):
    if is_default_accept and candidate_score is not None:
        return accept_best(
            sfxn, best_ps, best_score, ps, verbose, candidate_score=candidate_score
        )
    reusable_scorer = (
        accept_scorer
        if is_default_accept
        and accept_scorer is not None
        and accept_scorer_refs is not None
        and accept_scorer_refs.matches(ps, check_values=True)
        else None
    )
    if reusable_scorer is not None:
        return accept_best(
            sfxn, best_ps, best_score, ps, verbose, scorer=reusable_scorer
        )
    return accept_best(sfxn, best_ps, best_score, ps, verbose)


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
):
    """Run the shared schedule, releasing stage state and accepting per pose."""
    steps, constraint_weight_start, fa_rep_start = _prepare_relax_schedule(
        sfxn, execution, schedule, num_repeats, ramp_constraints
    )
    if num_repeats == 0:
        return pose_stack.clone_sharing_topology()

    can_cache_task = task_operations is None and (
        packer_palette is None or type(packer_palette) is PackerPalette
    )
    if task_operations is None:
        task_operations = [default_relax_task_operation(pose_stack, sfxn)]

    best_ps = pose_stack.clone_sharing_topology()
    accept_scorer = sfxn.render_whole_pose_scoring_module(best_ps)
    accept_scorer_refs = PoseTopologySignature.from_pose(best_ps)
    best_score = accept_scorer(best_ps.coords)
    if release_between_stages:
        accept_scorer = None
        accept_scorer_refs = None

    if minimizer is None:
        minimizer = CartesianRelaxMinimizer()
    if packer_palette is None:
        packer_palette = PackerPalette()

    backend = backend_for_pose(best_ps)
    ps = best_ps
    # Ramps can change both weights and active terms. Keep acceptance and
    # concurrent callers on the original objective throughout, while retaining
    # zero-weight terms on the private stage copy so minimizer plans and CUDA
    # graphs survive weight ramps to zero.
    stage_sfxn = sfxn.clone()
    stage_sfxn._retain_zero_weight_terms = True
    init_stage_weights = getattr(execution, "init_stage_weights", None)
    if init_stage_weights is not None:
        init_stage_weights(stage_sfxn, constraint_weight_start, fa_rep_start)
    cached_task = None
    cached_task_refs = None
    score_with_minimizer = getattr(execution, "score_with_minimizer", None)
    for repeat_idx in range(num_repeats):
        candidate_score = None
        is_default_step = relax_pack_min_step is _DEFAULT_RELAX_PACK_MIN_STEP
        is_default_accept = accept_best is _DEFAULT_ACCEPT_BEST
        for step_idx, (pack_frac, min_frac, cst_frac, min_rtol) in enumerate(steps):
            step_extra: dict[str, Any] = {}
            if is_default_step:
                if can_cache_task:
                    if (
                        cached_task is None
                        or cached_task_refs is None
                        or not cached_task_refs.matches(ps, check_values=False)
                    ):
                        cached_task = PackerTask(ps, packer_palette)
                        for op in task_operations:
                            op(cached_task)
                        cached_task_refs = PoseTopologySignature.from_pose(ps)
                    step_extra["task"] = cached_task
                if (
                    step_idx + 1 == len(steps)
                    and is_default_accept
                    and score_with_minimizer is not None
                ):

                    def _capture_candidate_score(minimized_pose):
                        nonlocal candidate_score
                        candidate_score = score_with_minimizer(
                            sfxn,
                            stage_sfxn,
                            minimizer,
                            minimized_pose,
                            release_between_stages=release_between_stages,
                        )

                    step_extra["on_minimized"] = _capture_candidate_score
            ps = relax_pack_min_step(
                execution=execution,
                pose_stack=ps,
                sfxn=stage_sfxn,
                packer_palette=packer_palette,
                fa_rep_pack_weight=pack_frac * fa_rep_start,
                fa_rep_min_weight=min_frac * fa_rep_start,
                cst_weight=cst_frac * constraint_weight_start,
                task_operations=task_operations,
                minimizer=minimizer,
                min_rtol=min_rtol,
                verbose=verbose,
                release_between_stages=release_between_stages,
                **step_extra,
            )
        best_ps, best_score = _accept_repeat_candidate(
            sfxn,
            best_ps,
            best_score,
            ps,
            candidate_score,
            accept_scorer,
            accept_scorer_refs,
            verbose,
            is_default_accept=is_default_accept,
        )
        if repeat_idx + 1 < num_repeats and backend.is_mutable:
            ps = best_ps.replace(coords=backend.clone(backend.detach(best_ps.coords)))
        else:
            ps = best_ps
    return ps


def _set_stage_weight(execution, sfxn, channel, weight) -> None:
    setter = getattr(execution, "set_stage_weight", None)
    if setter is not None:
        setter(sfxn, channel, weight)
    else:
        sfxn.set_weight(channel, weight)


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
    task=None,
    on_minimized=None,
):
    """Pack then minimize with the mature stage weights and lifetime hooks."""
    if verbose:
        execution.synchronize(pose_stack)
        start_time = time.perf_counter()
    score_type = sfxn._score_type
    if task is None:
        task = PackerTask(pose_stack, packer_palette)
        for op in task_operations:
            op(task)

    _set_stage_weight(execution, sfxn, score_type.fa_ljrep, fa_rep_pack_weight)
    _set_stage_weight(execution, sfxn, score_type.constraint, cst_weight)
    if verbose:
        print(
            f"packing with fa_rep of {fa_rep_pack_weight: .2f} and constraint weight of {cst_weight: .2f}"
        )
        execution.synchronize(pose_stack)
        end_time1 = time.perf_counter()
    packed_pose_stack = execution.pack(pose_stack, sfxn, task, verbose)

    _set_stage_weight(execution, sfxn, score_type.fa_ljrep, fa_rep_min_weight)
    if verbose:
        print(
            f"minimizing with fa_rep of {fa_rep_min_weight: .2f} and constraint weight of {cst_weight: .2f}"
        )
        execution.synchronize(packed_pose_stack)
        end_time2 = time.perf_counter()
    stage_kwargs = {} if min_rtol is None else {"rtol": min_rtol}
    minimized_pose_stack = minimizer(
        packed_pose_stack,
        sfxn,
        verbose=verbose,
        **stage_kwargs,
    )
    if on_minimized is not None:
        on_minimized(minimized_pose_stack)
    # Releasing costs a network construction and, with cuda_graph, a capture at
    # every stage; retaining costs the scorer and L-BFGS history through the
    # next packing phase. Large systems are bound by the second -- it is why
    # this release exists -- and small ones by the first.
    if release_between_stages:
        release_retained_state = getattr(minimizer, "release_retained_state", None)
        if release_retained_state is not None:
            release_retained_state()
    if verbose:
        execution.synchronize(minimized_pose_stack)
        end_time3 = time.perf_counter()
        print(
            f"pack-min {end_time3 - start_time: .2f} task-init {end_time1 - start_time: .2f}"
            + f" packing {end_time2 - end_time1: .2f} min {end_time3 - end_time2: .2f}"
        )

    return minimized_pose_stack


_DEFAULT_RELAX_PACK_MIN_STEP = relax_pack_min_step


def accept_best(
    sfxn,
    best_pose_stack,
    best_pose_score,
    candidate_pose_stack,
    verbose=False,
    *,
    scorer=None,
    candidate_score=None,
):
    """Compare the rendered objective and accept independently for each pose."""
    if candidate_score is None:
        if scorer is None:
            scorer = sfxn.render_whole_pose_scoring_module(candidate_pose_stack)
        candidate_score = scorer(candidate_pose_stack.coords)
    better = candidate_score < best_pose_score
    backend = backend_for_pose(best_pose_stack)
    # When topology and host PDB metadata are identical and logging is off,
    # merge per-pose winners purely on-device with zero host-device syncs.
    if (
        not verbose
        and best_pose_stack.packed_block_types
        is candidate_pose_stack.packed_block_types
        and best_pose_stack.pdb_info is candidate_pose_stack.pdb_info
        and best_pose_stack.constraint_set is candidate_pose_stack.constraint_set
        and best_pose_stack.block_type_ind is candidate_pose_stack.block_type_ind
        and best_pose_stack.block_coord_offset
        is candidate_pose_stack.block_coord_offset
        and best_pose_stack.inter_residue_connections
        is candidate_pose_stack.inter_residue_connections
        and best_pose_stack.inter_block_bondsep
        is candidate_pose_stack.inter_block_bondsep
        and best_pose_stack.coords.shape == candidate_pose_stack.coords.shape
    ):
        new_score = backend.where(
            better, candidate_score, backend.detach(best_pose_score)
        )
        coord_mask = better.reshape((-1, 1, 1))
        new_coords = backend.where(
            coord_mask,
            candidate_pose_stack.coords,
            backend.detach(best_pose_stack.coords),
        )
        with backend.device_scope(best_pose_stack.device):
            return best_pose_stack.replace(coords=new_coords), new_score
    # Pose metadata needs the host mask too. Transfer it just once per repeat.
    better_np = backend.to_numpy(better)
    if not better_np.any():
        return best_pose_stack, best_pose_score
    if verbose:
        print("accepting new best scores")
        print(f" old best score: {best_pose_score[better]}")
        print(f" new best score: {candidate_score[better]}")
    return (
        _select_better_pose(best_pose_stack, candidate_pose_stack, better, better_np),
        backend.where(better, candidate_score, backend.detach(best_pose_score)),
    )


_DEFAULT_ACCEPT_BEST = accept_best


def _has_conjugation_connections(pose_stack) -> bool:
    """Return whether the palette defines any non-polymer kinematic connection."""
    for bt in pose_stack.packed_block_types.active_block_types:
        polymer_ports = (bt.down_connection_ind, bt.up_connection_ind)
        for ind, conn in enumerate(bt.connections):
            if conn.kinematic and ind not in polymer_ports:
                return True
    return False


def default_relax_task_operation(pose_stack, sfxn):
    """Repack with protein, current, nucleic acid and covalent group samplers."""
    from tmol_core.pack.samplers import IncludeCurrentSampler, SidechainSampler

    backend = backend_for_pose(pose_stack)
    samplers = [
        SidechainSampler.from_database(sfxn.param_db, device=pose_stack.device),
        IncludeCurrentSampler(),
    ]
    if has_nucleic_acid_blocks(pose_stack):
        samplers.append(backend.na_sampler(sfxn.param_db, device=pose_stack.device))
    has_conjugated = _has_conjugation_connections(pose_stack)

    def apply(task):
        task.restrict_to_repacking()
        for sampler in samplers:
            task.add_conformer_sampler(sampler)
        if has_conjugated:
            backend.add_conjugated_group_sampler(task, pose_stack)

    return apply


def has_nucleic_acid_blocks(pose) -> bool:
    """Return whether ``pose``'s palette includes DNA or RNA block types."""
    return any(
        bt.properties.polymer.backbone_type in ("dna", "rna")
        for bt in pose.packed_block_types.active_block_types
    )


def validate_relax_move_map(move_map, expected_cls, owner_name: str, alt_msg: str):
    if not isinstance(move_map, expected_cls):
        raise TypeError(
            f"{owner_name} needs a {expected_cls.__name__}, got "
            f"{type(move_map).__name__}{alt_msg}"
        )


def _select_better_pose(best_pose_stack, candidate_pose_stack, better_mask, better_np):
    """Merge per-pose improved conformations across Torch or JAX PoseStacks."""
    import attr

    from tmol_core.pose.bond_separation import InterBlockBondsep

    if (
        best_pose_stack.packed_block_types
        is not candidate_pose_stack.packed_block_types
    ):
        raise ValueError("FastRelax candidates must share their chemistry palette")
    if (best_pose_stack.pdb_info is None) != (candidate_pose_stack.pdb_info is None):
        raise ValueError("FastRelax candidates have incompatible pose metadata")
    backend = backend_for_pose(best_pose_stack)
    if not backend.is_mutable and better_np.all():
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


def _filter_optimizer_defaults(
    optimizer_cls: Any, defaults: dict[str, Any]
) -> dict[str, Any]:
    if optimizer_cls is None or not defaults:
        return dict(defaults)
    try:
        params = inspect.signature(optimizer_cls).parameters
    except (TypeError, ValueError):
        return dict(defaults)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(defaults)
    return {
        k: v
        for k, v in defaults.items()
        if k in params and params[k].kind is not inspect.Parameter.POSITIONAL_ONLY
    }


def _resolve_graph_mode(cuda_graph: bool | None, pose_stack: Any) -> bool:
    be = backend_for_pose(pose_stack)
    return (
        be.device_kind(pose_stack.device) == "cuda"
        if cuda_graph is None
        else cuda_graph
    )


class _RelaxMinimizer:
    _optimizer_defaults: dict[str, Any] = {}

    def __init__(self, move_map: Any, cuda_graph: bool | None, options: dict[str, Any]):
        self.move_map = move_map
        self.cuda_graph = cuda_graph
        self.options = options
        self._minimizer: Any = None

    @property
    def minimizer(self) -> Any:
        """Reuse the backend minimizer across relax stages."""
        return self._minimizer_for()

    def _minimizer_for(self, runtime=None):
        if self._minimizer is None:
            self._minimizer = self._create_minimizer(
                get_runtime() if runtime is None else runtime
            )
        return self._minimizer

    def _create_minimizer(self, runtime: Any) -> Any:
        raise NotImplementedError

    @minimizer.setter
    def minimizer(self, value: Any) -> None:
        self._minimizer = value

    def _stage_options(self, rtol):
        options = self.options.copy()
        if options.get("optimizer") != "strong_wolfe":
            defaults = dict(self._optimizer_defaults)
            if rtol is not None:
                defaults["rtol"] = rtol
            defaults = _filter_optimizer_defaults(
                options.get("optimizer_cls"), defaults
            )
            settings = {**defaults, **(options.get("optimizer_kwargs") or {})}
            if rtol is not None and "rtol" in defaults:
                settings["rtol"] = rtol
            options["optimizer_kwargs"] = settings
        return options

    def release_retained_state(self) -> None:
        """Release scorer and optimizer storage between relax stages."""
        if self._minimizer is not None and hasattr(
            self._minimizer, "release_retained_state"
        ):
            self._minimizer.release_retained_state()


class CartesianRelaxMinimizer(_RelaxMinimizer):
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
        super().__init__(move_map, cuda_graph, options)
        self.max_iter = max_iter

    def _create_minimizer(self, runtime: Any) -> Any:
        return runtime.create_cartesian_minimizer()

    def __call__(
        self,
        pose_stack: Any,
        sfxn: Any,
        *,
        rtol: float | None = None,
        verbose: bool = False,
    ) -> Any:
        options = self._stage_options(rtol)
        if self.max_iter is not None:
            options["max_iter"] = self.max_iter
        return backend_for_pose(pose_stack).run_relax_min(
            self, pose_stack, sfxn, self.move_map.coord_mask, verbose=verbose, **options
        )


class KinematicRelaxMinimizer(_RelaxMinimizer):
    """FastRelax minimization of kinematic DOFs (torsions and jumps)."""

    _optimizer_defaults = KINEMATIC_RELAX_LBFGS_OPTIONS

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
        super().__init__(move_map, cuda_graph, options)
        self.fold_forest = fold_forest
        self._default_topo_refs = None
        self._default_move_map = None
        self._default_fold_forest = None

    def _create_minimizer(self, runtime: Any) -> Any:
        return runtime.create_kinematic_minimizer()

    def release_retained_state(self) -> None:
        """Release scorer, optimizer, and cached default topology state."""
        super().release_retained_state()
        self._default_topo_refs = None
        self._default_move_map = None
        self._default_fold_forest = None

    def __call__(
        self,
        pose_stack: Any,
        sfxn: Any,
        *,
        rtol: float | None = None,
        verbose: bool = False,
    ) -> Any:
        from tmol_core.kinematics.fold_forest import FoldForest

        runtime = backend_for_pose(pose_stack)
        need_mm = self.move_map is None
        need_ff = self.fold_forest is None
        if (
            (need_mm or need_ff)
            and self._default_topo_refs is not None
            and self._default_topo_refs.matches(pose_stack)
        ):
            move_map = self._default_move_map if need_mm else self.move_map
            fold_forest = self._default_fold_forest if need_ff else self.fold_forest
        else:
            move_map = self.move_map
            if move_map is None:
                move_map = runtime.move_map_from_pose(pose_stack)
                move_map.move_all_mc = True
                move_map.move_all_sc = True
                move_map.move_all_jumps = True
            fold_forest = self.fold_forest
            if fold_forest is None:
                fold_forest = FoldForest.reasonable_fold_forest(pose_stack)
            if need_mm or need_ff:
                self._default_topo_refs = PoseTopologySignature.from_pose(pose_stack)
                self._default_move_map = move_map if need_mm else None
                self._default_fold_forest = fold_forest if need_ff else None
        return runtime.run_relax_min(
            self,
            pose_stack,
            sfxn,
            fold_forest,
            move_map,
            verbose=verbose,
            **self._stage_options(rtol),
        )
