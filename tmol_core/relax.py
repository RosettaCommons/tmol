"""Mature FastRelax schedule and protocol; frontends supply execution only."""

from __future__ import annotations

from collections.abc import Sequence
import inspect
from math import pi
import numbers
import time
from typing import Any, Protocol, TypeVar
import warnings

from tmol_core.cache import PoseTopologySignature
from tmol_core.pack.task import PackerPalette, PackerTask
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

# Jack Maguire's tuned MonomerRelax2019 schedule.
DEFAULT_RELAX_SCHEDULE = [
    dict(fa_rep_pack_frac=p, fa_rep_min_frac=m, min_rtol=r)
    for p, m, r in (
        (0.040, 0.051, 0.01),
        (0.265, 0.280, 0.01),
        (0.559, 0.581, 0.01),
        (1.0, 1.0, 5e-4),
    )
]

KINEMATIC_RELAX_LBFGS_OPTIONS = {
    "rtol": 0.01,
    "atol": None,
    "patience": 1,
    "gradtol": 180.0 / pi,
}

_SAME_TOPO_FIELDS = tuple(
    "packed_block_types pdb_info constraint_set block_type_ind block_coord_offset "
    "inter_residue_connections inter_block_bondsep".split()
)


def _normalize_schedule(
    schedule: Sequence[RelaxScheduleEntry],
    constrain: bool = False,
    ramp_constraints: bool = False,
) -> list[tuple[float, float, float, float | None]]:
    """Return pack, minimize and constraint fractions plus rtol for each step."""

    def _cst(i: int) -> float:
        if not constrain:
            return 0.0
        if not ramp_constraints:
            return 1.0
        n = len(schedule)
        return 0.0 if i > n // 2 else 1 - i / (n / 2)

    out = []
    for i, e in enumerate(schedule):
        if isinstance(e, dict):
            p, m = float(e["fa_rep_pack_frac"]), float(e["fa_rep_min_frac"])
            c = float(e["cst_frac"]) if constrain and "cst_frac" in e else _cst(i)
            r = e.get("min_rtol")
            out.append((p, m, c, None if r is None else float(r)))
        elif isinstance(e, (int, float)):
            c = _cst(i)
            out.append((float(e), float(e), c, None))
        else:
            raise ValueError(
                "Schedule entry must be a number or a dict with keys 'fa_rep_pack_frac',"
                f" 'fa_rep_min_frac', and optionally 'cst_frac' and 'min_rtol', got {type(e)}"
            )
    return out


def _prepare_relax_schedule(sfxn, execution, schedule, num_repeats, ramp_constraints):
    if (
        isinstance(num_repeats, bool)
        or not isinstance(num_repeats, numbers.Integral)
        or num_repeats < 0
    ):
        raise ValueError(f"num_repeats must be a non-negative int, got {num_repeats!r}")
    sched, st = (
        DEFAULT_RELAX_SCHEDULE if schedule is None else schedule
    ), sfxn._score_type
    rw = getattr(execution, "read_initial_weights", None)
    cst, rep = (
        rw(sfxn)
        if rw is not None
        else (
            float(sfxn.get_weight(st.constraint)),
            float(sfxn.get_weight(st.fa_ljrep)),
        )
    )
    use_constraints = cst != 0
    if not use_constraints and ramp_constraints:
        print(
            "Warning: ramp_constraints is True but sfxn's 'constraint' weight is 0; no constraints will be used."
        )
    steps = _normalize_schedule(
        sched, use_constraints, True if ramp_constraints is None else ramp_constraints
    )
    if not steps:
        raise ValueError("Relax schedule must contain at least one step.")
    if abs(steps[-1][1] - 1.0) > 1e-6:
        warnings.warn(
            f"Final schedule step has fa_rep min fraction {steps[-1][1]:.4f}, not 1.0!",
            stacklevel=3,
        )
    return steps, cst, rep


def _make_task(pose, palette, operations):
    task = PackerTask(pose, palette)
    for op in operations:
        op(task)
    return task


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
    steps, cst_start, fa_rep_start = _prepare_relax_schedule(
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
    scorer = sfxn.render_whole_pose_scoring_module(best_ps)
    scorer_refs = (
        None if release_between_stages else PoseTopologySignature.from_pose(best_ps)
    )
    best_score = scorer(best_ps.coords)
    if release_between_stages:
        scorer = None
    minimizer = CartesianRelaxMinimizer() if minimizer is None else minimizer
    packer_palette = PackerPalette() if packer_palette is None else packer_palette

    backend, ps = backend_for_pose(best_ps), best_ps
    stage_sfxn = sfxn.clone()
    stage_sfxn._retain_zero_weight_terms = True
    if (init_w := getattr(execution, "init_stage_weights", None)) is not None:
        init_w(stage_sfxn, cst_start, fa_rep_start)
    cached_task = cached_refs = None
    score_with_min = getattr(execution, "score_with_minimizer", None)

    def capture_score(minimized_pose):
        nonlocal cand_score
        cand_score = score_with_min(
            sfxn,
            stage_sfxn,
            minimizer,
            minimized_pose,
            release_between_stages=release_between_stages,
        )

    for rep in range(num_repeats):
        cand_score = None
        def_step = relax_pack_min_step is _DEFAULT_RELAX_PACK_MIN_STEP
        def_acc = accept_best is _DEFAULT_ACCEPT_BEST
        for idx, (p_frac, m_frac, c_frac, min_rtol) in enumerate(steps):
            extra: dict[str, Any] = {}
            if def_step and can_cache_task:
                if cached_refs is None or not cached_refs.matches(
                    ps, check_values=False
                ):
                    cached_task = _make_task(ps, packer_palette, task_operations)
                    cached_refs = PoseTopologySignature.from_pose(ps)
                extra["task"] = cached_task
            if (
                def_step
                and def_acc
                and idx + 1 == len(steps)
                and score_with_min is not None
            ):
                extra["on_minimized"] = capture_score
            ps = relax_pack_min_step(
                execution=execution,
                pose_stack=ps,
                sfxn=stage_sfxn,
                packer_palette=packer_palette,
                fa_rep_pack_weight=p_frac * fa_rep_start,
                fa_rep_min_weight=m_frac * fa_rep_start,
                cst_weight=c_frac * cst_start,
                task_operations=task_operations,
                minimizer=minimizer,
                min_rtol=min_rtol,
                verbose=verbose,
                release_between_stages=release_between_stages,
                **extra,
            )
        acc_extra = {}
        if def_acc and cand_score is not None:
            acc_extra["candidate_score"] = cand_score
        elif (
            def_acc
            and scorer_refs is not None
            and scorer_refs.matches(ps, check_values=True)
        ):
            acc_extra["scorer"] = scorer
        best_ps, best_score = accept_best(
            sfxn, best_ps, best_score, ps, verbose, **acc_extra
        )
        del acc_extra
        ps = (
            best_ps.replace(coords=backend.clone(backend.detach(best_ps.coords)))
            if rep + 1 < num_repeats and backend.is_mutable
            else best_ps
        )
    return ps


def _set_stage_weight(execution, sfxn, channel, weight) -> None:
    setter = getattr(execution, "set_stage_weight", None)
    (
        setter(sfxn, channel, weight)
        if setter is not None
        else sfxn.set_weight(channel, weight)
    )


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

    def mark(pose):
        execution.synchronize(pose)
        return time.perf_counter()

    if verbose:
        t0 = mark(pose_stack)
    st = sfxn._score_type
    if task is None:
        task = _make_task(pose_stack, packer_palette, task_operations)
    _set_stage_weight(execution, sfxn, st.fa_ljrep, fa_rep_pack_weight)
    _set_stage_weight(execution, sfxn, st.constraint, cst_weight)
    if verbose:
        print(
            f"packing with fa_rep of {fa_rep_pack_weight: .2f} and constraint weight of {cst_weight: .2f}"
        )
        t1 = mark(pose_stack)
    packed = execution.pack(pose_stack, sfxn, task, verbose)
    _set_stage_weight(execution, sfxn, st.fa_ljrep, fa_rep_min_weight)
    if verbose:
        print(
            f"minimizing with fa_rep of {fa_rep_min_weight: .2f} and constraint weight of {cst_weight: .2f}"
        )
        t2 = mark(packed)
    kw = {} if min_rtol is None else {"rtol": min_rtol}
    minimized = minimizer(packed, sfxn, verbose=verbose, **kw)
    if on_minimized is not None:
        on_minimized(minimized)
    if (
        release_between_stages
        and (rel := getattr(minimizer, "release_retained_state", None)) is not None
    ):
        rel()
    if verbose:
        t3 = mark(minimized)
        print(
            f"pack-min {t3 - t0: .2f} task-init {t1 - t0: .2f} packing {t2 - t1: .2f} min {t3 - t2: .2f}"
        )
    return minimized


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
    best, cand = best_pose_stack, candidate_pose_stack
    if candidate_score is None:
        scorer = (
            sfxn.render_whole_pose_scoring_module(cand) if scorer is None else scorer
        )
        candidate_score = scorer(cand.coords)
    be = backend_for_pose(best)
    better = be.isfinite(candidate_score) & (
        ~be.isfinite(best_pose_score) | (candidate_score < best_pose_score)
    )
    if (
        not verbose
        and all(getattr(best, k) is getattr(cand, k) for k in _SAME_TOPO_FIELDS)
        and best.coords.shape == cand.coords.shape
    ):
        new_score = be.where(better, candidate_score, be.detach(best_pose_score))
        new_coords = be.where(
            better.reshape((-1, 1, 1)), cand.coords, be.detach(best.coords)
        )
        with be.device_scope(best.device):
            return best.replace(coords=new_coords), new_score
    better_np = be.to_numpy(better)
    if not better_np.any():
        return best, best_pose_score
    if verbose:
        print(
            f"accepting new best scores\n"
            f" old best score: {best_pose_score[better]}\n"
            f" new best score: {candidate_score[better]}"
        )
    return (
        _select_better_pose(best, cand, better, better_np),
        be.where(better, candidate_score, be.detach(best_pose_score)),
    )


_DEFAULT_ACCEPT_BEST = accept_best


def default_relax_task_operation(pose_stack, sfxn):
    """Repack with protein, current, nucleic acid and covalent group samplers."""
    from tmol_core.pack.samplers import IncludeCurrentSampler, SidechainSampler

    be = backend_for_pose(pose_stack)
    samplers = [
        SidechainSampler.from_database(sfxn.param_db, device=pose_stack.device),
        IncludeCurrentSampler(),
    ]
    if has_nucleic_acid_blocks(pose_stack):
        samplers.append(be.na_sampler(sfxn.param_db, device=pose_stack.device))
    has_conj = any(
        c.kinematic and i not in ports
        for bt in pose_stack.packed_block_types.active_block_types
        for ports in ((bt.down_connection_ind, bt.up_connection_ind),)
        for i, c in enumerate(bt.connections)
    )

    def apply(task):
        task.restrict_to_repacking()
        for sampler in samplers:
            task.add_conformer_sampler(sampler)
        if has_conj:
            be.add_conjugated_group_sampler(task, pose_stack)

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
            f"{owner_name} needs a {expected_cls.__name__}, got {type(move_map).__name__}{alt_msg}"
        )


def _select_better_pose(best, cand, better_mask, better_np):
    import attr
    from tmol_core.pose.bond_separation import InterBlockBondsep

    if best.packed_block_types is not cand.packed_block_types:
        raise ValueError("FastRelax candidates must share their chemistry palette")
    if (best.pdb_info is None) != (cand.pdb_info is None):
        raise ValueError("FastRelax candidates have incompatible pose metadata")
    be = backend_for_pose(best)
    if not be.is_mutable and better_np.all():
        return cand

    def pick(name: str):
        l, r = getattr(best, name), getattr(cand, name)
        if name == "coords" and l.shape[1] != r.shape[1]:
            w = max(l.shape[1], r.shape[1])
            l = be.pad(l, ((0, 0), (0, w - l.shape[1]), (0, 0)))
            r = be.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)))
        return be.where(
            better_mask.reshape((-1,) + (1,) * (l.ndim - 1)), r, be.detach(l)
        )

    coords = pick("coords")
    pdb_info = best.pdb_info
    if pdb_info is not None:
        pdb_info = pdb_info.select_poses_from(
            cand.pdb_info, better_np, atom_width=coords.shape[1]
        )
    types = pick("block_type_ind")
    updates = dict(
        coords=coords,
        pdb_info=pdb_info,
        block_coord_offset=pick("block_coord_offset"),
        block_type_ind=types,
    )
    if best.inter_residue_connections is not cand.inter_residue_connections:
        conns = pick("inter_residue_connections")
        updates["inter_residue_connections"] = conns
        updates["inter_block_bondsep"] = InterBlockBondsep.from_pbt(
            best.packed_block_types, types, conns, device=best.device
        )
    with be.device_scope(best.device):
        return attr.evolve(best, **updates)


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
    if cuda_graph is None:
        return be.device_kind(pose_stack.device) == "cuda"
    return cuda_graph


class _RelaxMinimizer:
    _optimizer_defaults: dict[str, Any] = {}

    def __init__(self, move_map: Any, cuda_graph: bool | None, options: dict[str, Any]):
        self.move_map, self.cuda_graph, self.options, self._minimizer = (
            move_map,
            cuda_graph,
            options,
            None,
        )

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
        opts = self.options.copy()
        if opts.get("optimizer") != "strong_wolfe":
            defs = dict(self._optimizer_defaults)
            if rtol is not None:
                defs["rtol"] = rtol
            defs = _filter_optimizer_defaults(opts.get("optimizer_cls"), defs)
            settings = {**defs, **(opts.get("optimizer_kwargs") or {})}
            if rtol is not None and "rtol" in defs:
                settings["rtol"] = rtol
            opts["optimizer_kwargs"] = settings
        return opts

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

        mm = CartesianMoveMap() if move_map is None else move_map
        validate_relax_move_map(
            mm,
            CartesianMoveMap,
            "CartesianRelaxMinimizer",
            "; use KinematicRelaxMinimizer for a MoveMap",
        )
        super().__init__(mm, cuda_graph, options)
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
        opts = self._stage_options(rtol)
        if self.max_iter is not None:
            opts["max_iter"] = self.max_iter
        return backend_for_pose(pose_stack).run_relax_min(
            self, pose_stack, sfxn, self.move_map.coord_mask, verbose=verbose, **opts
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
        self._clear_defaults()

    def _create_minimizer(self, runtime: Any) -> Any:
        return runtime.create_kinematic_minimizer()

    def release_retained_state(self) -> None:
        """Release scorer, optimizer, and cached default topology state."""
        super().release_retained_state()
        self._clear_defaults()

    def _clear_defaults(self) -> None:
        self._default_topo_refs = None
        self._default_move_map = self._default_fold_forest = None

    def __call__(
        self,
        pose_stack: Any,
        sfxn: Any,
        *,
        rtol: float | None = None,
        verbose: bool = False,
    ) -> Any:
        from tmol_core.kinematics.fold_forest import FoldForest

        rt, mm, ff = backend_for_pose(pose_stack), self.move_map, self.fold_forest
        refs = self._default_topo_refs
        if mm is None or ff is None:
            if refs is None or not refs.matches(pose_stack):
                d_mm = d_ff = None
                if mm is None:
                    d_mm = rt.move_map_from_pose(pose_stack)
                    d_mm.move_all_mc = d_mm.move_all_sc = d_mm.move_all_jumps = True
                if ff is None:
                    d_ff = FoldForest.reasonable_fold_forest(pose_stack)
                self._default_topo_refs = PoseTopologySignature.from_pose(pose_stack)
                self._default_move_map, self._default_fold_forest = d_mm, d_ff
            mm = self._default_move_map if mm is None else mm
            ff = self._default_fold_forest if ff is None else ff
        return rt.run_relax_min(
            self, pose_stack, sfxn, ff, mm, verbose=verbose, **self._stage_options(rtol)
        )
