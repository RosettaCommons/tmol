"""Mature FastRelax schedule and protocol; frontends supply execution only."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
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

_SAME_TOPO_FIELDS = (
    "packed_block_types",
    "pdb_info",
    "constraint_set",
    "block_type_ind",
    "block_coord_offset",
    "inter_residue_connections",
    "inter_block_bondsep",
)


def _normalize_schedule(
    schedule: Sequence[RelaxScheduleEntry],
    constrain: bool = False,
    ramp_constraints: bool = False,
) -> list[tuple[float, float, float, float | None]]:
    """Return pack, minimize and constraint fractions plus rtol for each step."""

    def _default_cst(i: int) -> float:
        if not constrain:
            return 0.0
        return max(0.0, 1 - i / (len(schedule) / 2)) if ramp_constraints else 1.0

    out = []
    for i, e in enumerate(schedule):
        if isinstance(e, dict):
            p, m = float(e["fa_rep_pack_frac"]), float(e["fa_rep_min_frac"])
            c = (
                float(e["cst_frac"])
                if constrain and "cst_frac" in e
                else _default_cst(i)
            )
            rv = e.get("min_rtol")
            out.append((p, m, c, None if rv is None else float(rv)))
        elif isinstance(e, (int, float)) and not isinstance(e, bool):
            out.append((float(e), float(e), _default_cst(i), None))
        else:
            raise ValueError(
                "Schedule entry must be a number or a dict with keys 'fa_rep_pack_frac',"
                f" 'fa_rep_min_frac', and optionally 'cst_frac' and 'min_rtol', got {type(e)}"
            )
    return out


def _validate_repeats(num_repeats):
    if (
        isinstance(num_repeats, bool)
        or not isinstance(num_repeats, numbers.Integral)
        or num_repeats < 0
    ):
        raise ValueError(f"num_repeats must be a non-negative int, got {num_repeats!r}")


def _relax_steps(schedule, use_constraints, ramp_constraints):
    sched = DEFAULT_RELAX_SCHEDULE if schedule is None else schedule
    if not use_constraints and ramp_constraints:
        print(
            "Warning: ramp_constraints is True but sfxn's 'constraint' weight is 0; no constraints will be used."
        )
    ramp = True if ramp_constraints is None else ramp_constraints
    steps = _normalize_schedule(sched, use_constraints, ramp)
    if not steps:
        raise ValueError("Relax schedule must contain at least one step.")
    if abs(steps[-1][1] - 1.0) > 1e-6:
        warnings.warn(
            f"Final schedule step has fa_rep min fraction {steps[-1][1]:.4f}, not 1.0!",
            stacklevel=3,
        )
    return steps


def _prepare_relax_schedule(sfxn, execution, schedule, num_repeats, ramp_constraints):
    _validate_repeats(num_repeats)
    st = sfxn._score_type
    if (rw := getattr(execution, "read_initial_weights", None)) is not None:
        cst, rep = rw(sfxn)
    else:
        cst = float(sfxn.get_weight(st.constraint))
        rep = float(sfxn.get_weight(st.fa_ljrep))
    return _relax_steps(schedule, cst != 0, ramp_constraints), cst, rep


def _run_relax_cycles(initial, score, steps, repeats, stage, accept, restart=None):
    """Run each ramp from the previous winner and compare at full weights."""
    best = current = initial
    for rep in range(repeats):
        for i, step in enumerate(steps):
            current = stage(current, *step, i + 1 == len(steps))
        best, score = accept(best, score, current)
        current = best
        if restart is not None and rep + 1 < repeats:
            current = restart(best)
    return current


def _improved_score(isfinite, candidate, best):
    return isfinite(candidate) & (~isfinite(best) | (candidate < best))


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
    steps, cst_start, rep_start = _prepare_relax_schedule(
        sfxn, execution, schedule, num_repeats, ramp_constraints
    )
    if num_repeats == 0:
        return pose_stack.clone_sharing_topology()

    rel, ops = release_between_stages, task_operations
    can_cache = ops is None and (
        packer_palette is None or type(packer_palette) is PackerPalette
    )
    if ops is None:
        ops = [default_relax_task_operation(pose_stack, sfxn)]

    best_ps = pose_stack.clone_sharing_topology()
    scorer_refs = None if rel else PoseTopologySignature.from_pose(best_ps)
    scorer = sfxn.render_whole_pose_scoring_module(best_ps)
    best_score = scorer(best_ps.coords)
    scorer = None if rel else scorer
    minimizer = CartesianRelaxMinimizer() if minimizer is None else minimizer
    palette = PackerPalette() if packer_palette is None else packer_palette

    be, stage_sfxn = backend_for_pose(best_ps), sfxn.clone()
    stage_sfxn._retain_zero_weight_terms = True
    if (init_w := getattr(execution, "init_stage_weights", None)) is not None:
        init_w(stage_sfxn, cst_start, rep_start)
    c_task = c_refs = cand_score = None
    score_min = getattr(execution, "score_with_minimizer", None)

    def capture_score(p):
        nonlocal cand_score
        cand_score = score_min(
            sfxn, stage_sfxn, minimizer, p, release_between_stages=rel
        )

    def stage(ps, pf, mf, cf, rtol, last):
        nonlocal c_refs, c_task
        def_step = relax_pack_min_step is _DEFAULT_RELAX_PACK_MIN_STEP
        def_acc = accept_best is _DEFAULT_ACCEPT_BEST
        extra: dict[str, Any] = {}
        if def_step and can_cache:
            if c_refs is None or not c_refs.matches(ps, check_values=False):
                c_task = _make_task(ps, palette, ops)
                c_refs = PoseTopologySignature.from_pose(ps)
            extra["task"] = c_task
        if def_step and def_acc and last and score_min is not None:
            extra["on_minimized"] = capture_score
        return relax_pack_min_step(
            execution=execution,
            pose_stack=ps,
            sfxn=stage_sfxn,
            packer_palette=palette,
            fa_rep_pack_weight=pf * rep_start,
            fa_rep_min_weight=mf * rep_start,
            cst_weight=cf * cst_start,
            task_operations=ops,
            minimizer=minimizer,
            min_rtol=rtol,
            verbose=verbose,
            release_between_stages=rel,
            **extra,
        )

    def accept(best, score, ps):
        nonlocal cand_score
        acc: dict[str, Any] = {}
        if accept_best is _DEFAULT_ACCEPT_BEST:
            if cand_score is not None:
                acc["candidate_score"] = cand_score
            elif scorer_refs is not None and scorer_refs.matches(ps, check_values=True):
                acc["scorer"] = scorer
        cand_score = None
        return accept_best(sfxn, best, score, ps, verbose, **acc)

    def restart(best):
        return best.replace(coords=be.clone(be.detach(best.coords)))

    return _run_relax_cycles(
        best_ps,
        best_score,
        steps,
        num_repeats,
        stage,
        accept,
        restart if be.is_mutable else None,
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

    def mark(pose, stage=None, weight=0.0):
        if not verbose:
            return 0.0
        if stage is not None:
            print(
                f"{stage} with fa_rep of {weight: .2f} and constraint weight of {cst_weight: .2f}"
            )
        execution.synchronize(pose)
        return time.perf_counter()

    t0, st = mark(pose_stack), sfxn._score_type
    if task is None:
        task = _make_task(pose_stack, packer_palette, task_operations)
    sw = getattr(execution, "set_stage_weight", None)
    set_w = partial(sw, sfxn) if sw is not None else sfxn.set_weight
    set_w(st.fa_ljrep, fa_rep_pack_weight)
    set_w(st.constraint, cst_weight)
    t1 = mark(pose_stack, "packing", fa_rep_pack_weight)
    packed = execution.pack(pose_stack, sfxn, task, verbose)
    set_w(st.fa_ljrep, fa_rep_min_weight)
    t2 = mark(packed, "minimizing", fa_rep_min_weight)
    min_kw = {"verbose": verbose} | ({} if min_rtol is None else {"rtol": min_rtol})
    minimized = minimizer(packed, sfxn, **min_kw)
    if on_minimized is not None:
        on_minimized(minimized)
    if release_between_stages:
        rel = getattr(minimizer, "release_retained_state", None)
        if rel is not None:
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
    best, cand, c_score = best_pose_stack, candidate_pose_stack, candidate_score
    if c_score is None:
        fn = sfxn.render_whole_pose_scoring_module(cand) if scorer is None else scorer
        c_score = fn(cand.coords)
    be = backend_for_pose(best)
    better = _improved_score(be.isfinite, c_score, best_pose_score)
    if (
        not verbose
        and all(getattr(best, k) is getattr(cand, k) for k in _SAME_TOPO_FIELDS)
        and best.coords.shape == cand.coords.shape
    ):
        new_score = be.where(better, c_score, be.detach(best_pose_score))
        coords = be.where(
            better.reshape((-1, 1, 1)), cand.coords, be.detach(best.coords)
        )
        with be.device_scope(best.device):
            return best.replace(coords=coords), new_score
    better_np = be.to_numpy(better)
    if not better_np.any():
        return best, best_pose_score
    if verbose:
        print(
            f"accepting new best scores\n"
            f" old best score: {best_pose_score[better]}\n"
            f" new best score: {c_score[better]}"
        )
    return _select_better_pose(best, cand, better, better_np), be.where(
        better, c_score, be.detach(best_pose_score)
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
            l, r = (be.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0))) for x in (l, r))
        m = better_mask.reshape((-1,) + (1,) * (l.ndim - 1))
        return be.where(m, r, be.detach(l))

    coords, types = pick("coords"), pick("block_type_ind")
    updates: dict[str, Any] = {
        "coords": coords,
        "block_coord_offset": pick("block_coord_offset"),
        "block_type_ind": types,
        "pdb_info": (
            None
            if best.pdb_info is None
            else best.pdb_info.select_poses_from(
                cand.pdb_info, better_np, atom_width=coords.shape[1]
            )
        ),
    }
    if best.inter_residue_connections is not cand.inter_residue_connections:
        conns = pick("inter_residue_connections")
        updates["inter_residue_connections"] = conns
        updates["inter_block_bondsep"] = InterBlockBondsep.from_pbt(
            best.packed_block_types, types, conns, device=best.device
        )
    with be.device_scope(best.device):
        return best.replace(**updates)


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
    pos = inspect.Parameter.POSITIONAL_ONLY
    return {
        k: v for k, v in defaults.items() if k in params and params[k].kind is not pos
    }


def _resolve_graph_mode(cuda_graph: bool | None, pose_stack: Any) -> bool:
    if cuda_graph is not None:
        return cuda_graph
    return backend_for_pose(pose_stack).device_kind(pose_stack.device) == "cuda"


class _RelaxMinimizer:
    _optimizer_defaults: dict[str, Any] = {}
    _factory_method: str = ""

    def __init__(self, move_map: Any, cuda_graph: bool | None, options: dict[str, Any]):
        self.move_map, self.cuda_graph, self.options = move_map, cuda_graph, options
        self._minimizer = None

    @property
    def minimizer(self) -> Any:
        """Reuse the backend minimizer across relax stages."""
        return self._minimizer_for()

    def _minimizer_for(self, runtime=None):
        if self._minimizer is None:
            rt = get_runtime() if runtime is None else runtime
            self._minimizer = getattr(rt, self._factory_method)()
        return self._minimizer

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
            opts["optimizer_kwargs"] = {**defs, **(opts.get("optimizer_kwargs") or {})}
            if rtol is not None and "rtol" in defs:
                opts["optimizer_kwargs"]["rtol"] = rtol
        return opts

    def release_retained_state(self) -> None:
        """Release scorer and optimizer storage between relax stages."""
        if hasattr(self._minimizer, "release_retained_state"):
            self._minimizer.release_retained_state()


class CartesianRelaxMinimizer(_RelaxMinimizer):
    """FastRelax minimization of atom coordinates across PyTorch and JAX."""

    _factory_method = "create_cartesian_minimizer"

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
        alt = "; use KinematicRelaxMinimizer for a MoveMap"
        validate_relax_move_map(mm, CartesianMoveMap, "CartesianRelaxMinimizer", alt)
        super().__init__(mm, cuda_graph, options)
        self.max_iter = max_iter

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
    _factory_method = "create_kinematic_minimizer"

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
            alt = "; use CartesianRelaxMinimizer for a CartesianMoveMap"
            validate_relax_move_map(
                move_map, CoreMoveMap, "KinematicRelaxMinimizer", alt
            )
        super().__init__(move_map, cuda_graph, options)
        self.fold_forest = fold_forest
        self._clear_defaults()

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
        if mm is None or ff is None:
            refs = self._default_topo_refs
            if refs is None or not refs.matches(pose_stack):
                self._clear_defaults()
                self._default_topo_refs = PoseTopologySignature.from_pose(pose_stack)
            if mm is None and self._default_move_map is None:
                d_mm = rt.move_map_from_pose(pose_stack)
                d_mm.move_all_mc = d_mm.move_all_sc = d_mm.move_all_jumps = True
                self._default_move_map = d_mm
            if ff is None and self._default_fold_forest is None:
                self._default_fold_forest = FoldForest.reasonable_fold_forest(
                    pose_stack
                )
            mm = self._default_move_map if mm is None else mm
            ff = self._default_fold_forest if ff is None else ff
        return rt.run_relax_min(
            self, pose_stack, sfxn, ff, mm, verbose=verbose, **self._stage_options(rtol)
        )
