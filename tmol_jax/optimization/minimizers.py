"""JAX Cartesian/kinematic minimizers, strong-Wolfe L-BFGS, and Cartesian relax."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.optimization import lbfgs as _lb, setup as _os, strong_wolfe as _sw
from tmol_jax._compilation import jit_without_autotuning as _jit
from .armijo import armijo_minimize

DEFAULT_REPULSIVE_RAMP = _os.DEFAULT_REPULSIVE_RAMP


class JaxStrongWolfeExecution:
    clone = staticmethod(lambda x: x)
    dot = staticmethod(_jit(jnp.dot))
    abs_max = staticmethod(_jit(lambda x: jnp.max(jnp.abs(x))))
    abs_sum = staticmethod(_jit(lambda x: jnp.sum(jnp.abs(x))))
    sqrt = staticmethod(jnp.sqrt)
    add_scaled = staticmethod(
        _jit(lambda x, y, a: x + jnp.asarray(a, dtype=x.dtype) * y)
    )
    zero_coefficients = staticmethod(jnp.zeros_like)
    set_coefficient = staticmethod(lambda v, i, val: v.at[i].set(val))
    fori_loop = staticmethod(jax.lax.fori_loop)


@_jit
def _direction(grad, hist, scale, count):
    s, c = jnp.asarray(scale, grad.dtype), jnp.asarray(count, jnp.int32)
    return _lb.two_loop_direction(grad, *hist, s, c, JaxStrongWolfeExecution)


@_jit
def _append_history(hist, step, diff, inv, count):
    adds = step, diff, jnp.asarray(inv, hist[2].dtype)
    cnt = jnp.asarray(count, jnp.int32)
    return jax.lax.cond(
        cnt < hist[0].shape[0],
        lambda v: tuple(o.at[cnt].set(n) for o, n in zip(v, adds)),
        lambda v: tuple(jnp.concatenate((o[1:], n[None]), 0) for o, n in zip(v, adds)),
        hist,
    )


@_jit
def _masked_finite_gradient(value, gradient, mask):
    if mask is not None:
        gradient = gradient * mask
    finite = jnp.isfinite(value) & jnp.isfinite(gradient).all()
    return jnp.where(finite, value, jnp.inf), gradient


class JaxLBFGSExecution(JaxStrongWolfeExecution):
    def __init__(self, x, capacity):
        if x.device.platform == "cpu":
            for name in ("dot", "abs_max", "abs_sum"):
                fn = getattr(JaxStrongWolfeExecution, name)
                setattr(self, name, lambda *a, _f=fn: np.asarray(_f(*a))[()])
            self.sqrt = np.sqrt
        self.steps = jnp.zeros((capacity, x.size), x.dtype, device=x.device)
        self.differences = jnp.zeros_like(self.steps)
        self.rho = jnp.zeros((capacity,), x.dtype, device=x.device)
        self.count, self.last_step = 0, None

    def two_loop(self, gradient, steps, differences, rho, scale):
        hist = self.steps, self.differences, self.rho
        if steps and steps[-1] is not self.last_step:
            hist = _append_history(
                hist, steps[-1], differences[-1], rho[-1], self.count
            )
            self.steps, self.differences, self.rho = hist
            self.count, self.last_step = len(steps), steps[-1]
        return _direction(gradient, hist, scale, self.count)


def lbfgs_minimize(
    fn,
    x0,
    max_iter=100,
    history=5,
    gtol=1e-5,
    ftol=1e-6,
    grad_mask=None,
    line_search_max_iter=25,
    c1=1e-4,
    c2=0.9,
    verbose=False,
    value_and_grad=None,
):
    """Minimize a flat real objective with shared strong-Wolfe/history policy."""
    if max_iter < 0 or history < 1 or line_search_max_iter < 1:
        raise ValueError(
            "iteration limits must be nonnegative and history/search positive"
        )
    if gtol < 0 or ftol < 0:
        raise ValueError("gtol and ftol must be nonnegative")
    if not 0 < c1 < c2 < 1:
        raise ValueError("expected 0 < c1 < c2 < 1")
    x = jnp.asarray(x0)
    if x.ndim != 1 or not jnp.issubdtype(x.dtype, jnp.floating):
        raise TypeError("x0 must be a one-dimensional floating array")
    mask = (
        None if grad_mask is None else jnp.asarray(grad_mask, x.dtype, device=x.device)
    )
    if mask is not None and mask.shape != x.shape:
        raise ValueError("grad_mask must have the same shape as x0")
    evaluate = value_and_grad or _jit(jax.value_and_grad(fn))

    def masked(y):
        return _masked_finite_gradient(*evaluate(y), mask)

    init_v, init_g = masked(x)
    if not bool(jnp.isfinite(init_v)):
        raise FloatingPointError("initial objective value and gradient must be finite")
    first = [(init_v, init_g)]

    def report(it, _, v, g):
        print(
            f"  iter {it:4d}  E={v:12.4f}  max_grad={float(jnp.max(jnp.abs(g))):10.4e}"
        )

    res = _sw.lbfgs_minimize(
        lambda y: first.pop() if first else masked(y),
        x,
        JaxLBFGSExecution(x, history),
        max_iter=max_iter,
        history_size=history,
        max_eval=float("inf"),
        tolerance_grad=gtol,
        tolerance_change=None,
        relative_loss_tolerance=ftol,
        line_search_max_iter=line_search_max_iter,
        c1=c1,
        c2=c2,
        accepted_step=report if verbose else None,
    )
    g_conv = float(jnp.max(jnp.abs(res["grad"]))) <= gtol
    r_conv = res["reason"] == "relative_loss_tolerance"
    status = "ftol" if r_conv else res["reason"]
    if g_conv:
        status = "initial_gtol" if res["n_iter"] == 0 else "gtol"
    return {
        **{k: res[k] for k in ("x", "grad", "n_iter")},
        "fun": jnp.asarray(res["fun"], x.dtype, device=x.device),
        "initial_fun": init_v,
        "converged": g_conv or r_conv,
        "status": status,
    }


def _coordinate_mask(pose_stack: Any, move_mask: Optional[Any]) -> jax.Array:
    """Return a strict xyz movement mask, always excluding padding atoms."""
    shape = pose_stack.coords.shape
    real = pose_stack.atom_is_real[..., None]
    if move_mask is None:
        return jnp.broadcast_to(real, shape)
    mask = jnp.asarray(move_mask, dtype=jnp.bool_)
    if mask.shape == shape[:2]:
        mask = jnp.broadcast_to(mask[..., None], shape)
    elif mask.shape != shape:
        raise ValueError(
            f"coord_mask (move_mask) must have shape {shape[:2]} or {shape}, got {mask.shape}"
        )
    return mask & real


@_jit
def _finite_fields(*values):
    return jnp.stack([jnp.isfinite(v).all() for v in values])


@_jit
def _sum_flat_gradient(values, gradient):
    return values.sum(), gradient.reshape(-1)


@_jit
def _validation_summary(x, initial_fun, fun):
    dt = jnp.float32 if x.dtype == jnp.float32 else jnp.float64
    return (
        jnp.isfinite(x).all(),
        jnp.isfinite(fun),
        jnp.asarray(initial_fun, dt),
        jnp.asarray(fun, dt),
    )


@_jit
def _kinematic_coordinates(mapping, flat, mask):
    init = mapping.initial_dofs
    return mapping(jnp.where(mask, flat.reshape(init.shape), init))


def _validate_minimum(result):
    x_fin, f_fin, init_v, final_v = jax.device_get(
        _validation_summary(result["x"], result["initial_fun"], result["fun"])
    )
    if not bool(x_fin) or not bool(f_fin):
        raise FloatingPointError("minimization produced non-finite output")
    ie, fe = float(init_v), float(final_v)
    if fe > ie + 1e-6 * max(abs(ie), 1.0):
        raise RuntimeError(f"minimization increased the energy: {ie:.7g} -> {fe:.7g}")
    result["_initial_fun_float"] = ie
    return result


def _check_custom_result(result, selected_shape, initial):
    dev, checked = initial.device, {}
    for name in ("initial_fun", "fun"):
        val = jnp.asarray(result[name])
        if val.shape:
            raise ValueError(f"optimizer {name} must be a scalar")
        checked[name] = val if val.device == dev else jax.device_put(val, dev)
    for name in ("x", "grad"):
        val = result[name]
        if not isinstance(val, jax.Array):
            raise TypeError(f"optimizer {name} must be a JAX array")
        if val.shape != selected_shape or val.dtype != initial.dtype:
            raise ValueError(f"optimizer {name} must preserve variable shape and dtype")
        if val.device != dev:
            raise ValueError(f"optimizer {name} must remain on the input device")
        checked[name] = val
    for name, fin in zip(checked, np.asarray(_finite_fields(*checked.values()))):
        if not fin:
            raise FloatingPointError(f"optimizer {name} must be finite")


def _minimize_pose_variables(
    energy,
    initial,
    mask,
    pose_for_variable,
    settings,
    coordinate_scorer=None,
    coordinate_map=None,
    minimize=armijo_minimize,
    return_result=True,
):
    shape, flat = initial.shape, initial.reshape(-1)
    selected = np.flatnonzero(np.asarray(mask).reshape(-1))
    if not len(selected):
        e = (vals := energy(initial)).sum()
        return dict(
            x=initial,
            initial_fun=e,
            fun=e,
            grad=jnp.zeros_like(initial),
            n_iter=0,
            func_evals=1,
            converged=jnp.ones(vals.shape, bool),
            stalled=jnp.zeros(vals.shape, bool),
        )
    poses = np.asarray(pose_for_variable).reshape(-1)[selected]
    if np.any(poses < 0):
        raise ValueError("movable variables require a physical pose identity")
    active, ids = np.unique(poses, return_inverse=True)
    dev = initial.device
    with jax.default_device(dev):
        selected = jax.device_put(selected.astype(np.int32), dev)
        active = jax.device_put(active.astype(np.int32), dev)

        def expand(vals):
            return flat.at[selected].set(vals).reshape(shape)

        def _default_obj(vals):
            return energy(expand(vals))[active]

        execution, objective = {}, _default_obj
        if coordinate_scorer is not None:
            rshape = (
                coordinate_scorer.shape
                if coordinate_map is None
                else coordinate_map.initial_dofs.shape
            )
            args = (initial.reshape(rshape), selected, active, coordinate_map)
            if (
                minimize is armijo_minimize
                and not settings.get("verbose")
                and hasattr(coordinate_scorer, "_traceable_compact_objective")
            ):
                execution["_compiled_objective"] = (
                    coordinate_scorer._traceable_compact_objective(*args)
                )
            else:
                objective, deriv = coordinate_scorer.compact_objective(*args)
                execution.update(value_only=objective, value_and_grad=deriv)
        if minimize is armijo_minimize:
            execution["_return_state"] = return_result
        res = minimize(
            objective, flat[selected], segment_ids=ids, **execution, **settings
        )
        if minimize is not armijo_minimize:
            res = dict(res)
            _check_custom_result(res, selected.shape, initial)
        res["x"] = expand(res["x"])
        if return_result:
            g = jnp.zeros_like(flat).at[selected].set(res["grad"])
            res["grad"], res["active_poses"] = g.reshape(shape), active
        return res


def _prepare_minimization(
    pose_stack,
    score_function,
    constraint_set,
    cuda_graph=None,
    optimizer="armijo",
    *,
    movable_blocks=None,
    rendered_scorer=None,
):
    if cuda_graph is not None and not isinstance(cuda_graph, bool):
        raise TypeError("cuda_graph must be True, False or None")
    if cuda_graph is not None and optimizer != "armijo":
        if cuda_graph:
            raise NotImplementedError(
                "explicit CUDA graph mode requires Armijo execution"
            )
        cuda_graph = None
    coords = jnp.asarray(pose_stack.coords)
    if cuda_graph and coords.device.platform != "gpu":
        raise ValueError("CUDA graph capture requires a CUDA pose")
    if not jnp.issubdtype(coords.dtype, jnp.floating):
        raise TypeError("pose coordinates must be floating point")
    if not bool(jnp.isfinite(coords).all()):
        raise ValueError("pose coordinates must be finite")
    if any(
        getattr(t, "use_neighbor_list", False)
        for t in getattr(score_function, "terms", ())
    ):
        raise ValueError("minimization requires a dense score function")
    scorer = rendered_scorer
    if scorer is None:
        from tmol_jax.score.score_function import ScoreFunction

        render = getattr(score_function, "render_whole_pose_scoring_module", None)
        if render is None:
            raise TypeError("score_function must provide the TMol JAX render API")
        kw = {"constraint_set": constraint_set}
        if movable_blocks is not None:
            kw["movable_blocks"] = movable_blocks
        if (
            getattr(render, "__func__", None)
            is ScoreFunction.render_whole_pose_scoring_module
        ):
            kw.update(_check_finite=False, _precise_gradient=True)
        elif movable_blocks is not None:
            # Older custom scorers take only the pose and constraints. The
            # optimizer still applies the coordinate mask to their gradients.
            from inspect import signature

            try:
                signature(render).bind_partial(**kw)
            except TypeError:
                del kw["movable_blocks"]
        scorer = render(pose_stack, **kw)
    if cuda_graph is not None and coords.device.platform == "gpu":
        if not hasattr(scorer, "_with_cuda_graph"):
            raise TypeError("explicit CUDA graph mode requires a rendered TMol scorer")
        scorer = scorer._with_cuda_graph(cuda_graph)
    return coords, scorer


def _minimize_selected(
    scorer,
    coordinates,
    initial,
    mask,
    pose_ids,
    cfg,
    coordinate_map=None,
    *,
    movable=True,
):
    max_iter, history, gtol, ftol, ls_max, verbose, optimizer, opt_kw, return_result = (
        cfg
    )
    c_scorer = scorer if movable and hasattr(scorer, "compact_objective") else None

    def energy(flat):
        out = scorer(coordinates(flat))
        return out.sum() if optimizer == "strong_wolfe" else out

    if optimizer == "strong_wolfe":
        if opt_kw:
            raise ValueError("optimizer_kwargs requires the Armijo execution path")
        if c_scorer is None:
            vg = None
        else:
            if coordinate_map is None:
                ev, shp = c_scorer.value_and_grad(), c_scorer.shape
            else:
                shp, dev = initial.shape, initial.device
                sel = jnp.arange(initial.size, dtype=jnp.int32, device=dev)
                act = jnp.arange(c_scorer.shape[0], dtype=jnp.int32, device=dev)
                _, ev = c_scorer.compact_objective(
                    initial.reshape(coordinate_map.initial_dofs.shape),
                    sel,
                    act,
                    coordinate_map,
                )

            def vg(f):
                return _sum_flat_gradient(*ev(f.reshape(shp)))

        with jax.default_device(initial.device):
            res = lbfgs_minimize(
                energy,
                initial,
                100 if max_iter is None else max_iter,
                5 if history is None else history,
                gtol,
                ftol,
                mask,
                ls_max,
                verbose=verbose,
                value_and_grad=vg,
            )
        return _validate_minimum(res)
    if not callable(optimizer) and optimizer != "armijo":
        raise ValueError("optimizer must be 'armijo', 'strong_wolfe' or a callable")
    minimize = optimizer if callable(optimizer) else armijo_minimize
    settings = dict(verbose=verbose)
    if max_iter is not None:
        settings["max_iter"] = max_iter
    if history is not None:
        settings["history_size"] = history
    settings.update(opt_kw or {})
    return _validate_minimum(
        _minimize_pose_variables(
            energy,
            initial,
            mask,
            pose_ids,
            settings,
            c_scorer,
            coordinate_map,
            minimize,
            return_result,
        )
    )


def _finish(pose_stack, coords, result, return_result):
    out_pose = pose_stack.replace(coords=coords)
    if not return_result:
        return out_pose
    out = dict(result)
    out["initial_fun"] = out.pop("_initial_fun_float")
    return out_pose, out


def _score_function(score_function, sfxn):
    if sfxn is not None and score_function is not None:
        raise TypeError("supply only one of score_function and sfxn")
    return score_function if sfxn is None else sfxn


def run_cart_min(
    pose_stack: Any,
    score_function: Any = None,
    move_mask: Optional[Any] = None,
    *,
    sfxn: Any = None,
    max_iter: Optional[int] = None,
    history: Optional[int] = None,
    gtol: float = 1e-5,
    ftol: float = 1e-6,
    line_search_max_iter: int = 25,
    verbose: bool = False,
    return_result: bool = False,
    constraint_set: Optional[Any] = None,
    optimizer="armijo",
    optimizer_kwargs=None,
    coord_mask=None,
    cuda_graph=None,
    _rendered_scorer=None,
):
    """Minimize Cartesian coordinates with the shared segmented L-BFGS/Armijo policy."""
    score_function = _score_function(score_function, sfxn)
    if score_function is None:
        raise TypeError("run_cart_min() missing required argument: 'score_function'")
    if coord_mask is not None:
        if move_mask is not None:
            raise TypeError("supply only one of move_mask and coord_mask")
        move_mask = coord_mask
    mask = _coordinate_mask(pose_stack, move_mask)
    movable = mask.any(axis=-1) if move_mask is not None else None
    prep_args = (pose_stack, score_function, constraint_set, cuda_graph, optimizer)
    coords, scorer = _prepare_minimization(
        *prep_args, movable_blocks=movable, rendered_scorer=_rendered_scorer
    )
    shape = coords.shape
    cfg = (
        max_iter,
        history,
        gtol,
        ftol,
        line_search_max_iter,
        verbose,
        optimizer,
        optimizer_kwargs,
        return_result,
    )
    result = _minimize_selected(
        scorer,
        lambda f: f.reshape(shape),
        coords.reshape(-1),
        mask.reshape(-1),
        np.repeat(np.arange(shape[0], dtype=np.int32), shape[1] * shape[2]),
        cfg,
    )
    final_x = jnp.where(mask, result["x"].reshape(shape).astype(coords.dtype), coords)
    return _finish(pose_stack, final_x, result, return_result)


def run_kin_min(
    pose_stack,
    score_function=None,
    fold_forest=None,
    move_map=None,
    *,
    sfxn=None,
    kin_dtype=None,
    max_iter=None,
    history=None,
    gtol=1e-5,
    ftol=1e-6,
    line_search_max_iter=25,
    verbose=False,
    return_result=False,
    constraint_set=None,
    optimizer="armijo",
    optimizer_kwargs=None,
    cuda_graph=None,
    movable_blocks=None,
):
    """Minimize selected internal DOFs through shared native molecular kinematics."""
    score_function = _score_function(score_function, sfxn)
    if score_function is None or fold_forest is None or move_map is None:
        raise TypeError(
            "run_kin_min() requires pose_stack, score_function/sfxn, fold_forest, and move_map"
        )
    from tmol_jax.kinematics import PoseStackKinematics

    prep_args = (pose_stack, score_function, constraint_set, cuda_graph, optimizer)
    coords, scorer = _prepare_minimization(*prep_args, movable_blocks=movable_blocks)
    kin = PoseStackKinematics(pose_stack, fold_forest)
    mapping = kin.bind(coords, kin_dtype=kin_dtype)
    mask_host = kin.resolve_move_map(move_map, _return_host=True)
    mask = jax.device_put(mask_host, mapping.initial_dofs.device)
    initial, movable = mapping.initial_dofs, bool(mask_host.any())

    def coordinates(flat):
        return _kinematic_coordinates(mapping, flat, mask) if movable else coords

    cfg = (
        max_iter,
        history,
        gtol,
        ftol,
        line_search_max_iter,
        verbose,
        optimizer,
        optimizer_kwargs,
        return_result,
    )
    result = _minimize_selected(
        scorer,
        coordinates,
        initial.reshape(-1),
        mask_host.reshape(-1),
        np.repeat(
            kin._host_data[0] // pose_stack.max_n_atoms_per_pose, initial.shape[-1]
        ),
        cfg,
        mapping if movable else None,
        movable=movable,
    )
    final_x = coordinates(result["x"]).astype(coords.dtype) if movable else coords
    return _finish(pose_stack, final_x, result, return_result)


def run_cart_relax(
    pose_stack: Any,
    score_function: Any,
    move_mask: Optional[Any] = None,
    *,
    n_cycles: int = 1,
    ramp_schedule: Sequence[float] = DEFAULT_REPULSIVE_RAMP,
    constrain_mainchain: bool = False,
    constraint_k: float = 1.0,
    constraint_tol: float = 0.0,
    max_iter: int = 100,
    history: int = 5,
    gtol: float = 1e-5,
    ftol: float = 1e-6,
    line_search_max_iter: int = 25,
    verbose: bool = False,
    return_result: bool = False,
):
    """Run no-pack Cartesian minimization across an LJ-repulsive ramp."""
    from tmol_jax.score.constraint import create_mainchain_coordinate_constraints
    from tmol_jax.score.score_types import ScoreType

    if not isinstance(n_cycles, int) or isinstance(n_cycles, bool) or n_cycles < 1:
        raise ValueError("n_cycles must be a positive integer")
    ramp = _os.validated_repulsive_ramp(ramp_schedule)
    try:
        working = score_function.clone()
    except AttributeError as error:
        raise TypeError("score_function must provide the TMol JAX clone API") from error
    full_rep = working.get_weight(ScoreType.fa_ljrep)
    if full_rep == 0.0:
        raise ValueError("Cartesian relaxation requires a nonzero fa_ljrep weight")
    cset = None
    if constrain_mainchain:
        if any(not math.isfinite(v) or v < 0 for v in (constraint_k, constraint_tol)):
            raise ValueError(
                "constraint_k and constraint_tol must be finite and nonnegative"
            )
        cset = create_mainchain_coordinate_constraints(
            pose_stack, k=constraint_k, tol=constraint_tol
        )
        if working.get_weight(ScoreType.constraint) == 0.0:
            working.set_weight(ScoreType.constraint, 1.0)
    movable = (
        None if move_mask is None else _coordinate_mask(pose_stack, move_mask).any(-1)
    )
    _, full_scorer = _prepare_minimization(
        pose_stack, working.clone(), cset, movable_blocks=movable
    )

    def full_energy(pose):
        val = float(full_scorer(pose.coords).sum())
        if not math.isfinite(val):
            raise FloatingPointError("relaxation produced a non-finite full score")
        return val

    current = best = pose_stack
    initial_e = best_e = full_energy(pose_stack)
    best_stage, stages = -1, []
    min_kw = dict(
        max_iter=max_iter,
        history=history,
        gtol=gtol,
        ftol=ftol,
        line_search_max_iter=line_search_max_iter,
        verbose=verbose,
        return_result=True,
        constraint_set=cset,
    )
    for cycle in range(n_cycles):
        for ramp_idx, frac in enumerate(ramp):
            working.set_weight(ScoreType.fa_ljrep, frac * full_rep)
            scorer = full_scorer
            if frac != 1.0:
                scorer = (
                    full_scorer.with_weights(working)
                    if hasattr(full_scorer, "with_weights")
                    else None
                )
            current, res = run_cart_min(
                current, working, move_mask, _rendered_scorer=scorer, **min_kw
            )
            cand_e = float(res["fun"]) if frac == 1.0 else full_energy(current)
            conv = bool(jnp.asarray(res["converged"]).all())
            status = res.get("status") or (
                "converged"
                if conv
                else (
                    "stalled"
                    if bool(jnp.asarray(res.get("stalled", False)).any())
                    else "max_iter"
                )
            )
            stages.append(
                dict(
                    cycle=cycle,
                    ramp_index=ramp_idx,
                    repulsive_fraction=frac,
                    scaled_fun=float(res["fun"]),
                    full_fun=cand_e,
                    n_iter=int(res["n_iter"]),
                    converged=conv,
                    status=status,
                )
            )
            if cand_e < best_e:
                best, best_e, best_stage = current, cand_e, len(stages) - 1
    diag = dict(
        initial_fun=initial_e, fun=best_e, best_stage=best_stage, stages=tuple(stages)
    )
    return (best, diag) if return_result else best


__all__ = [
    "DEFAULT_REPULSIVE_RAMP",
    "JaxLBFGSExecution",
    "JaxStrongWolfeExecution",
    "lbfgs_minimize",
    "run_cart_min",
    "run_cart_relax",
    "run_kin_min",
]
