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
_SW_OPT_KEYS = tuple(
    "max_iter history_size max_eval tolerance_grad tolerance_change "
    "relative_loss_tolerance line_search_max_iter c1 c2 accepted_step".split()
)
_SW_OUT_KEYS = tuple("x grad n_iter fun initial_fun converged status".split())
_EMPTY_SEG_KEYS = tuple(
    "x initial_fun fun grad n_iter func_evals converged stalled".split()
)
_RELAX_MIN_KEYS = tuple(
    "max_iter history gtol ftol line_search_max_iter verbose return_result "
    "constraint_set".split()
)
_STAGE_KEYS = tuple(
    "cycle ramp_index repulsive_fraction scaled_fun full_fun n_iter converged status".split()
)


class JaxStrongWolfeExecution:
    clone = staticmethod(lambda x: x)
    dot = staticmethod(_jit(jnp.dot))
    abs_max = staticmethod(_jit(lambda x: jnp.max(jnp.abs(x))))
    abs_sum = staticmethod(_jit(lambda x: jnp.sum(jnp.abs(x))))
    sqrt = staticmethod(jnp.sqrt)
    add_scaled = staticmethod(_jit(lambda x, y, a: x + jnp.asarray(a, x.dtype) * y))
    zero_coefficients = staticmethod(jnp.zeros_like)
    set_coefficient = staticmethod(lambda v, i, val: v.at[i].set(val))
    fori_loop = staticmethod(jax.lax.fori_loop)


@_jit
def _direction(grad, hist, scale, count):
    s, c = jnp.asarray(scale, grad.dtype), jnp.asarray(count, jnp.int32)
    return _lb.two_loop_direction(grad, *hist, s, c, JaxStrongWolfeExecution)


@_jit
def _append_history(hist, step, diff, inv, count):
    adds = (step, diff, jnp.asarray(inv, hist[2].dtype))
    cnt = jnp.asarray(count, jnp.int32)
    return jax.lax.cond(
        cnt < hist[0].shape[0],
        lambda v: tuple(o.at[cnt].set(n) for o, n in zip(v, adds)),
        lambda v: tuple(jnp.concatenate((o[1:], n[None]), 0) for o, n in zip(v, adds)),
        hist,
    )


@_jit
def _masked_finite_gradient(value, gradient, mask):
    grad = gradient if mask is None else gradient * mask
    finite = jnp.isfinite(value) & jnp.isfinite(grad).all()
    return jnp.where(finite, value, jnp.inf), grad


_finite_fields = _jit(lambda *vs: jnp.stack([jnp.isfinite(v).all() for v in vs]))
_sum_flat_grad = _jit(lambda vals, grad: (vals.sum(), grad.reshape(-1)))


@_jit
def _validation_summary(x, init_f, fun):
    dt = jnp.float32 if x.dtype == jnp.float32 else jnp.float64
    a, b = jnp.asarray(init_f, dt), jnp.asarray(fun, dt)
    return jnp.isfinite(x).all(), jnp.isfinite(fun), a, b


@_jit
def _kinematic_coordinates(mapping, flat, mask):
    init = mapping.initial_dofs
    return mapping(jnp.where(mask, flat.reshape(init.shape), init))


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
        hist = (self.steps, self.differences, self.rho)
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
        msg = "iteration limits must be nonnegative and history/search positive"
        raise ValueError(msg)
    if gtol < 0 or ftol < 0:
        raise ValueError("gtol and ftol must be nonnegative")
    if not 0 < c1 < c2 < 1:
        raise ValueError("expected 0 < c1 < c2 < 1")
    x = jnp.asarray(x0)
    if x.ndim != 1 or not jnp.issubdtype(x.dtype, jnp.floating):
        raise TypeError("x0 must be a one-dimensional floating array")
    mask = None
    if grad_mask is not None:
        mask = jnp.asarray(grad_mask, x.dtype, device=x.device)
        if mask.shape != x.shape:
            raise ValueError("grad_mask must have the same shape as x0")
    ev = value_and_grad or _jit(jax.value_and_grad(fn))

    def masked(y):
        return _masked_finite_gradient(*ev(y), mask)

    init_v, init_g = masked(x)
    if not bool(jnp.isfinite(init_v)):
        raise FloatingPointError("initial objective value and gradient must be finite")
    first = [(init_v, init_g)]

    def report(it, _, v, g):
        mg = float(jnp.max(jnp.abs(g)))
        print(f"  iter {it:4d}  E={v:12.4f}  max_grad={mg:10.4e}")

    sw_head = (max_iter, history, float("inf"), gtol, None)
    sw_tail = (ftol, line_search_max_iter, c1, c2, report if verbose else None)
    sw_kw = dict(zip(_SW_OPT_KEYS, (*sw_head, *sw_tail)))
    res = _sw.lbfgs_minimize(
        lambda y: first.pop() if first else masked(y),
        x,
        JaxLBFGSExecution(x, history),
        **sw_kw,
    )
    g_conv = float(jnp.max(jnp.abs(res["grad"]))) <= gtol
    r_conv = res["reason"] == "relative_loss_tolerance"
    status = "ftol" if r_conv else res["reason"]
    if g_conv:
        status = "initial_gtol" if res["n_iter"] == 0 else "gtol"
    fun = jnp.asarray(res["fun"], x.dtype, device=x.device)
    out = (res["x"], res["grad"], res["n_iter"], fun, init_v, g_conv or r_conv, status)
    return dict(zip(_SW_OUT_KEYS, out))


def _coordinate_mask(pose_stack: Any, move_mask: Optional[Any]) -> jax.Array:
    """Return a strict xyz movement mask, always excluding padding atoms."""
    shape, real = pose_stack.coords.shape, pose_stack.atom_is_real[..., None]
    if move_mask is None:
        return jnp.broadcast_to(real, shape)
    mask = jnp.asarray(move_mask, dtype=jnp.bool_)
    if mask.shape == shape[:2]:
        mask = jnp.broadcast_to(mask[..., None], shape)
    elif mask.shape != shape:
        msg = f"coord_mask (move_mask) must have shape {shape[:2]} or {shape}"
        raise ValueError(f"{msg}, got {mask.shape}")
    return mask & real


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


def _prepare_minimization(
    pose_stack, sfxn, cset, cuda_graph=None, opt="armijo", mov=None, rendered=None
):
    if cuda_graph is not None and not isinstance(cuda_graph, bool):
        raise TypeError("cuda_graph must be True, False or None")
    if cuda_graph is not None and opt != "armijo":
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
    terms = getattr(sfxn, "terms", ())
    if any(getattr(t, "use_neighbor_list", False) for t in terms):
        raise ValueError("minimization requires a dense score function")
    scorer = rendered
    if scorer is None:
        from tmol_jax.score.score_function import ScoreFunction

        render = getattr(sfxn, "render_whole_pose_scoring_module", None)
        if render is None:
            raise TypeError("score_function must provide the TMol JAX render API")
        kw = {"constraint_set": cset}
        if mov is not None:
            kw["movable_blocks"] = mov
        stock = ScoreFunction.render_whole_pose_scoring_module
        if getattr(render, "__func__", None) is stock:
            kw.update(_check_finite=False, _precise_gradient=True)
        elif mov is not None:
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


def _minimize_segmented(c_scorer, energy, initial, mask, pose_ids, opts, cmap, opt_fn):
    (max_iter, history, *_), (verbose, _, opt_kw, return_result) = opts
    settings = {"verbose": verbose}
    if max_iter is not None:
        settings["max_iter"] = max_iter
    if history is not None:
        settings["history_size"] = history
    settings.update(opt_kw or {})
    shape, flat = initial.shape, initial.reshape(-1)
    selected = np.flatnonzero(np.asarray(mask).reshape(-1))
    if not len(selected):
        vals = energy(initial)
        e = vals.sum()
        ones, zeros = jnp.ones(vals.shape, bool), jnp.zeros(vals.shape, bool)
        row = (initial, e, e, jnp.zeros_like(initial), 0, 1, ones, zeros)
        return dict(zip(_EMPTY_SEG_KEYS, row))
    poses = np.asarray(pose_ids).reshape(-1)[selected]
    if np.any(poses < 0):
        raise ValueError("movable variables require a physical pose identity")
    active, ids = np.unique(poses, return_inverse=True)
    dev = initial.device
    with jax.default_device(dev):
        sel_dev, act_dev = jax.device_put(
            (selected.astype(np.int32), active.astype(np.int32)), dev
        )

        def expand(vals):
            return flat.at[sel_dev].set(vals).reshape(shape)

        def default_obj(vals):
            return energy(expand(vals))[act_dev]

        objective, is_armijo = default_obj, opt_fn is armijo_minimize
        ex = {"_return_state": return_result} if is_armijo else {}
        if c_scorer is not None:
            rshape = c_scorer.shape if cmap is None else cmap.initial_dofs.shape
            args = (initial.reshape(rshape), sel_dev, act_dev, cmap)
            can_trace = is_armijo and not settings.get("verbose")
            if can_trace and hasattr(c_scorer, "_traceable_compact_objective"):
                ex["_compiled_objective"] = c_scorer._traceable_compact_objective(*args)
            else:
                objective, deriv = c_scorer.compact_objective(*args)
                ex.update(value_only=objective, value_and_grad=deriv)
        res = opt_fn(objective, flat[sel_dev], segment_ids=ids, **ex, **settings)
        if not is_armijo:
            res = dict(res)
            _check_custom_result(res, sel_dev.shape, initial)
        res["x"] = expand(res["x"])
        if return_result:
            g = jnp.zeros_like(flat).at[sel_dev].set(res["grad"]).reshape(shape)
            res["grad"], res["active_poses"] = g, act_dev
        return res


def _minimize_strong_wolfe(c_scorer, energy, init, mask, opts, cmap):
    (mi, hist, gtol, ftol, ls_max), (verbose, _, opt_kw, _) = opts
    if opt_kw:
        raise ValueError("optimizer_kwargs requires the Armijo execution path")
    if c_scorer is None:
        vg = None
    else:
        if cmap is None:
            ev, shp = c_scorer.value_and_grad(), c_scorer.shape
        else:
            shp, dev = init.shape, init.device
            sel = jnp.arange(init.size, dtype=jnp.int32, device=dev)
            act = jnp.arange(c_scorer.shape[0], dtype=jnp.int32, device=dev)
            dofs = init.reshape(cmap.initial_dofs.shape)
            _, ev = c_scorer.compact_objective(dofs, sel, act, cmap)

        def vg(flat):
            return _sum_flat_grad(*ev(flat.reshape(shp)))

    with jax.default_device(init.device):
        m_it, h = (100 if mi is None else mi), (5 if hist is None else hist)
        sw_a = (energy, init, m_it, h, gtol, ftol, mask, ls_max)
        return lbfgs_minimize(*sw_a, verbose=verbose, value_and_grad=vg)


def _run_pose_min(pose, scorer, cfn, init, mask, pids, opts, fin_fn, cmap=None, mov=1):
    _, (_, opt, _, ret_res) = opts
    c_scorer = scorer if mov and hasattr(scorer, "compact_objective") else None

    def energy(flat):
        out = scorer(cfn(flat))
        return out.sum() if opt == "strong_wolfe" else out

    if opt == "strong_wolfe":
        res = _minimize_strong_wolfe(c_scorer, energy, init, mask, opts, cmap)
    else:
        if not callable(opt) and opt != "armijo":
            raise ValueError("optimizer must be 'armijo', 'strong_wolfe' or a callable")
        opt_fn = opt if callable(opt) else armijo_minimize
        res = _minimize_segmented(
            c_scorer, energy, init, mask, pids, opts, cmap, opt_fn
        )
    summary = _validation_summary(res["x"], res["initial_fun"], res["fun"])
    x_fin, f_fin, init_v, final_v = jax.device_get(summary)
    if not bool(x_fin) or not bool(f_fin):
        raise FloatingPointError("minimization produced non-finite output")
    ie, fe = float(init_v), float(final_v)
    if fe > ie + 1e-6 * max(abs(ie), 1.0):
        raise RuntimeError(f"minimization increased the energy: {ie:.7g} -> {fe:.7g}")
    out = pose.replace(coords=fin_fn(res["x"]))
    return (out, dict(res, initial_fun=ie)) if ret_res else out


def _resolve_score_function(score_function, sfxn):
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
    sfxn = _resolve_score_function(score_function, sfxn)
    if sfxn is None:
        raise TypeError("run_cart_min() missing required argument: 'score_function'")
    if coord_mask is not None:
        if move_mask is not None:
            raise TypeError("supply only one of move_mask and coord_mask")
        move_mask = coord_mask
    mask = _coordinate_mask(pose_stack, move_mask)
    mov = mask.any(axis=-1) if move_mask is not None else None
    prep = (pose_stack, sfxn, constraint_set, cuda_graph, optimizer)
    coords, scorer = _prepare_minimization(*prep, mov, _rendered_scorer)
    shape = coords.shape
    opts_a = (max_iter, history, gtol, ftol, line_search_max_iter)
    opts = (opts_a, (verbose, optimizer, optimizer_kwargs, return_result))
    pids = np.repeat(np.arange(shape[0], dtype=np.int32), shape[1] * shape[2])
    init, fmask = coords.reshape(-1), mask.reshape(-1)
    args = (pose_stack, scorer, lambda flat: flat.reshape(shape), init, fmask, pids)

    def fin(x):
        return jnp.where(mask, x.reshape(shape).astype(coords.dtype), coords)

    return _run_pose_min(*args, opts, fin)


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
    sfxn = _resolve_score_function(score_function, sfxn)
    if sfxn is None or fold_forest is None or move_map is None:
        msg = "run_kin_min() requires pose_stack, score_function/sfxn, fold_forest, and move_map"
        raise TypeError(msg)
    from tmol_jax.kinematics import PoseStackKinematics

    prep = (pose_stack, sfxn, constraint_set, cuda_graph, optimizer, movable_blocks)
    coords, scorer = _prepare_minimization(*prep)
    kin = PoseStackKinematics(pose_stack, fold_forest)
    mapping = kin.bind(coords, kin_dtype=kin_dtype)
    mask_host = kin.resolve_move_map(move_map, _return_host=True)
    mask = jax.device_put(mask_host, mapping.initial_dofs.device)
    init, mov = mapping.initial_dofs, bool(mask_host.any())

    def cfn(flat):
        return _kinematic_coordinates(mapping, flat, mask) if mov else coords

    opts_a = (max_iter, history, gtol, ftol, line_search_max_iter)
    opts = (opts_a, (verbose, optimizer, optimizer_kwargs, return_result))
    pids = np.repeat(
        kin._host_data[0] // pose_stack.max_n_atoms_per_pose, init.shape[-1]
    )
    args = (pose_stack, scorer, cfn, init.reshape(-1), mask_host.reshape(-1), pids)
    fin = (lambda x: cfn(x).astype(coords.dtype)) if mov else (lambda _: coords)
    return _run_pose_min(*args, opts, fin, mapping if mov else None, mov)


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
            msg = "constraint_k and constraint_tol must be finite and nonnegative"
            raise ValueError(msg)
        cset = create_mainchain_coordinate_constraints(
            pose_stack, k=constraint_k, tol=constraint_tol
        )
        if working.get_weight(ScoreType.constraint) == 0.0:
            working.set_weight(ScoreType.constraint, 1.0)
    mov = None if move_mask is None else _coordinate_mask(pose_stack, move_mask).any(-1)
    _, full_scorer = _prepare_minimization(pose_stack, working.clone(), cset, mov=mov)

    def full_energy(pose):
        val = float(full_scorer(pose.coords).sum())
        if not math.isfinite(val):
            raise FloatingPointError("relaxation produced a non-finite full score")
        return val

    current = best = pose_stack
    initial_e = best_e = full_energy(pose_stack)
    best_stage, stages = -1, []
    mv = (max_iter, history, gtol, ftol, line_search_max_iter, verbose, True, cset)
    min_kw = dict(zip(_RELAX_MIN_KEYS, mv))
    for cycle in range(n_cycles):
        for ramp_idx, frac in enumerate(ramp):
            working.set_weight(ScoreType.fa_ljrep, frac * full_rep)
            scorer = full_scorer if frac == 1.0 else None
            if scorer is None and hasattr(full_scorer, "with_weights"):
                scorer = full_scorer.with_weights(working)
            current, res = run_cart_min(
                current, working, move_mask, _rendered_scorer=scorer, **min_kw
            )
            rfun = float(res["fun"])
            cand_e = rfun if frac == 1.0 else full_energy(current)
            conv = bool(jnp.asarray(res["converged"]).all())
            status = res.get("status")
            if not status:
                if conv:
                    status = "converged"
                elif bool(jnp.asarray(res.get("stalled", False)).any()):
                    status = "stalled"
                else:
                    status = "max_iter"
            row = (
                cycle,
                ramp_idx,
                frac,
                rfun,
                cand_e,
                int(res["n_iter"]),
                conv,
                status,
            )
            stages.append(dict(zip(_STAGE_KEYS, row)))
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
