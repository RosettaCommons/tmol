"""JAX execution of the common mature segmented L-BFGS/Armijo policy."""

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np

from tmol_core.optimization.armijo import (
    armijo_linesearch_segmented,
    report_inaccurate_gradient,
)
from tmol_core.optimization.lbfgs import compact_lbfgs_direction
from tmol_core.optimization.segmented import SegmentedLBFGSPolicy
from tmol_core.optimization.setup import LBFGS_DEFAULTS, validate_settings
from tmol_jax._compilation import jit_without_autotuning, with_cuda_graph

_COMPILED_LOOPS = {}
_HIST_BUCKETS = (8, 16, 32, 50, 64, 100)


def _bucket_history_capacity(history_size, max_iter, has_checkpoint):
    if has_checkpoint:
        return history_size
    needed = max(1, int(max_iter) - 1)
    if needed >= history_size:
        return history_size
    for b in _HIST_BUCKETS:
        if needed <= b:
            return min(b, history_size)
    return history_size


def _armijo_start(searching, alpha0):
    return jnp.where(searching, alpha0, jnp.zeros_like(alpha0))


def _armijo_classify(searching, alpha, phi, phi0, derphi0, sigma_inc, sigma_dec):
    s_inc = jnp.asarray(sigma_inc, alpha.dtype)
    s_dec = jnp.asarray(sigma_dec, alpha.dtype)
    linear = phi <= phi0 + alpha * s_inc * derphi0
    sufficient = phi <= phi0 + alpha * s_dec * derphi0
    took = searching & (linear | sufficient)
    accepted = jnp.where(took, alpha, jnp.zeros_like(alpha))
    phi_accepted = jnp.where(took, phi, phi0)
    status = jnp.where(
        ~searching,
        jnp.int32(0),
        jnp.where(
            linear, jnp.int32(1), jnp.where(~sufficient, jnp.int32(2), jnp.int32(0))
        ),
    )
    active = (status == 1) | (status == 2)
    return accepted, phi_accepted, status, active


def _armijo_trial(status, alpha, accepted, factor):
    f = jnp.asarray(factor, alpha.dtype)
    return jnp.where(
        status == 1, alpha / f, jnp.where(status == 2, alpha * f * f, accepted)
    )


def _armijo_update(
    status,
    trial,
    accepted,
    phi_acc,
    phi,
    phi_trial,
    phi0,
    derphi0,
    sigma_dec,
    minstep,
):
    s_dec = jnp.asarray(sigma_dec, trial.dtype)
    ms = jnp.asarray(minstep, trial.dtype)
    is_inc = status == 1
    is_bt = status == 2
    inc_take = is_inc & (phi_trial < phi)
    armijo = phi_trial <= phi0 + trial * s_dec * derphi0
    bt_below = is_bt & (~armijo) & (trial < ms)
    bt_take = is_bt & (armijo | ((trial < ms) & (phi_trial < phi0)))
    bt_fail = bt_below & (~(phi_trial < phi0))
    take = inc_take | bt_take
    next_acc = jnp.where(
        take, trial, jnp.where(bt_fail, jnp.zeros_like(accepted), accepted)
    )
    next_phi = jnp.where(take, phi_trial, jnp.where(bt_fail, phi0, phi_acc))
    next_status = jnp.where(
        is_inc | bt_take,
        jnp.int32(0),
        jnp.where(bt_fail, jnp.int32(3), status),
    )
    active = (next_status == 1) | (next_status == 2)
    return next_acc, next_phi, next_status, bt_fail, active


def _armijo_finalize(status, derphi0, accepted, start, searching, minstep):
    ms = jnp.asarray(minstep, accepted.dtype)
    one = jnp.asarray(1.0, accepted.dtype)
    failed = status == 3
    magnitude = jnp.maximum(-derphi0, ms)
    retry = jnp.minimum(one / jnp.sqrt(magnitude), one)
    selected = jnp.where(failed, retry, accepted)
    step = jnp.where(searching, selected, start)
    return step, failed


@jit_without_autotuning
def _decisions(failed, active):
    return jnp.stack((jnp.any(failed), jnp.any(active)))


class _ArmijoExec:
    start = staticmethod(jit_without_autotuning(_armijo_start))
    classify = staticmethod(jit_without_autotuning(_armijo_classify))
    trial = staticmethod(jit_without_autotuning(_armijo_trial))
    update = staticmethod(jit_without_autotuning(_armijo_update))
    finalize = staticmethod(jit_without_autotuning(_armijo_finalize))
    any_true = staticmethod(lambda m: bool(jnp.any(m).item()))
    equal = staticmethod(lambda a, b: bool(jnp.all(a == b).item()))
    decisions = staticmethod(lambda f, a: _decisions(f, a).tolist())
    failed_indices = staticmethod(lambda f: np.flatnonzero(np.asarray(f)).tolist())


class _CompactExec:
    float64 = staticmethod(lambda v: v.astype(jnp.float64))
    cast = staticmethod(lambda v, dt: v.astype(dt))
    mv = mm = bmm = staticmethod(jnp.matmul)
    einsum = staticmethod(jnp.einsum)
    triu = staticmethod(jnp.triu)
    roll = staticmethod(lambda v, shift, dims: jnp.roll(v, shift, axis=dims))
    diagonal = staticmethod(lambda v: jnp.diagonal(v, axis1=-2, axis2=-1))
    solve_triangular = staticmethod(
        lambda m, v, *, upper: jax.scipy.linalg.solve_triangular(m, v, lower=not upper)
    )

    @staticmethod
    def fill_diagonal_where(value, mask, fill):
        idx = jnp.arange(value.shape[-1])
        return value.at[..., idx, idx].set(
            jnp.where(mask, fill, _CompactExec.diagonal(value))
        )


def compact_direction_core(
    gradient,
    differences,
    steps,
    history_start,
    index=None,
    *,
    shape=None,
    rotate=True,
    pose_major=False,
    precomputed_sy=None,
    promoted_history=None,
):
    if shape is not None:
        gradient = _pad(gradient, index, shape)
    unbatched = gradient.ndim == 1
    poses = 1 if unbatched else gradient.shape[0]
    with jax.enable_x64(True):
        result = compact_lbfgs_direction(
            gradient,
            differences,
            steps,
            history_start if rotate else 0,
            execution=_CompactExec,
            single_segment=poses == 1 and gradient.dtype == jnp.float32,
            use_bmm=not unbatched and poses > 1,
            rotate_history=rotate,
            promoted_history=promoted_history,
            pose_major=pose_major,
            precomputed_sy=precomputed_sy,
        )
    if shape is None:
        return result
    flat = result.reshape(-1)
    return flat if index is None else flat[index]


def _prepare_segments_host(ids_np):
    flat = np.asarray(ids_np, dtype=np.int32).reshape(-1)
    if np.any(flat < 0):
        raise AssertionError("segment_ids must be non-negative")
    n_seg = int(flat.max()) + 1
    if n_seg == 1 and flat.size:
        return flat, 1, int(flat.size), True, None
    counts = np.bincount(flat, minlength=n_seg)
    if np.any(counts <= 0):
        raise AssertionError("segment_ids must not skip a segment")
    seg_size = max(1, int(counts.max()))
    if np.all(counts == seg_size) and np.array_equal(
        flat, np.repeat(np.arange(n_seg, dtype=np.int32), seg_size)
    ):
        return flat, n_seg, seg_size, True, None
    order = np.argsort(flat, kind="stable")
    ranks = np.arange(flat.size, dtype=np.int32) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    inv = np.empty_like(order, dtype=np.int32)
    inv[order] = ranks
    return flat, n_seg, seg_size, False, (flat * seg_size + inv).astype(np.int32)


def _per_element(values, ids):
    return values[0] if values.size == 1 else values[ids]


def _pad(values, index, shape):
    if index is None:
        return values.reshape(shape)
    return (
        jnp.zeros(shape[0] * shape[1], values.dtype)
        .at[index]
        .set(values)
        .reshape(shape)
    )


def _restore_checkpoint(checkpoint, x, ids, mask, settings):
    if checkpoint is None:
        return {}
    for name, value in (("x", x), ("segment_ids", ids), ("grad_mask", mask)):
        saved = np.asarray(checkpoint[name])
        if saved.shape != value.shape or not np.array_equal(saved, np.asarray(value)):
            raise ValueError(f"Armijo checkpoint {name} does not match this execution")
    if np.asarray(checkpoint["x"]).dtype != x.dtype:
        raise ValueError("Armijo checkpoint coordinate dtype does not match")
    state = checkpoint["state"]
    cap = settings["history_size"]
    if state["old_dirs_mat"].shape[0] != cap:
        raise ValueError("Armijo checkpoint history capacity does not match settings")
    restored = jax.tree.map(
        lambda v: (
            jax.device_put(v, x.device) if isinstance(v, (jax.Array, np.ndarray)) else v
        ),
        state,
    )
    count = restored.get("history_count", 0)
    for key in ("old_dirs_mat", "old_stps_mat"):
        restored[key] = (
            restored[key].at[count:].set(0)
            if restored.get("history_start", 0) == 0 and count < cap
            else jnp.array(restored[key], copy=True)
        )
    return restored


def _update_convergence(
    grad,
    loss,
    prev_loss,
    converged,
    stalled,
    needs_reset,
    small_steps,
    index,
    gtol,
    atol,
    rtol,
    patience,
    *,
    shape,
    has_gtol,
    has_atol,
    has_rtol,
):
    newly = jnp.zeros_like(converged)
    small_g = _pad(jnp.abs(grad), index, shape).max(-1) <= gtol if has_gtol else None
    if has_gtol:
        newly |= small_g if (not has_atol and not has_rtol) else (needs_reset & small_g)
    dE = jnp.abs(loss - prev_loss)
    small = jnp.zeros_like(converged)
    if has_atol:
        small |= dE <= atol
    if has_rtol:
        small |= (2 * dE / (jnp.abs(loss) + jnp.abs(prev_loss) + 1e-10)) <= rtol
    small_steps = jnp.where(
        needs_reset, small_steps, jnp.where(small, small_steps + 1, 0)
    )
    e_conv = small_steps >= patience
    if small_g is not None:
        e_conv &= small_g
    converged = converged | newly | e_conv
    return converged, small_steps, (converged | stalled).sum()


class _LSCarry(NamedTuple):
    alpha: Any
    phi: Any
    x: Any
    grad: Any
    accepted: Any
    phi_acc: Any
    status: Any
    active: Any
    evals: Any
    any_fail: Any
    fail_mask: Any
    fail_step: Any
    fail_phi: Any
    fail_phi0: Any
    fail_gtd: Any


class _LoopCarry(NamedTuple):
    x: Any
    grad: Any
    loss: Any
    prev_grad: Any
    prev_loss: Any
    x_ref: Any
    old_dirs: Any
    old_stps: Any
    sy: Any
    t: Any
    converged: Any
    stalled: Any
    needs_reset: Any
    was_reset: Any
    small_steps: Any
    hist_start: Any
    hist_count: Any
    n_iter: Any
    steps: Any
    func_evals: Any
    done: Any
    any_fail: Any
    fail_mask: Any
    fail_step: Any
    fail_phi: Any
    fail_phi0: Any
    fail_gtd: Any


def _get_compiled_loop(
    val_fn,
    vg_fn,
    cache_key,
    *,
    shape,
    dense,
    hist_cap,
    can_wrap,
    minstep,
    has_gradtol,
    has_atol,
    has_rtol,
    fixed_iterations,
    value_only_line_search,
    cuda_graph,
):
    key = (
        cache_key,
        shape,
        dense,
        hist_cap,
        can_wrap,
        float(minstep),
        has_gradtol,
        has_atol,
        has_rtol,
        fixed_iterations,
        value_only_line_search,
    )
    if key in _COMPILED_LOOPS:
        return _COMPILED_LOOPS[key]
    n_seg = shape[0]

    def run_loop(
        x0,
        ids,
        index,
        flat_mask,
        operands,
        init_state,
        max_iter,
        lr,
        gradtol,
        atol,
        rtol,
        patience,
    ):
        def _per_el(values):
            if n_seg == 1:
                return values[0]
            if dense:
                return jnp.broadcast_to(values[:, None], shape).reshape(-1)
            return values[ids]

        def eval_vg(x_flat):
            vals, grad = vg_fn(x_flat, operands)
            grad = grad.reshape(-1)
            return vals.astype(x_flat.dtype).reshape((n_seg,)), (
                grad if flat_mask is None else grad * flat_mask
            )

        def eval_val(x_flat):
            return val_fn(x_flat, operands).astype(x_flat.dtype).reshape((n_seg,))

        init_loss, init_grad = eval_vg(x0)
        (
            old_dirs0,
            old_stps0,
            sy0,
            x_ref0,
            prev_g0,
            prev_l0,
            t0,
            conv0,
            stall0,
            nr0,
            wr0,
            ss0,
            hs0,
            hc0,
            ni0,
            fe0,
            has_t0,
        ) = init_state
        cap = old_dirs0.shape[1]
        zero_seg, false_seg = jnp.zeros((n_seg,), x0.dtype), jnp.zeros(
            (n_seg,), jnp.bool_
        )
        carry0 = _LoopCarry(
            x0,
            init_grad,
            init_loss,
            jnp.where(ni0 > 0, prev_g0, init_grad),
            jnp.where(ni0 > 0, prev_l0, init_loss),
            x_ref0,
            old_dirs0,
            old_stps0,
            sy0,
            jnp.where(has_t0, t0, jnp.full((n_seg,), lr, x0.dtype)),
            conv0,
            stall0,
            nr0,
            wr0,
            ss0,
            hs0,
            hc0,
            ni0,
            jnp.int32(0),
            fe0 + jnp.int32(1),
            jnp.bool_(False),
            jnp.bool_(False),
            false_seg,
            zero_seg,
            zero_seg,
            zero_seg,
            zero_seg,
        )

        def body(c: _LoopCarry):
            next_ni = c.n_iter + jnp.int32(1)
            is_first = next_ni == jnp.int32(1)
            y, s = c.grad - c.prev_grad, c.x - c.x_ref
            keep = (~is_first) & (_pad(y * s, index, shape).sum(-1) > 1e-6)
            any_keep, keep_e = jnp.any(keep), _per_el(keep)
            slot = jnp.where(c.hist_count < cap, c.hist_count, c.hist_start)

            def _write_slot(_):
                with jax.enable_x64(True):
                    y_p = _pad(
                        jnp.where(keep_e, y, jnp.zeros_like(y)), index, shape
                    ).astype(jnp.float64)
                    s_p = _pad(
                        jnp.where(keep_e, s, jnp.zeros_like(s)), index, shape
                    ).astype(jnp.float64)
                    od_n = c.old_dirs.at[:, slot, :].set(y_p)
                    os_n = c.old_stps.at[:, slot, :].set(s_p)
                    row = jnp.matmul(od_n, s_p[..., None]).squeeze(-1)
                    col = jnp.matmul(os_n, y_p[..., None]).squeeze(-1)
                    sy_n = c.sy.at[:, slot, :].set(row).at[:, :, slot].set(col)
                    return od_n, os_n, sy_n

            od, os_, sy = jax.lax.cond(
                any_keep,
                _write_slot,
                lambda _: (c.old_dirs, c.old_stps, c.sy),
                None,
            )
            x_ref = jnp.where(keep_e, c.x, c.x_ref)
            wrapped = c.hist_count >= cap
            hs = jnp.where(
                is_first,
                jnp.int32(0),
                jnp.where(
                    any_keep & wrapped,
                    (c.hist_start + jnp.int32(1)) % jnp.int32(cap),
                    c.hist_start,
                ),
            )
            hc = jnp.where(
                is_first,
                jnp.int32(0),
                jnp.where(
                    any_keep & (~wrapped), c.hist_count + jnp.int32(1), c.hist_count
                ),
            )

            d = jax.lax.cond(
                is_first | (hc == 0),
                lambda _: -c.grad,
                lambda _: compact_direction_core(
                    c.grad,
                    od,
                    os_,
                    hs,
                    index,
                    shape=shape,
                    rotate=can_wrap,
                    pose_major=True,
                    precomputed_sy=sy,
                    promoted_history=(od, os_),
                ),
                None,
            )

            def _do_reset(_):
                kh = ~c.needs_reset[:, None, None]
                nr_e = _per_el(c.needs_reset)
                return (
                    c.needs_reset,
                    jnp.where(kh, od, jnp.zeros_like(od)),
                    jnp.where(kh, os_, jnp.zeros_like(os_)),
                    jnp.where(kh, sy, jnp.zeros_like(sy)),
                    jnp.where(nr_e, -c.grad, d),
                    jnp.where(nr_e, c.x, x_ref),
                )

            was_reset, od, os_, sy, d, x_ref = jax.lax.cond(
                jnp.any(c.needs_reset),
                _do_reset,
                lambda _: (jnp.zeros_like(c.was_reset), od, os_, sy, d, x_ref),
                None,
            )
            inactive = c.converged | c.stalled
            d = jnp.where(_per_el(inactive), jnp.zeros_like(d), d)
            t = jnp.where(is_first, jnp.full_like(c.t, lr), c.t)

            gtd = _pad(c.grad * d, index, shape).sum(-1)
            d = jnp.where(
                _per_el((gtd > -1e-5) & (~inactive)),
                d * (-jnp.sign(c.grad * d)),
                d,
            )
            gtd = _pad(c.grad * d, index, shape).sum(-1)
            d = jnp.where(_per_el((gtd > -1e-5) & (~inactive)), -c.grad, d)
            gtd = _pad(c.grad * d, index, shape).sum(-1)

            searching = (~inactive) & (gtd < 0)
            start_t = jnp.minimum(
                t / jnp.asarray(0.5, t.dtype), jnp.asarray(1.0, t.dtype)
            )
            a0 = _armijo_start(searching, start_t)
            xt0 = c.x + d * _per_el(a0)
            phi0_t, g_t0 = (
                (eval_val(xt0), c.grad) if value_only_line_search else eval_vg(xt0)
            )
            acc0, pacc0, st0, act0 = _armijo_classify(
                searching, a0, phi0_t, c.loss, gtd, 0.8, 0.1
            )
            ls0 = _LSCarry(
                a0,
                phi0_t,
                xt0,
                g_t0,
                acc0,
                pacc0,
                st0,
                act0,
                jnp.int32(1),
                c.any_fail,
                c.fail_mask,
                c.fail_step,
                c.fail_phi,
                c.fail_phi0,
                c.fail_gtd,
            )

            def ls_body(lc: _LSCarry):
                ts = _armijo_trial(lc.status, lc.alpha, lc.accepted, 0.5)
                xtr = c.x + d * _per_el(ts)
                ptr, gtr = (
                    (eval_val(xtr), lc.grad) if value_only_line_search else eval_vg(xtr)
                )
                acc, pacc, st, fls, act = _armijo_update(
                    lc.status,
                    ts,
                    lc.accepted,
                    lc.phi_acc,
                    lc.phi,
                    ptr,
                    c.loss,
                    gtd,
                    0.1,
                    minstep,
                )
                hit = jnp.any(fls)
                return _LSCarry(
                    ts,
                    ptr,
                    xtr,
                    gtr,
                    acc,
                    pacc,
                    st,
                    act,
                    lc.evals + jnp.int32(1),
                    lc.any_fail | hit,
                    jnp.where(hit, fls, lc.fail_mask),
                    jnp.where(hit, ts, lc.fail_step),
                    jnp.where(hit, ptr, lc.fail_phi),
                    jnp.where(hit, c.loss, lc.fail_phi0),
                    jnp.where(hit, gtd, lc.fail_gtd),
                )

            ls = jax.lax.while_loop(lambda lc: jnp.any(lc.active), ls_body, ls0)
            if value_only_line_search:
                x_new = c.x + d * _per_el(ls.accepted)
                _, new_grad = eval_vg(x_new)
                loss_new, step_evals = ls.phi_acc, ls.evals + jnp.int32(1)
            else:

                def _revert(_):
                    xa = c.x + d * _per_el(ls.accepted)
                    lv, gv = eval_vg(xa)
                    return xa, lv, gv

                x_new, loss_new, new_grad = jax.lax.cond(
                    jnp.all(ls.alpha == ls.accepted),
                    lambda _: (ls.x, ls.phi, ls.grad),
                    _revert,
                    None,
                )
                step_evals = ls.evals

            next_t, failed = _armijo_finalize(
                ls.status, gtd, ls.accepted, start_t, searching, minstep
            )
            stalled = c.stalled | (failed & was_reset)
            needs_reset = failed & (~was_reset)
            if fixed_iterations:
                converged, small_steps, done = (
                    c.converged,
                    c.small_steps,
                    jnp.bool_(False),
                )
            else:
                converged, small_steps, n_done = _update_convergence(
                    new_grad,
                    loss_new,
                    c.loss,
                    c.converged,
                    stalled,
                    needs_reset,
                    c.small_steps,
                    index,
                    gradtol,
                    atol,
                    rtol,
                    patience,
                    shape=shape,
                    has_gtol=has_gradtol,
                    has_atol=has_atol,
                    has_rtol=has_rtol,
                )
                done = n_done == jnp.int32(n_seg)
            return _LoopCarry(
                x_new,
                new_grad,
                loss_new,
                c.grad,
                c.loss,
                x_ref,
                od,
                os_,
                sy,
                next_t,
                converged,
                stalled,
                needs_reset,
                was_reset,
                small_steps,
                hs,
                hc,
                next_ni,
                c.steps + jnp.int32(1),
                c.func_evals + step_evals,
                done,
                ls.any_fail,
                ls.fail_mask,
                ls.fail_step,
                ls.fail_phi,
                ls.fail_phi0,
                ls.fail_gtd,
            )

        return init_loss, jax.lax.while_loop(
            lambda c: (c.steps < max_iter) & (~c.done), body, carry0
        )

    compiled = jit_without_autotuning(run_loop)
    if cuda_graph is not None:
        compiled = with_cuda_graph(compiled, cuda_graph)
    if len(_COMPILED_LOOPS) >= 16:
        del _COMPILED_LOOPS[next(iter(_COMPILED_LOOPS))]
    _COMPILED_LOOPS[key] = compiled
    return compiled


class _Optimizer(SegmentedLBFGSPolicy):
    """Eager fallback for opaque Python callables and verbose trajectories."""

    def __init__(self, x, segment_ids, layout, settings):
        self.x, self.settings, self.state, self._last_loss_vec = (
            x.reshape(-1),
            settings,
            {},
            None,
        )
        validate_settings(settings, settings["value_only_line_search"])
        self._minstep, self.verbose, self.value_only_line_search = (
            settings["minstep"],
            settings["verbose"],
            settings["value_only_line_search"],
        )
        (
            self._segment_ids,
            self._n_segments,
            self._segment_size,
            self._segments_are_dense,
            self._pad_index,
        ) = layout

    def _setup_group(self):
        return self.settings

    def _setup_parameter(self):
        return self.x

    def _setup_state(self, _):
        return self.state

    def _dtype_tolerance(self):
        return float(np.finfo(self.x.dtype).eps ** 0.5)

    def _setup_vectors(self, _):
        return (self.x, self.gradient)

    @staticmethod
    def _allocate(shape, ref, kind, *, zero):
        return jnp.zeros(
            shape, {"real": ref.dtype, "bool": jnp.bool_, "index": jnp.int32}[kind]
        )

    @staticmethod
    def _state_cast(v, k):
        return v.astype(jnp.bool_ if k == "bool" else jnp.int32)

    _empty_like = staticmethod(jnp.empty_like)
    _copy = staticmethod(lambda _, s: s)
    _clone = staticmethod(lambda v: v)
    _zero = _zeros_like = staticmethod(jnp.zeros_like)
    _where = staticmethod(jnp.where)
    _abs = staticmethod(jnp.abs)
    _sign = staticmethod(jnp.sign)
    _any_true = staticmethod(_ArmijoExec.any_true)
    _count_true = staticmethod(lambda v: int(jnp.sum(v).item()))
    _total_loss = staticmethod(lambda v: float(jnp.sum(v).item()))
    _cap_step = staticmethod(lambda v, m: jnp.minimum(v, m))
    _steepest_direction = staticmethod(lambda _, g: -g)
    _freeze_direction = staticmethod(lambda d, a: d * a)
    _finalize_search = staticmethod(_ArmijoExec.finalize)
    _line_search = staticmethod(
        partial(armijo_linesearch_segmented, execution=_ArmijoExec, combine_checks=True)
    )

    def _wrap_closure(self, closure):
        def wrapped():
            values = closure()
            if values.size != self._n_segments:
                raise ValueError("objective must return one energy per segment")
            if values.dtype != self.x.dtype:
                if values.dtype.itemsize > self.x.dtype.itemsize:
                    raise TypeError(
                        "objective precision exceeds optimizer parameter precision"
                    )
                values = values.astype(self.x.dtype)
            self._last_loss_vec = values.reshape(self._n_segments)
            return self._last_loss_vec

        return wrapped

    @property
    def _storage_index(self):
        return None if self._segments_are_dense else self._pad_index

    def _seg_sum(self, v):
        return _pad(v, self._storage_index, (self._n_segments, self._segment_size)).sum(
            -1
        )

    def _seg_amax(self, v):
        return _pad(v, self._storage_index, (self._n_segments, self._segment_size)).max(
            -1
        )

    def _per_element(self, v):
        return _per_element(v, self._segment_ids)

    def _initial_step(self, x, v):
        return jnp.full((self._n_segments,), v, x.dtype)

    def _update_trial(self, ctx, step):
        self.x = ctx.x = ctx.x_backup + ctx.d * self._per_element(step)

    def _current_gradient(self, _ctx):
        return self.gradient

    def _write_history(self, ctx, index, y, s, keep):
        ke, shp = self._per_element(keep), ctx.old_dirs_mat.shape[1:]
        ctx.old_dirs_mat = ctx.old_dirs_mat.at[index].set(
            _pad(jnp.where(ke, y, 0), self._storage_index, shp)
        )
        ctx.old_stps_mat = ctx.old_stps_mat.at[index].set(
            _pad(jnp.where(ke, s, 0), self._storage_index, shp)
        )
        ctx.x_ref = jnp.where(ke, ctx.x, ctx.x_ref)

    def _history_direction_for(self, ctx):
        return compact_direction_core(
            ctx.flat_grad,
            ctx.old_dirs_mat,
            ctx.old_stps_mat,
            jnp.asarray(ctx.history_start, jnp.int32),
            self._storage_index,
            shape=(self._n_segments, self._segment_size),
        )

    @staticmethod
    def _reset_history(ctx):
        keep = ~ctx.needs_reset[None, :, None]
        ctx.old_dirs_mat, ctx.old_stps_mat = jnp.where(
            keep, ctx.old_dirs_mat, 0
        ), jnp.where(keep, ctx.old_stps_mat, 0)


def armijo_minimize(
    fn,
    x0,
    *,
    segment_ids=None,
    grad_mask=None,
    value_and_grad=None,
    value_only=None,
    checkpoint=None,
    _compiled_objective=None,
    **settings,
):
    """Minimize independent segments using mature TMol settings and native search."""
    if checkpoint is not None:
        if not isinstance(checkpoint, dict) or checkpoint.get("version") != 1:
            raise ValueError("unsupported Armijo checkpoint version")
        if not {"x", "segment_ids", "grad_mask", "settings", "state"}.issubset(
            checkpoint
        ):
            raise ValueError("incomplete Armijo checkpoint")
        settings = dict(checkpoint["settings"], **settings)
        segment_ids = checkpoint["segment_ids"] if segment_ids is None else segment_ids
        grad_mask = checkpoint["grad_mask"] if grad_mask is None else grad_mask
    unknown = settings.keys() - LBFGS_DEFAULTS.keys()
    if unknown:
        raise TypeError("unknown optimizer settings: " + ", ".join(sorted(unknown)))
    settings = dict(LBFGS_DEFAULTS, **settings)
    validate_settings(settings, settings["value_only_line_search"])
    x = jnp.asarray(x0)
    if x.dtype not in (jnp.float32, jnp.float64) or not x.size:
        raise TypeError("x0 must be a nonempty float32/float64 array")
    if settings["max_iter"] < 0 or settings["history_size"] < 1:
        raise ValueError("max_iter must be nonnegative and history_size positive")
    ids_np = (
        np.zeros(x.shape, dtype=np.int32)
        if segment_ids is None
        else np.asarray(segment_ids)
    )
    if ids_np.shape != x.shape or not np.issubdtype(ids_np.dtype, np.integer):
        raise ValueError("segment_ids must be integers with the parameter shape")
    mask = None if grad_mask is None else jnp.asarray(grad_mask, bool)
    if mask is not None and mask.shape != x.shape:
        raise ValueError("grad_mask must have the parameter shape")
    ids_flat_np, n_seg, seg_size, dense, pad_np = _prepare_segments_host(ids_np)
    device = x.device
    with jax.default_device(device):
        ids_dev = jax.device_put(ids_flat_np.reshape(x.shape), device)
        pad_dev = None if pad_np is None else jax.device_put(pad_np, device)
        flat_mask = None if mask is None else jax.device_put(mask, device).reshape(-1)
        mask = None if mask is None else jax.device_put(mask, device)
        restored = _restore_checkpoint(checkpoint, x, ids_dev, mask, settings)
        ck_mask = jnp.ones(x.shape, bool) if mask is None else mask

        if _compiled_objective is not None and not settings["verbose"]:
            val_fn, vg_fn, operands, obj_key, cuda_graph = _compiled_objective
            dtol = float(np.finfo(x.dtype).eps ** 0.5)
            for name in ("rtol", "atol"):
                if settings[name] is not None and 0 < settings[name] < dtol:
                    print(
                        f"  WARNING: {name} ({settings[name]}) is too low for dtype! ({dtol})"
                    )
            full_cap = settings["history_size"]
            hist_cap = _bucket_history_capacity(
                full_cap, settings["max_iter"], checkpoint is not None
            )
            can_wrap = (checkpoint is not None) or (settings["max_iter"] - 1 > hist_cap)
            zseg, fseg, x_flat = (
                jnp.zeros((n_seg,), x.dtype),
                jnp.zeros((n_seg,), jnp.bool_),
                x.reshape(-1),
            )
            with jax.enable_x64(True):
                if "old_dirs_mat" in restored:
                    od0 = restored["old_dirs_mat"].swapaxes(0, 1).astype(jnp.float64)
                    os0 = restored["old_stps_mat"].swapaxes(0, 1).astype(jnp.float64)
                    sy0 = jnp.matmul(os0, od0.swapaxes(-2, -1))
                else:
                    od0 = jnp.zeros((n_seg, hist_cap, seg_size), jnp.float64)
                    os0 = jnp.zeros((n_seg, hist_cap, seg_size), jnp.float64)
                    sy0 = jnp.zeros((n_seg, hist_cap, hist_cap), jnp.float64)
            init_state = (
                od0,
                os0,
                sy0,
                restored.get("x_ref", x_flat),
                restored.get("prev_flat_grad", jnp.zeros_like(x_flat)),
                restored.get("prev_loss_vec", zseg),
                restored["t"] if restored.get("t") is not None else zseg,
                *(
                    restored.get(k, fseg).astype(jnp.bool_)
                    for k in ("converged", "stalled", "needs_reset", "was_reset")
                ),
                restored.get("small_steps", jnp.zeros((n_seg,), jnp.int32)).astype(
                    jnp.int32
                ),
                *(
                    jnp.int32(restored.get(k, 0))
                    for k in ("history_start", "history_count", "n_iter", "func_evals")
                ),
                jnp.bool_(restored.get("t") is not None),
            )
            loop = _get_compiled_loop(
                val_fn,
                vg_fn,
                obj_key,
                shape=(n_seg, seg_size),
                dense=dense,
                hist_cap=hist_cap,
                can_wrap=can_wrap,
                minstep=settings["minstep"],
                has_gradtol=settings["gradtol"] is not None,
                has_atol=settings["atol"] is not None,
                has_rtol=settings["rtol"] is not None,
                fixed_iterations=settings["fixed_iterations"],
                value_only_line_search=settings["value_only_line_search"],
                cuda_graph=cuda_graph,
            )
            with jax.enable_x64(True):
                init_loss, out = loop(
                    x_flat,
                    ids_dev.reshape(-1),
                    pad_dev,
                    flat_mask,
                    operands,
                    init_state,
                    jnp.int32(settings["max_iter"]),
                    jnp.asarray(settings["lr"], x.dtype),
                    *(
                        jnp.asarray(
                            0.0 if settings[k] is None else settings[k], x.dtype
                        )
                        for k in ("gradtol", "atol", "rtol")
                    ),
                    jnp.int32(settings["patience"]),
                )
            od_out = out.old_dirs.swapaxes(0, 1).astype(x.dtype)
            os_out = out.old_stps.swapaxes(0, 1).astype(x.dtype)
            if hist_cap < full_cap:
                pad = ((0, full_cap - hist_cap), (0, 0), (0, 0))
                od_out = jnp.pad(od_out, pad)
                os_out = jnp.pad(os_out, pad)
            meta = np.asarray(
                jnp.stack(
                    (
                        out.hist_start,
                        out.hist_count,
                        out.n_iter,
                        out.func_evals,
                        out.any_fail.astype(jnp.int32),
                        jnp.any(out.needs_reset).astype(jnp.int32),
                        jnp.any(out.was_reset).astype(jnp.int32),
                        jnp.any(out.converged | out.stalled).astype(jnp.int32),
                    )
                )
            )
            if meta[4]:
                report_inaccurate_gradient(
                    out.fail_mask,
                    out.fail_step,
                    out.fail_phi,
                    out.fail_phi0,
                    out.fail_gtd,
                    _ArmijoExec,
                )
            state = dict(
                d=jnp.zeros_like(out.x),
                x_backup=out.x,
                converged=out.converged,
                stalled=out.stalled,
                t=out.t,
                history_start=int(meta[0]),
                history_count=int(meta[1]),
                old_dirs_mat=od_out,
                old_stps_mat=os_out,
                prev_flat_grad=out.prev_grad,
                prev_loss_vec=out.prev_loss,
                x_ref=out.x_ref,
                needs_reset=out.needs_reset,
                was_reset=out.was_reset,
                small_steps=out.small_steps,
                n_iter=int(meta[2]),
                func_evals=int(meta[3]),
                any_needs_reset=bool(meta[5]),
                any_was_reset=bool(meta[6]),
                any_inactive=bool(meta[7]),
            )
            x_out, grad_out, loss_out = (
                out.x.reshape(x.shape),
                out.grad.reshape(x.shape),
                out.loss,
            )
        else:
            opt = _Optimizer(
                x,
                ids_dev,
                (ids_dev.reshape(-1), n_seg, seg_size, dense, pad_dev),
                settings,
            )
            opt.state = restored
            evaluate = (
                None
                if value_and_grad is not None
                else jit_without_autotuning(
                    jax.value_and_grad(
                        lambda f: (
                            fn(f.reshape(x.shape)).sum(),
                            fn(f.reshape(x.shape)),
                        ),
                        has_aux=True,
                    )
                )
            )
            value_only = (
                jit_without_autotuning(lambda f: fn(f.reshape(x.shape)))
                if value_only is None
                else value_only
            )

            def closure():
                if value_and_grad is None:
                    (_, values), grad = evaluate(opt.x)
                else:
                    values, grad = value_and_grad(opt.x.reshape(x.shape))
                    grad = grad.reshape(-1)
                opt.gradient = grad if flat_mask is None else grad * flat_mask
                return values

            init_loss = opt.step(closure, lambda: value_only(opt.x.reshape(x.shape)))
            state, x_out, grad_out, loss_out = (
                opt.state,
                opt.x.reshape(x.shape),
                opt.gradient.reshape(x.shape),
                opt._last_loss_vec,
            )

        return {
            "x": x_out,
            "initial_fun": init_loss.sum(),
            "fun": loss_out.sum(),
            "per_segment_fun": loss_out,
            "grad": grad_out,
            "n_iter": state["n_iter"],
            "func_evals": state["func_evals"],
            "converged": state["converged"],
            "stalled": state["stalled"],
            "state": state,
            "checkpoint": dict(
                version=1,
                x=x_out,
                segment_ids=ids_dev,
                grad_mask=ck_mask,
                settings=dict(settings),
                state=dict(state),
            ),
        }
