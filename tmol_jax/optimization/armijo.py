"""JAX execution of the common mature segmented L-BFGS/Armijo policy."""

from collections import namedtuple
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np

from tmol_core.optimization import armijo as _ca, lbfgs as _cl, setup as _cs
from tmol_core.optimization.segmented import SegmentedLBFGSPolicy
from tmol_jax._compilation import jit_without_autotuning as _jit, with_cuda_graph
from tmol_jax.score._execution import _sum_value_and_grad

_HIST_BUCKETS = (8, 16, 32, 50, 64, 100)
_I32 = jnp.int32
_HISTORY = ("old_dirs_mat", "old_stps_mat")
_COUNTERS = ("history_start", "history_count", "n_iter", "func_evals")
_FLAGS = ("converged", "stalled", "needs_reset", "was_reset")


def _bucket_history_capacity(history_size, max_iter, has_checkpoint):
    if has_checkpoint:
        return history_size
    needed = int(max_iter) - 1
    if needed <= 0:
        return 0
    return min(
        history_size, next((b for b in _HIST_BUCKETS if needed <= b), history_size)
    )


def _minimum_step(minstep, dtype):
    v = jnp.asarray(minstep, dtype)
    return jnp.where(v > 0, v, jnp.asarray(jnp.finfo(dtype).tiny, dtype))


def _armijo_start(searching, alpha0):
    return jnp.where(searching, alpha0, jnp.zeros_like(alpha0))


def _armijo_classify(searching, alpha, phi, phi0, derphi0, sigma_inc, sigma_dec):
    dt, fin, d = alpha.dtype, jnp.isfinite(phi), phi - phi0
    lin = fin & (d <= alpha * jnp.asarray(sigma_inc, dt) * derphi0)
    suf = fin & (d <= alpha * jnp.asarray(sigma_dec, dt) * derphi0)
    took = searching & (lin | suf)
    acc = jnp.where(took, alpha, jnp.zeros_like(alpha))
    p_acc = jnp.where(took, phi, phi0)
    st = jnp.where(
        ~searching, _I32(0), jnp.where(lin, _I32(1), jnp.where(~suf, _I32(2), _I32(0)))
    )
    return acc, p_acc, st, (st == 1) | (st == 2)


def _armijo_trial(status, alpha, accepted, factor):
    f = jnp.asarray(factor, alpha.dtype)
    return jnp.where(
        status == 1, alpha / f, jnp.where(status == 2, alpha * f * f, accepted)
    )


def _armijo_update(
    status, trial, accepted, phi_acc, phi, phi_trial, phi0, derphi0, sigma_dec, minstep
):
    dt = trial.dtype
    s_dec, ms = jnp.asarray(sigma_dec, dt), _minimum_step(minstep, dt)
    is_inc, is_bt, fin = status == 1, status == 2, jnp.isfinite(phi_trial)
    armijo = fin & (phi_trial - phi0 <= trial * s_dec * derphi0)
    below, bt_imp = ~(trial >= ms), fin & (phi_trial < phi0)
    bt_take = is_bt & (armijo | (below & bt_imp))
    bt_fail = is_bt & (~armijo) & below & (~bt_imp)
    take = (is_inc & fin & (phi_trial < phi)) | bt_take
    n_acc = jnp.where(
        take, trial, jnp.where(bt_fail, jnp.zeros_like(accepted), accepted)
    )
    n_phi = jnp.where(take, phi_trial, jnp.where(bt_fail, phi0, phi_acc))
    n_st = jnp.where(is_inc | bt_take, _I32(0), jnp.where(bt_fail, _I32(3), status))
    return n_acc, n_phi, n_st, bt_fail, (n_st == 1) | (n_st == 2)


def _safe_step(base, direction, step_per_el):
    return jnp.where(step_per_el == 0, base, base + direction * step_per_el)


def _armijo_finalize(status, derphi0, accepted, start, searching, minstep):
    dt = accepted.dtype
    ms, one, failed = _minimum_step(minstep, dt), jnp.asarray(1.0, dt), status == 3
    retry = jnp.minimum(one / jnp.sqrt(jnp.maximum(-derphi0, ms)), one)
    return jnp.where(searching, jnp.where(failed, retry, accepted), start), failed


@_jit
def _decisions(failed, active):
    return jnp.stack((jnp.any(failed), jnp.any(active)))


class _ArmijoExec:
    start = staticmethod(_jit(_armijo_start))
    classify = staticmethod(_jit(_armijo_classify))
    trial = staticmethod(_jit(_armijo_trial))
    update = staticmethod(_jit(_armijo_update))
    finalize = staticmethod(_jit(_armijo_finalize))
    any_true = staticmethod(lambda m: bool(jnp.any(m).item()))
    equal = staticmethod(lambda a, b: bool(jnp.all(a == b).item()))
    decisions = staticmethod(lambda f, a: _decisions(f, a).tolist())
    failed_indices = staticmethod(lambda f: np.flatnonzero(np.asarray(f)).tolist())


class _CompactExec:
    float64 = staticmethod(lambda v: v.astype(jnp.float64))
    cast = staticmethod(lambda v, dt: v.astype(dt))
    mv = mm = bmm = staticmethod(jnp.matmul)
    einsum, triu = staticmethod(jnp.einsum), staticmethod(jnp.triu)
    roll = staticmethod(lambda v, shift, dims: jnp.roll(v, shift, axis=dims))
    diagonal = staticmethod(lambda v: jnp.diagonal(v, axis1=-2, axis2=-1))
    solve_triangular = staticmethod(
        lambda m, v, *, upper: jax.scipy.linalg.solve_triangular(m, v, lower=not upper)
    )

    @staticmethod
    def fill_diagonal_where(value, mask, fill):
        i = jnp.arange(value.shape[-1])
        return value.at[..., i, i].set(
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
    kw = dict(
        execution=_CompactExec,
        single_segment=poses == 1 and gradient.dtype == jnp.float32,
        use_bmm=not unbatched and poses > 1,
        rotate_history=rotate,
        promoted_history=promoted_history,
        pose_major=pose_major,
        precomputed_sy=precomputed_sy,
    )
    with jax.enable_x64(True):
        hs = history_start if rotate else 0
        result = _cl.compact_lbfgs_direction(gradient, differences, steps, hs, **kw)
    if shape is None:
        return result
    flat = result.reshape(-1)
    return flat if index is None else flat[index]


def _per_element(values, ids):
    return values[0] if values.size == 1 else values[ids]


def _pad(values, index, shape):
    if index is None:
        return values.reshape(shape)
    z = jnp.zeros(shape[0] * shape[1], values.dtype)
    return z.at[index].set(values).reshape(shape)


def _pad_history(state, rows, capacity):
    for key in _HISTORY:
        state[key] = jnp.pad(state[key][:rows], ((0, capacity - rows), (0, 0), (0, 0)))


def _restore_checkpoint(checkpoint, x, ids, mask, settings):
    if checkpoint is None:
        return {}
    for name, value in (("x", x), ("segment_ids", ids), ("grad_mask", mask)):
        saved = np.asarray(checkpoint[name])
        if saved.shape != value.shape or not np.array_equal(saved, np.asarray(value)):
            raise ValueError(f"Armijo checkpoint {name} does not match this execution")
    if np.asarray(checkpoint["x"]).dtype != x.dtype:
        raise ValueError("Armijo checkpoint coordinate dtype does not match")
    st, cap = checkpoint["state"], settings["history_size"]
    rows, cnt = st["old_dirs_mat"].shape[0], st["history_count"]
    if (
        cap != checkpoint["settings"]["history_size"]
        or st["old_stps_mat"].shape[0] != rows
        or not 0 <= cnt <= rows <= cap
        or (cnt < cap and st["history_start"] != 0)
    ):
        raise ValueError("Armijo checkpoint history capacity does not match settings")
    restored = jax.tree.map(
        lambda v: (
            jax.device_put(v, x.device) if isinstance(v, (jax.Array, np.ndarray)) else v
        ),
        st,
    )
    # Only a full circular history can wrap. Grow short eager checkpoints on
    # resume, zeroing unused rows consumed by the fixed-shape two-loop solve.
    if cnt < cap:
        _pad_history(restored, cnt, cap)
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
    max_g = _pad(jnp.abs(grad), index, shape).max(-1)
    finite_state = jnp.isfinite(loss) & jnp.isfinite(max_g)
    newly, small = jnp.zeros_like(converged), jnp.zeros_like(converged)
    small_g = max_g <= gtol if has_gtol else None
    if has_gtol:
        newly |= small_g if not (has_atol or has_rtol) else (needs_reset & small_g)
    dE = jnp.abs(loss - prev_loss)
    if has_atol:
        small |= dE <= atol
    if has_rtol:
        dt = loss.dtype
        zero, one, two, eps = (jnp.asarray(v, dt) for v in (0.0, 1.0, 2.0, 1e-10))
        abs_l, abs_p = jnp.abs(loss), jnp.abs(prev_loss)
        scale = jnp.maximum(abs_l, abs_p)
        large = scale >= jnp.asarray(0.25, dt) * jnp.finfo(dt).max
        s_scale = jnp.where(large, scale, one)
        # Barrier prevents XLA from distributing s_scale back into an
        # overflowing unscaled sum on ~1e38 FP32 losses.
        ratio = jax.lax.optimization_barrier(jnp.minimum(abs_l, abs_p) / s_scale)
        same_sign = (loss >= zero) == (prev_loss >= zero)
        d_over = jnp.where(same_sign, dE / s_scale, one + ratio)
        rdiff = jnp.where(
            large,
            (two * d_over) / (one + ratio + eps / s_scale),
            (two * dE) / (abs_l + abs_p + eps),
        )
        rdiff = jnp.where(
            jnp.isfinite(loss) & jnp.isfinite(prev_loss),
            rdiff,
            jnp.asarray(jnp.nan, dt),
        )
        small |= rdiff <= rtol
    small_steps = jnp.where(
        needs_reset, small_steps, jnp.where(small, small_steps + 1, 0)
    )
    e_conv = small_steps >= patience
    if small_g is not None:
        e_conv &= small_g
    converged = converged | ((newly | e_conv) & finite_state & ~stalled)
    return converged, small_steps, (converged | stalled).sum()


_Failure = namedtuple("_Failure", "mask step phi phi0 gtd")
_LSCarry = namedtuple("_LSCarry", "alpha trial acc active prog")
_LoopCarry = namedtuple("_LoopCarry", "pt prev hist ctrl counts status")


def _descent_direction(grad, d, inactive, per_element, index, shape):
    def slope(v):
        return _pad(grad * v, index, shape).sum(-1)

    d = jnp.where(
        per_element((slope(d) > -1e-5) & ~inactive), d * (-jnp.sign(grad * d)), d
    )
    d = jnp.where(per_element((slope(d) > -1e-5) & ~inactive), -grad, d)
    return d, slope(d)


@lru_cache(maxsize=16)
def _get_compiled_loop(val_fn, vg_fn, spec):
    shape, dense, can_wrap, minstep, tols_on, fixed_it, val_only, cuda_graph = spec
    n_seg = shape[0]
    checks = dict(zip(("has_gtol", "has_atol", "has_rtol"), tols_on))

    def run_loop(inputs, init_state, scalars):
        x0, ids, index, flat_mask, operands = inputs
        max_iter, lr, tols = scalars

        def _per_el(v):
            if dense and n_seg != 1:
                return jnp.broadcast_to(v[:, None], shape).reshape(-1)
            return _per_element(v, ids)

        def eval_vg(x_flat):
            vals, g = vg_fn(x_flat, *operands)
            g = g.reshape(-1)
            return (
                vals.astype(x_flat.dtype).reshape((n_seg,)),
                g if flat_mask is None else g * flat_mask,
            )

        def eval_val(x_flat):
            return val_fn(x_flat, *operands).astype(x_flat.dtype).reshape((n_seg,))

        init_loss, init_grad = eval_vg(x0)
        hist0, prev0, t0, flags0, small_s0, cnts0, has_t0 = init_state
        x_ref0, prev_g0, prev_l0 = prev0
        hs0, hc0, ni0, fe0 = cnts0
        cap = hist0[0].shape[1]
        z_seg, f_seg = jnp.zeros((n_seg,), x0.dtype), jnp.zeros((n_seg,), jnp.bool_)
        prev_init = (
            jnp.where(ni0 > 0, prev_g0, init_grad),
            jnp.where(ni0 > 0, prev_l0, init_loss),
            x_ref0,
        )
        t_init = jnp.where(has_t0, t0, jnp.full((n_seg,), lr, x0.dtype))
        cnt_init = (hs0, hc0, ni0, _I32(0), fe0 + _I32(1))
        f0, fail0 = jnp.bool_(False), _Failure(f_seg, z_seg, z_seg, z_seg, z_seg)
        carry0 = _LoopCarry(
            (x0, init_grad, init_loss),
            prev_init,
            hist0,
            (t_init, flags0, small_s0),
            cnt_init,
            (f0, f0, fail0),
        )

        def history_direction(c: _LoopCarry, is_first):
            # Fresh single-step runs cannot store a curvature pair. Keep this
            # static so XLA never traces the scatter or triangular solves.
            x_c, g_c, _ = c.pt
            prev_g, _, x_ref = c.prev
            hs, hc = c.counts[:2]
            if cap == 0:
                return c.hist, x_ref, hs0, hc0, -g_c
            y, s = g_c - prev_g, x_c - x_ref
            keep = (~is_first) & (_pad(y * s, index, shape).sum(-1) > 1e-6)
            any_k, keep_e = jnp.any(keep), _per_el(keep)
            slot = jnp.where(hc < cap, hc, hs)

            def _write_slot(_):
                with jax.enable_x64(True):
                    od_c, os_c, sy_c = c.hist
                    y_p, s_p = (
                        _pad(
                            jnp.where(keep_e, v, jnp.zeros_like(v)), index, shape
                        ).astype(jnp.float64)
                        for v in (y, s)
                    )
                    od_n = od_c.at[:, slot, :].set(y_p)
                    os_n = os_c.at[:, slot, :].set(s_p)
                    row = jnp.matmul(od_n, s_p[..., None]).squeeze(-1)
                    col = jnp.matmul(os_n, y_p[..., None]).squeeze(-1)
                    sy_n = sy_c.at[:, slot, :].set(row).at[:, :, slot].set(col)
                    return od_n, os_n, sy_n

            hist = jax.lax.cond(any_k, _write_slot, lambda _: c.hist, None)
            x_ref, wrapped = jnp.where(keep_e, x_c, x_ref), hc >= cap
            hs = jnp.where(any_k & wrapped, (hs + 1) % cap, hs)
            hc = hc + (any_k & ~wrapped).astype(_I32)
            hs, hc = jnp.where(is_first, 0, hs), jnp.where(is_first, 0, hc)
            od, os_, sy = hist
            kw = dict(
                shape=shape,
                rotate=can_wrap,
                pose_major=True,
                precomputed_sy=sy,
                promoted_history=(od, os_),
            )
            d = jax.lax.cond(
                is_first | (hc == 0),
                lambda _: -g_c,
                lambda _: compact_direction_core(g_c, od, os_, hs, index, **kw),
                None,
            )
            return hist, x_ref, hs, hc, d

        def body(c: _LoopCarry):
            x_c, g_c, l_c = c.pt
            t_c, (conv_c, stall_c, nr_c, wr_c), small_c = c.ctrl
            _, any_fail_c, fail_c = c.status
            next_ni = c.counts[2] + _I32(1)
            is_first = next_ni == _I32(1)
            hist, x_ref, hs, hc, d = history_direction(c, is_first)

            def _do_reset(_):
                kh, nr_e = ~nr_c[:, None, None], _per_el(nr_c)
                mats = tuple(jnp.where(kh, m, 0) for m in hist)
                return nr_c, mats, jnp.where(nr_e, -g_c, d), jnp.where(nr_e, x_c, x_ref)

            was_reset, hist, d, x_ref = jax.lax.cond(
                jnp.any(nr_c),
                _do_reset,
                lambda _: (jnp.zeros_like(wr_c), hist, d, x_ref),
                None,
            )
            inactive = conv_c | stall_c
            d = jnp.where(_per_el(inactive), jnp.zeros_like(d), d)
            t = jnp.where(is_first, jnp.full_like(t_c, lr), t_c)
            d, gtd = _descent_direction(g_c, d, inactive, _per_el, index, shape)
            searching, dt = (~inactive) & (gtd < 0), t.dtype
            start_t = jnp.minimum(t / jnp.asarray(0.5, dt), jnp.asarray(1.0, dt))

            def trial(alpha, grad):
                x = _safe_step(x_c, d, _per_el(alpha))
                phi, g = (eval_val(x), grad) if val_only else eval_vg(x)
                return phi, x, g

            a0 = _armijo_start(searching, start_t)
            init_tr = trial(a0, g_c)
            *acc0, act0 = _armijo_classify(
                searching, a0, init_tr[0], l_c, gtd, 0.8, 0.1
            )
            ls0 = _LSCarry(
                a0, init_tr, tuple(acc0), act0, (_I32(1), any_fail_c, fail_c)
            )

            def ls_body(lc: _LSCarry):
                acc, pacc, st = lc.acc
                ev_c, af_c, fl_c = lc.prog
                ts = _armijo_trial(st, lc.alpha, acc, 0.5)
                cand = trial(ts, lc.trial[2])
                *nacc, fls, act = _armijo_update(
                    st, ts, acc, pacc, lc.trial[0], cand[0], l_c, gtd, 0.1, minstep
                )
                hit = jnp.any(fls)
                fail = jax.tree_util.tree_map(
                    lambda n, o: jnp.where(hit, n, o),
                    _Failure(fls, ts, cand[0], l_c, gtd),
                    fl_c,
                )
                return _LSCarry(
                    ts, cand, tuple(nacc), act, (ev_c + _I32(1), af_c | hit, fail)
                )

            ls = jax.lax.while_loop(lambda lc: jnp.any(lc.active), ls_body, ls0)
            acc, pacc, st = ls.acc
            ls_evals, ls_any_fail, ls_fail = ls.prog

            def _revert(_):
                xa = _safe_step(x_c, d, _per_el(acc))
                return xa, *eval_vg(xa)

            if val_only:
                x_new, _, new_grad = _revert(None)
                loss_new, step_evals = pacc, ls_evals + _I32(1)
            else:
                x_new, loss_new, new_grad = jax.lax.cond(
                    jnp.all(ls.alpha == acc),
                    lambda _: (ls.trial[1], ls.trial[0], ls.trial[2]),
                    _revert,
                    None,
                )
                step_evals = ls_evals

            next_t, failed = _armijo_finalize(st, gtd, acc, start_t, searching, minstep)
            stalled, needs_reset = stall_c | (failed & was_reset), failed & ~was_reset
            if fixed_it:
                converged, small_steps, done = conv_c, small_c, f0
            else:
                args = (new_grad, loss_new, l_c, conv_c, stalled, needs_reset)
                converged, small_steps, n_done = _update_convergence(
                    *args, small_c, index, *tols, shape=shape, **checks
                )
                done = n_done == _I32(n_seg)
            flags = (converged, stalled, needs_reset, was_reset)
            cnt = (hs, hc, next_ni, c.counts[3] + _I32(1), c.counts[4] + step_evals)
            return _LoopCarry(
                (x_new, new_grad, loss_new),
                (g_c, l_c, x_ref),
                hist,
                (next_t, flags, small_steps),
                cnt,
                (done, ls_any_fail, ls_fail),
            )

        return init_loss, jax.lax.while_loop(
            lambda c: (c.counts[3] < max_iter) & (~c.status[0]), body, carry0
        )

    compiled = _jit(run_loop)
    return compiled if cuda_graph is None else with_cuda_graph(compiled, cuda_graph)


class _Optimizer(SegmentedLBFGSPolicy):
    """Eager fallback for opaque Python callables and verbose trajectories."""

    def __init__(self, x, layout, settings):
        self.x, self.settings = x.reshape(-1), settings
        self.state, self._last_loss_vec = {}, None
        self._minstep, self.verbose = settings["minstep"], settings["verbose"]
        self.value_only_line_search = settings["value_only_line_search"]
        sids, n, sz, dense, pad = layout
        self._segment_ids, self._n_segments, self._segment_size = sids, n, sz
        self._segments_are_dense, self._pad_index, self._shape = dense, pad, (n, sz)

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

    _allocate = staticmethod(
        lambda shape, ref, kind, *, zero: jnp.zeros(
            shape, {"real": ref.dtype, "bool": jnp.bool_, "index": _I32}[kind]
        )
    )
    _state_cast = staticmethod(
        lambda v, k: v.astype(jnp.bool_ if k == "bool" else _I32)
    )
    _empty_like, _zero = staticmethod(jnp.empty_like), staticmethod(jnp.zeros_like)
    _zeros_like = _zero
    _copy, _clone = staticmethod(lambda _, s: s), staticmethod(lambda v: v)
    _where, _abs = staticmethod(jnp.where), staticmethod(jnp.abs)
    _isfinite, _sign = staticmethod(jnp.isfinite), staticmethod(jnp.sign)
    _any_true = staticmethod(_ArmijoExec.any_true)
    _count_true = staticmethod(lambda v: int(jnp.sum(v).item()))
    _total_loss = staticmethod(lambda v: float(jnp.sum(v).item()))
    _cap_step = staticmethod(jnp.minimum)
    _steepest_direction = staticmethod(lambda _, g: -g)
    _freeze_direction = staticmethod(lambda d, a: d * a)
    _finalize_search = staticmethod(_ArmijoExec.finalize)
    _line_search = staticmethod(
        partial(
            _ca.armijo_linesearch_segmented, execution=_ArmijoExec, combine_checks=True
        )
    )

    def _wrap_closure(self, closure):
        def wrapped():
            vals = closure()
            if vals.size != self._n_segments:
                raise ValueError("objective must return one energy per segment")
            if vals.dtype != self.x.dtype:
                if vals.dtype.itemsize > self.x.dtype.itemsize:
                    raise TypeError(
                        "objective precision exceeds optimizer parameter precision"
                    )
                vals = vals.astype(self.x.dtype)
            self._last_loss_vec = vals.reshape(self._n_segments)
            return self._last_loss_vec

        return wrapped

    def _seg_sum(self, v):
        return _pad(v, self._pad_index, self._shape).sum(-1)

    def _seg_amax(self, v):
        return _pad(v, self._pad_index, self._shape).max(-1)

    def _per_element(self, v):
        return _per_element(v, self._segment_ids)

    def _initial_step(self, x, v):
        return jnp.full((self._n_segments,), v, x.dtype)

    def _update_trial(self, ctx, step):
        self.x = ctx.x = _safe_step(ctx.x_backup, ctx.d, self._per_element(step))

    def _current_gradient(self, _ctx):
        return self.gradient

    def _write_history(self, ctx, index, y, s, keep):
        ke, shp = self._per_element(keep), ctx.old_dirs_mat.shape[1:]
        ctx.old_dirs_mat, ctx.old_stps_mat = (
            mat.at[index].set(_pad(jnp.where(ke, v, 0), self._pad_index, shp))
            for mat, v in ((ctx.old_dirs_mat, y), (ctx.old_stps_mat, s))
        )
        ctx.x_ref = jnp.where(ke, ctx.x, ctx.x_ref)

    def _history_direction_for(self, ctx):
        return compact_direction_core(
            ctx.flat_grad,
            ctx.old_dirs_mat,
            ctx.old_stps_mat,
            jnp.asarray(ctx.history_start, _I32),
            self._pad_index,
            shape=self._shape,
        )

    @staticmethod
    def _reset_history(ctx):
        keep = ~ctx.needs_reset[None, :, None]
        ctx.old_dirs_mat = jnp.where(keep, ctx.old_dirs_mat, 0)
        ctx.old_stps_mat = jnp.where(keep, ctx.old_stps_mat, 0)


def _compiled_state(out, full_cap, return_state):
    """Report line-search failures even when the caller discards the trajectory."""
    x_out, _, _ = out.pt
    t_out, flags, small_out = out.ctrl
    _, any_fail, fail = out.status
    conv, stall, nr, wr = flags
    hs, hc, ni, _, fe = out.counts
    if return_state:
        masks = (jnp.any(nr), jnp.any(wr), jnp.any(conv | stall), any_fail)
        meta = np.asarray(jnp.stack((hs, hc, ni, fe, *masks)))
        failed = meta[-1]
    else:
        failed = bool(any_fail)
    if failed:
        _ca.report_inaccurate_gradient(*fail, _ArmijoExec)
    if not return_state:
        return None
    prev_g, prev_l, x_ref = out.prev
    od, os_, _ = out.hist
    any_names = ("any_needs_reset", "any_was_reset", "any_inactive")
    state = {
        "d": jnp.zeros_like(x_out),
        "x_backup": x_out,
        **{
            k: m.swapaxes(0, 1).astype(x_out.dtype) for k, m in zip(_HISTORY, (od, os_))
        },
        "prev_flat_grad": prev_g,
        "prev_loss_vec": prev_l,
        "x_ref": x_ref,
        "t": t_out,
        "small_steps": small_out,
        **dict(zip(_FLAGS, flags)),
        **{k: int(meta[i]) for i, k in enumerate(_COUNTERS)},
        **{k: bool(meta[i + 4]) for i, k in enumerate(any_names)},
    }
    if (hist_cap := od.shape[1]) < full_cap:
        _pad_history(state, hist_cap, full_cap)
    return state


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
    _return_state=True,
    **settings,
):
    """Minimize independent segments using mature TMol settings and native search."""
    if checkpoint is not None:
        if not isinstance(checkpoint, dict) or checkpoint.get("version") != 1:
            raise ValueError("unsupported Armijo checkpoint version")
        req = {"x", "segment_ids", "grad_mask", "settings", "state"}
        if not req <= checkpoint.keys():
            raise ValueError("incomplete Armijo checkpoint")
        settings = dict(checkpoint["settings"], **settings)
        segment_ids = checkpoint["segment_ids"] if segment_ids is None else segment_ids
        grad_mask = checkpoint["grad_mask"] if grad_mask is None else grad_mask
    if unknown := settings.keys() - _cs.LBFGS_DEFAULTS.keys():
        raise TypeError("unknown optimizer settings: " + ", ".join(sorted(unknown)))
    settings = dict(_cs.LBFGS_DEFAULTS, **settings)
    _cs.validate_settings(settings, settings["value_only_line_search"])
    x = jnp.asarray(x0)
    if x.dtype not in (jnp.float32, jnp.float64) or not x.size:
        raise TypeError("x0 must be a nonempty float32/float64 array")
    if segment_ids is None:
        ids_np = np.zeros(x.shape, dtype=np.int32)
    else:
        ids_np = np.asarray(segment_ids)
    if ids_np.shape != x.shape or not np.issubdtype(ids_np.dtype, np.integer):
        raise ValueError("segment_ids must be integers with the parameter shape")
    mask = None if grad_mask is None else jnp.asarray(grad_mask, bool, device=x.device)
    if mask is not None and mask.shape != x.shape:
        raise ValueError("grad_mask must have the parameter shape")
    ids_flat_np, n_seg, seg_size, pad_np = _cs.prepare_segments_host(ids_np)
    dense, dev = pad_np is None, x.device
    with jax.default_device(dev):
        ids_dev = jax.device_put(ids_flat_np.reshape(x.shape), dev)
        pad_dev = None if pad_np is None else jax.device_put(pad_np, dev)
        flat_mask = None if mask is None else mask.reshape(-1)
        restored = _restore_checkpoint(checkpoint, x, ids_dev, mask, settings)

        if _compiled_objective is not None and not settings["verbose"]:
            val_fn, vg_fn, operands, cuda_graph = _compiled_objective
            _cs.warn_small_tolerances(settings, float(np.finfo(x.dtype).eps ** 0.5))
            full_cap, has_ckpt = settings["history_size"], checkpoint is not None
            hcap = _bucket_history_capacity(full_cap, settings["max_iter"], has_ckpt)
            can_wrap = has_ckpt or (settings["max_iter"] - 1 > hcap)
            zseg, fseg = jnp.zeros((n_seg,), x.dtype), jnp.zeros((n_seg,), jnp.bool_)
            x_flat = x.reshape(-1)
            with jax.enable_x64(True):
                if "old_dirs_mat" in restored:
                    od0, os0 = (
                        restored[k].swapaxes(0, 1).astype(jnp.float64) for k in _HISTORY
                    )
                    sy0 = jnp.matmul(os0, od0.swapaxes(-2, -1))
                else:
                    od0 = os0 = jnp.zeros((n_seg, hcap, seg_size), jnp.float64)
                    sy0 = jnp.zeros((n_seg, hcap, hcap), jnp.float64)
            step = restored.get("t")
            prev0 = (
                restored.get("x_ref", x_flat),
                restored.get("prev_flat_grad", jnp.zeros_like(x_flat)),
                restored.get("prev_loss_vec", zseg),
            )
            flags0 = tuple(restored.get(k, fseg).astype(jnp.bool_) for k in _FLAGS)
            small0 = restored.get("small_steps", jnp.zeros((n_seg,), _I32)).astype(_I32)
            cnts0 = tuple(_I32(restored.get(k, 0)) for k in _COUNTERS)
            t_in, has_t = (zseg if step is None else step), jnp.bool_(step is not None)
            init_state = ((od0, os0, sy0), prev0, t_in, flags0, small0, cnts0, has_t)
            tols = tuple(settings[k] for k in ("gradtol", "atol", "rtol"))
            spec = (
                (n_seg, seg_size),
                dense,
                can_wrap,
                float(settings["minstep"]),
                tuple(t is not None for t in tols),
                settings["fixed_iterations"],
                settings["value_only_line_search"],
                cuda_graph,
            )
            loop = _get_compiled_loop(val_fn, vg_fn, spec)
            with jax.enable_x64(True):
                inputs = (x_flat, ids_dev.reshape(-1), pad_dev, flat_mask, operands)
                tol_a = tuple(
                    jnp.asarray(0.0 if t is None else t, x.dtype) for t in tols
                )
                scalars = (
                    _I32(settings["max_iter"]),
                    jnp.asarray(settings["lr"], x.dtype),
                    (*tol_a, _I32(settings["patience"])),
                )
                init_loss, out = loop(inputs, init_state, scalars)
            x_raw, g_raw, loss_out = out.pt
            x_out = x_raw.reshape(x.shape)
            state = _compiled_state(out, full_cap, _return_state)
            if state is None:
                return dict(x=x_out, initial_fun=init_loss.sum(), fun=loss_out.sum())
            grad_out = g_raw.reshape(x.shape)
        else:
            lay = (ids_dev.reshape(-1), n_seg, seg_size, dense, pad_dev)
            opt = _Optimizer(x, lay, settings)
            opt.state = restored
            if value_and_grad is None:
                value_and_grad = _jit(_sum_value_and_grad(fn))
            if value_only is None:
                value_only = _jit(fn)

            def closure():
                vals, g = value_and_grad(opt.x.reshape(x.shape))
                g = g.reshape(-1)
                opt.gradient = g if flat_mask is None else g * flat_mask
                return vals

            init_loss = opt.step(closure, lambda: value_only(opt.x.reshape(x.shape)))
            state, loss_out = opt.state, opt._last_loss_vec
            x_out, grad_out = opt.x.reshape(x.shape), opt.gradient.reshape(x.shape)

        ckpt_mask = jnp.ones(x.shape, bool) if mask is None else mask
        ckpt = dict(
            version=1,
            x=x_out,
            segment_ids=ids_dev,
            grad_mask=ckpt_mask,
            settings=dict(settings),
            state=dict(state),
        )
        return {
            "x": x_out,
            "initial_fun": init_loss.sum(),
            "fun": loss_out.sum(),
            "per_segment_fun": loss_out,
            "grad": grad_out,
            **{k: state[k] for k in ("n_iter", "func_evals", "converged", "stalled")},
            "state": state,
            "checkpoint": ckpt,
        }
