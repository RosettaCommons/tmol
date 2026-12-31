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
_I32, _put, _cond = jnp.int32, jax.device_put, jax.lax.cond
_STATE_DTYPES = {"bool": jnp.bool_, "index": _I32}
_HISTORY = ("old_dirs_mat", "old_stps_mat")
_COUNTERS = ("history_start", "history_count", "n_iter", "func_evals")
_FLAGS = _cs._MASK_KEYS
_CKPT_KEYS = ("x", "segment_ids", "grad_mask", "settings", "state")
_STATE_KEYS = (
    *"d x_backup prev_flat_grad prev_loss_vec x_ref t small_steps".split(),
    *(_FLAGS + _HISTORY + _COUNTERS),
    *"any_needs_reset any_was_reset any_inactive".split(),
)
_OUT_KEYS = (
    "x initial_fun fun per_segment_fun grad state checkpoint "
    "n_iter func_evals converged stalled"
).split()


_Failure = namedtuple("_Failure", "mask step phi phi0 gtd")


def _min_step(minstep, dtype):
    v = jnp.asarray(minstep, dtype)
    return jnp.where(v > 0, v, jnp.asarray(jnp.finfo(dtype).tiny, dtype))


def _dtype_tol(dtype):
    return float(np.finfo(dtype).eps ** 0.5)


def _armijo_classify(searching, alpha, phi, phi0, derphi0, sigma_inc, sigma_dec):
    dt, fin, diff = alpha.dtype, jnp.isfinite(phi), phi - phi0
    lin = fin & (diff <= alpha * jnp.asarray(sigma_inc, dt) * derphi0)
    suf = fin & (diff <= alpha * jnp.asarray(sigma_dec, dt) * derphi0)
    took = searching & (lin | suf)
    acc = jnp.where(took, alpha, jnp.zeros_like(alpha))
    st = jnp.where(searching, jnp.where(lin, 1, jnp.where(~suf, 2, 0)), 0).astype(_I32)
    return acc, jnp.where(took, phi, phi0), st, (st == 1) | (st == 2)


def _armijo_trial(status, alpha, accepted, factor):
    f, s, a = jnp.asarray(factor, alpha.dtype), status, alpha
    return jnp.where(s == 1, a / f, jnp.where(s == 2, a * f * f, accepted))


def _armijo_update(st, tr, acc, p_acc, phi, p_tr, phi0, gtd, s_dec, minstep):
    dt = tr.dtype
    sd, ms = jnp.asarray(s_dec, dt), _min_step(minstep, dt)
    inc, bt, fin = st == 1, st == 2, jnp.isfinite(p_tr)
    armijo = fin & (p_tr - phi0 <= tr * sd * gtd)
    below, imp = ~(tr >= ms), fin & (p_tr < phi0)
    bt_take, bt_fail = bt & (armijo | (below & imp)), bt & (~armijo) & below & (~imp)
    take = (inc & fin & (p_tr < phi)) | bt_take
    n_acc = jnp.where(take, tr, jnp.where(bt_fail, jnp.zeros_like(acc), acc))
    n_phi = jnp.where(take, p_tr, jnp.where(bt_fail, phi0, p_acc))
    n_st = jnp.where(inc | bt_take, _I32(0), jnp.where(bt_fail, _I32(3), st))
    return n_acc, n_phi, n_st, bt_fail, (n_st == 1) | (n_st == 2)


def _safe_step(base, direction, step_per_el):
    return jnp.where(step_per_el == 0, base, base + direction * step_per_el)


def _armijo_finalize(status, derphi0, accepted, start, searching, minstep):
    dt = accepted.dtype
    ms, one, failed = _min_step(minstep, dt), jnp.asarray(1.0, dt), status == 3
    retry = jnp.minimum(one / jnp.sqrt(jnp.maximum(-derphi0, ms)), one)
    return jnp.where(searching, jnp.where(failed, retry, accepted), start), failed


class _ArmijoExec:
    _dec = staticmethod(_jit(lambda f, a: jnp.stack((jnp.any(f), jnp.any(a)))))
    start = staticmethod(_jit(lambda s, a: jnp.where(s, a, jnp.zeros_like(a))))
    _fns = (_armijo_classify, _armijo_trial, _armijo_update, _armijo_finalize)
    classify, trial, update, finalize = (staticmethod(_jit(f)) for f in _fns)
    any_true = staticmethod(lambda m: bool(jnp.any(m).item()))
    equal = staticmethod(lambda a, b: bool(jnp.all(a == b).item()))
    decisions = staticmethod(lambda f, a: _ArmijoExec._dec(f, a).tolist())
    failed_indices = staticmethod(lambda f: np.flatnonzero(np.asarray(f)).tolist())


class _CompactExec:
    float64 = staticmethod(lambda v: v.astype(jnp.float64))
    cast = staticmethod(lambda v, dt: v.astype(dt))
    mv = mm = bmm = staticmethod(jnp.matmul)
    einsum, triu = map(staticmethod, (jnp.einsum, jnp.triu))
    roll = staticmethod(lambda v, shift, dims: jnp.roll(v, shift, axis=dims))
    diagonal = staticmethod(lambda v: jnp.diagonal(v, axis1=-2, axis2=-1))
    _tri = jax.scipy.linalg.solve_triangular
    solve_triangular = staticmethod(
        lambda m, v, *, upper: _CompactExec._tri(m, v, lower=not upper)
    )

    @staticmethod
    def fill_diagonal_where(value, mask, fill):
        i, d = jnp.arange(value.shape[-1]), _CompactExec.diagonal(value)
        return value.at[..., i, i].set(jnp.where(mask, fill, d))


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
    g = gradient if shape is None else _pad(gradient, index, shape)
    poses, hs = (1 if g.ndim == 1 else g.shape[0]), (history_start if rotate else 0)
    sg, bm = poses == 1 and g.dtype == jnp.float32, g.ndim > 1 and poses > 1
    kw = dict(
        execution=_CompactExec, single_segment=sg, use_bmm=bm, rotate_history=rotate
    )
    kw.update(
        promoted_history=promoted_history,
        pose_major=pose_major,
        precomputed_sy=precomputed_sy,
    )
    with jax.enable_x64(True):
        res = _cl.compact_lbfgs_direction(g, differences, steps, hs, **kw)
    if shape is None:
        return res
    return res.reshape(-1) if index is None else res.reshape(-1)[index]


def _per_element(values, ids):
    return values[0] if values.size == 1 else values[ids]


def _pad(values, index, shape):
    if index is None:
        return values.reshape(shape)
    z = jnp.zeros(shape[0] * shape[1], values.dtype)
    return z.at[index].set(values).reshape(shape)


def _pad_history(state, rows, capacity):
    for k in _HISTORY:
        state[k] = jnp.pad(state[k][:rows], ((0, capacity - rows), (0, 0), (0, 0)))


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
    arr_t, dev = (jax.Array, np.ndarray), x.device
    restored = jax.tree.map(lambda v: _put(v, dev) if isinstance(v, arr_t) else v, st)
    if cnt < cap:
        _pad_history(restored, cnt, cap)
    return restored


def _update_convergence(*args, shape, has_gtol, has_atol, has_rtol):
    grad, loss, prev, conv, stall, nr, small_s, idx, gtol, atol, rtol, pat = args
    max_g = _pad(jnp.abs(grad), idx, shape).max(-1)
    finite_state = jnp.isfinite(loss) & jnp.isfinite(max_g)
    small_g, newly = max_g <= gtol if has_gtol else None, False
    if has_gtol:
        newly = small_g if not (has_atol or has_rtol) else (nr & small_g)
    dE = jnp.abs(loss - prev)
    small = (dE <= atol) if has_atol else False
    if has_rtol:
        dt = loss.dtype
        zero, one, two, eps = (jnp.asarray(v, dt) for v in (0.0, 1.0, 2.0, 1e-10))
        abs_l, abs_p = jnp.abs(loss), jnp.abs(prev)
        scale = jnp.maximum(abs_l, abs_p)
        large = scale >= jnp.asarray(0.25, dt) * jnp.finfo(dt).max
        s_sc = jnp.where(large, scale, one)
        # Barrier prevents XLA from distributing s_sc into overflowing FP32 sums.
        ratio = jax.lax.optimization_barrier(jnp.minimum(abs_l, abs_p) / s_sc)
        d_over = jnp.where((loss >= zero) == (prev >= zero), dE / s_sc, one + ratio)
        rd_big = (two * d_over) / (one + ratio + eps / s_sc)
        rdiff = jnp.where(large, rd_big, (two * dE) / (abs_l + abs_p + eps))
        fin = jnp.isfinite(loss) & jnp.isfinite(prev)
        small = small | (jnp.where(fin, rdiff, jnp.asarray(jnp.nan, dt)) <= rtol)
    small_s = jnp.where(nr, small_s, jnp.where(small, small_s + 1, 0))
    e_conv = (small_s >= pat) & (True if small_g is None else small_g)
    conv = conv | ((newly | e_conv) & finite_state & ~stall)
    return conv, small_s, (conv | stall).sum()


def _write_slot(hist, y, s, keep_e, slot, index, shape):
    with jax.enable_x64(True):
        od_c, os_c, sy_c = hist
        y_p = _pad(jnp.where(keep_e, y, 0), index, shape).astype(jnp.float64)
        s_p = _pad(jnp.where(keep_e, s, 0), index, shape).astype(jnp.float64)
        od_n, os_n = od_c.at[:, slot, :].set(y_p), os_c.at[:, slot, :].set(s_p)
        row = jnp.matmul(od_n, s_p[..., None]).squeeze(-1)
        col = jnp.matmul(os_n, y_p[..., None]).squeeze(-1)
        return od_n, os_n, sy_c.at[:, slot, :].set(row).at[:, :, slot].set(col)


def _reset_compiled(nr_c, hist, g_c, d, x_c, x_ref, per_el):
    kh, nr_e = ~nr_c[:, None, None], per_el(nr_c)
    h = tuple(jnp.where(kh, m, 0) for m in hist)
    return nr_c, h, jnp.where(nr_e, -g_c, d), jnp.where(nr_e, x_c, x_ref)


@lru_cache(maxsize=16)
def _get_compiled_loop(val_fn, vg_fn, spec):
    shape, dense, can_wrap, minstep, tols_on, fixed_it, val_only, cuda_graph = spec
    n_seg = shape[0]
    checks = dict(zip(("has_gtol", "has_atol", "has_rtol"), tols_on))
    conv_fn = partial(_update_convergence, shape=shape, **checks)
    dir_opts = dict(shape=shape, rotate=can_wrap, pose_major=True)

    def run_loop(inputs, init_state, scalars):
        x0, ids, index, flat_mask, operands = inputs
        max_iter, lr, tols = scalars

        def _per_el(v):
            if dense and n_seg != 1:
                return jnp.broadcast_to(v[:, None], shape).reshape(-1)
            return _per_element(v, ids)

        def seg_sum(v):
            return _pad(v, index, shape).sum(-1)

        def eval_vg(x_flat):
            vals, g = vg_fn(x_flat, *operands)
            g = g.reshape(-1) if flat_mask is None else g.reshape(-1) * flat_mask
            return vals.astype(x_flat.dtype).reshape((n_seg,)), g

        l0, g0 = eval_vg(x0)
        hist0, (x_ref0, pg0, pl0), t0, flags0, small0, (hs0, hc0, ni0, fe0) = init_state
        cap, f0 = hist0[0].shape[1], jnp.bool_(False)
        z_s, f_s = jnp.zeros((n_seg,), x0.dtype), jnp.zeros((n_seg,), jnp.bool_)
        prev0 = (jnp.where(ni0 > 0, pg0, g0), jnp.where(ni0 > 0, pl0, l0), x_ref0)
        st0 = (f0, f0, _Failure(f_s, z_s, z_s, z_s, z_s))
        cnt0 = (hs0, hc0, ni0, _I32(0), fe0 + _I32(1))
        carry0 = ((x0, g0, l0), prev0, hist0, (t0, flags0, small0), cnt0, st0)

        def body(c):
            (x_c, g_c, l_c), (prev_g, _, x_ref), c_hist, ctrl, counts, status = c
            t_c, (conv_c, stall_c, nr_c, wr_c), small_c = ctrl
            hs, hc, next_ni = counts[0], counts[1], counts[2] + _I32(1)
            is_first = next_ni == _I32(1)
            if cap == 0:
                hist, d = c_hist, -g_c
            else:
                y, s = g_c - prev_g, x_c - x_ref
                keep = (~is_first) & (seg_sum(y * s) > 1e-6)
                any_k, keep_e, wrapped = jnp.any(keep), _per_el(keep), hc >= cap
                slot = jnp.where(wrapped, hs, hc)
                w_fn = partial(_write_slot, c_hist, y, s, keep_e, slot, index, shape)
                hist = _cond(any_k, w_fn, lambda: c_hist)
                x_ref = jnp.where(keep_e, x_c, x_ref)
                nxt_hs = jnp.where(any_k & wrapped, (hs + 1) % cap, hs)
                hs = jnp.where(is_first, 0, nxt_hs)
                hc = jnp.where(is_first, 0, hc + (any_k & ~wrapped).astype(_I32))
                od, os_, sy = hist
                kw = dict(precomputed_sy=sy, promoted_history=(od, os_), **dir_opts)
                d_fn = partial(compact_direction_core, g_c, od, os_, hs, index, **kw)
                d = _cond(is_first | (hc == 0), lambda: -g_c, d_fn)
            r_fn = partial(_reset_compiled, nr_c, hist, g_c, d, x_c, x_ref, _per_el)
            no_r = (jnp.zeros_like(wr_c), hist, d, x_ref)
            was_reset, hist, d, x_ref = _cond(jnp.any(nr_c), r_fn, lambda: no_r)
            inactive = conv_c | stall_c
            d = jnp.where(_per_el(inactive), jnp.zeros_like(d), d)
            t = jnp.where(is_first, jnp.full_like(t_c, lr), t_c)
            bad = _per_el((seg_sum(g_c * d) > -1e-5) & ~inactive)
            d = jnp.where(bad, d * (-jnp.sign(g_c * d)), d)
            d = jnp.where(_per_el((seg_sum(g_c * d) > -1e-5) & ~inactive), -g_c, d)
            gtd = seg_sum(g_c * d)
            searching, dt = (~inactive) & (gtd < 0), t.dtype
            start_t = jnp.minimum(t / jnp.asarray(0.5, dt), jnp.asarray(1.0, dt))

            def trial(alpha, grad):
                x = _safe_step(x_c, d, _per_el(alpha))
                if not val_only:
                    return (x, *eval_vg(x))
                return x, val_fn(x, *operands).astype(x.dtype).reshape((n_seg,)), grad

            a0 = jnp.where(searching, start_t, jnp.zeros_like(start_t))
            tr0 = trial(a0, g_c)
            *acc0, act0 = _armijo_classify(searching, a0, tr0[1], l_c, gtd, 0.8, 0.1)
            ls0 = (a0, tr0, tuple(acc0), act0, (_I32(1), *status[1:]))

            def ls_body(lc):
                alpha, tr, (a, pa, st), _, (ev_c, af_c, fl_c) = lc
                ts = _armijo_trial(st, alpha, a, 0.5)
                cand = trial(ts, tr[2])
                args = (st, ts, a, pa, tr[1], cand[1], l_c, gtd, 0.1, minstep)
                *na, fls, act = _armijo_update(*args)
                hit, cf = jnp.any(fls), _Failure(fls, ts, cand[1], l_c, gtd)
                fail = jax.tree.map(lambda n, o: jnp.where(hit, n, o), cf, fl_c)
                return ts, cand, tuple(na), act, (ev_c + _I32(1), af_c | hit, fail)

            ls = jax.lax.while_loop(lambda lc: jnp.any(lc[3]), ls_body, ls0)
            ls_alpha, ls_trial, (acc, pacc, st), _, (ls_ev, ls_af, ls_fl) = ls
            if val_only:
                x_new, loss_new = _safe_step(x_c, d, _per_el(acc)), pacc
                new_grad, step_evals = eval_vg(x_new)[1], ls_ev + _I32(1)
            else:
                step_evals, fn = ls_ev, partial(trial, acc, g_c)
                tr_n = _cond(jnp.all(ls_alpha == acc), lambda: ls_trial, fn)
                x_new, loss_new, new_grad = tr_n
            next_t, failed = _armijo_finalize(st, gtd, acc, start_t, searching, minstep)
            stalled, needs_reset = stall_c | (failed & was_reset), failed & ~was_reset
            if fixed_it:
                converged, small_steps, done = conv_c, small_c, f0
            else:
                args = (new_grad, loss_new, l_c, conv_c, stalled, needs_reset, small_c)
                converged, small_steps, n_done = conv_fn(*args, index, *tols)
                done = n_done == _I32(n_seg)
            flags = (converged, stalled, needs_reset, was_reset)
            cnt = (hs, hc, next_ni, counts[3] + _I32(1), counts[4] + step_evals)
            pt, prev = (x_new, new_grad, loss_new), (g_c, l_c, x_ref)
            ctrl_n, st_n = (next_t, flags, small_steps), (done, ls_af, ls_fl)
            return pt, prev, hist, ctrl_n, cnt, st_n

        return l0, jax.lax.while_loop(
            lambda c: (c[4][3] < max_iter) & (~c[5][0]), body, carry0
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

    def _current_gradient(self, _):
        return self.gradient

    def _setup_vectors(self, _):
        return self.x, self.gradient

    def _dtype_tolerance(self):
        return _dtype_tol(self.x.dtype)

    _allocate = staticmethod(
        lambda shp, ref, k, *, zero: jnp.zeros(shp, _STATE_DTYPES.get(k, ref.dtype))
    )
    _state_cast = staticmethod(lambda v, k: v.astype(_STATE_DTYPES[k]))
    _empty_like, _zero = map(staticmethod, (jnp.empty_like, jnp.zeros_like))
    _where, _abs, _isfinite = map(staticmethod, (jnp.where, jnp.abs, jnp.isfinite))
    _sign, _cap_step = map(staticmethod, (jnp.sign, jnp.minimum))
    _any_true, _finalize_search = map(
        staticmethod, (_ArmijoExec.any_true, _ArmijoExec.finalize)
    )
    _copy, _clone, _steepest_direction, _freeze_direction = map(
        staticmethod, (lambda _, s: s, lambda v: v, lambda _, g: -g, lambda d, a: d * a)
    )
    _count_true = staticmethod(lambda v: int(jnp.sum(v).item()))
    _total_loss = staticmethod(lambda v: float(jnp.sum(v).item()))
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
            if vals.dtype.itemsize > self.x.dtype.itemsize:
                msg = "objective precision exceeds optimizer parameter precision"
                raise TypeError(msg)
            if vals.dtype != self.x.dtype:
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

    def _write_history(self, ctx, index, y, s, keep):
        ke, shp = self._per_element(keep), ctx.old_dirs_mat.shape[1:]
        ctx.old_dirs_mat, ctx.old_stps_mat = (
            mat.at[index].set(_pad(jnp.where(ke, v, 0), self._pad_index, shp))
            for mat, v in ((ctx.old_dirs_mat, y), (ctx.old_stps_mat, s))
        )
        ctx.x_ref = jnp.where(ke, ctx.x, ctx.x_ref)

    def _history_direction_for(self, ctx):
        a = (ctx.flat_grad, ctx.old_dirs_mat, ctx.old_stps_mat, _I32(ctx.history_start))
        return compact_direction_core(*a, self._pad_index, shape=self._shape)

    @staticmethod
    def _reset_history(ctx):
        keep = ~ctx.needs_reset[None, :, None]
        mats = (ctx.old_dirs_mat, ctx.old_stps_mat)
        ctx.old_dirs_mat, ctx.old_stps_mat = (jnp.where(keep, m, 0) for m in mats)


def _run_compiled(obj, x, lay, flat_mask, restored, settings, has_ckpt, return_state):
    val_fn, vg_fn, operands, cuda_graph = obj
    ids_flat, n_seg, seg_size, dense, pad_dev = lay
    _cs.warn_small_tolerances(settings, _dtype_tol(x.dtype))
    full_cap, max_it = settings["history_size"], settings["max_iter"]
    needed = max(int(max_it) - 1, 0)
    bkt = next((b for b in _HIST_BUCKETS if needed <= b), full_cap)
    hcap = full_cap if has_ckpt else (0 if not needed else min(full_cap, bkt))
    can_wrap = has_ckpt or (max_it - 1 > hcap)
    zseg, fseg = jnp.zeros((n_seg,), x.dtype), jnp.zeros((n_seg,), jnp.bool_)
    x_flat = x.reshape(-1)
    tols = tuple(settings[k] for k in ("gradtol", "atol", "rtol"))
    ms, ton = float(settings["minstep"]), tuple(t is not None for t in tols)
    s_opt = (settings["fixed_iterations"], settings["value_only_line_search"])
    spec = ((n_seg, seg_size), dense, can_wrap, ms, ton, *s_opt, cuda_graph)
    loop = _get_compiled_loop(val_fn, vg_fn, spec)
    with jax.enable_x64(True):
        if "old_dirs_mat" in restored:
            ms = (restored[k].swapaxes(0, 1) for k in _HISTORY)
            od0, os0 = (m.astype(jnp.float64) for m in ms)
            sy0 = jnp.matmul(os0, od0.swapaxes(-2, -1))
        else:
            od0 = os0 = jnp.zeros((n_seg, hcap, seg_size), jnp.float64)
            sy0 = jnp.zeros((n_seg, hcap, hcap), jnp.float64)
        lr_a, step = jnp.asarray(settings["lr"], x.dtype), restored.get("t")
        t_init = jnp.full((n_seg,), lr_a, x.dtype) if step is None else step
        if "prev_flat_grad" in restored:
            pg0 = restored["prev_flat_grad"]
        else:
            pg0 = jnp.zeros_like(x_flat)
        xr0, pl0 = restored.get("x_ref", x_flat), restored.get("prev_loss_vec", zseg)
        flags0 = tuple(restored.get(k, fseg).astype(jnp.bool_) for k in _FLAGS)
        sm0 = restored.get("small_steps", jnp.zeros((n_seg,), _I32)).astype(_I32)
        cnt0 = tuple(_I32(restored.get(k, 0)) for k in _COUNTERS)
        init_state = ((od0, os0, sy0), (xr0, pg0, pl0), t_init, flags0, sm0, cnt0)
        inputs = (x_flat, ids_flat, pad_dev, flat_mask, operands)
        t_arr = tuple(jnp.asarray(0.0 if t is None else t, x.dtype) for t in tols)
        scalars = (_I32(max_it), lr_a, (*t_arr, _I32(settings["patience"])))
        init_loss, out = loop(inputs, init_state, scalars)
    (x_raw, g_raw, loss_out), (pg, pl, xr), hist, ctrl_out, cnts, st = out
    t_out, flags, small_out = ctrl_out
    x_out, (_, any_fail, fail) = x_raw.reshape(x.shape), st
    if not return_state:
        if bool(any_fail):
            _ca.report_inaccurate_gradient(*fail, _ArmijoExec)
        return init_loss, loss_out, x_out, None, None
    conv, stall, nr, wr = flags
    hs, hc, ni, _, fe = cnts
    masks = (jnp.any(nr), jnp.any(wr), jnp.any(conv | stall), any_fail)
    meta = np.asarray(jnp.stack((hs, hc, ni, fe, *masks)))
    if meta[-1]:
        _ca.report_inaccurate_gradient(*fail, _ArmijoExec)
    head = (jnp.zeros_like(x_raw), x_raw, pg, pl, xr, t_out, small_out)
    hist_out = tuple(m.swapaxes(0, 1).astype(x_raw.dtype) for m in hist[:2])
    vals = (*head, *flags, *hist_out, *map(int, meta[:4]), *map(bool, meta[4:7]))
    state = dict(zip(_STATE_KEYS, vals))
    if (hist_cap := hist[0].shape[1]) < full_cap:
        _pad_history(state, hist_cap, full_cap)
    return init_loss, loss_out, x_out, g_raw.reshape(x.shape), state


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
        if not set(_CKPT_KEYS) <= checkpoint.keys():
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
    sids = segment_ids
    ids_np = np.zeros(x.shape, np.int32) if sids is None else np.asarray(sids)
    if ids_np.shape != x.shape or not np.issubdtype(ids_np.dtype, np.integer):
        raise ValueError("segment_ids must be integers with the parameter shape")
    mask = None if grad_mask is None else jnp.asarray(grad_mask, bool, device=x.device)
    if mask is not None and mask.shape != x.shape:
        raise ValueError("grad_mask must have the parameter shape")
    ids_flat_np, n_seg, seg_size, pad_np = _cs.prepare_segments_host(ids_np)
    dev = x.device
    with jax.default_device(dev):
        ids_dev = _put(ids_flat_np.reshape(x.shape), dev)
        pad_dev = None if pad_np is None else _put(pad_np, dev)
        flat_mask = None if mask is None else mask.reshape(-1)
        restored = _restore_checkpoint(checkpoint, x, ids_dev, mask, settings)
        lay = (ids_dev.reshape(-1), n_seg, seg_size, pad_np is None, pad_dev)
        if _compiled_objective is not None and not settings["verbose"]:
            args = (_compiled_objective, x, lay, flat_mask, restored, settings)
            res = _run_compiled(*args, checkpoint is not None, _return_state)
            init_loss, loss_out, x_out, grad_out, state = res
            if state is None:
                return dict(x=x_out, initial_fun=init_loss.sum(), fun=loss_out.sum())
        else:
            opt = _Optimizer(x, lay, settings)
            opt.state = restored
            if value_and_grad is None:
                value_and_grad = _jit(_sum_value_and_grad(fn))
            vo = _jit(fn) if value_only is None else value_only

            def closure():
                vals, g = value_and_grad(opt.x.reshape(x.shape))
                g = g.reshape(-1)
                opt.gradient = g if flat_mask is None else g * flat_mask
                return vals

            init_loss = opt.step(closure, lambda: vo(opt.x.reshape(x.shape)))
            state, loss_out = opt.state, opt._last_loss_vec
            x_out, grad_out = opt.x.reshape(x.shape), opt.gradient.reshape(x.shape)

        ckpt_mask = jnp.ones(x.shape, bool) if mask is None else mask
        ckpt_vals = (1, x_out, ids_dev, ckpt_mask, dict(settings), dict(state))
        ckpt = dict(zip(("version", *_CKPT_KEYS), ckpt_vals))
        tail = tuple(state[k] for k in _OUT_KEYS[7:])
        head = (x_out, init_loss.sum(), loss_out.sum(), loss_out, grad_out, state, ckpt)
        return dict(zip(_OUT_KEYS, (*head, *tail)))
