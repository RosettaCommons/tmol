"""PyTorch segmented L-BFGS optimizer with compiled Armijo line search."""

from operator import attrgetter
from typing import Any
import weakref

import torch
from torch.optim import Optimizer

from tmol._load_ext import _load_bridge
from tmol.score.common._cuda_graph import _capture_stream, _record, capture_guard
from tmol_core.optimization.armijo import (
    armijo_linesearch_segmented,
    report_inaccurate_gradient,
)
from tmol_core.optimization.lbfgs import compact_lbfgs_direction
from tmol_core.optimization.segmented import SegmentedLBFGSPolicy
from tmol_core.optimization.setup import (
    _GROUP_KEYS,
    LBFGS_DEFAULTS,
    migrate_settings,
    prepare_segments_host,
    validate_settings,
)

_bridge = _load_bridge()
_SEGMENT_FLAGS = ("converged", "stalled", "needs_reset", "was_reset", "small_steps")
_direction_flags = attrgetter(*_SEGMENT_FLAGS[:-1])
_search_flags = attrgetter(*_SEGMENT_FLAGS)
_DEFAULT_KEYS = (*_GROUP_KEYS, "history_size")
_PICKLE_ATTRS = tuple(
    "_minstep _segment_ids _n_segments _segment_size _segments_are_dense "
    "_pad_index verbose value_only_line_search".split()
)
_CLOSURE_DEFAULTS = dict(
    _graph_objective=False,
    _batched_poll=False,
    _graph_owner=None,
    _graph_weights=None,
    _graph_state_token=None,
)
_ALLOC_DTYPES = {"real": None, "bool": torch.bool, "index": torch.int64}


def _needs_grad(a, b, c):
    return torch.is_grad_enabled() and (
        a.requires_grad or b.requires_grad or c.requires_grad
    )


def _matches(t, shape, dtype, device):
    return (
        t is not None and t.shape == shape and t.dtype == dtype and t.device == device
    )


def _ensure_tensor(t, shape, dtype, device):
    if _matches(t, shape, dtype, device):
        return t
    return torch.empty(shape, dtype=dtype, device=device)


def _native_sy_ok(dev, dtype, poses):
    return (
        dev.type in ("cpu", "cuda")
        and dtype in (torch.float32, torch.float64)
        and (dev.type == "cpu" or poses <= 65535)
    )


def _lbfgs_sy_op(Y, S, SY, y_slot, s_slot, idx, m, scratch):
    dirs, stps, ref, x, keep = scratch
    _bridge.lbfgs_op(
        1, [dirs, stps, Y, S, SY, ref, y_slot, s_slot, x, keep], int(idx), int(m)
    )


def _make_armijo_op(op, n_tensors, *, single=False):
    def _op(*args):
        ts, sc = list(args[:n_tensors]), (*args[n_tensors:], 0.0, 0.0)[:2]
        dev = ts[0].device
        mps = dev.type == "mps"
        out = _bridge.armijo(op, [t.cpu() for t in ts] if mps else ts, *sc)
        if mps:
            out = [t.to(dev) for t in out]
        return out[0] if single else tuple(out)

    return _op


_armijo_start = _make_armijo_op(0, 2, single=True)
_armijo_classify = _make_armijo_op(1, 5)
_armijo_trial = _make_armijo_op(2, 3, single=True)
_armijo_update = _make_armijo_op(3, 8)
_armijo_finalize = _make_armijo_op(4, 5)


class _TorchCompactLBFGS:
    float64, cast = map(staticmethod, (torch.Tensor.double, torch.Tensor.to))
    mv, mm, bmm = map(staticmethod, (torch.mv, torch.mm, torch.bmm))
    einsum, roll, triu = map(staticmethod, (torch.einsum, torch.roll, torch.triu))
    solve_triangular = staticmethod(torch.linalg.solve_triangular)
    diagonal = staticmethod(lambda m: m.diagonal(dim1=-2, dim2=-1))

    @staticmethod
    def fill_diagonal_where(m, mask, value):
        m.diagonal(dim1=-2, dim2=-1).masked_fill_(mask, value)
        return m


def _lbfgs_two_loop(grad, dirs, stps, history_start=0, double_scratch=None):
    """Compact L-BFGS search direction ``-H_k @ grad`` (Byrd-Nocedal-Schnabel 1994)."""
    if grad.device.type == "mps":
        return _lbfgs_two_loop(
            grad.cpu(), dirs.cpu(), stps.cpu(), history_start, double_scratch
        ).to(grad.device)
    promoted = None
    if double_scratch is not None and stps.dtype != torch.float64:
        m = stps.shape[0]
        d0, s0 = double_scratch[0][:m].view_as(dirs), double_scratch[1][:m].view_as(
            stps
        )
        promoted = (d0.copy_(dirs), s0.copy_(stps))
    unbatched = grad.dim() == 1
    poses = 1 if unbatched else grad.shape[0]
    bmm = (
        not unbatched
        and poses > 1
        and stps.shape[1] == dirs.shape[1] == poses
        and stps.shape[2] == dirs.shape[2] == grad.shape[1]
        and not _needs_grad(grad, dirs, stps)
    )
    return compact_lbfgs_direction(
        grad,
        dirs,
        stps,
        history_start,
        execution=_TorchCompactLBFGS,
        promoted_history=promoted,
        single_segment=poses == 1 and grad.dtype == torch.float32,
        use_bmm=bmm,
    )


def _any_true(mask):
    return bool(mask) if mask.numel() == 1 else bool(mask.any())


class _TorchArmijoExecution:
    start, classify = map(staticmethod, (_armijo_start, _armijo_classify))
    trial, update = map(staticmethod, (_armijo_trial, _armijo_update))
    any_true, equal = map(staticmethod, (_any_true, torch.equal))
    decisions = staticmethod(lambda f, a: torch.stack((f, a)).any(dim=1).tolist())
    failed_indices = staticmethod(
        lambda f: f.nonzero(as_tuple=False).flatten().tolist()
    )


class LBFGS_Armijo(SegmentedLBFGSPolicy, Optimizer):
    """Segmented L-BFGS optimizer with Rosetta-calibrated Armijo line search."""

    supports_segments = supports_segment_count = True

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Register the sole parameter group without Dynamo cold-start overhead."""
        if self.param_groups:
            raise ValueError("LBFGS doesn't support per-parameter options")
        if not isinstance(param_group, dict):
            raise TypeError(f"param_group must be a dict, got {type(param_group)}")
        raw = param_group["params"]
        if isinstance(raw, set):
            raise TypeError("optimizer parameters must use an ordered collection")
        params = [raw] if isinstance(raw, torch.Tensor) else list(raw)
        if len(params) != 1:
            raise ValueError("LBFGS requires exactly one parameter tensor")
        param, name = params[0], None
        if isinstance(param, tuple):
            if len(param) != 2 or not isinstance(param[0], str):
                raise TypeError(
                    "named optimizer parameters must be (name, Tensor) pairs"
                )
            name, param = param
        if not isinstance(param, torch.Tensor):
            raise TypeError(f"optimizer parameter must be a Tensor, got {type(param)}")
        if not param.is_leaf and not param.retains_grad:
            raise ValueError("can't optimize a non-leaf Tensor")
        group = {**self.defaults, **param_group, "params": [param]}
        if name is not None:
            group["param_names"] = [name]
        self.param_groups.append(group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Reset the single optimized tensor's gradient."""
        param = self._params[0]
        if param.grad is None:
            return
        if set_to_none:
            param.grad = None
        else:
            g = param.grad
            if g.grad_fn is not None:
                g.detach_()
            else:
                g.requires_grad_(False)
            g.zero_()

    def _configure(self, settings, *, overwrite_group=True):
        g = self.param_groups[0]
        vals = {k: settings[k] for k in self.defaults} if overwrite_group else {}
        validate_settings(
            {**g, **vals},
            settings["value_only_line_search"],
            minstep=settings["minstep"],
        )
        if overwrite_group:
            g.update(vals)
            self.defaults.update(vals)
        self._minstep, self.verbose = float(settings["minstep"]), settings["verbose"]
        self.value_only_line_search = settings["value_only_line_search"]

    def __init__(
        self,
        params,
        lr=LBFGS_DEFAULTS["lr"],
        max_iter=LBFGS_DEFAULTS["max_iter"],
        rtol=LBFGS_DEFAULTS["rtol"],
        atol=LBFGS_DEFAULTS["atol"],
        gradtol=LBFGS_DEFAULTS["gradtol"],
        history_size=LBFGS_DEFAULTS["history_size"],
        minstep=LBFGS_DEFAULTS["minstep"],
        verbose=LBFGS_DEFAULTS["verbose"],
        segment_ids=None,
        fixed_iterations=LBFGS_DEFAULTS["fixed_iterations"],
        *,
        n_segments=None,
        patience=LBFGS_DEFAULTS["patience"],
        value_only_line_search: bool = LBFGS_DEFAULTS["value_only_line_search"],
    ):
        lv = locals()
        super().__init__(params, {k: lv[k] for k in _DEFAULT_KEYS})
        self._configure(lv, overwrite_group=False)
        if len(self.param_groups) != 1:
            raise ValueError(
                "LBFGS doesn't support per-parameter options (parameter groups)"
            )
        self._params = self.param_groups[0]["params"]
        self.release()
        self._init_segments(segment_ids, n_segments)

    def _init_segments(self, segment_ids, n_segments):
        p = self._params[0]
        if segment_ids is None:
            segment_ids = torch.zeros(p.numel(), dtype=torch.int64, device=p.device)
            if n_segments is None and p.numel():
                self._segment_ids, self._pad_index = segment_ids, None
                self._n_segments, self._segment_size = 1, p.numel()
                self._segments_are_dense = True
                return
        ids = segment_ids.reshape(-1).to(dtype=torch.int64)
        if ids.numel() != p.numel():
            raise AssertionError("segment_ids needs one entry per parameter element")
        self._segment_ids = ids.to(p.device)
        _, self._n_segments, self._segment_size, pad = prepare_segments_host(
            ids.cpu().numpy(), n_segments, dtype="int64"
        )
        self._segments_are_dense = pad is None
        self._pad_index = None if pad is None else torch.as_tensor(pad, device=p.device)

    def __getstate__(self):
        return {
            **super().__getstate__(),
            **{a: getattr(self, a) for a in _PICKLE_ATTRS},
        }

    def __setstate__(self, state):
        super().__setstate__(state)
        group = self.param_groups[0]
        self._params = group["params"]
        for attr in ("_minstep", "verbose", "value_only_line_search"):
            self.__dict__.setdefault(attr, LBFGS_DEFAULTS[attr.lstrip("_")])
        self.release()
        if "_segment_ids" not in self.__dict__:
            p = self._params[0]
            if ps := self.state.get(p):
                hist = ps.get("old_dirs_mat")
                if hist is None:
                    hist = ps.get("old_stps_mat")
                bad_hist = hist is not None and (
                    hist.ndim != 3 or hist.shape[1:] != (1, p.numel())
                )
                bad_state = "grad_pad" in ps or any(
                    isinstance(ps.get(k), torch.Tensor) and ps[k].numel() > 1
                    for k in (*_SEGMENT_FLAGS, "prev_loss_vec", "t")
                )
                if bad_hist or bad_state:
                    raise ValueError(
                        "Cannot unpickle a legacy multi-segment or ragged LBFGS_Armijo state "
                        "without segment metadata; construct LBFGS_Armijo with segment_ids and "
                        "use load_state_dict() instead."
                    )
            self._init_segments(None, None)
        migrate_settings(group, self._dtype_tolerance())

    def release(self) -> None:
        """Release cached CUDA graphs and temporary scratch buffers."""
        self._outer_graph_cache = self._cuda_fast_bufs = self._ragged_vectors = None
        self._sy_cache = self._sy_scratch = self._lbfgs_work = None
        self._step_gpu_buf = self._sum_scratch = self._last_loss_vec = None

    def reset(self) -> None:
        """Reset trajectory state while retaining shape-compatible scratch."""
        param = self._params[0]
        param.grad = None
        if not (st := self.state.get(param)):
            return
        for k in ("func_evals", "n_iter", "history_start", "history_count"):
            st[k] = 0
        for k in ("any_needs_reset", "any_was_reset", "any_inactive"):
            st[k] = False
        st.pop("prev_loss_vec", None)
        if st.get("x_ref") is not None:
            st["x_ref"].copy_(param.data.view(-1))
        for name in _SEGMENT_FLAGS:
            if st.get(name) is not None:
                st[name].zero_()
        self._last_loss_vec = None
        if self._sy_cache is not None:
            self._sy_cache = (*self._sy_cache[:3], False)

    def _seg_sum(self, values):
        shape = (self._n_segments, self._segment_size)
        if self._segments_are_dense:
            return values.view(shape).sum(-1)
        self._sum_scratch = _ensure_tensor(
            self._sum_scratch, shape, values.dtype, values.device
        )
        return self._pad(values, out=self._sum_scratch).sum(-1)

    def _seg_amax(self, values):
        if self._segments_are_dense:
            return values.view(self._n_segments, self._segment_size).amax(-1)
        out = torch.zeros(self._n_segments, dtype=values.dtype, device=values.device)
        return out.scatter_reduce_(
            0, self._segment_ids, values, "amax", include_self=False
        )

    def _pad(self, values, out=None):
        shape = (self._n_segments, self._segment_size)
        if self._segments_are_dense:
            p = values.view(shape)
            return p if out is None else out.copy_(p)
        out = values.new_empty(shape) if out is None else out
        out.zero_().view(-1)[self._pad_index] = values
        return out

    def _unpad(self, padded, out=None):
        flat = padded.reshape(-1)
        if self._segments_are_dense:
            return flat if out is None else out.copy_(flat)
        if out is None:
            return flat[self._pad_index]
        return torch.index_select(flat, 0, self._pad_index, out=out)

    def _per_element(self, seg_vals):
        if self._n_segments == 1:
            return seg_vals[0]
        if (
            self._segments_are_dense
            and seg_vals.device.type == "cpu"
            and seg_vals.shape == (self._n_segments,)
            and not (torch.is_grad_enabled() and seg_vals.requires_grad)
        ):
            return seg_vals.repeat_interleave(self._segment_size)
        return seg_vals[self._segment_ids]

    def _wrap_closure(self, closure):
        def wrapped():
            loss = closure()
            dt = self._params[0].dtype
            if torch.is_tensor(loss) and loss.dtype != dt:
                if torch.promote_types(loss.dtype, dt) != dt:
                    raise TypeError(
                        "objective precision exceeds optimizer parameter precision"
                    )
                loss = loss.to(dtype=dt)
            self._last_loss_vec = (
                loss.detach().reshape(self._n_segments)
                if torch.is_tensor(loss) and loss.numel() == self._n_segments
                else None
            )
            return loss

        for attr, default in _CLOSURE_DEFAULTS.items():
            setattr(wrapped, attr, getattr(closure, attr, default))
        return wrapped

    def _setup_group(self):
        assert len(self.param_groups) == 1
        assert len(self._params) == 1, "This version requires single tensor"
        return self.param_groups[0]

    def _setup_parameter(self):
        return self._params[0]

    def _setup_state(self, param):
        return self.state[param]

    def _dtype_tolerance(self):
        return float(torch.finfo(self._params[0].dtype).eps ** 0.5)

    _setup_vectors = staticmethod(lambda p: (p.data.view(-1), p.grad.data.view(-1)))
    _empty_like, _zeros_like = map(staticmethod, (torch.empty_like, torch.zeros_like))
    _any_true, _finalize_search = map(staticmethod, (_any_true, _armijo_finalize))
    _copy, _clone, _zero = map(
        staticmethod, (torch.Tensor.copy_, torch.Tensor.clone, torch.Tensor.zero_)
    )
    _where, _abs, _isfinite, _sign = map(
        staticmethod, (torch.where, torch.abs, torch.isfinite, torch.sign)
    )
    _state_cast = staticmethod(lambda v, k: v.bool() if k == "bool" else v.long())
    _steepest_direction = staticmethod(lambda d, g: torch.neg(g, out=d))
    _count_true = staticmethod(lambda m: int(m.sum().item()))
    _total_loss = staticmethod(lambda loss: float(loss.detach().sum()))
    _cap_step = staticmethod(lambda step, maximum: step.clamp(max=maximum))
    _freeze_direction = staticmethod(lambda d, active: d.masked_fill_(~active, 0))
    _current_gradient = staticmethod(lambda ctx: ctx.param.grad.data.view(-1))

    @staticmethod
    def _allocate(shape, ref, kind, *, zero):
        fn = torch.zeros if zero else torch.empty
        return fn(shape, dtype=_ALLOC_DTYPES[kind] or ref.dtype, device=ref.device)

    @staticmethod
    def _line_search(fn, sl, bl, st, sr, *, minstep):
        return armijo_linesearch_segmented(
            fn,
            sl,
            bl,
            st,
            sr,
            minstep=minstep,
            execution=_TorchArmijoExecution,
            combine_checks=sr.is_cuda,
        )

    def _initial_step(self, x, value):
        return torch.full(
            (self._n_segments,), float(value), dtype=x.dtype, device=x.device
        )

    def _update_trial(self, ctx, step):
        if self._n_segments == 1 and step.device.type == "cpu":
            if (alpha := float(step.item())) == 0.0:
                ctx.x.copy_(ctx.x_backup)
            else:
                torch.add(ctx.x_backup, ctx.d, alpha=alpha, out=ctx.x)
            return
        x, backup, d = ctx.x, ctx.x_backup, ctx.d
        if step.device != x.device:
            self._step_gpu_buf = _ensure_tensor(
                self._step_gpu_buf, step.shape, x.dtype, x.device
            )
            step = self._step_gpu_buf.copy_(step, non_blocking=True)
        if self._segments_are_dense:
            sh = (self._n_segments, self._segment_size)
            step = step.view(-1, 1)
            backup, x, d = (v.view(sh) for v in (backup, x, d))
        else:
            step = self._per_element(step)
        torch.addcmul(backup, d, step, out=x)
        torch.where(step == 0, backup, x, out=x)

    def _search_steps(self, func, slope, baseline, start, searching):
        search = super()._search_steps
        if (
            slope.device.type not in ("cuda", "mps")
            or self._n_segments > 64
            or self.value_only_line_search
            or torch.is_grad_enabled()
        ):
            return search(func, slope, baseline, start, searching)
        s_h, b_h, t_h, m_h = torch.stack((slope, baseline, start, searching)).cpu()
        out = search(lambda step: func(step).cpu(), s_h, b_h, t_h, m_h.bool())
        return (*out[:4], out[4].to(slope.device, non_blocking=True), out[5])

    def _record_failures(self, ctx, failed):
        super()._record_failures(ctx, failed.to(ctx.x.device))

    def _sync_sy(self, ctx, Y, S, SY, slots, count=0):
        dirs, stps = ctx.old_dirs_mat, ctx.old_stps_mat
        poses, _, size = Y.shape
        native = _native_sy_ok(Y.device, dirs.dtype, poses)
        if native:
            sh, dev, dt = (poses, size), Y.device, dirs.dtype
            if self._sy_scratch is None or not _matches(
                self._sy_scratch[0], sh, dt, dev
            ):
                e = tuple(torch.empty(sh, dtype=dt, device=dev) for _ in range(3))
                z = torch.zeros(sh, dtype=dt, device=dev)
                self._sy_scratch = (
                    *e,
                    z,
                    torch.empty((0,), dtype=torch.bool, device=dev),
                )
        else:
            span = slice(slots.start, slots.stop)
            Y[:, span].copy_(dirs[span].swapaxes(0, 1))
            S[:, span].copy_(stps[span].swapaxes(0, 1))
        for j in slots:
            m = max(count, j + 1)
            if native:
                yd, sd = dirs[j].to(Y.device), stps[j].to(Y.device)
                _lbfgs_sy_op(Y, S, SY, yd, sd, j, m, self._sy_scratch)
                del yd, sd
            else:
                torch.bmm(Y[:, :m], S[:, j, :, None], out=SY[:, j, :m, None])
                torch.bmm(S[:, :m], Y[:, j, :, None], out=SY[:, :m, j, None])

    def _ensure_sy_cache(self, ctx):
        dirs = ctx.old_dirs_mat
        cap, poses, seg_size = dirs.shape
        dev = torch.device("cpu") if dirs.device.type == "mps" else dirs.device
        cache, sh = self._sy_cache, (poses, cap, seg_size)
        if cache is not None and _matches(cache[0], sh, torch.float64, dev):
            if cache[3]:
                return cache
            Y, S, SY, _ = cache
        else:
            Y = torch.empty(sh, dtype=torch.float64, device=dev)
            S, SY = torch.empty_like(Y), Y.new_empty((poses, cap, cap))
        if ctx.history_count > 0:
            self._sync_sy(ctx, Y, S, SY, range(ctx.history_count))
        self._sy_cache = (Y, S, SY, True)
        return self._sy_cache

    def _write_history(self, ctx, idx, y, s, keep):
        tracks_grad = torch.is_grad_enabled() and ctx.old_dirs_mat.requires_grad
        if (
            self._segments_are_dense
            and _native_sy_ok(ctx.x.device, ctx.x.dtype, self._n_segments)
            and not tracks_grad
        ):
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            sc = (ctx.old_dirs_mat[idx], ctx.old_stps_mat[idx], ctx.x_ref, ctx.x, keep)
            _lbfgs_sy_op(Y, S, SY, y, s, idx, max(ctx.history_count, idx + 1), sc)
            return
        if self._n_segments == 1:
            ctx.old_dirs_mat[idx, 0].copy_(y)
            ctx.old_stps_mat[idx, 0].copy_(s)
            ctx.x_ref.copy_(ctx.x)
        else:
            ke, z = self._per_element(keep), y.new_zeros(())
            for val, hist in ((y, ctx.old_dirs_mat), (s, ctx.old_stps_mat)):
                if self._segments_are_dense:
                    torch.where(ke, val, z, out=hist[idx].view(-1))
                else:
                    self._pad(torch.where(ke, val, z), out=hist[idx])
            ctx.x_ref = torch.where(ke, ctx.x, ctx.x_ref)
        if not tracks_grad:
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            self._sync_sy(ctx, Y, S, SY, range(idx, idx + 1), ctx.history_count)

    def _ensure_lbfgs_work_bufs(self, history):
        poses, cap, size = history.shape
        key, work = (poses, size, history.device), self._lbfgs_work
        if work is not None and work[0] == key and work[1] >= cap:
            return work[2]
        same = work is not None and work[0] == key
        q = work[2][0] if same else history.new_empty((poses, size))
        bufs = (q, history.new_empty((4 * poses * cap,)))
        self._lbfgs_work, self._outer_graph_cache = (key, cap, bufs), None
        return bufs

    def _cuda_fast_capable(self, t, cap):
        return (
            t.device.type == "cuda"
            and not (self.value_only_line_search or self.verbose)
            and t.dtype in (torch.float32, torch.float64)
            and t.is_contiguous()
            and 1 <= self._n_segments <= 65535
            and self._segment_size > 0
            and 1 <= cap <= 256
        )

    def _history_direction(self, ctx, dirs_v, stps_v):
        gout = None if self._segments_are_dense else ctx.state["grad_pad"]
        gpad = self._pad(ctx.flat_grad, out=gout)
        m, poses = dirs_v.shape[0], gpad.shape[0]
        if _needs_grad(gpad, dirs_v, stps_v):
            d = _lbfgs_two_loop(gpad, dirs_v, stps_v, ctx.history_start)
        else:
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            grad = gpad.to(Y.device)
            if grad.device.type in ("cpu", "cuda") and m <= 256:
                q, small = self._ensure_lbfgs_work_bufs(Y)
                local = grad.device == ctx.x.device
                in_place = self._segments_are_dense and local
                if in_place:
                    d = ctx.d.view_as(grad)
                elif not local:
                    d = torch.empty_like(grad)
                else:
                    d = ctx.state["d_pad"] = _ensure_tensor(
                        ctx.state.get("d_pad"), grad.shape, grad.dtype, grad.device
                    )
                _bridge.lbfgs_op(0, [grad, Y, S, SY, q, small, d], m, ctx.history_start)
                if in_place:
                    return ctx.d
            else:
                single = poses == 1 and grad.dtype == torch.float32
                d = compact_lbfgs_direction(
                    grad,
                    Y[:, :m],
                    S[:, :m],
                    ctx.history_start,
                    execution=_TorchCompactLBFGS,
                    pose_major=True,
                    precomputed_sy=SY[:, :m, :m],
                    single_segment=single,
                    use_bmm=poses > 1,
                )
        return ctx.d.copy_(self._unpad(d.to(ctx.x.device)))

    def _will_capture_outer_graph(self, *, graph_objective, segmented):
        if not (graph_objective and segmented):
            return False
        g, p = self.param_groups[0], self._params[0]
        if g["max_iter"] < 16:
            return False
        n_iter = self.state.get(p, {}).get("n_iter", 0)
        cap = min(g["history_size"], max(1, n_iter + g["max_iter"] - 1))
        return self._cuda_fast_capable(p, cap)

    def _prepare_cuda_fast_step(self, ctx):
        poses, seg_size = self._n_segments, self._segment_size
        dev, dt = ctx.x.device, ctx.x.dtype
        Y, S, SY, _ = self._ensure_sy_cache(ctx)
        q_buf, small_buf = self._ensure_lbfgs_work_bufs(Y)
        if ctx.prev_flat_grad is None:
            ctx.prev_flat_grad = torch.empty_like(ctx.flat_grad)
        if ctx.t is None:
            ctx.t = torch.empty((poses,), dtype=dt, device=dev)
        bufs, n_elem = self._cuda_fast_bufs, poses * seg_size
        if (
            bufs is None
            or not _matches(bufs[0], (8, poses), dt, dev)
            or bufs[3].numel() != n_elem
        ):
            specs = (
                ((8, poses), dt),
                (poses, torch.int64),
                ((4, poses), torch.bool),
                ((poses, seg_size), dt),
                (n_elem, dt),
                (7, torch.int32),
                (10, torch.float64),
            )
            dev_b = tuple(torch.empty(s, device=dev, dtype=d) for s, d in specs)
            host_b = tuple(
                torch.empty_like(t, device="cpu", pin_memory=True) for t in dev_b[5:]
            )
            bufs = self._cuda_fast_bufs = dev_b + host_b
            self._outer_graph_cache = None
        bufs[0][4].copy_(ctx.loss_vec)
        tols = [
            float("nan") if v is None else float(v)
            for v in (ctx.gradtol, ctx.atol, ctx.rtol)
        ]
        h_vals = (ctx.history_count, ctx.history_start, -1, 0, 0, 0, 0)
        p_head = (float(ctx.lr), self._minstep, 0.5, 0.1, 0.8)
        p_vals = (*p_head, *tols, ctx.patience, bool(ctx.fixed_iterations))
        for h, db, vals in zip(bufs[7:], bufs[5:7], (h_vals, p_vals)):
            h.numpy()[:] = vals
            db.copy_(h, non_blocking=True)
        return (Y, S, SY, q_buf, small_buf), bufs

    def _capture_outer_graph(self, ctx, closure, history0, fg_buf, evaluate):
        owner = getattr(closure, "_graph_owner", None)
        w = getattr(closure, "_graph_weights", None)
        st = getattr(closure, "_graph_state_token", None)
        key = None
        if owner is not None:
            kt = (ctx.x, ctx.old_dirs_mat, history0, ctx.t, ctx.prev_flat_grad, fg_buf)
            wptr = 0 if w is None else w.data_ptr()
            ptrs = tuple(t.data_ptr() for t in kt)
            key = (
                id(owner),
                st,
                ctx.history_size,
                ctx.x.dtype,
                ctx.x.device,
                wptr,
                ptrs,
            )
        c = self._outer_graph_cache
        if key is not None and c is not None and c[0] == key and c[1]() is owner:
            if w is None if c[3] is None else c[3]() is w:
                return c[2]
        graph = torch.cuda.CUDAGraph()
        rec = _record(graph, capture_error_mode="thread_local")
        with capture_guard(), _capture_stream(ctx.x.device), rec:
            evaluate()
        if key is not None:
            wref = None if w is None else weakref.ref(w)
            self._outer_graph_cache = (key, weakref.ref(owner), graph, wref)
        return graph

    def _cuda_step_vectors(self, ctx):
        poses, seg_size = self._n_segments, self._segment_size
        vecs = (ctx.x, ctx.x_backup, ctx.x_ref, ctx.d, ctx.prev_flat_grad)
        if self._segments_are_dense:
            return vecs, tuple(v.view(poses, seg_size) for v in vecs)
        sh = (5, poses, seg_size)
        if not _matches(self._ragged_vectors, sh, ctx.x.dtype, ctx.x.device):
            self._ragged_vectors = ctx.x.new_zeros(sh)
            self._outer_graph_cache = None
        pad = self._ragged_vectors.unbind()
        self._pad(ctx.x, out=pad[0])
        self._pad(ctx.x_ref, out=pad[2])
        if ctx.state["n_iter"]:
            self._pad(ctx.prev_flat_grad, out=pad[4])
        return vecs, pad

    def _run_step_loop(self, ctx, closure, line_search_closure):
        if ctx.loss_vec is not None:
            ctx.orig_loss = ctx.orig_loss.sum()
        if ctx.max_iter <= 0:
            if ctx.fresh_history:
                ctx.d.zero_()
                ctx.x_backup.copy_(ctx.x.detach())
            return super()._run_step_loop(ctx, closure, line_search_closure)
        if (
            self._cuda_fast_capable(ctx.x, ctx.history_size)
            and ctx.loss_vec is not None
            and ctx.loss_vec.device == ctx.x.device
            and ctx.flat_grad.is_contiguous()
            and not _needs_grad(ctx.x, ctx.flat_grad, ctx.old_dirs_mat)
            and (
                self._segments_are_dense
                or closure._graph_objective
                or closure._batched_poll
            )
        ):
            return self._run_cuda_fast_loop(ctx, closure)
        return super()._run_step_loop(ctx, closure, line_search_closure)

    def _run_cuda_fast_loop(self, ctx, closure):
        poses, seg_size, m_cap = self._n_segments, self._segment_size, ctx.history_size
        history, bufs = self._prepare_cuda_fast_step(ctx)
        ls_sc, status, ls_b, g_acc, fg_buf, h_meta, p_dev, h_host, _ = bufs
        ragged = not self._segments_are_dense
        step_vecs = self._cuda_step_vectors(ctx)
        x2, xb2, xr2, d2, pg2 = step_vecs[1]
        start_hc, n_iter, flags = int(ctx.history_count), 0, 0
        gobj = bool(closure._graph_objective)
        interval = 16 if (gobj or closure._batched_poll) else 1
        will_graph = gobj and ctx.max_iter >= 16

        def step_grad(g):
            if ragged:
                self._pad(g, out=fg_buf.view(poses, seg_size))
                return fg_buf
            return fg_buf.copy_(g) if will_graph else g

        fg = step_grad(ctx.flat_grad)
        dir_tail = [ctx.old_dirs_mat, ctx.old_stps_mat, *history, ctx.t, ls_sc]
        dir_tail += [*_direction_flags(ctx), ls_b, h_meta, p_dev]
        srch_tail = [ls_sc, status, ls_b, ctx.t, *_search_flags(ctx), h_meta, p_dev]
        sub, poll_at, graph = 0, min(interval, ctx.max_iter), None

        def evaluate(g_iter, m_bnd):
            nonlocal fg
            retry = interval == 1 and flags & 1
            if retry:
                h_meta[4].fill_(1)
            else:
                step_in = [x2, xb2, xr2, fg, pg2, d2, *dir_tail]
                _bridge.lbfgs_op(2, step_in, g_iter, m_bnd)
            if ragged:
                self._unpad(x2, out=ctx.x)
            closure()
            fg = step_grad(ctx.param.grad.data.view(-1))
            pt, sh = [x2, xb2, d2, fg], [g_acc, self._last_loss_vec, *srch_tail]
            if not retry:
                _bridge.lbfgs_op(3, pt + sh, 0, 0)
            _bridge.lbfgs_op(4, [*pt, pg2, *sh], 0, 0)

        while n_iter < ctx.max_iter:
            sub += 1
            if sub == 2 and will_graph:
                graph = self._capture_outer_graph(
                    ctx, closure, history[0], fg_buf, lambda: evaluate(2, m_cap)
                )
            if graph is None:
                evaluate(int(ctx.state["n_iter"]) + sub, min(m_cap, start_hc + sub))
            else:
                graph.replay()
            if sub < poll_at:
                continue
            h_host.copy_(h_meta)
            flags, n_iter = int(h_host[3]), int(h_host[5])
            poll_at += min(interval, ctx.max_iter - n_iter)
            if flags & 2:
                report_inaccurate_gradient(
                    ls_b[2], *(ls_sc[i] for i in (2, 5, 7, 0)), _TorchArmijoExecution
                )
                h_meta[3].fill_(flags & ~2)
            if flags & 4:
                break
        return self._commit_cuda_fast_state(
            ctx, step_vecs, fg, bufs, (n_iter, sub, flags), will_graph
        )

    def _commit_cuda_fast_state(self, ctx, step_vecs, fg, bufs, counts, will_graph):
        n_iter, sub, flags = counts
        ls_sc, h_host = bufs[0], bufs[7]
        ragged = not self._segments_are_dense
        ctx.state["n_iter"] += n_iter
        if sub:
            ctx.state["func_evals"] += int(h_host[6])
        if n_iter > 0:
            ctx.history_count, ctx.history_start = int(h_host[0]), int(h_host[1])
            ctx.any_needs_reset, ctx.any_was_reset, ctx.any_inactive = (
                bool(flags & b) for b in (8, 16, 32)
            )
            ctx.prev_loss_vec = ls_sc[7].clone()
            if ragged:
                for c, m in zip(*step_vecs):
                    self._unpad(m, out=c)
                ctx.param.grad = self._unpad(fg).view_as(ctx.param)
            elif will_graph:
                ctx.param.grad = fg.view_as(ctx.param).clone()
            if will_graph or ragged:
                self._last_loss_vec = None
        ctx.state.update((name, getattr(ctx, name)) for name in self._step_fields)
        return ctx.orig_loss

    def _reset_history(self, ctx):
        reset = ctx.needs_reset
        for m in (ctx.old_dirs_mat, ctx.old_stps_mat):
            m.masked_fill_(reset[None, :, None], 0.0)
        if self._sy_cache is not None and self._sy_cache[3]:
            Y, S, SY, _ = self._sy_cache
            cr = reset.to(Y.device)[:, None, None]
            for m in (Y, S, SY):
                m.masked_fill_(cr, 0.0)
