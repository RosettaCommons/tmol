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
_PICKLE_ATTRS = (
    "_minstep",
    "_segment_ids",
    "_n_segments",
    "_segment_size",
    "_segments_are_dense",
    "_pad_index",
    "verbose",
    "value_only_line_search",
)
_CLOSURE_DEFAULTS = {
    "_graph_objective": False,
    "_batched_poll": False,
    "_graph_owner": None,
    "_graph_weights": None,
    "_graph_state_token": None,
}


def _needs_grad(a, b, c):
    return torch.is_grad_enabled() and (
        a.requires_grad or b.requires_grad or c.requires_grad
    )


def _matches(tensor, shape, dtype, device) -> bool:
    return (
        tensor is not None
        and tensor.shape == shape
        and tensor.dtype == dtype
        and tensor.device == device
    )


def _ensure_tensor(tensor, shape, dtype, device) -> torch.Tensor:
    if _matches(tensor, shape, dtype, device):
        return tensor
    return torch.empty(shape, dtype=dtype, device=device)


def _native_sy_ok(device: torch.device, dtype: torch.dtype, poses: int) -> bool:
    return (
        device.type in ("cpu", "cuda")
        and dtype in (torch.float32, torch.float64)
        and (device.type == "cpu" or poses <= 65535)
    )


def _lbfgs_sy_op(Y, S, SY, y_slot, s_slot, idx, m, scratch):
    dirs, stps, ref, x, keep = scratch
    _bridge.lbfgs_op(
        1, [dirs, stps, Y, S, SY, ref, y_slot, s_slot, x, keep], int(idx), int(m)
    )


def _make_armijo_op(op: int, n_tensors: int, *, single: bool = False):
    def _op(*args):
        tensors = list(args[:n_tensors])
        scalars = (*args[n_tensors:], 0.0, 0.0)[:2]
        dev = tensors[0].device
        if dev.type == "mps":
            out = [
                t.to(dev)
                for t in _bridge.armijo(op, [t.cpu() for t in tensors], *scalars)
            ]
        else:
            out = _bridge.armijo(op, tensors, *scalars)
        return out[0] if single else tuple(out)

    return _op


_armijo_start = _make_armijo_op(0, 2, single=True)
_armijo_classify = _make_armijo_op(1, 5)
_armijo_trial = _make_armijo_op(2, 3, single=True)
_armijo_update = _make_armijo_op(3, 8)
_armijo_finalize = _make_armijo_op(4, 5)


class _TorchCompactLBFGS:
    float64 = staticmethod(torch.Tensor.double)
    cast = staticmethod(torch.Tensor.to)
    mv = staticmethod(torch.mv)
    mm = staticmethod(torch.mm)
    bmm = staticmethod(torch.bmm)
    einsum = staticmethod(torch.einsum)
    roll = staticmethod(torch.roll)
    triu = staticmethod(torch.triu)
    solve_triangular = staticmethod(torch.linalg.solve_triangular)
    diagonal = staticmethod(lambda matrix: matrix.diagonal(dim1=-2, dim2=-1))

    @staticmethod
    def fill_diagonal_where(matrix, mask, value):
        matrix.diagonal(dim1=-2, dim2=-1).masked_fill_(mask, value)
        return matrix


def _lbfgs_two_loop(grad, dirs, stps, history_start=0, double_scratch=None):
    """Compact L-BFGS search direction ``-H_k @ grad`` (Byrd-Nocedal-Schnabel 1994)."""
    if grad.device.type == "mps":
        dev = grad.device
        return _lbfgs_two_loop(
            grad.cpu(), dirs.cpu(), stps.cpu(), history_start, double_scratch
        ).to(dev)
    promoted_history = None
    if double_scratch is not None and stps.dtype != torch.float64:
        m = stps.shape[0]
        promoted_history = (
            double_scratch[0][:m].view_as(dirs).copy_(dirs),
            double_scratch[1][:m].view_as(stps).copy_(stps),
        )
    unbatched = grad.dim() == 1
    poses = 1 if unbatched else grad.shape[0]
    return compact_lbfgs_direction(
        grad,
        dirs,
        stps,
        history_start,
        execution=_TorchCompactLBFGS,
        promoted_history=promoted_history,
        single_segment=poses == 1 and grad.dtype == torch.float32,
        use_bmm=(
            not unbatched
            and poses > 1
            and stps.shape[1] == dirs.shape[1] == poses
            and stps.shape[2] == dirs.shape[2] == grad.shape[1]
            and not _needs_grad(grad, dirs, stps)
        ),
    )


def _any_true(mask):
    return bool(mask) if mask.numel() == 1 else bool(mask.any())


class _TorchArmijoExecution:
    start = staticmethod(_armijo_start)
    classify = staticmethod(_armijo_classify)
    trial = staticmethod(_armijo_trial)
    update = staticmethod(_armijo_update)
    any_true = staticmethod(_any_true)
    equal = staticmethod(torch.equal)
    decisions = staticmethod(
        lambda failed, active: torch.stack((failed, active)).any(dim=1).tolist()
    )
    failed_indices = staticmethod(
        lambda failed: failed.nonzero(as_tuple=False).flatten().tolist()
    )


class LBFGS_Armijo(SegmentedLBFGSPolicy, Optimizer):
    """Segmented L-BFGS optimizer with Rosetta-calibrated Armijo line search."""

    supports_segments = True
    supports_segment_count = True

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
        param, param_name = params[0], None
        if isinstance(param, tuple):
            if len(param) != 2 or not isinstance(param[0], str):
                raise TypeError(
                    "named optimizer parameters must be (name, Tensor) pairs"
                )
            param_name, param = param
        if not isinstance(param, torch.Tensor):
            raise TypeError(f"optimizer parameter must be a Tensor, got {type(param)}")
        if not param.is_leaf and not param.retains_grad:
            raise ValueError("can't optimize a non-leaf Tensor")
        group = {**self.defaults, **param_group, "params": [param]}
        if param_name is not None:
            group["param_names"] = [param_name]
        self.param_groups.append(group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Reset the single optimized tensor's gradient."""
        param = self._params[0]
        if param.grad is None:
            return
        if set_to_none:
            param.grad = None
        else:
            if param.grad.grad_fn is not None:
                param.grad.detach_()
            else:
                param.grad.requires_grad_(False)
            param.grad.zero_()

    def _configure(
        self, settings: dict[str, Any], *, overwrite_group: bool = True
    ) -> None:
        group = self.param_groups[0]
        if overwrite_group:
            values = {name: settings[name] for name in self.defaults}
            validate_settings(
                {**group, **values},
                settings["value_only_line_search"],
                minstep=settings["minstep"],
            )
            group.update(values)
            self.defaults.update(values)
        else:
            validate_settings(
                group,
                settings["value_only_line_search"],
                minstep=settings["minstep"],
            )
        self._minstep = float(settings["minstep"])
        self.verbose = settings["verbose"]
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
        local_vars = locals()
        super().__init__(params, {k: local_vars[k] for k in _DEFAULT_KEYS})
        self._configure(local_vars, overwrite_group=False)
        if len(self.param_groups) != 1:
            raise ValueError(
                "LBFGS doesn't support per-parameter options (parameter groups)"
            )
        self._params = self.param_groups[0]["params"]
        self.release()
        self._init_segments(segment_ids, n_segments)

    def _init_segments(self, segment_ids, n_segments) -> None:
        param = self._params[0]
        if segment_ids is None:
            segment_ids = torch.zeros(
                param.numel(), dtype=torch.int64, device=param.device
            )
            if n_segments is None and param.numel():
                self._segment_ids, self._pad_index = segment_ids, None
                self._n_segments, self._segment_size = 1, param.numel()
                self._segments_are_dense = True
                return
        ids = segment_ids.reshape(-1).to(dtype=torch.int64)
        if ids.numel() != param.numel():
            raise AssertionError("segment_ids needs one entry per parameter element")
        self._segment_ids = ids.to(param.device)
        _, self._n_segments, self._segment_size, pad = prepare_segments_host(
            ids.cpu().numpy(), n_segments, dtype="int64"
        )
        self._segments_are_dense = pad is None
        self._pad_index = (
            None if pad is None else torch.as_tensor(pad, device=param.device)
        )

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
        # Rebuild scratch and caches from the restored history, even when unchanged.
        self.release()
        if "_segment_ids" not in self.__dict__:
            param = self._params[0]
            pstate = self.state.get(param)
            if pstate:
                hist = pstate.get("old_dirs_mat")
                if hist is None:
                    hist = pstate.get("old_stps_mat")
                bad_hist = hist is not None and (
                    hist.ndim != 3 or hist.shape[1:] != (1, param.numel())
                )
                bad_seg = "grad_pad" in pstate or any(
                    isinstance(pstate.get(k), torch.Tensor) and pstate[k].numel() > 1
                    for k in (*_SEGMENT_FLAGS, "prev_loss_vec", "t")
                )
                if bad_hist or bad_seg:
                    raise ValueError(
                        "Cannot unpickle a legacy multi-segment or ragged "
                        "LBFGS_Armijo state without segment metadata; construct "
                        "LBFGS_Armijo with segment_ids and use load_state_dict() "
                        "instead."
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
        state = self.state.get(param)
        if not state:
            return
        state.update(
            dict.fromkeys(("func_evals", "n_iter", "history_start", "history_count"), 0)
            | dict.fromkeys(("any_needs_reset", "any_was_reset", "any_inactive"), False)
        )
        state.pop("prev_loss_vec", None)
        if state.get("x_ref") is not None:
            state["x_ref"].copy_(param.data.view(-1))
        for name in _SEGMENT_FLAGS:
            if state.get(name) is not None:
                state[name].zero_()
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
            padded = values.view(shape)
            return padded if out is None else out.copy_(padded)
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

    def _per_element(self, segment_values: torch.Tensor) -> torch.Tensor:
        if self._n_segments == 1:
            return segment_values[0]
        if (
            self._segments_are_dense
            and segment_values.device.type == "cpu"
            and segment_values.shape == (self._n_segments,)
            and not (torch.is_grad_enabled() and segment_values.requires_grad)
        ):
            return segment_values.repeat_interleave(self._segment_size)
        return segment_values[self._segment_ids]

    def _wrap_closure(self, closure):
        def wrapped():
            loss = closure()
            dtype = self._params[0].dtype
            if torch.is_tensor(loss) and loss.dtype != dtype:
                if torch.promote_types(loss.dtype, dtype) != dtype:
                    raise TypeError(
                        "objective precision exceeds optimizer parameter precision"
                    )
                loss = loss.to(dtype=dtype)
            if torch.is_tensor(loss) and loss.numel() == self._n_segments:
                self._last_loss_vec = loss.detach().reshape(self._n_segments)
                return loss
            self._last_loss_vec = None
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
    _empty_like = staticmethod(torch.empty_like)
    _allocate = staticmethod(
        lambda shape, ref, kind, *, zero: (torch.zeros if zero else torch.empty)(
            shape,
            dtype={"real": ref.dtype, "bool": torch.bool, "index": torch.int64}[kind],
            device=ref.device,
        )
    )
    _state_cast = staticmethod(lambda v, k: v.bool() if k == "bool" else v.long())
    _copy = staticmethod(torch.Tensor.copy_)
    _clone = staticmethod(torch.Tensor.clone)
    _zero = staticmethod(torch.Tensor.zero_)
    _where = staticmethod(torch.where)
    _abs = staticmethod(torch.abs)
    _isfinite = staticmethod(torch.isfinite)
    _sign = staticmethod(torch.sign)
    _zeros_like = staticmethod(torch.zeros_like)
    _any_true = staticmethod(_any_true)

    @staticmethod
    def _line_search(func, slope, baseline, start, searching, *, minstep):
        return armijo_linesearch_segmented(
            func,
            slope,
            baseline,
            start,
            searching,
            minstep=minstep,
            execution=_TorchArmijoExecution,
            combine_checks=searching.is_cuda,
        )

    _finalize_search = staticmethod(_armijo_finalize)
    _steepest_direction = staticmethod(lambda d, g: torch.neg(g, out=d))
    _count_true = staticmethod(lambda m: int(m.sum().item()))
    _total_loss = staticmethod(lambda loss: float(loss.detach().sum()))
    _cap_step = staticmethod(lambda step, maximum: step.clamp(max=maximum))
    _freeze_direction = staticmethod(lambda d, active: d.masked_fill_(~active, 0))
    _current_gradient = staticmethod(lambda ctx: ctx.param.grad.data.view(-1))

    def _initial_step(self, x, value):
        return torch.full(
            (self._n_segments,), float(value), dtype=x.dtype, device=x.device
        )

    def _update_trial(self, ctx, step):
        if self._n_segments == 1 and step.device.type == "cpu":
            alpha = float(step.item())
            if alpha == 0.0:
                ctx.x.copy_(ctx.x_backup)
            else:
                torch.add(ctx.x_backup, ctx.d, alpha=alpha, out=ctx.x)
            return
        if step.device != ctx.x.device:
            self._step_gpu_buf = _ensure_tensor(
                self._step_gpu_buf, step.shape, ctx.x.dtype, ctx.x.device
            )
            self._step_gpu_buf.copy_(step, non_blocking=True)
            step = self._step_gpu_buf
        x, backup, direction = ctx.x, ctx.x_backup, ctx.d
        if self._segments_are_dense:
            shape = (self._n_segments, self._segment_size)
            step = step.view(-1, 1)
            backup, x, direction = (v.view(shape) for v in (backup, x, direction))
        else:
            step = self._per_element(step)
        torch.addcmul(backup, direction, step, out=x)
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
        # Keep the tiny control state on CPU. Only one energy vector crosses
        # back per eval; accepted steps are transferred by _update_trial.
        s_h, b_h, t_h, m_h = torch.stack((slope, baseline, start, searching)).cpu()
        out = search(lambda step: func(step).cpu(), s_h, b_h, t_h, m_h.bool())
        return (*out[:4], out[4].to(slope.device, non_blocking=True), out[5])

    def _record_failures(self, ctx, failed):
        super()._record_failures(ctx, failed.to(ctx.x.device))

    def _sync_sy(self, ctx, Y, S, SY, slots, count=0):
        """Replay history in incremental reduction order, including on rebuild."""
        dirs, stps = ctx.old_dirs_mat, ctx.old_stps_mat
        poses, _, size = Y.shape
        native = _native_sy_ok(Y.device, dirs.dtype, poses)
        if native:
            shape, dev, dt = (poses, size), Y.device, dirs.dtype
            if self._sy_scratch is None or not _matches(
                self._sy_scratch[0], shape, dt, dev
            ):
                self._sy_scratch = (
                    *(torch.empty(shape, dtype=dt, device=dev) for _ in range(3)),
                    torch.zeros(shape, dtype=dt, device=dev),
                    torch.empty((0,), dtype=torch.bool, device=dev),
                )
            scratch = self._sy_scratch
        else:
            span = slice(slots.start, slots.stop)
            Y[:, span].copy_(dirs[span].swapaxes(0, 1))
            S[:, span].copy_(stps[span].swapaxes(0, 1))
        for j in slots:
            m = max(count, j + 1)
            if native:
                _lbfgs_sy_op(
                    Y, S, SY, dirs[j].to(Y.device), stps[j].to(Y.device), j, m, scratch
                )
            else:
                torch.bmm(Y[:, :m], S[:, j, :, None], out=SY[:, j, :m, None])
                torch.bmm(S[:, :m], Y[:, j, :, None], out=SY[:, :m, j, None])

    def _ensure_sy_cache(self, ctx):
        dirs = ctx.old_dirs_mat
        cap, poses, seg_size = dirs.shape
        dev = torch.device("cpu") if dirs.device.type == "mps" else dirs.device
        cache, shape = self._sy_cache, (poses, cap, seg_size)
        if cache is not None and _matches(cache[0], shape, torch.float64, dev):
            if cache[3]:
                return cache
            Y, S, SY, _ = cache
        else:
            Y = torch.empty(shape, dtype=torch.float64, device=dev)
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
            _lbfgs_sy_op(
                Y,
                S,
                SY,
                y,
                s,
                idx,
                max(ctx.history_count, idx + 1),
                (ctx.old_dirs_mat[idx], ctx.old_stps_mat[idx], ctx.x_ref, ctx.x, keep),
            )
            return
        if self._n_segments == 1:
            ctx.old_dirs_mat[idx, 0].copy_(y)
            ctx.old_stps_mat[idx, 0].copy_(s)
            ctx.x_ref.copy_(ctx.x)
        else:
            keep_elem, zero = self._per_element(keep), y.new_zeros(())
            for value, history in ((y, ctx.old_dirs_mat), (s, ctx.old_stps_mat)):
                if self._segments_are_dense:
                    torch.where(keep_elem, value, zero, out=history[idx].view(-1))
                else:
                    self._pad(torch.where(keep_elem, value, zero), out=history[idx])
            ctx.x_ref = torch.where(keep_elem, ctx.x, ctx.x_ref)
        if not tracks_grad:
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            self._sync_sy(ctx, Y, S, SY, range(idx, idx + 1), ctx.history_count)

    def _ensure_lbfgs_work_bufs(self, history):
        poses, capacity, size = history.shape
        key, work = (poses, size, history.device), self._lbfgs_work
        if work is not None and work[0] == key and work[1] >= capacity:
            return work[2]
        q = (
            history.new_empty((poses, size))
            if work is None or work[0] != key
            else work[2][0]
        )
        buffers = (q, history.new_empty((4 * poses * capacity,)))
        self._lbfgs_work, self._outer_graph_cache = (key, capacity, buffers), None
        return buffers

    def _cuda_fast_capable(self, tensor: torch.Tensor, history_cap: int) -> bool:
        return (
            tensor.device.type == "cuda"
            and not (self.value_only_line_search or self.verbose)
            and tensor.dtype in (torch.float32, torch.float64)
            and tensor.is_contiguous()
            and 1 <= self._n_segments <= 65535
            and self._segment_size > 0
            and 1 <= history_cap <= 256
        )

    def _history_direction(self, ctx, old_dirs_view, old_stps_view):
        grad_pad = self._pad(
            ctx.flat_grad,
            out=None if self._segments_are_dense else ctx.state["grad_pad"],
        )
        m, poses = old_dirs_view.shape[0], grad_pad.shape[0]
        if _needs_grad(grad_pad, old_dirs_view, old_stps_view):
            direction = _lbfgs_two_loop(
                grad_pad, old_dirs_view, old_stps_view, ctx.history_start
            )
        else:
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            # Only MPS keeps FP64 history on a different device.
            grad = grad_pad.to(Y.device)
            if grad.device.type in ("cpu", "cuda") and m <= 256:
                q, small = self._ensure_lbfgs_work_bufs(Y)
                local = grad.device == ctx.x.device
                in_place = self._segments_are_dense and local
                if in_place:
                    direction = ctx.d.view_as(grad)
                elif not local:
                    direction = torch.empty_like(grad)
                else:
                    direction = ctx.state["d_pad"] = _ensure_tensor(
                        ctx.state.get("d_pad"), grad.shape, grad.dtype, grad.device
                    )
                _bridge.lbfgs_op(
                    0, [grad, Y, S, SY, q, small, direction], m, ctx.history_start
                )
                if in_place:
                    return ctx.d
            else:
                # Already-promoted histories are pose-major; no history transfer is needed.
                direction = compact_lbfgs_direction(
                    grad,
                    Y[:, :m],
                    S[:, :m],
                    ctx.history_start,
                    execution=_TorchCompactLBFGS,
                    pose_major=True,
                    precomputed_sy=SY[:, :m, :m],
                    single_segment=poses == 1 and grad.dtype == torch.float32,
                    use_bmm=poses > 1,
                )
        return ctx.d.copy_(self._unpad(direction.to(ctx.x.device)))

    def _will_capture_outer_graph(
        self, *, graph_objective: bool, segmented: bool
    ) -> bool:
        if not (graph_objective and segmented):
            return False
        group, param = self.param_groups[0], self._params[0]
        max_iter = group["max_iter"]
        if max_iter < 16:
            return False
        n_iter = self.state.get(param, {}).get("n_iter", 0)
        capacity = min(group["history_size"], max(1, n_iter + max_iter - 1))
        return self._cuda_fast_capable(param, capacity)

    def _prepare_cuda_fast_step(self, ctx):
        poses, seg_size = self._n_segments, self._segment_size
        dev, dtype = ctx.x.device, ctx.x.dtype
        Y, S, SY, _ = self._ensure_sy_cache(ctx)
        q_buf, small_buf = self._ensure_lbfgs_work_bufs(Y)
        if ctx.prev_flat_grad is None:
            ctx.prev_flat_grad = torch.empty_like(ctx.flat_grad)
        if ctx.t is None:
            ctx.t = torch.empty((poses,), dtype=dtype, device=dev)

        bufs, n_elem = self._cuda_fast_bufs, poses * seg_size
        if (
            bufs is None
            or not _matches(bufs[0], (8, poses), dtype, dev)
            or bufs[3].numel() != n_elem
        ):
            specs = (
                ((8, poses), dtype),
                (poses, torch.int64),
                ((4, poses), torch.bool),
                ((poses, seg_size), dtype),
                (n_elem, dtype),
                (7, torch.int32),
                (10, torch.float64),
            )
            dev_bufs = tuple(torch.empty(s, device=dev, dtype=dt) for s, dt in specs)
            host_bufs = tuple(
                torch.empty_like(t, device="cpu", pin_memory=True) for t in dev_bufs[5:]
            )
            bufs = self._cuda_fast_bufs = dev_bufs + host_bufs
            self._outer_graph_cache = None

        bufs[0][4].copy_(ctx.loss_vec)
        # Extract tensor-valued tolerances before writing host staging memory.
        tols = (
            float("nan") if v is None else float(v)
            for v in (ctx.gradtol, ctx.atol, ctx.rtol)
        )
        hist_vals = (ctx.history_count, ctx.history_start, -1, 0, 0, 0, 0)
        param_vals = (
            float(ctx.lr),
            self._minstep,
            0.5,
            0.1,
            0.8,
            *tols,
            ctx.patience,
            bool(ctx.fixed_iterations),
        )
        for host, dev_buf, vals in zip(bufs[7:], bufs[5:7], (hist_vals, param_vals)):
            host.numpy()[:] = vals
            dev_buf.copy_(host, non_blocking=True)
        return (Y, S, SY, q_buf, small_buf), bufs

    def _capture_outer_graph(self, ctx, closure, history0, flat_grad_buf, evaluate):
        owner, weights, state_token = (
            getattr(closure, k, None)
            for k in ("_graph_owner", "_graph_weights", "_graph_state_token")
        )
        key = None
        if owner is not None:
            key_tensors = (
                ctx.x,
                ctx.old_dirs_mat,
                history0,
                ctx.t,
                ctx.prev_flat_grad,
                flat_grad_buf,
            )
            key = (
                id(owner),
                state_token,
                ctx.history_size,
                ctx.x.dtype,
                ctx.x.device,
                0 if weights is None else weights.data_ptr(),
                *(t.data_ptr() for t in key_tensors),
            )
        cached = self._outer_graph_cache
        if (
            key is not None
            and cached is not None
            and cached[0] == key
            and cached[1]() is owner
            and (weights is None if cached[3] is None else cached[3]() is weights)
        ):
            return cached[2]
        graph = torch.cuda.CUDAGraph()
        with (
            capture_guard(),
            _capture_stream(ctx.x.device),
            _record(graph, capture_error_mode="thread_local"),
        ):
            evaluate()
        if key is not None:
            w_ref = None if weights is None else weakref.ref(weights)
            self._outer_graph_cache = (key, weakref.ref(owner), graph, w_ref)
        return graph

    def _cuda_step_vectors(self, ctx):
        poses, seg_size = self._n_segments, self._segment_size
        # Keep the public parameter and checkpoint vectors compact. Only the
        # native step sees padded rows. Its zero lanes contribute nothing to
        # curvature, slope, convergence or the search direction.
        vectors = (ctx.x, ctx.x_backup, ctx.x_ref, ctx.d, ctx.prev_flat_grad)
        if self._segments_are_dense:
            return vectors, tuple(v.view(poses, seg_size) for v in vectors)
        if not _matches(
            self._ragged_vectors, (5, poses, seg_size), ctx.x.dtype, ctx.x.device
        ):
            self._ragged_vectors = ctx.x.new_zeros((5, poses, seg_size))
            self._outer_graph_cache = None
        padded = self._ragged_vectors.unbind()
        # Backup and direction are overwritten before first use.
        self._pad(ctx.x, out=padded[0])
        self._pad(ctx.x_ref, out=padded[2])
        if ctx.state["n_iter"]:
            self._pad(ctx.prev_flat_grad, out=padded[4])
        return vectors, padded

    def _run_step_loop(self, ctx, closure, line_search_closure):
        # Only the initial evaluation needs a scalar return for Optimizer.step.
        if ctx.loss_vec is not None:
            ctx.orig_loss = ctx.orig_loss.sum()
        if ctx.max_iter <= 0:
            if ctx.fresh_history:
                # No first iteration will initialize these checkpoint vectors.
                ctx.d.zero_()
                ctx.x_backup.copy_(ctx.x.detach())
            return super()._run_step_loop(ctx, closure, line_search_closure)
        can_fast = (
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
        )
        if not can_fast:
            # Only stock objectives are read-only on the compact parameter during
            # an evaluation. Arbitrary closures retain their original flat layout.
            return super()._run_step_loop(ctx, closure, line_search_closure)
        return self._run_cuda_fast_loop(ctx, closure)

    def _run_cuda_fast_loop(self, ctx, closure):
        poses, seg_size, m_cap = self._n_segments, self._segment_size, ctx.history_size
        history, bufs = self._prepare_cuda_fast_step(ctx)
        ls_scalars, status, ls_bools, grad_acc_2d, flat_grad_buf = bufs[:5]
        hist_meta, params_dev, hist_meta_host, _ = bufs[5:]

        ragged = not self._segments_are_dense
        step_vecs = self._cuda_step_vectors(ctx)
        x_2d, x_backup_2d, x_ref_2d, d_2d, prev_g_2d = step_vecs[1]

        start_hist_count, n_iter, last_flags = int(ctx.history_count), 0, 0
        # Only internal minimizer objectives tolerate extra evaluations at the
        # final coordinates. Arbitrary closures can have observable side effects.
        graph_objective = bool(closure._graph_objective)
        interval = 16 if (graph_objective or closure._batched_poll) else 1
        will_graph = graph_objective and ctx.max_iter >= 16

        def step_grad(grad):
            if ragged:
                self._pad(grad, out=flat_grad_buf.view(poses, seg_size))
                return flat_grad_buf
            return flat_grad_buf.copy_(grad) if will_graph else grad

        flat_grad = step_grad(ctx.flat_grad)
        meta_tail = (hist_meta, params_dev)
        dir_tail = [
            ctx.old_dirs_mat,
            ctx.old_stps_mat,
            *history,
            ctx.t,
            ls_scalars,
            *_direction_flags(ctx),
            ls_bools,
            *meta_tail,
        ]
        search_tail = [
            ls_scalars,
            status,
            ls_bools,
            ctx.t,
            *_search_flags(ctx),
            *meta_tail,
        ]
        submitted, poll_at, graph = 0, min(interval, ctx.max_iter), None

        def evaluate(global_iter, m_bound):
            nonlocal flat_grad
            # An eager poll already told us that x contains the next trial. Skip
            # direction preparation and classification, just as the device gates do.
            retry = interval == 1 and last_flags & 1
            if retry:
                hist_meta[4].fill_(1)
            else:
                step_in = [x_2d, x_backup_2d, x_ref_2d, flat_grad, prev_g_2d, d_2d]
                _bridge.lbfgs_op(2, step_in + dir_tail, global_iter, m_bound)
            if ragged:
                self._unpad(x_2d, out=ctx.x)
            closure()
            flat_grad = step_grad(ctx.param.grad.data.view(-1))
            point = [x_2d, x_backup_2d, d_2d, flat_grad]
            shared = [grad_acc_2d, self._last_loss_vec, *search_tail]
            if not retry:
                _bridge.lbfgs_op(3, point + shared, 0, 0)
            _bridge.lbfgs_op(4, [*point, prev_g_2d, *shared], 0, 0)

        while n_iter < ctx.max_iter:
            submitted += 1
            # The first evaluation initializes the ring. Later replays use
            # its full capacity as a launch bound and read its size on device.
            if submitted == 2 and will_graph:
                graph = self._capture_outer_graph(
                    ctx, closure, history[0], flat_grad_buf, lambda: evaluate(2, m_cap)
                )
            if graph is None:
                evaluate(
                    int(ctx.state["n_iter"]) + submitted,
                    min(m_cap, start_hist_count + submitted),
                )
            else:
                graph.replay()
            # Each evaluation completes at most one iteration. Bound the
            # remaining submissions so a retry cannot overshoot max_iter.
            if submitted < poll_at:
                continue
            hist_meta_host.copy_(hist_meta)
            last_flags, n_iter = int(hist_meta_host[3]), int(hist_meta_host[5])
            poll_at += min(interval, ctx.max_iter - n_iter)
            if last_flags & 2:
                report_inaccurate_gradient(
                    ls_bools[2],
                    *(ls_scalars[i] for i in (2, 5, 7, 0)),
                    _TorchArmijoExecution,
                )
                hist_meta[3].fill_(last_flags & ~2)
            if last_flags & 4:
                break

        return self._commit_cuda_fast_state(
            ctx, step_vecs, flat_grad, bufs, (n_iter, submitted, last_flags), will_graph
        )

    def _commit_cuda_fast_state(
        self, ctx, step_vecs, flat_grad, bufs, counts, will_graph
    ):
        n_iter, submitted, last_flags = counts
        ls_scalars, hist_meta_host = bufs[0], bufs[7]
        ragged = not self._segments_are_dense
        ctx.state["n_iter"] += n_iter
        if submitted:
            ctx.state["func_evals"] += int(hist_meta_host[6])
        if n_iter > 0:
            ctx.history_count = int(hist_meta_host[0])
            ctx.history_start = int(hist_meta_host[1])
            ctx.any_needs_reset, ctx.any_was_reset, ctx.any_inactive = (
                bool(last_flags & b) for b in (8, 16, 32)
            )
            ctx.prev_loss_vec = ls_scalars[7].clone()
            if ragged:
                for compact, matrix in zip(*step_vecs):
                    self._unpad(matrix, out=compact)
                ctx.param.grad = self._unpad(flat_grad).view_as(ctx.param)
            elif will_graph:
                ctx.param.grad = flat_grad.view_as(ctx.param).clone()
            if will_graph or ragged:
                self._last_loss_vec = None
        ctx.state.update((name, getattr(ctx, name)) for name in self._step_fields)
        return ctx.orig_loss

    def _reset_history(self, ctx):
        reset = ctx.needs_reset
        ctx.old_dirs_mat.masked_fill_(reset[None, :, None], 0.0)
        ctx.old_stps_mat.masked_fill_(reset[None, :, None], 0.0)
        if self._sy_cache is not None and self._sy_cache[3]:
            Y, S, SY, _ = self._sy_cache
            cache_reset = reset.to(Y.device)[:, None, None]
            for matrix in (Y, S, SY):
                matrix.masked_fill_(cache_reset, 0.0)
