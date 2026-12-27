"""PyTorch segmented L-BFGS optimizer with compiled Armijo line search."""

from typing import Any
import weakref

import torch
from torch.optim import Optimizer

from tmol._load_ext import _load_bridge
from tmol.score.common._cuda_graph import capture_guard
from tmol_core.optimization.armijo import (
    armijo_linesearch_segmented,
    report_inaccurate_gradient,
)
from tmol_core.optimization.lbfgs import compact_lbfgs_direction
from tmol_core.optimization.segmented import SegmentedLBFGSPolicy
from tmol_core.optimization.setup import (
    LBFGS_DEFAULTS,
    migrate_settings,
    prepare_segments_host,
    validate_settings,
)

_bridge = _load_bridge()


def _armijo_call(op, tensors, s0, s1):
    dev = tensors[0].device
    if dev.type == "mps":
        return [
            t.to(dev) for t in _bridge.armijo(op, [t.cpu() for t in tensors], s0, s1)
        ]
    return _bridge.armijo(op, tensors, s0, s1)


def _armijo_start(searching, alpha0):
    return _armijo_call(0, [searching, alpha0], 0.0, 0.0)[0]


def _armijo_classify(searching, alpha, phi, phi0, derphi0, sigma_inc, sigma_dec):
    return tuple(
        _armijo_call(1, [searching, alpha, phi, phi0, derphi0], sigma_inc, sigma_dec)
    )


def _armijo_trial(status, alpha, accepted, factor):
    return _armijo_call(2, [status, alpha, accepted], factor, 0.0)[0]


def _armijo_update(
    status, trial, accepted, phi_acc, phi, phi_trial, phi0, derphi0, sigma_dec, minstep
):
    return tuple(
        _armijo_call(
            3,
            [status, trial, accepted, phi_acc, phi, phi_trial, phi0, derphi0],
            sigma_dec,
            minstep,
        )
    )


def _armijo_finalize(status, derphi0, accepted, start, searching, minstep):
    return tuple(
        _armijo_call(4, [status, derphi0, accepted, start, searching], minstep, 0.0)
    )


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
            and not (
                torch.is_grad_enabled()
                and (grad.requires_grad or dirs.requires_grad or stps.requires_grad)
            )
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
        params = param_group["params"]
        if isinstance(params, torch.Tensor):
            params = [params]
        elif isinstance(params, set):
            raise TypeError("optimizer parameters must use an ordered collection")
        else:
            params = list(params)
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

        group = dict(param_group, params=[param])
        if param_name is not None:
            group["param_names"] = [param_name]
        for name, default in self.defaults.items():
            group.setdefault(name, default)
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
        defaults = dict(
            lr=lr,
            max_iter=max_iter,
            atol=atol,
            patience=patience,
            rtol=rtol,
            gradtol=gradtol,
            history_size=history_size,
            fixed_iterations=fixed_iterations,
        )
        super().__init__(params, defaults)
        validate_settings(self.param_groups[0], value_only_line_search, minstep=minstep)
        if len(self.param_groups) != 1:
            raise ValueError(
                "LBFGS doesn't support per-parameter options (parameter groups)"
            )
        self._params = self.param_groups[0]["params"]
        self._minstep = float(minstep)
        self.verbose = verbose
        self.value_only_line_search = value_only_line_search
        self.release()
        self._init_segments(segment_ids, n_segments)

    def _init_segments(self, segment_ids, n_segments) -> None:
        param = self._params[0]
        if segment_ids is None:
            segment_ids = torch.zeros(
                param.numel(), dtype=torch.int64, device=param.device
            )
            if n_segments is None and param.numel():
                self._segment_ids = segment_ids
                self._n_segments, self._segment_size = 1, param.numel()
                self._segments_are_dense, self._pad_index = True, None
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
        state = super().__getstate__()
        state.update(
            _minstep=self._minstep,
            verbose=self.verbose,
            value_only_line_search=self.value_only_line_search,
            _segment_ids=self._segment_ids,
            _n_segments=self._n_segments,
            _segment_size=self._segment_size,
            _segments_are_dense=self._segments_are_dense,
            _pad_index=self._pad_index,
        )
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        group = self.param_groups[0]
        self._params = group["params"]
        self.__dict__.setdefault("_minstep", LBFGS_DEFAULTS["minstep"])
        self.__dict__.setdefault("verbose", LBFGS_DEFAULTS["verbose"])
        self.__dict__.setdefault(
            "value_only_line_search", LBFGS_DEFAULTS["value_only_line_search"]
        )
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
                    hist.ndim != 3
                    or hist.shape[1] != 1
                    or hist.shape[2] != param.numel()
                )
                bad_seg = "grad_pad" in pstate or any(
                    isinstance(pstate.get(k), torch.Tensor) and pstate[k].numel() > 1
                    for k in (
                        "converged",
                        "stalled",
                        "needs_reset",
                        "was_reset",
                        "small_steps",
                        "prev_loss_vec",
                        "t",
                    )
                )
                if bad_hist or bad_seg:
                    raise ValueError(
                        "Cannot unpickle a legacy multi-segment or ragged "
                        "LBFGS_Armijo state without segment metadata; construct "
                        "LBFGS_Armijo with segment_ids and use load_state_dict() "
                        "instead."
                    )
            self._init_segments(None, None)
        migrate_settings(group, float(torch.finfo(group["params"][0].dtype).eps ** 0.5))

    def release(self) -> None:
        """Release cached CUDA graphs and temporary scratch buffers."""
        self._outer_graph_cache = None
        self._cuda_fast_bufs = None
        self._ragged_vectors = None
        self._sy_cache = None
        self._sy_scratch = None
        self._lbfgs_q_buf = None
        self._lbfgs_small_buf = None
        self._step_gpu_buf = None
        self._sum_scratch = None
        self._last_loss_vec = None

    def reset(self) -> None:
        """Reset trajectory state while retaining shape-compatible scratch."""
        param = self._params[0]
        param.grad = None
        state = self.state.get(param)
        if not state:
            return
        state["func_evals"] = state["n_iter"] = 0
        state["history_start"] = state["history_count"] = 0
        state.pop("prev_loss_vec", None)
        if state.get("x_ref") is not None:
            state["x_ref"].copy_(param.data.view(-1))
        for name in ("converged", "stalled", "needs_reset", "was_reset", "small_steps"):
            if state.get(name) is not None:
                state[name].zero_()
        state["any_needs_reset"] = state["any_was_reset"] = state["any_inactive"] = (
            False
        )
        self._last_loss_vec = None
        if self._sy_cache is not None:
            self._sy_cache = (*self._sy_cache[:3], False)

    def _seg_sum(self, values):
        if self._segments_are_dense:
            return values.view(self._n_segments, self._segment_size).sum(-1)
        if self._sum_scratch is None or self._sum_scratch.dtype != values.dtype:
            self._sum_scratch = torch.empty(
                (self._n_segments, self._segment_size),
                dtype=values.dtype,
                device=values.device,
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
        if out is None:
            out = values.new_empty(shape)
        out.zero_().view(-1)[self._pad_index] = values
        return out

    def _unpad(self, padded):
        return (
            padded.reshape(-1)
            if self._segments_are_dense
            else padded.reshape(-1)[self._pad_index]
        )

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

        wrapped._graph_objective = getattr(closure, "_graph_objective", False)
        wrapped._batched_poll = getattr(closure, "_batched_poll", False)
        wrapped._graph_owner = getattr(closure, "_graph_owner", None)
        wrapped._graph_weights = getattr(closure, "_graph_weights", None)
        wrapped._graph_state_token = getattr(closure, "_graph_state_token", None)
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
            if (
                self._step_gpu_buf is None
                or self._step_gpu_buf.shape != step.shape
                or self._step_gpu_buf.dtype != ctx.x.dtype
                or self._step_gpu_buf.device != ctx.x.device
            ):
                self._step_gpu_buf = torch.empty(
                    step.shape, dtype=ctx.x.dtype, device=ctx.x.device
                )
            self._step_gpu_buf.copy_(step, non_blocking=True)
            step = self._step_gpu_buf
        if self._segments_are_dense:
            shape = (self._n_segments, self._segment_size)
            step_2d = step.view(-1, 1)
            x_backup_2d = ctx.x_backup.view(shape)
            x_2d = ctx.x.view(shape)
            torch.addcmul(x_backup_2d, ctx.d.view(shape), step_2d, out=x_2d)
            torch.where(step_2d == 0, x_backup_2d, x_2d, out=x_2d)
        else:
            step_elem = self._per_element(step)
            torch.addcmul(ctx.x_backup, ctx.d, step_elem, out=ctx.x)
            torch.where(step_elem == 0, ctx.x_backup, ctx.x, out=ctx.x)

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
        slope_h, baseline_h, start_h, mask_h = torch.stack(
            (slope, baseline, start, searching)
        ).cpu()
        accepted, phi, evals, at_accepted, next_step, failed = search(
            lambda step: func(step).cpu(), slope_h, baseline_h, start_h, mask_h.bool()
        )
        return (
            accepted,
            phi,
            evals,
            at_accepted,
            next_step.to(slope.device, non_blocking=True),
            failed,
        )

    def _record_failures(self, ctx, failed):
        super()._record_failures(ctx, failed.to(ctx.x.device))

    @staticmethod
    def _can_use_native_sy(
        device: torch.device, dtype: torch.dtype, poses: int
    ) -> bool:
        return (
            device.type in ("cpu", "cuda")
            and dtype in (torch.float32, torch.float64)
            and (device.type == "cpu" or poses <= 65535)
        )

    @staticmethod
    def _update_sy_slot_native(
        Y: torch.Tensor,
        S: torch.Tensor,
        SY: torch.Tensor,
        y_slot: torch.Tensor,
        s_slot: torch.Tensor,
        idx: int,
        m: int,
        scratch: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ],
    ) -> None:
        out_dirs, out_stps, out_xref, in_x, empty_keep = scratch
        _bridge.lbfgs_op(
            1,
            [
                out_dirs,
                out_stps,
                Y,
                S,
                SY,
                out_xref,
                y_slot,
                s_slot,
                in_x,
                empty_keep,
            ],
            int(idx),
            int(m),
        )

    def _ensure_sy_scratch(
        self, poses: int, seg_size: int, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scratch = self._sy_scratch
        if (
            scratch is None
            or scratch[0].shape != (poses, seg_size)
            or scratch[0].dtype != dtype
            or scratch[0].device != device
        ):
            scratch = (
                torch.empty((poses, seg_size), dtype=dtype, device=device),
                torch.empty((poses, seg_size), dtype=dtype, device=device),
                torch.empty((poses, seg_size), dtype=dtype, device=device),
                torch.zeros((poses, seg_size), dtype=dtype, device=device),
                torch.empty((0,), dtype=torch.bool, device=device),
            )
            self._sy_scratch = scratch
        return scratch

    def _ensure_sy_cache(self, ctx):
        cap, poses, seg_size = ctx.old_dirs_mat.shape
        device = ctx.old_dirs_mat.device
        cache_dev = torch.device("cpu") if device.type == "mps" else device
        cache = self._sy_cache
        if (
            cache is None
            or cache[0].shape != (poses, cap, seg_size)
            or cache[0].device != cache_dev
        ):
            Y = torch.empty(
                (poses, cap, seg_size), dtype=torch.float64, device=cache_dev
            )
            S = torch.empty_like(Y)
            SY = torch.empty((poses, cap, cap), dtype=torch.float64, device=cache_dev)
            valid = False
        else:
            Y, S, SY, valid = cache
        if not valid:
            m = ctx.history_count
            if m > 0:
                hist_dtype = ctx.old_dirs_mat.dtype
                if self._can_use_native_sy(cache_dev, hist_dtype, poses):
                    # Rebuild slot-by-slot through the native kernel so SY uses
                    # the exact same FP64 reduction order as incremental updates.
                    scratch = self._ensure_sy_scratch(
                        poses, seg_size, hist_dtype, cache_dev
                    )
                    for j in range(m):
                        self._update_sy_slot_native(
                            Y,
                            S,
                            SY,
                            ctx.old_dirs_mat[j].to(cache_dev),
                            ctx.old_stps_mat[j].to(cache_dev),
                            j,
                            j + 1,
                            scratch,
                        )
                else:
                    src_dirs = ctx.old_dirs_mat[:m].swapaxes(0, 1)
                    src_stps = ctx.old_stps_mat[:m].swapaxes(0, 1)
                    Y[:, :m].copy_(src_dirs)
                    S[:, :m].copy_(src_stps)
                    for j in range(m):
                        torch.bmm(
                            Y[:, : j + 1],
                            S[:, j, :, None],
                            out=SY[:, j, : j + 1, None],
                        )
                        torch.bmm(
                            S[:, : j + 1],
                            Y[:, j, :, None],
                            out=SY[:, : j + 1, j, None],
                        )
            self._sy_cache = (Y, S, SY, True)
        return self._sy_cache

    def _write_history(self, ctx, idx, y, s, keep):
        if (
            self._segments_are_dense
            and self._can_use_native_sy(ctx.x.device, ctx.x.dtype, self._n_segments)
            and not (torch.is_grad_enabled() and ctx.old_dirs_mat.requires_grad)
        ):
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            m = max(ctx.history_count, idx + 1)
            _bridge.lbfgs_op(
                1,
                [
                    ctx.old_dirs_mat[idx],
                    ctx.old_stps_mat[idx],
                    Y,
                    S,
                    SY,
                    ctx.x_ref,
                    y,
                    s,
                    ctx.x,
                    keep,
                ],
                int(idx),
                int(m),
            )
            return
        if self._n_segments == 1:
            ctx.old_dirs_mat[idx, 0].copy_(y)
            ctx.old_stps_mat[idx, 0].copy_(s)
            ctx.x_ref.copy_(ctx.x)
        else:
            keep_elem = self._per_element(keep)
            zero = torch.zeros((), dtype=y.dtype, device=y.device)
            if self._segments_are_dense:
                torch.where(keep_elem, y, zero, out=ctx.old_dirs_mat[idx].view(-1))
                torch.where(keep_elem, s, zero, out=ctx.old_stps_mat[idx].view(-1))
            else:
                self._pad(torch.where(keep_elem, y, zero), out=ctx.old_dirs_mat[idx])
                self._pad(torch.where(keep_elem, s, zero), out=ctx.old_stps_mat[idx])
            ctx.x_ref = torch.where(keep_elem, ctx.x, ctx.x_ref)
        if not (torch.is_grad_enabled() and ctx.old_dirs_mat.requires_grad):
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            m = max(ctx.history_count, idx + 1)
            hist_dtype = ctx.old_dirs_mat.dtype
            if self._can_use_native_sy(Y.device, hist_dtype, self._n_segments):
                scratch = self._ensure_sy_scratch(
                    self._n_segments, self._segment_size, hist_dtype, Y.device
                )
                self._update_sy_slot_native(
                    Y,
                    S,
                    SY,
                    ctx.old_dirs_mat[idx].to(Y.device),
                    ctx.old_stps_mat[idx].to(Y.device),
                    idx,
                    m,
                    scratch,
                )
            else:
                Y[:, idx].copy_(ctx.old_dirs_mat[idx])
                S[:, idx].copy_(ctx.old_stps_mat[idx])
                torch.bmm(Y[:, :m], S[:, idx, :, None], out=SY[:, idx, :m, None])
                torch.bmm(S[:, :m], Y[:, idx, :, None], out=SY[:, :m, idx, None])

    def _ensure_lbfgs_work_bufs(
        self,
        poses: int,
        seg_size: int,
        history_cap: int,
        dev,
    ):
        q_buf = self._lbfgs_q_buf
        if q_buf is None or q_buf.shape != (poses, seg_size) or q_buf.device != dev:
            q_buf = torch.empty((poses, seg_size), dtype=torch.float64, device=dev)
            self._lbfgs_q_buf = q_buf
            self._outer_graph_cache = None
        small_need = 4 * poses * history_cap
        small_buf = self._lbfgs_small_buf
        if (
            small_buf is None
            or small_buf.numel() < small_need
            or small_buf.device != dev
        ):
            small_buf = torch.empty((small_need,), dtype=torch.float64, device=dev)
            self._lbfgs_small_buf = small_buf
            self._outer_graph_cache = None
        return q_buf, small_buf

    def _cuda_fast_capable(self, tensor: torch.Tensor, history_cap: int) -> bool:
        return (
            tensor.device.type == "cuda"
            and not self.value_only_line_search
            and not self.verbose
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
        needs_grad = torch.is_grad_enabled() and (
            grad_pad.requires_grad
            or old_dirs_view.requires_grad
            or old_stps_view.requires_grad
        )
        if needs_grad:
            direction = _lbfgs_two_loop(
                grad_pad, old_dirs_view, old_stps_view, ctx.history_start
            )
        else:
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            grad = grad_pad.to(Y.device)  # MPS keeps FP64 history on the host.
            if grad.device.type in ("cpu", "cuda") and m <= 256:
                q, small = self._ensure_lbfgs_work_bufs(
                    poses, grad.shape[1], Y.shape[1], Y.device
                )
                in_place = self._segments_are_dense and grad.device == ctx.x.device
                if in_place:
                    direction = ctx.d.view_as(grad)
                elif grad.device != ctx.x.device:
                    direction = torch.empty_like(grad)
                else:
                    direction = ctx.state.get("d_pad")
                    if (
                        direction is None
                        or direction.shape != grad.shape
                        or direction.dtype != grad.dtype
                        or direction.device != grad.device
                    ):
                        direction = ctx.state["d_pad"] = torch.empty_like(grad)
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
        if not graph_objective or not segmented:
            return False
        group = self.param_groups[0]
        param = self._params[0]
        max_iter = group["max_iter"]
        if max_iter < 16:
            return False
        n_iter = self.state.get(param, {}).get("n_iter", 0)
        capacity = min(group["history_size"], max(1, n_iter + max_iter - 1))
        return self._cuda_fast_capable(param, capacity)

    def _can_use_cuda_fast_path(self, ctx) -> bool:
        return (
            self._cuda_fast_capable(ctx.x, ctx.history_size)
            and ctx.loss_vec is not None
            and ctx.loss_vec.device == ctx.x.device
            and ctx.flat_grad.is_contiguous()
            and not (
                torch.is_grad_enabled()
                and (
                    ctx.x.requires_grad
                    or ctx.flat_grad.requires_grad
                    or ctx.old_dirs_mat.requires_grad
                )
            )
        )

    def _ensure_cuda_fast_bufs(self, ctx):
        dev = ctx.x.device
        dtype = ctx.x.dtype
        poses = self._n_segments
        seg_size = self._segment_size
        bufs = self._cuda_fast_bufs
        if (
            bufs is None
            or bufs[0].device != dev
            or bufs[0].dtype != dtype
            or bufs[0].shape != (8, poses)
            or bufs[3].numel() != poses * seg_size
        ):

            def buffer(shape, dtype):
                return torch.empty(shape, device=dev, dtype=dtype)

            hist_meta = buffer(7, torch.int32)
            params = buffer(10, torch.float64)
            bufs = (
                buffer((8, poses), dtype),
                buffer(poses, torch.int64),
                buffer((4, poses), torch.bool),
                buffer(poses * seg_size, dtype),
                buffer(poses * seg_size, dtype),
                hist_meta,
                params,
                torch.empty_like(hist_meta, device="cpu", pin_memory=True),
                torch.empty_like(params, device="cpu", pin_memory=True),
            )
            self._cuda_fast_bufs = bufs
            self._outer_graph_cache = None
        return bufs

    def _prepare_cuda_fast_step(self, ctx):
        poses = self._n_segments
        seg_size = self._segment_size
        dev = ctx.x.device

        Y, S, SY, _ = self._ensure_sy_cache(ctx)
        q_buf, small_buf = self._ensure_lbfgs_work_bufs(
            poses, seg_size, Y.shape[1], dev
        )

        if ctx.prev_flat_grad is None:
            ctx.prev_flat_grad = torch.empty_like(ctx.flat_grad)
        if ctx.t is None:
            ctx.t = torch.empty((poses,), dtype=ctx.x.dtype, device=dev)

        bufs = self._ensure_cuda_fast_bufs(ctx)
        ls_scalars, *_, hist_meta, params_dev, hist_meta_host, params_host = bufs

        ls_scalars[4].copy_(ctx.loss_vec)
        hist_meta_host.numpy()[:] = (
            ctx.history_count,
            ctx.history_start,
            -1,
            0,
            0,
            0,
            0,
        )
        hist_meta.copy_(hist_meta_host, non_blocking=True)
        # Extract tensor-valued tolerances before writing host staging memory.
        params_host.numpy()[:] = (
            float(ctx.lr),
            self._minstep,
            0.5,
            0.1,
            0.8,
            *(
                float(v) if v is not None else float("nan")
                for v in (ctx.gradtol, ctx.atol, ctx.rtol)
            ),
            ctx.patience,
            bool(ctx.fixed_iterations),
        )
        params_dev.copy_(params_host, non_blocking=True)
        return (Y, S, SY, q_buf, small_buf, *bufs)

    def _capture_outer_graph(self, key, owner, weights, device, evaluate):
        cached = self._outer_graph_cache
        if (
            key is not None
            and cached is not None
            and cached[0] == key
            and cached[1]() is owner
            and (weights is None if cached[3] is None else cached[3]() is weights)
        ):
            return cached[2]
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        with capture_guard(), torch.cuda.device(device), torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                evaluate()
            finally:
                graph.capture_end()
        torch.cuda.current_stream(device).wait_stream(stream)
        if key is not None:
            self._outer_graph_cache = (
                key,
                weakref.ref(owner),
                graph,
                None if weights is None else weakref.ref(weights),
            )
        return graph

    def _cuda_step_vectors(self, ctx):
        poses, seg_size = self._n_segments, self._segment_size
        # Keep the public parameter and checkpoint vectors compact. Only the
        # native step sees padded rows. Its zero lanes contribute nothing to
        # curvature, slope, convergence or the search direction.
        vectors = (ctx.x, ctx.x_backup, ctx.x_ref, ctx.d, ctx.prev_flat_grad)
        if not self._segments_are_dense:
            if (
                self._ragged_vectors is None
                or self._ragged_vectors.dtype != ctx.x.dtype
                or self._ragged_vectors.device != ctx.x.device
            ):
                self._ragged_vectors = ctx.x.new_zeros((5, poses, seg_size))
                self._outer_graph_cache = None
            padded = self._ragged_vectors.unbind()
            # Backup and direction are overwritten before first use.
            self._pad(ctx.x, out=padded[0])
            self._pad(ctx.x_ref, out=padded[2])
            if ctx.state["n_iter"]:
                self._pad(ctx.prev_flat_grad, out=padded[4])
        else:
            padded = tuple(v.view(poses, seg_size) for v in vectors)
        return vectors, padded

    def _cuda_step_gradient(self, grad, buffer, graph):
        if not self._segments_are_dense:
            self._pad(grad, out=buffer.view(self._n_segments, self._segment_size))
            return buffer
        return buffer.copy_(grad) if graph else grad

    def _restore_cuda_vectors(self, ctx, vectors, padded, grad, graph):
        if not self._segments_are_dense:
            for compact, matrix in zip(vectors, padded):
                torch.index_select(matrix.view(-1), 0, self._pad_index, out=compact)
            ctx.param.grad = self._unpad(grad).view_as(ctx.param)
        elif graph:
            ctx.param.grad = grad.view_as(ctx.param).clone()
        if graph or not self._segments_are_dense:
            self._last_loss_vec = None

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
        if not self._can_use_cuda_fast_path(ctx) or (
            not self._segments_are_dense
            and not (closure._graph_objective or closure._batched_poll)
        ):
            # Only stock objectives are read-only on the compact parameter during
            # an evaluation. Arbitrary closures retain their original flat layout.
            return super()._run_step_loop(ctx, closure, line_search_closure)

        poses = self._n_segments
        seg_size = self._segment_size
        m_cap = ctx.history_size
        dev = ctx.x.device

        (
            Y,
            S,
            SY,
            q_buf,
            small_buf,
            ls_scalars,
            status,
            ls_bools,
            grad_accepted,
            flat_grad_buf,
            hist_meta,
            params_dev,
            hist_meta_host,
            _,
        ) = self._prepare_cuda_fast_step(ctx)

        ragged = not self._segments_are_dense
        vectors, padded = self._cuda_step_vectors(ctx)
        x_2d, x_backup_2d, x_ref_2d, d_2d, prev_g_2d = padded
        grad_acc_2d = grad_accepted.view(poses, seg_size)

        start_hist_count = int(ctx.history_count)
        n_iter = 0
        last_flags = 0

        # Only internal minimizer objectives tolerate extra evaluations at the
        # final coordinates. Arbitrary closures can have observable side effects.
        graph_objective = bool(closure._graph_objective)
        batched_poll = graph_objective or bool(getattr(closure, "_batched_poll", False))
        interval = 16 if batched_poll else 1
        will_graph = graph_objective and interval > 1 and ctx.max_iter >= interval
        flat_grad = self._cuda_step_gradient(ctx.flat_grad, flat_grad_buf, will_graph)

        owner = getattr(closure, "_graph_owner", None)
        weights = getattr(closure, "_graph_weights", None)
        state_token = getattr(closure, "_graph_state_token", None)
        cache_key = (
            None
            if not will_graph or owner is None
            else (
                id(owner),
                ctx.x.data_ptr(),
                0 if weights is None else weights.data_ptr(),
                state_token,
                m_cap,
                ctx.x.dtype,
                dev,
                ctx.old_dirs_mat.data_ptr(),
                Y.data_ptr(),
                ctx.t.data_ptr(),
                ctx.prev_flat_grad.data_ptr(),
                flat_grad_buf.data_ptr(),
            )
        )

        submitted = 0
        poll_at = min(interval, ctx.max_iter)

        def evaluate(global_iter, m_bound):
            nonlocal flat_grad
            # An eager poll already told us that x contains the next trial. Skip
            # direction preparation and classification, just as the device gates do.
            retry = interval == 1 and last_flags & 1
            if retry:
                hist_meta[4].fill_(1)
            else:
                _bridge.lbfgs_op(
                    2,
                    [
                        x_2d,
                        x_backup_2d,
                        x_ref_2d,
                        flat_grad,
                        prev_g_2d,
                        d_2d,
                        ctx.old_dirs_mat,
                        ctx.old_stps_mat,
                        Y,
                        S,
                        SY,
                        q_buf,
                        small_buf,
                        ctx.t,
                        ls_scalars,
                        ctx.converged,
                        ctx.stalled,
                        ctx.needs_reset,
                        ctx.was_reset,
                        ls_bools,
                        hist_meta,
                        params_dev,
                    ],
                    global_iter,
                    m_bound,
                )
            if ragged:
                torch.index_select(x_2d.view(-1), 0, self._pad_index, out=ctx.x)
            closure()
            new_grad = ctx.param.grad.data.view(-1)
            flat_grad = self._cuda_step_gradient(new_grad, flat_grad_buf, will_graph)
            shared = [
                grad_acc_2d,
                self._last_loss_vec,
                ls_scalars,
                status,
                ls_bools,
                ctx.t,
                ctx.converged,
                ctx.stalled,
                ctx.needs_reset,
                ctx.was_reset,
                ctx.small_steps,
                hist_meta,
                params_dev,
            ]
            point = [x_2d, x_backup_2d, d_2d, flat_grad]
            if not retry:
                _bridge.lbfgs_op(3, point + shared, 0, 0)
            _bridge.lbfgs_op(4, [*point, prev_g_2d, *shared], 0, 0)

        graph = None
        while n_iter < ctx.max_iter:
            submitted += 1
            global_iter = int(ctx.state["n_iter"]) + submitted
            # The first evaluation initializes the ring. Later replays use
            # its full capacity as a launch bound and read its size on device.
            if submitted == 2 and will_graph:
                graph = self._capture_outer_graph(
                    cache_key, owner, weights, dev, lambda: evaluate(2, m_cap)
                )
            if graph is None:
                evaluate(global_iter, min(m_cap, start_hist_count + submitted))
            else:
                graph.replay()
            # Each evaluation completes at most one iteration. Bound the
            # remaining submissions so a retry cannot overshoot max_iter.
            if submitted < poll_at:
                continue
            hist_meta_host.copy_(hist_meta)
            last_flags = int(hist_meta_host[3])
            n_iter = int(hist_meta_host[5])
            poll_at += min(interval, ctx.max_iter - n_iter)
            if last_flags & 2:
                report_inaccurate_gradient(
                    ls_bools[2],
                    ls_scalars[2],
                    ls_scalars[5],
                    ls_scalars[7],
                    ls_scalars[0],
                    _TorchArmijoExecution,
                )
                hist_meta[3].fill_(last_flags & ~2)
            if last_flags & 4:
                break

        ctx.state["n_iter"] += n_iter
        if submitted:
            ctx.state["func_evals"] += int(hist_meta_host[6])
        if n_iter > 0:
            ctx.history_count = int(hist_meta_host[0])
            ctx.history_start = int(hist_meta_host[1])
            ctx.any_needs_reset = bool(last_flags & 8)
            ctx.any_was_reset = bool(last_flags & 16)
            ctx.any_inactive = bool(last_flags & 32)
            ctx.prev_loss_vec = ls_scalars[7].clone()
            self._restore_cuda_vectors(ctx, vectors, padded, flat_grad, will_graph)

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
