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


def _armijo_linesearch_segmented(
    func,
    derphi0,
    old_fval,
    alpha0,
    searching,
    factor=0.5,
    sigma_decrease=0.1,
    sigma_increase=0.8,
    minstep=1e-6,
):
    return armijo_linesearch_segmented(
        func,
        derphi0,
        old_fval,
        alpha0,
        searching,
        factor,
        sigma_decrease,
        sigma_increase,
        minstep,
        execution=_TorchArmijoExecution,
        combine_checks=searching.is_cuda,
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
        ids = segment_ids.reshape(-1).to(dtype=torch.int64, device=param.device)
        if ids.numel() != param.numel():
            raise AssertionError("segment_ids needs one entry per parameter element")
        self._segment_ids = ids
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
        self._sy_cache = None
        self._lbfgs_q_buf = None
        self._lbfgs_small_buf = None
        self._step_gpu_buf = None
        self._sum_scratch = None
        self._double_history_scratch = None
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
            self._sum_scratch = torch.zeros(
                self._n_segments * self._segment_size,
                dtype=values.dtype,
                device=values.device,
            )
        return self._pad(values, out=self._sum_scratch).sum(-1)

    def _double_history(self, hist):
        if hist.dtype == torch.float64:
            return None
        dev = torch.device("cpu") if hist.device.type == "mps" else hist.device
        scratch = self._double_history_scratch
        if (
            scratch is None
            or scratch[0].shape != hist.shape
            or scratch[0].device != dev
        ):
            scratch = tuple(
                torch.empty(hist.shape, dtype=torch.float64, device=dev)
                for _ in range(2)
            )
            self._double_history_scratch = scratch
        return scratch

    def _seg_amax(self, values):
        if self._segments_are_dense:
            return values.view(self._n_segments, self._segment_size).amax(-1)
        out = torch.zeros(self._n_segments, dtype=values.dtype, device=values.device)
        return out.scatter_reduce_(
            0, self._segment_ids, values, "amax", include_self=False
        )

    def _pad(self, values, out=None):
        if self._segments_are_dense:
            padded = values.view(self._n_segments, self._segment_size)
            if out is not None:
                out.copy_(padded)
                return (
                    out
                    if out.shape == (self._n_segments, self._segment_size)
                    else out.view(self._n_segments, self._segment_size)
                )
            return padded
        if out is None:
            out = torch.zeros(
                self._n_segments * self._segment_size,
                dtype=values.dtype,
                device=values.device,
            )
            out[self._pad_index] = values
            return out.view(self._n_segments, self._segment_size)
        flat = out.view(-1)
        flat.zero_()
        flat[self._pad_index] = values
        return (
            out
            if out.shape == (self._n_segments, self._segment_size)
            else out.view(self._n_segments, self._segment_size)
        )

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
            if (
                self._segment_ids is not None
                and torch.is_tensor(loss)
                and loss.numel() == self._n_segments
            ):
                self._last_loss_vec = loss.detach().reshape(self._n_segments)
                return loss
            self._last_loss_vec = None
            return loss

        wrapped._graph_objective = getattr(closure, "_graph_objective", False)
        wrapped._graph_owner = getattr(closure, "_graph_owner", None)
        wrapped._graph_weights = getattr(closure, "_graph_weights", None)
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
    _line_search = staticmethod(_armijo_linesearch_segmented)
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

    def _segment_line_search(self, ctx, linefn_vec):
        # On CUDA with <= 64 segments, run the tiny Armijo state machine on CPU
        # so each eval incurs at most 1 tiny D2H sync and 0 Armijo GPU launches.
        if (
            ctx.x.device.type in ("cuda", "mps")
            and self._n_segments <= 64
            and not self.value_only_line_search
            and not torch.is_grad_enabled()
        ):
            searching, start_t = self._search_prep(ctx)
            gtd_c, phi0_c, start_c, mask_c = torch.stack(
                (ctx.gtd_seg, ctx.prev_loss_vec, start_t, searching)
            ).cpu()
            searching_c = mask_c.bool()

            def linefn_cpu(alpha_c):
                return linefn_vec(alpha_c).cpu()

            accepted_c, _, ls_evals, status_c, trial_is_accepted = (
                armijo_linesearch_segmented(
                    linefn_cpu,
                    gtd_c,
                    phi0_c,
                    start_c,
                    searching_c,
                    factor=0.5,
                    sigma_decrease=0.1,
                    sigma_increase=0.8,
                    minstep=self._minstep,
                    execution=_TorchArmijoExecution,
                    combine_checks=False,
                )
            )
            ctx.ls_evals = ls_evals
            if not trial_is_accepted:
                self._update_trial(ctx, accepted_c)
                ctx.closure()
            ctx.loss_vec = self._last_loss_vec
            ctx.loss = self._total_loss(ctx.loss_vec) if self.verbose else None
            t_c, failed_c = _armijo_finalize(
                status_c, gtd_c, accepted_c, start_c, searching_c, self._minstep
            )
            ctx.t.copy_(t_c, non_blocking=True)
            any_failed = bool(failed_c.any())
            if any_failed:
                self._record_failures(ctx, failed_c.to(ctx.x.device))
            ctx.any_needs_reset = any_failed
            return
        super()._segment_line_search(ctx, linefn_vec)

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
            Y = torch.zeros(
                (poses, cap, seg_size), dtype=torch.float64, device=cache_dev
            )
            S = torch.zeros(
                (poses, cap, seg_size), dtype=torch.float64, device=cache_dev
            )
            SY = torch.zeros((poses, cap, cap), dtype=torch.float64, device=cache_dev)
            valid = False
        else:
            Y, S, SY, valid = cache
        if not valid:
            m = ctx.history_count
            if m > 0:
                src_dirs = ctx.old_dirs_mat[:m].swapaxes(0, 1)
                src_stps = ctx.old_stps_mat[:m].swapaxes(0, 1)
                if src_dirs.device != Y.device:
                    src_dirs = src_dirs.cpu()
                    src_stps = src_stps.cpu()
                Y[:, :m].copy_(src_dirs)
                S[:, :m].copy_(src_stps)
                if poses == 1:
                    torch.mm(S[0, :m], Y[0, :m].T, out=SY[0, :m, :m])
                else:
                    torch.bmm(S[:, :m], Y[:, :m].swapaxes(-2, -1), out=SY[:, :m, :m])
            else:
                Y.zero_()
                S.zero_()
                SY.zero_()
            self._sy_cache = (Y, S, SY, True)
        return self._sy_cache

    def _write_history(self, ctx, idx, y, s, keep):
        if (
            self._segments_are_dense
            and ctx.x.device.type in ("cpu", "cuda")
            and not (torch.is_grad_enabled() and ctx.old_dirs_mat.requires_grad)
        ):
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            m = max(ctx.history_count, idx + 1)
            keep_arg = (
                keep.new_empty((0,), dtype=torch.bool)
                if self._n_segments == 1
                else keep
            )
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
                    keep_arg,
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
            src_d = ctx.old_dirs_mat[idx]
            src_s = ctx.old_stps_mat[idx]
            if src_d.device != Y.device:
                src_d = src_d.cpu()
                src_s = src_s.cpu()
            Y[:, idx].copy_(src_d)
            S[:, idx].copy_(src_s)
            if Y.shape[0] == 1:
                torch.mv(Y[0, :m], S[0, idx], out=SY[0, idx, :m])
                torch.mv(S[0, :m], Y[0, idx], out=SY[0, :m, idx])
            else:
                torch.bmm(
                    Y[:, :m], S[:, idx].unsqueeze(-1), out=SY[:, idx, :m].unsqueeze(-1)
                )
                torch.bmm(
                    S[:, :m], Y[:, idx].unsqueeze(-1), out=SY[:, :m, idx].unsqueeze(-1)
                )

    def _ensure_lbfgs_work_bufs(
        self,
        poses: int,
        seg_size: int,
        history_cap: int,
        dev,
        *,
        invalidate_graph=False,
    ):
        q_buf = self._lbfgs_q_buf
        if q_buf is None or q_buf.shape != (poses, seg_size) or q_buf.device != dev:
            q_buf = torch.empty((poses, seg_size), dtype=torch.float64, device=dev)
            self._lbfgs_q_buf = q_buf
            if invalidate_graph:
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
            if invalidate_graph:
                self._outer_graph_cache = None
        return q_buf, small_buf

    def _cuda_fast_capable(self, tensor: torch.Tensor, history_cap: int) -> bool:
        return (
            tensor.device.type == "cuda"
            and self._segments_are_dense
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
        if (
            not needs_grad
            and grad_pad.device.type in ("cpu", "cuda", "mps")
            and 1 <= m <= 256
        ):
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            seg_size = grad_pad.shape[1]
            op_dev = Y.device
            grad_in = grad_pad.cpu() if grad_pad.device != op_dev else grad_pad
            q_buf, small_buf = self._ensure_lbfgs_work_bufs(
                poses, seg_size, Y.shape[1], op_dev
            )
            dense_in_place = self._segments_are_dense and grad_pad.device == op_dev
            if dense_in_place:
                d_pad = ctx.d.view(poses, seg_size)
            elif grad_pad.device != op_dev:
                d_pad = torch.empty_like(grad_in)
            else:
                d_pad = ctx.state.get("d_pad")
                if (
                    d_pad is None
                    or d_pad.shape != grad_in.shape
                    or d_pad.dtype != grad_in.dtype
                    or d_pad.device != grad_in.device
                ):
                    d_pad = torch.empty_like(grad_in)
                    ctx.state["d_pad"] = d_pad
            _bridge.lbfgs_op(
                0,
                [grad_in, Y, S, SY, q_buf, small_buf, d_pad],
                int(m),
                int(ctx.history_start),
            )
            if dense_in_place:
                return ctx.d
            if grad_pad.device != op_dev:
                d_pad = d_pad.to(grad_pad.device)
            return ctx.d.copy_(self._unpad(d_pad))
        if not needs_grad:
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            grad_in = grad_pad.cpu() if grad_pad.device != Y.device else grad_pad
            d_pad = compact_lbfgs_direction(
                grad_in,
                (
                    old_dirs_view.cpu()
                    if old_dirs_view.device != Y.device
                    else old_dirs_view
                ),
                (
                    old_stps_view.cpu()
                    if old_stps_view.device != Y.device
                    else old_stps_view
                ),
                ctx.history_start,
                execution=_TorchCompactLBFGS,
                promoted_history=(Y[:, :m], S[:, :m]),
                pose_major=True,
                precomputed_sy=SY[:, :m, :m],
                single_segment=poses == 1 and grad_in.dtype == torch.float32,
                use_bmm=poses > 1,
            )
            if d_pad.device != grad_pad.device:
                d_pad = d_pad.to(grad_pad.device)
            return ctx.d.copy_(self._unpad(d_pad))
        return ctx.d.copy_(
            self._unpad(
                _lbfgs_two_loop(
                    grad_pad,
                    old_dirs_view,
                    old_stps_view,
                    ctx.history_start,
                    self._double_history(ctx.old_dirs_mat),
                )
            )
        )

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
            ls_scalars = torch.empty((8, poses), dtype=dtype, device=dev)
            status = torch.empty((poses,), dtype=torch.int64, device=dev)
            ls_bools = torch.empty((4, poses), dtype=torch.bool, device=dev)
            grad_accepted = torch.empty((poses * seg_size,), dtype=dtype, device=dev)
            flat_grad_buf = torch.empty((poses * seg_size,), dtype=dtype, device=dev)
            hist_meta = torch.empty((7,), dtype=torch.int32, device=dev)
            params_dev = torch.empty((10,), dtype=torch.float64, device=dev)
            hist_meta_host = torch.empty(
                (7,), dtype=torch.int32, device="cpu", pin_memory=True
            )
            params_host = torch.empty(
                (10,), dtype=torch.float64, device="cpu", pin_memory=True
            )
            bufs = (
                ls_scalars,
                status,
                ls_bools,
                grad_accepted,
                flat_grad_buf,
                hist_meta,
                params_dev,
                hist_meta_host,
                params_host,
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
            poses, seg_size, Y.shape[1], dev, invalidate_graph=True
        )

        if ctx.prev_flat_grad is None:
            ctx.prev_flat_grad = torch.empty_like(ctx.flat_grad)
        if ctx.t is None:
            ctx.t = torch.empty((poses,), dtype=ctx.x.dtype, device=dev)

        bufs = self._ensure_cuda_fast_bufs(ctx)
        (
            ls_scalars,
            _,
            _,
            _,
            _,
            hist_meta,
            params_dev,
            hist_meta_host,
            params_host,
        ) = bufs

        ls_scalars[4].copy_(ctx.loss_vec)
        hist_meta_host[0] = int(ctx.history_count)
        hist_meta_host[1] = int(ctx.history_start)
        hist_meta_host[2] = -1
        hist_meta_host[3:].zero_()
        hist_meta.copy_(hist_meta_host, non_blocking=True)

        nan = float("nan")
        params_host[0] = float(ctx.lr)
        params_host[1] = float(self._minstep)
        params_host[2] = 0.5
        params_host[3] = 0.1
        params_host[4] = 0.8
        params_host[5] = nan if ctx.gradtol is None else float(ctx.gradtol)
        params_host[6] = nan if ctx.atol is None else float(ctx.atol)
        params_host[7] = nan if ctx.rtol is None else float(ctx.rtol)
        params_host[8] = float(ctx.patience)
        params_host[9] = 1.0 if ctx.fixed_iterations else 0.0
        params_dev.copy_(params_host, non_blocking=True)
        return (Y, S, SY, q_buf, small_buf, *bufs)

    def _run_step_loop(self, ctx, closure, line_search_closure):
        # Only the initial evaluation needs a scalar return for Optimizer.step.
        if ctx.loss_vec is not None:
            ctx.orig_loss = ctx.orig_loss.sum()
        if not self._can_use_cuda_fast_path(ctx):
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

        x_2d = ctx.x.view(poses, seg_size)
        x_backup_2d = ctx.x_backup.view(poses, seg_size)
        x_ref_2d = ctx.x_ref.view(poses, seg_size)
        d_2d = ctx.d.view(poses, seg_size)
        prev_g_2d = ctx.prev_flat_grad.view(poses, seg_size)
        grad_acc_2d = grad_accepted.view(poses, seg_size)

        start_hist_count = int(ctx.history_count)
        n_iter = 0
        last_flags = 0

        # Only internal graph objectives tolerate extra evaluations at the
        # final coordinates. Arbitrary closures can have observable side effects.
        interval = 16 if closure._graph_objective else 1
        will_graph = interval > 1 and ctx.max_iter >= interval
        if will_graph:
            flat_grad_buf.copy_(ctx.flat_grad)
            flat_grad = flat_grad_buf
        else:
            flat_grad = ctx.flat_grad

        owner = getattr(closure, "_graph_owner", None)
        weights = getattr(closure, "_graph_weights", None)
        cache_key = (
            None
            if not will_graph or owner is None
            else (
                id(owner),
                ctx.x.data_ptr(),
                0 if weights is None else weights.data_ptr(),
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
            closure()
            new_grad = ctx.param.grad.data.view(-1)
            if will_graph:
                # Feed the accepted gradient back into persistent scratch for replay.
                flat_grad.copy_(new_grad)
            else:
                flat_grad = new_grad
            _bridge.lbfgs_op(
                3,
                [
                    x_2d,
                    x_backup_2d,
                    d_2d,
                    flat_grad,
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
                ],
                0,
                0,
            )
            _bridge.lbfgs_op(
                4,
                [
                    x_2d,
                    x_backup_2d,
                    d_2d,
                    flat_grad,
                    prev_g_2d,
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
                ],
                0,
                0,
            )

        graph = None
        while n_iter < ctx.max_iter:
            submitted += 1
            global_iter = int(ctx.state["n_iter"]) + submitted
            # The first evaluation initializes the ring. Later replays use
            # its full capacity as a launch bound and read its size on device.
            if submitted == 2 and will_graph:
                cached = self._outer_graph_cache
                if (
                    cache_key is not None
                    and cached is not None
                    and cached[0] == cache_key
                    and cached[1]() is owner
                ):
                    graph = cached[2]
                else:
                    stream = torch.cuda.Stream(device=dev)
                    stream.wait_stream(torch.cuda.current_stream(dev))
                    graph = torch.cuda.CUDAGraph()
                    with capture_guard(), torch.cuda.stream(stream):
                        graph.capture_begin(capture_error_mode="thread_local")
                        try:
                            evaluate(2, m_cap)
                        finally:
                            graph.capture_end()
                    torch.cuda.current_stream(dev).wait_stream(stream)
                    if cache_key is not None:
                        self._outer_graph_cache = (
                            cache_key,
                            weakref.ref(owner),
                            graph,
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
            ctx.loss_vec = ls_scalars[4].clone()
            ctx.flat_grad = flat_grad
            if will_graph:
                ctx.param.grad = flat_grad.view_as(ctx.param).clone()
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
