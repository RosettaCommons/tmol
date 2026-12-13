"""PyTorch segmented L-BFGS optimizer with compiled Armijo line search."""

from typing import Any

import torch
from torch.optim import Optimizer

from tmol._load_ext import _load_bridge
from tmol_core.optimization.armijo import armijo_linesearch_segmented
from tmol_core.optimization.lbfgs import compact_lbfgs_direction
from tmol_core.optimization.segmented import SegmentedLBFGSPolicy
from tmol_core.optimization.setup import (
    LBFGS_DEFAULTS,
    migrate_settings,
    validate_settings,
)

_bridge = _load_bridge()


def _armijo_start(searching, alpha0):
    return _bridge.armijo(0, [searching, alpha0], 0.0, 0.0)[0]


def _armijo_classify(searching, alpha, phi, phi0, derphi0, sigma_inc, sigma_dec):
    return tuple(
        _bridge.armijo(1, [searching, alpha, phi, phi0, derphi0], sigma_inc, sigma_dec)
    )


def _armijo_trial(status, alpha, accepted, factor):
    return _bridge.armijo(2, [status, alpha, accepted], factor, 0.0)[0]


def _armijo_update(
    status, trial, accepted, phi_acc, phi, phi_trial, phi0, derphi0, sigma_dec, minstep
):
    return tuple(
        _bridge.armijo(
            3,
            [status, trial, accepted, phi_acc, phi, phi_trial, phi0, derphi0],
            sigma_dec,
            minstep,
        )
    )


def _armijo_finalize(status, derphi0, accepted, start, searching, minstep):
    return tuple(
        _bridge.armijo(4, [status, derphi0, accepted, start, searching], minstep, 0.0)
    )


def _lbfgs_two_loop(grad, dirs, stps):
    """Compact L-BFGS search direction ``-H_k @ grad`` (Byrd-Nocedal-Schnabel 1994)."""
    return _lbfgs_two_loop_impl(grad, dirs, stps)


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


def _lbfgs_two_loop_impl(grad, dirs, stps, history_start=0, double_scratch=None):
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
        validate_settings(self.param_groups[0], value_only_line_search)
        if len(self.param_groups) != 1:
            raise ValueError(
                "LBFGS doesn't support per-parameter options (parameter groups)"
            )
        self._params = self.param_groups[0]["params"]
        self._minstep = minstep
        self.verbose = verbose
        self.value_only_line_search = value_only_line_search
        self._last_loss_vec = None
        self._sum_scratch = None
        self._double_history_scratch = None
        self._sy_cache = None
        if segment_ids is None:
            segment_ids = torch.zeros(
                self._params[0].numel(),
                dtype=torch.int64,
                device=self._params[0].device,
            )
        self._init_segments(segment_ids, n_segments)

    def __setstate__(self, state):
        super().__setstate__(state)
        group = self.param_groups[0]
        migrate_settings(group, float(torch.finfo(group["params"][0].dtype).eps ** 0.5))

    def reset(self) -> None:
        """Reset trajectory state while retaining shape-compatible scratch."""
        param = self._params[0]
        param.grad = None
        state = self.state.get(param)
        if not state:
            return
        state["func_evals"] = state["n_iter"] = 0
        state["history_start"] = state["history_count"] = 0
        for name in ("t", "prev_flat_grad", "prev_loss_vec"):
            state.pop(name, None)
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

    def _init_segments(self, segment_ids, n_segments=None):
        assert len(self._params) == 1, "segment_ids requires a single tensor"
        super()._init_segments(segment_ids, n_segments)

    _parameter_size = staticmethod(torch.Tensor.numel)
    _segment_vector = staticmethod(lambda ids: ids.reshape(-1).to(torch.int64))
    _all_true = staticmethod(lambda v: bool(v.all()))
    _max_index = staticmethod(lambda v: int(v.max().item()))
    _segment_counts = staticmethod(
        lambda ids, n_seg: torch.bincount(ids, minlength=n_seg)
    )
    _dense_segment_order = staticmethod(
        lambda ids, n_seg, size: torch.equal(
            ids, torch.arange(n_seg, device=ids.device).repeat_interleave(size)
        )
    )

    @staticmethod
    def _segment_ranks(segment_ids, counts):
        order = torch.argsort(segment_ids, stable=True)
        offsets = torch.cumsum(counts, 0) - counts
        rank = torch.empty_like(order)
        rank[order] = (
            torch.arange(segment_ids.numel(), device=order.device)
            - offsets[segment_ids[order]]
        )
        return rank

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
        scratch = self._double_history_scratch
        if (
            scratch is None
            or scratch[0].shape != hist.shape
            or scratch[0].device != hist.device
        ):
            scratch = tuple(
                torch.empty(hist.shape, dtype=torch.float64, device=hist.device)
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
                return out.view(self._n_segments, self._segment_size)
            return padded
        if out is None:
            out = torch.zeros(
                self._n_segments * self._segment_size,
                dtype=values.dtype,
                device=values.device,
            )
        else:
            out = out.view(-1)
            out.zero_()
        out[self._pad_index] = values
        return out.view(self._n_segments, self._segment_size)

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
                return loss.sum()
            self._last_loss_vec = None
            return loss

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
    _sign = staticmethod(torch.sign)
    _zeros_like = staticmethod(torch.zeros_like)
    _any_true = staticmethod(_any_true)
    _line_search = staticmethod(_armijo_linesearch_segmented)
    _finalize_search = staticmethod(_armijo_finalize)
    _steepest_direction = staticmethod(lambda d, g: d.copy_(g).neg_())
    _count_true = staticmethod(lambda m: int(m.sum().item()))
    _total_loss = staticmethod(lambda loss: float(loss.detach().sum()))
    _cap_step = staticmethod(lambda step, maximum: step.clamp(max=maximum))
    _freeze_direction = staticmethod(lambda d, active: d.mul_(active.to(d.dtype)))
    _current_gradient = staticmethod(lambda ctx: ctx.param.grad.data.view(-1))

    def _initial_step(self, x, value):
        return torch.full((self._n_segments,), value, dtype=x.dtype, device=x.device)

    def _update_trial(self, ctx, step):
        torch.addcmul(ctx.x_backup, ctx.d, self._per_element(step), out=ctx.x)

    def _ensure_sy_cache(self, ctx):
        cap, poses, seg_size = ctx.old_dirs_mat.shape
        device = ctx.old_dirs_mat.device
        cache = self._sy_cache
        if (
            cache is None
            or cache[0].shape != (poses, cap, seg_size)
            or cache[0].device != device
        ):
            Y = torch.zeros((poses, cap, seg_size), dtype=torch.float64, device=device)
            S = torch.zeros((poses, cap, seg_size), dtype=torch.float64, device=device)
            SY = torch.zeros((poses, cap, cap), dtype=torch.float64, device=device)
            valid = False
        else:
            Y, S, SY, valid = cache
        if not valid:
            m = ctx.history_count
            if m > 0:
                Y[:, :m].copy_(ctx.old_dirs_mat[:m].swapaxes(0, 1))
                S[:, :m].copy_(ctx.old_stps_mat[:m].swapaxes(0, 1))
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
            Y[:, idx].copy_(ctx.old_dirs_mat[idx])
            S[:, idx].copy_(ctx.old_stps_mat[idx])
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

    def _history_direction(self, ctx, old_dirs_view, old_stps_view):
        grad_pad = self._pad(
            ctx.flat_grad,
            out=None if self._segments_are_dense else ctx.state["grad_pad"],
        )
        m, poses = old_dirs_view.shape[0], grad_pad.shape[0]
        if not (
            torch.is_grad_enabled()
            and (
                grad_pad.requires_grad
                or old_dirs_view.requires_grad
                or old_stps_view.requires_grad
            )
        ):
            Y, S, SY, _ = self._ensure_sy_cache(ctx)
            return ctx.d.copy_(
                self._unpad(
                    compact_lbfgs_direction(
                        grad_pad,
                        old_dirs_view,
                        old_stps_view,
                        ctx.history_start,
                        execution=_TorchCompactLBFGS,
                        promoted_history=(Y[:, :m], S[:, :m]),
                        pose_major=True,
                        precomputed_sy=SY[:, :m, :m],
                        single_segment=poses == 1 and grad_pad.dtype == torch.float32,
                        use_bmm=poses > 1,
                    )
                )
            )
        return ctx.d.copy_(
            self._unpad(
                _lbfgs_two_loop_impl(
                    grad_pad,
                    old_dirs_view,
                    old_stps_view,
                    ctx.history_start,
                    self._double_history(ctx.old_dirs_mat),
                )
            )
        )

    def _reset_history(self, ctx):
        reset = ctx.needs_reset.nonzero(as_tuple=False).squeeze(-1)
        ctx.old_dirs_mat[:, reset, :] = 0.0
        ctx.old_stps_mat[:, reset, :] = 0.0
        if self._sy_cache is not None and self._sy_cache[3]:
            Y, S, SY, _ = self._sy_cache
            Y[reset] = S[reset] = SY[reset] = 0.0
