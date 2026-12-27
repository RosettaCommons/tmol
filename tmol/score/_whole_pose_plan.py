"""Single-dispatch native WholePosePlan for fused Torch CPU/CUDA scoring."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
import math

import torch

from tmol.score.common._cuda_graph import capture_guard, in_capture_guard
from tmol.score.common._scoring_module import (
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
    _float64_parameters,
    _has_forward_ad_or_functorch,
    _is_functorch_wrapped_tensor,
    _reusable_setup,
    _unpack_dual,
)
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.scoring.channels import NATIVE_SCORES
from tmol_core.scoring.plan import (
    PLAN_BONDED_BITS,
    PLAN_CONSTRAINT,
    PLAN_DISULFIDE,
    PLAN_GENBONDED,
    PLAN_HAS_OFFSET,
    PLAN_HBOND,
    PLAN_LJLK_ELEC,
    PLAN_LK_BALL,
    PLAN_METAL,
    PLAN_NA_TORSION,
    PLAN_SHARED_TABLE,
    PLAN_SPATIAL,
    PairTopology,
    assemble_plan_operands,
    compute_plan_mask_and_reach,
    hbond_payload,
    ljlk_elec_payload,
    lk_ball_payload,
    plan_weight_slots,
    split_plan_terms,
)


def _i32(t):
    return t.int().contiguous()


def _f_or_i32(t):
    return t.contiguous() if t.is_floating_point() else _i32(t)


class _UnsupportedPlan(Exception):
    pass


def _pad_dim1(t: torch.Tensor, width: int, fill: int) -> torch.Tensor:
    if t.shape[1] > width:
        raise _UnsupportedPlan()
    if t.shape[1] == width:
        return t
    pad = [0] * (2 * t.ndim)
    pad[2 * (t.ndim - 2) + 1] = width - t.shape[1]
    return torch.nn.functional.pad(t, pad, value=fill).contiguous()


def _bonded_payload(module, key, ports):
    start = 1 + NATIVE_SCORES[key].connection_index
    tables = getattr(module, "_plan_parameters", module.term_parameters)
    params = tables[start : module._movable_blocks_slot]
    table = _pad_dim1(_i32(params[0]), ports, -1)
    arrays = [_f_or_i32(t) for t in params[1:]]
    if PLAN_BONDED_BITS[key] == PLAN_GENBONDED:
        for i in (5, 6):
            arrays[i] = _pad_dim1(arrays[i], ports, 0)
    return (table, *arrays)


def _hydrogen_bond_payload(module, bit, ports):
    p = module.term_parameters
    contiguous = torch.Tensor.contiguous
    if bit == PLAN_HBOND:
        arrays = hbond_payload(p, index=_i32, real=contiguous, polynomial=contiguous)
    else:
        arrays = lk_ball_payload(
            p, index=_i32, real=contiguous, torsion=lambda t: t.flatten().contiguous()
        )
    return (arrays[0], _pad_dim1(arrays[1], ports, -1), *arrays[2:])


def _disulfide_payload(module, ports):
    params = module.term_parameters[1 : module._movable_blocks_slot]
    has_d = _pad_dim1(params[0].to(torch.bool).contiguous(), ports, 0)
    downstream = _pad_dim1(_i32(params[1]), ports, -1)
    values = params[2].contiguous()
    return (downstream, has_d, values)


def _metal_payload(module, ports):
    params = module.term_parameters[1 : module._movable_blocks_slot]
    arrays = [_f_or_i32(t) for t in params]
    arrays[0] = _pad_dim1(arrays[0], ports, -1)
    arrays[1] = _pad_dim1(arrays[1], ports, -1)
    arrays[2] = _pad_dim1(arrays[2], ports, -2)
    arrays[3] = _pad_dim1(arrays[3], ports, -1)
    arrays[4] = _pad_dim1(arrays[4], ports, 0)
    arrays[7] = _pad_dim1(arrays[7], ports, -1)
    arrays[8] = _pad_dim1(arrays[8], ports, 0)
    return tuple(arrays)


@_reusable_setup
def _na_torsion_payload(module, device):
    p = module.term_parameters
    if len(p) != 25:
        return None
    pucker_temp = float(p[23])
    blend_sdev = float(p[24])
    if not (
        math.isfinite(pucker_temp)
        and pucker_temp > 0.0
        and math.isfinite(blend_sdev)
        and blend_sdev > 0.0
    ):
        return None
    pose_params = (
        _i32(p[1]),
        p[2].to(torch.bool).contiguous(),
        _i32(p[3]),
        p[4].to(torch.bool).contiguous(),
        _i32(p[5]),
        p[6].to(torch.bool).contiguous(),
        _i32(p[7]),
    )
    native_tables = tuple(
        t.to(torch.bool).contiguous() if t.dtype == torch.bool else t.contiguous()
        for t in p[8:23]
    )
    scalars = torch.tensor(
        [pucker_temp, blend_sdev], dtype=torch.float32, device=device
    )
    scalars_f64 = torch.tensor(
        [pucker_temp, blend_sdev], dtype=torch.float64, device=device
    )
    return (*pose_params, *native_tables, scalars), scalars_f64


def _stock_constraint_opcode(fn) -> int | None:
    from tmol.score._standard_terms import ConstraintEnergyTerm

    if getattr(fn, "__self__", None) is not ConstraintEnergyTerm:
        return None
    func = getattr(fn, "__func__", None)
    if func is ConstraintEnergyTerm.harmonic.__func__:
        return 0
    if func is ConstraintEnergyTerm.harmonic_angle.__func__:
        return 1
    if func is ConstraintEnergyTerm.harmonic_coordinate.__func__:
        return 2
    if func is ConstraintEnergyTerm.bounded.__func__:
        return 3
    if func is ConstraintEnergyTerm.circularharmonic.__func__:
        return 4
    if func is ConstraintEnergyTerm.coordinate_flatbottom.__func__:
        return 5
    return None


@_reusable_setup
def _constraint_payload(module, device):
    cs, plan = module.term_parameters[:2]
    if cs is None or cs.n_constraints == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0, 4), dtype=torch.int32, device=device),
            torch.empty((0, 0), dtype=torch.float32, device=device),
        )
    if plan is None:
        return None
    params = cs.constraint_params
    if (
        params.dtype != torch.float32
        or params.requires_grad
        or _has_forward_ad_or_functorch(params)
    ):
        return None
    n = int(cs.n_constraints)
    opcodes = torch.empty((n,), dtype=torch.int32, device=device)
    bounded_rows = []
    for fn, rows in plan.groups:
        op = _stock_constraint_opcode(fn)
        min_params = getattr(fn, "_tmol_constraint_parameters", 0)
        if op is None or params.shape[1] < min_params:
            return None
        if op == 3:
            # Preserve Torch eager's float32 cutoff ub + 0.5 * sd and rswitch**2 for fp64 coords.
            opcodes[rows] = 6
            bounded_rows.append(rows)
        else:
            opcodes[rows] = op
    params_dev = params.to(device=device).contiguous()
    if bounded_rows:
        if params_dev.shape[1] < 6:
            params_dev = torch.nn.functional.pad(
                params_dev, (0, 6 - params_dev.shape[1])
            )
        else:
            params_dev = params_dev.clone()
        for rows in bounded_rows:
            params_dev[rows, 4] = params_dev[rows, 1] + 0.5 * params_dev[rows, 2]
            params_dev[rows, 5] = params_dev[rows, 3] * params_dev[rows, 3]
        params_dev = params_dev.contiguous()
    poses = (
        cs.constraint_atoms[:, 0, 0].to(dtype=torch.int32, device=device).contiguous()
    )
    atoms = plan.atoms.to(dtype=torch.int32, device=device).contiguous()
    return opcodes, poses, atoms, params_dev


def _collect_higher_order_param_tensors(higher_order_terms) -> tuple[torch.Tensor, ...]:
    tensors: list[torch.Tensor] = []
    seen: set[int] = set()
    for m, _, _ in higher_order_terms:
        for item in m.term_parameters:
            if isinstance(item, torch.Tensor):
                if item.is_floating_point() and id(item) not in seen:
                    seen.add(id(item))
                    tensors.append(item)
            else:
                params = getattr(item, "constraint_params", None)
                if isinstance(params, torch.Tensor) and id(params) not in seen:
                    seen.add(id(params))
                    tensors.append(params)
    return tuple(tensors)


def _eval_plan_weight_tangent(
    plan: "WholePosePlan",
    coords: torch.Tensor,
    grad_weights: torch.Tensor,
) -> torch.Tensor:
    coords_needs_ad = _is_functorch_wrapped_tensor(coords) or (
        torch.is_grad_enabled() and coords.requires_grad
    )
    fn = (
        _HigherOrderWholePosePlanFunction
        if plan._higher_order_terms is not None
        else _WholePosePlanFunction
    )
    dw_needs_ad = (
        _is_functorch_wrapped_tensor(grad_weights)
        or _unpack_dual(grad_weights).tangent is not None
        or (torch.is_grad_enabled() and grad_weights.requires_grad)
    )
    if not dw_needs_ad:
        if coords_needs_ad:
            return fn.apply(coords, plan, grad_weights, None)[0]
        plan_gw = plan._plan_weights(grad_weights, coords.dtype)
        return plan._run(coords, plan_gw, None, False)[0]

    dw_flat = grad_weights.reshape(-1)
    active_slots = plan._active_weight_slots
    if active_slots is None:
        active_slots = tuple(
            dict.fromkeys(
                int(plan._slot_src[i])
                for i in range(plan._slot_mask.numel())
                if plan._slot_mask[i] != 0
            )
        )
    if not active_slots:
        return (dw_flat.to(coords.dtype).sum() * 0).expand(coords.shape[0])

    n_weights = dw_flat.numel()
    total = None
    for src_idx in active_slots:
        unit_w = torch.zeros(n_weights, dtype=coords.dtype, device=coords.device)
        unit_w[src_idx] = 1.0
        unit_w_shaped = unit_w.reshape(grad_weights.shape)
        if coords_needs_ad:
            channel_e = fn.apply(coords, plan, unit_w_shaped, None)[0]
        else:
            plan_unit_w = (
                (unit_w[plan._slot_src] * plan._slot_mask).to(coords.dtype).contiguous()
            )
            channel_e = plan._run(coords, plan_unit_w, None, False)[0]
        term = dw_flat[src_idx].to(channel_e.dtype) * channel_e
        total = term if total is None else total + term
    return total


def _combine_plan_jvp_tangents(
    plan: "WholePosePlan",
    coords: torch.Tensor,
    t_coords: torch.Tensor | None,
    grad_weights: torch.Tensor | None,
    grad_offset: torch.Tensor | None,
) -> tuple[torch.Tensor | None, None]:
    tangent = t_coords
    if grad_weights is not None:
        t_weights = _eval_plan_weight_tangent(plan, coords, grad_weights)
        tangent = t_weights if tangent is None else tangent + t_weights
    if grad_offset is not None:
        t_offset = grad_offset.to(coords.dtype)
        tangent = t_offset if tangent is None else tangent + t_offset
    return tangent, None


class _WholePosePlanFunction(torch.autograd.Function):
    @staticmethod
    def forward(coords, plan, weights, offset):
        energy, grad = plan._autograd_value_and_grad(coords, weights, offset)
        return energy, grad

    @staticmethod
    def setup_context(ctx, inputs, output):
        coords, plan, weights, _ = inputs
        _, grad = output
        ctx.plan = plan
        ctx.mark_non_differentiable(grad)
        # Check in-place edits to the original views, even if the plan copied them.
        ctx.save_for_backward(coords, grad, weights)
        ctx.save_for_forward(coords, grad)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output, _grad_unused):
        _, grad, _ = ctx.saved_tensors
        return grad * grad_output.reshape(-1, 1, 1), None, None, None

    @staticmethod
    def jvp(ctx, grad_coords, grad_plan, grad_weights, grad_offset):
        coords, grad = ctx.saved_for_forward
        t_coords = None if grad_coords is None else (grad * grad_coords).sum(dim=(1, 2))
        return _combine_plan_jvp_tangents(
            ctx.plan, coords, t_coords, grad_weights, grad_offset
        )


class _HigherOrderWholePosePlanFunction(torch.autograd.Function):
    """WholePosePlan autograd bridge preserving create_graph=True for analytic terms."""

    @staticmethod
    def forward(coords, plan, weights, offset):
        energy, grad = plan._autograd_value_and_grad(coords, weights, offset)
        return energy, grad

    @staticmethod
    def setup_context(ctx, inputs, output):
        coords, plan, weights, _ = inputs
        _, grad = output
        ctx.plan = plan
        ctx.mark_non_differentiable(grad)
        ctx.save_for_backward(coords, grad, weights, *plan._higher_order_param_tensors)
        ctx.save_for_forward(coords, grad, weights)

    @staticmethod
    def backward(ctx, grad_output, _grad_unused):
        coords, grad, saved_weights = ctx.saved_tensors[:3]
        if not torch.is_grad_enabled() or not ctx.plan._has_constraints:
            if not ctx.plan._has_constraints and not ctx.plan._mixed_higher_order:
                return torch.zeros_like(coords), None, None, None
            return grad * grad_output.reshape(-1, 1, 1), None, None, None
        with torch.enable_grad():
            # Differentiate through a hook-free alias so hooks on coords fire once.
            coords_view = coords[...]
            total = ctx.plan._eval_higher_order_terms(coords_view, saved_weights)
            if total is None or not total.requires_grad:
                g_c_unit = None
            else:
                (g_c_unit,) = torch.autograd.grad(
                    total.sum(), coords_view, create_graph=True, allow_unused=True
                )
        if g_c_unit is None:
            if ctx.plan._mixed_higher_order:
                return grad * grad_output.reshape(-1, 1, 1), None, None, None
            return torch.zeros_like(coords), None, None, None
        if ctx.plan._mixed_higher_order:
            g_unit = (grad - g_c_unit.detach()) + g_c_unit
        else:
            g_unit = g_c_unit
        return g_unit * grad_output.reshape(-1, 1, 1), None, None, None

    @staticmethod
    def jvp(ctx, grad_coords, grad_plan, grad_weights, grad_offset):
        coords, grad, weights = ctx.saved_for_forward
        t_coords = None
        if grad_coords is not None:
            t_native = (grad * grad_coords).sum(dim=(1, 2))
            if ctx.plan._has_constraints:
                gc_detached = grad_coords.detach()
                if _is_functorch_wrapped_tensor(coords):
                    _, jvp_c = torch.func.jvp(
                        lambda y: ctx.plan._eval_higher_order_terms(y, weights),
                        (coords,),
                        (gc_detached,),
                    )
                    t_coords = (t_native - jvp_c.detach()) + jvp_c
                elif torch.is_grad_enabled() and coords.requires_grad:
                    coords_view = coords[...]
                    total = ctx.plan._eval_higher_order_terms(coords_view, weights)
                    if total is not None and total.requires_grad:
                        (g_c,) = torch.autograd.grad(
                            total.sum(),
                            coords_view,
                            create_graph=True,
                            allow_unused=True,
                        )
                        if g_c is not None:
                            jvp_c = (g_c * gc_detached).sum(dim=(1, 2))
                            t_coords = (t_native - jvp_c.detach()) + jvp_c
                        else:
                            t_coords = t_native
                    else:
                        t_coords = t_native
                else:
                    t_coords = t_native
            else:
                t_coords = t_native
        return _combine_plan_jvp_tangents(
            ctx.plan, coords, t_coords, grad_weights, grad_offset
        )


class WholePosePlan:
    """Packs stock term modules into one native whole_pose_plan_score launch."""

    def __init__(
        self,
        plan_op,
        *,
        term_mask,
        base_flags,
        shared_reach,
        slot_src,
        slot_mask,
        head_f32,
        tail_f32,
        extra_terms,
        coordinate_shape,
        device,
        tail_f64_overrides=(),
        higher_order_terms=None,
        mixed_higher_order=False,
        higher_order_param_tensors=(),
        ref_per_pose=None,
        ref_weight_slot=None,
        has_constraints=False,
        active_weight_slots=None,
    ):
        self._plan_op, self._term_mask, self._base_flags, self._shared_reach = (
            plan_op,
            term_mask,
            base_flags,
            shared_reach,
        )
        self._slot_src, self._slot_mask = slot_src, slot_mask
        self._active_weight_slots = (
            None if active_weight_slots is None else tuple(active_weight_slots)
        )
        self._head_f32, self._tail_f32 = head_f32, tail_f32
        self._tail_f64_overrides = tuple(tail_f64_overrides)
        self._head_f64: tuple[torch.Tensor, ...] | None = None
        self._tail_f64: tuple[torch.Tensor, ...] | None = None
        self._coordinate_shape = coordinate_shape
        self._extra_terms, self._device = extra_terms, device
        self._higher_order_terms = higher_order_terms
        self._mixed_higher_order = mixed_higher_order
        self._higher_order_param_tensors = tuple(higher_order_param_tensors)
        self._constraint_param_snapshots = tuple(
            (
                item,
                item.constraint_params,
                (
                    None
                    if item.constraint_params.is_inference()
                    else item.constraint_params._version
                ),
            )
            for m, _, _ in (higher_order_terms or ())
            for item in m.term_parameters
            if hasattr(item, "constraint_params")
            and isinstance(item.constraint_params, torch.Tensor)
        )
        self._ref_per_pose = ref_per_pose
        self._ref_weight_slot = ref_weight_slot
        self._has_constraints = has_constraints
        self.precise_gradient = False
        self._reset_caches()

    def _live_constraint_params_dirty(self) -> bool:
        for cs, baked, baked_ver in self._constraint_param_snapshots:
            live = cs.constraint_params
            if (
                live is not baked
                or baked_ver is None
                or live._version != baked_ver
                or live.requires_grad
                or _has_forward_ad_or_functorch(live)
            ):
                return True
        return False

    def _eval_higher_order_terms(
        self,
        coords: torch.Tensor,
        weights: torch.Tensor,
        frozen_offset: torch.Tensor | None = None,
        *,
        include_ref: bool = False,
    ) -> torch.Tensor | None:
        if not self._has_constraints:
            total = coords[:, :0, :0].sum(dim=(1, 2))
        else:
            total = None
            for m, r0, r1 in self._higher_order_terms:
                s = m(coords)
                w = weights[r0:r1].reshape(-1, 1)
                term = (s * (w.to(s.dtype) if w.dtype != s.dtype else w)).sum(dim=0)
                total = term if total is None else total + term
        if total is not None and include_ref and self._ref_per_pose is not None:
            ref_w = weights.view(-1)[self._ref_weight_slot].to(dtype=total.dtype)
            total = total + self._ref_per_pose.to(dtype=total.dtype) * ref_w
        if total is not None and frozen_offset is not None:
            total = total + frozen_offset.to(total.dtype)
        return total

    def _reset_caches(self):
        self._vg_graphs: OrderedDict = OrderedDict()
        self._last_vg = None
        self._ag_hits: OrderedDict = OrderedDict()
        self._pw_cache: tuple[torch.Tensor, int, torch.dtype, torch.Tensor] | None = (
            None
        )

    def _fork(self):
        """Reuse the fixed operands, including any expanded float64 tables."""
        plan = copy(self)
        plan._reset_caches()
        return plan

    def _binding_tensors(self, weights, dtype):
        """Prepare all retained operands before the store checks its cache limit."""
        yield self._slot_src
        yield self._slot_mask
        yield self._plan_weights(weights, dtype)
        yield from self._head_f32
        yield from self._tail_f32
        yield from (tensor for _, tensor in self._tail_f64_overrides)
        if dtype == torch.float64:
            head, tail = self._tensors_for_dtype(dtype)
            yield from head
            yield from tail

    def _validate_inputs(self, coords, weights, frozen_offset) -> None:
        for label, t in (
            ("coordinates", coords),
            ("weights", weights),
            ("offset", frozen_offset),
        ):
            if t is not None and t.device != self._device:
                raise ValueError(
                    f"WholePosePlan {label} on {t.device}; expected {self._device}"
                )
        if coords.shape != self._coordinate_shape:
            raise ValueError(
                f"WholePosePlan coordinate shape {tuple(coords.shape)}; expected {self._coordinate_shape}"
            )
        if coords.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"WholePosePlan requires float32 or float64 coordinates; got {coords.dtype}"
            )

    def _plan_weights(self, weights: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # CUDA Graph replay must include the gather so it sees current weights.
        cacheable = not (
            torch.is_inference_mode_enabled()
            or weights.is_inference()
            or _is_functorch_wrapped_tensor(weights)
            or _unpack_dual(weights).tangent is not None
        )
        if cacheable and weights.is_cuda:
            if weights.device.index == torch.cuda.current_device():
                cacheable = not torch.cuda.is_current_stream_capturing()
            else:
                with torch.cuda.device(weights.device):
                    cacheable = not torch.cuda.is_current_stream_capturing()
        if cacheable:
            cached, ver = self._pw_cache, weights._version
            if (
                cached is not None
                and cached[0] is weights
                and cached[1] == ver
                and cached[2] == dtype
            ):
                return cached[3]
        pw = weights.view(-1)[self._slot_src] * self._slot_mask
        pw = pw.to(dtype).contiguous()
        if cacheable:
            self._pw_cache = (weights, ver, dtype, pw)
        return pw

    def _run(self, coords, plan_w, offset, compute_grad):
        head, tail = self._tensors_for_dtype(coords.dtype)
        flags = self._base_flags
        inputs = [coords.contiguous(), plan_w, *head]
        if offset is not None:
            inputs.append(offset.to(coords.dtype).contiguous())
            flags |= PLAN_HAS_OFFSET
        inputs.extend(tail)
        return self._plan_op(
            inputs,
            self._term_mask,
            flags,
            self._shared_reach,
            compute_grad,
            compute_grad and self.precise_gradient,
        )

    def _value_and_grad(self, coords, weights, frozen_offset, *, auto, copy_grad):
        if (
            coords.is_cuda
            and not torch.is_inference_mode_enabled()
            and not coords.is_inference()
            and not weights.is_inference()
            and (frozen_offset is None or not frozen_offset.is_inference())
            and not _is_functorch_wrapped_tensor(coords)
            and not _is_functorch_wrapped_tensor(weights)
            and (
                frozen_offset is None or not _is_functorch_wrapped_tensor(frozen_offset)
            )
            and _unpack_dual(coords).tangent is None
            and _unpack_dual(weights).tangent is None
            and (frozen_offset is None or _unpack_dual(frozen_offset).tangent is None)
        ):
            if coords.device.index == torch.cuda.current_device():
                return self._value_and_grad_cuda(
                    coords, weights, frozen_offset, auto, copy_grad
                )
            with torch.cuda.device(coords.device):
                return self._value_and_grad_cuda(
                    coords, weights, frozen_offset, auto, copy_grad
                )
        return self._run(
            coords, self._plan_weights(weights, coords.dtype), frozen_offset, True
        )

    def _value_and_grad_cuda(self, coords, weights, frozen_offset, auto, copy_grad):
        if not torch.cuda.is_current_stream_capturing() and not in_capture_guard():
            shape, dtype = coords.shape, coords.dtype
            off_shape = None if frozen_offset is None else frozen_offset.shape
            if self._last_vg is not None:
                last, entry = self._last_vg
                if (
                    shape == last[0]
                    and dtype == last[1]
                    and off_shape == last[2]
                    and self.precise_gradient == last[3]
                ):
                    with torch.no_grad():
                        return self._replay_vg(
                            entry, coords, weights, frozen_offset, copy_grad
                        )
            key = (shape, dtype, off_shape, self.precise_gradient)
            seen = self._ag_hits.pop(key, False)
            if not auto or seen or key in self._vg_graphs:
                with torch.no_grad():
                    return self._run_vg_graph(
                        coords, weights, frozen_offset, key, copy_grad=copy_grad
                    )
            self._ag_hits[key] = True
            if len(self._ag_hits) > 4:
                self._ag_hits.popitem(last=False)
        return self._run(
            coords, self._plan_weights(weights, coords.dtype), frozen_offset, True
        )

    def _run_vg_graph(
        self,
        coords: torch.Tensor,
        weights: torch.Tensor,
        frozen_offset: torch.Tensor | None,
        key: tuple,
        *,
        copy_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = coords.dtype
        has_off = frozen_offset is not None
        entry = self._vg_graphs.get(key)
        if entry is not None:
            self._vg_graphs.move_to_end(key)
        else:
            s_coords = coords.detach().contiguous().clone()
            s_plan_w = self._plan_weights(weights, dtype).detach().clone()
            s_off = (
                frozen_offset.detach().to(dtype).contiguous().clone()
                if has_off
                else None
            )

            def run():
                return self._run(s_coords, s_plan_w, s_off, True)

            stream = torch.cuda.Stream(device=coords.device)
            stream.wait_stream(torch.cuda.current_stream(coords.device))
            with torch.cuda.stream(stream):
                run()
                graph = torch.cuda.CUDAGraph()
                with (
                    capture_guard(),
                    torch.cuda.graph(
                        graph, stream=stream, capture_error_mode="thread_local"
                    ),
                ):
                    s_e, s_g = run()
            torch.cuda.current_stream(coords.device).wait_stream(stream)
            state = [
                weights,
                weights._version,
                frozen_offset,
                frozen_offset._version if has_off else -1,
            ]
            entry = self._vg_graphs[key] = (
                graph,
                s_coords,
                s_plan_w,
                s_off,
                s_e,
                s_g,
                state,
            )
            while len(self._vg_graphs) > 4:
                self._vg_graphs.popitem(last=False)
        # Replaying the most recently used entry also leaves LRU order intact.
        self._last_vg = (key, entry)
        return self._replay_vg(entry, coords, weights, frozen_offset, copy_grad)

    def _replay_vg(self, entry, coords, weights, frozen_offset, copy_grad):
        graph, s_coords, s_plan_w, s_off, s_e, s_g, state = entry
        s_coords.copy_(coords)
        if state[0] is not weights or state[1] != weights._version:
            s_plan_w.copy_(self._plan_weights(weights, coords.dtype))
            state[0], state[1] = weights, weights._version
        if s_off is not None and (
            state[2] is not frozen_offset or state[3] != frozen_offset._version
        ):
            s_off.copy_(frozen_offset)
            state[2], state[3] = frozen_offset, frozen_offset._version
        graph.replay()
        return s_e.clone(), (s_g.clone() if copy_grad else s_g)

    def _autograd_value_and_grad(
        self,
        coords: torch.Tensor,
        weights: torch.Tensor,
        frozen_offset: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._value_and_grad(
            coords, weights, frozen_offset, auto=True, copy_grad=True
        )

    def value_and_grad(
        self,
        coords: torch.Tensor,
        weights: torch.Tensor,
        *,
        frozen_offset: torch.Tensor | None = None,
        use_graph: bool = False,
        copy_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._extra_terms or self._live_constraint_params_dirty():
            return None
        self._validate_inputs(coords, weights, frozen_offset)
        if use_graph:
            return self._value_and_grad(
                coords, weights, frozen_offset, auto=False, copy_grad=copy_grad
            )
        return self._run(
            coords, self._plan_weights(weights, coords.dtype), frozen_offset, True
        )

    @classmethod
    def try_build(  # noqa: C901
        cls,
        term_modules,
        movable_blocks: torch.Tensor | None,
        *,
        plan_op,
    ) -> "WholePosePlan | None":
        if plan_op is None or not term_modules:
            return None
        entries = []
        for m in term_modules:
            if isinstance(m, ZeroTermPoseScoringModule):
                entries.append((None, None, int(m.shape[0])))
                continue
            n_st = getattr(m, "n_score_types", None)
            if n_st is None:
                return None
            name = m.classname if type(m) is TermWholePoseScoringModule else None
            entries.append((name, m, n_st))

        by_key, extra_terms = split_plan_terms(entries)
        if "hbond" in by_key:
            m, r = by_key["hbond"]
            tp = m.term_parameters
            # Older archive records may lack precomputed base indices. Their
            # regular term kernel derives indices from the current coordinates.
            if len(tp) < 23 or tp[22] is None:
                del by_key["hbond"]
                extra_terms.append((m, r, r + m.n_score_types))

        pre_payloads = {}
        f64_overrides_by_f32: list[tuple[torch.Tensor, torch.Tensor]] = []
        has_constraints = False
        if by_key:
            anchor_device = next(iter(by_key.values()))[0].common_parameters[3].device
            if "na_torsion" in by_key:
                m, r = by_key["na_torsion"]
                built = _na_torsion_payload(m, anchor_device)
                if built is None:
                    del by_key["na_torsion"]
                    extra_terms.append((m, r, r + m.n_score_types))
                else:
                    na_arrays, na_scalars_f64 = built
                    pre_payloads[PLAN_NA_TORSION] = na_arrays
                    f64_overrides_by_f32.append((na_arrays[-1], na_scalars_f64))
            if "constraint" in by_key:
                m, r = by_key["constraint"]
                built = _constraint_payload(m, anchor_device)
                if built is None:
                    del by_key["constraint"]
                    extra_terms.append((m, r, r + m.n_score_types))
                else:
                    pre_payloads[PLAN_CONSTRAINT] = built
                    has_constraints = built[0].numel() > 0

        term_mask, shared_reach, n_plan = compute_plan_mask_and_reach(
            by_key, lambda k: by_key[k][0].block_neighbor_cutoff
        )
        if n_plan == 0:
            return None

        anchor = next(iter(by_key.values()))[0]
        cp = anchor.common_parameters
        offsets, pose_for_atom, first, types, block, pose = cp[:6]
        device = types.device
        conn_src = next(
            (
                m._inter_residue_connections
                for m, _ in by_key.values()
                if m._inter_residue_connections is not None
            ),
            None,
        )
        if conn_src is not None:
            conns = _i32(conn_src)
            poses, blocks, ports, _ = conns.shape
        else:
            if term_mask & (PLAN_SPATIAL | PLAN_SHARED_TABLE | PLAN_METAL):
                return None
            poses, blocks = types.shape
            ports = 0
            conns = torch.empty((poses, blocks, 0, 2), dtype=torch.int32, device=device)
        if device.type not in ("cpu", "cuda") or ports > 12:
            return None
        if term_mask & PLAN_SPATIAL:
            sep = next(
                m._inter_block_bondsep
                for m, _ in by_key.values()
                if m._inter_block_bondsep is not None
            )
            if sep.bondsep.shape[3:] != (ports, ports):
                return None
        else:
            sep = InterBlockBondsep.empty(poses, blocks, ports, device, n_slots=0)

        payloads = dict(pre_payloads)
        try:
            if term_mask & PLAN_LJLK_ELEC:
                pair = ljlk_elec_payload(
                    by_key["ljlk"][0].term_parameters, by_key["elec"][0].term_parameters
                )
                arrays = [_f_or_i32(t) for t in pair]
                arrays[2] = _pad_dim1(arrays[2], ports, -1)
                payloads[PLAN_LJLK_ELEC] = tuple(arrays)
            for key, bit in (("lk_ball", PLAN_LK_BALL), ("hbond", PLAN_HBOND)):
                if term_mask & bit:
                    payloads[bit] = _hydrogen_bond_payload(by_key[key][0], bit, ports)
            for key, bit in PLAN_BONDED_BITS.items():
                if term_mask & bit:
                    payloads[bit] = _bonded_payload(by_key[key][0], key, ports)
            if term_mask & PLAN_DISULFIDE:
                payloads[PLAN_DISULFIDE] = _disulfide_payload(
                    by_key["disulfide"][0], ports
                )
            if term_mask & PLAN_METAL:
                payloads[PLAN_METAL] = _metal_payload(by_key["metal"][0], ports)
        except _UnsupportedPlan:
            return None
        ref_per_pose = (
            by_key["ref"][0].term_parameters[1].reshape(poses).contiguous()
            if "ref" in by_key
            else None
        )
        ref_weight_slot = by_key["ref"][1] if "ref" in by_key else None
        head, tail, flags = assemble_plan_operands(
            header=PairTopology(
                _i32(offsets),
                _i32(first),
                _i32(types),
                conns,
                _i32(block),
                _i32(pose),
                _i32(sep.near_blocks),
                sep.bondsep.contiguous(),
                _i32(anchor._neighbor_block_type_n_atoms),
            ),
            term_mask=term_mask,
            movable=_i32(movable_blocks) if movable_blocks is not None else None,
            ref=ref_per_pose,
            payloads=payloads,
        )
        tail_f64_overrides = tuple(
            (next(i for i, t in enumerate(tail) if t is f32_t), f64_t)
            for f32_t, f64_t in f64_overrides_by_f32
        )
        src, msk = plan_weight_slots({k: r for k, (_, r) in by_key.items()})
        higher_order_terms = None
        mixed_higher_order = False
        higher_order_param_tensors: tuple[torch.Tensor, ...] = ()
        if term_mask & PLAN_CONSTRAINT:
            m, r = by_key["constraint"]
            higher_order_terms = ((m, r, r + m.n_score_types),)
            mixed_higher_order = bool(term_mask & ~PLAN_CONSTRAINT)
            higher_order_param_tensors = _collect_higher_order_param_tensors(
                higher_order_terms
            )
        return cls(
            plan_op,
            term_mask=term_mask,
            base_flags=flags,
            shared_reach=shared_reach,
            slot_src=torch.tensor(src, dtype=torch.int64, device=device),
            slot_mask=torch.tensor(msk, dtype=torch.float32, device=device),
            head_f32=head,
            tail_f32=tail,
            extra_terms=tuple(extra_terms),
            coordinate_shape=(poses, pose_for_atom.numel() // max(1, poses), 3),
            device=device,
            tail_f64_overrides=tail_f64_overrides,
            higher_order_terms=higher_order_terms,
            mixed_higher_order=mixed_higher_order,
            higher_order_param_tensors=higher_order_param_tensors,
            ref_per_pose=ref_per_pose,
            ref_weight_slot=ref_weight_slot,
            has_constraints=has_constraints,
            active_weight_slots=tuple(
                dict.fromkeys(s for s, m in zip(src, msk) if m != 0.0)
            ),
        )

    def _tensors_for_dtype(self, dtype: torch.dtype):
        if dtype == torch.float32:
            return self._head_f32, self._tail_f32
        if dtype != torch.float64:
            raise TypeError(f"WholePosePlan supports float32 or float64; got {dtype}")
        if self._head_f64 is None:
            head_f64, tail_f64 = map(
                _float64_parameters, (self._head_f32, self._tail_f32)
            )
            if self._tail_f64_overrides:
                tail_list = list(tail_f64)
                for idx, tensor in self._tail_f64_overrides:
                    tail_list[idx] = tensor
                tail_f64 = tuple(tail_list)
            self._head_f64, self._tail_f64 = head_f64, tail_f64
        return self._head_f64, self._tail_f64

    def __call__(
        self,
        coords: torch.Tensor,
        weights: torch.Tensor,
        *,
        frozen_offset: torch.Tensor | None = None,
        shared_block_neighbors_fn=None,
    ) -> torch.Tensor:
        self._validate_inputs(coords, weights, frozen_offset)
        if coords.is_neg():
            coords = coords.resolve_neg()
        live_dirty = self._live_constraint_params_dirty()
        is_dual = (
            (_unpack_dual(coords).tangent is not None)
            or (_unpack_dual(weights).tangent is not None)
            or (
                frozen_offset is not None
                and _unpack_dual(frozen_offset).tangent is not None
            )
        )
        is_functorch = (
            _is_functorch_wrapped_tensor(coords)
            or _is_functorch_wrapped_tensor(weights)
            or (
                frozen_offset is not None
                and _is_functorch_wrapped_tensor(frozen_offset)
            )
        )
        if self._higher_order_terms is not None and (
            live_dirty or (not self._mixed_higher_order and (is_dual or is_functorch))
        ):
            if not self._mixed_higher_order:
                total = self._eval_higher_order_terms(
                    coords, weights, frozen_offset, include_ref=True
                )
            else:
                mask = torch.ones(
                    weights.shape, dtype=weights.dtype, device=weights.device
                )
                for _, r0, r1 in self._higher_order_terms:
                    mask[r0:r1] = 0.0
                w_native = weights * mask
                if (
                    (torch.is_grad_enabled() and coords.requires_grad)
                    or is_dual
                    or is_functorch
                ):
                    native_total = _WholePosePlanFunction.apply(
                        coords, self, w_native, frozen_offset
                    )[0]
                else:
                    plan_w = self._plan_weights(w_native, coords.dtype)
                    native_total = self._run(coords, plan_w, frozen_offset, False)[0]
                ho_total = self._eval_higher_order_terms(coords, weights)
                total = native_total + ho_total
        elif (
            (torch.is_grad_enabled() and coords.requires_grad)
            or is_dual
            or is_functorch
        ):
            fn = (
                _HigherOrderWholePosePlanFunction
                if self._higher_order_terms is not None
                else _WholePosePlanFunction
            )
            total = fn.apply(coords, self, weights, frozen_offset)[0]
        else:
            plan_w = self._plan_weights(weights, coords.dtype)
            total = self._run(coords, plan_w, frozen_offset, False)[0]

        if not self._extra_terms:
            return total
        neighbors = (
            shared_block_neighbors_fn(coords)
            if shared_block_neighbors_fn is not None
            and any(
                getattr(m, "block_neighbor_cutoff", None) is not None
                for m, _, _ in self._extra_terms
            )
            else None
        )
        for m, r0, r1 in self._extra_terms:
            s = (
                m(coords, neighbors)
                if neighbors is not None
                and getattr(m, "block_neighbor_cutoff", None) is not None
                else m(coords)
            )
            w = weights[r0:r1]
            total = total + (s * (w.to(s.dtype) if w.dtype != s.dtype else w)).sum(
                dim=0
            )
        return total
