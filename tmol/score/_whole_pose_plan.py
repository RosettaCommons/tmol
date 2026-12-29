"""Single-dispatch native WholePosePlan for fused Torch CPU/CUDA scoring."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from copy import copy
import math

import torch

from tmol.score._score_function import (
    _constraint_snapshot,
    _constraint_snapshots_changed,
    _has_cutoff,
    _is_cuda_capturing,
    _is_grad,
)
from tmol.score.common import _scoring_module as _sm
from tmol.score.common._cuda_graph import capture_guard, in_capture_guard
from tmol.score.common._scoring_module import (
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.scoring import plan as _P
from tmol_core.scoring.channels import NATIVE_SCORES

_CONSTRAINT_OPS = (
    "harmonic harmonic_angle harmonic_coordinate "
    "bounded circularharmonic coordinate_flatbottom"
).split()
_METAL_PAD = ((0, -1), (1, -1), (2, -2), (3, -1), (4, 0), (7, -1), (8, 0))
_CONTIG = torch.Tensor.contiguous


def _i32(t):
    return t.int().contiguous()


def _f_or_i32(t):
    return t.contiguous() if t.is_floating_point() else _i32(t)


def _is_dual(t):
    return _sm._unpack_dual(t).tangent is not None


def _any3(fn, a, b, c):
    return fn(a) or fn(b) or (c is not None and fn(c))


def _lru_put(cache: OrderedDict, key, val, limit: int = 4):
    cache[key] = val
    while len(cache) > limit:
        cache.popitem(last=False)
    return val


class _UnsupportedPlan(Exception):
    pass


def _pad_at(arrs: list[torch.Tensor], specs, width: int) -> tuple[torch.Tensor, ...]:
    for i, fill in specs:
        t = arrs[i]
        if t.shape[1] > width:
            raise _UnsupportedPlan()
        if t.shape[1] != width:
            pad = [0] * (2 * t.ndim)
            pad[2 * (t.ndim - 2) + 1] = width - t.shape[1]
            arrs[i] = torch.nn.functional.pad(t, pad, value=fill).contiguous()
    return tuple(arrs)


def _weighted_term_sum(
    terms, coords, weights, nbrs=None, total=None, *, reshape_w: bool = False
):
    for m, r0, r1 in terms:
        s = m(coords, nbrs) if nbrs is not None and _has_cutoff(m) else m(coords)
        w = weights[r0:r1].reshape(-1, 1) if reshape_w else weights[r0:r1]
        term = (s * (w.to(s.dtype) if w.dtype != s.dtype else w)).sum(dim=0)
        total = term if total is None else total + term
    return total


def _build_payloads(by_key, mask: int, ports: int, pre: dict) -> dict:
    pl = dict(pre)
    tp = lambda k: by_key[k][0].term_parameters  # noqa: E731
    if mask & _P.PLAN_LJLK_ELEC:
        p = _P.ljlk_elec_payload(tp("ljlk"), tp("elec"))
        pl[_P.PLAN_LJLK_ELEC] = _pad_at([_f_or_i32(t) for t in p], ((2, -1),), ports)
    if mask & _P.PLAN_LK_BALL:
        raw = _P.lk_ball_payload(
            tp("lk_ball"),
            index=_i32,
            real=_CONTIG,
            torsion=lambda t: t.flatten().contiguous(),
        )
        pl[_P.PLAN_LK_BALL] = _pad_at(list(raw), ((1, -1),), ports)
    if mask & _P.PLAN_HBOND:
        raw = _P.hbond_payload(
            tp("hbond"), index=_i32, real=_CONTIG, polynomial=_CONTIG
        )
        pl[_P.PLAN_HBOND] = _pad_at(list(raw), ((1, -1),), ports)
    for key, bit in _P.PLAN_BONDED_BITS.items():
        if mask & bit:
            m = by_key[key][0]
            p = getattr(m, "_plan_parameters", m.term_parameters)
            ps = p[1 + NATIVE_SCORES[key].connection_index : m._movable_blocks_slot]
            sp = ((0, -1), (6, 0), (7, 0)) if bit == _P.PLAN_GENBONDED else ((0, -1),)
            pl[bit] = _pad_at([_i32(ps[0]), *map(_f_or_i32, ps[1:])], sp, ports)
    if mask & _P.PLAN_DISULFIDE:
        m = by_key["disulfide"][0]
        p = m.term_parameters[1 : m._movable_blocks_slot]
        arrs = [_i32(p[1]), p[0].to(torch.bool).contiguous(), p[2].contiguous()]
        pl[_P.PLAN_DISULFIDE] = _pad_at(arrs, ((0, -1), (1, 0)), ports)
    if mask & _P.PLAN_METAL:
        m = by_key["metal"][0]
        ps = m.term_parameters[1 : m._movable_blocks_slot]
        pl[_P.PLAN_METAL] = _pad_at([_f_or_i32(t) for t in ps], _METAL_PAD, ports)
    return pl


@_sm._reusable_setup
def _na_torsion_payload(mod, dev):
    p = mod.term_parameters
    if len(p) != 25:
        return None
    v0, v1 = float(p[23]), float(p[24])
    if not (math.isfinite(v0) and v0 > 0 and math.isfinite(v1) and v1 > 0):
        return None
    pp = [
        _i32(p[i]) if i % 2 else p[i].to(torch.bool).contiguous() for i in range(1, 8)
    ]
    s32 = torch.tensor((v0, v1), dtype=torch.float32, device=dev)
    s64 = torch.tensor((v0, v1), dtype=torch.float64, device=dev)
    return (*pp, *(t.contiguous() for t in p[8:23]), s32), s64


def _stock_constraint_opcode(fn) -> int | None:
    from tmol.score._standard_terms import ConstraintEnergyTerm as C

    f = getattr(fn, "__func__", None) if getattr(fn, "__self__", None) is C else None
    if f is None:
        return None
    for i, n in enumerate(_CONSTRAINT_OPS):
        r = getattr(C, n, None)
        if getattr(r, "__self__", None) is C and getattr(r, "__func__", None) is f:
            return i
    return None


@_sm._reusable_setup
def _constraint_payload(mod, dev):
    cs, plan = mod.term_parameters[:2]
    i32 = torch.int32
    if cs is None or cs.n_constraints == 0:
        e = lambda *s, dt=i32: torch.empty(s, dtype=dt, device=dev)  # noqa: E731
        return e(0), e(0), e(0, 4), e(0, 0, dt=torch.float32)
    if plan is None:
        return None
    params = cs.constraint_params
    if (
        params.dtype != torch.float32
        or params.requires_grad
        or _sm._has_forward_ad_or_functorch(params)
    ):
        return None
    opcodes, bounded = torch.empty((int(cs.n_constraints),), dtype=i32, device=dev), []
    for fn, rows in plan.groups:
        op = _stock_constraint_opcode(fn)
        if op is None or params.shape[1] < getattr(
            fn, "_tmol_constraint_parameters", 0
        ):
            return None
        # Preserve Torch eager's float32 cutoff ub + 0.5 * sd and rswitch**2 for fp64 coords.
        opcodes[rows] = 6 if op == 3 else op
        if op == 3:
            bounded.append(rows)
    pdev = params.to(device=dev).contiguous()
    if bounded:
        w = pdev.shape[1]
        pdev = torch.nn.functional.pad(pdev, (0, 6 - w)) if w < 6 else pdev.clone()
        for rows in bounded:
            pdev[rows, 4] = pdev[rows, 1] + 0.5 * pdev[rows, 2]
            pdev[rows, 5] = pdev[rows, 3] * pdev[rows, 3]
        pdev = pdev.contiguous()
    return (
        opcodes,
        _i32(cs.constraint_atoms[:, 0, 0].to(dev)),
        _i32(plan.atoms.to(dev)),
        pdev,
    )


def _eval_plan_weight_tangent(plan, coords, gw) -> torch.Tensor:
    c_ad = _sm._is_functorch_wrapped_tensor(coords) or _is_grad(coords)
    fn = (
        _HigherOrderWholePosePlanFunction
        if plan._higher_order_terms
        else _WholePosePlanFunction
    )
    dt = coords.dtype

    def eval_w(w, pw=None):
        if c_ad:
            return fn.apply(coords, plan, w, None)[0]
        return plan._run(
            coords, plan._plan_weights(w, dt) if pw is None else pw, None, False
        )[0]

    if not (_sm._has_forward_ad_or_functorch(gw) or _is_grad(gw)):
        return eval_w(gw)
    dw, slots = gw.reshape(-1), plan._active_weight_slots
    if slots is None:
        m, src = plan._slot_mask, plan._slot_src
        slots = tuple(dict.fromkeys(int(src[i]) for i in range(m.numel()) if m[i]))
    if not slots:
        return (dw.to(dt).sum() * 0).expand(coords.shape[0])
    n, total = dw.numel(), None
    for i in slots:
        u = torch.zeros(n, dtype=dt, device=coords.device)
        u[i] = 1.0
        pw = None if c_ad else (u[plan._slot_src] * plan._slot_mask).to(dt).contiguous()
        ch = eval_w(u.reshape(gw.shape), pw)
        term = dw[i].to(ch.dtype) * ch
        total = term if total is None else total + term
    return total


def _combine_plan_jvp_tangents(plan, coords, tc, gw, go):
    if gw is not None:
        tw = _eval_plan_weight_tangent(plan, coords, gw)
        tc = tw if tc is None else tc + tw
    if go is not None:
        to = go.to(coords.dtype)
        tc = to if tc is None else tc + to
    return tc, None


def _constraint_gradient(plan, coords, weights):
    # Differentiate through a hook-free alias so hooks on coords fire once.
    view = coords[...]
    total = plan._eval_ho(view, weights)
    if total is None or not total.requires_grad:
        return None
    return torch.autograd.grad(total.sum(), view, create_graph=True, allow_unused=True)[
        0
    ]


def _setup_plan_ctx(ctx, inputs, output, *, extra_bwd=(), extra_fwd=()):
    coords, plan, weights, _ = inputs
    ctx.plan = plan
    ctx.mark_non_differentiable(output[1])
    # Check in-place edits to the original views, even if the plan copied them.
    ctx.save_for_backward(coords, output[1], weights, *extra_bwd)
    ctx.save_for_forward(coords, output[1], *extra_fwd)


class _WholePosePlanFunction(torch.autograd.Function):
    @staticmethod
    def forward(coords, plan, weights, offset):
        return tuple(plan._vg(coords, weights, offset, auto=True, copy_grad=True))

    @staticmethod
    def setup_context(ctx, inputs, output):
        _setup_plan_ctx(ctx, inputs, output)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out, _):
        return ctx.saved_tensors[1] * grad_out.reshape(-1, 1, 1), None, None, None

    @staticmethod
    def jvp(ctx, gc, _, gw, go):
        coords, grad = ctx.saved_for_forward
        tc = None if gc is None else (grad * gc).sum(dim=(1, 2))
        return _combine_plan_jvp_tangents(ctx.plan, coords, tc, gw, go)


class _HigherOrderWholePosePlanFunction(torch.autograd.Function):
    """WholePosePlan autograd bridge preserving create_graph=True for analytic terms."""

    forward = staticmethod(_WholePosePlanFunction.forward)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _setup_plan_ctx(
            ctx,
            inputs,
            output,
            extra_bwd=inputs[1]._higher_order_param_tensors,
            extra_fwd=(inputs[2],),
        )

    @staticmethod
    def backward(ctx, grad_out, _):
        coords, grad, weights = ctx.saved_tensors[:3]
        p = ctx.plan
        if not (p._has_constraints or p._mixed_higher_order):
            return torch.zeros_like(coords), None, None, None
        g_u = grad
        if torch.is_grad_enabled() and p._has_constraints:
            with torch.enable_grad():
                g_c = _constraint_gradient(p, coords, weights)
            if g_c is None and not p._mixed_higher_order:
                return torch.zeros_like(coords), None, None, None
            if g_c is not None:
                g_u = (grad - g_c.detach()) + g_c if p._mixed_higher_order else g_c
        return g_u * grad_out.reshape(-1, 1, 1), None, None, None

    @staticmethod
    def jvp(ctx, gc, _, gw, go):
        coords, grad, weights = ctx.saved_for_forward
        tc = None
        if gc is not None:
            tc = (grad * gc).sum(dim=(1, 2))
            if ctx.plan._has_constraints:
                gcd, jvp_c = gc.detach(), None
                if _sm._is_functorch_wrapped_tensor(coords):
                    _, jvp_c = torch.func.jvp(
                        lambda y: ctx.plan._eval_ho(y, weights), (coords,), (gcd,)
                    )
                elif _is_grad(coords):
                    g_c = _constraint_gradient(ctx.plan, coords, weights)
                    jvp_c = None if g_c is None else (g_c * gcd).sum(dim=(1, 2))
                if jvp_c is not None:
                    tc = (tc - jvp_c.detach()) + jvp_c
        return _combine_plan_jvp_tangents(ctx.plan, coords, tc, gw, go)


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
        self._plan_op, self._term_mask = plan_op, term_mask
        self._base_flags, self._shared_reach = base_flags, shared_reach
        self._slot_src, self._slot_mask = slot_src, slot_mask
        self._active_weight_slots = (
            None if active_weight_slots is None else tuple(active_weight_slots)
        )
        self._head_f32, self._tail_f32 = head_f32, tail_f32
        self._tail_f64_overrides = tuple(tail_f64_overrides)
        self._head_f64 = self._tail_f64 = None
        self._coordinate_shape, self._extra_terms = coordinate_shape, extra_terms
        self._device, self._higher_order_terms = device, higher_order_terms
        self._mixed_higher_order = mixed_higher_order
        self._higher_order_param_tensors = tuple(higher_order_param_tensors)
        self._constraint_param_snapshots = tuple(
            _constraint_snapshot(item)
            for m, _, _ in (higher_order_terms or ())
            for item in m.term_parameters
            if isinstance(getattr(item, "constraint_params", None), torch.Tensor)
        )
        self._ref_per_pose, self._ref_weight_slot = ref_per_pose, ref_weight_slot
        self._has_constraints, self.precise_gradient = has_constraints, False
        self._reset_caches()

    def _constraints_dirty(self) -> bool:
        return _constraint_snapshots_changed(
            self._constraint_param_snapshots, check_ad=True
        )

    def _eval_ho(
        self, coords, weights, frozen_offset=None, *, include_ref: bool = False
    ):
        if self._has_constraints:
            total = _weighted_term_sum(
                self._higher_order_terms, coords, weights, reshape_w=True
            )
        else:
            total = coords[:, :0, :0].sum(dim=(1, 2))
        if total is not None:
            if include_ref and self._ref_per_pose is not None:
                rw = weights.view(-1)[self._ref_weight_slot].to(dtype=total.dtype)
                total = total + self._ref_per_pose.to(dtype=total.dtype) * rw
            if frozen_offset is not None:
                total = total + frozen_offset.to(total.dtype)
        return total

    def _reset_caches(self):
        self._vg_graphs, self._ag_hits = OrderedDict(), OrderedDict()
        self._last_vg = self._pw_cache = None

    def _fork(self):
        """Reuse the fixed operands, including any expanded float64 tables."""
        plan = copy(self)
        plan._reset_caches()
        return plan

    def _binding_tensors(self, weights, dtype):
        """Prepare all retained operands before the store checks its cache limit."""
        yield from (self._slot_src, self._slot_mask, self._plan_weights(weights, dtype))
        yield from self._head_f32
        yield from self._tail_f32
        yield from (t for _, t in self._tail_f64_overrides)
        if dtype == torch.float64:
            head, tail = self._tensors_for_dtype(dtype)
            yield from head
            yield from tail

    def _validate(self, coords, weights, frozen_offset) -> None:
        for lbl, t in (
            ("coordinates", coords),
            ("weights", weights),
            ("offset", frozen_offset),
        ):
            if t is not None and t.device != self._device:
                raise ValueError(
                    f"WholePosePlan {lbl} on {t.device}; expected {self._device}"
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
            or _sm._has_forward_ad_or_functorch(weights)
            or (weights.is_cuda and _is_cuda_capturing(weights.device))
        )
        if cacheable:
            c, ver = self._pw_cache, weights._version
            if c is not None and c[0] is weights and c[1] == ver and c[2] == dtype:
                return c[3]
        pw = (weights.view(-1)[self._slot_src] * self._slot_mask).to(dtype).contiguous()
        if cacheable:
            self._pw_cache = (weights, ver, dtype, pw)
        return pw

    def _run(self, coords, plan_w, offset, compute_grad):
        head, tail = self._tensors_for_dtype(coords.dtype)
        flags, ins = self._base_flags, [coords.contiguous(), plan_w, *head]
        if offset is not None:
            ins.append(offset.to(coords.dtype).contiguous())
            flags |= _P.PLAN_HAS_OFFSET
        ins.extend(tail)
        prec = compute_grad and self.precise_gradient
        return self._plan_op(
            ins, self._term_mask, flags, self._shared_reach, compute_grad, prec
        )

    def _vg(self, coords, weights, off, *, auto, copy_grad):
        if (
            coords.is_cuda
            and not torch.is_inference_mode_enabled()
            and not _any3(torch.Tensor.is_inference, coords, weights, off)
            and not _any3(_sm._is_functorch_wrapped_tensor, coords, weights, off)
            and not _any3(_is_dual, coords, weights, off)
        ):
            dev = coords.device
            same = dev.index == torch.cuda.current_device()
            with nullcontext() if same else torch.cuda.device(dev):
                if not (torch.cuda.is_current_stream_capturing() or in_capture_guard()):
                    key = (
                        coords.shape,
                        coords.dtype,
                        None if off is None else off.shape,
                        self.precise_gradient,
                    )
                    if (last := self._last_vg) is not None and last[0] == key:
                        with torch.no_grad():
                            return self._replay_vg(
                                last[1], coords, weights, off, copy_grad
                            )
                    if (
                        not auto
                        or self._ag_hits.pop(key, False)
                        or key in self._vg_graphs
                    ):
                        with torch.no_grad():
                            return self._run_vg_graph(
                                coords, weights, off, key, copy_grad
                            )
                    _lru_put(self._ag_hits, key, True)
        pw = self._plan_weights(weights, coords.dtype)
        return self._run(coords, pw, off, True)

    def _run_vg_graph(self, coords, weights, off, key, copy_grad):
        if (entry := self._vg_graphs.get(key)) is not None:
            self._vg_graphs.move_to_end(key)
        else:
            dt, dev = coords.dtype, coords.device
            sc = coords.detach().contiguous().clone()
            spw = self._plan_weights(weights, dt).detach().clone()
            so = None if off is None else off.detach().to(dt).contiguous().clone()
            stream, cur = torch.cuda.Stream(device=dev), torch.cuda.current_stream(dev)
            stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                self._run(sc, spw, so, True)
                g = torch.cuda.CUDAGraph()
                with (
                    capture_guard(),
                    torch.cuda.graph(
                        g, stream=stream, capture_error_mode="thread_local"
                    ),
                ):
                    se, sg = self._run(sc, spw, so, True)
            cur.wait_stream(stream)
            st = [weights, weights._version, off, -1 if off is None else off._version]
            entry = _lru_put(self._vg_graphs, key, (g, sc, spw, so, se, sg, st))
        self._last_vg = (key, entry)
        return self._replay_vg(entry, coords, weights, off, copy_grad)

    def _replay_vg(self, entry, coords, weights, off, copy_grad):
        g, sc, spw, so, se, sg, st = entry
        sc.copy_(coords)
        if st[0] is not weights or st[1] != weights._version:
            spw.copy_(self._plan_weights(weights, coords.dtype))
            st[0], st[1] = weights, weights._version
        if so is not None and (st[2] is not off or st[3] != off._version):
            so.copy_(off)
            st[2], st[3] = off, off._version
        g.replay()
        return se.clone(), (sg.clone() if copy_grad else sg)

    def value_and_grad(
        self,
        coords: torch.Tensor,
        weights: torch.Tensor,
        *,
        frozen_offset: torch.Tensor | None = None,
        use_graph: bool = False,
        copy_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._extra_terms or self._constraints_dirty():
            return None
        self._validate(coords, weights, frozen_offset)
        if use_graph:
            return self._vg(
                coords, weights, frozen_offset, auto=False, copy_grad=copy_grad
            )
        pw = self._plan_weights(weights, coords.dtype)
        return self._run(coords, pw, frozen_offset, True)

    @classmethod
    def try_build(  # noqa: C901
        cls, term_modules, movable_blocks: torch.Tensor | None, *, plan_op
    ) -> "WholePosePlan | None":
        if plan_op is None or not term_modules:
            return None
        entries = []
        for m in term_modules:
            if isinstance(m, ZeroTermPoseScoringModule):
                entries.append((None, None, int(m.shape[0])))
            elif (n_st := getattr(m, "n_score_types", None)) is None:
                return None
            else:
                cn = m.classname if type(m) is TermWholePoseScoringModule else None
                entries.append((cn, m, n_st))
        by_key, extra = _P.split_plan_terms(entries)

        def demote(key):
            m, r = by_key.pop(key)
            extra.append((m, r, r + m.n_score_types))

        # Older archive records may lack precomputed base indices.
        if "hbond" in by_key and (
            len(tp := by_key["hbond"][0].term_parameters) < 23 or tp[22] is None
        ):
            demote("hbond")

        pre, f64_ov, has_c = {}, [], False
        if by_key:
            adev = next(iter(by_key.values()))[0].common_parameters[3].device
            for key, bit, fn in (
                ("na_torsion", _P.PLAN_NA_TORSION, _na_torsion_payload),
                ("constraint", _P.PLAN_CONSTRAINT, _constraint_payload),
            ):
                if key not in by_key:
                    continue
                if (b := fn(by_key[key][0], adev)) is None:
                    demote(key)
                elif key == "na_torsion":
                    pre[bit] = b[0]
                    f64_ov.append((b[0][-1], b[1]))
                else:
                    pre[bit], has_c = b, b[0].numel() > 0

        mask, reach, n_plan = _P.compute_plan_mask_and_reach(
            by_key, lambda k: by_key[k][0].block_neighbor_cutoff
        )
        if n_plan == 0:
            return None
        mods = [m for m, _ in by_key.values()]
        anchor = mods[0]
        offs, pfa, first, types, blk, pose = anchor.common_parameters[:6]
        dev = types.device
        csrc = next(
            (
                m._inter_residue_connections
                for m in mods
                if m._inter_residue_connections is not None
            ),
            None,
        )
        if csrc is not None:
            conns = _i32(csrc)
            poses, blocks, ports, _ = conns.shape
        elif mask & (_P.PLAN_SPATIAL | _P.PLAN_SHARED_TABLE | _P.PLAN_METAL):
            return None
        else:
            poses, blocks, ports = *types.shape, 0
            conns = torch.empty((poses, blocks, 0, 2), dtype=torch.int32, device=dev)
        if dev.type not in ("cpu", "cuda") or ports > 12:
            return None
        if mask & _P.PLAN_SPATIAL:
            sep = next(
                m._inter_block_bondsep
                for m in mods
                if m._inter_block_bondsep is not None
            )
            if sep.bondsep.shape[3:] != (ports, ports):
                return None
        else:
            sep = InterBlockBondsep.empty(poses, blocks, ports, dev, n_slots=0)
        try:
            payloads = _build_payloads(by_key, mask, ports, pre)
        except _UnsupportedPlan:
            return None
        ref_pp = (
            by_key["ref"][0].term_parameters[1].reshape(poses).contiguous()
            if "ref" in by_key
            else None
        )
        hdr = _P.PairTopology(
            *map(_i32, (offs, first, types)),
            conns,
            *map(_i32, (blk, pose, sep.near_blocks)),
            sep.bondsep.contiguous(),
            _i32(anchor._neighbor_block_type_n_atoms),
        )
        mov = None if movable_blocks is None else _i32(movable_blocks)
        head, tail, flags = _P.assemble_plan_operands(
            header=hdr, term_mask=mask, movable=mov, ref=ref_pp, payloads=payloads
        )
        src, msk = _P.plan_weight_slots({k: r for k, (_, r) in by_key.items()})
        ho, ho_params = None, ()
        if mask & _P.PLAN_CONSTRAINT:
            m, r = by_key["constraint"]
            ho, found = ((m, r, r + m.n_score_types),), {}
            for item in m.term_parameters:
                is_ft = isinstance(item, torch.Tensor) and item.is_floating_point()
                t = item if is_ft else getattr(item, "constraint_params", None)
                if isinstance(t, torch.Tensor):
                    found.setdefault(id(t), t)
            ho_params = tuple(found.values())
        ov = tuple(
            (next(i for i, t in enumerate(tail) if t is f32), f64)
            for f32, f64 in f64_ov
        )
        return cls(
            plan_op,
            term_mask=mask,
            base_flags=flags,
            shared_reach=reach,
            slot_src=torch.tensor(src, dtype=torch.int64, device=dev),
            slot_mask=torch.tensor(msk, dtype=torch.float32, device=dev),
            head_f32=head,
            tail_f32=tail,
            extra_terms=tuple(extra),
            coordinate_shape=(poses, pfa.numel() // max(1, poses), 3),
            device=dev,
            tail_f64_overrides=ov,
            higher_order_terms=ho,
            mixed_higher_order=bool(ho and (mask & ~_P.PLAN_CONSTRAINT)),
            higher_order_param_tensors=ho_params,
            ref_per_pose=ref_pp,
            ref_weight_slot=by_key["ref"][1] if "ref" in by_key else None,
            has_constraints=has_c,
            active_weight_slots=tuple(dict.fromkeys(s for s, m in zip(src, msk) if m)),
        )

    def _tensors_for_dtype(self, dtype: torch.dtype):
        if dtype == torch.float32:
            return self._head_f32, self._tail_f32
        if dtype != torch.float64:
            raise TypeError(f"WholePosePlan supports float32 or float64; got {dtype}")
        if self._head_f64 is None:
            head, tail = map(_sm._float64_parameters, (self._head_f32, self._tail_f32))
            if self._tail_f64_overrides:
                tl = list(tail)
                for i, t in self._tail_f64_overrides:
                    tl[i] = t
                tail = tuple(tl)
            self._head_f64, self._tail_f64 = head, tail
        return self._head_f64, self._tail_f64

    def __call__(
        self,
        coords: torch.Tensor,
        weights: torch.Tensor,
        *,
        frozen_offset: torch.Tensor | None = None,
        shared_block_neighbors_fn=None,
    ) -> torch.Tensor:
        self._validate(coords, weights, frozen_offset)
        if coords.is_neg():
            coords = coords.resolve_neg()
        dirty = self._constraints_dirty()
        is_dual = _any3(_is_dual, coords, weights, frozen_offset)
        is_ft = _any3(_sm._is_functorch_wrapped_tensor, coords, weights, frozen_offset)
        need_ad = _is_grad(coords) or is_dual or is_ft

        def native(w, mixed=False):
            if need_ad:
                fn = (
                    _HigherOrderWholePosePlanFunction
                    if not mixed and self._higher_order_terms is not None
                    else _WholePosePlanFunction
                )
                return fn.apply(coords, self, w, frozen_offset)[0]
            return self._run(
                coords, self._plan_weights(w, coords.dtype), frozen_offset, False
            )[0]

        if self._higher_order_terms is None or not (
            dirty or (not self._mixed_higher_order and (is_dual or is_ft))
        ):
            total = native(weights)
        elif not self._mixed_higher_order:
            total = self._eval_ho(coords, weights, frozen_offset, include_ref=True)
        else:
            msk = torch.ones_like(weights)
            for _, r0, r1 in self._higher_order_terms:
                msk[r0:r1] = 0.0
            total = native(weights * msk, True) + self._eval_ho(coords, weights)

        if not self._extra_terms:
            return total
        need_n = shared_block_neighbors_fn is not None and any(
            _has_cutoff(m) for m, _, _ in self._extra_terms
        )
        nbrs = shared_block_neighbors_fn(coords) if need_n else None
        return _weighted_term_sum(self._extra_terms, coords, weights, nbrs, total)
