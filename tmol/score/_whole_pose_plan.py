"""Single-dispatch native WholePosePlan for fused Torch CPU/CUDA scoring."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from copy import copy
import math

import torch

from tmol.score import _score_function as _sf
from tmol.score.common import _scoring_module as _sm
from tmol.score.common._cuda_graph import capture_guard, in_capture_guard
from tmol.score.common._scoring_module import (
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.scoring import plan as _P
from tmol_core.scoring.channels import NATIVE_SCORES

_F = torch.nn.functional
_has_ad = _sm._has_forward_ad_or_functorch
_F_DTYPES = (torch.float32, torch.float64)
_CONSTRAINT_OPS = (
    "harmonic harmonic_angle harmonic_coordinate "
    "bounded circularharmonic coordinate_flatbottom"
).split()


def _i32(t):
    return t.int().contiguous()


def _f_or_i32(t):
    return t.contiguous() if t.is_floating_point() else _i32(t)


def _any_tensor(fn, *ts):
    return any(t is not None and fn(t) for t in ts)


def _lru_put(cache: OrderedDict, key, val, limit: int = 4):
    cache[key] = val
    while len(cache) > limit:
        cache.popitem(last=False)
    return val


class _UnsupportedPlan(Exception):
    pass


def _pad_at(arrs, specs, width: int) -> tuple[torch.Tensor, ...]:
    out = list(arrs)
    for i, fill in specs:
        if (delta := width - (t := out[i]).shape[1]) < 0:
            raise _UnsupportedPlan()
        if delta:
            pad = [0] * (2 * t.ndim)
            pad[2 * (t.ndim - 2) + 1] = delta
            out[i] = _F.pad(t, pad, value=fill).contiguous()
    return tuple(out)


def _weighted_term_sum(
    terms, coords, weights, nbrs=None, total=None, *, reshape_w=False
):
    for m, r0, r1 in terms:
        s = m(coords, nbrs) if nbrs is not None and _sf._has_cutoff(m) else m(coords)
        w = weights[r0:r1].reshape(-1, 1) if reshape_w else weights[r0:r1]
        term = (s * (w.to(s.dtype) if w.dtype != s.dtype else w)).sum(dim=0)
        total = term if total is None else total + term
    return total


def _flat_c(t):
    return t.flatten().contiguous()


def _build_payloads(by_key, mask: int, ports: int, pre: dict) -> dict:
    pl, cg = dict(pre), torch.Tensor.contiguous
    if mask & _P.PLAN_LJLK_ELEC:
        p = _P.ljlk_elec_payload(
            by_key["ljlk"][0].term_parameters, by_key["elec"][0].term_parameters
        )
        pl[_P.PLAN_LJLK_ELEC] = _pad_at(map(_f_or_i32, p), ((2, -1),), ports)
    if mask & _P.PLAN_LK_BALL:
        raw = _P.lk_ball_payload(
            by_key["lk_ball"][0].term_parameters,
            index=_i32,
            real=cg,
            torsion=_flat_c,
        )
        pl[_P.PLAN_LK_BALL] = _pad_at(raw, ((1, -1),), ports)
    if mask & _P.PLAN_HBOND:
        raw = _P.hbond_payload(
            by_key["hbond"][0].term_parameters, index=_i32, real=cg, polynomial=cg
        )
        pl[_P.PLAN_HBOND] = _pad_at(raw, ((1, -1),), ports)
    for key, bit in _P.PLAN_BONDED_BITS.items():
        if mask & bit:
            m = by_key[key][0]
            p = getattr(m, "_plan_parameters", m.term_parameters)
            ps = p[1 + NATIVE_SCORES[key].connection_index : m._movable_blocks_slot]
            sp = ((0, -1), (6, 0), (7, 0)) if bit == _P.PLAN_GENBONDED else ((0, -1),)
            pl[bit] = _pad_at((_i32(ps[0]), *map(_f_or_i32, ps[1:])), sp, ports)
    if mask & _P.PLAN_DISULFIDE:
        m = by_key["disulfide"][0]
        p = m.term_parameters[1 : m._movable_blocks_slot]
        arrs = (_i32(p[1]), p[0].to(torch.bool).contiguous(), p[2].contiguous())
        pl[_P.PLAN_DISULFIDE] = _pad_at(arrs, ((0, -1), (1, 0)), ports)
    if mask & _P.PLAN_METAL:
        m = by_key["metal"][0]
        ps = m.term_parameters[1 : m._movable_blocks_slot]
        mpad = ((0, -1), (1, -1), (2, -2), (3, -1), (4, 0), (7, -1), (8, 0))
        pl[_P.PLAN_METAL] = _pad_at(map(_f_or_i32, ps), mpad, ports)
    return pl


@_sm._reusable_setup
def _na_torsion_payload(mod, dev):
    if len(p := mod.term_parameters) != 25:
        return None
    v0, v1 = float(p[23]), float(p[24])
    if not (math.isfinite(v0) and v0 > 0 and math.isfinite(v1) and v1 > 0):
        return None
    pp = [
        _i32(p[i]) if i % 2 else p[i].to(torch.bool).contiguous() for i in range(1, 8)
    ]
    s32, s64 = (torch.tensor((v0, v1), dtype=dt, device=dev) for dt in _F_DTYPES)
    return (*pp, *(t.contiguous() for t in p[8:23]), s32), s64


def _stock_constraint_opcode(fn) -> int | None:
    from tmol.score._standard_terms import ConstraintEnergyTerm as C

    if (
        getattr(fn, "__self__", None) is C
        and (f := getattr(fn, "__func__", None)) is not None
    ):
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
        z = (torch.empty(s, dtype=i32, device=dev) for s in ((0,), (0,), (0, 4)))
        return (*z, torch.empty((0, 0), dtype=torch.float32, device=dev))
    if plan is None or (ps := cs.constraint_params).dtype != torch.float32:
        return None
    if ps.requires_grad or _has_ad(ps):
        return None
    ops, bounded = torch.empty((int(cs.n_constraints),), dtype=i32, device=dev), []
    for fn, rows in plan.groups:
        op = _stock_constraint_opcode(fn)
        if op is None or ps.shape[1] < getattr(fn, "_tmol_constraint_parameters", 0):
            return None
        # Preserve Torch eager's float32 cutoff ub + 0.5 * sd and rswitch**2 for fp64 coords.
        ops[rows] = 6 if op == 3 else op
        if op == 3:
            bounded.append(rows)
    pd = ps.to(device=dev).contiguous()
    if bounded:
        pd = _F.pad(pd, (0, 6 - pd.shape[1])) if pd.shape[1] < 6 else pd.clone()
        for rows in bounded:
            pd[rows, 4] = pd[rows, 1] + 0.5 * pd[rows, 2]
            pd[rows, 5] = pd[rows, 3] * pd[rows, 3]
        pd = pd.contiguous()
    return ops, _i32(cs.constraint_atoms[:, 0, 0].to(dev)), _i32(plan.atoms.to(dev)), pd


def _eval_plan_weight_tangent(plan, coords, gw) -> torch.Tensor:
    c_ad = _sm._is_functorch_wrapped_tensor(coords) or _sf._is_grad(coords)
    dt, ho = coords.dtype, bool(plan._higher_order_terms)
    if not (_has_ad(gw) or _sf._is_grad(gw)):
        return plan._eval_native(coords, gw, None, need_ad=c_ad, ho=ho)
    dw, slots = gw.reshape(-1), plan._active_weight_slots
    if slots is None:
        m, src = plan._slot_mask, plan._slot_src
        slots = tuple(dict.fromkeys(int(src[i]) for i in range(m.numel()) if m[i]))
    if not slots:
        return (dw.to(dt).sum() * 0).expand(coords.shape[0])
    total = None
    for i in slots:
        u = torch.zeros(dw.numel(), dtype=dt, device=coords.device)
        u[i] = 1.0
        pw = None if c_ad else (u[plan._slot_src] * plan._slot_mask).to(dt).contiguous()
        ch = plan._eval_native(
            coords, u.reshape(gw.shape), None, need_ad=c_ad, ho=ho, pw=pw
        )
        term = dw[i].to(ch.dtype) * ch
        total = term if total is None else total + term
    return total


def _combine_plan_jvp_tangents(plan, coords, tc, gw, go):
    if gw is not None:
        tw = _eval_plan_weight_tangent(plan, coords, gw)
        tc = tw if tc is None else tc + tw
    if go is not None:
        tc = go.to(coords.dtype) if tc is None else tc + go.to(coords.dtype)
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


def _setup_plan_ctx(ctx, inputs, output, *, higher_order: bool) -> None:
    coords, plan, weights, _ = inputs
    ctx.plan = plan
    ctx.mark_non_differentiable(grad := output[1])
    # Check in-place edits to the original views, even if the plan copied them.
    extra = plan._higher_order_param_tensors if higher_order else ()
    ctx.save_for_backward(coords, grad, weights, *extra)
    ctx.save_for_forward(coords, grad, *((weights,) if higher_order else ()))


class _WholePosePlanFunction(torch.autograd.Function):
    @staticmethod
    def forward(coords, plan, weights, offset):
        if coords.is_cuda:
            return tuple(plan._vg(coords, weights, offset, auto=True, copy_grad=True))
        return tuple(plan._run(coords, weights, offset, True))

    @staticmethod
    def setup_context(ctx, inputs, output):
        _setup_plan_ctx(ctx, inputs, output, higher_order=False)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out, _):
        return ctx.saved_tensors[1] * grad_out.reshape(-1, 1, 1), None, None, None

    @staticmethod
    def jvp(ctx, gc, _, gw, go):
        coords, grad = ctx.saved_for_forward
        tc = None if gc is None else (grad * gc).sum(dim=(1, 2))
        return _combine_plan_jvp_tangents(ctx.plan, coords, tc, gw, go)


class _HigherOrderWholePosePlanFunction(_WholePosePlanFunction):
    """WholePosePlan autograd bridge preserving create_graph=True for analytic terms."""

    @staticmethod
    def setup_context(ctx, inputs, output):
        _setup_plan_ctx(ctx, inputs, output, higher_order=True)

    @staticmethod
    def backward(ctx, grad_out, _):
        coords, grad, weights = ctx.saved_tensors[:3]
        p = ctx.plan
        if not (p._has_constraints or p._mixed_higher_order):
            return torch.zeros_like(coords), None, None, None
        g_u = grad
        if torch.is_grad_enabled() and p._has_constraints:
            if (g_c := _constraint_gradient(p, coords, weights)) is not None:
                g_u = (grad - g_c.detach()) + g_c if p._mixed_higher_order else g_c
            elif not p._mixed_higher_order:
                return torch.zeros_like(coords), None, None, None
        return g_u * grad_out.reshape(-1, 1, 1), None, None, None

    @staticmethod
    def jvp(ctx, gc, _, gw, go):
        coords, grad, weights = ctx.saved_for_forward
        tc = None if gc is None else (grad * gc).sum(dim=(1, 2))
        if gc is not None and ctx.plan._has_constraints:
            gcd, jvp_c = gc.detach(), None
            if _sm._is_functorch_wrapped_tensor(coords):
                _, jvp_c = torch.func.jvp(
                    lambda y: ctx.plan._eval_ho(y, weights), (coords,), (gcd,)
                )
            elif _sf._is_grad(coords):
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
        aws = active_weight_slots
        self._active_weight_slots = None if aws is None else tuple(aws)
        self._head_f32, self._tail_f32 = head_f32, tail_f32
        self._tail_f64_overrides = tuple(tail_f64_overrides)
        self._head_f64 = self._tail_f64 = None
        self._coordinate_shape, self._extra_terms = coordinate_shape, extra_terms
        self._device, self._higher_order_terms = device, higher_order_terms
        self._mixed_higher_order = mixed_higher_order
        self._higher_order_param_tensors = tuple(higher_order_param_tensors)
        self._constraint_param_snapshots = tuple(
            _sf._constraint_snapshot(item)
            for m, _, _ in (higher_order_terms or ())
            for item in m.term_parameters
            if isinstance(getattr(item, "constraint_params", None), torch.Tensor)
        )
        self._ref_per_pose, self._ref_weight_slot = ref_per_pose, ref_weight_slot
        self._has_constraints, self.precise_gradient = has_constraints, False
        self._reset_caches()

    def _constraints_dirty(self) -> bool:
        snaps = self._constraint_param_snapshots
        return bool(snaps) and _sf._constraint_snapshots_changed(snaps, check_ad=True)

    def _eval_ho(self, coords, weights, frozen_offset=None, *, include_ref=False):
        if self._has_constraints:
            ho = self._higher_order_terms
            total = _weighted_term_sum(ho, coords, weights, reshape_w=True)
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
            for part in self._tensors_for_dtype(dtype):
                yield from part

    def _validate(self, coords, weights, frozen_offset) -> None:
        d = self._device
        if coords is not None and coords.device != d:
            raise ValueError(
                f"WholePosePlan coordinates on {coords.device}; expected {d}"
            )
        if weights is not None and weights.device != d:
            raise ValueError(f"WholePosePlan weights on {weights.device}; expected {d}")
        if frozen_offset is not None and frozen_offset.device != d:
            raise ValueError(
                f"WholePosePlan offset on {frozen_offset.device}; expected {d}"
            )
        if coords.shape != self._coordinate_shape:
            sh, exp = tuple(coords.shape), self._coordinate_shape
            raise ValueError(f"WholePosePlan coordinate shape {sh}; expected {exp}")
        if coords.dtype not in _F_DTYPES:
            msg = "WholePosePlan requires float32 or float64 coordinates; got "
            raise TypeError(f"{msg}{coords.dtype}")

    def _plan_weights(self, weights: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # CUDA Graph replay must include the gather so it sees current weights.
        cacheable = not (
            torch.is_inference_mode_enabled()
            or weights.is_inference()
            or _has_ad(weights)
            or (weights.is_cuda and _sf._is_cuda_capturing(weights.device))
        )
        if cacheable:
            c, ver = self._pw_cache, weights._version
            if c is not None and c[0] is weights and c[1] == ver and c[2] == dtype:
                return c[3]
        pw = (weights.view(-1)[self._slot_src] * self._slot_mask).to(dtype).contiguous()
        if cacheable:
            self._pw_cache = (weights, ver, dtype, pw)
        return pw

    def _run(self, coords, weights, offset, compute_grad, *, plan_w=None):
        head, tail = self._tensors_for_dtype(coords.dtype)
        pw = self._plan_weights(weights, coords.dtype) if plan_w is None else plan_w
        flags, ins = self._base_flags, [coords.contiguous(), pw, *head]
        if offset is not None:
            ins.append(offset.to(coords.dtype).contiguous())
            flags |= _P.PLAN_HAS_OFFSET
        ins.extend(tail)
        prec = compute_grad and self.precise_gradient
        return self._plan_op(
            ins, self._term_mask, flags, self._shared_reach, compute_grad, prec
        )

    def _eval_native(self, coords, w, off, *, need_ad, ho=True, pw=None):
        if not need_ad:
            return self._run(coords, w, off, False, plan_w=pw)[0]
        use_ho = ho and self._higher_order_terms is not None
        fn = _HigherOrderWholePosePlanFunction if use_ho else _WholePosePlanFunction
        return fn.apply(coords, self, w, off)[0]

    def _capture_vg(self, coords, weights, off, key):
        dt, dev = coords.dtype, coords.device
        sc = coords.detach().contiguous().clone()
        spw = self._plan_weights(weights, dt).detach().clone()
        so = None if off is None else off.detach().to(dt).contiguous().clone()
        stream, cur = torch.cuda.Stream(device=dev), torch.cuda.current_stream(dev)
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            self._run(sc, weights, so, True, plan_w=spw)
            g = torch.cuda.CUDAGraph()
            with capture_guard():
                with torch.cuda.graph(
                    g, stream=stream, capture_error_mode="thread_local"
                ):
                    se, sg = self._run(sc, weights, so, True, plan_w=spw)
        cur.wait_stream(stream)
        st = [weights, weights._version, off, -1 if off is None else off._version]
        return _lru_put(self._vg_graphs, key, (g, sc, spw, so, se, sg, st))

    def _vg(self, coords, weights, off, *, auto, copy_grad):
        if (
            not coords.is_cuda
            or torch.is_inference_mode_enabled()
            or _any_tensor(torch.Tensor.is_inference, coords, weights, off)
            or _any_tensor(_has_ad, coords, weights, off)
        ):
            return self._run(coords, weights, off, True)
        dev = coords.device
        same = dev.index == torch.cuda.current_device()
        with nullcontext() if same else torch.cuda.device(dev):
            if not (torch.cuda.is_current_stream_capturing() or in_capture_guard()):
                os = None if off is None else off.shape
                key = (coords.shape, coords.dtype, os, self.precise_gradient)
                entry = None
                if (last := self._last_vg) is not None and last[0] == key:
                    entry = last[1]
                elif (
                    not auto or self._ag_hits.pop(key, False) or key in self._vg_graphs
                ):
                    with torch.no_grad():
                        if (entry := self._vg_graphs.get(key)) is not None:
                            self._vg_graphs.move_to_end(key)
                        else:
                            entry = self._capture_vg(coords, weights, off, key)
                    self._last_vg = (key, entry)
                else:
                    _lru_put(self._ag_hits, key, True)
                if entry is not None:
                    with torch.no_grad():
                        return self._replay_vg(entry, coords, weights, off, copy_grad)
        return self._run(coords, weights, off, True)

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
        return self._run(coords, weights, frozen_offset, True)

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
        pre, f64_ov, has_c = {}, (), False
        if by_key:
            adev = next(iter(by_key.values()))[0].common_parameters[3].device
            if "na_torsion" in by_key:
                if (b := _na_torsion_payload(by_key["na_torsion"][0], adev)) is None:
                    demote("na_torsion")
                else:
                    pre[_P.PLAN_NA_TORSION], f64_ov = b[0], ((b[0][-1], b[1]),)
            if "constraint" in by_key:
                if (b := _constraint_payload(by_key["constraint"][0], adev)) is None:
                    demote("constraint")
                else:
                    pre[_P.PLAN_CONSTRAINT], has_c = b, b[0].numel() > 0

        mask, reach, n_plan = _P.compute_plan_mask_and_reach(
            by_key, lambda k: by_key[k][0].block_neighbor_cutoff
        )
        if n_plan == 0:
            return None
        mods = [m for m, _ in by_key.values()]
        offs, pfa, first, types, blk, pose = (anchor := mods[0]).common_parameters[:6]
        dev = types.device
        csrc = next(
            (c for m in mods if (c := m._inter_residue_connections) is not None), None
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
            sep = next(s for m in mods if (s := m._inter_block_bondsep) is not None)
            if sep.bondsep.shape[3:] != (ports, ports):
                return None
        else:
            sep = InterBlockBondsep.empty(poses, blocks, ports, dev, n_slots=0)
        try:
            payloads = _build_payloads(by_key, mask, ports, pre)
        except _UnsupportedPlan:
            return None
        ref_pp = None
        if "ref" in by_key:
            ref_pp = by_key["ref"][0].term_parameters[1].reshape(poses).contiguous()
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
            (next(i for i, t in enumerate(tail) if t is a), b) for a, b in f64_ov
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
        fwd_ad = (
            _has_ad(coords)
            or (weights is not None and _has_ad(weights))
            or (frozen_offset is not None and _has_ad(frozen_offset))
        )
        need_ad = _sf._is_grad(coords) or fwd_ad
        if self._higher_order_terms is None or not (
            dirty or (not self._mixed_higher_order and fwd_ad)
        ):
            total = self._eval_native(coords, weights, frozen_offset, need_ad=need_ad)
        elif not self._mixed_higher_order:
            total = self._eval_ho(coords, weights, frozen_offset, include_ref=True)
        else:
            msk = torch.ones_like(weights)
            for _, r0, r1 in self._higher_order_terms:
                msk[r0:r1] = 0.0
            total = self._eval_native(
                coords, weights * msk, frozen_offset, need_ad=need_ad, ho=False
            ) + self._eval_ho(coords, weights)

        if not self._extra_terms:
            return total
        need_n = shared_block_neighbors_fn is not None and any(
            _sf._has_cutoff(m) for m, _, _ in self._extra_terms
        )
        nbrs = shared_block_neighbors_fn(coords) if need_n else None
        return _weighted_term_sum(self._extra_terms, coords, weights, nbrs, total)
