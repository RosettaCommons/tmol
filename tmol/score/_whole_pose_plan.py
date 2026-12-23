"""Single-dispatch native WholePosePlan for fused Torch CPU/CUDA scoring."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy

import torch

from tmol.score.common._cuda_graph import capture_guard
from tmol.score.common._scoring_module import (
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
    _float64_parameters,
)
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.scoring.channels import NATIVE_SCORES
from tmol_core.scoring.plan import (
    PLAN_BONDED_BITS,
    PLAN_GENBONDED,
    PLAN_HAS_OFFSET,
    PLAN_HBOND,
    PLAN_LJLK_ELEC,
    PLAN_LK_BALL,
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


class _WholePosePlanFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coords, plan, weights, offset):
        energy, grad = plan._autograd_value_and_grad(coords, weights, offset)
        # Check in-place edits to the original view, even if the plan copied it.
        ctx.save_for_backward(coords, grad)
        return energy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        _, grad = ctx.saved_tensors
        return grad * grad_output.reshape(-1, 1, 1), None, None, None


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
        device,
    ):
        self._plan_op, self._term_mask, self._base_flags, self._shared_reach = (
            plan_op,
            term_mask,
            base_flags,
            shared_reach,
        )
        self._slot_src, self._slot_mask = slot_src, slot_mask
        self._head_f32, self._tail_f32 = head_f32, tail_f32
        self._head_f64: tuple[torch.Tensor, ...] | None = None
        self._tail_f64: tuple[torch.Tensor, ...] | None = None
        self._extra_terms, self._device = extra_terms, device
        self.precise_gradient = False
        self._reset_caches()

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
        if coords.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"WholePosePlan requires float32 or float64 coordinates; got {coords.dtype}"
            )

    def _plan_weights(self, weights: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # CUDA Graph replay must include the gather so it sees current weights.
        cacheable = not (torch.is_inference_mode_enabled() or weights.is_inference())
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
        if not torch.cuda.is_current_stream_capturing():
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
        if self._extra_terms:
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

        term_mask, shared_reach, n_plan = compute_plan_mask_and_reach(
            by_key, lambda k: by_key[k][0].block_neighbor_cutoff
        )
        if n_plan == 0:
            return None

        anchor = next(iter(by_key.values()))[0]
        cp = anchor.common_parameters
        offsets, _, first, types, block, pose = cp[:6]
        device = types.device
        conns = _i32(anchor._inter_residue_connections)
        poses, blocks, ports, _ = conns.shape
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

        payloads = {}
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
        except _UnsupportedPlan:
            return None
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
            ref=(
                by_key["ref"][0].term_parameters[1].reshape(poses).contiguous()
                if "ref" in by_key
                else None
            ),
            payloads=payloads,
        )
        src, msk = plan_weight_slots({k: r for k, (_, r) in by_key.items()})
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
            device=device,
        )

    def _tensors_for_dtype(self, dtype: torch.dtype):
        if dtype == torch.float32:
            return self._head_f32, self._tail_f32
        if dtype != torch.float64:
            raise TypeError(f"WholePosePlan supports float32 or float64; got {dtype}")
        if self._head_f64 is None:
            self._head_f64, self._tail_f64 = map(
                _float64_parameters, (self._head_f32, self._tail_f32)
            )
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
        if torch.is_grad_enabled() and coords.requires_grad:
            total = _WholePosePlanFunction.apply(coords, self, weights, frozen_offset)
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
