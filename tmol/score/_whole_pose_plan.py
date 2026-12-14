"""Single-dispatch native WholePosePlan for fused Torch CPU/CUDA scoring."""

from __future__ import annotations

from collections import OrderedDict

import torch

from tmol.score.common._scoring_module import (
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)
from tmol_core.scoring.plan import (
    PLAN_BACKBONE,
    PLAN_CARTBONDED,
    PLAN_DUNBRACK,
    PLAN_GENBONDED,
    PLAN_HAS_OFFSET,
    PLAN_HBOND,
    PLAN_LJLK_ELEC,
    PLAN_LK_BALL,
    PLAN_SPEC_BY_CLASSNAME,
    assemble_plan_operands,
    compute_plan_mask_and_reach,
    plan_weight_slots,
)


def _c(t):
    return t.contiguous()


def _i32(t):
    return t.to(torch.int32).contiguous()


def _f_or_i32(t):
    return _c(t) if t.is_floating_point() else _i32(t)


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


class _WholePosePlanFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, coords, plan_op, plan_w, tensors, term_mask, flags, shared_reach, precise
    ):
        needs_grad = bool(ctx.needs_input_grad[0])
        c = coords.contiguous()
        outs = plan_op(
            [c, plan_w, *tensors], term_mask, flags, shared_reach, needs_grad, precise
        )
        if needs_grad:
            ctx.save_for_backward(coords, outs[1])
        return outs[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        _, grad = ctx.saved_tensors
        go = (
            grad_output.to(grad.dtype)
            if grad_output.dtype != grad.dtype
            else grad_output
        )
        return (grad * go.reshape(-1, 1, 1), None, None, None, None, None, None, None)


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
        self._vg_graphs: OrderedDict = OrderedDict()
        self._pw_cache: tuple[torch.Tensor, int, torch.dtype, torch.Tensor] | None = (
            None
        )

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
        capturing = weights.is_cuda and torch.cuda.is_current_stream_capturing()
        if not capturing:
            cached, ver = self._pw_cache, weights._version
            if (
                cached is not None
                and cached[0] is weights
                and cached[1] == ver
                and cached[2] == dtype
            ):
                return cached[3]
        pw = weights.view(-1)[self._slot_src] * self._slot_mask
        pw = (pw.to(dtype) if pw.dtype != dtype else pw).contiguous()
        if not capturing:
            self._pw_cache = (weights, ver, dtype, pw)
        return pw

    def _tensors_and_flags(
        self, dtype: torch.dtype, frozen_offset: torch.Tensor | None
    ):
        head, tail = self._tensors_for_dtype(dtype)
        if frozen_offset is None:
            return (*head, *tail), self._base_flags
        off = (
            frozen_offset.to(dtype) if frozen_offset.dtype != dtype else frozen_offset
        ).contiguous()
        return (*head, off, *tail), self._base_flags | PLAN_HAS_OFFSET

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
        dtype = coords.dtype
        if (
            use_graph
            and coords.is_cuda
            and (frozen_offset is None or not frozen_offset.is_inference())
        ):
            has_off = frozen_offset is not None
            key = (coords.shape, dtype, has_off)
            entry = self._vg_graphs.get(key)
            if entry is not None:
                self._vg_graphs.move_to_end(key)
            else:
                head, tail = self._tensors_for_dtype(dtype)
                s_coords = coords.detach().contiguous().clone()
                s_plan_w = self._plan_weights(weights, dtype).detach().clone()
                s_off = (
                    frozen_offset.detach().to(dtype).contiguous().clone()
                    if has_off
                    else None
                )
                flags = self._base_flags | (PLAN_HAS_OFFSET if has_off else 0)
                tensors = (*head, s_off, *tail) if has_off else (*head, *tail)

                def run():
                    return self._plan_op(
                        [s_coords, s_plan_w, *tensors],
                        self._term_mask,
                        flags,
                        self._shared_reach,
                        True,
                        False,
                    )

                stream = torch.cuda.Stream(device=coords.device)
                stream.wait_stream(torch.cuda.current_stream(coords.device))
                with torch.cuda.stream(stream):
                    run()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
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
            graph, s_coords, s_plan_w, s_off, s_e, s_g, state = entry
            s_coords.copy_(coords)
            if state[0] is not weights or state[1] != weights._version:
                s_plan_w.copy_(self._plan_weights(weights, dtype))
                state[0], state[1] = weights, weights._version
            if s_off is not None and (
                state[2] is not frozen_offset or state[3] != frozen_offset._version
            ):
                s_off.copy_(frozen_offset)
                state[2], state[3] = frozen_offset, frozen_offset._version
            graph.replay()
            return s_e.clone(), (s_g.clone() if copy_grad else s_g)

        tensors, flags = self._tensors_and_flags(dtype, frozen_offset)
        return self._plan_op(
            [coords.contiguous(), self._plan_weights(weights, dtype), *tensors],
            self._term_mask,
            flags,
            self._shared_reach,
            True,
            False,
        )

    @classmethod
    def try_build(  # noqa: C901
        cls,
        term_modules,
        movable_blocks: torch.Tensor | None,
        *,
        plan_op,
        is_custom_call,
    ) -> "WholePosePlan | None":
        if plan_op is None or not term_modules:
            return None
        by_key: dict[str, tuple[torch.nn.Module, int]] = {}
        extra_terms: list[tuple[torch.nn.Module, int, int]] = []
        row = 0
        for m in term_modules:
            if isinstance(m, ZeroTermPoseScoringModule):
                row += int(m.shape[0])
                continue
            n_st = getattr(m, "n_score_types", None)
            if n_st is None:
                return None
            spec = PLAN_SPEC_BY_CLASSNAME.get(getattr(m, "classname", None))
            if (
                type(m) is TermWholePoseScoringModule
                and spec is not None
                and spec.key not in by_key
                and not is_custom_call(m)
            ):
                by_key[spec.key] = (m, row)
            else:
                extra_terms.append((m, row, row + n_st))
            row += n_st

        if not ("ljlk" in by_key and "elec" in by_key):
            for solo in ("ljlk", "elec"):
                if solo in by_key:
                    m, r = by_key.pop(solo)
                    extra_terms.append((m, r, r + m.n_score_types))
        if "hbond" in by_key and by_key["hbond"][0].term_parameters[2] is None:
            m, r = by_key.pop("hbond")
            extra_terms.append((m, r, r + m.n_score_types))

        term_mask, shared_reach, n_plan = compute_plan_mask_and_reach(
            by_key, lambda k: by_key[k][0].block_neighbor_cutoff
        )
        if n_plan == 0:
            return None

        anchor = next(iter(by_key.values()))[0]
        cp = anchor.common_parameters
        coord_offset, block_offset, block_type, block_ind, pose_ind = (
            _i32(cp[0]),
            _i32(cp[2]),
            _i32(cp[3]),
            _i32(cp[4]),
            _i32(cp[5]),
        )
        device = block_type.device
        if device.type not in ("cpu", "cuda"):
            return None
        poses, blocks = int(block_type.shape[0]), int(block_type.shape[1])

        conns = next(
            (
                _i32(by_key[k][0].term_parameters[idx])
                for k, idx in (
                    ("cartbonded", 0),
                    ("dunbrack", 0),
                    ("genbonded", 0),
                    ("backbone_torsion", 1),
                )
                if k in by_key
            ),
            None,
        )
        if conns is None:
            for key in ("lk_ball", "hbond"):
                if key in by_key:
                    tp0 = by_key[key][0].term_parameters[0]
                    conns = _i32(
                        tp0
                        if isinstance(tp0, torch.Tensor)
                        else tp0.inter_residue_connections
                    )
                    break
        if conns is None:
            ports = int(by_key["ljlk"][0].term_parameters[1].shape[3])
            conns = torch.full(
                (poses, blocks, ports, 2), -1, dtype=torch.int32, device=device
            )
        else:
            ports = int(conns.shape[2])
        if ports > 12:
            return None

        if term_mask & (PLAN_LJLK_ELEC | PLAN_LK_BALL | PLAN_HBOND):
            if term_mask & PLAN_LJLK_ELEC:
                tp = by_key["ljlk"][0].term_parameters
                near_blocks, bondsep, type_n_atoms = _i32(tp[0]), _c(tp[1]), _i32(tp[2])
            else:
                src_m = by_key["lk_ball" if "lk_ball" in by_key else "hbond"][0]
                tp = src_m.term_parameters
                if isinstance(tp[0], torch.Tensor):
                    if src_m.classname == "LKBall":
                        near_blocks, bondsep, type_n_atoms = (
                            _i32(tp[20]),
                            _c(tp[21]),
                            _i32(tp[1]),
                        )
                    else:
                        near_blocks, bondsep, type_n_atoms = (
                            _i32(tp[1]),
                            _c(tp[2]),
                            _i32(tp[3]),
                        )
                else:
                    pose = tp[0]
                    near_blocks, bondsep, type_n_atoms = (
                        _i32(pose.inter_block_bondsep.near_blocks),
                        _c(pose.inter_block_bondsep.bondsep),
                        _i32(pose.packed_block_types.n_atoms),
                    )
        else:
            near_blocks = torch.empty(
                (poses, blocks, 0, 2), dtype=torch.int32, device=device
            )
            bondsep = torch.empty(
                (poses, blocks, 0, ports, ports), dtype=torch.int8, device=device
            )
            type_n_atoms = _i32(anchor._neighbor_block_type_n_atoms)

        payloads: dict[int, tuple[torch.Tensor, ...]] = {}
        try:
            if term_mask & PLAN_LJLK_ELEC:
                lj, el = (
                    by_key["ljlk"][0].term_parameters,
                    by_key["elec"][0].term_parameters,
                )
                payloads[PLAN_LJLK_ELEC] = (
                    _i32(lj[5]),
                    _i32(lj[6]),
                    _pad_dim1(_i32(lj[7]), ports, -1),
                    _i32(lj[8]),
                    _i32(lj[9]),
                    _c(lj[10]),
                    _c(lj[11]),
                    _c(el[3]),
                    _i32(el[6]),
                    _i32(el[7]),
                    _c(el[9]),
                )
            if term_mask & PLAN_LK_BALL:
                m_lk = by_key["lk_ball"][0]
                if isinstance(m_lk.term_parameters[0], torch.Tensor):
                    tp = m_lk.term_parameters
                    payloads[PLAN_LK_BALL] = (
                        _i32(tp[2]),
                        _pad_dim1(_i32(tp[3]), ports, -1),
                        _i32(tp[4]),
                        _i32(tp[5]),
                        _i32(tp[6]),
                        _i32(tp[15]),
                        _i32(tp[7]),
                        _i32(tp[8]),
                        _i32(tp[9]),
                        _i32(tp[10]),
                        _i32(tp[11]),
                        _i32(tp[12]),
                        _i32(tp[13]),
                        _i32(tp[14]),
                        _c(tp[16]),
                        _c(tp[17].reshape(-1)),
                        _c(tp[18].reshape(-1)),
                        _c(tp[19].reshape(-1)),
                        _i32(tp[26]),
                        _i32(tp[22]),
                        _i32(tp[23]),
                        _i32(tp[24]),
                        _c(tp[25]),
                        _c(tp[27]),
                    )
                else:
                    pose, hb_p, lk_p = m_lk.term_parameters[:3]
                    owner, pbt = m_lk.term_score_poses.__self__, pose.packed_block_types
                    gp = owner.ljlk_param_resolver.global_params
                    payloads[PLAN_LK_BALL] = (
                        _i32(pbt.n_conn),
                        _pad_dim1(_i32(pbt.conn_atom), ports, -1),
                        _i32(pbt.n_all_bonds),
                        _i32(pbt.all_bonds),
                        _i32(pbt.atom_all_bond_ranges),
                        _i32(hb_p.is_hydrogen),
                        _i32(hb_p.tile_n_donH),
                        _i32(hb_p.tile_n_acc),
                        _i32(hb_p.tile_donH_inds),
                        _i32(hb_p.tile_donH_hvy_inds),
                        _i32(hb_p.tile_which_donH_of_donH_hvy),
                        _i32(hb_p.tile_acc_inds),
                        _i32(hb_p.tile_acceptor_hybridization),
                        _i32(hb_p.tile_acceptor_n_attached_H),
                        _c(owner._lk_ball_water_gen_global_params),
                        _c(gp.lkb_water_tors_sp2.reshape(-1)),
                        _c(gp.lkb_water_tors_sp3.reshape(-1)),
                        _c(gp.lkb_water_tors_ring.reshape(-1)),
                        _i32(pbt.bond_separation),
                        _i32(lk_p.tile_n_polar_atoms),
                        _i32(lk_p.tile_n_occluder_atoms),
                        _i32(lk_p.tile_pol_occ_inds),
                        _c(lk_p.tile_lk_ball_params),
                        _c(owner._lk_ball_global_params),
                    )
            if term_mask & PLAN_HBOND:
                m_hb = by_key["hbond"][0]
                if isinstance(m_hb.term_parameters[0], torch.Tensor):
                    tp = m_hb.term_parameters
                    if len(tp) >= 23 and isinstance(tp[22], torch.Tensor):
                        base_inds = tp[22]
                    else:
                        from tmol.score.hbond.potentials._compiled import (
                            _gen_hbond_base_indices,
                        )

                        cp_hb = m_hb.common_parameters
                        dummy = torch.zeros(
                            (int(cp_hb[1].shape[0]), 3),
                            dtype=torch.float32,
                            device=device,
                        )
                        with torch.no_grad():
                            base_inds = _gen_hbond_base_indices(
                                dummy,
                                cp_hb[0],
                                *cp_hb[2:7],
                                tp[0],
                                *tp[3:9],
                                *tp[10:14],
                                *tp[16:18],
                            )[1]
                    payloads[PLAN_HBOND] = (
                        _i32(tp[4]),
                        _pad_dim1(_i32(tp[5]), ports, -1),
                        _i32(tp[6]),
                        _i32(tp[7]),
                        _i32(tp[8]),
                        _i32(tp[17]),
                        _i32(tp[9]),
                        _i32(tp[10]),
                        _i32(tp[11]),
                        _i32(tp[12]),
                        _i32(tp[13]),
                        _i32(tp[14]),
                        _i32(tp[15]),
                        _i32(tp[16]),
                        _c(tp[18]),
                        _c(tp[19]),
                        _c(tp[20]),
                        _i32(base_inds),
                    )
                else:
                    pose, hb_p, base_inds = m_hb.term_parameters[:3]
                    owner, pbt = m_hb.term_score_poses.__self__, pose.packed_block_types
                    pair_p, poly_p, glob_p = owner._param_tables(torch.float32)
                    payloads[PLAN_HBOND] = (
                        _i32(pbt.n_conn),
                        _pad_dim1(_i32(pbt.conn_atom), ports, -1),
                        _i32(pbt.n_all_bonds),
                        _i32(pbt.all_bonds),
                        _i32(pbt.atom_all_bond_ranges),
                        _i32(hb_p.is_hydrogen),
                        _i32(pbt.bond_separation),
                        _i32(hb_p.tile_n_donH),
                        _i32(hb_p.tile_n_acc),
                        _i32(hb_p.tile_donH_inds),
                        _i32(hb_p.tile_acc_inds),
                        _i32(hb_p.tile_donorH_type),
                        _i32(hb_p.tile_acceptor_type),
                        _i32(hb_p.tile_acceptor_hybridization),
                        _c(pair_p),
                        _c(poly_p),
                        _c(glob_p),
                        _i32(base_inds),
                    )
            for bit, key, sl in (
                (PLAN_CARTBONDED, "cartbonded", slice(2, 17)),
                (PLAN_DUNBRACK, "dunbrack", slice(2, 32)),
                (PLAN_BACKBONE, "backbone_torsion", slice(3, 13)),
            ):
                if term_mask & bit:
                    payloads[bit] = tuple(
                        _f_or_i32(t) for t in by_key[key][0].term_parameters[sl]
                    )
            if term_mask & PLAN_GENBONDED:
                payloads[PLAN_GENBONDED] = tuple(
                    _pad_dim1(_i32(t), ports, 0) if i in (5, 6) else _f_or_i32(t)
                    for i, t in enumerate(by_key["genbonded"][0].term_parameters[2:15])
                )

            atom_paths = (
                _pad_dim1(
                    _i32(
                        by_key[
                            (
                                "cartbonded"
                                if (term_mask & PLAN_CARTBONDED)
                                else "genbonded"
                            )
                        ][0].term_parameters[1]
                    ),
                    ports,
                    -1,
                )
                if term_mask & (PLAN_CARTBONDED | PLAN_GENBONDED)
                else None
            )
            atom_down = (
                _pad_dim1(
                    _i32(
                        by_key["dunbrack"][0].term_parameters[1]
                        if (term_mask & PLAN_DUNBRACK)
                        else by_key["backbone_torsion"][0].term_parameters[2]
                    ),
                    ports,
                    -1,
                )
                if term_mask & (PLAN_DUNBRACK | PLAN_BACKBONE)
                else None
            )
        except _UnsupportedPlan:
            return None
        head, tail, flags = assemble_plan_operands(
            header=(
                coord_offset,
                block_offset,
                block_type,
                conns,
                block_ind,
                pose_ind,
                near_blocks,
                bondsep,
                type_n_atoms,
            ),
            term_mask=term_mask,
            movable=_i32(movable_blocks) if movable_blocks is not None else None,
            ref=(
                _c(by_key["ref"][0].term_parameters[1].reshape(poses))
                if "ref" in by_key
                else None
            ),
            atom_paths=atom_paths,
            atom_downstream=atom_down,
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

            def _cast(seq):
                return tuple(
                    (
                        t.to(torch.float64).contiguous()
                        if t.is_floating_point() and t.dtype != torch.float64
                        else t
                    )
                    for t in seq
                )

            self._head_f64, self._tail_f64 = _cast(self._head_f32), _cast(
                self._tail_f32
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
        dtype = coords.dtype
        plan_w = self._plan_weights(weights, dtype)
        tensors, flags = self._tensors_and_flags(dtype, frozen_offset)
        coords = coords.resolve_neg()
        if torch.is_grad_enabled() and coords.requires_grad:
            total = _WholePosePlanFunction.apply(
                coords,
                self._plan_op,
                plan_w,
                tensors,
                self._term_mask,
                flags,
                self._shared_reach,
                False,
            )
        else:
            total = self._plan_op(
                [coords.contiguous(), plan_w, *tensors],
                self._term_mask,
                flags,
                self._shared_reach,
                False,
                False,
            )[0]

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
