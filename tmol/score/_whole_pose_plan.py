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
    PLAN_HAS_ATOM_PATHS,
    PLAN_HAS_DOWNSTREAM,
    PLAN_HAS_MOVABLE,
    PLAN_HAS_OFFSET,
    PLAN_HAS_REF,
    PLAN_HBOND,
    PLAN_LJLK_ELEC,
    PLAN_LK_BALL,
    PLAN_NON_PAIR_SPECS,
    PLAN_SPEC_BY_CLASSNAME,
    PLAN_WEIGHT_COUNT,
    PLAN_WEIGHT_SLOT,
)


def _c(t):
    return t.contiguous()


def _i32(t):
    return t.to(torch.int32).contiguous()


def _pad_dim1(t: torch.Tensor, width: int, fill: int) -> torch.Tensor:
    if t.shape[1] >= width:
        return t
    pad = [0] * (2 * t.ndim)
    pad[2 * (t.ndim - 2) + 1] = width - t.shape[1]
    return torch.nn.functional.pad(t, pad, value=fill).contiguous()


class _WholePosePlanFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        coords: torch.Tensor,
        plan_op,
        plan_weights: torch.Tensor,
        tensors: tuple[torch.Tensor, ...],
        term_mask: int,
        flags: int,
        shared_reach: float,
        precise: bool,
    ) -> torch.Tensor:
        needs_grad = bool(ctx.needs_input_grad[0])
        outs = plan_op(
            [coords.contiguous(), plan_weights, *tensors],
            term_mask,
            flags,
            shared_reach,
            needs_grad,
            precise,
        )
        if needs_grad:
            # Keep the resolved input so autograd checks its version before backward.
            ctx.save_for_backward(coords, outs[1])
        else:
            ctx.save_for_backward()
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
        return (
            grad * go.reshape(-1, 1, 1),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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

    def _validate_inputs(
        self,
        coords: torch.Tensor,
        weights: torch.Tensor,
        frozen_offset: torch.Tensor | None,
    ) -> None:
        if coords.device != self._device:
            raise ValueError(
                f"WholePosePlan coordinates on {coords.device}; expected {self._device}"
            )
        if weights.device != self._device:
            raise ValueError(
                f"WholePosePlan weights on {weights.device}; expected {self._device}"
            )
        if frozen_offset is not None and frozen_offset.device != self._device:
            raise ValueError(
                f"WholePosePlan offset on {frozen_offset.device}; expected {self._device}"
            )
        if coords.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"WholePosePlan requires float32 or float64 coordinates; got {coords.dtype}"
            )

    def _plan_weights(self, weights: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # Never cache or reuse a previously cached tensor during CUDA Graph
        # capture, or the captured graph freezes the weight values instead of
        # reading live weights from the Parameter buffer on replay!
        capturing = weights.is_cuda and torch.cuda.is_current_stream_capturing()
        if not capturing:
            cached = self._pw_cache
            ver = weights._version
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
        head, tail = self._tensors_for_dtype(dtype)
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
            w_ver = weights._version
            if state[0] is not weights or state[1] != w_ver:
                s_plan_w.copy_(self._plan_weights(weights, dtype))
                state[0], state[1] = weights, w_ver
            if s_off is not None:
                off_ver = frozen_offset._version
                if state[2] is not frozen_offset or state[3] != off_ver:
                    s_off.copy_(frozen_offset)
                    state[2], state[3] = frozen_offset, off_ver
            graph.replay()
            return s_e.clone(), (s_g.clone() if copy_grad else s_g)

        plan_w = self._plan_weights(weights, dtype)
        tensors = (
            (*head, frozen_offset.to(dtype).contiguous(), *tail)
            if frozen_offset is not None
            else (*head, *tail)
        )
        flags = self._base_flags | (PLAN_HAS_OFFSET if frozen_offset is not None else 0)
        return self._plan_op(
            [coords.contiguous(), plan_w, *tensors],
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
        by_name: dict[str, tuple[torch.nn.Module, int]] = {}
        extra_terms: list[tuple[torch.nn.Module, int, int]] = []
        row = 0
        for m in term_modules:
            if isinstance(m, ZeroTermPoseScoringModule):
                row += int(m.shape[0])
                continue
            n_st = getattr(m, "n_score_types", None)
            if n_st is None:
                return None
            cname = getattr(m, "classname", None)
            if (
                type(m) is TermWholePoseScoringModule
                and cname in PLAN_SPEC_BY_CLASSNAME
                and cname not in by_name
                and not is_custom_call(m)
            ):
                by_name[cname] = (m, row)
            else:
                extra_terms.append((m, row, row + n_st))
            row += n_st

        has_lj_elec = "LJLK" in by_name and "Elec" in by_name
        if not has_lj_elec:
            for solo in ("LJLK", "Elec"):
                if solo in by_name:
                    m, r = by_name.pop(solo)
                    extra_terms.append((m, r, r + m.n_score_types))
        if "HBond" in by_name and by_name["HBond"][0].term_parameters[2] is None:
            m, r = by_name.pop("HBond")
            extra_terms.append((m, r, r + m.n_score_types))

        term_mask, reaches = 0, []
        if has_lj_elec:
            term_mask |= PLAN_LJLK_ELEC
            reaches.extend(
                (
                    float(by_name["LJLK"][0].block_neighbor_cutoff),
                    float(by_name["Elec"][0].block_neighbor_cutoff),
                )
            )
        for spec in PLAN_NON_PAIR_SPECS:
            if spec.torch_classname in by_name:
                term_mask |= spec.bit
                if spec.has_reach:
                    reaches.append(
                        float(by_name[spec.torch_classname][0].block_neighbor_cutoff)
                    )
        has_ref = "Ref" in by_name
        n_plan = bin(term_mask).count("1")
        if n_plan == 0:
            return None

        anchor = next(iter(by_name.values()))[0]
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

        conns = None
        for key, idx in (
            ("CartBonded", 0),
            ("Dunbrack", 0),
            ("GenBonded", 0),
            ("BackboneTorsion", 1),
        ):
            if key in by_name:
                conns = _i32(by_name[key][0].term_parameters[idx])
                break
        if conns is None:
            for key in ("LKBall", "HBond"):
                if key in by_name:
                    tp0 = by_name[key][0].term_parameters[0]
                    conns = _i32(
                        tp0
                        if isinstance(tp0, torch.Tensor)
                        else tp0.inter_residue_connections
                    )
                    break
        if conns is None:
            ports = int(by_name["LJLK"][0].term_parameters[1].shape[3])
            conns = torch.full(
                (poses, blocks, ports, 2), -1, dtype=torch.int32, device=device
            )
        else:
            ports = int(conns.shape[2])
        if ports > 12:
            return None

        if term_mask & (PLAN_LJLK_ELEC | PLAN_LK_BALL | PLAN_HBOND):
            if has_lj_elec:
                tp = by_name["LJLK"][0].term_parameters
                near_blocks, bondsep, type_n_atoms = _i32(tp[0]), _c(tp[1]), _i32(tp[2])
            else:
                src_m = by_name["LKBall" if "LKBall" in by_name else "HBond"][0]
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

        src, msk = [0] * PLAN_WEIGHT_COUNT, [0.0] * PLAN_WEIGHT_COUNT
        for cname, (_, r0) in by_name.items():
            for off, st_name in enumerate(PLAN_SPEC_BY_CLASSNAME[cname].channels):
                slot = PLAN_WEIGHT_SLOT[st_name]
                src[slot], msk[slot] = r0 + off, 1.0

        header = [
            coord_offset,
            block_offset,
            block_type,
            conns,
            block_ind,
            pose_ind,
            near_blocks,
            bondsep,
            type_n_atoms,
        ]
        flags, tail = 0, []
        if movable_blocks is not None:
            flags |= PLAN_HAS_MOVABLE
            header.append(_i32(movable_blocks))
        if has_ref:
            flags |= PLAN_HAS_REF
            header.append(_c(by_name["Ref"][0].term_parameters[1].reshape(poses)))
        if term_mask & (PLAN_CARTBONDED | PLAN_GENBONDED):
            flags |= PLAN_HAS_ATOM_PATHS
            ap = by_name[
                "CartBonded" if (term_mask & PLAN_CARTBONDED) else "GenBonded"
            ][0].term_parameters[1]
            tail.append(_pad_dim1(_i32(ap), ports, -1))
        if term_mask & (PLAN_DUNBRACK | PLAN_BACKBONE):
            flags |= PLAN_HAS_DOWNSTREAM
            ad = (
                by_name["Dunbrack"][0].term_parameters[1]
                if (term_mask & PLAN_DUNBRACK)
                else by_name["BackboneTorsion"][0].term_parameters[2]
            )
            tail.append(_pad_dim1(_i32(ad), ports, -1))

        if term_mask & PLAN_LJLK_ELEC:
            lj, el = (
                by_name["LJLK"][0].term_parameters,
                by_name["Elec"][0].term_parameters,
            )
            tail.extend(
                [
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
                ]
            )
        if term_mask & PLAN_LK_BALL:
            m_lk = by_name["LKBall"][0]
            if isinstance(m_lk.term_parameters[0], torch.Tensor):
                tp = m_lk.term_parameters
                tail.extend(
                    [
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
                    ]
                )
            else:
                pose, hb_p, lk_p = m_lk.term_parameters[:3]
                owner, pbt = m_lk.term_score_poses.__self__, pose.packed_block_types
                gp = owner.ljlk_param_resolver.global_params
                tail.extend(
                    [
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
                    ]
                )
        if term_mask & PLAN_HBOND:
            m_hb = by_name["HBond"][0]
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
                tail.extend(
                    [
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
                    ]
                )
            else:
                pose, hb_p, base_inds = m_hb.term_parameters[:3]
                owner, pbt = m_hb.term_score_poses.__self__, pose.packed_block_types
                pair_p, poly_p, glob_p = owner._param_tables(torch.float32)
                tail.extend(
                    [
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
                    ]
                )
        for bit, key, sl in (
            (PLAN_CARTBONDED, "CartBonded", slice(2, 17)),
            (PLAN_DUNBRACK, "Dunbrack", slice(2, 32)),
            (PLAN_BACKBONE, "BackboneTorsion", slice(3, 13)),
        ):
            if term_mask & bit:
                tail.extend(
                    _c(t) if t.is_floating_point() else _i32(t)
                    for t in by_name[key][0].term_parameters[sl]
                )
        if term_mask & PLAN_GENBONDED:
            for i, t in enumerate(by_name["GenBonded"][0].term_parameters[2:15]):
                tail.append(
                    _pad_dim1(_i32(t), ports, 0)
                    if i in (5, 6)
                    else (_c(t) if t.is_floating_point() else _i32(t))
                )

        return cls(
            plan_op,
            term_mask=term_mask,
            base_flags=flags,
            shared_reach=max(reaches) if reaches else 0.0,
            slot_src=torch.tensor(src, dtype=torch.int64, device=device),
            slot_mask=torch.tensor(msk, dtype=torch.float32, device=device),
            head_f32=tuple(header),
            tail_f32=tuple(tail),
            extra_terms=tuple(extra_terms),
            device=device,
        )

    def _tensors_for_dtype(
        self, dtype: torch.dtype
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        if dtype == torch.float32:
            return self._head_f32, self._tail_f32
        if dtype != torch.float64:
            raise TypeError(f"WholePosePlan supports float32 or float64; got {dtype}")
        if self._head_f64 is None:
            self._head_f64 = tuple(
                t.to(torch.float64).contiguous() if t.is_floating_point() else t
                for t in self._head_f32
            )
            self._tail_f64 = tuple(
                (
                    t.to(torch.float64).contiguous()
                    if t.is_floating_point() and t.dtype != torch.float64
                    else t
                )
                for t in self._tail_f32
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
        head, tail = self._tensors_for_dtype(dtype)
        plan_w = self._plan_weights(weights, dtype)
        if frozen_offset is not None:
            off = (
                frozen_offset.to(dtype)
                if frozen_offset.dtype != dtype
                else frozen_offset
            ).contiguous()
            tensors, flags = (*head, off, *tail), self._base_flags | PLAN_HAS_OFFSET
        else:
            tensors, flags = (*head, *tail), self._base_flags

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
