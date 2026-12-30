"""PyTorch rotamer building, conformer execution kernels, and autograd wrappers."""

from __future__ import annotations

from functools import reduce
from typing import Any

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.kinematics._kinematics import KinForest
from tmol.pack.rotamer import _conformer_compiled as cc, _samplers as _s
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.types._array import NDArray
from tmol.types._torch import Tensor
from tmol.utility._device import _check_same_device
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.chemical import ChemicalDatabase
from tmol_core.pack import (
    chi as _chi,
    conformer_layout as _cl,
    conformer_merge as _cm,
    correlation as _corr,
)
from tmol_core.pack.fingerprint import prepare_sampler_fingerprints
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.task import SetPackerTask
from tmol_core.pose.pose_stack import PoseStack

ConformerSample = tuple[Tensor[torch.int32][:], Tensor[torch.int32][:], dict[str, Any]]
_NATIVE = ("cpu", "cuda")
_ROTAMER_KINFOREST_DEVICE_TABLES = WeakIdentityLRU(capacity=32)


def _needs_grad(*ts):
    return torch.is_grad_enabled() and any(t.requires_grad for t in ts)


def _seg_rows(sizes, *, total=None, shift=0):
    owner = torch.repeat_interleave(sizes, output_size=total)
    rows = torch.arange(shift, owner.numel() + shift, device=sizes.device)
    return owner, rows - (sizes.cumsum(0) - sizes)[owner]


def _packed_offsets(sizes):
    ends = sizes.cumsum(0, dtype=torch.int64)
    return torch.cat((ends.new_zeros(1), ends))


def _scatter(g, shape, mask, values):
    return g.new_zeros(shape.numel()).masked_scatter(mask, values).view(shape)


def _add_flat(ref, shape, idx, values):
    return ref.new_zeros(shape.numel()).index_add(0, idx, values).view(shape)


class _ChiCorrectionCoordinateGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coords, indices, weights):
        ctx.save_for_backward(coords, indices, weights)
        return cc.chi_correction_derivatives(indices, coords, weights, coords, False)[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, direction):
        coords, idx, w = ctx.saved_tensors
        d = direction.contiguous()
        gc, gw = cc.chi_correction_derivatives(idx, coords, w, d, True)
        return gc, None, gw


class _ConformerOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, *args):
        ctx.op = op
        if op == 0:
            src, dst, packed, source, _t, count, shift = args
            saved = (cc.conformer_row_indices(src, dst, packed, count, shift),)
            ctx.shapes, dirty, fn = (source.shape,), 4, cc.copy_conformer_rows
        elif op == 1:
            *sel, chi, kin_idx, corr, _dofs = args
            saved = (cc.chi_dof_indices(*sel, kin_idx, corr.shape[1]),)
            ctx.shapes, dirty, fn = (chi.shape, corr.shape), 7, cc.assign_chi_dofs
        elif op == 2:
            saved = (cc.mainchain_dof_indices(list(args[:10]), args[10]),)
            ctx.shapes, dirty, fn = (args[8].shape,), 9, cc.copy_mainchain_dofs
        else:
            *sel, chi, coords, chi_atoms, kin_idx, _dofs = args
            saved = (coords, cc.chi_correction_indices([*sel, chi_atoms, kin_idx]))
            ctx.shapes, dirty, fn = (chi.shape,), 8, cc.correct_chi_dofs
        ctx.save_for_backward(*saved)
        ctx.mark_dirty(args[dirty])
        fn(*args)
        return args[dirty]

    @staticmethod
    def backward(ctx, g):
        op = ctx.op
        if op == 0:
            src, dst = ctx.saved_tensors[0]
            gs = g.new_zeros(ctx.shapes[0]).index_add(0, src, g[dst])
            return (*(None,) * 4, gs, g.index_fill(0, dst, 0), None, None)
        if op == 1:
            (idx,) = ctx.saved_tensors
            gf, act = g.flatten(), idx[0] >= 0
            dst, param = idx[:, act]
            v = gf[dst]
            gc = _scatter(g, ctx.shapes[0], act, v)
            gr = _add_flat(v, ctx.shapes[1], param, -v)
            return (*(None,) * 5, gc, None, gr, gf.index_fill(0, dst, 0).reshape_as(g))
        if op == 2:
            (idx,), res, need = ctx.saved_tensors, [None] * 12, ctx.needs_input_grad
            if need[9] or need[10]:
                gf, (src, dst) = g.flatten(), idx[:, idx[0] >= 0]
                if need[9]:
                    res[9] = _add_flat(g, ctx.shapes[0], src, gf[dst])
                if need[10]:
                    res[10] = gf.index_fill(0, dst, 0).reshape_as(g)
            return tuple(res)
        (coords, idx), res, need = ctx.saved_tensors, [None] * 10, ctx.needs_input_grad
        if need[5]:
            act = idx[0] >= 0
            res[5] = _scatter(g, ctx.shapes[0], act, g.flatten()[idx[0, act]])
        if need[6]:
            res[6] = _ChiCorrectionCoordinateGradient.apply(coords, idx, g.contiguous())
        if need[9]:
            res[9] = g
        return tuple(res)


def _dispatch(fn, op, grad_idx, args):
    if _needs_grad(*(args[i] for i in grad_idx)):
        _ConformerOp.apply(op, *args)
    else:
        fn(*args)


def copy_conformer_rows(
    sizes, source_offsets, target_offsets, source_values, target_values, root_shift=0
):
    if not sizes.numel():
        return
    if target_values.device.type not in _NATIVE:
        o, loc = _seg_rows(sizes, shift=root_shift)
        target_values[target_offsets[o] + loc] = source_values[source_offsets[o] + loc]
        return
    p = _packed_offsets(sizes)
    a = (source_offsets, target_offsets, p, source_values, target_values)
    _copy_packed_rows(*a, int(p[-1]), root_shift)


def _copy_packed_rows(src, dst, packed, source, target, count, shift):
    args = (src, dst, packed, source, target, count, shift)
    _dispatch(cc.copy_conformer_rows, 0, (3, 4), args)


def assign_chi_dofs(
    types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs
):
    args = (types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs)
    if dofs.device.type not in _NATIVE:
        cpu_in = (v.cpu() for v in (*args[:4], kinematic_index))
        idx = cc.chi_dof_indices(*cpu_in, corrections.shape[1]).to(dofs.device)
        act = idx[0] >= 0
        dofs.view(-1)[idx[0, act]] = (
            chi.flatten()[act] - corrections.flatten()[idx[1, act]]
        )
        return
    _dispatch(cc.assign_chi_dofs, 1, (4, 6, 7), args)


def current_conformer_copy_segments(poses, task, considered, types, offsets, selected):
    src_off = _pose_atom_layout(poses)[-1]
    blocks = task.global_block_ind_for_considered_block_types[considered[selected]]
    sizes = poses.packed_block_types.n_atoms[types[selected]].long()
    return torch.stack((sizes, src_off[blocks], offsets[selected].long()))


def copy_current_conformer_dofs(
    poses, task, considered, types, offsets, selected, source, target
):
    if selected.numel():
        segs = current_conformer_copy_segments(
            poses, task, considered, types, offsets, selected
        )
        copy_conformer_rows(*segs, source, target, root_shift=1)


def reset_opth_dofs(types, offsets, selected, chi_atoms, cache, ideal, target, flip):
    if not flip or not selected.numel() or not (w := cache.nhq_downstream_kfo.shape[1]):
        return
    st = types[selected]
    slots = torch.arange(w, device=target.device, dtype=torch.int32)[None, :]
    in_b = slots < cache.nhq_downstream_count[st][:, None]
    keep = (chi_atoms >= 0).any(dim=1, keepdim=True) & in_b
    atom = torch.where(keep, cache.nhq_downstream_kfo[st], -1).long()
    if (valid := atom >= 0).any():
        src = (st[:, None] * ideal.shape[1] + atom)[valid]
        dst = (offsets[selected][:, None] + atom + 1)[valid]
        target[dst] = ideal.reshape(-1, 9)[src]


def mainchain_copy_metadata(poses, task, sampler, considered, types, selected, offsets):
    pbt, dev = poses.packed_block_types, poses.device
    fps = pbt.mc_fingerprints
    tgt = dev if dev.type in _NATIVE else torch.device("cpu")
    res = task.global_block_ind_for_considered_block_types[considered[selected]]
    meta = (
        poses.block_type_ind.reshape(-1)[res].long(),
        _pose_atom_layout(poses)[-1][res],
        types[selected],
        offsets[selected].long(),
        fps.source_fingerprint,
        fps.source_atom_mapping,
        fps.atom_mapping,
        _kinforest_device_indices(pbt, pbt.device),
    )
    return [v.to(tgt).contiguous() for v in meta], fps.sampler_mapping[sampler]


def mainchain_row_indices(metadata, sampler, device):
    idx = cc.mainchain_row_indices(metadata, sampler).to(device)
    return idx[:, idx[0] >= 0]


def copy_mainchain_dofs(*args):
    src, dst, sampler = args[8], args[9], args[10]
    if dst.device.type not in _NATIVE:
        si, di = mainchain_row_indices(list(args[:8]), sampler, dst.device)
        m = src[si]
        dst[di] = torch.where(torch.isfinite(m), m, dst[di])
        return
    _dispatch(cc.copy_mainchain_dofs, 2, (8, 9), args)


def correct_chi_dofs(
    types, offsets, conformers, atoms, chi, coords, chi_atoms, kinematic_index, dofs
):
    head = (types, offsets, conformers, atoms)
    args = (*head, chi, coords, chi_atoms, kinematic_index, dofs)
    if dofs.device.type not in _NATIVE:
        from tmol.numeric import coord_dihedrals

        ci = [v.cpu() for v in (*head, chi_atoms, kinematic_index)]
        idx = cc.chi_correction_indices(ci)
        if (act := idx[0] >= 0).any():
            pts = coords.detach().cpu()[idx[1:, act]].double()
            meas = coord_dihedrals(*pts, output_dtype=torch.float64)
            diff = chi.detach().cpu().flatten()[act].double() - meas + torch.pi
            delta = (diff % (2 * torch.pi) - torch.pi).to(dofs.device, dofs.dtype)
            dofs.view(-1).index_add_(0, idx[0, act].to(dofs.device), delta)
        return
    _dispatch(cc.correct_chi_dofs, 3, (4, 5, 8), args)


def _pbt_cached(pbt, name, build):
    if not hasattr(pbt, name):
        with torch.inference_mode(False), torch.no_grad():
            object.__setattr__(pbt, name, build())
    return getattr(pbt, name)


def _build_ring_chi_phi_c_corrections(pbt):
    def build():
        c = _chi.ring_chi_phi_c_corrections(pbt.active_block_types, pbt.max_n_atoms)
        return torch.as_tensor(c, device=pbt.device)

    return _pbt_cached(pbt, "_ring_chi_phi_c_corrections", build)


def _kinforest_device_indices(pbt, device):
    def build():
        idx = pbt.rotamer_kinforest.kinforest_idx
        return torch.as_tensor(idx, dtype=torch.int64, device=device)

    return _pbt_cached(pbt, "_kinforest_device_indices", build)


def _chi4_and_kfo_device_tables(pbt, device):
    def build():
        c4 = _chi.chi4_by_defining_atom(pbt.active_block_types, pbt.max_n_atoms)
        t = torch.as_tensor(c4, device=device).to(torch.int64)
        return t, _kinforest_device_indices(pbt, device)

    return _pbt_cached(pbt, "_chi4_kfo_device_tables", build)


def _rotamer_kinforest_device_tables(pbt, device):
    rk = pbt.rotamer_kinforest
    flds = tuple(getattr(rk, n) for n in _cl.KINFOREST_FIELDS)

    def build():
        with torch.inference_mode(False), torch.no_grad():
            rows = numpy.stack([a.reshape(-1) for a in flds], axis=1)
            arrs = (rows, rk.nodes.reshape(-1), rk.scans.reshape(-1), rk.gens)
            ts = [
                torch.from_numpy(numpy.asarray(a, numpy.int32)).to(
                    device, non_blocking=True
                )
                for a in arrs
            ]
            return (*ts, rk.id.shape[1], rk.nodes.shape[1], rk.scans.shape[1])

    if device.type == "cpu":
        return build()
    keys = (pbt, rk, *flds, rk.nodes, rk.scans, rk.gens)
    entry = _ROTAMER_KINFOREST_DEVICE_TABLES.get_or_create_many(keys, device, build)
    if device.type == "cuda":
        st = torch.cuda.current_stream(device)
        for item in entry[:4]:
            item.record_stream(st)
    return entry


def _compact_conformer_forest_device(
    pbt, conf_bt, n_atoms, starts, blk_off, total, device, *, return_ideal_indices=False
):
    rows, _, _, _, stride, _, _ = _rotamer_kinforest_device_tables(pbt, device)
    nf = len(_cl.KINFOREST_FIELDS)
    out = torch.empty((total + 1, nf), dtype=torch.int32, device=device)
    out[0].zero_()
    out[0, :1].fill_(-1)
    if total == 0:
        c = out.transpose(0, 1)
        empty = torch.empty((0,), dtype=torch.int64, device=device)
        return (c, empty) if return_ideal_indices else c

    def _rep(x):
        return torch.repeat_interleave(x, n_atoms, output_size=total)

    src = _rep(conf_bt * stride - starts)
    src.add_(torch.arange(total, dtype=torch.int64, device=device))
    torch.index_select(rows, 0, src, out=out[1:])
    off = _rep(starts.int())
    out[1:, 0].add_(off if blk_off is starts else _rep(blk_off.int()))
    out[1:, 2:].add_(off.add_(1).unsqueeze(1))
    out.select(1, 2).index_fill_(0, torch.where(n_atoms > 0, starts + 1, 0), 0)
    c = out.transpose(0, 1)
    return (c, src) if return_ideal_indices else c


def _prepare_conformer_layout_device(
    pbt, bt_for_conf, coordinate_offsets=None, *, use_host_scans=False
):
    dev, n_conf = bt_for_conf.device, int(bt_for_conf.shape[0])
    n32 = pbt.n_atoms[bt_for_conf].to(torch.int32)
    n64 = n32.to(torch.int64)
    ends = n64.cumsum(0)
    offs, total_t = ends - n64, (ends[-1:] if n_conf else ends.new_zeros((1,)))
    if use_host_scans:
        total = int(total_t[0])
    else:
        _, nf, sf, gens_t, _, sn, ss = _rotamer_kinforest_device_tables(pbt, dev)
        n_gens, bounds = int(gens_t.shape[1]), gens_t[bt_for_conf]
        bsum = bounds.sum(0, dtype=torch.int64).reshape(-1)
        summary = torch.cat((total_t, bsum)).cpu()
        total, gens_cpu = int(summary[0]), summary[1:].view(n_gens, 2).to(torch.int32)
    if total >= numpy.iinfo(numpy.int32).max:
        raise ValueError(
            "Conformer atoms exceed 32-bit index capacity; reduce the sampling budget"
        )
    coord_off = offs if coordinate_offsets is None else coordinate_offsets
    forest, ideal_idx = _compact_conformer_forest_device(
        pbt, bt_for_conf, n64, offs, coord_off, total, dev, return_ideal_indices=True
    )
    if use_host_scans:
        bt_np = bt_for_conf.to(torch.int32).numpy()
        host = _cl.construct_conformer_scans(pbt.rotamer_kinforest, bt_np, offs.numpy())
        return n32, offs, total, forest, *map(torch.from_numpy, host), ideal_idx
    nodes = scans = bt_for_conf.new_empty((0,), dtype=torch.int32)
    if n_conf and n_gens > 1:
        n_cnt, s_cnt = gens_cpu[-1].tolist()
        bt_arr = bounds.transpose(0, 1).contiguous().long()
        nc = bt_arr[1:, :, 0] - bt_arr[:-1, :, 0]

        def expand(ax, counts, tot, stride, table):
            seg, loc = _seg_rows(counts.reshape(-1), total=tot)
            st = bt_arr[:-1, :, ax].reshape(-1)[seg]
            return seg, table[bt_for_conf[seg % n_conf] * stride + st + loc]

        if n_cnt:
            seg, loc = expand(0, nc, n_cnt, sn, nf)
            nodes = torch.where(loc != 0, loc + offs.int()[seg % n_conf], loc)
        if s_cnt:
            sc = bt_arr[1:, :, 1] - bt_arr[:-1, :, 1]
            seg, loc = expand(1, sc, s_cnt, ss, sf)
            scans = loc + (nc.cumsum(1) - nc).int().reshape(-1)[seg]
    return n32, offs, total, forest, nodes, scans, gens_cpu, ideal_idx


def _annotate_restype(
    restype: RefinedResidueType, samplers, chem_db: ChemicalDatabase
) -> None:
    _s._construct_single_residue_kinforest(restype)
    _s._annotate_residue_type_with_sampler_fingerprints(restype, samplers, chem_db)


def _annotate_packed_block_types(pbt: PackedBlockTypes) -> None:
    _s._coalesce_single_residue_kinforests(pbt)
    _s._find_unique_fingerprints(pbt)


def _annotate_everything(
    chem_db: ChemicalDatabase, samplers, pbt: PackedBlockTypes
) -> None:
    keyed = (
        _s.DunbrackChiSampler,
        _s.OptHSampler,
        _s.NaChiRotamerSampler,
        _s.ConjugatedChiSampler,
    )
    prepare_sampler_fingerprints(
        pbt, samplers, chem_db, keyed_types=keyed, annotate_samplers=True
    )


def _construct_scans_for_conformers(pbt, bt_for_conf, _n_atoms, offsets):
    return _cl.construct_conformer_scans(pbt.rotamer_kinforest, bt_for_conf, offsets)


def _construct_kinforest_for_conformers(pbt, conf_bt, n_total, n_atoms, blk_off, dev):
    rk, na = pbt.rotamer_kinforest, n_atoms.cpu().numpy()
    c = _cl.compact_conformer_forest(rk, pbt.max_n_atoms, conf_bt, n_total, na, blk_off)
    return KinForest(*torch.from_numpy(c).to(dev, non_blocking=True).unbind(0))


def _measure_dofs_from_orig_coords(coords, kinforest: KinForest):
    kf_coords = coords.view(-1, 3)[kinforest.id.to(torch.int64)]
    kf_coords[0, :] = 0
    return kinforest.inverse(kf_coords)


def _pose_atom_layout(poses):
    types = poses.block_type_ind.reshape(-1).long()
    safe = types.clamp_min(0)
    counts = torch.where(types >= 0, poses.packed_block_types.n_atoms[safe].long(), 0)
    ends = counts.cumsum(0)
    return safe, counts, ends, ends - counts


def _measure_pose_dofs(poses: PoseStack):
    pbt, dev = poses.packed_block_types, poses.device
    safe_bt, n_atoms, ends, starts = _pose_atom_layout(poses)
    total = int(ends[-1]) if ends.numel() else 0
    ar = torch.arange(poses.coords.shape[0], dtype=torch.int64, device=dev)
    orig_off = (
        poses.block_coord_offset.to(torch.int64) + poses.max_n_pose_atoms * ar[:, None]
    ).reshape(-1)
    forest = _compact_conformer_forest_device(
        pbt, safe_bt, n_atoms, starts, orig_off, total, dev
    )
    kf = KinForest(*forest.contiguous().unbind(0))
    return kf, _measure_dofs_from_orig_coords(poses.coords, kf)


def _merge_conformer_samples(conformer_samples: list[ConformerSample]):
    dev = _cm.validate_conformer_samples(conformer_samples, (torch.int32, torch.int64))
    if dev.type == "cpu":
        p = _cm.prepare_conformer_merge(conformer_samples)
        counts, samplers, cons = map(
            torch.from_numpy, (p.counts, p.sampler, p.considered)
        )
        dests = [torch.from_numpy(v) for v in p.destinations]
    else:
        counts = torch.stack([s[0] for s in conformer_samples])
        sizes, n_c = [s[1].numel() for s in conformer_samples], counts.shape[1]
        total = _cm.validate_conformer_counts([], sizes, n_c)
        wide = counts.long()
        merged, ends, offs = _cm.conformer_merge_prefixes(wide)
        choices = torch.arange(n_c, device=dev)
        valid = [
            _cm.conformer_rows_are_ordered(s[1], wide[i], ends[i], choices)
            for i, s in enumerate(conformer_samples)
        ]
        totals = wide.sum(1)
        lo, hi = (wide.amin(1), wide.amax(1)) if n_c else (totals, totals)
        _cm.validate_conformer_counts(
            torch.stack((totals, lo, hi, torch.stack(valid)), 1).tolist(), sizes, n_c
        )
        dt = reduce(torch.promote_types, (s[1].dtype for s in conformer_samples))
        samplers = torch.empty(total, dtype=torch.int64, device=dev)
        cons, dests = torch.empty(total, dtype=dt, device=dev), []
        for i, s in enumerate(conformer_samples):
            inds = s[1].long()
            dst = _cm.conformer_destinations(
                offs[i], inds, torch.arange(inds.numel(), device=dev)
            )
            samplers.index_fill_(0, dst, i)
            cons[dst] = inds.to(dt)
            dests.append(dst)
        counts = merged.to(counts.dtype)
    masks = [samplers == i for i in range(len(conformer_samples))]
    return counts, samplers, cons, masks, dests


def _scan_tensors(device, nodes, scans, gens):
    out = []
    for x, d in ((nodes, device), (scans, device), (gens, torch.device("cpu"))):
        if not isinstance(x, torch.Tensor):
            arr = numpy.asarray(x, dtype=numpy.int32)
            x = torch.from_numpy(arr if arr.flags.writeable else arr.copy())
        out.append(x.to(d, dtype=torch.int32, non_blocking=d.type != "cpu"))
    return tuple(out)


def _prepare_forward_kin(device, rot_kf, nodes, scans, gens, forest_t=None):
    if forest_t is not None:
        kf_raw = forest_t.transpose(0, 1).contiguous()
    else:
        kf_raw = torch.stack([getattr(rot_kf, f) for f in _cl.KINFOREST_FIELDS], 1).to(
            device
        )
    kf_param = torch.nn.Parameter(kf_raw, requires_grad=False)
    return (*_scan_tensors(device, nodes, scans, gens), kf_param, rot_kf.id[1:].long())


def _calculate_rotamer_coords(
    pbt: PackedBlockTypes,
    n_atoms_total: int,
    rot_kinforest: KinForest,
    nodes: NDArray[numpy.int32][:] | Tensor[torch.int32][:],
    scans: NDArray[numpy.int32][:] | Tensor[torch.int32][:],
    gens: NDArray[numpy.int32][:] | Tensor[torch.int32][:],
    rot_dofs_kto: Tensor[torch.float32][:, 9],
    *,
    _prepared=None,
) -> Tensor[torch.float32][:, 3]:
    from tmol.kinematics.compiled._compiled_ops import (
        _forward_kin_op,
        _forward_with_ht_op,
    )

    dev, was_prepared = pbt.device, _prepared is not None
    *fwd, kf_stack, kf_id = (
        _prepared
        if was_prepared
        else _prepare_forward_kin(dev, rot_kinforest, nodes, scans, gens)
    )
    grad = _needs_grad(rot_dofs_kto)
    if grad:
        from tmol_core.kinematics.scan_ordering import scan_ordering_from_forward

        host = (
            v.cpu().numpy() if isinstance(v, torch.Tensor) else v
            for v in (nodes, scans, gens)
        )
        bwd = scan_ordering_from_forward(
            rot_kinforest.parent.cpu().numpy(), *host
        ).backward
        kto = _forward_kin_op(
            rot_dofs_kto,
            *fwd,
            *_scan_tensors(dev, bwd.nodes, bwd.scans, bwd.gens),
            kf_stack,
        )
    else:
        kto = _forward_with_ht_op(rot_dofs_kto, *fwd, kf_stack)[0]
    shape = (n_atoms_total, 3)
    if was_prepared and not grad and kf_id.numel() == n_atoms_total:
        return torch.empty(shape, dtype=torch.float32, device=dev).index_copy_(
            0, kf_id, kto[1:]
        )
    out = torch.zeros(shape, dtype=torch.float32, device=dev)
    out[kf_id] = kto[1:]
    return out


def _get_rotamer_origin_data(task, gbt_for_rot):
    shape, gbt = task.per_block_orig_block_type.shape, gbt_for_rot.long()
    poses, blocks = task.cons_bt_pose[gbt].long(), task.cons_bt_block[gbt].int()
    counts = poses.new_zeros(shape[0] * shape[1]).scatter_add_(
        0, poses * shape[1] + blocks, torch.ones_like(poses)
    )
    return _cm.ConformerOrigins(
        *_cm.conformer_origin_prefixes(counts, shape), poses, blocks
    )


def build_rotamers(
    pose_stack: PoseStack,
    task: SetPackerTask,
    chem_db: ChemicalDatabase,
    *,
    _annotation_plan: Any = None,
) -> tuple[PoseStack, RotamerSet]:
    """Build coordinates and indexing for every task-allowed conformer."""
    _check_same_device(("pose_stack", pose_stack), ("task", task))
    samplers, orig_pose, f32 = tuple(task.conformer_samplers), pose_stack, torch.float32
    if pose_stack.coords.dtype != f32:
        pose_stack = attr.evolve(pose_stack, coords=pose_stack.coords.to(f32))
    pbt = pose_stack.packed_block_types
    dev = pbt.device
    if _annotation_plan is None:
        _annotate_everything(chem_db, samplers, pbt)
    else:
        _annotation_plan._restore_annotations(pose_stack, task, chem_db)
    _, samples = _cm.run_conformer_samplers(
        samplers, pose_stack, task, copy_counts=torch.Tensor.clone
    )
    if _needs_grad(pose_stack.coords) and any(
        "chi_for_rotamers" in s[2] and s[2]["chi_for_rotamers"].numel() for s in samples
    ):
        raise NotImplementedError(
            "Chi-conformer construction requires inverse-kinematics coordinate derivatives, which "
            "are not implemented. Current-only conformers support coordinate derivatives; "
            "sampled-angle gradients require fixed input coordinates."
        )
    corr_groups = _corr.correlated_groups_from_sample_dicts(task, samples)
    _s._check_task_sample_budget(task, samples)
    cons, built_by, dests = _merge_conformer_samples(samples)[2:]
    gbt = cons.to(dtype=torch.int64, device=dev)
    types = task.cons_bt_block_type[gbt].long()
    sizes, offs, total, forest_t, *scans, ideal_idx = _prepare_conformer_layout_device(
        pbt, types, use_host_scans=dev.type == "cpu"
    )
    kin = (KinForest(*forest_t.unbind(0)), *scans)
    prep = _prepare_forward_kin(dev, *kin, forest_t=forest_t)
    orig_kf, orig_dofs = _measure_pose_dofs(pose_stack)
    dofs = torch.empty((total + 1, 9), dtype=f32, device=dev)
    dofs[0].zero_()
    ideal = pbt.rotamer_kinforest.dofs_ideal.reshape(-1, 9)
    if not _needs_grad(ideal) and ideal.dtype == f32 and ideal.device == dev:
        torch.index_select(ideal, 0, ideal_idx, out=dofs[1:])
    else:
        dofs[1:] = ideal[ideal_idx].to(dtype=f32, device=dev)
    inputs = (pose_stack, task, orig_kf, orig_dofs, gbt, types, offs)
    chi_samples, copied = [], []
    for sampler, mask, inds, samp in zip(
        samplers, built_by, dests, samples, strict=True
    ):
        sampler.fill_dofs_for_samples(*inputs, mask, inds, *samp, dofs)
        sd = samp[2]
        if "chi_for_rotamers" in sd and sd["chi_for_rotamers"].shape[0]:
            chi_samples.append((inds, sd))
        if sd.get("copy_input_coordinates", False):
            copied.append(inds)
    if chi_samples:
        trial = dofs.clone() if _needs_grad(dofs) else dofs
        coords = _calculate_rotamer_coords(pbt, total, *kin, trial, _prepared=prep)
        tables = _chi4_and_kfo_device_tables(pbt, dev)
        for inds, sd in chi_samples:
            ca, cv = sd["chi_defining_atom_for_rotamer"], sd["chi_for_rotamers"]
            correct_chi_dofs(types, offs, inds, ca, cv, coords, *tables, dofs)
        del coords, trial
    coords_out = _calculate_rotamer_coords(pbt, total, *kin, dofs, _prepared=prep)
    origins = _get_rotamer_origin_data(task, gbt)
    if copied:
        c = torch.cat(copied)
        p, b = origins.pose_for_rot[c], origins.block_ind_for_rot[c]
        src = (
            pose_stack.block_coord_offset[p, b].long() + p * pose_stack.max_n_pose_atoms
        )
        flat = pose_stack.coords.reshape(-1, 3)
        copy_conformer_rows(sizes[c].long(), src, offs[c], flat, coords_out)
    n_pose = origins.n_rots_for_pose
    max_rots = cons.numel() if n_pose.numel() == 1 else torch.max(n_pose).item()
    return orig_pose, RotamerSet(
        **origins._asdict(),
        max_n_rots_per_pose=max_rots,
        block_type_ind_for_rot=types,
        coord_offset_for_rot=offs.to(torch.int32),
        coords=coords_out,
        correlated_groups=corr_groups,
    )
