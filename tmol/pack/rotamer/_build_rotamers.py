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


def _needs_grad(*tensors):
    return torch.is_grad_enabled() and any(t.requires_grad for t in tensors)


def _dispatch(native_fn, ag_cls, grad_idx, args):
    fn = ag_cls.apply if _needs_grad(*(args[i] for i in grad_idx)) else native_fn
    fn(*args)


def _scatter(v, idx, shape):
    return v.new_zeros(shape.numel()).index_add(0, idx, v).view(shape)


def _clear(g, idx):
    return g.flatten().index_fill(0, idx, 0).reshape_as(g)


def _chi_g(g, act, v, shape):
    return g.new_zeros(shape.numel()).masked_scatter(act, v).view(shape)


def _seg_rows(sizes, *, total=None, shift=0):
    owner = torch.repeat_interleave(sizes, output_size=total)
    rows = torch.arange(shift, owner.numel() + shift, device=sizes.device)
    return owner, rows - (sizes.cumsum(0) - sizes)[owner]


def _packed_offsets(sizes):
    ends = sizes.cumsum(0, dtype=torch.int64)
    return torch.cat((ends.new_zeros(1), ends))


class _CopyConformerRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        src, dst, packed, source, target, count, shift = args
        ctx.save_for_backward(cc.conformer_row_indices(src, dst, packed, count, shift))
        ctx.source_shape = source.shape
        ctx.mark_dirty(target)
        cc.copy_conformer_rows(*args)
        return target

    @staticmethod
    def backward(ctx, gradient):
        src, dst = ctx.saved_tensors[0]
        gs = gradient.new_zeros(ctx.source_shape).index_add(0, src, gradient[dst])
        return None, None, None, gs, gradient.index_fill(0, dst, 0), None, None


def copy_conformer_rows(
    sizes, source_offsets, target_offsets, source_values, target_values, root_shift=0
):
    if sizes.numel() == 0:
        return
    if target_values.device.type not in _NATIVE:
        o, loc = _seg_rows(sizes, shift=root_shift)
        target_values[target_offsets[o] + loc] = source_values[source_offsets[o] + loc]
        return
    p = _packed_offsets(sizes)
    _copy_packed_rows(
        source_offsets,
        target_offsets,
        p,
        source_values,
        target_values,
        int(p[-1]),
        root_shift,
    )


def _copy_packed_rows(src, dst, packed, source, target, count, shift):
    _dispatch(
        cc.copy_conformer_rows,
        _CopyConformerRows,
        (3, 4),
        (src, dst, packed, source, target, count, shift),
    )


class _AssignChiDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        *sel, chi, kin_idx, corr, dofs = args
        ctx.save_for_backward(cc.chi_dof_indices(*sel, kin_idx, corr.shape[1]))
        ctx.chi_shape, ctx.correction_shape = chi.shape, corr.shape
        ctx.mark_dirty(dofs)
        cc.assign_chi_dofs(*args)
        return dofs

    @staticmethod
    def backward(ctx, gradient):
        (idx,) = ctx.saved_tensors
        act = idx[0] >= 0
        dst, param = idx[:, act]
        v = gradient.flatten()[dst]
        return (
            *(None,) * 4,
            _chi_g(gradient, act, v, ctx.chi_shape),
            None,
            _scatter(-v, param, ctx.correction_shape),
            _clear(gradient, dst),
        )


def assign_chi_dofs(
    types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs
):
    args = (types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs)
    if dofs.device.type not in _NATIVE:
        idx = cc.chi_dof_indices(
            *(v.cpu() for v in (*args[:4], kinematic_index)), corrections.shape[1]
        ).to(dofs.device)
        act = idx[0] >= 0
        dofs.view(-1)[idx[0, act]] = (
            chi.flatten()[act] - corrections.flatten()[idx[1, act]]
        )
        return
    _dispatch(cc.assign_chi_dofs, _AssignChiDofs, (4, 6, 7), args)


def current_conformer_copy_segments(poses, task, considered, types, offsets, selected):
    src_off = _pose_atom_layout(poses)[-1]
    n_atoms = poses.packed_block_types.n_atoms
    blocks = task.global_block_ind_for_considered_block_types[considered[selected]]
    sizes = n_atoms[types[selected]].long()
    return torch.stack((sizes, src_off[blocks], offsets[selected].long()))


def copy_current_conformer_dofs(
    poses, task, considered, types, offsets, selected, source, target
):
    if selected.numel():
        sz, so, do = current_conformer_copy_segments(
            poses, task, considered, types, offsets, selected
        )
        copy_conformer_rows(sz, so, do, source, target, root_shift=1)


def reset_opth_dofs(types, offsets, selected, chi_atoms, cache, ideal, target, flip):
    if not flip or selected.numel() == 0 or cache.nhq_downstream_kfo.shape[1] == 0:
        return
    w = cache.nhq_downstream_kfo.shape[1]
    st = types[selected]
    slots = torch.arange(w, device=target.device, dtype=torch.int32)[None, :]
    reset = (chi_atoms >= 0).any(dim=1, keepdim=True) & (
        slots < cache.nhq_downstream_count[st][:, None]
    )
    atom = torch.where(reset, cache.nhq_downstream_kfo[st], -1).long()
    valid = atom >= 0
    if valid.any():
        src = (st[:, None] * ideal.shape[1] + atom)[valid]
        dst = (offsets[selected][:, None] + atom + 1)[valid]
        target[dst] = ideal.reshape(-1, 9)[src]


def mainchain_copy_metadata(poses, task, sampler, considered, types, selected, offsets):
    pbt = poses.packed_block_types
    fps = pbt.mc_fingerprints
    dev = poses.device if poses.device.type in _NATIVE else torch.device("cpu")
    res = task.global_block_ind_for_considered_block_types[considered[selected]]
    starts = _pose_atom_layout(poses)[-1]
    meta = (
        poses.block_type_ind.reshape(-1)[res].long(),
        starts[res],
        types[selected],
        offsets[selected].long(),
        fps.source_fingerprint,
        fps.source_atom_mapping,
        fps.atom_mapping,
        _kinforest_device_indices(pbt, pbt.device),
    )
    return [v.to(dev).contiguous() for v in meta], fps.sampler_mapping[sampler]


def mainchain_row_indices(metadata, sampler, device):
    idx = cc.mainchain_row_indices(metadata, sampler).to(device)
    return idx[:, idx[0] >= 0]


class _CopyMainchainDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        ctx.save_for_backward(cc.mainchain_dof_indices(list(args[:10]), args[10]))
        ctx.source_shape = args[8].shape
        ctx.mark_dirty(args[9])
        cc.copy_mainchain_dofs(*args)
        return args[9]

    @staticmethod
    def backward(ctx, gradient):
        (idx,) = ctx.saved_tensors
        src, dst = idx[:, idx[0] >= 0]
        res = [None] * 11
        if ctx.needs_input_grad[8]:
            res[8] = _scatter(gradient.flatten()[dst], src, ctx.source_shape)
        if ctx.needs_input_grad[9]:
            res[9] = _clear(gradient, dst)
        return tuple(res)


def copy_mainchain_dofs(*args):
    src, dst, sampler = args[8], args[9], args[10]
    if dst.device.type not in _NATIVE:
        si, di = mainchain_row_indices(list(args[:8]), sampler, dst.device)
        m = src[si]
        dst[di] = torch.where(torch.isfinite(m), m, dst[di])
        return
    _dispatch(cc.copy_mainchain_dofs, _CopyMainchainDofs, (8, 9), args)


class _ChiCorrectionCoordinateGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coords, indices, weights):
        ctx.save_for_backward(coords, indices, weights)
        return cc.chi_correction_derivatives(indices, coords, weights, coords, False)[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, direction):
        coords, idx, w = ctx.saved_tensors
        gc, gw = cc.chi_correction_derivatives(
            idx, coords, w, direction.contiguous(), True
        )
        return gc, None, gw


class _CorrectChiDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        *sel, chi, coords, chi_atoms, kin_idx, dofs = args
        ctx.save_for_backward(
            coords, cc.chi_correction_indices([*sel, chi_atoms, kin_idx])
        )
        ctx.chi_shape = chi.shape
        ctx.mark_dirty(dofs)
        cc.correct_chi_dofs(*args)
        return dofs

    @staticmethod
    def backward(ctx, gradient):
        coords, idx = ctx.saved_tensors
        res = [None] * 9
        if ctx.needs_input_grad[4]:
            act = idx[0] >= 0
            res[4] = _chi_g(
                gradient, act, gradient.flatten()[idx[0, act]], ctx.chi_shape
            )
        if ctx.needs_input_grad[5]:
            res[5] = _ChiCorrectionCoordinateGradient.apply(
                coords, idx, gradient.contiguous()
            )
        if ctx.needs_input_grad[8]:
            res[8] = gradient
        return tuple(res)


def correct_chi_dofs(
    types, offsets, conformers, atoms, chi, coords, chi_atoms, kinematic_index, dofs
):
    args = (
        types,
        offsets,
        conformers,
        atoms,
        chi,
        coords,
        chi_atoms,
        kinematic_index,
        dofs,
    )
    if dofs.device.type not in _NATIVE:
        from tmol.numeric import coord_dihedrals

        idx = cc.chi_correction_indices(
            [v.cpu() for v in (*args[:4], chi_atoms, kinematic_index)]
        )
        act = idx[0] >= 0
        if act.any():
            meas = coord_dihedrals(
                *coords.detach().cpu()[idx[1:, act]].double(),
                output_dtype=torch.float64,
            )
            delta = (chi.detach().cpu().flatten()[act].double() - meas + torch.pi) % (
                2 * torch.pi
            ) - torch.pi
            dofs.view(-1).index_add_(
                0,
                idx[0, act].to(dofs.device),
                delta.to(device=dofs.device, dtype=dofs.dtype),
            )
        return
    _dispatch(cc.correct_chi_dofs, _CorrectChiDofs, (4, 5, 8), args)


def _pbt_cached(pbt, name, build):
    if not hasattr(pbt, name):
        with torch.inference_mode(False), torch.no_grad():
            object.__setattr__(pbt, name, build())
    return getattr(pbt, name)


def _build_ring_chi_phi_c_corrections(pbt):
    return _pbt_cached(
        pbt,
        "_ring_chi_phi_c_corrections",
        lambda: torch.as_tensor(
            _chi.ring_chi_phi_c_corrections(pbt.active_block_types, pbt.max_n_atoms),
            device=pbt.device,
        ),
    )


def _kinforest_device_indices(pbt, device):
    return _pbt_cached(
        pbt,
        "_kinforest_device_indices",
        lambda: torch.as_tensor(
            pbt.rotamer_kinforest.kinforest_idx, dtype=torch.int64, device=device
        ),
    )


def _chi4_and_kfo_device_tables(pbt, device):
    return _pbt_cached(
        pbt,
        "_chi4_kfo_device_tables",
        lambda: (
            torch.as_tensor(
                _chi.chi4_by_defining_atom(pbt.active_block_types, pbt.max_n_atoms),
                device=device,
            ).to(torch.int64),
            _kinforest_device_indices(pbt, device),
        ),
    )


_ROTAMER_KINFOREST_DEVICE_TABLES = WeakIdentityLRU(capacity=32)


def _rotamer_kinforest_device_tables(pbt: PackedBlockTypes, device: torch.device):
    rk = pbt.rotamer_kinforest

    def build():
        with torch.inference_mode(False), torch.no_grad():

            def up(a):
                return torch.from_numpy(numpy.asarray(a, dtype=numpy.int32)).to(
                    device, non_blocking=True
                )

            return (
                up(
                    numpy.stack(
                        [getattr(rk, n).reshape(-1) for n in _cl.KINFOREST_FIELDS],
                        axis=1,
                    )
                ),
                up(rk.nodes).reshape(-1),
                up(rk.scans).reshape(-1),
                up(rk.gens),
                *(int(a.shape[1]) for a in (rk.id, rk.nodes, rk.scans)),
            )

    if device.type == "cpu":
        return build()
    fields = tuple(getattr(rk, n) for n in _cl.KINFOREST_FIELDS)
    entry = _ROTAMER_KINFOREST_DEVICE_TABLES.get_or_create_many(
        (pbt, rk, *fields, rk.nodes, rk.scans, rk.gens), device, build
    )
    if device.type == "cuda":
        stream = torch.cuda.current_stream(device)
        for item in entry[:4]:
            item.record_stream(stream)
    return entry


def _compact_conformer_forest_device(
    pbt: PackedBlockTypes,
    conf_block_type_ind,
    n_atoms_for_conf,
    starts,
    block_offset_for_conf,
    total: int,
    device: torch.device,
    *,
    return_ideal_indices: bool = False,
):
    rows, _, _, _, stride, _, _ = _rotamer_kinforest_device_tables(pbt, device)
    out = torch.empty(
        (total + 1, len(_cl.KINFOREST_FIELDS)), dtype=torch.int32, device=device
    )
    out[0].zero_()
    out[0, :1].fill_(-1)
    if total == 0:
        c = out.transpose(0, 1)
        return (
            (c, torch.empty((0,), dtype=torch.int64, device=device))
            if return_ideal_indices
            else c
        )
    src = torch.repeat_interleave(
        conf_block_type_ind * stride - starts, n_atoms_for_conf, output_size=total
    )
    src.add_(torch.arange(total, dtype=torch.int64, device=device))
    torch.index_select(rows, 0, src, out=out[1:])

    def expand(v):
        return torch.repeat_interleave(v.int(), n_atoms_for_conf, output_size=total)

    off = expand(starts)
    out[1:, 0].add_(
        off if block_offset_for_conf is starts else expand(block_offset_for_conf)
    )
    off.add_(1)
    out[1:, 2:].add_(off.unsqueeze(1))
    out.select(1, 2).index_fill_(0, torch.where(n_atoms_for_conf > 0, starts + 1, 0), 0)
    c = out.transpose(0, 1)
    return (c, src) if return_ideal_indices else c


def _prepare_conformer_layout_device(
    pbt: PackedBlockTypes,
    bt_for_conf,
    coordinate_offsets=None,
    *,
    use_host_scans: bool = False,
):
    dev, n_conf = bt_for_conf.device, int(bt_for_conf.shape[0])
    n32 = pbt.n_atoms[bt_for_conf].to(torch.int32)
    n64 = n32.to(torch.int64)
    ends = n64.cumsum(0)
    offs = ends - n64
    total_t = ends[-1:] if n_conf else ends.new_zeros((1,))
    if use_host_scans:
        total = int(total_t[0])
    else:
        _, n_flat, s_flat, gens_t, _, sn, ss = _rotamer_kinforest_device_tables(
            pbt, dev
        )
        n_gens, bounds = int(gens_t.shape[1]), gens_t[bt_for_conf]
        summary = torch.cat(
            (total_t, bounds.sum(0, dtype=torch.int64).reshape(-1))
        ).cpu()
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
        host = _cl.construct_conformer_scans(
            pbt.rotamer_kinforest, bt_for_conf.to(torch.int32).numpy(), offs.numpy()
        )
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
            seg, loc = expand(0, nc, n_cnt, sn, n_flat)
            nodes = torch.where(loc != 0, loc + offs.int()[seg % n_conf], loc)
        if s_cnt:
            seg, loc = expand(
                1, bt_arr[1:, :, 1] - bt_arr[:-1, :, 1], s_cnt, ss, s_flat
            )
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


def _construct_scans_for_conformers(
    pbt, block_type_ind_for_conf, n_atoms_for_conf, n_atoms_offset_for_conf
):
    return _cl.construct_conformer_scans(
        pbt.rotamer_kinforest, block_type_ind_for_conf, n_atoms_offset_for_conf
    )


def _construct_kinforest_for_conformers(
    pbt,
    conf_block_type_ind,
    n_atoms_total,
    n_atoms_for_conf,
    block_offset_for_conf,
    device,
):
    c = _cl.compact_conformer_forest(
        pbt.rotamer_kinforest,
        pbt.max_n_atoms,
        conf_block_type_ind,
        n_atoms_total,
        n_atoms_for_conf.cpu().numpy(),
        block_offset_for_conf,
    )
    return KinForest(*torch.from_numpy(c).to(device, non_blocking=True).unbind(0))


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
    pbt = poses.packed_block_types
    safe_bt, n_atoms, ends, starts = _pose_atom_layout(poses)
    total = int(ends[-1]) if ends.numel() else 0
    per_pose = poses.max_n_pose_atoms * torch.arange(
        poses.coords.shape[0], dtype=torch.int64, device=poses.device
    ).unsqueeze(1)
    orig_off = (poses.block_coord_offset.to(torch.int64) + per_pose).reshape(-1)
    forest = _compact_conformer_forest_device(
        pbt,
        safe_bt,
        n_atoms,
        starts,
        orig_off,
        total,
        poses.device,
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
        sizes = [s[1].numel() for s in conformer_samples]
        total = _cm.validate_conformer_counts([], sizes, counts.shape[1])
        wide = counts.long()
        merged, ends, offs = _cm.conformer_merge_prefixes(wide)
        choices = torch.arange(counts.shape[1], device=dev)
        valid = [
            _cm.conformer_rows_are_ordered(s[1], wide[i], ends[i], choices)
            for i, s in enumerate(conformer_samples)
        ]
        totals = wide.sum(1)
        lo, hi = (wide.amin(1), wide.amax(1)) if counts.shape[1] else (totals, totals)
        _cm.validate_conformer_counts(
            torch.stack((totals, lo, hi, torch.stack(valid)), 1).tolist(),
            sizes,
            counts.shape[1],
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
    return (
        counts,
        samplers,
        cons,
        [samplers == i for i in range(len(conformer_samples))],
        dests,
    )


def _to_i32(x, device):
    if not isinstance(x, torch.Tensor):
        arr = numpy.asarray(x, dtype=numpy.int32)
        x = torch.from_numpy(arr if arr.flags.writeable else arr.copy())
    return x.to(device, dtype=torch.int32, non_blocking=device.type != "cpu")


def _scan_tensors(device, nodes, scans, gens):
    return (
        _to_i32(nodes, device),
        _to_i32(scans, device),
        _to_i32(gens, torch.device("cpu")),
    )


def _prepare_forward_kin(device, rot_kf, nodes, scans, gens, forest_t=None):
    kf_raw = (
        forest_t.transpose(0, 1).contiguous()
        if forest_t is not None
        else torch.stack([getattr(rot_kf, f) for f in _cl.KINFOREST_FIELDS], 1).to(
            device
        )
    )
    return (
        *_scan_tensors(device, nodes, scans, gens),
        torch.nn.Parameter(kf_raw, requires_grad=False),
        rot_kf.id[1:].to(torch.int64),
    )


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

    *fwd, kf_stack, kf_id = (
        _prepare_forward_kin(pbt.device, rot_kinforest, nodes, scans, gens)
        if _prepared is None
        else _prepared
    )
    grad = _needs_grad(rot_dofs_kto)
    if grad:
        from tmol_core.kinematics.scan_ordering import scan_ordering_from_forward

        bwd = scan_ordering_from_forward(
            rot_kinforest.parent.cpu().numpy(),
            *(
                v.cpu().numpy() if isinstance(v, torch.Tensor) else v
                for v in (nodes, scans, gens)
            ),
        ).backward
        kto = _forward_kin_op(
            rot_dofs_kto,
            *fwd,
            *_scan_tensors(pbt.device, bwd.nodes, bwd.scans, bwd.gens),
            kf_stack,
        )
    else:
        kto = _forward_with_ht_op(rot_dofs_kto, *fwd, kf_stack)[0]
    shape = (n_atoms_total, 3)
    if _prepared is not None and not grad and kf_id.numel() == n_atoms_total:
        out = torch.empty(shape, dtype=torch.float32, device=pbt.device)
        out.index_copy_(0, kf_id, kto[1:])
        return out
    out = torch.zeros(shape, dtype=torch.float32, device=pbt.device)
    out[kf_id] = kto[1:]
    return out


def _get_rotamer_origin_data(task: SetPackerTask, gbt_for_rot):
    shape, gbt = task.per_block_orig_block_type.shape, gbt_for_rot.long()
    poses = task.cons_bt_pose[gbt].long()
    blocks = task.cons_bt_block[gbt].int()
    counts = poses.new_zeros(shape[0] * shape[1])
    counts.scatter_add_(0, poses * shape[1] + blocks, torch.ones_like(poses))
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
    samplers, orig_pose = tuple(task.conformer_samplers), pose_stack
    if pose_stack.coords.dtype != torch.float32:
        pose_stack = attr.evolve(pose_stack, coords=pose_stack.coords.to(torch.float32))
    pbt = pose_stack.packed_block_types
    if _annotation_plan is None:
        _annotate_everything(chem_db, samplers, pbt)
    else:
        _annotation_plan._restore_annotations(pose_stack, task, chem_db)
    _, samples = _cm.run_conformer_samplers(
        samplers, pose_stack, task, copy_counts=lambda c: c.clone()
    )
    if _needs_grad(pose_stack.coords) and any(
        "chi_for_rotamers" in s[2] and s[2]["chi_for_rotamers"].numel() for s in samples
    ):
        raise NotImplementedError(
            "Chi-conformer construction requires inverse-kinematics coordinate "
            "derivatives, which are not implemented. Current-only conformers "
            "support coordinate derivatives; sampled-angle gradients require "
            "fixed input coordinates."
        )
    corr_groups = _corr.correlated_groups_from_sample_dicts(task, samples)
    _s._check_task_sample_budget(task, samples)
    cons, built_by, dests = _merge_conformer_samples(samples)[2:]
    gbt = cons.to(dtype=torch.int64, device=pbt.device)
    types = task.cons_bt_block_type[gbt].long()
    sizes, offs, total, forest_t, *scans, ideal_idx = _prepare_conformer_layout_device(
        pbt, types, use_host_scans=pbt.device.type == "cpu"
    )
    kin = (KinForest(*forest_t.unbind(0)), *scans)
    prep = _prepare_forward_kin(pbt.device, *kin, forest_t=forest_t)
    orig_kf, orig_dofs = _measure_pose_dofs(pose_stack)
    dofs = torch.empty((total + 1, 9), dtype=torch.float32, device=pbt.device)
    dofs[0].zero_()
    ideal = pbt.rotamer_kinforest.dofs_ideal.reshape(-1, 9)
    if (
        not _needs_grad(ideal)
        and ideal.dtype == torch.float32
        and ideal.device == pbt.device
    ):
        torch.index_select(ideal, 0, ideal_idx, out=dofs[1:])
    else:
        dofs[1:] = ideal[ideal_idx].to(dtype=torch.float32, device=pbt.device)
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

    def fold(d):
        return _calculate_rotamer_coords(pbt, total, *kin, d, _prepared=prep)

    if chi_samples:
        trial = dofs.clone() if _needs_grad(dofs) else dofs
        coords = fold(trial)
        tables = _chi4_and_kfo_device_tables(pbt, dofs.device)
        for inds, sd in chi_samples:
            correct_chi_dofs(
                types,
                offs,
                inds,
                sd["chi_defining_atom_for_rotamer"],
                sd["chi_for_rotamers"],
                coords,
                *tables,
                dofs,
            )
        del coords, trial
    coords_out = fold(dofs)
    origins = _get_rotamer_origin_data(task, gbt)
    if copied:
        c = torch.cat(copied)
        p, b = origins.pose_for_rot[c], origins.block_ind_for_rot[c]
        src = (
            pose_stack.block_coord_offset[p, b].long() + p * pose_stack.max_n_pose_atoms
        )
        copy_conformer_rows(
            sizes[c].long(), src, offs[c], pose_stack.coords.reshape(-1, 3), coords_out
        )
    max_rots = (
        cons.numel()
        if origins.n_rots_for_pose.numel() == 1
        else torch.max(origins.n_rots_for_pose).item()
    )
    return orig_pose, RotamerSet(
        **origins._asdict(),
        max_n_rots_per_pose=max_rots,
        block_type_ind_for_rot=types,
        coord_offset_for_rot=offs.to(torch.int32),
        coords=coords_out,
        correlated_groups=corr_groups,
    )
