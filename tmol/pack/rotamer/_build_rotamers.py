"""PyTorch rotamer building, conformer execution kernels, and autograd wrappers."""

from __future__ import annotations

from typing import Any

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol_core.chemical import ChemicalDatabase
from tmol.kinematics._kinematics import KinForest
from tmol.pack.rotamer._samplers import (
    ChiSampler,
    ConjugatedChiSampler,
    DunbrackChiSampler,
    NaChiRotamerSampler,
    OptHSampler,
    _annotate_residue_type_with_sampler_fingerprints,
    _check_task_sample_budget,
    _coalesce_single_residue_kinforests,
    _construct_single_residue_kinforest,
    _find_unique_fingerprints,
)
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pack.fingerprint import prepare_sampler_fingerprints
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._array import NDArray
from tmol.types._torch import Tensor
from tmol.utility._device import _check_same_device
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.pack.chi import (
    chi4_by_defining_atom,
    ring_chi_phi_c_corrections,
)
from tmol_core.pack.conformer_layout import (
    KINFOREST_FIELDS,
    compact_conformer_forest,
    construct_conformer_scans,
)
from tmol_core.pack.conformer_merge import (
    conformer_destinations,
    conformer_merge_prefixes,
    ConformerOrigins,
    conformer_origin_prefixes,
    conformer_rows_are_ordered,
    prepare_conformer_merge,
    run_conformer_samplers,
    validate_conformer_counts,
    validate_conformer_samples,
)
from tmol_core.pack.correlation import (
    correlated_groups_from_sample_dicts as _correlated_groups_for_samples,
)
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.task import SetPackerTask

ConformerSample = tuple[Tensor[torch.int32][:], Tensor[torch.int32][:], dict[str, Any]]


def _get_compiled():
    from . import _conformer_compiled

    return _conformer_compiled


# ---------------------------------------------------------------------------
# Conformer DOF execution + Torch autograd wrappers
# ---------------------------------------------------------------------------


def _dispatch_inplace(native_fn, autograd_cls, grad_tensors, *args):
    op = (
        autograd_cls.apply
        if torch.is_grad_enabled() and any(t.requires_grad for t in grad_tensors)
        else native_fn
    )
    op(*args)


def copy_conformer_rows(
    sizes, source_offsets, target_offsets, source_values, target_values, root_shift=0
):
    if sizes.numel() == 0:
        return
    if target_values.device.type not in ("cpu", "cuda"):
        owner = torch.repeat_interleave(sizes)
        rows = torch.arange(root_shift, owner.numel() + root_shift, device=sizes.device)
        local = rows - (sizes.cumsum(0) - sizes)[owner]
        target_values[target_offsets[owner] + local] = source_values[
            source_offsets[owner] + local
        ]
        return
    cc = _get_compiled()
    ends = sizes.to(torch.int64).cumsum(0)
    packed_offsets = torch.cat((ends.new_zeros(1), ends))
    _dispatch_inplace(
        cc.copy_conformer_rows,
        _CopyConformerRows,
        (source_values, target_values),
        source_offsets,
        target_offsets,
        packed_offsets,
        source_values,
        target_values,
        int(ends[-1]),
        root_shift,
    )


class _CopyConformerRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src_off, dst_off, packed_off, source, target, n_rows, shift):
        cc = _get_compiled()
        ctx.save_for_backward(
            cc.conformer_row_indices(src_off, dst_off, packed_off, n_rows, shift)
        )
        ctx.source_shape = source.shape
        ctx.mark_dirty(target)
        cc.copy_conformer_rows(
            src_off, dst_off, packed_off, source, target, n_rows, shift
        )
        return target

    @staticmethod
    def backward(ctx, gradient):
        source, target = ctx.saved_tensors[0]
        grad_src = gradient.new_zeros(ctx.source_shape).index_add(
            0, source, gradient[target]
        )
        return (
            None,
            None,
            None,
            grad_src,
            gradient.index_fill(0, target, 0),
            None,
            None,
        )


def assign_chi_dofs(
    types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs
):
    cc = _get_compiled()
    if dofs.device.type not in ("cpu", "cuda"):
        indices = cc.chi_dof_indices(
            *(v.cpu() for v in (types, offsets, conformers, atoms, kinematic_index)),
            corrections.shape[1],
        ).to(dofs.device)
        active = indices[0] >= 0
        dofs.view(-1)[indices[0, active]] = (
            chi.flatten()[active] - corrections.flatten()[indices[1, active]]
        )
        return
    _dispatch_inplace(
        cc.assign_chi_dofs,
        _AssignChiDofs,
        (chi, corrections, dofs),
        types,
        offsets,
        conformers,
        atoms,
        chi,
        kinematic_index,
        corrections,
        dofs,
    )


class _AssignChiDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        cc = _get_compiled()
        types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs = (
            args
        )
        ctx.save_for_backward(
            cc.chi_dof_indices(
                types, offsets, conformers, atoms, kinematic_index, corrections.shape[1]
            )
        )
        ctx.chi_shape, ctx.correction_shape = chi.shape, corrections.shape
        ctx.chi_size, ctx.correction_size = chi.numel(), corrections.numel()
        ctx.mark_dirty(dofs)
        cc.assign_chi_dofs(*args)
        return dofs

    @staticmethod
    def backward(ctx, gradient):
        (indices,) = ctx.saved_tensors
        active = indices[0] >= 0
        destination, parameter = indices[:, active]
        grad_values = gradient.flatten()[destination]
        grad_chi = (
            gradient.new_zeros(ctx.chi_size)
            .masked_scatter(active, grad_values)
            .reshape(ctx.chi_shape)
        )
        grad_params = (
            gradient.new_zeros(ctx.correction_size)
            .index_add(0, parameter, -grad_values)
            .reshape(ctx.correction_shape)
        )
        grad_dofs = (
            gradient.flatten().index_fill(0, destination, 0).reshape_as(gradient)
        )
        return None, None, None, None, grad_chi, None, grad_params, grad_dofs


def current_conformer_copy_segments(poses, task, considered, types, offsets, selected):
    orig_types = poses.block_type_ind.long().reshape(-1)
    n_atoms = poses.packed_block_types.n_atoms
    src_counts = torch.where(
        orig_types >= 0, n_atoms[orig_types.clamp_min(0)].long(), 0
    )
    src_offsets = torch.cumsum(src_counts, dim=0) - src_counts
    blocks = task.global_block_ind_for_considered_block_types[considered[selected]]
    return torch.stack(
        (
            n_atoms[types[selected]].long(),
            src_offsets[blocks],
            offsets[selected].long(),
        ),
        dim=0,
    )


def copy_current_conformer_dofs(
    poses, task, considered, types, offsets, selected, source, target
):
    if selected.numel() == 0:
        return
    sizes, origins, destinations = current_conformer_copy_segments(
        poses, task, considered, types, offsets, selected
    )
    copy_conformer_rows(sizes, origins, destinations, source, target, root_shift=1)


def reset_opth_dofs(types, offsets, selected, chi_atoms, cache, ideal, target, flip):
    if not flip or selected.numel() == 0 or cache.nhq_downstream_kfo.shape[1] == 0:
        return
    sel_types = types[selected]
    slots = torch.arange(
        cache.nhq_downstream_kfo.shape[1], device=target.device, dtype=torch.int32
    )[None, :]
    reset = (chi_atoms >= 0).any(dim=1, keepdim=True) & (
        slots < cache.nhq_downstream_count[sel_types][:, None]
    )
    atom = torch.where(reset, cache.nhq_downstream_kfo[sel_types], -1).long()
    valid = atom >= 0
    if valid.any():
        src = (sel_types[:, None] * ideal.shape[1] + atom)[valid]
        dst = (offsets[selected][:, None] + atom + 1)[valid]
        target[dst] = ideal.reshape(-1, 9)[src]


def mainchain_copy_metadata(poses, task, sampler, considered, types, selected, offsets):
    pbt = poses.packed_block_types
    fps = pbt.mc_fingerprints
    device = (
        poses.device if poses.device.type in ("cpu", "cuda") else torch.device("cpu")
    )
    _, src_off, dst_off = current_conformer_copy_segments(
        poses, task, considered, types, offsets, selected
    )
    residues = task.global_block_ind_for_considered_block_types[considered[selected]]
    metadata = (
        poses.block_type_ind.reshape(-1)[residues].long(),
        src_off,
        types[selected],
        dst_off,
        fps.source_fingerprint,
        fps.source_atom_mapping,
        fps.atom_mapping,
        _kinforest_device_indices(pbt, pbt.device),
    )
    return [v.to(device).contiguous() for v in metadata], fps.sampler_mapping[sampler]


def mainchain_row_indices(metadata, sampler, device):
    indices = _get_compiled().mainchain_row_indices(metadata, sampler).to(device)
    return indices[:, indices[0] >= 0]


def copy_mainchain_dofs(*args):
    source, target, sampler = args[8], args[9], args[10]
    if target.device.type not in ("cpu", "cuda"):
        src, dst = mainchain_row_indices(list(args[:8]), sampler, target.device)
        measured = source[src]
        target[dst] = torch.where(torch.isfinite(measured), measured, target[dst])
        return
    _dispatch_inplace(
        _get_compiled().copy_mainchain_dofs, _CopyMainchainDofs, (source, target), *args
    )


class _CopyMainchainDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        cc = _get_compiled()
        ctx.save_for_backward(cc.mainchain_dof_indices(list(args[:10]), args[10]))
        ctx.source_shape, ctx.source_size = args[8].shape, args[8].numel()
        ctx.mark_dirty(args[9])
        cc.copy_mainchain_dofs(*args)
        return args[9]

    @staticmethod
    def backward(ctx, gradient):
        source, target = ctx.saved_tensors[0][:, ctx.saved_tensors[0][0] >= 0]
        result = [None] * 11
        if ctx.needs_input_grad[8]:
            result[8] = (
                gradient.new_zeros(ctx.source_size)
                .index_add(0, source, gradient.flatten()[target])
                .reshape(ctx.source_shape)
            )
        if ctx.needs_input_grad[9]:
            result[9] = gradient.flatten().index_fill(0, target, 0).reshape_as(gradient)
        return tuple(result)


def correct_chi_dofs(
    types, offsets, conformers, atoms, chi, coords, chi_atoms, kinematic_index, dofs
):
    cc = _get_compiled()
    if dofs.device.type not in ("cpu", "cuda"):
        from tmol.numeric import coord_dihedrals

        idx_cpu = cc.chi_correction_indices(
            [
                v.cpu()
                for v in (types, offsets, conformers, atoms, chi_atoms, kinematic_index)
            ]
        )
        active = idx_cpu[0] >= 0
        if active.any():
            # Compute dihedral wrapping in float64 on CPU so MPS (no float64) never fails.
            xyz = coords.detach().cpu()[idx_cpu[1:, active]].double()
            measured = coord_dihedrals(*xyz, output_dtype=torch.float64)
            delta = (
                chi.detach().cpu().flatten()[active].double() - measured + torch.pi
            ) % (2 * torch.pi) - torch.pi
            dofs.view(-1).index_add_(
                0,
                idx_cpu[0, active].to(dofs.device),
                delta.to(device=dofs.device, dtype=dofs.dtype),
            )
        return
    _dispatch_inplace(
        cc.correct_chi_dofs,
        _CorrectChiDofs,
        (chi, coords, dofs),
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


class _CorrectChiDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        cc = _get_compiled()
        types, offsets, conformers, atoms, chi, coords, chi_atoms, kin_idx, dofs = args
        ctx.save_for_backward(
            coords,
            cc.chi_correction_indices(
                [types, offsets, conformers, atoms, chi_atoms, kin_idx]
            ),
        )
        ctx.chi_shape, ctx.chi_size = chi.shape, chi.numel()
        ctx.mark_dirty(dofs)
        cc.correct_chi_dofs(*args)
        return dofs

    @staticmethod
    def backward(ctx, gradient):
        coords, indices = ctx.saved_tensors
        result = [None] * 9
        if ctx.needs_input_grad[4]:
            active = indices[0] >= 0
            result[4] = (
                gradient.new_zeros(ctx.chi_size)
                .masked_scatter(active, gradient.flatten()[indices[0, active]])
                .reshape(ctx.chi_shape)
            )
        if ctx.needs_input_grad[5]:
            result[5] = _ChiCorrectionCoordinateGradient.apply(
                coords, indices, gradient.contiguous()
            )
        if ctx.needs_input_grad[8]:
            result[8] = gradient
        return tuple(result)


class _ChiCorrectionCoordinateGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coords, indices, weights):
        ctx.save_for_backward(coords, indices, weights)
        return _get_compiled().chi_correction_derivatives(
            indices, coords, weights, coords, False
        )[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, direction):
        coords, indices, weights = ctx.saved_tensors
        grad_coords, grad_weights = _get_compiled().chi_correction_derivatives(
            indices, coords, weights, direction.contiguous(), True
        )
        return grad_coords, None, grad_weights


# ---------------------------------------------------------------------------
# Rotamer builder helpers & build_rotamers
# ---------------------------------------------------------------------------


def _pbt_cached(pbt, attr_name, build):
    if not hasattr(pbt, attr_name):
        with torch.inference_mode(False), torch.no_grad():
            object.__setattr__(pbt, attr_name, build())
    return getattr(pbt, attr_name)


def _build_ring_chi_phi_c_corrections(pbt):
    return _pbt_cached(
        pbt,
        "_ring_chi_phi_c_corrections",
        lambda: torch.as_tensor(
            ring_chi_phi_c_corrections(pbt.active_block_types, pbt.max_n_atoms),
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
                chi4_by_defining_atom(pbt.active_block_types, pbt.max_n_atoms),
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
            forest_rows = numpy.stack(
                [getattr(rk, name).reshape(-1) for name in KINFOREST_FIELDS], axis=1
            ).astype(numpy.int32, copy=False)
            return (
                torch.from_numpy(forest_rows).to(device, non_blocking=True),
                torch.from_numpy(
                    numpy.asarray(rk.nodes, dtype=numpy.int32).reshape(-1)
                ).to(device, non_blocking=True),
                torch.from_numpy(
                    numpy.asarray(rk.scans, dtype=numpy.int32).reshape(-1)
                ).to(device, non_blocking=True),
                torch.from_numpy(numpy.asarray(rk.gens, dtype=numpy.int32)).to(
                    device, non_blocking=True
                ),
                int(rk.id.shape[1]),
                int(rk.nodes.shape[1]),
                int(rk.scans.shape[1]),
            )

    if device.type == "cpu":
        return build()
    entry = _ROTAMER_KINFOREST_DEVICE_TABLES.get_or_create_many(
        (
            pbt,
            rk,
            rk.id,
            rk.doftype,
            rk.parent,
            rk.frame_x,
            rk.frame_y,
            rk.frame_z,
            rk.nodes,
            rk.scans,
            rk.gens,
        ),
        device,
        build,
    )
    if device.type == "cuda":
        stream = torch.cuda.current_stream(device)
        for item in entry[:4]:
            item.record_stream(stream)
    return entry


def _compact_conformer_forest_device(
    pbt: PackedBlockTypes,
    conf_block_type_ind: Tensor[torch.int64][:],
    n_atoms_for_conf: Tensor[torch.int64][:],
    starts: Tensor[torch.int64][:],
    block_offset_for_conf: Tensor[torch.int64][:],
    total: int,
    device: torch.device,
    *,
    return_ideal_indices: bool = False,
):
    forest_rows, _, _, _, stride_atoms, _, _ = _rotamer_kinforest_device_tables(
        pbt, device
    )
    out = torch.empty(
        (total + 1, len(KINFOREST_FIELDS)), dtype=torch.int32, device=device
    )
    out[0].zero_()
    out[0, :1].fill_(-1)
    if total == 0:
        compact = out.transpose(0, 1)
        ideal = torch.empty((0,), dtype=torch.int64, device=device)
        return (compact, ideal) if return_ideal_indices else compact
    source = torch.repeat_interleave(
        conf_block_type_ind * stride_atoms - starts, n_atoms_for_conf, output_size=total
    )
    source.add_(torch.arange(total, dtype=torch.int64, device=device))
    torch.index_select(forest_rows, 0, source, out=out[1:])
    starts_i32 = starts.to(torch.int32)
    off_i32 = torch.repeat_interleave(starts_i32, n_atoms_for_conf, output_size=total)
    coord_off_i32 = (
        off_i32
        if block_offset_for_conf is starts
        else torch.repeat_interleave(
            block_offset_for_conf.to(torch.int32), n_atoms_for_conf, output_size=total
        )
    )
    out[1:, 0].add_(coord_off_i32)
    off_i32.add_(1)
    out[1:, 2:].add_(off_i32.unsqueeze(1))
    root_rows = torch.where(n_atoms_for_conf > 0, starts + 1, 0)
    out.select(1, 2).index_fill_(0, root_rows, 0)
    compact = out.transpose(0, 1)
    return (compact, source) if return_ideal_indices else compact


def _prepare_conformer_layout_device(
    pbt: PackedBlockTypes,
    bt_for_conf: Tensor[torch.int64][:],
    coordinate_offsets: Tensor[torch.int64][:] | None = None,
    *,
    use_host_scans: bool = False,
):
    device = bt_for_conf.device
    n_conf = int(bt_for_conf.shape[0])
    n_atoms_i32 = pbt.n_atoms[bt_for_conf].to(torch.int32)
    n_atoms_i64 = n_atoms_i32.to(torch.int64)
    ends = n_atoms_i64.cumsum(0)
    offsets = ends - n_atoms_i64
    total_t = ends[-1:] if n_conf > 0 else ends.new_zeros((1,))

    if use_host_scans:
        total = int(total_t[0])
    else:
        _, nodes_flat, scans_flat, gens_table, _, stride_n, stride_s = (
            _rotamer_kinforest_device_tables(pbt, device)
        )
        n_gens = int(gens_table.shape[1])
        bounds = gens_table[bt_for_conf]  # (n_conf, n_gens, 2)
        # Single small D2H sync for total atom count and per-generation scan counts.
        summary = torch.cat(
            (total_t, bounds.sum(dim=0, dtype=torch.int64).reshape(-1))
        ).cpu()
        total = int(summary[0])
        gens_cpu = summary[1:].view(n_gens, 2).to(torch.int32)

    if total >= numpy.iinfo(numpy.int32).max:
        raise ValueError(
            "Conformer atoms exceed 32-bit index capacity; reduce the sampling budget"
        )
    coord_off = offsets if coordinate_offsets is None else coordinate_offsets
    forest, ideal_indices = _compact_conformer_forest_device(
        pbt,
        bt_for_conf,
        n_atoms_i64,
        offsets,
        coord_off,
        total,
        device,
        return_ideal_indices=True,
    )
    if use_host_scans:
        nodes_np, scans_np, gens_np = construct_conformer_scans(
            pbt.rotamer_kinforest,
            bt_for_conf.to(torch.int32).numpy(),
            offsets.numpy(),
        )
        return (
            n_atoms_i32,
            offsets,
            total,
            forest,
            torch.from_numpy(nodes_np),
            torch.from_numpy(scans_np),
            torch.from_numpy(gens_np),
            ideal_indices,
        )

    node_count = int(gens_cpu[-1, 0]) if n_gens > 0 else 0
    scan_count = int(gens_cpu[-1, 1]) if n_gens > 0 else 0
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
    if n_conf == 0 or n_gens <= 1 or (node_count == 0 and scan_count == 0):
        nodes = scans = empty_i32
    else:
        bounds_t = bounds.transpose(0, 1).contiguous()  # (n_gens, n_conf, 2)
        seg_ids = torch.arange((n_gens - 1) * n_conf, dtype=torch.int64, device=device)

        def _expand_segments(starts, counts_flat, total_count, stride, table):
            global_off = counts_flat.cumsum(0) - counts_flat
            seg = torch.repeat_interleave(seg_ids, counts_flat, output_size=total_count)
            local_idx = (
                torch.arange(total_count, dtype=torch.int64, device=device)
                - global_off[seg]
            )
            src = (
                bt_for_conf[seg % n_conf] * stride + starts.reshape(-1)[seg] + local_idx
            )
            return seg, table[src]

        starts_n = bounds_t[:-1, :, 0].to(torch.int64)
        n_nodes = bounds_t[1:, :, 0].to(torch.int64) - starts_n
        if node_count > 0:
            node_seg, local_nodes = _expand_segments(
                starts_n, n_nodes.reshape(-1), node_count, stride_n, nodes_flat
            )
            nodes = torch.where(
                local_nodes != 0,
                local_nodes + offsets.to(torch.int32)[node_seg % n_conf],
                local_nodes,
            )
        else:
            nodes = empty_i32

        if scan_count > 0:
            starts_s = bounds_t[:-1, :, 1].to(torch.int64)
            scan_seg, local_scans = _expand_segments(
                starts_s,
                (bounds_t[1:, :, 1].to(torch.int64) - starts_s).reshape(-1),
                scan_count,
                stride_s,
                scans_flat,
            )
            gen_node_off = (n_nodes.cumsum(dim=1) - n_nodes).to(torch.int32)
            scans = local_scans + gen_node_off.reshape(-1)[scan_seg]
        else:
            scans = empty_i32

    return n_atoms_i32, offsets, total, forest, nodes, scans, gens_cpu, ideal_indices


def _correct_phi_c_from_measured_chi(
    pbt,
    conformer_samples,
    new_ind_for_sampler_rotamer,
    block_type_ind_for_conformer_torch,
    n_atoms_offset_for_conformer_torch,
    conformer_kinforest,
    nodes,
    scans,
    gens,
    conf_dofs_kto,
    *,
    _prepared=None,
):
    if not any(
        "chi_for_rotamers" in s[2] and s[2]["chi_for_rotamers"].shape[0] > 0
        for s in conformer_samples
    ):
        return
    trial_dofs = (
        conf_dofs_kto.clone()
        if torch.is_grad_enabled() and conf_dofs_kto.requires_grad
        else conf_dofs_kto
    )
    trial_coords_rto = _calculate_rotamer_coords(
        pbt,
        conformer_kinforest.id.numel() - 1,
        conformer_kinforest,
        nodes,
        scans,
        gens,
        trial_dofs,
        _prepared=_prepared,
    )
    chi4_by_atom, kfidx = _chi4_and_kfo_device_tables(pbt, conf_dofs_kto.device)
    for i, (_, _, sample_dict) in enumerate(conformer_samples):
        chi_intended = sample_dict.get("chi_for_rotamers")
        if chi_intended is None or chi_intended.shape[0] == 0:
            continue
        correct_chi_dofs(
            block_type_ind_for_conformer_torch,
            n_atoms_offset_for_conformer_torch,
            new_ind_for_sampler_rotamer[i],
            sample_dict["chi_defining_atom_for_rotamer"],
            chi_intended,
            trial_coords_rto,
            chi4_by_atom,
            kfidx,
            conf_dofs_kto,
        )


def _annotate_restype(
    restype: RefinedResidueType,
    samplers: tuple[ChiSampler, ...],
    chem_db: ChemicalDatabase,
) -> None:
    _construct_single_residue_kinforest(restype)
    _annotate_residue_type_with_sampler_fingerprints(restype, samplers, chem_db)


def _annotate_packed_block_types(pbt: PackedBlockTypes) -> None:
    _coalesce_single_residue_kinforests(pbt)
    _find_unique_fingerprints(pbt)


def _annotate_everything(
    chem_db: ChemicalDatabase, samplers: tuple[ChiSampler, ...], pbt: PackedBlockTypes
) -> None:
    prepare_sampler_fingerprints(
        pbt,
        samplers,
        chem_db,
        keyed_types=(
            DunbrackChiSampler,
            OptHSampler,
            NaChiRotamerSampler,
            ConjugatedChiSampler,
        ),
        annotate_samplers=True,
    )


def _construct_scans_for_conformers(
    pbt, block_type_ind_for_conf, n_atoms_for_conf, n_atoms_offset_for_conf
):
    return construct_conformer_scans(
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
    compact = compact_conformer_forest(
        pbt.rotamer_kinforest,
        pbt.max_n_atoms,
        conf_block_type_ind,
        n_atoms_total,
        n_atoms_for_conf.cpu().numpy(),
        block_offset_for_conf,
    )
    forest = torch.from_numpy(compact).to(device, non_blocking=True)
    return KinForest(**dict(zip(KINFOREST_FIELDS, forest.unbind(0))))


def _measure_dofs_from_orig_coords(
    coords: Tensor[torch.float32][:, :, :], kinforest: KinForest
) -> Tensor[torch.float32][:, 9]:
    kf_coords = coords.view(-1, 3)[kinforest.id.to(torch.int64)]
    kf_coords[0, :] = 0
    return kinforest.inverse(kf_coords)


def _measure_pose_dofs(
    poses: PoseStack,
) -> tuple[KinForest, Tensor[torch.float32][:, 9]]:
    pbt = poses.packed_block_types
    pbti = poses.block_type_ind.reshape(-1).to(torch.int64)
    safe_bt = pbti.clamp_min(0)
    n_atoms_per_slot = torch.where(pbti >= 0, pbt.n_atoms[safe_bt].to(torch.int64), 0)
    ends = n_atoms_per_slot.cumsum(0)
    starts = ends - n_atoms_per_slot
    total = int(ends[-1]) if pbti.shape[0] > 0 else 0
    per_pose_offset = poses.max_n_pose_atoms * torch.arange(
        poses.coords.shape[0], dtype=torch.int64, device=poses.device
    ).unsqueeze(1)
    orig_offsets = (poses.block_coord_offset.to(torch.int64) + per_pose_offset).reshape(
        -1
    )
    forest = _compact_conformer_forest_device(
        pbt, safe_bt, n_atoms_per_slot, starts, orig_offsets, total, poses.device
    )
    orig_kinforest = KinForest(
        **dict(zip(KINFOREST_FIELDS, forest.contiguous().unbind(0)))
    )
    return orig_kinforest, _measure_dofs_from_orig_coords(poses.coords, orig_kinforest)


def _merge_conformer_samples(
    conformer_samples: list[ConformerSample],
) -> tuple[
    Tensor[torch.int32][:],
    Tensor[torch.int64][:],
    Tensor[torch.int32][:],
    list[Tensor[torch.bool][:]],
    list[Tensor[torch.int64][:]],
]:
    device = validate_conformer_samples(conformer_samples, (torch.int32, torch.int64))
    if device.type == "cpu":
        plan = prepare_conformer_merge(conformer_samples)
        counts, samplers, considered = map(
            torch.from_numpy, (plan.counts, plan.sampler, plan.considered)
        )
        destinations = [torch.from_numpy(v) for v in plan.destinations]
    else:
        counts = torch.stack([s[0] for s in conformer_samples])
        sizes = [s[1].numel() for s in conformer_samples]
        total = validate_conformer_counts([], sizes, counts.shape[1])
        wide = counts.long()
        merged, ends, offsets = conformer_merge_prefixes(wide)
        choices = torch.arange(counts.shape[1], device=device)
        valid = [
            conformer_rows_are_ordered(s[1], wide[i], ends[i], choices)
            for i, s in enumerate(conformer_samples)
        ]
        totals = wide.sum(1)
        minima, maxima = (
            (wide.amin(1), wide.amax(1)) if counts.shape[1] else (totals, totals)
        )
        validate_conformer_counts(
            torch.stack((totals, minima, maxima, torch.stack(valid)), 1).tolist(),
            sizes,
            counts.shape[1],
        )
        index_dtype = conformer_samples[0][1].dtype
        for s in conformer_samples[1:]:
            index_dtype = torch.promote_types(index_dtype, s[1].dtype)
        samplers = torch.empty(total, dtype=torch.int64, device=device)
        considered = torch.empty(total, dtype=index_dtype, device=device)
        destinations = []
        for i, s in enumerate(conformer_samples):
            indices = s[1].long()
            dst = conformer_destinations(
                offsets[i], indices, torch.arange(indices.numel(), device=device)
            )
            samplers.index_fill_(0, dst, i)
            considered[dst] = indices.to(index_dtype)
            destinations.append(dst)
        counts = merged.to(counts.dtype)
    return (
        counts,
        samplers,
        considered,
        [samplers == i for i in range(len(conformer_samples))],
        destinations,
    )


def _to_i32(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, dtype=torch.int32, non_blocking=device.type != "cpu")
    arr = numpy.asarray(x, dtype=numpy.int32)
    t = torch.from_numpy(arr if arr.flags.writeable else arr.copy())
    return t.to(device, dtype=torch.int32, non_blocking=device.type != "cpu")


def _prepare_forward_kin(device, rot_kinforest, nodes, scans, gens, forest_t=None):
    kf_raw = (
        forest_t.transpose(0, 1).contiguous()
        if forest_t is not None
        else torch.stack(
            [getattr(rot_kinforest, f) for f in KINFOREST_FIELDS], dim=1
        ).to(device)
    )
    return (
        _to_i32(nodes, device),
        _to_i32(scans, device),
        _to_i32(gens, torch.device("cpu")),
        torch.nn.Parameter(kf_raw, requires_grad=False),
        rot_kinforest.id[1:].to(torch.int64),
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

    nodes_t, scans_t, gens_cpu, kf_stack, kf_id = (
        _prepared
        if _prepared is not None
        else _prepare_forward_kin(pbt.device, rot_kinforest, nodes, scans, gens)
    )
    needs_grad = torch.is_grad_enabled() and rot_dofs_kto.requires_grad
    if needs_grad:
        from tmol_core.kinematics.scan_ordering import scan_ordering_from_forward

        backward = scan_ordering_from_forward(
            rot_kinforest.parent.cpu().numpy(),
            *(
                v.cpu().numpy() if isinstance(v, torch.Tensor) else v
                for v in (nodes, scans, gens)
            ),
        ).backward
        new_coords_kto = _forward_kin_op(
            rot_dofs_kto,
            nodes_t,
            scans_t,
            gens_cpu,
            _to_i32(backward.nodes, pbt.device),
            _to_i32(backward.scans, pbt.device),
            _to_i32(backward.gens, torch.device("cpu")),
            kf_stack,
        )
    else:
        new_coords_kto = _forward_with_ht_op(
            rot_dofs_kto, nodes_t, scans_t, gens_cpu, kf_stack
        )[0]
    if _prepared is not None and not needs_grad and kf_id.numel() == n_atoms_total:
        new_coords_rto = torch.empty(
            (n_atoms_total, 3), dtype=torch.float32, device=pbt.device
        )
        new_coords_rto.index_copy_(0, kf_id, new_coords_kto[1:])
        return new_coords_rto
    new_coords_rto = torch.zeros(
        (n_atoms_total, 3), dtype=torch.float32, device=pbt.device
    )
    new_coords_rto[kf_id] = new_coords_kto[1:]
    return new_coords_rto


def _get_rotamer_origin_data(task: SetPackerTask, gbt_for_rot: Tensor[torch.int32][:]):
    shape = task.per_block_orig_block_type.shape
    gbt_i64 = gbt_for_rot.long()
    poses = task.cons_bt_pose[gbt_i64].long()
    blocks = task.cons_bt_block[gbt_i64].int()
    counts = poses.new_zeros(shape[0] * shape[1])
    counts.scatter_add_(0, poses * shape[1] + blocks, torch.ones_like(poses))
    return ConformerOrigins(*conformer_origin_prefixes(counts, shape), poses, blocks)


def build_rotamers(
    pose_stack: PoseStack,
    task: SetPackerTask,
    chem_db: ChemicalDatabase,
    *,
    _annotation_plan: Any = None,
) -> tuple[PoseStack, RotamerSet]:
    """Build coordinates and indexing for every task-allowed conformer."""
    _check_same_device(("pose_stack", pose_stack), ("task", task))
    samplers = tuple(task.conformer_samplers)
    orig_pose_stack = pose_stack
    if pose_stack.coords.dtype != torch.float32:
        pose_stack = attr.evolve(pose_stack, coords=pose_stack.coords.to(torch.float32))
    pbt = pose_stack.packed_block_types
    if _annotation_plan is None:
        _annotate_everything(chem_db, samplers, pbt)
    else:
        _annotation_plan._restore_annotations(pose_stack, task, chem_db)

    _, conformer_samples = run_conformer_samplers(
        samplers, pose_stack, task, copy_counts=lambda counts: counts.clone()
    )
    if (
        torch.is_grad_enabled()
        and pose_stack.coords.requires_grad
        and any(
            "chi_for_rotamers" in s[2] and s[2]["chi_for_rotamers"].numel()
            for s in conformer_samples
        )
    ):
        raise NotImplementedError(
            "Chi-conformer construction requires inverse-kinematics coordinate "
            "derivatives, which are not implemented. Current-only conformers "
            "support coordinate derivatives; sampled-angle gradients require "
            "fixed input coordinates."
        )
    correlated_groups = _correlated_groups_for_samples(task, conformer_samples)
    _check_task_sample_budget(task, conformer_samples)
    _, _, gbt_for_conformer, conf_built_by, new_ind_for_sampler = (
        _merge_conformer_samples(conformer_samples)
    )

    gbt_torch = gbt_for_conformer.to(dtype=torch.int64, device=pbt.device)
    bt_torch = task.cons_bt_block_type[gbt_torch].long()
    (
        n_atoms_for_conformer,
        n_atoms_offset_torch,
        total_atoms,
        forest_t,
        nodes,
        scans,
        gens,
        ideal_indices,
    ) = _prepare_conformer_layout_device(
        pbt, bt_torch, use_host_scans=pbt.device.type == "cpu"
    )
    conformer_kinforest = KinForest(**dict(zip(KINFOREST_FIELDS, forest_t.unbind(0))))
    prepared_kin = _prepare_forward_kin(
        pbt.device, conformer_kinforest, nodes, scans, gens, forest_t=forest_t
    )
    orig_kinforest, orig_dofs_kto = _measure_pose_dofs(pose_stack)
    conf_dofs_kto = torch.empty(
        (total_atoms + 1, 9), dtype=torch.float32, device=pbt.device
    )
    conf_dofs_kto[0].zero_()
    dofs_ideal_flat = pbt.rotamer_kinforest.dofs_ideal.reshape(-1, 9)
    if (
        not (torch.is_grad_enabled() and dofs_ideal_flat.requires_grad)
        and dofs_ideal_flat.dtype == torch.float32
        and dofs_ideal_flat.device == pbt.device
    ):
        torch.index_select(dofs_ideal_flat, 0, ideal_indices, out=conf_dofs_kto[1:])
    else:
        conf_dofs_kto[1:] = dofs_ideal_flat[ideal_indices].to(
            dtype=torch.float32, device=pbt.device
        )
    for i, sampler in enumerate(samplers):
        sampler.fill_dofs_for_samples(
            pose_stack,
            task,
            orig_kinforest,
            orig_dofs_kto,
            gbt_torch,
            bt_torch,
            n_atoms_offset_torch,
            conf_built_by[i],
            new_ind_for_sampler[i],
            *conformer_samples[i],
            conf_dofs_kto,
        )
    _correct_phi_c_from_measured_chi(
        pbt,
        conformer_samples,
        new_ind_for_sampler,
        bt_torch,
        n_atoms_offset_torch,
        conformer_kinforest,
        nodes,
        scans,
        gens,
        conf_dofs_kto,
        _prepared=prepared_kin,
    )
    rotamer_coords = _calculate_rotamer_coords(
        pbt,
        total_atoms,
        conformer_kinforest,
        nodes,
        scans,
        gens,
        conf_dofs_kto,
        _prepared=prepared_kin,
    )
    origins = _get_rotamer_origin_data(task, gbt_torch)

    copied = [
        indices
        for indices, samples in zip(new_ind_for_sampler, conformer_samples)
        if samples[2].get("copy_input_coordinates", False)
    ]
    if copied:
        copied = torch.cat(copied)
        pose, block = origins.pose_for_rot[copied], origins.block_ind_for_rot[copied]
        source = (
            pose_stack.block_coord_offset[pose, block].long()
            + pose * pose_stack.max_n_pose_atoms
        )
        copy_conformer_rows(
            n_atoms_for_conformer[copied].long(),
            source,
            n_atoms_offset_torch[copied],
            pose_stack.coords.reshape(-1, 3),
            rotamer_coords,
        )

    return (
        orig_pose_stack,
        RotamerSet(
            **origins._asdict(),
            max_n_rots_per_pose=(
                gbt_for_conformer.numel()
                if origins.n_rots_for_pose.numel() == 1
                else torch.max(origins.n_rots_for_pose).item()
            ),
            block_type_ind_for_rot=bt_torch,
            coord_offset_for_rot=n_atoms_offset_torch.to(torch.int32),
            coords=rotamer_coords,
            correlated_groups=correlated_groups,
        ),
    )
