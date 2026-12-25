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
    prepare_conformer_layout,
)
from tmol_core.pack.conformer_merge import (
    conformer_destinations,
    conformer_merge_prefixes,
    ConformerOrigins,
    conformer_origin_prefixes,
    conformer_rows_are_ordered,
    prepare_conformer_merge,
    prepare_conformer_origins,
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


# ---------------------------------------------------------------------------
# Conformer DOF execution + Torch autograd wrappers
# ---------------------------------------------------------------------------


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

    from ._conformer_compiled import copy_conformer_rows as native_copy

    ends = sizes.to(torch.int64).cumsum(0)
    packed_offsets = torch.cat((ends.new_zeros(1), ends))
    n_rows = int(ends[-1])
    op = (
        _CopyConformerRows.apply
        if torch.is_grad_enabled()
        and (source_values.requires_grad or target_values.requires_grad)
        else native_copy
    )
    op(
        source_offsets,
        target_offsets,
        packed_offsets,
        source_values,
        target_values,
        n_rows,
        root_shift,
    )


class _CopyConformerRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src_off, dst_off, packed_off, source, target, n_rows, shift):
        from ._conformer_compiled import conformer_row_indices, copy_conformer_rows

        ctx.save_for_backward(
            conformer_row_indices(src_off, dst_off, packed_off, n_rows, shift)
        )
        ctx.source_shape = source.shape
        ctx.mark_dirty(target)
        copy_conformer_rows(src_off, dst_off, packed_off, source, target, n_rows, shift)
        return target

    @staticmethod
    def backward(ctx, gradient):
        source, target = ctx.saved_tensors[0]
        grad_source = gradient.new_zeros(ctx.source_shape).index_add(
            0, source, gradient[target]
        )
        return (
            None,
            None,
            None,
            grad_source,
            gradient.index_fill(0, target, 0),
            None,
            None,
        )


def assign_chi_dofs(
    types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs
):
    from ._conformer_compiled import (
        assign_chi_dofs as native_assign,
        chi_dof_indices,
    )

    if dofs.device.type not in ("cpu", "cuda"):
        indices = chi_dof_indices(
            types.cpu(),
            offsets.cpu(),
            conformers.cpu(),
            atoms.cpu(),
            kinematic_index.cpu(),
            corrections.shape[1],
        ).to(dofs.device)
        active = indices[0] >= 0
        dofs.view(-1)[indices[0, active]] = (
            chi.flatten()[active] - corrections.flatten()[indices[1, active]]
        )
        return
    op = (
        _AssignChiDofs.apply
        if torch.is_grad_enabled()
        and any(v.requires_grad for v in (chi, corrections, dofs))
        else native_assign
    )
    op(types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs)


class _AssignChiDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        from ._conformer_compiled import assign_chi_dofs, chi_dof_indices

        types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs = (
            args
        )
        ctx.save_for_backward(
            chi_dof_indices(
                types, offsets, conformers, atoms, kinematic_index, corrections.shape[1]
            )
        )
        ctx.chi_shape, ctx.correction_shape = chi.shape, corrections.shape
        ctx.chi_size, ctx.correction_size = chi.numel(), corrections.numel()
        ctx.mark_dirty(dofs)
        assign_chi_dofs(*args)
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
        grad_parameters = (
            gradient.new_zeros(ctx.correction_size)
            .index_add(0, parameter, -grad_values)
            .reshape(ctx.correction_shape)
        )
        grad_dofs = (
            gradient.flatten().index_fill(0, destination, 0).reshape_as(gradient)
        )
        return None, None, None, None, grad_chi, None, grad_parameters, grad_dofs


def current_conformer_copy_segments(poses, task, considered, types, offsets, selected):
    orig_types = poses.block_type_ind.long().reshape(-1)
    n_atoms = poses.packed_block_types.n_atoms
    src_counts = torch.where(
        orig_types >= 0,
        n_atoms[orig_types.clamp_min(0)].long(),
        torch.zeros_like(orig_types),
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
    active = (chi_atoms >= 0).any(dim=1)
    slots = torch.arange(
        cache.nhq_downstream_kfo.shape[1], device=target.device, dtype=torch.int32
    )[None, :]
    reset = active[:, None] & (slots < cache.nhq_downstream_count[sel_types][:, None])
    atom = torch.where(reset, cache.nhq_downstream_kfo[sel_types], -1).long()
    valid = atom >= 0
    if valid.any():
        src = (sel_types[:, None] * ideal.shape[1] + atom)[valid]
        dst = (offsets[selected][:, None] + atom + 1)[valid]
        target[dst] = ideal.reshape(-1, 9)[src]


def mainchain_copy_metadata(poses, task, sampler, considered, types, selected, offsets):
    pbt = poses.packed_block_types
    fingerprints = pbt.mc_fingerprints
    device = (
        poses.device if poses.device.type in ("cpu", "cuda") else torch.device("cpu")
    )
    _, source_offsets, target_offsets = current_conformer_copy_segments(
        poses, task, considered, types, offsets, selected
    )
    residues = task.global_block_ind_for_considered_block_types[considered[selected]]
    metadata = (
        poses.block_type_ind.reshape(-1)[residues].long(),
        source_offsets,
        types[selected],
        target_offsets,
        fingerprints.source_fingerprint,
        fingerprints.source_atom_mapping,
        fingerprints.atom_mapping,
        _kinforest_device_indices(pbt, pbt.device),
    )
    return [v.to(device).contiguous() for v in metadata], fingerprints.sampler_mapping[
        sampler
    ]


def mainchain_row_indices(metadata, sampler, device):
    from ._conformer_compiled import mainchain_row_indices as native_indices

    indices = native_indices(metadata, sampler).to(device)
    return indices[:, indices[0] >= 0]


def copy_mainchain_dofs(*args):
    from ._conformer_compiled import copy_mainchain_dofs as native_copy

    source, target, sampler = args[8], args[9], args[10]
    if target.device.type not in ("cpu", "cuda"):
        src, dst = mainchain_row_indices(list(args[:8]), sampler, target.device)
        measured = source[src]
        target[dst] = torch.where(torch.isfinite(measured), measured, target[dst])
        return
    op = (
        _CopyMainchainDofs.apply
        if torch.is_grad_enabled() and (source.requires_grad or target.requires_grad)
        else native_copy
    )
    op(*args)


class _CopyMainchainDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        from ._conformer_compiled import copy_mainchain_dofs, mainchain_dof_indices

        ctx.save_for_backward(mainchain_dof_indices(list(args[:10]), args[10]))
        ctx.source_shape, ctx.source_size = args[8].shape, args[8].numel()
        ctx.mark_dirty(args[9])
        copy_mainchain_dofs(*args)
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
    from ._conformer_compiled import (
        chi_correction_indices,
        correct_chi_dofs as native_correct,
    )

    if dofs.device.type not in ("cpu", "cuda"):
        from tmol.numeric import coord_dihedrals

        indices_cpu = chi_correction_indices(
            [
                v.cpu()
                for v in (types, offsets, conformers, atoms, chi_atoms, kinematic_index)
            ]
        )
        active = indices_cpu[0] >= 0
        if active.any():
            # Compute dihedral wrapping in float64 on CPU so MPS (no float64) never fails.
            xyz = coords.detach().cpu()[indices_cpu[1:, active]].double()
            measured = coord_dihedrals(*xyz, output_dtype=torch.float64)
            chi_cpu = chi.detach().cpu().flatten()[active].double()
            delta = (chi_cpu - measured + torch.pi) % (2 * torch.pi) - torch.pi
            dofs.view(-1).index_add_(
                0,
                indices_cpu[0, active].to(dofs.device),
                delta.to(device=dofs.device, dtype=dofs.dtype),
            )
        return
    op = (
        _CorrectChiDofs.apply
        if torch.is_grad_enabled() and any(v.requires_grad for v in (chi, coords, dofs))
        else native_correct
    )
    op(types, offsets, conformers, atoms, chi, coords, chi_atoms, kinematic_index, dofs)


class _CorrectChiDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        from ._conformer_compiled import chi_correction_indices, correct_chi_dofs

        types, offsets, conformers, atoms, chi, coords, chi_atoms, kin_idx, dofs = args
        indices = chi_correction_indices(
            [types, offsets, conformers, atoms, chi_atoms, kin_idx]
        )
        ctx.save_for_backward(coords, indices)
        ctx.chi_shape, ctx.chi_size = chi.shape, chi.numel()
        ctx.mark_dirty(dofs)
        correct_chi_dofs(*args)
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
        from ._conformer_compiled import chi_correction_derivatives

        ctx.save_for_backward(coords, indices, weights)
        return chi_correction_derivatives(indices, coords, weights, coords, False)[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, direction):
        from ._conformer_compiled import chi_correction_derivatives

        coords, indices, weights = ctx.saved_tensors
        grad_coords, grad_weights = chi_correction_derivatives(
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
            forest_np = numpy.stack(
                [getattr(rk, name) for name in KINFOREST_FIELDS], axis=0
            ).astype(numpy.int32, copy=False)
            return (
                torch.from_numpy(forest_np.reshape(len(KINFOREST_FIELDS), -1)).to(
                    device, non_blocking=True
                ),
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

    entry = _ROTAMER_KINFOREST_DEVICE_TABLES.get_or_create_many(
        (pbt, rk.id), device, build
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
    forest_fields, _, _, _, stride_atoms, _, _ = _rotamer_kinforest_device_tables(
        pbt, device
    )
    compact = torch.zeros(
        (len(KINFOREST_FIELDS), total + 1), dtype=torch.int32, device=device
    )
    compact[0, 0] = -1
    if total == 0:
        ideal = torch.empty((0,), dtype=torch.int64, device=device)
        return (compact, ideal) if return_ideal_indices else compact
    conf_ids = torch.arange(n_atoms_for_conf.shape[0], dtype=torch.int64, device=device)
    owner = torch.repeat_interleave(conf_ids, n_atoms_for_conf, output_size=total)
    local_idx = torch.arange(total, dtype=torch.int64, device=device) - starts[owner]
    source = conf_block_type_ind[owner] * stride_atoms + local_idx
    compact[:, 1:] = forest_fields[:, source]
    compact[0, 1:] += block_offset_for_conf[owner].to(torch.int32)
    offsets_i32 = (starts[owner] + 1).to(torch.int32)
    compact[2:, 1:] += offsets_i32.unsqueeze(0)
    compact[2, 1:] = torch.where(local_idx == 0, 0, compact[2, 1:])
    return (compact, source) if return_ideal_indices else compact


def _prepare_conformer_layout_device(
    pbt: PackedBlockTypes,
    bt_for_conf: Tensor[torch.int64][:],
    coordinate_offsets: Tensor[torch.int64][:] | None = None,
):
    device = bt_for_conf.device
    _, nodes_flat, scans_flat, gens_table, _, stride_n, stride_s = (
        _rotamer_kinforest_device_tables(pbt, device)
    )
    n_conf = int(bt_for_conf.shape[0])
    n_atoms_i32 = pbt.n_atoms[bt_for_conf].to(torch.int32)
    n_atoms_i64 = n_atoms_i32.to(torch.int64)
    ends = n_atoms_i64.cumsum(0)
    offsets = ends - n_atoms_i64
    total_t = ends[-1:] if n_conf > 0 else ends.new_zeros((1,))

    n_gens = int(gens_table.shape[1])
    bounds = gens_table[bt_for_conf]  # (n_conf, n_gens, 2)
    gens_dev = bounds.sum(dim=0, dtype=torch.int64)  # (n_gens, 2)
    # Single small D2H sync for total atom count and per-generation scan counts.
    summary = torch.cat((total_t, gens_dev.reshape(-1))).cpu()
    total = int(summary[0])
    if total >= numpy.iinfo(numpy.int32).max:
        raise ValueError(
            "Conformer atoms exceed 32-bit index capacity; reduce the sampling budget"
        )
    gens_cpu = summary[1:].view(n_gens, 2).to(torch.int32)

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

    node_count = int(gens_cpu[-1, 0]) if n_gens > 0 else 0
    scan_count = int(gens_cpu[-1, 1]) if n_gens > 0 else 0
    if n_conf == 0 or n_gens <= 1 or (node_count == 0 and scan_count == 0):
        nodes = torch.empty((0,), dtype=torch.int32, device=device)
        scans = torch.empty((0,), dtype=torch.int32, device=device)
    else:
        bounds_t = bounds.transpose(0, 1).contiguous()  # (n_gens, n_conf, 2)
        n_segs = (n_gens - 1) * n_conf
        seg_ids = torch.arange(n_segs, dtype=torch.int64, device=device)

        starts_n = bounds_t[:-1, :, 0].to(torch.int64)
        n_nodes = bounds_t[1:, :, 0].to(torch.int64) - starts_n
        gen_node_offsets = (n_nodes.cumsum(dim=1) - n_nodes).to(torch.int32)

        if node_count > 0:
            n_nodes_flat = n_nodes.reshape(-1)
            global_node_off = n_nodes_flat.cumsum(0) - n_nodes_flat
            node_seg = torch.repeat_interleave(
                seg_ids, n_nodes_flat, output_size=node_count
            )
            conf_of_node = node_seg % n_conf
            local_n_idx = (
                torch.arange(node_count, dtype=torch.int64, device=device)
                - global_node_off[node_seg]
            )
            src_node = (
                bt_for_conf[conf_of_node] * stride_n
                + starts_n.reshape(-1)[node_seg]
                + local_n_idx
            )
            local_nodes = nodes_flat[src_node]
            offsets_i32 = offsets.to(torch.int32)
            nodes = torch.where(
                local_nodes != 0,
                local_nodes + offsets_i32[conf_of_node],
                local_nodes,
            )
        else:
            nodes = torch.empty((0,), dtype=torch.int32, device=device)

        if scan_count > 0:
            starts_s = bounds_t[:-1, :, 1].to(torch.int64)
            n_scans_flat = (bounds_t[1:, :, 1].to(torch.int64) - starts_s).reshape(-1)
            global_scan_off = n_scans_flat.cumsum(0) - n_scans_flat
            scan_seg = torch.repeat_interleave(
                seg_ids, n_scans_flat, output_size=scan_count
            )
            conf_of_scan = scan_seg % n_conf
            local_s_idx = (
                torch.arange(scan_count, dtype=torch.int64, device=device)
                - global_scan_off[scan_seg]
            )
            src_scan = (
                bt_for_conf[conf_of_scan] * stride_s
                + starts_s.reshape(-1)[scan_seg]
                + local_s_idx
            )
            scans = scans_flat[src_scan] + gen_node_offsets.reshape(-1)[scan_seg]
        else:
            scans = torch.empty((0,), dtype=torch.int32, device=device)

    return (
        n_atoms_i32,
        offsets,
        total,
        forest,
        nodes,
        scans,
        gens_cpu,
        ideal_indices,
    )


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
):
    if not any(
        "chi_for_rotamers" in sample_data[2]
        and sample_data[2]["chi_for_rotamers"].shape[0] > 0
        for sample_data in conformer_samples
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
    )
    chi4_by_atom, kfidx = _chi4_and_kfo_device_tables(pbt, conf_dofs_kto.device)
    for i, sample_data in enumerate(conformer_samples):
        sample_dict = sample_data[2]
        if "chi_for_rotamers" not in sample_dict:
            continue
        chi_intended = sample_dict["chi_for_rotamers"]
        if chi_intended.shape[0] == 0:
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
    if poses.device.type != "cpu":
        pbti = poses.block_type_ind.reshape(-1).to(torch.int64)
        n_blocks = pbti.shape[0]
        safe_bt = pbti.clamp_min(0)
        n_atoms_per_slot = torch.where(
            pbti >= 0, pbt.n_atoms[safe_bt].to(torch.int64), 0
        )
        ends = n_atoms_per_slot.cumsum(0)
        starts = ends - n_atoms_per_slot
        total = int(ends[-1]) if n_blocks > 0 else 0
        per_pose_offset = poses.max_n_pose_atoms * torch.arange(
            poses.coords.shape[0], dtype=torch.int64, device=poses.device
        ).unsqueeze(1)
        orig_offsets = (
            poses.block_coord_offset.to(torch.int64) + per_pose_offset
        ).reshape(-1)
        forest = _compact_conformer_forest_device(
            pbt,
            safe_bt,
            n_atoms_per_slot,
            starts,
            orig_offsets,
            total,
            poses.device,
        )
        orig_kinforest = KinForest(**dict(zip(KINFOREST_FIELDS, forest.unbind(0))))
        return orig_kinforest, _measure_dofs_from_orig_coords(
            poses.coords, orig_kinforest
        )
    # compact_conformer_forest consumes host arrays on CPU.
    n_blocks = poses.block_type_ind.numel()
    layout = torch.cat(
        (
            poses.block_type_ind.flatten(),
            poses.block_coord_offset.flatten(),
            pbt.n_atoms,
        )
    ).cpu()
    pbti, offsets, counts = layout.split((n_blocks, n_blocks, pbt.n_atoms.numel()))
    real = pbti != -1
    orig_bt = pbti[real]
    per_pose_offset = poses.max_n_pose_atoms * torch.arange(
        poses.coords.shape[0], dtype=torch.int64, device="cpu"
    ).unsqueeze(1)
    orig_offsets = offsets.view_as(poses.block_coord_offset) + per_pose_offset
    n_atoms_for_orig = counts[orig_bt.long()]
    orig_kinforest = _construct_kinforest_for_conformers(
        pbt,
        orig_bt.numpy(),
        int(n_atoms_for_orig.sum()),
        n_atoms_for_orig,
        orig_offsets.flatten()[real].numpy(),
        poses.device,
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


def _calculate_rotamer_coords(
    pbt: PackedBlockTypes,
    n_atoms_total: int,
    rot_kinforest: KinForest,
    nodes: NDArray[numpy.int32][:] | Tensor[torch.int32][:],
    scans: NDArray[numpy.int32][:] | Tensor[torch.int32][:],
    gens: NDArray[numpy.int32][:] | Tensor[torch.int32][:],
    rot_dofs_kto: Tensor[torch.float32][:, 9],
) -> Tensor[torch.float32][:, 3]:
    from tmol.kinematics.compiled._compiled_ops import (
        _forward_kin_op,
        _forward_with_ht_op,
    )

    def _t(x):
        if isinstance(x, torch.Tensor):
            return x.to(pbt.device, dtype=torch.int32, non_blocking=True)
        return torch.from_numpy(x).to(pbt.device, dtype=torch.int32, non_blocking=True)

    def _tcpu(x):
        if isinstance(x, torch.Tensor):
            return x.to(device=torch.device("cpu"), dtype=torch.int32)
        return torch.tensor(x, dtype=torch.int32, device=torch.device("cpu"))

    kf_stack = torch.nn.Parameter(
        torch.stack(
            [
                rot_kinforest.id,
                rot_kinforest.doftype,
                rot_kinforest.parent,
                rot_kinforest.frame_x,
                rot_kinforest.frame_y,
                rot_kinforest.frame_z,
            ],
            dim=1,
        ).to(pbt.device),
        requires_grad=False,
    )
    if torch.is_grad_enabled() and rot_dofs_kto.requires_grad:
        from tmol_core.kinematics.scan_ordering import scan_ordering_from_forward

        nodes_np = nodes.cpu().numpy() if isinstance(nodes, torch.Tensor) else nodes
        scans_np = scans.cpu().numpy() if isinstance(scans, torch.Tensor) else scans
        gens_np = gens.cpu().numpy() if isinstance(gens, torch.Tensor) else gens
        backward = scan_ordering_from_forward(
            rot_kinforest.parent.cpu().numpy(), nodes_np, scans_np, gens_np
        ).backward
        new_coords_kto = _forward_kin_op(
            rot_dofs_kto,
            _t(nodes),
            _t(scans),
            _tcpu(gens),
            _t(backward.nodes),
            _t(backward.scans),
            _tcpu(backward.gens),
            kf_stack,
        )
    else:
        new_coords_kto = _forward_with_ht_op(
            rot_dofs_kto, _t(nodes), _t(scans), _tcpu(gens), kf_stack
        )[0]
    new_coords_rto = torch.zeros(
        (n_atoms_total, 3), dtype=torch.float32, device=pbt.device
    )
    new_coords_rto[rot_kinforest.id[1:].to(torch.int64)] = new_coords_kto[1:]
    return new_coords_rto


def _get_rotamer_origin_data(task: SetPackerTask, gbt_for_rot: Tensor[torch.int32][:]):
    shape = task.per_block_orig_block_type.shape
    if gbt_for_rot.device.type == "cpu":
        origins = prepare_conformer_origins(
            shape,
            task.cons_bt_pose.numpy(),
            task.cons_bt_block.numpy(),
            gbt_for_rot.numpy(),
        )
        return ConformerOrigins._make(map(torch.from_numpy, origins))
    poses = task.cons_bt_pose[gbt_for_rot.long()].long()
    blocks = task.cons_bt_block[gbt_for_rot.long()].int()
    # The output size is known. bincount reads the index range back to the host.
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
    (
        _,
        _,
        gbt_for_conformer,
        conformer_built_by_sampler,
        new_ind_for_sampler_rotamer,
    ) = _merge_conformer_samples(conformer_samples)

    gbt_for_conformer_torch = gbt_for_conformer.to(dtype=torch.int64, device=pbt.device)
    bt_for_conf_torch = task.cons_bt_block_type[gbt_for_conformer_torch].long()
    if pbt.device.type == "cpu":

        def _t(x, dtype):
            return torch.from_numpy(x).to(pbt.device, dtype=dtype, non_blocking=True)

        bt_for_conf = bt_for_conf_torch.int().cpu().numpy()
        n_atoms_by_type = numpy.asarray(
            [rt.n_atoms for rt in pbt.active_block_types], dtype=numpy.int32
        )
        layout = prepare_conformer_layout(
            pbt.rotamer_kinforest, pbt.max_n_atoms, n_atoms_by_type, bt_for_conf
        )
        n_atoms_for_conformer = torch.from_numpy(layout.n_atoms).to(
            pbt.device, non_blocking=True
        )
        n_atoms_offset_torch = _t(layout.offsets, torch.int64)
        total_atoms = layout.total
        conformer_kinforest = KinForest(
            **dict(
                zip(
                    KINFOREST_FIELDS,
                    _t(layout.forest, torch.int32).unbind(0),
                )
            )
        )
        nodes, scans, gens = layout.nodes, layout.scans, layout.gens
        ideal_indices = _t(layout.ideal_indices, torch.int64)
    else:
        (
            n_atoms_for_conformer,
            n_atoms_offset_torch,
            total_atoms,
            forest_dev,
            nodes,
            scans,
            gens,
            ideal_indices,
        ) = _prepare_conformer_layout_device(pbt, bt_for_conf_torch)
        conformer_kinforest = KinForest(
            **dict(zip(KINFOREST_FIELDS, forest_dev.unbind(0)))
        )
    orig_kinforest, orig_dofs_kto = _measure_pose_dofs(pose_stack)
    conf_dofs_kto = torch.zeros(
        (total_atoms + 1, 9), dtype=torch.float32, device=pbt.device
    )
    conf_dofs_kto[1:] = pbt.rotamer_kinforest.dofs_ideal.reshape(-1, 9)[
        ideal_indices
    ].to(dtype=torch.float32, device=pbt.device)
    for i, sampler in enumerate(samplers):
        sampler.fill_dofs_for_samples(
            pose_stack,
            task,
            orig_kinforest,
            orig_dofs_kto,
            gbt_for_conformer_torch,
            bt_for_conf_torch,
            n_atoms_offset_torch,
            conformer_built_by_sampler[i],
            new_ind_for_sampler_rotamer[i],
            conformer_samples[i][0],
            conformer_samples[i][1],
            conformer_samples[i][2],
            conf_dofs_kto,
        )
    _correct_phi_c_from_measured_chi(
        pbt,
        conformer_samples,
        new_ind_for_sampler_rotamer,
        bt_for_conf_torch,
        n_atoms_offset_torch,
        conformer_kinforest,
        nodes,
        scans,
        gens,
        conf_dofs_kto,
    )
    rotamer_coords = _calculate_rotamer_coords(
        pbt, total_atoms, conformer_kinforest, nodes, scans, gens, conf_dofs_kto
    )
    origins = _get_rotamer_origin_data(task, gbt_for_conformer_torch)

    copied = [
        indices
        for indices, samples in zip(new_ind_for_sampler_rotamer, conformer_samples)
        if samples[2].get("copy_input_coordinates", False)
    ]
    if copied:
        copied = torch.cat(copied)
        sizes = n_atoms_for_conformer[copied].long()
        pose = origins.pose_for_rot[copied]
        block = origins.block_ind_for_rot[copied]
        source = (
            pose_stack.block_coord_offset[pose, block].long()
            + pose * pose_stack.max_n_pose_atoms
        )
        copy_conformer_rows(
            sizes,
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
            block_type_ind_for_rot=bt_for_conf_torch,
            coord_offset_for_rot=n_atoms_offset_torch.to(torch.int32),
            coords=rotamer_coords,
            correlated_groups=correlated_groups,
        ),
    )
