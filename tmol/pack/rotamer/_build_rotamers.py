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
    _annotate_residue_type_with_sampler_fingerprints,
    _check_task_sample_budget,
    _coalesce_single_residue_kinforests,
    _construct_single_residue_kinforest,
    _find_unique_fingerprints,
)
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._array import NDArray
from tmol.types._torch import Tensor
from tmol.utility._device import _check_same_device
from tmol_core.pack.chi import (  # noqa: F401
    chi4_by_defining_atom,
    chi_moves_fourth_atom as _turns_its_fourth_atom,
    ring_chi_phi_c_corrections,
)
from tmol_core.pack.conformer_layout import (  # noqa: F401
    KINFOREST_FIELDS,
    _load_from_rotamers,
    _load_from_rotamers_w_offsets,
    _load_rotamer_parents,
    _update_nodes,
    _update_scan_starts,
    compact_conformer_forest,
    construct_conformer_scans,
    prepare_conformer_layout,
)
from tmol_core.pack.conformer_merge import (
    conformer_destinations,
    conformer_merge_prefixes,
    conformer_origin_prefixes,
    conformer_rows_are_ordered,
    prepare_conformer_merge,
    prepare_conformer_origins,
    run_conformer_samplers,
    validate_conformer_counts,
)
from tmol_core.pack.correlation import correlated_groups_for_samples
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
    from ._conformer_compiled import (
        conformer_row_indices,
        copy_conformer_rows as native_copy,
    )

    ends = sizes.to(torch.int64).cumsum(0)
    packed_offsets = torch.cat((ends.new_zeros(1), ends))
    n_rows = int(ends[-1])
    if target_values.device.type not in ("cpu", "cuda"):
        indices = conformer_row_indices(
            source_offsets.cpu(),
            target_offsets.cpu(),
            packed_offsets.cpu(),
            n_rows,
            root_shift,
        ).to(target_values.device)
        target_values[indices[1]] = source_values[indices[0]]
        return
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
    def forward(
        ctx,
        source_offsets,
        target_offsets,
        packed_offsets,
        source,
        target,
        n_rows,
        shift,
    ):
        from ._conformer_compiled import conformer_row_indices, copy_conformer_rows

        indices = conformer_row_indices(
            source_offsets, target_offsets, packed_offsets, n_rows, shift
        )
        ctx.save_for_backward(indices)
        ctx.source_shape = source.shape
        ctx.mark_dirty(target)
        copy_conformer_rows(
            source_offsets,
            target_offsets,
            packed_offsets,
            source,
            target,
            n_rows,
            shift,
        )
        return target

    @staticmethod
    def backward(ctx, gradient):
        (indices,) = ctx.saved_tensors
        source, target = indices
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
    def forward(
        ctx, types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs
    ):
        from ._conformer_compiled import assign_chi_dofs, chi_dof_indices

        indices = chi_dof_indices(
            types, offsets, conformers, atoms, kinematic_index, corrections.shape[1]
        )
        ctx.save_for_backward(indices)
        ctx.chi_shape, ctx.correction_shape = chi.shape, corrections.shape
        ctx.chi_size, ctx.correction_size = chi.numel(), corrections.numel()
        ctx.mark_dirty(dofs)
        assign_chi_dofs(
            types, offsets, conformers, atoms, chi, kinematic_index, corrections, dofs
        )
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


def copy_mainchain_dofs(
    source_types,
    source_offsets,
    target_types,
    target_offsets,
    fingerprints,
    source_atoms,
    target_atoms,
    kinematic_index,
    source,
    target,
    sampler,
):
    from ._conformer_compiled import copy_mainchain_dofs as native_copy

    if target.device.type not in ("cpu", "cuda"):
        src, dst = mainchain_row_indices(
            [
                source_types,
                source_offsets,
                target_types,
                target_offsets,
                fingerprints,
                source_atoms,
                target_atoms,
                kinematic_index,
            ],
            sampler,
            target.device,
        )
        measured = source[src]
        target[dst] = torch.where(torch.isfinite(measured), measured, target[dst])
        return
    op = (
        _CopyMainchainDofs.apply
        if torch.is_grad_enabled() and (source.requires_grad or target.requires_grad)
        else native_copy
    )
    op(
        source_types,
        source_offsets,
        target_types,
        target_offsets,
        fingerprints,
        source_atoms,
        target_atoms,
        kinematic_index,
        source,
        target,
        sampler,
    )


class _CopyMainchainDofs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        from ._conformer_compiled import copy_mainchain_dofs, mainchain_dof_indices

        indices = mainchain_dof_indices(list(args[:10]), args[10])
        ctx.save_for_backward(indices)
        ctx.source_shape, ctx.source_size = args[8].shape, args[8].numel()
        ctx.mark_dirty(args[9])
        copy_mainchain_dofs(*args)
        return args[9]

    @staticmethod
    def backward(ctx, gradient):
        (indices,) = ctx.saved_tensors
        source, target = indices[:, indices[0] >= 0]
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

        indices = chi_correction_indices(
            [
                v.cpu()
                for v in (types, offsets, conformers, atoms, chi_atoms, kinematic_index)
            ]
        ).to(dofs.device)
        active = indices[0] >= 0
        xyz = coords[indices[1:, active]].double()
        measured = coord_dihedrals(*xyz, output_dtype=chi.dtype)
        delta = (chi.flatten()[active].double() - measured.double() + torch.pi) % (
            2 * torch.pi
        ) - torch.pi
        dofs.view(-1).index_add_(0, indices[0, active], delta.to(dofs.dtype))
        return
    op = (
        _CorrectChiDofs.apply
        if torch.is_grad_enabled() and any(v.requires_grad for v in (chi, coords, dofs))
        else native_correct
    )
    op(types, offsets, conformers, atoms, chi, coords, chi_atoms, kinematic_index, dofs)


class _CorrectChiDofs(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        types,
        offsets,
        conformers,
        atoms,
        chi,
        coords,
        chi_atoms,
        kinematic_index,
        dofs,
    ):
        from ._conformer_compiled import chi_correction_indices, correct_chi_dofs

        indices = chi_correction_indices(
            [types, offsets, conformers, atoms, chi_atoms, kinematic_index]
        )
        ctx.save_for_backward(coords, indices)
        ctx.chi_shape, ctx.chi_size = chi.shape, chi.numel()
        ctx.mark_dirty(dofs)
        correct_chi_dofs(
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


def _build_chi4_by_defining_atom(pbt):
    if not hasattr(pbt, "_chi4_by_defining_atom"):
        object.__setattr__(
            pbt,
            "_chi4_by_defining_atom",
            chi4_by_defining_atom(pbt.active_block_types, pbt.max_n_atoms),
        )
    return pbt._chi4_by_defining_atom


def _build_ring_chi_phi_c_corrections(pbt):
    if not hasattr(pbt, "_ring_chi_phi_c_corrections"):
        values = torch.as_tensor(
            ring_chi_phi_c_corrections(pbt.active_block_types, pbt.max_n_atoms),
            device=pbt.device,
        )
        object.__setattr__(pbt, "_ring_chi_phi_c_corrections", values)
    return pbt._ring_chi_phi_c_corrections


def _kinforest_device_indices(pbt, device):
    if not hasattr(pbt, "_kinforest_device_indices"):
        object.__setattr__(
            pbt,
            "_kinforest_device_indices",
            torch.as_tensor(
                pbt.rotamer_kinforest.kinforest_idx, dtype=torch.int64, device=device
            ),
        )
    return pbt._kinforest_device_indices


def _chi4_and_kfo_device_tables(pbt, device):
    if not hasattr(pbt, "_chi4_kfo_device_tables"):
        object.__setattr__(
            pbt,
            "_chi4_kfo_device_tables",
            (
                torch.as_tensor(_build_chi4_by_defining_atom(pbt), device=device).to(
                    torch.int64
                ),
                _kinforest_device_indices(pbt, device),
            ),
        )
    return pbt._chi4_kfo_device_tables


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


def _exc_cumsum_from_inc_cumsum(cumsum):
    return numpy.concatenate((numpy.zeros(1, dtype=numpy.int64), cumsum[:-1]))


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
    for sampler in samplers:
        for rt in pbt.active_block_types:
            sampler.annotate_residue_type(rt)
        sampler.annotate_packed_block_types(pbt)
    for rt in pbt.active_block_types:
        _annotate_restype(rt, samplers, chem_db)
    _annotate_packed_block_types(pbt)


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
    return KinForest(
        **dict(zip(KINFOREST_FIELDS, torch.as_tensor(compact, device=device).unbind(0)))
    )


def _measure_dofs_from_orig_coords(
    coords: Tensor[torch.float32][:, :, :], kinforest: KinForest
) -> Tensor[torch.float32][:, 9]:
    from tmol.kinematics.compiled._compiled_ops import _inverse_kin

    kf_coords = coords.view(-1, 3)[kinforest.id.to(torch.int64)]
    kf_coords[0, :] = 0
    return _inverse_kin(
        kf_coords,
        kinforest.parent,
        kinforest.frame_x,
        kinforest.frame_y,
        kinforest.frame_z,
        kinforest.doftype,
    )


def _measure_pose_dofs(
    poses: PoseStack,
) -> tuple[KinForest, Tensor[torch.float32][:, 9]]:
    pbt = poses.packed_block_types
    pbti = poses.block_type_ind.view(-1)
    real = pbti != -1
    orig_bt = pbti[real]
    per_pose_offset = poses.max_n_pose_atoms * torch.arange(
        poses.coords.shape[0], dtype=torch.int64, device=poses.device
    ).unsqueeze(1)
    orig_offsets = (
        (poses.block_coord_offset.to(torch.int64) + per_pose_offset)
        .flatten()[real]
        .cpu()
        .numpy()
    )
    n_atoms_for_orig = pbt.n_atoms[orig_bt.to(torch.int64)]
    orig_kinforest = _construct_kinforest_for_conformers(
        pbt,
        orig_bt.cpu().numpy(),
        int(n_atoms_for_orig.sum()),
        n_atoms_for_orig,
        orig_offsets,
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
    if not conformer_samples:
        raise ValueError("At least one conformer sampler is required")
    device = conformer_samples[0][0].device
    if any(v.device != device for s in conformer_samples for v in s[:2]):
        raise ValueError("Conformer samples must share a device")
    if any(
        v.dtype not in (torch.int32, torch.int64)
        for s in conformer_samples
        for v in s[:2]
    ):
        raise ValueError("Conformer sample counts and indices must be integers")
    if device.type == "cpu":
        plan = prepare_conformer_merge(
            [(c.numpy(), i.numpy()) for c, i, *_ in conformer_samples]
        )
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
            samplers[dst] = i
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
    nodes: NDArray[numpy.int32][:],
    scans: NDArray[numpy.int32][:],
    gens: NDArray[numpy.int32][:],
    rot_dofs_kto: Tensor[torch.float32][:, 9],
) -> Tensor[torch.float32][:, 3]:
    from tmol.kinematics.compiled._compiled_ops import _forward_kin_op, _forward_only_op

    def _t(x):
        return torch.tensor(x, dtype=torch.int32, device=pbt.device)

    def _tcpu(x):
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

        backward = scan_ordering_from_forward(
            rot_kinforest.parent.cpu().numpy(), nodes, scans, gens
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
        new_coords_kto = _forward_only_op(
            rot_dofs_kto, _t(nodes), _t(scans), _tcpu(gens), kf_stack
        )
    new_coords_rto = torch.zeros(
        (n_atoms_total, 3), dtype=torch.float32, device=pbt.device
    )
    new_coords_rto[rot_kinforest.id[1:].to(torch.int64)] = new_coords_kto[1:]
    return new_coords_rto


def _get_rotamer_origin_data(task: SetPackerTask, gbt_for_rot: Tensor[torch.int32][:]):
    shape = task.per_block_orig_block_type.shape
    if gbt_for_rot.device.type == "cpu":
        return tuple(
            torch.from_numpy(v)
            for v in prepare_conformer_origins(
                shape,
                task.cons_bt_pose.numpy(),
                task.cons_bt_block.numpy(),
                gbt_for_rot.numpy(),
            )
        )
    poses = task.cons_bt_pose[gbt_for_rot.long()].long()
    blocks = task.cons_bt_block[gbt_for_rot.long()].int()
    counts = torch.bincount(poses * shape[1] + blocks, minlength=shape[0] * shape[1])
    return (*conformer_origin_prefixes(counts, shape), poses, blocks)


def _correlated_groups_for_samples(task, samples):
    decls = [
        (i, gbts)
        for i, s in enumerate(samples)
        for gbts in s[2].get("correlated_gbts", ())
        if gbts
    ]
    if not decls:
        return ()
    return correlated_groups_for_samples(
        task.cons_bt_pose.cpu().numpy(),
        task.cons_bt_block.cpu().numpy(),
        numpy.stack([s[0].cpu().numpy() for s in samples]),
        decls,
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
    samplers = tuple(task.conformer_samplers)
    orig_pose_stack = pose_stack
    if pose_stack.coords.dtype != torch.float32:
        pose_stack = attr.evolve(pose_stack, coords=pose_stack.coords.to(torch.float32))
    pbt = pose_stack.packed_block_types
    if _annotation_plan is None:
        _annotate_everything(chem_db, samplers, pbt)
    else:
        _annotation_plan._restore_annotations(pose_stack, task, chem_db)

    gbt_bt = task.cons_bt_block_type.cpu().numpy().astype(numpy.int32)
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

    def _t(x, dtype):
        return torch.tensor(x, dtype=dtype, device=pbt.device)

    gbt_for_conformer_torch = gbt_for_conformer.to(dtype=torch.int64, device=pbt.device)
    bt_for_conf = gbt_bt[gbt_for_conformer.cpu().numpy()]
    bt_for_conf_torch = _t(bt_for_conf, torch.int64)
    n_atoms_by_type = numpy.asarray(
        [rt.n_atoms for rt in pbt.active_block_types], dtype=numpy.int32
    )
    layout = prepare_conformer_layout(
        pbt.rotamer_kinforest, pbt.max_n_atoms, n_atoms_by_type, bt_for_conf
    )
    n_atoms_for_conformer = torch.from_numpy(layout.n_atoms).to(pbt.device)
    n_atoms_offset_torch = _t(layout.offsets, torch.int64)
    conformer_kinforest = KinForest(
        **dict(
            zip(
                KINFOREST_FIELDS,
                torch.as_tensor(layout.forest, device=pbt.device).unbind(0),
            )
        )
    )
    nodes, scans, gens = layout.nodes, layout.scans, layout.gens
    orig_kinforest, orig_dofs_kto = _measure_pose_dofs(pose_stack)
    conf_dofs_kto = torch.zeros(
        (layout.total + 1, 9), dtype=torch.float32, device=pbt.device
    )
    conf_dofs_kto[1:] = pbt.rotamer_kinforest.dofs_ideal.reshape(-1, 9)[
        _t(layout.ideal_indices, torch.int64)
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
        pbt, layout.total, conformer_kinforest, nodes, scans, gens, conf_dofs_kto
    )
    (
        n_rots_for_pose,
        rot_offset_for_pose,
        n_rots_for_block,
        rot_offset_for_block,
        pose_for_rot,
        block_ind_for_rot,
    ) = _get_rotamer_origin_data(task, gbt_for_conformer_torch)

    copied = [
        indices
        for indices, samples in zip(new_ind_for_sampler_rotamer, conformer_samples)
        if samples[2].get("copy_input_coordinates", False)
    ]
    if copied:
        copied = torch.cat(copied)
        sizes = n_atoms_for_conformer[copied].long()
        if pbt.device.type != "mps":
            pose = pose_for_rot[copied]
            source = (
                pose_stack.block_coord_offset[pose, block_ind_for_rot[copied]].long()
                + pose * pose_stack.max_n_pose_atoms
            )
            copy_conformer_rows(
                sizes,
                source,
                n_atoms_offset_torch[copied],
                pose_stack.coords.reshape(-1, 3),
                rotamer_coords,
            )
        else:
            owner = torch.repeat_interleave(sizes)
            atom = (
                torch.arange(owner.numel(), device=pbt.device)
                - (torch.cumsum(sizes, 0) - sizes)[owner]
            )
            rot = copied[owner]
            pose = pose_for_rot[rot]
            source = pose_stack.block_coord_offset[pose, block_ind_for_rot[rot]] + atom
            rotamer_coords[n_atoms_offset_torch[rot] + atom] = pose_stack.coords[
                pose, source
            ]

    return (
        orig_pose_stack,
        RotamerSet(
            max_n_rots_per_pose=torch.max(n_rots_for_pose).item(),
            n_rots_for_pose=n_rots_for_pose,
            rot_offset_for_pose=rot_offset_for_pose,
            n_rots_for_block=n_rots_for_block,
            rot_offset_for_block=rot_offset_for_block,
            pose_for_rot=pose_for_rot,
            block_type_ind_for_rot=bt_for_conf_torch,
            block_ind_for_rot=block_ind_for_rot,
            coord_offset_for_rot=n_atoms_offset_torch.to(torch.int32),
            coords=rotamer_coords,
            correlated_groups=correlated_groups,
        ),
    )
