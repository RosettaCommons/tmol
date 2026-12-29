"""Torch leaf-atom construction, context completion, hydrogen completion, and optH."""

from typing import Optional

import attr
import numpy
import torch
from tmol._load_ext import _load_bridge
from tmol.io.details._canonical_details import _pack_numpy_to_device, _to_device_attrs

from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility._device import _numpy_from_tensors
from tmol_core.io import missing_atoms as _common
from tmol_core.io.context import (
    build_missing_by_context,
    context_frame_xyz,
)
from tmol_core.io.optimize_hydrogens import (
    measure_opth_dihedrals_pose,
    minimize_proton_chis_pose,
    optimize_hydrogens_pose,
)

# ---- Differentiable geometric hydrogen completion ----


def _sparse_h_grad(coords, dist):
    return (coords, *(None,) * 9, dist, None, None)


class _HydrogenCompletion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        ctx.save_for_backward(*inputs)
        return _load_bridge().io_op(1, inputs, 0.0, 0)[0]

    @staticmethod
    def backward(ctx, weights):
        return _sparse_h_grad(
            *_HydrogenGradient.apply(weights.contiguous(), *ctx.saved_tensors)
        )


class _HydrogenGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, *inputs):
        ctx.save_for_backward(weights, *inputs)
        return tuple(_load_bridge().io_op(1, [*inputs, weights], 0.0, 1))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, coordinate_direction, distance_direction):
        weights, *inputs = ctx.saved_tensors
        coord_dir = (
            torch.zeros_like(inputs[0])
            if coordinate_direction is None
            else coordinate_direction.contiguous()
        )
        dist_dir = (
            torch.zeros_like(inputs[10])
            if distance_direction is None
            else distance_direction.contiguous()
        )
        coords, dist, grad_weights = _load_bridge().io_op(
            1, [*inputs, weights, coord_dir, dist_dir], 0.0, 2
        )
        return (grad_weights, *_sparse_h_grad(coords, dist))


complete_hydrogens = _HydrogenCompletion.apply


def _build_missing_by_context(
    pbt,
    pose_coords,
    missing,
    targets,
    offsets,
    block_types,
    connections,
    heavy_only=True,
):
    out = pose_coords.clone()

    def place(build):
        local = {a: out[build.pose, build.s + a] for a in build.known_atoms}
        local.update({n: out[build.pose, g] for n, g in build.node_global.items()})
        for st in build.steps:
            off = build.chosen.get(st.axis, 0.0) if st.axis is not None else 0.0
            local[st.atom] = context_frame_xyz(
                local, st.refs, st.dist, st.theta, st.phi + off, torch
            )
            out[build.pose, build.s + st.atom] = local[st.atom]
        return {
            st.atom: local[st.atom].detach().cpu().double().numpy()
            for st in build.steps
        }

    (
        conn_atom_np,
        missing_np,
        targets_np,
        offsets_np,
        block_types_np,
        connections_np,
    ) = _numpy_from_tensors(
        pbt.conn_atom,
        missing,
        targets,
        offsets,
        block_types,
        connections,
    )
    built = build_missing_by_context(
        pbt.active_block_types,
        pbt.chem_db.atom_types,
        conn_atom_np,
        pose_coords.detach().cpu().double().numpy(),
        missing_np,
        targets_np,
        offsets_np,
        block_types_np,
        connections_np,
        place,
        heavy_only,
    )
    return out, torch.from_numpy(built).to(device=targets.device)


# ---- Missing leaf-atom completion ----


@attr.s(auto_attribs=True, slots=True, frozen=True)
class PackedBlockTypesLeafAtomICoorAnnotation:
    geom: Tensor[torch.float32][:, :, 3]
    anc_uaids: Tensor[torch.int32][:, :, 3, 3]
    geom_backup: Tensor[torch.float32][:, :, 3]
    anc_uaids_backup: Tensor[torch.int32][:, :, 3, 3]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class PackedBlockTypesHCompletionAnnotation:
    eligible: Tensor[torch.bool][:, :]
    parent: Tensor[torch.int64][:, :]
    neigh: Tensor[torch.int64][:, :, 3]
    n_neigh: Tensor[torch.int64][:, :]
    dist: Tensor[torch.float32][:, :]
    par_conn: Tensor[torch.int64][:, :, 3]
    n_par_conn: Tensor[torch.int64][:, :]


@_validate_args
def _annotate_packed_block_types_atom_is_leaf_atom(pbt: PackedBlockTypes):
    if hasattr(pbt, "is_leaf_atom"):
        return
    flags = _common.prepare_leaf_atom_flags(
        pbt.active_block_types, pbt.host_data.atom_is_hydrogen, pbt.max_n_atoms
    )
    pbt._leaf_atom_flags_host = flags
    names = ("is_leaf_atom", "terminal_chi_sibling", "conformer_types")
    if flags.has_conformer_frames:
        names += ("conformer_atoms",)
    arrays = {name: getattr(flags, name) for name in names}
    for name, value in _pack_numpy_to_device(arrays, pbt.device).items():
        setattr(pbt, name, value)
    pbt.has_conformer_frames = flags.has_conformer_frames


def _ensure_completion_tables(pbt: PackedBlockTypes):
    args = (pbt.active_block_types, pbt.host_data.atom_is_hydrogen, pbt.max_n_atoms)
    if not hasattr(pbt, "build_missing_leaf_atom_icoor_ann"):
        pbt.build_missing_leaf_atom_icoor_ann = _to_device_attrs(
            PackedBlockTypesLeafAtomICoorAnnotation,
            _common.prepare_leaf_icoor_metadata(*args),
            pbt.device,
        )
    if not hasattr(pbt, "h_completion_ann"):
        host = _common.prepare_h_completion_metadata(*args)
        pbt.has_h_geometric_completion = bool(host.eligible.any())
        pbt.h_completion_ann = _to_device_attrs(
            PackedBlockTypesHCompletionAnnotation, host, pbt.device
        )


def _build_coords_from_icoors(
    pbt, coords, targets, missing, offsets, block_types, connections, dihedrals=None
):
    ann = pbt.build_missing_leaf_atom_icoor_ann
    return _load_bridge().leaf_atoms(
        coords,
        [
            targets,
            missing,
            offsets,
            block_types,
            connections,
            pbt.n_atoms,
            pbt.atom_downstream_of_conn,
            ann.anc_uaids,
            ann.geom,
            ann.anc_uaids_backup,
            ann.geom_backup,
            (coords.new_empty((0, 0)) if dihedrals is None else dihedrals).detach(),
        ],
    )


def _apply_h_geometric_completion(
    pbt,
    pose_coords,
    block_leaf_atom_is_missing,
    block_coord_offset,
    block_types,
    connections,
):
    if not getattr(pbt, "has_h_geometric_completion", True) or (
        pose_coords.device.type == "cpu" and not block_leaf_atom_is_missing.any()
    ):
        return pose_coords
    ann = pbt.h_completion_ann
    inputs = [
        pose_coords,
        block_types,
        block_coord_offset,
        connections,
        pbt.conn_atom,
        block_leaf_atom_is_missing,
        ann.eligible,
        ann.parent,
        ann.neigh,
        ann.n_neigh,
        ann.dist.to(pose_coords.dtype),
        ann.par_conn,
        ann.n_par_conn,
    ]
    if pose_coords.device.type == "mps":
        inputs = [x.cpu() for x in inputs]
    return complete_hydrogens(*inputs).to(pose_coords.device)


def _resolve_conformer_rebuildable(
    pbt: PackedBlockTypes,
    block_types64: Tensor[torch.int64][:, :],
    bt_clamped: Tensor[torch.int64][:, :],
    block_atom_missing: Tensor[torch.bool][:, :, :],
    targets: Tensor[torch.bool][:, :, :],
    packer_atoms,
    selected_host: Optional[numpy.ndarray],
):
    check = pbt.has_conformer_frames
    if (
        check
        and selected_host is not None
        and (flags_host := getattr(pbt, "_leaf_atom_flags_host", None)) is not None
    ):
        check = bool(
            numpy.any(
                (selected_host >= 0)
                & flags_host.conformer_types[numpy.maximum(selected_host, 0)]
            )
        )
    if not check:
        return None, None, targets

    conformer_blocks = (block_types64 >= 0) & pbt.conformer_types[bt_clamped]
    rebuildable = pbt.conformer_atoms[bt_clamped]
    if packer_atoms is not None:
        from tmol_core.pack.input_completion import packer_atom_table

        types = (
            numpy.unique(selected_host[selected_host >= 0])
            if selected_host is not None
            else torch.unique(block_types64[block_types64 >= 0])
        ).tolist()
        table = torch.from_numpy(packer_atom_table(pbt, types, packer_atoms))
        rebuildable = rebuildable & ~table.to(block_types64.device)[bt_clamped]
    targets = targets | (
        conformer_blocks.unsqueeze(-1) & block_atom_missing & rebuildable
    )
    return conformer_blocks, rebuildable, targets


@_validate_args
def _build_missing_leaf_atoms(
    packed_block_types: PackedBlockTypes,
    block_types64: Tensor[torch.int64][:, :],
    real_block_atoms: Tensor[torch.bool][:, :, :],
    block_coords: Tensor[torch.float32][:, :, :, 3],
    block_atom_missing: Tensor[torch.bool][:, :, :],
    inter_residue_connections: Tensor[torch.int32][:, :, :, 2],
    fail_on_missing_nonleaf_atoms: bool = True,
    packer_atoms=None,
    *,
    _selected_host: Optional[numpy.ndarray] = None,
):
    pbt, device = packed_block_types, packed_block_types.device
    _annotate_packed_block_types_atom_is_leaf_atom(pbt)
    _ensure_completion_tables(pbt)

    real_blocks = block_types64 != -1
    bt_clamped = block_types64.clamp_min(0)
    n_atoms = torch.where(real_blocks, pbt.n_atoms[bt_clamped], 0)
    ends = torch.cumsum(n_atoms, dim=1, dtype=torch.int32)
    block_coord_offset, counts = ends - n_atoms, ends[:, -1, None]
    if _selected_host is not None:
        n_atoms_host = numpy.where(
            _selected_host >= 0,
            pbt.host_data.n_atoms[numpy.maximum(_selected_host, 0)],
            0,
        )
        max_n_pose_atoms = (
            int(n_atoms_host.sum(axis=1).max()) if n_atoms_host.size else 0
        )
    else:
        max_n_pose_atoms = int(counts.max()) if counts.numel() else 0
    pose_at_is_real = torch.arange(max_n_pose_atoms, device=device) < counts
    block_at_is_leaf = real_blocks.unsqueeze(-1) & pbt.is_leaf_atom[bt_clamped]
    sibling = pbt.terminal_chi_sibling[bt_clamped]
    present = real_block_atoms & ~block_atom_missing
    terminal_chi_buildable = (
        block_atom_missing
        & real_block_atoms
        & (sibling >= 0)
        & (block_types64 >= 0).unsqueeze(-1)
        & torch.gather(present, 2, sibling.clamp_min(0))
    )
    block_leaf_missing = (
        block_at_is_leaf & block_atom_missing
    ) | terminal_chi_buildable
    n_poses = block_types64.shape[0]
    atom_offsets = torch.arange(pbt.max_n_atoms, dtype=torch.int64, device=device)
    flat_dst = torch.where(
        real_block_atoms,
        block_coord_offset.to(torch.int64).unsqueeze(-1) + atom_offsets,
        max_n_pose_atoms,
    ).reshape(n_poses, -1)

    def pose_mask(block_mask):
        return torch.zeros(
            (n_poses, max_n_pose_atoms + 1), dtype=torch.bool, device=device
        ).scatter_(1, flat_dst, block_mask.reshape(n_poses, -1))[:, :max_n_pose_atoms]

    pose_missing = pose_mask(block_atom_missing)
    block_has_missing_atoms = torch.any(
        block_atom_missing & ~(block_at_is_leaf | terminal_chi_buildable), dim=2
    )
    block_types = block_types64.to(torch.int32)
    common = (block_coord_offset, block_types, inter_residue_connections)

    conformer_blocks, rebuildable, targets = _resolve_conformer_rebuildable(
        pbt,
        block_types64,
        bt_clamped,
        block_atom_missing,
        block_leaf_missing,
        packer_atoms,
        _selected_host,
    )

    pose_coords = block_coords.new_zeros((n_poses, max_n_pose_atoms + 1, 3)).scatter(
        1,
        flat_dst.unsqueeze(-1).expand(-1, -1, 3),
        block_coords.reshape(n_poses, -1, 3),
    )[:, :max_n_pose_atoms]
    if conformer_blocks is not None:
        context = (
            conformer_blocks.unsqueeze(-1)
            & block_atom_missing
            & rebuildable
            & (pbt.atom_is_hydrogen[bt_clamped] == 0)
            & real_block_atoms
        )
        if torch.any(context):
            pose_coords, pose_built = _build_missing_by_context(
                pbt,
                pose_coords,
                pose_missing,
                pose_mask(context),
                *common,
                heavy_only=True,
            )
            block_built = torch.zeros_like(block_atom_missing)
            block_built[real_block_atoms] = pose_built[pose_at_is_real]
            pose_missing = pose_missing & ~pose_built
            block_atom_missing = block_atom_missing & ~block_built
            targets = targets & ~block_built

    pose_coords = _build_coords_from_icoors(
        pbt, pose_coords, targets, pose_missing, *common
    )
    if conformer_blocks is not None and torch.any(
        conformer_blocks.unsqueeze(-1) & block_atom_missing
    ):
        remaining = block_atom_missing.clone()
        while True:
            missing_pose = torch.isnan(pose_coords).any(dim=-1)
            remaining[real_block_atoms] = missing_pose[pose_at_is_real]
            targets = (
                remaining
                & conformer_blocks.unsqueeze(-1)
                & real_block_atoms
                & rebuildable
            )
            if not torch.any(targets):
                break
            built = _build_coords_from_icoors(
                pbt, pose_coords, targets, missing_pose, *common
            )
            if torch.equal(torch.isnan(built).any(dim=-1), missing_pose):
                built, _ = _build_missing_by_context(
                    pbt,
                    built,
                    missing_pose,
                    pose_mask(targets),
                    *common,
                    heavy_only=False,
                )
                if torch.equal(torch.isnan(built).any(dim=-1), missing_pose):
                    break
            pose_coords = built
        block_atom_missing = remaining

    if conformer_blocks is not None or fail_on_missing_nonleaf_atoms:
        missing_nonleaf = (
            block_atom_missing
            & ~pbt.is_leaf_atom[bt_clamped]
            & ~terminal_chi_buildable
            & real_block_atoms
        )
        if conformer_blocks is not None:
            block_has_missing_atoms = torch.any(missing_nonleaf, dim=-1)
        if fail_on_missing_nonleaf_atoms and torch.any(block_has_missing_atoms):
            raise ValueError(
                "\n".join(
                    f"Error: missing non-leaf atom {bt.atoms[ai].name} on residue {bi} "
                    f"{bt.name} on pose {pi} real res? True"
                    for pi, bi, ai in torch.nonzero(missing_nonleaf).cpu().tolist()
                    for bt in (pbt.active_block_types[int(block_types[pi, bi])],)
                )
            )

    pose_coords = _apply_h_geometric_completion(
        pbt, pose_coords, block_leaf_missing, *common
    )
    return (
        pose_coords,
        block_coord_offset,
        real_block_atoms,
        pose_at_is_real,
        block_has_missing_atoms,
    )


def _optimize_hydrogens(
    pose_stack: PoseStack,
    sfxn,
    seed: int | None = None,
    minimize: bool = False,
    flip_NHQ: bool = False,
):
    from tmol.pack._pack_rotamers import _build_missing_sidechains

    device, dihedrals_dev = pose_stack.device, [None]

    def pack(pose):
        with torch.no_grad():
            packed = _build_missing_sidechains(
                pose,
                sfxn,
                None,
                torch.zeros_like(pose.block_type_ind64, dtype=torch.bool),
                optimize_hydrogens=True,
                has_missing_atoms=False,
                seed=seed,
                flip_NHQ=flip_NHQ,
            )
            return _minimize_proton_chis(packed, sfxn) if minimize else packed

    def rebuild_wave(packed, coords, targets, missing_atoms, dihedrals):
        if dihedrals_dev[0] is None:
            dihedrals_dev[0] = torch.as_tensor(
                dihedrals, dtype=coords.dtype, device=device
            )
        return _build_coords_from_icoors(
            packed.packed_block_types,
            coords,
            torch.as_tensor(targets, dtype=torch.bool, device=device),
            torch.as_tensor(missing_atoms, dtype=torch.bool, device=device),
            packed.block_coord_offset,
            packed.block_type_ind,
            packed.inter_residue_connections,
            dihedrals=dihedrals_dev[0],
        )

    return optimize_hydrogens_pose(
        pose_stack,
        pack=pack,
        measure_plan=lambda orig, packed: measure_opth_dihedrals_pose(
            orig,
            packed,
            packed.packed_block_types.build_missing_leaf_atom_icoor_ann.anc_uaids,
            packed.packed_block_types.atom_downstream_of_conn,
            flip_NHQ=flip_NHQ,
        ),
        rebuild_wave=rebuild_wave,
        flip_NHQ=flip_NHQ,
    )


def _minimize_proton_chis(pose_stack: PoseStack, sfxn) -> PoseStack:
    from tmol.kinematics._kinematics import MoveMap
    from tmol.optimization._minimizers import run_kin_min

    with torch.enable_grad():
        minimized = minimize_proton_chis_pose(
            pose_stack, sfxn, move_map_cls=MoveMap, run_kin_min=run_kin_min
        )
    if minimized is not pose_stack:
        minimized.coords = minimized.coords.detach()
    return minimized


def _block_atoms(pose: PoseStack):
    pbt, bti = pose.packed_block_types, pose.block_type_ind64
    n_atoms = torch.where(bti >= 0, pbt.n_atoms[bti.clamp_min(0)], 0)
    return torch.nonzero(
        torch.arange(pbt.max_n_atoms, device=pose.device) < n_atoms.unsqueeze(-1),
        as_tuple=True,
    )


def _resolve_uaids(pose: PoseStack, pose_ind, block_ind, uaids):
    pbt, device = pose.packed_block_types, pose.device
    p, b, u = (
        torch.as_tensor(x, dtype=torch.int64, device=device)
        for x in (pose_ind, block_ind, uaids)
    )
    atom, conn, sep = u.unbind(-1)
    bti, conns, downstream = (
        pose.block_type_ind64,
        pose.inter_residue_connections64,
        pbt.atom_downstream_of_conn,
    )
    real = bti[p, b] >= 0
    if conns.shape[2] and downstream.shape[1] and downstream.shape[2]:
        conn_c = conn.clamp(0, conns.shape[2] - 1)
        is_inter = (atom == -1) & (conn == conn_c)
        ob, oc = conns[p, b, conn_c].unbind(-1)
        ob_safe = ob.clamp_min(0)
        tbt = bti[p, ob_safe]
        oc_c, sep_c = oc.clamp(0, downstream.shape[1] - 1), sep.clamp(
            0, downstream.shape[2] - 1
        )
        loc_inter = downstream[tbt.clamp_min(0), oc_c, sep_c]
        inter_ok = (
            is_inter
            & (ob >= 0)
            & (oc == oc_c)
            & (sep == sep_c)
            & (tbt >= 0)
            & (loc_inter >= 0)
        )
        target_b, local_a = torch.where(is_inter, ob_safe, b), torch.where(
            is_inter, loc_inter, atom
        )
        ok = real & (inter_ok | (atom >= 0))
    else:
        target_b, local_a, ok = b, atom, real & (atom >= 0)
    return torch.where(ok, pose.block_coord_offset64[p, target_b] + local_a, -1)
