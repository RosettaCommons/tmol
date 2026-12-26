"""Torch leaf-atom construction, context completion, hydrogen completion, and optH."""

import attr
import numpy
import torch
from tmol._load_ext import _load_bridge

from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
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


class _HydrogenCompletion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        ctx.save_for_backward(*inputs)
        return _load_bridge().io_op(1, inputs, 0.0, 0)[0]

    @staticmethod
    def backward(ctx, weights):
        coordinates, distances = _HydrogenGradient.apply(
            weights.contiguous(), *ctx.saved_tensors
        )
        result = [None] * 13
        result[0], result[10] = coordinates, distances
        return tuple(result)


class _HydrogenGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, *inputs):
        ctx.save_for_backward(weights, *inputs)
        return tuple(_load_bridge().io_op(1, [*inputs, weights], 0.0, 1))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, coordinate_direction, distance_direction):
        weights, *inputs = ctx.saved_tensors
        if coordinate_direction is None:
            coordinate_direction = torch.zeros_like(inputs[0])
        if distance_direction is None:
            distance_direction = torch.zeros_like(inputs[10])
        coords, dist, grad_weights = _load_bridge().io_op(
            1,
            [
                *inputs,
                weights,
                coordinate_direction.contiguous(),
                distance_direction.contiguous(),
            ],
            0.0,
            2,
        )
        result = [None] * 13
        result[0], result[10] = coords, dist
        return (grad_weights, *result)


complete_hydrogens = _HydrogenCompletion.apply


# ---- Context-dependent missing-atom completion ----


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

    built = build_missing_by_context(
        pbt.active_block_types,
        pbt.chem_db.atom_types,
        pbt.conn_atom.cpu().numpy(),
        pose_coords.detach().cpu().double().numpy(),
        missing.cpu().numpy(),
        targets.cpu().numpy(),
        offsets.cpu().numpy(),
        block_types.cpu().numpy(),
        connections.cpu().numpy(),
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
        pbt.active_block_types, pbt.atom_is_hydrogen.cpu().numpy(), pbt.max_n_atoms
    )
    pbt.is_leaf_atom = torch.as_tensor(flags.is_leaf_atom, device=pbt.device)
    pbt.terminal_chi_sibling = torch.as_tensor(
        flags.terminal_chi_sibling, device=pbt.device
    )
    pbt.has_conformer_frames = flags.has_conformer_frames
    pbt.conformer_types = torch.as_tensor(flags.conformer_types, device=pbt.device)
    if flags.has_conformer_frames:
        pbt.conformer_atoms = torch.as_tensor(flags.conformer_atoms, device=pbt.device)


def _to_device_attrs(cls, host, device):
    return cls(
        **{
            f.name: torch.as_tensor(getattr(host, f.name), device=device)
            for f in attr.fields(type(host))
        }
    )


def _annotate_packed_block_types_w_leaf_atom_icoors(pbt: PackedBlockTypes):
    if not hasattr(pbt, "build_missing_leaf_atom_icoor_ann"):
        host = _common.prepare_leaf_icoor_metadata(
            pbt.active_block_types, pbt.atom_is_hydrogen.cpu().numpy(), pbt.max_n_atoms
        )
        pbt.build_missing_leaf_atom_icoor_ann = _to_device_attrs(
            PackedBlockTypesLeafAtomICoorAnnotation, host, pbt.device
        )


def _setup_for_leaf_atom_coord_building(
    pbt: PackedBlockTypes,
    block_types64: Tensor[torch.int64][:, :],
    real_block_atoms: Tensor[torch.bool][:, :, :],
    block_coords: Tensor[torch.float32][:, :, :, 3],
    block_atom_missing: Tensor[torch.bool][:, :, :],
    inter_residue_connections: Tensor[torch.int32][:, :, :, 2],
):
    device = pbt.device
    n_poses, max_n_blocks = block_coords.shape[:2]
    _annotate_packed_block_types_atom_is_leaf_atom(pbt)
    _annotate_packed_block_types_w_leaf_atom_icoors(pbt)
    if not hasattr(pbt, "h_completion_ann"):
        host = _common.prepare_h_completion_metadata(
            pbt.active_block_types, pbt.atom_is_hydrogen.cpu().numpy(), pbt.max_n_atoms
        )
        pbt.has_h_geometric_completion = bool(host.eligible.any())
        pbt.h_completion_ann = _to_device_attrs(
            PackedBlockTypesHCompletionAnnotation, host, device
        )

    n_atoms = torch.zeros((n_poses, max_n_blocks), dtype=torch.int32, device=device)
    real_blocks = block_types64 != -1
    n_atoms[real_blocks] = pbt.n_atoms[block_types64[real_blocks]]
    n_ats_inccumsum = torch.cumsum(n_atoms, dim=1, dtype=torch.int32)
    max_n_ats = torch.max(n_ats_inccumsum[:, -1])
    block_coord_offset = torch.cat(
        (
            torch.zeros((n_poses, 1), dtype=torch.int32, device=device),
            n_ats_inccumsum[:, :-1],
        ),
        dim=1,
    )
    pose_at_is_real = (
        torch.arange(max_n_ats, dtype=torch.int64, device=device).repeat(n_poses, 1)
        < n_ats_inccumsum[:, -1:]
    )
    block_at_is_leaf = torch.zeros(
        (n_poses, max_n_blocks, pbt.max_n_atoms), dtype=torch.bool, device=device
    )
    block_at_is_leaf[real_blocks] = pbt.is_leaf_atom[block_types64[real_blocks]]
    sibling = pbt.terminal_chi_sibling[block_types64.clamp_min(0)]
    present = real_block_atoms & ~block_atom_missing
    terminal_chi_buildable = (
        block_atom_missing
        & real_block_atoms
        & (sibling >= 0)
        & (block_types64 >= 0).unsqueeze(-1)
        & torch.gather(present, 2, sibling.clamp_min(0))
    )
    non_leaf_missing = block_atom_missing & ~(block_at_is_leaf | terminal_chi_buildable)
    block_leaf_missing = (
        block_at_is_leaf & block_atom_missing
    ) | terminal_chi_buildable
    pose_stack_missing = torch.zeros(
        (n_poses, max_n_ats), dtype=torch.bool, device=device
    )
    pose_stack_missing[pose_at_is_real] = block_atom_missing[real_block_atoms]
    return (
        real_block_atoms,
        pose_at_is_real,
        block_leaf_missing,
        pose_stack_missing,
        block_coord_offset,
        block_types64.to(torch.int32),
        inter_residue_connections,
        torch.any(non_leaf_missing, dim=2),
        terminal_chi_buildable,
    )


def _build_coords_from_icoors(
    pbt, coords, targets, missing, offsets, block_types, connections, dihedrals=None
):

    if dihedrals is None:
        dihedrals = coords.new_empty((0, 0))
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
            dihedrals.detach(),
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
    if not getattr(pbt, "has_h_geometric_completion", True):
        return pose_coords
    if pose_coords.device.type == "cpu" and not block_leaf_atom_is_missing.any():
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
):
    pbt = packed_block_types
    (
        real_block_atoms,
        pose_at_is_real,
        block_leaf_missing,
        pose_missing,
        block_coord_offset,
        block_types,
        irc,
        block_has_missing_atoms,
        terminal_chi_buildable,
    ) = _setup_for_leaf_atom_coord_building(
        pbt,
        block_types64,
        real_block_atoms,
        block_coords,
        block_atom_missing,
        inter_residue_connections,
    )
    common = (block_coord_offset, block_types, irc)

    def _run_context(coords_t, miss_pose, target_blk, heavy_only):
        pose_targets = torch.zeros_like(miss_pose)
        pose_targets[pose_at_is_real] = target_blk[real_block_atoms]
        return _build_missing_by_context(
            pbt, coords_t, miss_pose, pose_targets, *common, heavy_only=heavy_only
        )

    conformer_blocks = None
    targets = block_leaf_missing
    bt_clamped = block_types64.clamp_min(0)
    if pbt.has_conformer_frames:
        conformer_blocks = (block_types >= 0) & pbt.conformer_types[bt_clamped]
        rebuildable = pbt.conformer_atoms[bt_clamped]
        if packer_atoms is not None:
            from tmol_core.pack.input_completion import packer_atom_table

            types = torch.unique(block_types64[block_types64 >= 0]).tolist()
            table = torch.from_numpy(packer_atom_table(pbt, types, packer_atoms))
            rebuildable = rebuildable & ~table.to(block_types64.device)[bt_clamped]
        targets = targets | (
            conformer_blocks.unsqueeze(-1) & block_atom_missing & rebuildable
        )

    pose_coords = block_coords.new_zeros((*pose_missing.shape, 3))
    pose_coords[pose_at_is_real] = block_coords[real_block_atoms]
    if conformer_blocks is not None:
        context = (
            conformer_blocks.unsqueeze(-1)
            & block_atom_missing
            & rebuildable
            & (pbt.atom_is_hydrogen[bt_clamped] == 0)
            & real_block_atoms
        )
        if torch.any(context):
            pose_coords, pose_built = _run_context(
                pose_coords, pose_missing, context, heavy_only=True
            )
            block_built = torch.zeros_like(block_atom_missing)
            block_built[real_block_atoms] = pose_built[pose_at_is_real]
            pose_missing = pose_missing & ~pose_built
            block_atom_missing = block_atom_missing & ~block_built
            targets = targets & ~block_built

    new_pose_coords = _build_coords_from_icoors(
        pbt, pose_coords, targets, pose_missing, *common
    )
    if conformer_blocks is not None and torch.any(
        conformer_blocks.unsqueeze(-1) & block_atom_missing
    ):
        remaining = block_atom_missing.clone()
        while True:
            missing_pose = torch.isnan(new_pose_coords).any(dim=-1)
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
                pbt, new_pose_coords, targets, missing_pose, *common
            )
            if torch.equal(torch.isnan(built).any(dim=-1), missing_pose):
                built, _ = _run_context(built, missing_pose, targets, heavy_only=False)
                if torch.equal(torch.isnan(built).any(dim=-1), missing_pose):
                    break
            new_pose_coords = built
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
            errors = [
                f"Error: missing non-leaf atom {bt.atoms[ai].name} on residue {bi} "
                f"{bt.name} on pose {pi} real res? True"
                for pi, bi, ai in torch.nonzero(missing_nonleaf).cpu().tolist()
                for bt in (pbt.active_block_types[int(block_types[pi, bi])],)
            ]
            raise ValueError("\n".join(errors))

    new_pose_coords = _apply_h_geometric_completion(
        pbt, new_pose_coords, block_leaf_missing, *common
    )
    return (
        new_pose_coords,
        block_coord_offset,
        real_block_atoms,
        pose_at_is_real,
        block_has_missing_atoms,
    )


# ---- Differentiable optH & proton-chi minimization ----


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
    from tmol_core.io.optimize_hydrogens import real_block_atoms

    pbt = pose.packed_block_types
    return tuple(
        torch.as_tensor(x, dtype=torch.int64, device=pose.device)
        for x in real_block_atoms(
            pose.block_type_ind.cpu().numpy(),
            pbt.n_atoms.cpu().numpy(),
            pbt.max_n_atoms,
        )
    )


def _resolve_uaids(pose: PoseStack, pose_ind, block_ind, uaids):
    from tmol_core.chemical.atom_resolution import resolve_selected_uaids

    pbt = pose.packed_block_types
    _, flat, ok = resolve_selected_uaids(
        uaids.cpu().numpy(),
        pose_ind.cpu().numpy(),
        block_ind.cpu().numpy(),
        pose.block_type_ind.cpu().numpy(),
        pose.block_coord_offset.cpu().numpy(),
        pose.inter_residue_connections.cpu().numpy(),
        pbt.atom_downstream_of_conn.cpu().numpy(),
    )
    return torch.as_tensor(
        numpy.where(ok, flat, -1), dtype=torch.int64, device=pose.device
    )
