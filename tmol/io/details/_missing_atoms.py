"""Torch leaf-atom construction, context completion, hydrogen completion, and optH."""

import copy
import math

import attr
import numpy
import torch

from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol_core.io import missing_atoms as _common
from tmol_core.io.context import (  # noqa: F401
    _BlockBuild,
    _BlockTypeGeometry,
    _Environment,
    _Step,
    _build_together,
    _candidates,
    _clash,
    _connection_nodes,
    _dihedral,
    _geometry,
    _normalize,
    _overlap,
    _perpendicular_point,
    _place_batch,
    _plan,
    _resolve,
    _rotatable,
    _rotate_about,
    _rotation_sign,
    _waits_on,
    build_missing_by_context,
)
from tmol_core.io.missing_atoms import (  # noqa: F401
    BlockTypeHCompletionAnnotation,
    BlockTypeLeafAtomICoorAnnotation,
    BlockTypeLeafAtomsAnnotation,
    _H_COMPLETION_MAX_NEIGH,
    _icoor_at_is_h,
    _icoor_at_is_inter_res,
    _icoor_at_is_leaf,
    _uaid_for_at,
)
from tmol_core.io.optimize_hydrogens import (
    PROTON_CHI_MIN_OPTIONS as _PROTON_CHI_MIN_OPTIONS,
    plan_optimized_leaf_dihedrals,
    proton_chi_torsion_mask,
    run_optimize_hydrogens,
)

# ---- Differentiable geometric hydrogen completion ----


def _execute(inputs, weights, coordinate_direction, distance_direction, mode):
    from .compiled._compiled import _ops

    return _ops.hydrogen_completion(
        list(inputs), weights, coordinate_direction, distance_direction, mode
    )


class _HydrogenCompletion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        ctx.save_for_backward(*inputs)
        return _execute(inputs, inputs[0], inputs[0], inputs[10], 0)[0]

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
        return _execute(inputs, weights, inputs[0], inputs[10], 1)[:2]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, coordinate_direction, distance_direction):
        weights, *inputs = ctx.saved_tensors
        if coordinate_direction is None:
            coordinate_direction = torch.zeros_like(inputs[0])
        if distance_direction is None:
            distance_direction = torch.zeros_like(inputs[10])
        coords, dist, grad_weights = _execute(
            inputs,
            weights,
            coordinate_direction.contiguous(),
            distance_direction.contiguous(),
            2,
        )
        result = [None] * 13
        result[0], result[10] = coords, dist
        return (grad_weights, *result)


complete_hydrogens = _HydrogenCompletion.apply


# ---- Context-dependent missing-atom completion ----


def _place_torch(a, b, c, dist, theta, phi):
    bc = torch.nn.functional.normalize(c - b, dim=-1)
    n = torch.nn.functional.normalize(torch.linalg.cross(b - a, bc), dim=-1)
    m = torch.linalg.cross(n, bc)
    return c + dist * (
        -math.cos(theta) * bc
        + math.sin(theta) * math.cos(phi) * m
        + math.sin(theta) * math.sin(phi) * n
    )


def _place_differentiably(steps, chosen, out, pose, s, known_atoms, node_global):
    local = {a: out[pose, s + a] for a in known_atoms}
    local.update({node: out[pose, g] for node, g in node_global.items()})

    def resolve(ref):
        if not isinstance(ref, tuple):
            return local[ref]
        kind, origin, through = ref
        o = local[origin]
        if kind == "perp" and through is not None:
            axis = torch.nn.functional.normalize(local[through] - o, dim=-1)
            other = torch.eye(3, dtype=o.dtype, device=o.device)[
                int(torch.argmin(axis.detach().abs()))
            ]
            return o + torch.linalg.cross(axis, other)
        return o + o.new_tensor([1.0, 0.0, 0.0] if kind == "perp" else [0.0, 1.0, 0.0])

    for step in steps:
        offset = chosen.get(step.axis, 0.0) if step.axis is not None else 0.0
        gg, g, p = (resolve(r) for r in step.refs)
        local[step.atom] = _place_torch(
            gg, g, p, step.dist, step.theta, step.phi + offset
        )
        out[pose, s + step.atom] = local[step.atom]
    return {a: local[a] for a in (st.atom for st in steps)}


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
        placed = _place_differentiably(
            build.steps,
            build.chosen,
            out,
            build.pose,
            build.s,
            build.known_atoms,
            build.node_global,
        )
        return {a: x.detach().cpu().double().numpy() for a, x in placed.items()}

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


def _annotate_packed_block_types_w_leaf_atom_icoors(pbt: PackedBlockTypes):
    if hasattr(pbt, "build_missing_leaf_atom_icoor_ann"):
        return
    host = _common.prepare_leaf_icoor_metadata(
        pbt.active_block_types, pbt.atom_is_hydrogen.cpu().numpy(), pbt.max_n_atoms
    )
    pbt.build_missing_leaf_atom_icoor_ann = PackedBlockTypesLeafAtomICoorAnnotation(
        **{
            f.name: torch.as_tensor(getattr(host, f.name), device=pbt.device)
            for f in attr.fields(type(host))
        }
    )


def _annotate_packed_block_types_w_h_completion(pbt: PackedBlockTypes):
    if hasattr(pbt, "h_completion_ann"):
        return
    host = _common.prepare_h_completion_metadata(
        pbt.active_block_types, pbt.atom_is_hydrogen.cpu().numpy(), pbt.max_n_atoms
    )
    pbt.has_h_geometric_completion = bool(host.eligible.any())
    pbt.h_completion_ann = PackedBlockTypesHCompletionAnnotation(
        **{
            f.name: torch.as_tensor(getattr(host, f.name), device=pbt.device)
            for f in attr.fields(type(host))
        }
    )


def _terminal_chi_atom_is_buildable(
    pbt: PackedBlockTypes,
    block_types64: Tensor[torch.int64][:, :],
    real_block_atoms: Tensor[torch.bool][:, :, :],
    block_atom_missing: Tensor[torch.bool][:, :, :],
):
    sibling = pbt.terminal_chi_sibling[block_types64.clamp_min(0)]
    has_sibling = (sibling >= 0) & (block_types64 >= 0).unsqueeze(-1)
    present = real_block_atoms & ~block_atom_missing
    sibling_present = torch.gather(present, 2, sibling.clamp_min(0))
    return block_atom_missing & real_block_atoms & has_sibling & sibling_present


def _packer_atom_mask(pbt, block_types64, packer_atoms):
    table = torch.zeros((pbt.n_types, pbt.max_n_atoms), dtype=torch.bool, device="cpu")
    for t in torch.unique(block_types64[block_types64 >= 0]).tolist():
        bt = pbt.active_block_types[t]
        table[t, : bt.n_atoms] = torch.from_numpy(
            numpy.asarray(packer_atoms(bt), dtype=bool)
        )
    return table.to(block_types64.device)[block_types64.clamp_min(0)]


def _setup_for_leaf_atom_coord_building(
    packed_block_types: PackedBlockTypes,
    block_types64: Tensor[torch.int64][:, :],
    real_block_atoms: Tensor[torch.bool][:, :, :],
    block_coords: Tensor[torch.float32][:, :, :, 3],
    block_atom_missing: Tensor[torch.bool][:, :, :],
    inter_residue_connections: Tensor[torch.int32][:, :, :, 2],
):
    pbt = packed_block_types
    device = pbt.device
    n_poses, max_n_blocks = block_coords.shape[:2]
    _annotate_packed_block_types_atom_is_leaf_atom(pbt)
    _annotate_packed_block_types_w_leaf_atom_icoors(pbt)
    _annotate_packed_block_types_w_h_completion(pbt)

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
    terminal_chi_buildable = _terminal_chi_atom_is_buildable(
        pbt, block_types64, real_block_atoms, block_atom_missing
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
    from tmol.io.details.compiled._compiled import _gen_pose_leaf_atoms

    if dihedrals is None:
        dihedrals = coords.new_empty((0, 0))
    ann = pbt.build_missing_leaf_atom_icoor_ann
    return _gen_pose_leaf_atoms(
        coords,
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
    (
        real_block_atoms,
        pose_at_is_real,
        block_leaf_atom_is_missing,
        pose_stack_atom_is_missing,
        block_coord_offset,
        block_types,
        inter_residue_connections,
        block_has_missing_atoms,
        terminal_chi_buildable,
    ) = _setup_for_leaf_atom_coord_building(
        packed_block_types,
        block_types64,
        real_block_atoms,
        block_coords,
        block_atom_missing,
        inter_residue_connections,
    )

    conformer_blocks = None
    targets = block_leaf_atom_is_missing
    if packed_block_types.has_conformer_frames:
        conformer_blocks = (block_types >= 0) & packed_block_types.conformer_types[
            block_types64.clamp_min(0)
        ]
        rebuildable = packed_block_types.conformer_atoms[block_types64.clamp_min(0)]
        if packer_atoms is not None:
            rebuildable = rebuildable & ~_packer_atom_mask(
                packed_block_types, block_types64, packer_atoms
            )
        targets = targets | (
            conformer_blocks.unsqueeze(-1) & block_atom_missing & rebuildable
        )

    pose_coords = block_coords.new_zeros((*pose_stack_atom_is_missing.shape, 3))
    pose_coords[pose_at_is_real] = block_coords[real_block_atoms]
    if conformer_blocks is not None:
        heavy = packed_block_types.atom_is_hydrogen[block_types64.clamp_min(0)] == 0
        context = (
            conformer_blocks.unsqueeze(-1)
            & block_atom_missing
            & rebuildable
            & heavy
            & real_block_atoms
        )
        if torch.any(context):
            pose_targets = torch.zeros_like(pose_stack_atom_is_missing)
            pose_targets[pose_at_is_real] = context[real_block_atoms]
            pose_coords, pose_built = _build_missing_by_context(
                packed_block_types,
                pose_coords,
                pose_stack_atom_is_missing,
                pose_targets,
                block_coord_offset,
                block_types,
                inter_residue_connections,
            )
            block_built = torch.zeros_like(block_atom_missing)
            block_built[real_block_atoms] = pose_built[pose_at_is_real]
            pose_stack_atom_is_missing = pose_stack_atom_is_missing & ~pose_built
            block_atom_missing = block_atom_missing & ~block_built
            targets = targets & ~block_built

    new_pose_coords = _build_coords_from_icoors(
        packed_block_types,
        pose_coords,
        targets,
        pose_stack_atom_is_missing,
        block_coord_offset,
        block_types,
        inter_residue_connections,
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
                packed_block_types,
                new_pose_coords,
                targets,
                missing_pose,
                block_coord_offset,
                block_types,
                inter_residue_connections,
            )
            if torch.equal(torch.isnan(built).any(dim=-1), missing_pose):
                pose_targets = torch.zeros_like(missing_pose)
                pose_targets[pose_at_is_real] = targets[real_block_atoms]
                built, _ = _build_missing_by_context(
                    packed_block_types,
                    built,
                    missing_pose,
                    pose_targets,
                    block_coord_offset,
                    block_types,
                    inter_residue_connections,
                    heavy_only=False,
                )
                if torch.equal(torch.isnan(built).any(dim=-1), missing_pose):
                    break
            new_pose_coords = built
        block_atom_missing = remaining

    if conformer_blocks is not None:
        block_has_missing_atoms = torch.any(
            block_atom_missing
            & ~packed_block_types.is_leaf_atom[block_types.clamp_min(0).long()]
            & ~terminal_chi_buildable
            & real_block_atoms,
            dim=-1,
        )
    if fail_on_missing_nonleaf_atoms and torch.any(block_has_missing_atoms):
        missing = (
            block_atom_missing
            & ~packed_block_types.is_leaf_atom[block_types.clamp_min(0).long()]
            & ~terminal_chi_buildable
            & real_block_atoms
        )
        errors = [
            f"Error: missing non-leaf atom {bt.atoms[ai].name} on residue {bi} "
            f"{bt.name} on pose {pi} real res? True"
            for pi, bi, ai in torch.nonzero(missing).cpu().tolist()
            for bt in (packed_block_types.active_block_types[int(block_types[pi, bi])],)
        ]
        raise ValueError("\n".join(errors))

    new_pose_coords = _apply_h_geometric_completion(
        packed_block_types,
        new_pose_coords,
        block_leaf_atom_is_missing,
        block_coord_offset,
        block_types,
        inter_residue_connections,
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

    device = pose_stack.device
    dihedrals_dev = [None]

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

    def measure_plan(orig, packed):
        pbt = packed.packed_block_types
        return plan_optimized_leaf_dihedrals(
            pbt.active_block_types,
            pbt.n_atoms.detach().cpu().numpy(),
            pbt.atom_is_hydrogen.detach().cpu().numpy(),
            pbt.max_n_atoms,
            pbt.build_missing_leaf_atom_icoor_ann.anc_uaids.detach().cpu().numpy(),
            pbt.atom_downstream_of_conn.detach().cpu().numpy(),
            orig.block_type_ind.detach().cpu().numpy(),
            orig.block_coord_offset.detach().cpu().numpy(),
            orig.coords.detach().cpu().numpy(),
            packed.block_type_ind.detach().cpu().numpy(),
            packed.block_coord_offset.detach().cpu().numpy(),
            packed.inter_residue_connections.detach().cpu().numpy(),
            packed.coords.detach().cpu().numpy(),
            flip_NHQ=flip_NHQ,
        )

    def scatter_retyped(orig, packed, plan):
        has_source = plan["has_source"]
        pose_idx = torch.as_tensor(plan["pose"][has_source], device=device)
        ind_idx = torch.as_tensor(plan["ind"][has_source], device=device)
        src_idx = torch.as_tensor(plan["source"][has_source], device=device)
        return torch.full_like(packed.coords, torch.nan).index_put(
            (pose_idx, ind_idx), orig.coords[pose_idx, src_idx]
        )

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

    def replace_pose(base, orig, coords):
        result = copy.copy(base)
        result.pdb_info = orig.pdb_info
        result.constraint_set = orig.constraint_set
        result.coords = coords
        return result

    return run_optimize_hydrogens(
        pose_stack,
        pack=pack,
        measure_plan=measure_plan,
        scatter_retyped=scatter_retyped,
        rebuild_wave=rebuild_wave,
        to_numpy=lambda x: x.detach().cpu().numpy(),
        replace_pose=replace_pose,
        to_device_int64=lambda arr: torch.as_tensor(
            arr, dtype=torch.int64, device=device
        ),
        flip_NHQ=flip_NHQ,
    )


def _minimize_proton_chis(pose_stack: PoseStack, sfxn) -> PoseStack:
    from tmol_core.kinematics.fold_forest import FoldForest
    from tmol.kinematics._kinematics import MoveMap
    from tmol.optimization._minimizers import run_kin_min

    types = pose_stack.block_type_ind64
    selected = (types >= 0)[..., None] & _proton_chi_torsions(
        pose_stack.packed_block_types
    )[types.clamp_min(0)]
    if not bool(torch.any(selected)):
        return pose_stack
    move_map = MoveMap.from_pose_stack(pose_stack)
    move_map.set_move_named_torsion_for_blocks(*torch.nonzero(selected, as_tuple=True))
    with torch.enable_grad():
        minimized = run_kin_min(
            pose_stack,
            sfxn,
            FoldForest.reasonable_fold_forest(pose_stack),
            move_map,
            optimizer_kwargs=_PROTON_CHI_MIN_OPTIONS,
        )
    minimized.coords = minimized.coords.detach()
    return minimized


def _proton_chi_torsions(pbt):
    if not hasattr(pbt, "opth_proton_chi_torsions"):
        pbt.opth_proton_chi_torsions = torch.as_tensor(
            proton_chi_torsion_mask(pbt.active_block_types, pbt.max_n_torsions),
            dtype=torch.bool,
            device=pbt.device,
        )
    return pbt.opth_proton_chi_torsions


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
