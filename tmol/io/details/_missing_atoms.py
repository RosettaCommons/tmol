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
from tmol_core.io.context import build_missing_by_context, context_frame_xyz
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
    def backward(ctx, coord_dir, dist_dir):
        weights, *inputs = ctx.saved_tensors
        c_dir, d_dir = (
            torch.zeros_like(ref) if g is None else g.contiguous()
            for g, ref in ((coord_dir, inputs[0]), (dist_dir, inputs[10]))
        )
        coords, dist, grad_weights = _load_bridge().io_op(
            1, [*inputs, weights, c_dir, d_dir], 0.0, 2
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
        local = {
            **{a: out[build.pose, build.s + a] for a in build.known_atoms},
            **{n: out[build.pose, g] for n, g in build.node_global.items()},
        }
        for st in build.steps:
            off = build.chosen.get(st.axis, 0.0) if st.axis is not None else 0.0
            xyz = context_frame_xyz(
                local, st.refs, st.dist, st.theta, st.phi + off, torch
            )
            out[build.pose, build.s + st.atom] = local[st.atom] = xyz
        return {
            st.atom: local[st.atom].detach().cpu().double().numpy()
            for st in build.steps
        }

    conn_np, *rest_np = _numpy_from_tensors(
        pbt.conn_atom, missing, targets, offsets, block_types, connections
    )
    built = build_missing_by_context(
        pbt.active_block_types,
        pbt.chem_db.atom_types,
        conn_np,
        pose_coords.detach().cpu().double().numpy(),
        *rest_np,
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
    names = ("is_leaf_atom", "terminal_chi_sibling", "conformer_types") + (
        ("conformer_atoms",) if flags.has_conformer_frames else ()
    )
    for name, value in _pack_numpy_to_device(
        {name: getattr(flags, name) for name in names}, pbt.device
    ).items():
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
    a = pbt.build_missing_leaf_atom_icoor_ann
    dih = (coords.new_empty((0, 0)) if dihedrals is None else dihedrals).detach()
    args = [
        targets,
        missing,
        offsets,
        block_types,
        connections,
        pbt.n_atoms,
        pbt.atom_downstream_of_conn,
        a.anc_uaids,
        a.geom,
        a.anc_uaids_backup,
        a.geom_backup,
        dih,
    ]
    return _load_bridge().leaf_atoms(coords, args)


def _apply_h_geometric_completion(
    pbt,
    pose_coords,
    block_leaf_atom_is_missing,
    block_coord_offset,
    block_types,
    connections,
):
    dev = pose_coords.device
    if not getattr(pbt, "has_h_geometric_completion", True) or (
        dev.type == "cpu" and not block_leaf_atom_is_missing.any()
    ):
        return pose_coords
    a = pbt.h_completion_ann
    inputs = [
        pose_coords,
        block_types,
        block_coord_offset,
        connections,
        pbt.conn_atom,
        block_leaf_atom_is_missing,
        a.eligible,
        a.parent,
        a.neigh,
        a.n_neigh,
        a.dist.to(pose_coords.dtype),
        a.par_conn,
        a.n_par_conn,
    ]
    if dev.type == "mps":
        inputs = [x.cpu() for x in inputs]
    return complete_hydrogens(*inputs).to(dev)


def _resolve_conformer_rebuildable(
    pbt: PackedBlockTypes,
    block_types64: Tensor[torch.int64][:, :],
    bt_clamped: Tensor[torch.int64][:, :],
    block_atom_missing: Tensor[torch.bool][:, :, :],
    targets: Tensor[torch.bool][:, :, :],
    packer_atoms,
    selected_host: Optional[numpy.ndarray],
):
    if not pbt.has_conformer_frames or (
        selected_host is not None
        and (fh := getattr(pbt, "_leaf_atom_flags_host", None)) is not None
        and not numpy.any(
            (selected_host >= 0) & fh.conformer_types[numpy.maximum(selected_host, 0)]
        )
    ):
        return None, None, targets

    conf_u = ((block_types64 >= 0) & pbt.conformer_types[bt_clamped]).unsqueeze(-1)
    reb = pbt.conformer_atoms[bt_clamped]
    if packer_atoms is not None:
        from tmol_core.pack.input_completion import packer_atom_table

        types = (
            numpy.unique(selected_host[selected_host >= 0])
            if selected_host is not None
            else torch.unique(block_types64[block_types64 >= 0])
        ).tolist()
        tbl = torch.from_numpy(packer_atom_table(pbt, types, packer_atoms))
        reb = reb & ~tbl.to(block_types64.device)[bt_clamped]
    return conf_u, reb, targets | (conf_u & block_atom_missing & reb)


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
    pbt, dev = packed_block_types, packed_block_types.device
    bti64, real = block_types64, real_block_atoms
    _annotate_packed_block_types_atom_is_leaf_atom(pbt)
    _ensure_completion_tables(pbt)

    real_b, bt_c = bti64 != -1, bti64.clamp_min(0)
    n_at = torch.where(real_b, pbt.n_atoms[bt_c], 0)
    ends = torch.cumsum(n_at, dim=1, dtype=torch.int32)
    b_off, counts = ends - n_at, ends[:, -1, None]
    if _selected_host is not None:
        nh = numpy.where(
            _selected_host >= 0,
            pbt.host_data.n_atoms[numpy.maximum(_selected_host, 0)],
            0,
        )
        max_pa = int(nh.sum(axis=1).max()) if nh.size else 0
    else:
        max_pa = int(counts.max()) if counts.numel() else 0
    pose_real = torch.arange(max_pa, device=dev) < counts
    is_leaf = real_b.unsqueeze(-1) & pbt.is_leaf_atom[bt_c]
    sib = pbt.terminal_chi_sibling[bt_c]
    tchi = (
        block_atom_missing
        & real
        & (sib >= 0)
        & (bti64 >= 0).unsqueeze(-1)
        & torch.gather(real & ~block_atom_missing, 2, sib.clamp_min(0))
    )
    leaf_miss = (is_leaf & block_atom_missing) | tchi
    n_p = bti64.shape[0]
    a_off = torch.arange(pbt.max_n_atoms, dtype=torch.int64, device=dev)
    flat_dst = torch.where(
        real, b_off.to(torch.int64).unsqueeze(-1) + a_off, max_pa
    ).reshape(n_p, -1)

    def pose_mask(bm):
        return torch.zeros((n_p, max_pa + 1), dtype=torch.bool, device=dev).scatter_(
            1, flat_dst, bm.reshape(n_p, -1)
        )[:, :max_pa]

    pose_miss = pose_mask(block_atom_missing)
    has_miss = torch.any(block_atom_missing & ~(is_leaf | tchi), dim=2)
    bti32 = bti64.to(torch.int32)
    common = (b_off, bti32, inter_residue_connections)

    conf_u, reb, targets = _resolve_conformer_rebuildable(
        pbt, bti64, bt_c, block_atom_missing, leaf_miss, packer_atoms, _selected_host
    )
    pose_coords = block_coords.new_zeros((n_p, max_pa + 1, 3)).scatter(
        1, flat_dst.unsqueeze(-1).expand(-1, -1, 3), block_coords.reshape(n_p, -1, 3)
    )[:, :max_pa]
    if conf_u is not None:
        ctx = (
            conf_u & block_atom_missing & reb & (pbt.atom_is_hydrogen[bt_c] == 0) & real
        )
        if torch.any(ctx):
            pose_coords, p_built = _build_missing_by_context(
                pbt, pose_coords, pose_miss, pose_mask(ctx), *common, heavy_only=True
            )
            b_built = torch.zeros_like(block_atom_missing)
            b_built[real] = p_built[pose_real]
            pose_miss = pose_miss & ~p_built
            block_atom_missing = block_atom_missing & ~b_built
            targets = targets & ~b_built

    pose_coords = _build_coords_from_icoors(
        pbt, pose_coords, targets, pose_miss, *common
    )
    if conf_u is not None and torch.any(conf_u & block_atom_missing):
        rem, mp = block_atom_missing.clone(), torch.isnan(pose_coords).any(dim=-1)
        while True:
            rem[real] = mp[pose_real]
            targets = rem & conf_u & real & reb
            if not torch.any(targets):
                break
            built = _build_coords_from_icoors(pbt, pose_coords, targets, mp, *common)
            new_mp = torch.isnan(built).any(dim=-1)
            if torch.equal(new_mp, mp):
                built, _ = _build_missing_by_context(
                    pbt, built, mp, pose_mask(targets), *common, heavy_only=False
                )
                new_mp = torch.isnan(built).any(dim=-1)
                if torch.equal(new_mp, mp):
                    break
            pose_coords, mp = built, new_mp
        block_atom_missing = rem

    if conf_u is not None or fail_on_missing_nonleaf_atoms:
        miss_nl = block_atom_missing & ~pbt.is_leaf_atom[bt_c] & ~tchi & real
        if conf_u is not None:
            has_miss = torch.any(miss_nl, dim=-1)
        if fail_on_missing_nonleaf_atoms and torch.any(has_miss):
            raise ValueError(
                "\n".join(
                    f"Error: missing non-leaf atom {bt.atoms[ai].name} on residue {bi} "
                    f"{bt.name} on pose {pi} real res? True"
                    for pi, bi, ai in torch.nonzero(miss_nl).cpu().tolist()
                    for bt in (pbt.active_block_types[int(bti32[pi, bi])],)
                )
            )

    pose_coords = _apply_h_geometric_completion(pbt, pose_coords, leaf_miss, *common)
    return pose_coords, b_off, real, pose_real, has_miss


def _optimize_hydrogens(
    pose_stack: PoseStack,
    sfxn,
    seed: int | None = None,
    minimize: bool = False,
    flip_NHQ: bool = False,
):
    from tmol.pack._pack_rotamers import _build_missing_sidechains

    dev, dih_dev = pose_stack.device, None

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
        nonlocal dih_dev
        if dih_dev is None:
            dih_dev = torch.as_tensor(dihedrals, dtype=coords.dtype, device=dev)
        return _build_coords_from_icoors(
            packed.packed_block_types,
            coords,
            torch.as_tensor(targets, dtype=torch.bool, device=dev),
            torch.as_tensor(missing_atoms, dtype=torch.bool, device=dev),
            packed.block_coord_offset,
            packed.block_type_ind,
            packed.inter_residue_connections,
            dihedrals=dih_dev,
        )

    return optimize_hydrogens_pose(
        pose_stack,
        pack=pack,
        measure_plan=lambda orig, pk: measure_opth_dihedrals_pose(
            orig,
            pk,
            pk.packed_block_types.build_missing_leaf_atom_icoor_ann.anc_uaids,
            pk.packed_block_types.atom_downstream_of_conn,
            flip_NHQ=flip_NHQ,
        ),
        rebuild_wave=rebuild_wave,
        flip_NHQ=flip_NHQ,
    )


def _minimize_proton_chis(pose_stack: PoseStack, sfxn) -> PoseStack:
    from tmol.kinematics._kinematics import MoveMap
    from tmol.optimization._minimizers import run_kin_min

    with torch.enable_grad():
        out = minimize_proton_chis_pose(
            pose_stack, sfxn, move_map_cls=MoveMap, run_kin_min=run_kin_min
        )
    if out is not pose_stack:
        out.coords = out.coords.detach()
    return out


def _block_atoms(pose: PoseStack):
    pbt, bti = pose.packed_block_types, pose.block_type_ind64
    n_at = torch.where(bti >= 0, pbt.n_atoms[bti.clamp_min(0)], 0)
    return torch.nonzero(
        torch.arange(pbt.max_n_atoms, device=pose.device) < n_at.unsqueeze(-1),
        as_tuple=True,
    )


def _resolve_uaids(pose: PoseStack, pose_ind, block_ind, uaids):
    pbt, dev = pose.packed_block_types, pose.device
    p, b, u = (
        torch.as_tensor(x, dtype=torch.int64, device=dev)
        for x in (pose_ind, block_ind, uaids)
    )
    atom, conn, sep = u.unbind(-1)
    bti, conns = pose.block_type_ind64, pose.inter_residue_connections64
    ds = pbt.atom_downstream_of_conn
    real = bti[p, b] >= 0
    if conns.shape[2] and ds.shape[1] and ds.shape[2]:
        cc = conn.clamp(0, conns.shape[2] - 1)
        is_inter = (atom == -1) & (conn == cc)
        ob, oc = conns[p, b, cc].unbind(-1)
        ob_s = ob.clamp_min(0)
        tbt = bti[p, ob_s]
        oc_c, sep_c = oc.clamp(0, ds.shape[1] - 1), sep.clamp(0, ds.shape[2] - 1)
        loc_i = ds[tbt.clamp_min(0), oc_c, sep_c]
        i_ok = (
            is_inter
            & (ob >= 0)
            & (oc == oc_c)
            & (sep == sep_c)
            & (tbt >= 0)
            & (loc_i >= 0)
        )
        tb, la = torch.where(is_inter, ob_s, b), torch.where(is_inter, loc_i, atom)
        ok = real & (i_ok | (atom >= 0))
    else:
        tb, la, ok = b, atom, real & (atom >= 0)
    return torch.where(ok, pose.block_coord_offset64[p, tb] + la, -1)
