"""Host layout for the portable OptH record used by both frontends."""

from typing import Any, NamedTuple

import numpy as np

from tmol_core.runtime import to_numpy
from tmol_core.scoring.plan import rotamer_indices
from tmol_core.pack.chi import chi4_by_defining_atom, ring_chi_phi_c_corrections
from tmol_core.pack.conformer_layout import prepare_conformer_layout
from tmol_core.pack.conformer_merge import (
    prepare_conformer_merge,
    run_conformer_samplers,
)


def pose_score_inputs(pose):
    """Common native scorer operands in archive order."""
    return (
        pose.rot_coord_offset,
        pose.pose_ind_for_atom,
        pose.first_rot_for_block,
        pose.block_type_ind,
        pose.block_ind_for_rot,
        pose.pose_ind_for_rot,
        pose.block_type_ind_for_rot,
        pose.n_rots_for_pose,
        pose.rot_offset_for_pose,
        pose.n_rots_for_block,
        pose.rot_offset_for_block,
        pose.max_n_rots_per_pose,
    )


def rotamer_score_indices(rotamers):
    offsets, *indices = rotamer_indices(rotamers)
    return (
        offsets,
        rotamers.pose_ind_for_atom,
        *indices,
        rotamers.block_type_ind_for_rot,
    )


class RotamerScoreInputs(NamedTuple):
    """The fields of a RotamerSet stored in the native common argument order."""

    coord_offset_for_rot: Any
    pose_ind_for_atom: Any
    first_rot_for_block: Any
    first_rot_block_type: Any
    block_ind_for_rot: Any
    pose_for_rot: Any
    block_type_ind_for_rot: Any
    n_rots_for_pose: Any
    rot_offset_for_pose: Any
    n_rots_for_block: Any
    rot_offset_for_block: Any
    group_for_block: Any
    max_n_rots_per_pose: int


def rotamer_score_inputs(rot, groups):
    """For a rotamer set each block starts at its global rotamer offset."""
    return RotamerScoreInputs(
        *rotamer_score_indices(rot),
        rot.n_rots_for_pose,
        rot.rot_offset_for_pose,
        rot.n_rots_for_block,
        rot.rot_offset_for_block,
        groups,
        rot.max_n_rots_per_pose,
    )


def conformer_record(pose_stack, task, rotamers, packed_kin, *, copy_counts=None):
    """Serialize sampler destinations and both forests once during preparation."""
    pbt = pose_stack.packed_block_types
    _, samples = run_conformer_samplers(
        task.conformer_samplers, pose_stack, task, copy_counts=copy_counts
    )
    merge = prepare_conformer_merge(samples)
    types = to_numpy(rotamers.block_type_ind_for_rot, np.int64)
    if not np.array_equal(to_numpy(task.cons_bt_block_type)[merge.considered], types):
        raise ValueError("OptH sample layout changed during preparation")
    offsets = to_numpy(rotamers.coord_offset_for_rot, np.int64)
    n_total = int(rotamers.coords.shape[0])
    n_atoms_by_type = to_numpy(pbt.n_atoms, np.int32)
    tgt_layout = prepare_conformer_layout(
        packed_kin, pbt.max_n_atoms, n_atoms_by_type, types.astype(np.int32)
    )

    bti = to_numpy(pose_stack.block_type_ind, np.int64)
    src_types = bti.ravel().astype(np.int32)
    real_blk = src_types >= 0
    bco = to_numpy(pose_stack.block_coord_offset, np.int64)
    coord_offsets = (
        bco
        + np.arange(pose_stack.n_poses, dtype=np.int64)[:, None]
        * pose_stack.coords.shape[1]
    ).ravel()
    src_layout = prepare_conformer_layout(
        packed_kin,
        pbt.max_n_atoms,
        n_atoms_by_type,
        src_types[real_blk],
        coord_offsets[real_blk].astype(np.int32),
    )

    src_offsets = np.zeros(src_types.shape, np.int64)
    src_offsets[real_blk] = src_layout.offsets
    owners = np.repeat(np.arange(len(types)), tgt_layout.n_atoms)
    atom_in_rot = np.arange(n_total, dtype=np.int64) - offsets[owners]
    pose_for_rot = to_numpy(rotamers.pose_for_rot, np.int64)
    blk_for_rot = to_numpy(rotamers.block_ind_for_rot, np.int64)
    src_blocks = pose_for_rot * bti.shape[1] + blk_for_rot
    dof_source = src_offsets[src_blocks[owners]] + atom_in_rot + 1

    kfidx = np.asarray(packed_kin.kinforest_idx, np.int64)
    chi4 = np.asarray(
        chi4_by_defining_atom(pbt.active_block_types, pbt.max_n_atoms), np.int64
    )
    ring = np.asarray(
        ring_chi_phi_c_corrections(pbt.active_block_types, pbt.max_n_atoms), np.float32
    )

    chi_t, chi_i, copied = [], [], []
    corr_t, corr_a, corr_v, chi_int = [], [], [], []
    for sample, idx in zip(samples, merge.destinations, strict=True):
        if not idx.size:
            continue
        vals = sample[2]
        if vals.get("copy_input_coordinates"):
            copied.append(idx)
        if "chi_for_rotamers" not in vals:
            continue
        defining = to_numpy(vals["chi_defining_atom_for_rotamer"], np.int64)
        intended = to_numpy(vals["chi_for_rotamers"], np.float32)
        bt, off, safe = types[idx, None], offsets[idx, None], np.maximum(defining, 0)
        target = kfidx[bt, safe] + off + 1
        sel = defining >= 0
        four = chi4[bt, safe]
        valid = (sel & np.all(four >= 0, axis=-1)).ravel()
        chi_t.append(target[sel])
        chi_i.append((intended - ring[bt, safe])[sel])
        corr_t.append(np.where(valid, target.ravel(), 0))
        corr_a.append(np.where(four >= 0, four + off[..., None], 0).reshape(-1, 4))
        corr_v.append(valid)
        chi_int.append(intended.ravel())

    def cat_np(rows: list[np.ndarray], shape: tuple[int, ...], dt: Any) -> np.ndarray:
        return (
            np.ascontiguousarray(np.concatenate(rows), dtype=dt)
            if rows
            else np.empty(shape, dtype=dt)
        )

    is_copied = np.zeros(len(types), dtype=bool)
    if copied:
        is_copied[np.concatenate(copied)] = True
    copy_t = np.arange(n_total, dtype=np.int64)[is_copied[owners]]
    co = owners[copy_t]
    copy_s = (
        pose_for_rot[co] * pose_stack.coords.shape[1]
        + bco[pose_for_rot[co], blk_for_rot[co]]
        + atom_in_rot[copy_t]
    ).astype(np.int64)

    return {
        "original_forest": tuple(
            np.ascontiguousarray(src_layout.forest[i], np.int32) for i in range(6)
        ),
        "conformer_forest": np.ascontiguousarray(tgt_layout.forest.T, np.int32),
        "nodes": np.ascontiguousarray(tgt_layout.nodes, np.int32),
        "scans": np.ascontiguousarray(tgt_layout.scans, np.int32),
        "generations": np.ascontiguousarray(tgt_layout.gens, np.int32),
        "dof_source": np.ascontiguousarray(dof_source, np.int64),
        "chi_target": cat_np(chi_t, (0,), np.int64),
        "chi_initial": cat_np(chi_i, (0,), np.float32),
        "correction_target": cat_np(corr_t, (0,), np.int64),
        "correction_atoms": cat_np(corr_a, (0, 4), np.int64),
        "correction_valid": cat_np(corr_v, (0,), bool),
        "chi_intended": cat_np(chi_int, (0,), np.float64),
        "copy_target": np.ascontiguousarray(copy_t, np.int64),
        "copy_source": np.ascontiguousarray(copy_s, np.int64),
        "rotamer_indices": {
            "n_rots_for_pose": to_numpy(rotamers.n_rots_for_pose, np.int64),
            "rot_offset_for_pose": to_numpy(rotamers.rot_offset_for_pose, np.int64),
            "n_rots_for_block": to_numpy(rotamers.n_rots_for_block, np.int64),
            "rot_offset_for_block": to_numpy(rotamers.rot_offset_for_block, np.int64),
            "pose_for_rot": pose_for_rot,
            "block_ind_for_rot": blk_for_rot.astype(np.int32),
            "coord_offset_for_rot": offsets.astype(np.int32),
        },
        "coordinate_shape": tuple(int(d) for d in pose_stack.coords.shape),
    }


def flat_chi_correction(target, points, n_atoms, zero, columns):
    """Address the native chi kernel directly in the prepared forest.

    All indices are already global. Use one zero-offset conformer with one
    column per torsion. The kernel adds one for the forest root at the target.
    """
    if points.shape != (len(target), 4) or not bool(
        ((target > 0) & (target <= n_atoms)).all()
        & ((points > 0) & (points <= n_atoms)).all()
    ):
        raise ValueError("Invalid OptH chi correction layout")
    return zero, zero, zero, columns[None], points[None], (target - 1)[None]


def packing_topology(pose_stack):
    """Map the real atoms in each padded pose to the packed coordinate array."""
    pbt = pose_stack.packed_block_types
    bti = to_numpy(pose_stack.block_type_ind, np.int64)
    bco = to_numpy(pose_stack.block_coord_offset, np.int64)
    counts_blk = to_numpy(pbt.n_atoms)[np.maximum(bti, 0)]
    atom_grid = np.arange(pbt.max_n_atoms, dtype=np.int64)[None, None, :]
    poses_idx, blocks_idx, atoms_idx = np.where(
        (bti >= 0)[..., None] & (atom_grid < counts_blk[..., None])
    )
    dest = (
        poses_idx * pose_stack.coords.shape[1] + bco[poses_idx, blocks_idx] + atoms_idx
    ).astype(np.int64)
    return {
        "block_types": bti.copy(),
        "n_types": int(pbt.n_types),
        "destination": np.ascontiguousarray(dest, np.int64),
        "pose_for_atom": np.ascontiguousarray(poses_idx, np.int64),
        "block_for_atom": np.ascontiguousarray(blocks_idx, np.int64),
        "atom_in_block": np.ascontiguousarray(atoms_idx, np.int64),
    }
