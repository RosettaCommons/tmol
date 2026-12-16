"""Equivalent block and atom masks for scoring and optimizer tests."""

import numpy as np

from tmol_core.runtime import backend_for_pose


def block_mask(pose, blocks):
    mask = np.zeros(pose.block_type_ind.shape, dtype=np.int32)
    mask[:, list(blocks)] = 1
    return backend_for_pose(pose).from_numpy(mask, device=pose.device)


def atom_mask(pose, blocks):
    mask = np.zeros(pose.coords.shape[:2], dtype=bool)
    for p in range(pose.n_poses):
        for block in blocks:
            if pose.is_real_block(p, block):
                start = int(pose.block_coord_offset[p, block])
                mask[p, start : start + pose.block_type(p, block).n_atoms] = True
    return backend_for_pose(pose).from_numpy(mask, device=pose.device)
