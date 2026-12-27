"""Named torsion ownership and updates shared by the coordinate backends."""

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike

from tmol_core.chemical.atom_resolution import resolve_atom_id
from tmol_core.kinematics import NodeType
from tmol_core.kinematics.fold_forest import FoldForest
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.pose.query import (
    _IndexSelection,
    _measure_torsions,
    _torsion_requests,
    residue_label,
)
from tmol_core.runtime import backend_for_pose, to_numpy


def controlling_node(
    block_type_ind,
    block_in_and_first_out,
    uaid_for_torsion_by_inconn,
    offsets,
    connections,
    downstream_atoms,
    max_n_pose_atoms,
    kfo_for_atom,
    pose,
    block,
    torsion,
):
    """Forest node whose bond phi_c controls a named torsion, or -1.

    Phi_c and the requested torsion have slope +1: reversing the rotation axis
    and the controlled dihedral end cancels. Arrays may be structural views;
    executors own their placement and any device-to-host transfer.
    """
    block_type = int(block_type_ind[pose, block])
    in_conn = int(block_in_and_first_out[pose, block, 0])
    uaid = uaid_for_torsion_by_inconn[block_type, in_conn, torsion]
    atom = resolve_atom_id(
        pose,
        block,
        uaid,
        block_type_ind,
        offsets,
        connections,
        downstream_atoms,
        max_n_pose_atoms,
    )
    return -1 if atom == -1 else int(kfo_for_atom[atom])


def is_bonded_node(node, node_types):
    return node != -1 and int(node_types[node]) == NodeType.bond


def require_bonded_node(node, node_types, request):
    if not is_bonded_node(node, node_types):
        pose, block, _, name = request
        raise ValueError(
            f"torsion {name!r} on block {block} of pose {pose} is not a bonded "
            "degree of freedom under this fold forest"
        )


def torsion_targets(requests, values, degrees=True):
    """Broadcast a scalar target and convert the requested angles to radians."""
    targets = np.atleast_1d(to_numpy(values, dtype=np.float64))
    if len(targets) == 1 and len(requests) > 1:
        targets = np.repeat(targets, len(requests))
    if len(targets) != len(requests):
        raise ValueError("values must be a scalar or match the number of torsions")
    if degrees:
        targets = np.radians(targets)
    return targets


def torsion_deltas(requests, targets, current):
    """Reject undefined torsions before converting targets to angle updates."""
    if np.isnan(current).any():
        bad = requests[int(np.argmax(np.isnan(current)))]
        raise ValueError(
            f"torsion {bad[3]!r} on block {bad[1]} of pose {bad[0]} is undefined; "
            "it reaches a residue that is not present"
        )
    return targets - current


def collect_torsion_labels(pose_stack, pose, resolve_node, doftype):
    """Collect residue labels and bonded kinforest nodes for one pose."""
    labels, nodes = [], []
    pdb = getattr(pose_stack, "pdb_info", None)
    bti_row = None
    active = None
    if pdb is not None:
        bti_row = to_numpy(pose_stack.block_type_ind[pose])
        active = pose_stack.packed_block_types.active_block_types
    block_label_cache: dict[int, str] = {}
    for _, block, torsion, name in _torsion_requests(pose_stack, pose, None, None):
        node = resolve_node(pose, block, torsion)
        if is_bonded_node(node, doftype):
            res_lbl = block_label_cache.get(block)
            if res_lbl is None:
                if bti_row is not None:
                    res_lbl = (
                        f"{pdb.chain_labels[pose, block]} "
                        f"{int(pdb.residue_labels[pose, block])} "
                        f"{active[int(bti_row[block])].name3}"
                    )
                else:
                    res_lbl = residue_label(pose_stack, pose, block)
                block_label_cache[block] = res_lbl
            labels.append(f"{res_lbl} {name}")
            nodes.append(node)
    return labels, nodes


def set_named_torsions(
    pose_stack: PoseStack,
    poses: _IndexSelection,
    blocks: _IndexSelection,
    names: str | Iterable[str] | None,
    values: ArrayLike,
    fold_forest: FoldForest | None = None,
    *,
    degrees: bool = True,
) -> PoseStack:
    """Return a new pose stack with the requested torsions set.

    The fold forest determines which side of each bond moves. Supply angles
    in degrees by default, or pass ``degrees=False`` for radians. Assign each
    torsion at most once per pose and block.
    """
    requests = _torsion_requests(pose_stack, poses, blocks, names)
    # Match negative indices to their positive aliases after bounds checking.
    keys = {
        (int(p) % pose_stack.n_poses, int(b) % pose_stack.max_n_blocks, t)
        for p, b, t, _ in requests
    }
    if len(keys) != len(requests):
        raise ValueError("duplicate torsion assignment for the same pose and block")
    targets = torsion_targets(requests, values, degrees)
    current = _measure_torsions(pose_stack, requests, degrees=False)
    deltas = torsion_deltas(requests, targets, current)
    return backend_for_pose(pose_stack).apply_torsion_deltas(
        pose_stack, requests, deltas, fold_forest=fold_forest
    )
