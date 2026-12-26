"""Cross-array validation for shared native pose assembly."""

import numpy as np

from tmol_core.array import fits_int32
from .check_fold_forest import validate_fold_forest

_INT32_MAX = int(np.iinfo(np.int32).max)


def _validate_block_atom_ranges(block_type, offsets, n_atoms, max_n_pose_atoms):
    """Validate non-overlapping physical atom spans and return per-pose block counts."""
    real = block_type != -1
    if real.all():
        starts = offsets.astype(np.int64, copy=False)
        bt_atoms = n_atoms[block_type]
        ends = starts + bt_atoms
        if np.any(starts < 0) or np.any(ends > max_n_pose_atoms):
            raise ValueError("Physical atom range exceeds pose coordinate capacity")
        if starts.shape[1] > 1 and np.any(starts[:, 1:] < ends[:, :-1]):
            pose_idx = np.broadcast_to(
                np.arange(starts.shape[0], dtype=np.intp)[:, None], starts.shape
            ).ravel()
            s_flat = starts.ravel()
            e_flat = ends.ravel()
            order = np.lexsort((s_flat, pose_idx))
            if np.any(
                (pose_idx[order[1:]] == pose_idx[order[:-1]])
                & (s_flat[order[1:]] < e_flat[order[:-1]])
            ):
                raise ValueError("Physical block atom ranges overlap")
        if 1 + bt_atoms.sum(dtype=np.int64) > _INT32_MAX:
            raise ValueError("Kinematic atom count exceeds native int32 indexing")
        return np.full(block_type.shape[0], block_type.shape[1], dtype=np.int64)

    n_blocks = real.sum(axis=1)
    if np.any(n_blocks == 0):
        raise ValueError("Pose kinematics requires at least one block per pose")
    if np.any(real[:, 1:] & ~real[:, :-1]):
        raise ValueError("Real blocks must precede padded blocks")
    pose, block = np.nonzero(real)
    bt_atoms = n_atoms[block_type[pose, block]]
    starts = offsets[pose, block].astype(np.int64, copy=False)
    ends = starts + bt_atoms
    if np.any(starts < 0) or np.any(ends > max_n_pose_atoms):
        raise ValueError("Physical atom range exceeds pose coordinate capacity")
    if np.any((pose[1:] == pose[:-1]) & (starts[1:] < ends[:-1])):
        order = np.lexsort((starts, pose))
        if np.any(
            (pose[order[1:]] == pose[order[:-1]])
            & (starts[order[1:]] < ends[order[:-1]])
        ):
            raise ValueError("Physical block atom ranges overlap")
    if 1 + bt_atoms.sum(dtype=np.int64) > _INT32_MAX:
        raise ValueError("Kinematic atom count exceeds native int32 indexing")
    return n_blocks


def validate_pose_kinematics_inputs(
    block_type,
    block_coord_offset,
    inter_residue_connections,
    ff_edges,
    n_atoms,
    n_conn,
    polymeric_conn,
    max_n_pose_atoms,
):
    """Validate physical indexing before calling the typed native planner.

    Arrays are host metadata, independent of the coordinate execution device.
    Palette scan stencils must come from ``prepare_packed_kinematic_stencils``.
    Fold-forest validation retains the established polymer/jump/chemical rules.
    """
    values = []
    for name, value, rank in (
        ("block_type", block_type, 2),
        ("block_coord_offset", block_coord_offset, 2),
        ("inter_residue_connections", inter_residue_connections, 4),
        ("ff_edges", ff_edges, 3),
        ("n_atoms", n_atoms, 1),
        ("n_conn", n_conn, 1),
        ("polymeric_conn", polymeric_conn, 2),
    ):
        array = np.asarray(value)
        if array.ndim != rank or array.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a rank-{rank} integer array")
        if not fits_int32(array):
            raise ValueError(f"{name} exceeds native int32 indexing")
        values.append(array)
    block_type, offsets, connections, edges, n_atoms, n_conn, polymeric = values
    n_bt = len(n_atoms)
    if (
        offsets.shape != block_type.shape
        or connections.shape[:2] != block_type.shape
        or connections.shape[3] != 2
        or edges.shape[0] != block_type.shape[0]
        or edges.shape[2] != 4
        or n_atoms.shape != n_conn.shape
        or polymeric.shape != (n_bt, 2)
    ):
        raise ValueError("Incompatible pose kinematic metadata shapes")
    if not isinstance(max_n_pose_atoms, (int, np.integer)) or not (
        0 <= max_n_pose_atoms <= _INT32_MAX
    ):
        raise ValueError("Coordinate capacity must be a nonnegative int32 extent")
    if block_type.size == 0:
        raise ValueError("Pose kinematics requires at least one block per pose")
    if np.any(block_type < -1) or np.any(block_type >= n_bt):
        raise ValueError("Block type index is outside the prepared palette")
    if (
        np.any(n_atoms < 0)
        or np.any(n_conn < 0)
        or np.any(n_conn > connections.shape[2])
    ):
        raise ValueError("Palette atom/connection counts exceed pose capacities")

    n_blocks = _validate_block_atom_ranges(
        block_type, offsets, n_atoms, max_n_pose_atoms
    )
    validate_fold_forest(n_blocks, edges)
    _validate_connections_and_fold_edges(
        block_type, connections, edges, n_conn, polymeric
    )


def _validate_connections_slow(block_type, connections, edges, n_conn, polymeric):
    """Exact ordered error reporting when fast vectorized validation detects a fault."""
    n_poses, max_n_blocks = block_type.shape
    max_n_conn = connections.shape[2]
    for p in range(n_poses):
        for b in range(max_n_blocks):
            bt = int(block_type[p, b])
            for c in range(max_n_conn):
                target = int(connections[p, b, c, 0])
                port = int(connections[p, b, c, 1])
                if target == -1:
                    continue
                if target < -1 or port < 0:
                    raise ValueError(
                        "Active connections require nonnegative endpoint ports"
                    )
                if target >= max_n_blocks or bt < 0:
                    raise ValueError("Connection endpoint is outside physical blocks")
                dest_type = int(block_type[p, target])
                if (
                    dest_type < 0
                    or c >= int(n_conn[bt])
                    or port >= int(n_conn[dest_type])
                ):
                    raise ValueError("Connection endpoint is outside physical ports")
                if (
                    int(connections[p, target, port, 0]) != b
                    or int(connections[p, target, port, 1]) != c
                ):
                    raise ValueError("Chemical connections must be reciprocal")
        for e in range(edges.shape[1]):
            kind, start, stop, index = (int(x) for x in edges[p, e])
            if kind == 3:
                if not 0 <= index < int(n_conn[block_type[p, start]]):
                    raise ValueError("Chemical fold edge uses an invalid source port")
                if int(connections[p, start, index, 0]) != stop:
                    raise ValueError("Chemical fold edge disagrees with connectivity")
            elif kind == 0:
                direction = 1 if stop > start else -1
                outgoing = 1 if direction == 1 else 0
                incoming = 1 - outgoing
                for b in range(start, stop, direction):
                    left_type = int(block_type[p, b])
                    right_type = int(block_type[p, b + direction])
                    left = int(polymeric[left_type, outgoing])
                    right = int(polymeric[right_type, incoming])
                    if not 0 <= left < int(n_conn[left_type]) or not 0 <= right < int(
                        n_conn[right_type]
                    ):
                        raise ValueError("Polymer fold edge requires polymeric ports")
                    if (
                        int(connections[p, b, left, 0]) != b + direction
                        or int(connections[p, b, left, 1]) != right
                    ):
                        raise ValueError(
                            "Polymer fold edge crosses a chemical chain break"
                        )


def _validate_connections_and_fold_edges(
    block_type, connections, edges, n_conn, polymeric
):
    target = connections[:, :, :, 0]
    active = target != -1
    if active.any():
        p, b, c = np.nonzero(active)
        t = target[p, b, c]
        pt = connections[p, b, c, 1]
        bt = block_type[p, b]
        if (
            np.any(t < -1)
            or np.any(pt < 0)
            or np.any(t >= block_type.shape[1])
            or np.any(bt < 0)
        ):
            _validate_connections_slow(
                block_type, connections, edges, n_conn, polymeric
            )
            return
        dest_type = block_type[p, t]
        if (
            np.any(dest_type < 0)
            or np.any(c >= n_conn[bt])
            or np.any(pt >= n_conn[dest_type])
        ):
            _validate_connections_slow(
                block_type, connections, edges, n_conn, polymeric
            )
            return
        back = connections[p, t, pt]
        if np.any(back[:, 0] != b) or np.any(back[:, 1] != c):
            _validate_connections_slow(
                block_type, connections, edges, n_conn, polymeric
            )
            return

    for p, pose_edges in enumerate(edges.tolist()):
        bt_p = block_type[p]
        conn_p = connections[p]
        for kind, start, stop, index in pose_edges:
            if kind == 3:
                if not 0 <= index < int(n_conn[bt_p[start]]):
                    raise ValueError("Chemical fold edge uses an invalid source port")
                if int(conn_p[start, index, 0]) != stop:
                    raise ValueError("Chemical fold edge disagrees with connectivity")
            elif kind == 0 and start != stop:
                if stop > start:
                    bs = np.arange(start, stop, dtype=np.intp)
                    bs_next = bs + 1
                    left_types = bt_p[start:stop]
                    right_types = bt_p[start + 1 : stop + 1]
                    left = polymeric[left_types, 1]
                    right = polymeric[right_types, 0]
                else:
                    bs = np.arange(start, stop, -1, dtype=np.intp)
                    bs_next = bs - 1
                    left_types = bt_p[bs]
                    right_types = bt_p[bs_next]
                    left = polymeric[left_types, 0]
                    right = polymeric[right_types, 1]
                if (
                    np.any(left < 0)
                    or np.any(left >= n_conn[left_types])
                    or np.any(right < 0)
                    or np.any(right >= n_conn[right_types])
                ):
                    _validate_connections_slow(
                        block_type, connections, edges, n_conn, polymeric
                    )
                    return
                fwd = conn_p[bs, left]
                if np.any(fwd[:, 0] != bs_next) or np.any(fwd[:, 1] != right):
                    _validate_connections_slow(
                        block_type, connections, edges, n_conn, polymeric
                    )
                    return
