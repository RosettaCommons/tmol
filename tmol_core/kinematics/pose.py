"""Cross-array validation for shared native pose assembly."""

import numpy as np

from tmol_core.array import fits_int32
from .check_fold_forest import validate_fold_forest

_INT32_MAX = int(np.iinfo(np.int32).max)


def _validate_block_atom_ranges(block_type, offsets, n_atoms, max_n_pose_atoms):
    """Validate non-overlapping physical atom spans and return per-pose block counts."""
    real = block_type != -1
    dense = real.all()
    if dense:
        starts = offsets.astype(np.int64, copy=False)
        bt_atoms = n_atoms[block_type]
    else:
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
    if dense:
        unordered = starts.shape[1] > 1 and np.any(starts[:, 1:] < ends[:, :-1])
        if unordered:
            pose = np.repeat(np.arange(len(starts), dtype=np.intp), starts.shape[1])
            starts, ends = starts.ravel(), ends.ravel()
    else:
        unordered = np.any((pose[1:] == pose[:-1]) & (starts[1:] < ends[:-1]))
    if unordered:
        order = np.lexsort((starts, pose))
        if np.any(
            (pose[order[1:]] == pose[order[:-1]])
            & (starts[order[1:]] < ends[order[:-1]])
        ):
            raise ValueError("Physical block atom ranges overlap")
    if 1 + bt_atoms.sum(dtype=np.int64) > _INT32_MAX:
        raise ValueError("Kinematic atom count exceeds native int32 indexing")
    if dense:
        return np.full(block_type.shape[0], block_type.shape[1], dtype=np.int64)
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


def _validate_connections_and_fold_edges(
    block_type, connections, edges, n_conn, polymeric
):
    # Narrow to the valid prefix at each check. Earlier rows and earlier
    # poses' fold edges take precedence over later connection errors.
    error = None
    target = connections[..., 0]
    active = target != -1
    if active.any():
        p, b, c = np.nonzero(active)
        t, pt = target[p, b, c], connections[p, b, c, 1]
        bt = block_type[p, b]
        bad = (t < -1) | (pt < 0) | (t >= block_type.shape[1]) | (bt < 0)
        if bad.any():
            i = bad.argmax()
            error = (
                p[i],
                (
                    "Active connections require nonnegative endpoint ports"
                    if t[i] < -1 or pt[i] < 0
                    else "Connection endpoint is outside physical blocks"
                ),
            )
            p, b, c, t, pt, bt = (a[:i] for a in (p, b, c, t, pt, bt))
        dest = block_type[p, t]
        bad = (dest < 0) | (c >= n_conn[bt]) | (pt >= n_conn[dest])
        if bad.any():
            i = bad.argmax()
            error = (p[i], "Connection endpoint is outside physical ports")
            p, b, c, t, pt = (a[:i] for a in (p, b, c, t, pt))
        back = connections[p, t, pt]
        bad = (back[:, 0] != b) | (back[:, 1] != c)
        if bad.any():
            error = (p[bad.argmax()], "Chemical connections must be reciprocal")

    for p, pose_edges in enumerate(edges.tolist()):
        if error is not None and p == error[0]:
            raise ValueError(error[1])
        bt_p, conn_p = block_type[p], connections[p]
        for kind, start, stop, index in pose_edges:
            if kind == 3:
                if not 0 <= index < int(n_conn[bt_p[start]]):
                    raise ValueError("Chemical fold edge uses an invalid source port")
                if int(conn_p[start, index, 0]) != stop:
                    raise ValueError("Chemical fold edge disagrees with connectivity")
            elif kind == 0 and start != stop:
                up = int(stop > start)
                step = 1 if up else -1
                bs = np.arange(start, stop, step, dtype=np.intp)
                bs_next = bs + step
                left_types = bt_p[start:stop] if up else bt_p[bs]
                right_types = bt_p[start + 1 : stop + 1] if up else bt_p[bs_next]
                left = polymeric[left_types, up]
                right = polymeric[right_types, 1 - up]
                bad = (
                    (left < 0)
                    | (left >= n_conn[left_types])
                    | (right < 0)
                    | (right >= n_conn[right_types])
                )
                # Check connectivity up to the first missing port, in traversal order.
                if bad.any():
                    first = bad.argmax()
                    bs, left, bs_next, right = (
                        a[:first] for a in (bs, left, bs_next, right)
                    )
                fwd = conn_p[bs, left]
                if np.any(fwd[:, 0] != bs_next) or np.any(fwd[:, 1] != right):
                    raise ValueError("Polymer fold edge crosses a chemical chain break")
                if len(bs) != len(bad):
                    raise ValueError("Polymer fold edge requires polymeric ports")
