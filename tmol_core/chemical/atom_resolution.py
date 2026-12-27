"""Resolve local and cross-connection atom IDs from structural NumPy arrays."""

import numpy as np


def is_inter_block_atom(atom, connection):
    """As in the native UAID resolver, an explicit local atom takes precedence."""
    return (atom == -1) & (connection >= 0)


def resolve_selected_uaids(
    uaids,
    pose,
    block,
    block_type,
    block_coord_offset,
    inter_res_conn,
    atom_downstream_of_conn,
):
    """Resolve UAIDs at explicit broadcastable pose/block positions."""
    uaids = np.asarray(uaids, dtype=np.int64)
    atom, conn, sep = uaids[..., 0], uaids[..., 1], uaids[..., 2]
    real = block_type[pose, block] >= 0
    is_inter = is_inter_block_atom(atom, conn) & real
    if not np.any(is_inter):
        return (
            pose,
            np.asarray(block_coord_offset[pose, block], dtype=np.int64) + atom,
            (atom >= 0) & real,
        )
    p_arr, b_arr, a_arr, c_arr, s_arr = np.broadcast_arrays(
        pose, block, atom, conn, sep
    )
    shape = p_arr.shape
    local = a_arr.astype(np.int64, copy=True).ravel()
    target = b_arr.astype(np.intp, copy=True).ravel()
    ok = np.broadcast_to((a_arr >= 0) & real, shape).astype(bool, copy=True).ravel()
    inter = np.flatnonzero(np.broadcast_to(is_inter, shape).ravel())
    if inter_res_conn.shape[2] and atom_downstream_of_conn.shape[1]:
        ip = p_arr.ravel()[inter]
        ib = b_arr.ravel()[inter]
        ic = c_arr.ravel()[inter]
        isep = s_arr.ravel()[inter]
        in_r = ic < inter_res_conn.shape[2]
        partner = inter_res_conn[ip, ib, np.where(in_r, ic, 0)]
        ob = np.where(in_r, partner[..., 0], -1)
        oc = np.where(in_r, partner[..., 1], -1)
        ob_safe = np.maximum(ob, 0)
        tbt = block_type[ip, ob_safe]
        ds_ok = (
            (ob >= 0)
            & (oc >= 0)
            & (tbt >= 0)
            & (oc < atom_downstream_of_conn.shape[1])
            & (isep >= 0)
            & (isep < atom_downstream_of_conn.shape[2])
        )
        loc = np.where(
            ds_ok,
            atom_downstream_of_conn[
                np.maximum(tbt, 0),
                np.where(ds_ok, oc, 0),
                np.where(ds_ok, isep, 0),
            ],
            -1,
        ).astype(np.int64, copy=False)
        target[inter] = ob_safe
        local[inter] = loc
        ok[inter] = ds_ok & (loc >= 0)
    else:
        target[inter] = 0
        ok[inter] = False
    target_out = target.reshape(shape)
    local_out = local.reshape(shape)
    ok_out = ok.reshape(shape)
    if shape == ():
        target_out, local_out, ok_out = target_out[()], local_out[()], ok_out[()]
    return (
        pose,
        np.asarray(block_coord_offset[pose, target_out], dtype=np.int64) + local_out,
        ok_out,
    )


def resolve_uaids(
    uaids, block_type, block_coord_offset, inter_res_conn, atom_downstream_of_conn
):
    """Resolve padded UAIDs with leading pose/block axes."""
    trailing = (1,) * (uaids.ndim - 3)
    pose = np.arange(block_type.shape[0]).reshape((-1, 1) + trailing)
    block = np.arange(block_type.shape[1]).reshape((1, -1) + trailing)
    return resolve_selected_uaids(
        uaids,
        pose,
        block,
        block_type,
        block_coord_offset,
        inter_res_conn,
        atom_downstream_of_conn,
    )


def resolve_atom_id(
    pose,
    block,
    uaid,
    block_type,
    block_coord_offset,
    inter_res_conn,
    atom_downstream_of_conn,
    max_n_pose_atoms,
):
    """Resolve one UAID using structural scalar indexing, or return -1."""
    atom, conn, sep = (int(x) for x in uaid)
    if int(block_type[pose, block]) < 0:
        return -1
    if not is_inter_block_atom(atom, conn):
        target, local = block, atom
    else:
        if conn >= inter_res_conn.shape[2]:
            return -1
        partner = inter_res_conn[pose, block, conn]
        target, target_conn = int(partner[0]), int(partner[1])
        if target < 0 or target_conn < 0:
            return -1
        target_type = int(block_type[pose, target])
        if (
            target_type < 0
            or target_conn >= atom_downstream_of_conn.shape[1]
            or sep < 0
            or sep >= atom_downstream_of_conn.shape[2]
        ):
            return -1
        local = int(atom_downstream_of_conn[target_type, target_conn, sep])
    if local < 0:
        return -1
    return pose * max_n_pose_atoms + int(block_coord_offset[pose, target]) + local


def torsion_atom_indices(
    block_types,
    requests,
    block_type,
    block_coord_offset,
    inter_res_conn,
    atom_downstream_of_conn,
    max_n_pose_atoms,
):
    """Flat coordinate indices for requested (pose, block, torsion, name) rows."""
    if not requests:
        return np.empty((0, 4), dtype=np.int64)
    if len(requests) <= 2:
        return np.asarray(
            [
                [
                    resolve_atom_id(
                        p,
                        b,
                        u,
                        block_type,
                        block_coord_offset,
                        inter_res_conn,
                        atom_downstream_of_conn,
                        max_n_pose_atoms,
                    )
                    for u in block_types[int(block_type[p, b])].ordered_torsions[t]
                ]
                for p, b, t, _ in requests
            ],
            dtype=np.int64,
        )
    p, b, t, _ = zip(*requests)
    pose, block, torsion = (np.asarray(col, dtype=np.intp) for col in (p, b, t))
    types = block_type[pose, block]
    uniq, inv = np.unique(types, return_inverse=True)
    tables = [block_types[int(bt)].ordered_torsions for bt in uniq]
    n_tors = np.asarray([tbl.shape[0] for tbl in tables], dtype=np.intp)[inv]
    tor_idx = np.where(torsion < 0, torsion + n_tors, torsion)
    oob = (tor_idx < 0) | (tor_idx >= n_tors)
    if np.any(oob):
        bad = int(np.flatnonzero(oob)[0])
        raise IndexError(
            f"index {int(torsion[bad])} is out of bounds for axis 0 with size {int(n_tors[bad])}"
        )
    packed = np.full(
        (len(uniq), max((tbl.shape[0] for tbl in tables), default=0), 4, 3),
        -1,
        dtype=np.int32,
    )
    for i, tbl in enumerate(tables):
        packed[i, : tbl.shape[0]] = tbl
    uaids = packed[inv, tor_idx]
    pose_out, local, valid = resolve_selected_uaids(
        uaids,
        pose[:, None],
        block[:, None],
        block_type,
        block_coord_offset,
        inter_res_conn,
        atom_downstream_of_conn,
    )
    out = np.full(local.shape, -1, dtype=np.int64)
    out[valid] = (
        np.broadcast_to(pose_out, local.shape)[valid].astype(np.int64)
        * max_n_pose_atoms
        + local[valid]
    )
    return out
