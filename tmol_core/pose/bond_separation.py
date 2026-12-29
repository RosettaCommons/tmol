"""Sparse, capped shortest paths between molecular residue connections."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import attr
import numpy as np
from scipy.sparse import csr_matrix

from tmol_core.chemical.constants import MAX_SIG_BOND_SEPARATION
from tmol_core.runtime import (
    Array,
    Device,
    backend_for_array,
    backend_for_device,
    register_pytree_class,
    to_numpy,
)


def _take_axis0(arr: Any, idx: Any) -> Any:
    """Index axis 0, using index_select for 1-D integer Torch tensors."""
    if (
        not isinstance(idx, slice)
        and hasattr(arr, "index_select")
        and getattr(idx, "ndim", 0) == 1
        and str(getattr(idx, "dtype", "")) in ("torch.int64", "torch.int32")
    ):
        if idx.device.type == "cpu" and arr.device.type != "cpu":
            idx = idx.to(arr.device)
        idx = idx.where(idx >= 0, idx + arr.shape[0])
        return arr.index_select(0, idx)
    return arr[idx]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class InterBlockBondsepData:
    near_blocks: np.ndarray
    bondsep: np.ndarray

    @classmethod
    def empty(cls, n_poses, max_n_blocks, max_n_conn, n_slots):
        sh, cap = (n_poses, max_n_blocks, n_slots), MAX_SIG_BOND_SEPARATION
        near = np.full((*sh, 2), cap, dtype=np.int32)
        near[..., 0] = -1
        return cls(near, np.full((*sh, max_n_conn, max_n_conn), cap, dtype=np.int8))


def conn_intrablock_bond_sep_table(
    active_block_types, max_n_conn: int, *, fill: int = -1, cap: int | None = None
) -> np.ndarray:
    """Build ``[n_types, max_n_conn, max_n_conn]`` intra-block connection distances."""
    tbl = np.full((len(active_block_types), max_n_conn, max_n_conn), fill, np.int32)
    for i, bt in enumerate(active_block_types):
        if not (n := len(bt.connections)):
            continue
        c = bt.ordered_connection_atoms
        sub = bt.path_distance[np.ix_(c, c)]
        tbl[i, :n, :n] = (
            sub if cap is None else np.where(sub < 0, cap, np.minimum(sub, cap))
        )
    return tbl


def _csr_bool(src, dst, n_nodes):
    return csr_matrix(
        (np.ones(src.size, np.bool_), (src, dst)), shape=(n_nodes, n_nodes)
    )


def _close_zero(mat):
    while (nxt := mat + (mat @ mat)).nnz != mat.nnz:
        mat = nxt
    return mat


def _shortest_shells(n_nodes, u_src, u_dst, u_w, limit):
    """Compute disjoint sparse CSR distance shells 0..limit-1 plus >=limit direct edges."""
    m0 = u_w == 0
    diag_zero = bool(m0.any() and np.all(u_src[m0] == u_dst[m0]))
    full_diag = diag_zero and int(m0.sum()) == n_nodes
    adj = [None] * limit
    if not full_diag and m0.any():
        adj[0] = _csr_bool(u_src[m0], u_dst[m0], n_nodes)
    for w in range(1, limit):
        if (m := u_w == w).any():
            adj[w] = _csr_bool(u_src[m], u_dst[m], n_nodes)

    ar = np.arange(n_nodes, dtype=np.int32)
    shells: list[Any] = [None] * limit
    if full_diag:
        reached = _csr_bool(ar, ar, n_nodes)
    else:
        shells[0] = reached = (
            adj[0] if (adj[0] is None or diag_zero) else _close_zero(adj[0])
        )
    s0 = shells[0]
    for d in range(1, limit):
        terms = [
            shells[d - w] @ adj[w]
            for w in range(1, d)
            if adj[w] is not None and shells[d - w] is not None
        ]
        if adj[d] is not None:
            terms.append(adj[d])
            if not full_diag and s0 is not None:
                terms.append(s0 @ adj[d])
        if not terms:
            continue
        acc = terms[0]
        for term in terms[1:]:
            acc = acc + term
        if not diag_zero and s0 is not None:
            acc = acc + (acc @ s0)
        if reached is not None:
            acc = acc > reached
        if acc.nnz:
            shells[d] = acc
            reached = acc if reached is None else (reached + acc)

    parts = [(ar, ar, np.zeros(n_nodes, np.int8))] if full_diag else []
    for d, mat in enumerate(shells):
        if mat is not None and mat.nnz:
            rows = np.repeat(ar, np.diff(mat.indptr))
            parts.append((rows, mat.indices, np.full(mat.nnz, d, np.int8)))
    if (m_hi := u_w >= limit).any():
        hi_s, hi_d = u_src[m_hi], u_dst[m_hi]
        if reached is not None:
            seen = np.asarray(reached[hi_s, hi_d]).ravel()
            hi_s, hi_d = hi_s[~seen], hi_d[~seen]
        if hi_s.size:
            parts.append((hi_s, hi_d, np.full(hi_s.size, limit, np.int8)))
    return tuple(np.concatenate(col) for col in zip(*parts))


def _extract_linear_chain_edges(conns, valid_c, has_edge):
    """Validate that all edges are symmetric |b1-b2|==1 single bridges."""
    pb, pc = conns[..., 0], conns[..., 1]
    n_p, n_b = conns.shape[:2]
    diff = pb - np.arange(n_b, dtype=np.int32)[None, :, None]
    ir, il = has_edge & (diff == 1), has_edge & (diff == -1)
    if (has_edge & ~(valid_c & (ir | il))).any() or ir[:, -1].any() or il[:, 0].any():
        return None
    right, left = ir[:, :-1], il[:, 1:]
    cnt = right.sum(axis=-1)
    if (cnt > 1).any() or not np.array_equal(cnt, left.sum(axis=-1)):
        return None
    hr, up, dp = cnt == 1, right.argmax(axis=-1), left.argmax(axis=-1)
    p_idx, b_l = np.arange(n_p)[:, None], np.arange(n_b - 1)[None, :]
    bad = (pc[:, :-1][p_idx, b_l, up] != dp) | (pc[:, 1:][p_idx, b_l, dp] != up)
    return None if np.any(hr & bad) else (hr, up, dp)


def _validated_intra_d0(intra, valid_c, limit):
    """Validate finite, non-negative, int32-range, zero-diag, symmetric intra sep."""
    vp = valid_c[:, :, :, None] & valid_c[:, :, None, :]
    i32_max, kind = np.iinfo(np.int32).max, intra.dtype.kind
    if kind not in "fiu" or (vp & (intra < 0)).any():
        return None
    if kind == "f":
        hi_f = float(np.finfo(intra.dtype).max) > i32_max and np.any(
            vp & (intra >= float(i32_max + 1))
        )
        if np.any(vp & ~np.isfinite(intra)) or hi_f:
            return None
    elif np.iinfo(intra.dtype).max > i32_max and np.any(
        vp & (intra > intra.dtype.type(i32_max))
    ):
        return None
    if np.any(valid_c & (np.diagonal(intra, axis1=-2, axis2=-1) != 0)):
        return None
    d0 = np.minimum(np.where(vp, intra, limit), limit).astype(np.int8, copy=False)
    return d0 if np.array_equal(d0, d0.swapaxes(-1, -2)) else None


def _linear_chain_bondsep(
    counts: np.ndarray, intra_separation: np.ndarray, connections: np.ndarray
) -> InterBlockBondsepData | None:
    """O(P*B*C^3) fast path (O(P*B*C^2) for C<=2) for symmetric |b1-b2|==1 edges."""
    lim = MAX_SIG_BOND_SEPARATION
    if (
        type(counts) is not np.ndarray
        or type(intra_separation) is not np.ndarray
        or type(connections) is not np.ndarray
        or connections.ndim != 4
        or connections.shape[3] != 2
    ):
        return None
    n_p, n_b, n_c = connections.shape[:3]
    if (
        not n_p
        or not n_b
        or not 1 <= n_c <= 16
        or counts.shape != (n_p, n_b)
        or intra_separation.shape != (n_p, n_b, n_c, n_c)
        or counts.dtype.kind not in ("i", "u")
        or connections.dtype.kind != "i"
        or np.any((counts < 0) | (counts > n_c))
    ):
        return None

    valid_c = np.arange(n_c, dtype=np.int32)[None, None, :] < counts[:, :, None]
    has_edge = connections[..., 0] != -1
    any_edge = bool(has_edge.any())
    edges = (
        _extract_linear_chain_edges(connections, valid_c, has_edge)
        if any_edge
        else None
    )
    if (any_edge and edges is None) or (
        d0 := _validated_intra_d0(intra_separation, valid_c, lim)
    ) is None:
        return None

    # Intra-block closure (trivial when every block has <=2 ports and diag == 0).
    max_c, cap8 = int(counts.max()), np.int8(lim)
    if max_c >= 3:
        for k in range(max_c):
            d0 = np.minimum(d0, d0[..., :, k : k + 1] + d0[..., k : k + 1, :])
        d0 = np.minimum(d0, cap8)

    # Propagate capped bridge distances across offsets k = 1 .. min(lim - 1, B - 1).
    k_entries: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    if edges is not None:
        hr, up, dp = edges
        p_idx, b_l = np.arange(n_p)[:, None], np.arange(n_b - 1)[None, :]
        exit_c = d0[:, :-1][p_idx, b_l, :, up]
        enter_c = d0[:, 1:][p_idx, b_l, dp, :]
        mid_c = d0[:, 1:-1][p_idx, b_l[:, :-1], dp[:, :-1], up[:, 1:]]
        br = br1 = np.where(hr, np.int8(1), cap8)
        for k in range(1, min(lim, n_b)):
            if k > 1:
                br = np.minimum(br[:, :-1] + mid_c[:, k - 2 :] + br1[:, k - 1 :], cap8)
            if not np.any(mk := br < lim):
                break
            dk = np.minimum(
                exit_c[:, : n_b - k, :, None]
                + br[:, :, None, None]
                + enter_c[:, k - 1 :, None, :],
                cap8,
            )
            k_entries.append((k, mk, br, dk))

    has_self = counts > 0
    row_len = has_self.astype(np.int32)
    for k, mk, _, _ in k_entries:
        row_len[:, :-k] += mk
        row_len[:, k:] += mk
    n_slots, n_rows = int(row_len.max()) + 1, n_p * n_b

    res = InterBlockBondsepData.empty(n_p, n_b, n_c, n_slots)
    near_f = res.near_blocks.reshape(n_rows * n_slots, 2)
    bsep_f = res.bondsep.reshape(n_rows * n_slots, n_c, n_c)
    cursor = np.arange(0, n_rows * n_slots, n_slots, dtype=np.int64).reshape(
        counts.shape
    )
    blocks = np.arange(n_b, dtype=np.int32)

    def scatter(k, mask, bridge, dist, *, rev=False):
        # Opposite diagonals share distances and differ only in endpoint order.
        w = n_b - k
        rows = cursor[:, k:] if rev else cursor[:, :w]
        partner = blocks[:w] if rev else blocks[k:]
        idx = Ellipsis if mask.all() else np.nonzero(mask)
        slot = rows[idx]
        near_f[slot, 0] = partner if idx is Ellipsis else partner[idx[1]]
        near_f[slot, 1] = bridge[idx] if k else 0
        vals = dist[idx]
        bsep_f[slot] = vals.swapaxes(-1, -2) if rev else vals
        rows[idx] += 1

    # Ascending partner order: -K .. -1, self, +1 .. +K.
    for entry in reversed(k_entries):
        scatter(*entry, rev=True)
    scatter(0, has_self, None, d0)
    for entry in k_entries:
        scatter(*entry)
    return res


def bondseparation_from_graph(counts, intra_separation, connections):
    """Resolve capped distances for counts[P,B], intra[P,B,C,C], links[P,B,C,2]."""
    counts, intra, conns = map(np.asarray, (counts, intra_separation, connections))
    n_p, n_b, n_c = conns.shape[:3]
    bc = counts.ravel().astype(np.int64)
    n_nodes, n_rows = int(bc.sum()), n_p * n_b
    if n_nodes == 0:
        return InterBlockBondsepData.empty(n_p, n_b, n_c, 1)
    if (fast := _linear_chain_bondsep(counts, intra, conns)) is not None:
        return fast

    node_start = np.cumsum(bc) - bc
    bc2 = bc * bc
    r_idx = np.repeat(np.arange(n_rows, dtype=np.int64), bc2)
    c1, c2 = np.divmod(_row_offsets(r_idx, bc2), bc[r_idx])
    first = node_start[r_idx]
    raw_w = intra.reshape(n_rows, n_c, n_c)[r_idx, c1, c2]
    if raw_w.dtype.kind == "f":
        i_w = np.where(
            np.isfinite(raw_w) & (raw_w > -1),
            np.minimum(raw_w, MAX_SIG_BOND_SEPARATION),
            -1,
        ).astype(np.int32)
    else:
        i_w = raw_w.astype(np.int32)

    fc = conns.reshape(n_rows, n_c, 2)
    e_row, c_from = np.nonzero(fc[..., 0] != -1)
    partner = fc[e_row, c_from]
    e_src = node_start[e_row] + c_from
    e_dst = node_start[(e_row // n_b) * n_b + partner[:, 0]] + partner[:, 1]

    u_src = np.concatenate((first + c1, e_src))
    u_dst = np.concatenate((first + c2, e_dst))
    u_w = np.concatenate((i_w, np.ones(e_src.shape[0], dtype=np.int32)))
    if e_row.size and np.any((e_row % n_b) == partner[:, 0]):
        key = u_src * n_nodes + u_dst
        order = np.argsort(key, kind="stable")
        sk = key[order]
        u_idx = order[np.concatenate((sk[:-1] != sk[1:], [True]))]
        u_src, u_dst, u_w = u_src[u_idx], u_dst[u_idx], u_w[u_idx]

    src, dst, sep = _shortest_shells(
        n_nodes, u_src, u_dst, u_w, MAX_SIG_BOND_SEPARATION
    )
    n_row = np.repeat(np.arange(n_rows, dtype=np.int64), bc)
    n_conn = np.arange(n_nodes, dtype=np.int64) - node_start[n_row]
    pkey, p_inv = np.unique(n_row[src] * n_b + n_row[dst] % n_b, return_inverse=True)
    prow, partners = np.divmod(pkey, n_b)
    n_slots, pslot = _row_slots(prow, n_rows)

    res = InterBlockBondsepData.empty(n_p, n_b, n_c, n_slots)
    near = res.near_blocks.reshape(n_rows, n_slots, 2)
    bsep = res.bondsep.reshape(n_rows, n_slots, n_c, n_c)
    near[prow, pslot, 0] = partners.astype(np.int32)
    er, es = prow[p_inv], pslot[p_inv]
    bsep[er, es, n_conn[src], n_conn[dst]] = sep
    if n_c > 0:
        np.minimum.at(near[..., 1], (er, es), sep.astype(np.int32))
    return res


def _row_offsets(rows, counts):
    return np.arange(rows.size, dtype=np.int64) - (np.cumsum(counts) - counts)[rows]


def _row_slots(rows, n_rows):
    """Assign consecutive sparse slots within sorted rows, reserving a sentinel."""
    counts = np.bincount(rows, minlength=n_rows)
    return int(counts.max(initial=0)) + 1, _row_offsets(rows, counts)


def compact_dense_bondsep(dense):
    """Pack dense capped graph distances [P, B, B, C, C] into sparse (near, bondsep)."""
    dense = np.asarray(dense)
    poses, blocks, _, ports, _ = dense.shape
    cap, pairs = MAX_SIG_BOND_SEPARATION, []
    for pose, tbl in enumerate(dense):
        if (hits := np.flatnonzero(tbl < cap)).size:
            keys = hits // (ports * ports)
            pairs.append(
                keys[np.concatenate(([True], keys[1:] != keys[:-1]))]
                + pose * blocks * blocks
            )
    if not pairs:
        out = InterBlockBondsepData.empty(poses, blocks, ports, 1)
    else:
        rows, partner = np.divmod(np.concatenate(pairs), blocks)
        slots, slot = _row_slots(rows, poses * blocks)
        out = InterBlockBondsepData.empty(poses, blocks, ports, slots)
        p, b = np.divmod(rows, blocks)
        sub = np.minimum(dense[p, b, partner], cap)
        out.near_blocks[p, b, slot, 0] = partner
        out.near_blocks[p, b, slot, 1] = sub.min(axis=(-1, -2))
        out.bondsep[p, b, slot] = sub
    return out.near_blocks, out.bondsep


def connect_residues(connections, pose, left, right, left_conn, right_conn):
    """Attach a bidirectional connection pair between two residue slots."""
    if left_conn < 0 or right_conn < 0:
        raise ValueError("requested bond has no matching residue connection")
    if np.any(connections[pose, left, left_conn] >= 0) or np.any(
        connections[pose, right, right_conn] >= 0
    ):
        raise ValueError("a residue connection cannot carry two bonds")
    connections[pose, left, left_conn] = right, right_conn
    connections[pose, right, right_conn] = left, left_conn


def build_pose_connections(pbt, block_types, chains, disulfides, explicit=None):
    """Construct the host [poses, blocks, max_n_conn, 2] inter-residue table."""
    poses, blocks = block_types.shape
    conns = np.full((poses, blocks, pbt.max_n_conn, 2), -1, np.int32)
    bts = pbt.active_block_types
    ups = np.array([bt.up_connection_ind for bt in bts], np.int32)
    downs = np.array([bt.down_connection_ind for bt in bts], np.int32)

    def connect_named(pose, row, l_, r_, ln, rn):
        lc = bts[row[l_]].connection_to_cidx.get(ln, -1)
        rc = bts[row[r_]].connection_to_cidx.get(rn, -1)
        connect_residues(conns, pose, l_, r_, lc, rc)

    for pose, row in enumerate(block_types):
        if explicit is None and len(ch := chains[pose]) > 1:
            r = row[: len(ch)]
            same = np.fromiter(
                (ch[i] == ch[i + 1] for i in range(len(ch) - 1)), bool, len(ch) - 1
            )
            up, dn = ups[np.maximum(r[:-1], 0)], downs[np.maximum(r[1:], 0)]
            ls = np.flatnonzero(
                same & (r[:-1] >= 0) & (r[1:] >= 0) & (up >= 0) & (dn >= 0)
            )
            if ls.size:
                lu, rd, rs = up[ls], dn[ls], ls + 1
                if np.any((rs[:-1] == ls[1:]) & (rd[:-1] == lu[1:])):
                    for l_, r_, u, d in zip(ls, rs, lu, rd):
                        connect_residues(conns, pose, int(l_), int(r_), int(u), int(d))
                else:
                    conns[pose, ls, lu] = np.stack((rs, rd), axis=1)
                    conns[pose, rs, rd] = np.stack((ls, lu), axis=1)
        for l_, r_ in disulfides[pose]:
            if not (0 <= l_ < blocks and 0 <= r_ < blocks) or l_ == r_:
                raise ValueError("invalid disulfide residue pair")
            if row[l_] < 0 or row[r_] < 0:
                raise ValueError("disulfide endpoints cannot be padding")
            connect_named(pose, row, l_, r_, "dslf", "dslf")
        for l_, ln, r_, rn in () if explicit is None else explicit[pose]:
            if (
                not isinstance(l_, (int, np.integer))
                or not isinstance(r_, (int, np.integer))
                or not (0 <= l_ < blocks and 0 <= r_ < blocks)
                or row[l_] < 0
                or row[r_] < 0
                or l_ == r_
            ):
                raise ValueError("invalid inter-residue bond endpoints")
            connect_named(pose, row, l_, r_, ln, rn)
    return conns


def bond_separation_for_pbt(pbt, block_types, connections):
    """Compute sparse InterBlockBondsepData from a palette and connection table."""
    slots, cap = connections.shape[2], MAX_SIG_BOND_SEPARATION
    cached = getattr(pbt, "_conn_intra_bondsep", None)
    if cached is not None and cached[0] == slots:
        type_counts, table = cached[1], cached[2]
    else:
        type_counts = to_numpy(pbt.n_conn)
        table = conn_intrablock_bond_sep_table(
            pbt.active_block_types, slots, fill=cap, cap=cap
        )
        object.__setattr__(pbt, "_conn_intra_bondsep", (slots, type_counts, table))
    bti, conns = to_numpy(block_types), to_numpy(connections)
    valid, safe = bti >= 0, np.maximum(bti, 0)
    return bondseparation_from_graph(
        np.where(valid, type_counts[safe], 0),
        np.where(valid[:, :, None, None], table[safe], cap),
        conns,
    )


@attr.s(auto_attribs=True, frozen=True)
class InterBlockBondsep:
    """Sparse block-pair connection bond separations below the cap."""

    near_blocks: Array  # [pose, block1, slot, (block2, min)] int32
    bondsep: Array  # [pose, block1, slot, conn1, conn2] int8

    n_poses = property(lambda self: int(self.near_blocks.shape[0]))
    max_n_blocks = property(lambda self: int(self.near_blocks.shape[1]))
    n_slots = property(lambda self: int(self.near_blocks.shape[2]))
    max_n_conn = property(lambda self: int(self.bondsep.shape[3]))
    device = property(
        lambda self: backend_for_array(self.bondsep).device_of(self.bondsep)
    )

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        p, b, c = self.n_poses, self.max_n_blocks, self.max_n_conn
        return (p, b, b, c, c)

    @classmethod
    def _from_host(
        cls, host: InterBlockBondsepData, b: Any, dev: Device
    ) -> InterBlockBondsep:
        return cls(
            near_blocks=b.from_numpy(host.near_blocks, device=dev),
            bondsep=b.from_numpy(host.bondsep, device=dev),
        )

    @classmethod
    def empty(
        cls,
        n_poses: int,
        max_n_blocks: int,
        max_n_conn: int,
        device: Device,
        n_slots: int,
    ) -> InterBlockBondsep:
        b = backend_for_device(device)
        host = InterBlockBondsepData.empty(n_poses, max_n_blocks, max_n_conn, n_slots)
        return cls._from_host(host, b, b.resolve_device(device))

    @classmethod
    def from_bonded_graph(
        cls, counts: Array, intra_separation: Array, connections: Array
    ) -> InterBlockBondsep:
        b = backend_for_array(connections)
        host = bondseparation_from_graph(
            b.to_numpy(counts), b.to_numpy(intra_separation), b.to_numpy(connections)
        )
        return cls._from_host(host, b, b.device_of(connections))

    @classmethod
    def from_pbt(
        cls, pbt: Any, block_types: Any, connections: Any, *, device: Device = None
    ) -> InterBlockBondsep:
        b = backend_for_array(pbt.n_atoms)
        dev = b.resolve_device(pbt.device if device is None else device)
        return cls._from_host(
            bond_separation_for_pbt(pbt, block_types, connections), b, dev
        )

    @classmethod
    def concatenate(
        cls, parts: Sequence[InterBlockBondsep], max_n_blocks: int, max_n_conn: int
    ) -> InterBlockBondsep:
        """Stack the poses of several tables, padding blocks and connections."""
        b, n_slots = backend_for_array(parts[0].bondsep), max(p.n_slots for p in parts)
        layout = [
            (p, (0, max_n_blocks - p.max_n_blocks, n_slots - p.n_slots)) for p in parts
        ]

        def pad(arr, pads, fill=MAX_SIG_BOND_SEPARATION):
            return (
                b.pad(arr, tuple((0, hi) for hi in pads), value=fill)
                if any(pads)
                else arr
            )

        with b.device_scope(parts[0].device):
            if any(any(pads) for _, pads in layout):
                n0 = b.concatenate(
                    [pad(p.near_blocks[..., 0], pd, -1) for p, pd in layout]
                )
                n1 = b.concatenate([pad(p.near_blocks[..., 1], pd) for p, pd in layout])
                near = b.stack((n0, n1), axis=-1)
            else:
                near = b.concatenate([p.near_blocks for p in parts])
            bsep = b.concatenate(
                [
                    pad(p.bondsep, pd + (max_n_conn - p.max_n_conn,) * 2)
                    for p, pd in layout
                ]
            )
            return cls(near_blocks=near, bondsep=bsep)

    def to_dense(self) -> Array:
        """Materialize the ``[pose, block1, block2, conn1, conn2]`` table."""
        b, dev = backend_for_array(self.bondsep), self.device
        n_p, n_b, _, n_c, _ = self.bondsep.shape
        with b.device_scope(dev):
            dense = b.full(
                (n_p, n_b, n_b + 1, n_c, n_c),
                MAX_SIG_BOND_SEPARATION,
                dtype=b.dtype("int8"),
                device=dev,
            )
            p = b.arange(n_p, dtype=b.idx_dtype, device=dev)[:, None, None]
            blk = b.arange(n_b, dtype=b.idx_dtype, device=dev)[None, :, None]
            nb = self.near_blocks[..., 0]
            partner = b.cast(b.where(nb >= 0, nb, n_b), b.idx_dtype)
            return b.scatter_set(dense, (p, blk, partner), self.bondsep)[:, :, :n_b]

    def _map(self, fn):
        return InterBlockBondsep(
            near_blocks=fn(self.near_blocks), bondsep=fn(self.bondsep)
        )

    def select_poses(self, start: int, stop: int) -> InterBlockBondsep:
        return self._map(lambda a: a[start:stop])

    def take_poses(self, indices: Any) -> InterBlockBondsep:
        return self._map(lambda a: _take_axis0(a, indices))

    def clone(self) -> InterBlockBondsep:
        return self._map(backend_for_array(self.bondsep).clone)

    def to(self, device: Device) -> InterBlockBondsep:
        b = backend_for_array(self.bondsep)
        dev = b.resolve_device(device)
        if b.device_of(self.near_blocks) == dev and b.device_of(self.bondsep) == dev:
            return self
        return self._map(lambda a: b.to_device(a, dev))


register_pytree_class(
    InterBlockBondsep,
    lambda s: ((s.near_blocks, s.bondsep), None),
    lambda _, c: InterBlockBondsep(near_blocks=c[0], bondsep=c[1]),
)
