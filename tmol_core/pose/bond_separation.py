"""Sparse, capped shortest paths between molecular residue connections."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import attr
import numpy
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
    near_blocks: numpy.ndarray
    bondsep: numpy.ndarray

    @classmethod
    def empty(cls, n_poses, max_n_blocks, max_n_conn, n_slots):
        near = numpy.full(
            (n_poses, max_n_blocks, n_slots, 2),
            MAX_SIG_BOND_SEPARATION,
            dtype=numpy.int32,
        )
        near[..., 0] = -1
        return cls(
            near,
            numpy.full(
                (n_poses, max_n_blocks, n_slots, max_n_conn, max_n_conn),
                MAX_SIG_BOND_SEPARATION,
                dtype=numpy.int8,
            ),
        )


def conn_intrablock_bond_sep_table(
    active_block_types, max_n_conn: int, *, fill: int = -1, cap: int | None = None
) -> numpy.ndarray:
    """Build ``[n_types, max_n_conn, max_n_conn]`` intra-block connection distances."""
    table = numpy.full(
        (len(active_block_types), max_n_conn, max_n_conn), fill, dtype=numpy.int32
    )
    for i, bt in enumerate(active_block_types):
        n = len(bt.connections)
        if not n:
            continue
        sub = bt.path_distance[
            numpy.ix_(bt.ordered_connection_atoms, bt.ordered_connection_atoms)
        ]
        if cap is not None:
            sub = numpy.where(sub < 0, cap, numpy.minimum(sub, cap))
        table[i, :n, :n] = sub
    return table


def _close_zero(mat):
    while True:
        nxt = mat + (mat @ mat)
        if nxt.nnz == mat.nnz:
            return mat
        mat = nxt


def _shortest_shells(n_nodes, u_src, u_dst, u_w, limit):
    """Compute disjoint sparse CSR distance shells 0..limit-1 plus >=limit direct edges."""
    m0 = u_w == 0
    diag_zero = bool(m0.any() and numpy.all(u_src[m0] == u_dst[m0]))
    full_diag = diag_zero and int(m0.sum()) == n_nodes
    adj = [
        (
            csr_matrix(
                (numpy.ones(int(m.sum()), dtype=numpy.bool_), (u_src[m], u_dst[m])),
                shape=(n_nodes, n_nodes),
            )
            if (w > 0 or not full_diag) and (m := (u_w == w)).any()
            else None
        )
        for w in range(limit)
    ]
    ar = numpy.arange(n_nodes, dtype=numpy.int32)
    if full_diag:
        shells = [None] * limit
        reached = csr_matrix(
            (numpy.ones(n_nodes, dtype=numpy.bool_), (ar, ar)),
            shape=(n_nodes, n_nodes),
        )
    else:
        s0 = adj[0] if (adj[0] is None or diag_zero) else _close_zero(adj[0])
        shells, reached = [s0, *([None] * (limit - 1))], s0

    for d in range(1, limit):
        terms = [adj[d]] if adj[d] is not None else []
        terms.extend(
            shells[d - w] @ adj[w]
            for w in range(1, d)
            if adj[w] is not None and shells[d - w] is not None
        )
        if not full_diag and adj[d] is not None and shells[0] is not None:
            terms.append(shells[0] @ adj[d])
        if not terms:
            continue
        acc = terms[0]
        for term in terms[1:]:
            acc = acc + term
        if not diag_zero and shells[0] is not None:
            acc = acc + (acc @ shells[0])
        if reached is not None:
            acc = acc > reached
        if acc.nnz:
            shells[d] = acc
            reached = acc if reached is None else (reached + acc)

    parts = [(ar, ar, numpy.zeros(n_nodes, dtype=numpy.int8))] if full_diag else []
    for d, mat in enumerate(shells):
        if mat is not None and mat.nnz:
            parts.append(
                (
                    numpy.repeat(ar, numpy.diff(mat.indptr)),
                    mat.indices,
                    numpy.full(mat.nnz, d, dtype=numpy.int8),
                )
            )
    m_hi = u_w >= limit
    if m_hi.any():
        hi_src, hi_dst = u_src[m_hi], u_dst[m_hi]
        if reached is not None:
            seen = numpy.asarray(reached[hi_src, hi_dst]).ravel()
            hi_src, hi_dst = hi_src[~seen], hi_dst[~seen]
        if hi_src.size:
            parts.append(
                (hi_src, hi_dst, numpy.full(hi_src.size, limit, dtype=numpy.int8))
            )
    return tuple(numpy.concatenate(col) for col in zip(*parts))


def bondseparation_from_graph(counts, intra_separation, connections):
    """Resolve capped distances for counts[P,B], intra[P,B,C,C], links[P,B,C,2]."""
    counts, intra_separation, connections = (
        numpy.asarray(counts),
        numpy.asarray(intra_separation),
        numpy.asarray(connections),
    )
    n_poses, max_n_blocks, max_n_conn = connections.shape[:3]
    block_counts = counts.ravel().astype(numpy.int64)
    node_start = numpy.cumsum(block_counts) - block_counts
    n_nodes, n_rows = int(block_counts.sum()), n_poses * max_n_blocks
    if n_nodes == 0:
        return InterBlockBondsepData.empty(n_poses, max_n_blocks, max_n_conn, 1)

    bc2 = block_counts * block_counts
    r_idx = numpy.repeat(numpy.arange(n_rows, dtype=numpy.int64), bc2)
    loc = numpy.arange(int(bc2.sum()), dtype=numpy.int64) - numpy.repeat(
        numpy.cumsum(bc2) - bc2, bc2
    )
    bc_r = block_counts[r_idx]
    c1, c2 = loc // bc_r, loc % bc_r
    first = node_start[r_idx]
    i_w = intra_separation.reshape(n_rows, max_n_conn, max_n_conn)[
        r_idx, c1, c2
    ].astype(numpy.int32)

    flat_conns = connections.reshape(n_rows, max_n_conn, 2)
    e_row, c_from = numpy.nonzero(flat_conns[..., 0] != -1)
    partner = flat_conns[e_row, c_from]
    e_src = node_start[e_row] + c_from
    e_dst = (
        node_start[(e_row // max_n_blocks) * max_n_blocks + partner[:, 0]]
        + partner[:, 1]
    )

    u_src = numpy.concatenate((first + c1, e_src))
    u_dst = numpy.concatenate((first + c2, e_dst))
    u_w = numpy.concatenate((i_w, numpy.ones(e_src.shape[0], dtype=numpy.int32)))
    if e_row.size and numpy.any((e_row % max_n_blocks) == partner[:, 0]):
        key = u_src * n_nodes + u_dst
        order = numpy.argsort(key, kind="stable")
        sk = key[order]
        keep = numpy.empty(sk.shape[0], dtype=bool)
        keep[:-1] = sk[:-1] != sk[1:]
        keep[-1] = True
        u_idx = order[keep]
        u_src, u_dst, u_w = u_src[u_idx], u_dst[u_idx], u_w[u_idx]

    src, dst, sep = _shortest_shells(
        n_nodes, u_src, u_dst, u_w, MAX_SIG_BOND_SEPARATION
    )
    node_row = numpy.repeat(numpy.arange(n_rows, dtype=numpy.int64), block_counts)
    node_conn = numpy.arange(n_nodes, dtype=numpy.int64) - node_start[node_row]
    pair_key, pair_of_entry = numpy.unique(
        node_row[src] * max_n_blocks + node_row[dst] % max_n_blocks, return_inverse=True
    )
    pair_row = pair_key // max_n_blocks
    row_len = numpy.bincount(pair_row, minlength=n_rows)
    n_slots = int(row_len.max()) + 1 if n_rows else 1
    pair_slot = (
        numpy.arange(pair_key.shape[0], dtype=numpy.int64)
        - (numpy.cumsum(row_len) - row_len)[pair_row]
    )

    result = InterBlockBondsepData.empty(n_poses, max_n_blocks, max_n_conn, n_slots)
    near_blocks = result.near_blocks.reshape(n_rows, n_slots, 2)
    bondsep = result.bondsep.reshape(n_rows, n_slots, max_n_conn, max_n_conn)
    near_blocks[pair_row, pair_slot, 0] = (pair_key % max_n_blocks).astype(numpy.int32)
    er, es = pair_row[pair_of_entry], pair_slot[pair_of_entry]
    bondsep[er, es, node_conn[src], node_conn[dst]] = sep
    if max_n_conn > 0:
        numpy.minimum.at(near_blocks[..., 1], (er, es), sep.astype(numpy.int32))
    return result


def compact_dense_bondsep(dense):
    """Pack dense capped graph distances [P, B, B, C, C] into sparse (near, bondsep)."""
    dense = numpy.asarray(dense)
    poses, blocks, _, ports, _ = dense.shape
    cap = MAX_SIG_BOND_SEPARATION
    if not (poses and blocks and ports):
        empty = InterBlockBondsepData.empty(poses, blocks, ports, 1)
        return empty.near_blocks, empty.bondsep
    port2 = ports * ports
    p_parts, b_parts, q_parts = [], [], []
    counts = numpy.zeros((poses, blocks), dtype=numpy.int64)
    for p in range(poses):
        hits = numpy.flatnonzero(dense[p] < cap)
        if not hits.size:
            continue
        bq = hits // port2
        if bq.size > 1:
            bq = bq[numpy.concatenate(([True], bq[1:] != bq[:-1]))]
        b_i, q_i = bq // blocks, bq % blocks
        p_parts.append(numpy.full(bq.size, p, dtype=numpy.intp))
        b_parts.append(b_i)
        q_parts.append(q_i)
        counts[p] = numpy.bincount(b_i, minlength=blocks)
    slots = int(counts.max(initial=0)) + 1
    out = InterBlockBondsepData.empty(poses, blocks, ports, slots)
    if p_parts:
        p_idx, b_idx, partner_idx = (
            numpy.concatenate(p_parts),
            numpy.concatenate(b_parts),
            numpy.concatenate(q_parts),
        )
        starts = numpy.cumsum(counts.ravel()) - counts.ravel()
        slot_idx = numpy.arange(p_idx.size) - starts[p_idx * blocks + b_idx]
        sub = numpy.minimum(dense[p_idx, b_idx, partner_idx], cap)
        out.near_blocks[p_idx, b_idx, slot_idx, 0] = partner_idx
        out.near_blocks[p_idx, b_idx, slot_idx, 1] = sub.min(axis=(-1, -2))
        out.bondsep[p_idx, b_idx, slot_idx] = sub
    return out.near_blocks, out.bondsep


def connect_residues(connections, pose, left, right, left_conn, right_conn):
    """Attach a bidirectional connection pair between two residue slots."""
    if left_conn < 0 or right_conn < 0:
        raise ValueError("requested bond has no matching residue connection")
    if numpy.any(connections[pose, left, left_conn] >= 0) or numpy.any(
        connections[pose, right, right_conn] >= 0
    ):
        raise ValueError("a residue connection cannot carry two bonds")
    connections[pose, left, left_conn] = right, right_conn
    connections[pose, right, right_conn] = left, left_conn


def build_pose_connections(pbt, block_types, chains, disulfides, explicit=None):
    """Construct the host [poses, blocks, max_n_conn, 2] inter-residue table."""
    poses, blocks = block_types.shape
    connections = numpy.full((poses, blocks, pbt.max_n_conn, 2), -1, numpy.int32)
    bts = pbt.active_block_types
    ups = numpy.array([bt.up_connection_ind for bt in bts], dtype=numpy.int32)
    downs = numpy.array([bt.down_connection_ind for bt in bts], dtype=numpy.int32)
    for pose, row in enumerate(block_types):
        if explicit is None and len(chains[pose]) > 1:
            ch = chains[pose]
            r = row[: len(ch)]
            same = numpy.fromiter(
                (ch[i] == ch[i + 1] for i in range(len(ch) - 1)), bool, len(ch) - 1
            )
            up, dn = ups[numpy.maximum(r[:-1], 0)], downs[numpy.maximum(r[1:], 0)]
            lefts = numpy.flatnonzero(
                same & (r[:-1] >= 0) & (r[1:] >= 0) & (up >= 0) & (dn >= 0)
            )
            if lefts.size:
                lu, rd, rights = up[lefts], dn[lefts], lefts + 1
                if numpy.any((rights[:-1] == lefts[1:]) & (rd[:-1] == lu[1:])):
                    for left, right, u, d in zip(lefts, rights, lu, rd):
                        connect_residues(
                            connections, pose, int(left), int(right), int(u), int(d)
                        )
                else:
                    connections[pose, lefts, lu] = numpy.stack((rights, rd), axis=1)
                    connections[pose, rights, rd] = numpy.stack((lefts, lu), axis=1)
        for left, right in disulfides[pose]:
            if not (0 <= left < blocks and 0 <= right < blocks) or left == right:
                raise ValueError("invalid disulfide residue pair")
            if row[left] < 0 or row[right] < 0:
                raise ValueError("disulfide endpoints cannot be padding")
            connect_residues(
                connections,
                pose,
                left,
                right,
                bts[row[left]].connection_to_cidx.get("dslf", -1),
                bts[row[right]].connection_to_cidx.get("dslf", -1),
            )
        for left, left_name, right, right_name in (
            () if explicit is None else explicit[pose]
        ):
            if (
                not isinstance(left, (int, numpy.integer))
                or not isinstance(right, (int, numpy.integer))
                or not (0 <= left < blocks and 0 <= right < blocks)
                or row[left] < 0
                or row[right] < 0
                or left == right
            ):
                raise ValueError("invalid inter-residue bond endpoints")
            connect_residues(
                connections,
                pose,
                left,
                right,
                bts[row[left]].connection_to_cidx.get(left_name, -1),
                bts[row[right]].connection_to_cidx.get(right_name, -1),
            )
    return connections


def bond_separation_for_pbt(pbt, block_types, connections):
    """Compute sparse InterBlockBondsepData from a palette and connection table."""
    slots = connections.shape[2]
    cached = getattr(pbt, "_conn_intra_bondsep", None)
    if cached is not None and cached[0] == slots:
        type_counts, table = cached[1], cached[2]
    else:
        type_counts = to_numpy(pbt.n_conn)
        table = conn_intrablock_bond_sep_table(
            pbt.active_block_types,
            slots,
            fill=MAX_SIG_BOND_SEPARATION,
            cap=MAX_SIG_BOND_SEPARATION,
        )
        object.__setattr__(pbt, "_conn_intra_bondsep", (slots, type_counts, table))
    block_types = to_numpy(block_types)
    connections = to_numpy(connections)
    valid = block_types >= 0
    safe = numpy.maximum(block_types, 0)
    counts = numpy.where(valid, type_counts[safe], 0)
    intra = numpy.where(valid[:, :, None, None], table[safe], MAX_SIG_BOND_SEPARATION)
    return bondseparation_from_graph(counts, intra, connections)


@attr.s(auto_attribs=True, frozen=True)
class InterBlockBondsep:
    """Sparse block-pair connection bond separations below the cap."""

    near_blocks: Array  # [pose, block1, slot, (block2, min)] int32
    bondsep: Array  # [pose, block1, slot, conn1, conn2] int8

    n_poses = property(lambda self: int(self.near_blocks.shape[0]))
    max_n_blocks = property(lambda self: int(self.near_blocks.shape[1]))
    n_slots = property(lambda self: int(self.near_blocks.shape[2]))
    max_n_conn = property(lambda self: int(self.bondsep.shape[3]))
    shape = property(
        lambda self: (
            self.n_poses,
            self.max_n_blocks,
            self.max_n_blocks,
            self.max_n_conn,
            self.max_n_conn,
        )
    )
    device = property(
        lambda self: backend_for_array(self.bondsep).device_of(self.bondsep)
    )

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
        return cls._from_host(
            InterBlockBondsepData.empty(n_poses, max_n_blocks, max_n_conn, n_slots),
            b,
            b.resolve_device(device),
        )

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
        return cls._from_host(
            bond_separation_for_pbt(pbt, block_types, connections),
            b,
            b.resolve_device(pbt.device if device is None else device),
        )

    @classmethod
    def concatenate(
        cls, parts: Sequence[InterBlockBondsep], max_n_blocks: int, max_n_conn: int
    ) -> InterBlockBondsep:
        """Stack the poses of several tables, padding blocks and connections."""
        b = backend_for_array(parts[0].bondsep)
        n_slots = max(p.n_slots for p in parts)

        def _pad(arr: Array, hi_pads: tuple[int, ...], value: int) -> Array:
            if not any(hi_pads):
                return arr
            return b.pad(arr, tuple((0, hi) for hi in hi_pads), value=value)

        with b.device_scope(parts[0].device):
            if all(
                p.max_n_blocks == max_n_blocks and p.n_slots == n_slots for p in parts
            ):
                near = b.concatenate([p.near_blocks for p in parts])
            else:
                nb_pads = [
                    (0, max_n_blocks - p.max_n_blocks, n_slots - p.n_slots)
                    for p in parts
                ]
                partners = b.concatenate(
                    [
                        _pad(p.near_blocks[..., 0], pad, -1)
                        for p, pad in zip(parts, nb_pads)
                    ]
                )
                mins = b.concatenate(
                    [
                        _pad(p.near_blocks[..., 1], pad, MAX_SIG_BOND_SEPARATION)
                        for p, pad in zip(parts, nb_pads)
                    ]
                )
                near = b.stack((partners, mins), axis=-1)
            bsep = b.concatenate(
                [
                    _pad(
                        p.bondsep,
                        (
                            0,
                            max_n_blocks - p.max_n_blocks,
                            n_slots - p.n_slots,
                            max_n_conn - p.max_n_conn,
                            max_n_conn - p.max_n_conn,
                        ),
                        MAX_SIG_BOND_SEPARATION,
                    )
                    for p in parts
                ]
            )
            return cls(near_blocks=near, bondsep=bsep)

    def to_dense(self) -> Array:
        """Materialize the ``[pose, block1, block2, conn1, conn2]`` table."""
        b = backend_for_array(self.bondsep)
        dev = self.device
        n_poses, n_blocks, _, n_conn, _ = self.bondsep.shape
        with b.device_scope(dev):
            dense = b.full(
                (n_poses, n_blocks, n_blocks + 1, n_conn, n_conn),
                MAX_SIG_BOND_SEPARATION,
                dtype=b.dtype("int8"),
                device=dev,
            )
            p = b.arange(n_poses, dtype=b.idx_dtype, device=dev)[:, None, None]
            blk = b.arange(n_blocks, dtype=b.idx_dtype, device=dev)[None, :, None]
            partner = b.cast(
                b.where(
                    self.near_blocks[..., 0] >= 0, self.near_blocks[..., 0], n_blocks
                ),
                b.idx_dtype,
            )
            return b.scatter_set(dense, (p, blk, partner), self.bondsep)[
                :, :, :n_blocks
            ]

    def select_poses(self, start: int, stop: int) -> InterBlockBondsep:
        return InterBlockBondsep(
            near_blocks=self.near_blocks[start:stop], bondsep=self.bondsep[start:stop]
        )

    def take_poses(self, indices: Any) -> InterBlockBondsep:
        return InterBlockBondsep(
            near_blocks=_take_axis0(self.near_blocks, indices),
            bondsep=_take_axis0(self.bondsep, indices),
        )

    def clone(self) -> InterBlockBondsep:
        b = backend_for_array(self.bondsep)
        return InterBlockBondsep(
            near_blocks=b.clone(self.near_blocks), bondsep=b.clone(self.bondsep)
        )

    def to(self, device: Device) -> InterBlockBondsep:
        b = backend_for_array(self.bondsep)
        dev = b.resolve_device(device)
        if all(b.device_of(a) == dev for a in (self.near_blocks, self.bondsep)):
            return self
        return InterBlockBondsep(
            near_blocks=b.to_device(self.near_blocks, dev),
            bondsep=b.to_device(self.bondsep, dev),
        )


register_pytree_class(
    InterBlockBondsep,
    lambda s: ((s.near_blocks, s.bondsep), None),
    lambda _, c: InterBlockBondsep(near_blocks=c[0], bondsep=c[1]),
)
