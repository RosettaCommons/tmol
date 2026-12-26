"""Sparse, capped shortest paths between molecular residue connections."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import attr
import numpy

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


def bondseparation_from_graph(counts, intra_separation, connections):
    """Resolve capped distances for counts[P,B], intra[P,B,C,C], links[P,B,C,2]."""
    counts, intra_separation, connections = (
        numpy.asarray(counts),
        numpy.asarray(intra_separation),
        numpy.asarray(connections),
    )
    n_poses, max_n_blocks, max_n_conn = connections.shape[:3]
    block_counts = counts.flatten().astype(numpy.int64)
    node_start = numpy.cumsum(block_counts, 0) - block_counts
    n_nodes = int(block_counts.sum())
    real = numpy.arange(max_n_conn, dtype=numpy.int64) < counts[..., None]
    pose, block, conn1, conn2 = numpy.nonzero(real[..., :, None] & real[..., None, :])
    first = node_start[pose * max_n_blocks + block]
    intra_key = (first + conn1) * n_nodes + first + conn2
    intra_weight = intra_separation[pose, block, conn1, conn2].astype(numpy.int32)
    pose, block, conn1 = numpy.nonzero(connections[..., 0] != -1)
    partner = connections[pose, block, conn1]
    inter_key = (node_start[pose * max_n_blocks + block] + conn1) * n_nodes + (
        node_start[pose * max_n_blocks + partner[:, 0]] + partner[:, 1]
    )

    edge_key, edge_of_key = numpy.unique(
        numpy.concatenate((intra_key, inter_key)), return_inverse=True
    )
    edge_weight = numpy.empty(edge_key.shape, dtype=numpy.int32)
    edge_weight[edge_of_key[: intra_key.shape[0]]] = intra_weight
    edge_weight[edge_of_key[intra_key.shape[0] :]] = 1
    edge_src, edge_dst = edge_key // n_nodes, edge_key % n_nodes
    out_degree = numpy.bincount(edge_src, minlength=n_nodes)
    out_start = numpy.cumsum(out_degree, 0) - out_degree

    best_key, best_sep = edge_key, edge_weight
    front_src, front_node, front_sep = edge_src, edge_dst, edge_weight
    while front_src.shape[0] > 0:
        n_out = out_degree[front_node]
        path = numpy.repeat(numpy.arange(front_src.shape[0]), n_out)
        path_start = numpy.cumsum(n_out, 0) - n_out
        edge = out_start[front_node][path] + (
            numpy.arange(path.shape[0]) - path_start[path]
        )
        sep = front_sep[path] + edge_weight[edge]
        short = sep < MAX_SIG_BOND_SEPARATION
        cand_key = front_src[path][short] * n_nodes + edge_dst[edge][short]
        merged_key, merged_of = numpy.unique(
            numpy.concatenate((best_key, cand_key)), return_inverse=True
        )
        merged_sep = numpy.full(
            merged_key.shape, MAX_SIG_BOND_SEPARATION, dtype=numpy.int32
        )
        numpy.minimum.at(
            merged_sep, merged_of, numpy.concatenate((best_sep, sep[short]))
        )
        previous = numpy.full_like(merged_sep, MAX_SIG_BOND_SEPARATION)
        previous[merged_of[: best_key.shape[0]]] = best_sep
        improved = merged_sep < previous
        best_key, best_sep = merged_key, merged_sep
        front_src, front_node, front_sep = (
            merged_key[improved] // n_nodes,
            merged_key[improved] % n_nodes,
            merged_sep[improved],
        )

    node_row = numpy.repeat(numpy.arange(block_counts.shape[0]), block_counts)
    node_conn = numpy.arange(n_nodes) - node_start[node_row]
    src, dst = best_key // n_nodes, best_key % n_nodes
    n_rows = n_poses * max_n_blocks
    pair_key, pair_of_entry = numpy.unique(
        node_row[src] * max_n_blocks + node_row[dst] % max_n_blocks, return_inverse=True
    )
    pair_row = pair_key // max_n_blocks
    row_len = numpy.bincount(pair_row, minlength=n_rows)
    n_slots = int(row_len.max()) + 1 if n_rows else 1
    row_start = numpy.cumsum(row_len, 0) - row_len
    pair_slot = numpy.arange(pair_key.shape[0], dtype=numpy.int64) - row_start[pair_row]

    result = InterBlockBondsepData.empty(n_poses, max_n_blocks, max_n_conn, n_slots)
    near_blocks = result.near_blocks.reshape(n_rows, n_slots, 2)
    bondsep = result.bondsep.reshape(n_rows, n_slots, max_n_conn, max_n_conn)
    near_blocks[pair_row, pair_slot, 0] = (pair_key % max_n_blocks).astype(numpy.int32)
    bondsep[
        pair_row[pair_of_entry],
        pair_slot[pair_of_entry],
        node_conn[src],
        node_conn[dst],
    ] = best_sep.astype(numpy.int8)
    if max_n_conn > 0:
        near_blocks[..., 1] = numpy.amin(bondsep, axis=(2, 3)).astype(numpy.int32)
    return result


def compact_dense_bondsep(dense):
    """Pack dense capped graph distances [P, B, B, C, C] into sparse (near, bondsep)."""
    dense = numpy.asarray(dense)
    poses, blocks, _, ports, _ = dense.shape
    minima = dense.min(axis=(-1, -2)) if ports else numpy.full(dense.shape[:3], 6)
    mask = minima < 6
    counts = mask.sum(axis=2)
    slots = int(counts.max(initial=0)) + 1
    near = numpy.full((poses, blocks, slots, 2), -1, numpy.int32)
    near[..., 1] = 6
    distances = numpy.full((poses, blocks, slots, ports, ports), 6, numpy.int8)
    p_idx, b_idx, partner_idx = numpy.nonzero(mask)
    if p_idx.size:
        starts = numpy.cumsum(counts.ravel()) - counts.ravel()
        slot_idx = numpy.arange(p_idx.size) - starts[p_idx * blocks + b_idx]
        near[p_idx, b_idx, slot_idx, 0] = partner_idx
        near[p_idx, b_idx, slot_idx, 1] = minima[p_idx, b_idx, partner_idx]
        distances[p_idx, b_idx, slot_idx] = numpy.minimum(
            dense[p_idx, b_idx, partner_idx], 6
        )
    return near, distances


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
    for pose, row in enumerate(block_types):
        for left in range(len(chains[pose]) - 1) if explicit is None else ():
            right = left + 1
            if (
                row[left] < 0
                or row[right] < 0
                or chains[pose][left] != chains[pose][right]
            ):
                continue
            up = pbt.active_block_types[row[left]].up_connection_ind
            down = pbt.active_block_types[row[right]].down_connection_ind
            if up >= 0 and down >= 0:
                connect_residues(connections, pose, left, right, up, down)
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
                *(
                    pbt.active_block_types[row[i]].connection_to_cidx.get("dslf", -1)
                    for i in (left, right)
                ),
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
                *(
                    pbt.active_block_types[row[b]].connection_to_cidx.get(name, -1)
                    for b, name in ((left, left_name), (right, right_name))
                ),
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
    def empty(
        cls,
        n_poses: int,
        max_n_blocks: int,
        max_n_conn: int,
        device: Device,
        n_slots: int,
    ) -> InterBlockBondsep:
        b = backend_for_device(device)
        dev = b.resolve_device(device)
        host = InterBlockBondsepData.empty(n_poses, max_n_blocks, max_n_conn, n_slots)
        return cls(
            near_blocks=b.from_numpy(
                host.near_blocks, device=dev, dtype=b.dtype("int32")
            ),
            bondsep=b.from_numpy(host.bondsep, device=dev, dtype=b.dtype("int8")),
        )

    @classmethod
    def from_bonded_graph(
        cls, counts: Array, intra_separation: Array, connections: Array
    ) -> InterBlockBondsep:
        b = backend_for_array(connections)
        dev = b.device_of(connections)
        host = bondseparation_from_graph(
            b.to_numpy(counts), b.to_numpy(intra_separation), b.to_numpy(connections)
        )
        return cls(
            near_blocks=b.from_numpy(host.near_blocks, device=dev),
            bondsep=b.from_numpy(host.bondsep, device=dev),
        )

    @classmethod
    def from_pbt(
        cls, pbt: Any, block_types: Any, connections: Any, *, device: Device = None
    ) -> InterBlockBondsep:
        b = backend_for_array(pbt.n_atoms)
        dev = b.resolve_device(pbt.device if device is None else device)
        host = bond_separation_for_pbt(pbt, block_types, connections)
        return cls(
            near_blocks=b.from_numpy(host.near_blocks, device=dev),
            bondsep=b.from_numpy(host.bondsep, device=dev),
        )

    @classmethod
    def concatenate(
        cls, parts: Sequence[InterBlockBondsep], max_n_blocks: int, max_n_conn: int
    ) -> InterBlockBondsep:
        """Stack the poses of several tables, padding blocks and connections."""
        b = backend_for_array(parts[0].bondsep)
        n_slots = max(p.n_slots for p in parts)

        def _pad(arr: Array, pads: tuple[tuple[int, int], ...], value: int) -> Array:
            return b.pad(arr, pads, value=value) if any(hi for _, hi in pads) else arr

        with b.device_scope(parts[0].device):
            if all(
                p.max_n_blocks == max_n_blocks and p.n_slots == n_slots for p in parts
            ):
                near = b.concatenate([p.near_blocks for p in parts])
            else:

                def _nb_pads(p):
                    return (
                        (0, 0),
                        (0, max_n_blocks - p.max_n_blocks),
                        (0, n_slots - p.n_slots),
                    )

                partners = b.concatenate(
                    [_pad(p.near_blocks[..., 0], _nb_pads(p), -1) for p in parts]
                )
                mins = b.concatenate(
                    [
                        _pad(
                            p.near_blocks[..., 1], _nb_pads(p), MAX_SIG_BOND_SEPARATION
                        )
                        for p in parts
                    ]
                )
                near = b.stack((partners, mins), axis=-1)
            bsep = b.concatenate(
                [
                    _pad(
                        p.bondsep,
                        (
                            (0, 0),
                            (0, max_n_blocks - p.max_n_blocks),
                            (0, n_slots - p.n_slots),
                            (0, max_n_conn - p.max_n_conn),
                            (0, max_n_conn - p.max_n_conn),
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
