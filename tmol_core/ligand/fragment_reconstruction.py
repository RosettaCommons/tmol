"""Shared fragment reconstruction plans; coordinates stay in their runtime."""

from dataclasses import dataclass

import numpy as np

from tmol_core.runtime import to_numpy


def _host_attr(obj, *names):
    for name in names:
        if hasattr(obj, name):
            return to_numpy(getattr(obj, name))
    raise AttributeError(names[0])


def _common_pdb(pdb_info):
    return pdb_info._as_common() if hasattr(pdb_info, "_as_common") else pdb_info


def _unsplit_group_entries(sbm):
    """Return (groups, split_block_set, entry_lookup) from a SplitBlockMapping."""
    groups, split_block_set = {}, {}
    for e in sbm.entries:
        groups.setdefault((e.pose_ind, e.group_ind), []).append(e)
        split_block_set.setdefault(e.pose_ind, set()).add(e.block_ind)
    for entries in groups.values():
        entries.sort(key=lambda e: e.block_ind)
    return groups, split_block_set, {(e.pose_ind, e.block_ind): e for e in sbm.entries}


def _unsplit_pose_layout(pose_stack, split_block_set, entry_lookup):
    """Build per-pose new block sequences and old-to-new block index maps in one pass."""
    bti = _host_attr(pose_stack, "block_type_ind64", "block_type_ind")
    per_pose, old_to_new = [], []
    for p in range(len(bti)):
        seen, blocks, mapping = set(), [], {}
        split_p = split_block_set.get(p, ())
        for b in range(int(bti.shape[1])):
            bt = int(bti[p, b])
            if bt < 0:
                continue
            if b not in split_p:
                mapping[b] = len(blocks)
                blocks.append((bt, "orig", b))
            elif (gkey := (p, (e := entry_lookup[p, b]).group_ind)) not in seen:
                seen.add(gkey)
                mapping[b] = len(blocks)
                blocks.append((e.orig_block_type_ind, "group", gkey))
            else:
                mapping[b] = -1
        per_pose.append(blocks)
        old_to_new.append(mapping)
    return per_pose, old_to_new


def _unsplit_per_pose_blocks(pose_stack, split_block_set, entry_lookup):
    """Build per-pose new block sequence (bt_ind, kind, src) for unsplitting."""
    return _unsplit_pose_layout(pose_stack, split_block_set, entry_lookup)[0]


def _unsplit_old_to_new(per_pose_blocks, pose_stack, split_block_set, entry_lookup):
    """Build per-pose mapping from old block indices to new (or -1 if absorbed)."""
    return _unsplit_pose_layout(pose_stack, split_block_set, entry_lookup)[1]


def _unsplit_build_coords(
    per_pose_blocks, pbt, groups, pose_stack, new_bco, new_max_n_atoms, n_poses
):
    """Compatibility host gather preserving coordinate precision."""
    new_bco_np = to_numpy(new_bco)
    indices = coordinate_sources(
        per_pose_blocks, pbt, groups, pose_stack, new_bco_np, new_max_n_atoms
    )
    coords = to_numpy(pose_stack.coords)
    out = coords[np.arange(n_poses)[:, None], np.maximum(indices, 0)]
    return np.where((indices >= 0)[..., None], out, 0), new_bco_np


def _unsplit_connections(
    pose_stack,
    pbt,
    n_poses,
    new_max_n_blocks,
    split_block_set,
    entry_lookup,
    old_to_new,
    device,
):
    """Remap inter-residue connections, discarding intra-fragment ones."""
    old_irc = _host_attr(
        pose_stack, "inter_residue_connections64", "inter_residue_connections"
    )
    bti = _host_attr(pose_stack, "block_type_ind64", "block_type_ind")
    out = np.full(
        (n_poses, new_max_n_blocks, int(old_irc.shape[2]), 2), -1, dtype=np.int64
    )
    for p, m in enumerate(old_to_new):
        split_p = split_block_set.get(p, ())
        for old_b, new_b in m.items():
            if new_b < 0:
                continue
            bt = (
                entry_lookup[p, old_b].orig_block_type_ind
                if old_b in split_p
                else int(bti[p, old_b])
            )
            for c in range(len(pbt.active_block_types[bt].connections)):
                pb = int(old_irc[p, old_b, c, 0])
                if pb == -1 or (old_b in split_p and pb in split_p):
                    continue
                if (npb := m.get(pb, -1)) >= 0:
                    out[p, new_b, c] = (npb, int(old_irc[p, old_b, c, 1]))
    return out


def _unsplit_chain_and_pdb(
    pose_stack,
    old_to_new,
    pbt,
    per_pose_blocks,
    new_bco_np,
    n_poses,
    new_max_n_blocks,
    new_max_n_atoms,
    device,
):
    """Build new chain_id tensor and PDBInfo for the unsplit pose."""
    from tmol_core.io.pdb_info import (
        DEFAULT_ATOM_B_FACTOR,
        DEFAULT_ATOM_OCCUPANCY,
        PDBInfo,
    )

    old_pdb = _common_pdb(pose_stack.pdb_info)
    old_bco, n_atoms_arr, new_bco_np = (
        to_numpy(pose_stack.block_coord_offset),
        to_numpy(pbt.n_atoms),
        to_numpy(new_bco_np),
    )
    shape = (n_poses, new_max_n_blocks)
    chain_np = np.full(shape, -1, dtype=np.int32)
    res_labels = np.zeros(shape, dtype=int)
    ins_codes = np.full(shape, "", dtype=object)
    chain_labels = np.full(shape, "", dtype=object)
    occ = np.full((n_poses, new_max_n_atoms), DEFAULT_ATOM_OCCUPANCY, dtype=np.float32)
    bf = np.full((n_poses, new_max_n_atoms), DEFAULT_ATOM_B_FACTOR, dtype=np.float32)
    origins = (
        None if old_pdb.metal_origins is None else np.full(shape, None, dtype=object)
    )
    annotations = (
        None
        if old_pdb.residue_annotations is None
        else np.zeros(shape, old_pdb.residue_annotations.dtype)
    )
    block_fields = [
        (dst, src)
        for dst, src in (
            (chain_np, to_numpy(pose_stack.chain_id)),
            (res_labels, old_pdb.residue_labels),
            (ins_codes, old_pdb.residue_insertion_codes),
            (chain_labels, old_pdb.chain_labels),
            (origins, old_pdb.metal_origins),
            (annotations, old_pdb.residue_annotations),
        )
        if dst is not None
    ]
    atom_fields = ((occ, old_pdb.atom_occupancy), (bf, old_pdb.atom_b_factor))

    for p, (blocks, m) in enumerate(zip(per_pose_blocks, old_to_new)):
        for old_b, new_b in m.items():
            if new_b >= 0:
                for dst, src_arr in block_fields:
                    dst[p, new_b] = src_arr[p, old_b]
        for new_b, (bt_idx, kind, src) in enumerate(blocks):
            if kind != "orig":
                continue
            no, oo, na = (
                int(new_bco_np[p, new_b]),
                int(old_bco[p, src]),
                int(n_atoms_arr[bt_idx]),
            )
            for dst, old in atom_fields:
                dst[p, no : no + na] = old[p, oo : oo + na]
    return chain_np, PDBInfo(
        residue_labels=res_labels,
        residue_insertion_codes=ins_codes,
        chain_labels=chain_labels,
        atom_occupancy=occ,
        atom_b_factor=bf,
        metal_origins=origins,
        residue_annotations=annotations,
    )


def coordinate_sources(blocks_by_pose, pbt, groups, pose, offsets, capacity):
    """Plan a gather; the last fragment owns duplicate atoms as in mature TMol."""
    n_atoms_arr, bco, offsets = (
        to_numpy(pbt.n_atoms),
        to_numpy(pose.block_coord_offset),
        to_numpy(offsets),
    )
    source = np.full((len(blocks_by_pose), capacity), -1, np.int64)
    for p, blocks in enumerate(blocks_by_pose):
        for b, (bt, kind, src) in enumerate(blocks):
            off = int(offsets[p, b])
            if kind == "orig":
                n = int(n_atoms_arr[bt])
                source[p, off : off + n] = bco[p, src] + np.arange(n)
            else:
                for entry in groups[src]:
                    atoms = entry.split_to_orig_atom_inds
                    source[p, off + atoms] = bco[p, entry.block_ind] + np.arange(
                        len(atoms)
                    )
    return source


@dataclass(frozen=True)
class ReconstructionPlan:
    block_types: np.ndarray
    block_offsets: np.ndarray
    connections: np.ndarray
    coordinate_sources: np.ndarray
    chain_ids: np.ndarray
    pdb_info: object
    atom_destinations: dict


def reconstruction_plan(pose, pbt, mapping):
    """Prepare shared block layout, atom gather, connections and host metadata."""
    groups, split_blocks, lookup = _unsplit_group_entries(mapping)
    blocks, old_to_new = _unsplit_pose_layout(pose, split_blocks, lookup)
    poses, width = len(blocks), max(map(len, blocks), default=0)
    n_atoms_arr = to_numpy(pbt.n_atoms)
    types = np.full((poses, width), -1, np.int32)
    counts = np.zeros_like(types)
    for p, row in enumerate(blocks):
        for b, (bt, _, _) in enumerate(row):
            types[p, b] = bt
            counts[p, b] = n_atoms_arr[bt]
    offsets = np.cumsum(counts, axis=1, dtype=np.int32) - counts
    capacity = int(counts.sum(axis=1).max(initial=0))
    source = coordinate_sources(blocks, pbt, groups, pose, offsets, capacity)
    connections = _unsplit_connections(
        pose, pbt, poses, width, split_blocks, lookup, old_to_new, None
    )
    chains, metadata = _unsplit_chain_and_pdb(
        pose, old_to_new, pbt, blocks, offsets, poses, width, capacity, None
    )
    # Restore author identity for reconstructed originals; keep survivor-block behavior in helper.
    for p, row in enumerate(blocks):
        for b, (_, kind, src) in enumerate(row):
            if kind == "group":
                first = groups[src][0]
                metadata.residue_labels[p, b] = first.orig_residue_label
                metadata.chain_labels[p, b] = first.orig_chain_label
                metadata.residue_insertion_codes[p, b] = first.orig_ins_code
    old_pdb = _common_pdb(pose.pdb_info)
    gather = None
    for name in ("atom_occupancy", "atom_b_factor"):
        if (old := getattr(old_pdb, name)) is not None:
            if gather is None:
                gather = np.nonzero(source >= 0)
            getattr(metadata, name)[gather] = old[gather[0], source[gather]]
    del gather
    destinations = {}
    for p, row in enumerate(blocks):
        for b, (bt, kind, src) in enumerate(row):
            if kind == "orig":
                destinations[p, src] = (
                    b,
                    np.arange(int(n_atoms_arr[bt]), dtype=np.int32),
                )
            else:
                for entry in groups[src]:
                    destinations[p, entry.block_ind] = (
                        b,
                        entry.split_to_orig_atom_inds,
                    )
    return ReconstructionPlan(
        types, offsets, connections, source, chains, metadata, destinations
    )


def remap_constraints(topology, destinations):
    """Retain parameter/function rows while rebuilding physical atom topology."""
    from tmol_core.pose.constraints import ConstraintTopology

    arrays = {name: value.copy() for name, value in topology.arrays().items()}
    atoms = arrays["constraint_atoms"]
    valid = atoms[..., 0] >= 0
    p, b, a = atoms[valid].T
    mapped = np.empty((len(p), 2), np.int32)
    for row, (pose, block, atom) in enumerate(zip(p, b, a)):
        nb, amap = destinations[pose, block]
        mapped[row] = nb, amap[atom]
    atoms[valid, 1:] = mapped
    if np.any(atoms[valid] < 0):
        raise ValueError("constraint atom absent from reconstructed molecule")
    for arity in range(1, 5):
        rows = np.flatnonzero(valid.sum(axis=1) == arity)
        if not len(rows):
            continue
        compact = atoms[rows][valid[rows]].reshape(len(rows), arity, 3)
        derived, _ = ConstraintTopology.empty(topology.n_poses).add(compact, 0)
        for name in ("constraint_num_unique_blocks", "constraint_unique_blocks"):
            arrays[name][rows] = getattr(derived, name)
    return ConstraintTopology(topology.n_poses, **arrays)
