"""Unified PoseStackBuilder, canonical connection wiring, and conjugated groups."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tmol_core.chemical.restypes import _three2one
from tmol_core.io.canonical_selection import (
    canonical_chain_endings,
    canonical_connection_errors,
    canonical_wiring,
)
from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY, PDBInfo
from tmol_core.pack.conjugated import ConjugatedGroup, find_conjugated_groups
from tmol_core.pose.bond_separation import (
    InterBlockBondsep,
    bond_separation_for_pbt,
    build_pose_connections,
    conn_intrablock_bond_sep_table,
    connect_residues,
)
from tmol_core.pose.concatenation import (
    concatenate_pdb_info,
    concatenate_split_mapping,
    concatenation_layout,
    is_leading_run,
    merged_block_types,
    widest_packed_block_types,
)
from tmol_core.pose.packed_block_types import (
    PackedBlockTypes,
    _annotate_packed_block_types_w_conjugation_conns,
    _annotate_packed_block_types_w_dslf_conn_inds,
)
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.pose.sequences import (
    chain_ids_from_lengths,
    find_connections_in_sequences,
    resolve_connection_pairs,
)
from tmol_core.runtime import Array, Device, backend_for_array, to_numpy

_bond_separation = bond_separation_for_pbt


def _pad_stack_arrays(
    b: Any,
    values: Sequence[Array],
    shape: tuple[int, ...],
    *,
    dtype: Any,
    device: Device,
    fill: int | float = 0,
) -> Array:
    return b.concatenate(
        [
            b.pad(
                b.cast(b.to_device(a, device), dtype),
                ((0, 0), *((0, n - d) for n, d in zip(shape[1:], a.shape[1:]))),
                value=fill,
            )
            for a in values
        ],
        axis=0,
    )


def _wire_canonical_connections(
    pbt: PackedBlockTypes,
    types: Array,
    polymeric: Array,
    first: Array,
    last: Array,
    broken: Array,
    disulfides: Array | None = None,
    cycles: Array | None = None,
    extra: Any = (),
) -> Array:
    b = backend_for_array(types)
    types_np = b.to_numpy(types)
    empty = np.empty((0, 3), dtype=types_np.dtype)
    conns_np, status_np = canonical_wiring(
        types_np,
        b.to_numpy(polymeric),
        b.to_numpy(first),
        b.to_numpy(last),
        b.to_numpy(broken),
        b.to_numpy(pbt.up_conn_inds),
        b.to_numpy(pbt.down_conn_inds),
        b.to_numpy(pbt.canonical_dslf_conn_ind),
        empty if disulfides is None else b.to_numpy(disulfides),
        empty if cycles is None else b.to_numpy(cycles),
        np.asarray(extra, dtype=types_np.dtype).reshape(-1, 5),
        pbt.max_n_conn,
    )
    connections = b.from_numpy(conns_np, device=b.device_of(types))
    if np.any(status_np):
        _assert_connections_are_well_formed(pbt, types, connections)
        raise RuntimeError(
            f"malformed inter-residue connections: pose status {status_np.tolist()}"
        )
    return connections


def _assert_connections_are_well_formed(
    pbt: PackedBlockTypes, block_type_ind: Array, connections: Array
) -> None:
    del pbt
    b = backend_for_array(connections)
    conns_np = b.to_numpy(connections)
    bad = canonical_connection_errors(b.to_numpy(block_type_ind), conns_np)
    if bad.any():
        rows = np.argwhere(bad)[:20]
        rows = np.concatenate(
            (rows, conns_np[rows[:, 0], rows[:, 1], rows[:, 2]]), axis=1
        )
        raise RuntimeError(
            f"malformed inter-residue connections (pose, block, port, partner, partner port): {rows.tolist()}"
        )


def _find_conjugated_groups(pose_stack: PoseStack) -> list[ConjugatedGroup]:
    pbt = pose_stack.packed_block_types
    _annotate_packed_block_types_w_conjugation_conns(pbt)
    b = backend_for_array(pose_stack.block_type_ind)
    if not bool(b.any(pbt.conjugation_conn)):
        return []
    return find_conjugated_groups(
        b.to_numpy(pose_stack.block_type_ind),
        b.to_numpy(pose_stack.inter_residue_connections),
        b.to_numpy(pbt.conjugation_conn),
        b.to_numpy(pbt.n_conn),
        np.asarray([bt.properties.polymer.is_polymer for bt in pbt.active_block_types]),
    )


def _lockstep_group_for_block(pose_stack: PoseStack, rotamer_set: Any) -> Array:
    del pose_stack
    if hasattr(rotamer_set, "group_for_block"):
        return rotamer_set.group_for_block
    from tmol_core.pack.correlation import correlation_indices

    b = backend_for_array(rotamer_set.n_rots_for_block)
    counts = b.to_numpy(rotamer_set.n_rots_for_block)
    return b.from_numpy(
        correlation_indices(
            counts.shape, getattr(rotamer_set, "correlated_groups", ()), counts
        ),
        device=b.device_of(rotamer_set.n_rots_for_block),
        dtype=b.dtype("int32"),
    )


def _validate_rows(
    block_types, coordinates, chains, numbers, names, disulfides
) -> None:
    poses = len(block_types)
    if not poses or any(
        len(r) != poses for r in (coordinates, chains, numbers, names, disulfides)
    ):
        raise ValueError("pose inputs must have the same nonzero batch length")
    for types, labels, nums, res_names in zip(block_types, chains, numbers, names):
        if any(len(r) != len(types) for r in (labels, nums, res_names)):
            raise ValueError("residue metadata must match each pose's block count")
    if not any(len(r) for r in block_types):
        raise ValueError("pose batch contains no residues")


class PoseStackBuilder:
    """Build heterogeneous pose stacks while preserving chemical-database identity."""

    _widest_packed_block_types = staticmethod(widest_packed_block_types)

    @classmethod
    def from_poses(
        cls, pose_stacks: Sequence[PoseStack], *, device: Device | None = None
    ) -> PoseStack:
        """Combine one or more pose stacks on a common device."""
        poses = list(pose_stacks)
        if not poses:
            raise ValueError("pose_stacks must contain at least one pose stack")
        b = backend_for_array(poses[0].coords)
        dev = b.resolve_device(poses[0].device if device is None else device)

        with b.device_scope(dev):
            pbt0 = cls._widest_packed_block_types(poses)
            reuse = pbt0.device == dev and all(
                is_leading_run(
                    p.packed_block_types.active_block_types, pbt0.active_block_types
                )
                for p in poses
            )
            pbt = (
                pbt0
                if reuse
                else type(pbt0).from_restype_list(
                    pbt0.chem_db,
                    pbt0.restype_set if pbt0._restype_context is not None else None,
                    merged_block_types(poses),
                    device=dev,
                )
            )
            layout = concatenation_layout(poses)
            n_poses, max_b = layout.n_poses, layout.max_n_blocks
            max_a = max(p.coords.shape[1] for p in poses)
            i32 = b.dtype("int32")
            coords_dtype = poses[0].coords.dtype

            remapped = []
            for p in poses:
                bti = b.to_device(p.block_type_ind, dev)
                if p.packed_block_types is pbt:
                    remapped.append(bti)
                    continue
                m = b.from_numpy(
                    pbt.inds_for_restypes(
                        p.packed_block_types.active_block_types
                    ).astype(np.int32),
                    device=dev,
                    dtype=i32,
                )
                remapped.append(
                    b.where(bti >= 0, m[b.cast(b.clip_min(bti, 0), b.idx_dtype)], -1)
                )

            present_cs = [
                p.constraint_set for p in poses if p.constraint_set is not None
            ]
            cs = (
                type(present_cs[0]).concatenate(
                    [
                        None if p.constraint_set is None else p.constraint_set.to(dev)
                        for p in poses
                    ],
                    from_multiple_pose_stacks=True,
                    n_poses=n_poses,
                    pose_stack_offset=layout.pose_offsets,
                )
                if present_cs
                else None
            )
            return PoseStack(
                packed_block_types=pbt,
                coords=_pad_stack_arrays(
                    b,
                    [p.coords for p in poses],
                    (n_poses, max_a, 3),
                    dtype=coords_dtype,
                    device=dev,
                ),
                block_coord_offset=_pad_stack_arrays(
                    b,
                    [p.block_coord_offset for p in poses],
                    (n_poses, max_b),
                    dtype=i32,
                    device=dev,
                ),
                inter_residue_connections=_pad_stack_arrays(
                    b,
                    [p.inter_residue_connections for p in poses],
                    (n_poses, max_b, pbt.max_n_conn, 2),
                    dtype=i32,
                    device=dev,
                    fill=-1,
                ),
                inter_block_bondsep=InterBlockBondsep.concatenate(
                    [p._ensure_bondsep().to(dev) for p in poses], max_b, pbt.max_n_conn
                ),
                block_type_ind=_pad_stack_arrays(
                    b, remapped, (n_poses, max_b), dtype=i32, device=dev, fill=-1
                ),
                chain_id=_pad_stack_arrays(
                    b,
                    [p.chain_id for p in poses],
                    (n_poses, max_b),
                    dtype=i32,
                    device=dev,
                    fill=-1,
                ),
                pdb_info=PDBInfo(
                    **concatenate_pdb_info(poses, n_poses, layout.pose_offsets, max_b)
                ),
                constraint_set=cs,
                device=dev,
                split_block_mapping=concatenate_split_mapping(pbt, poses),
            )

    @classmethod
    def from_block_type_names(
        cls,
        packed_block_types: PackedBlockTypes,
        sequences: Sequence[Sequence[str]],
        chain_lengths: Sequence[Sequence[int]],
    ) -> PoseStack:
        """Construct a zero-coordinate PoseStack from per-pose block type names."""
        pbt = packed_block_types
        b, dev = backend_for_array(pbt.n_atoms), pbt.device
        trimmed, named_conns = find_connections_in_sequences(sequences)

        by_name: dict[str, int] = {}
        for i, bt in enumerate(pbt.active_block_types):
            one = _three2one(bt.name)
            if one and one not in by_name:
                by_name[one] = i
        by_name.update({bt.name: i for i, bt in enumerate(pbt.active_block_types)})

        counts = [len(row) for row in trimmed]
        if not counts or not max(counts):
            raise ValueError("pose batch contains no residues")
        n_poses, max_n_res = len(counts), max(counts)
        kinds = np.full((n_poses, max_n_res), -1, dtype=np.int32)
        missing = []
        for pi, row in enumerate(trimmed):
            for ri, name in enumerate(row):
                idx = by_name.get(name, -1)
                if idx < 0:
                    missing.append(f"({name} at pose {pi} residue {ri})")
                else:
                    kinds[pi, ri] = idx
        if missing:
            raise ValueError(
                f"Fatal error: could not resolve residue type by name for the following residues: {', '.join(missing)}\n"
            )

        chains = chain_ids_from_lengths(counts, max_n_res, chain_lengths)
        polymer_flags = getattr(pbt, "_sequence_polymer_flags", None)
        if polymer_flags is None:
            polymer_flags = pbt._sequence_polymer_flags = np.array(
                [bt.properties.polymer.is_polymer for bt in pbt.active_block_types],
                dtype=bool,
            )
        broken_np = np.zeros((n_poses, max_n_res, 2), dtype=bool)
        empty3 = np.empty((0, 3), dtype=np.int64)
        _, first_np, last_np, polymeric_np = canonical_chain_endings(
            chains,
            kinds,
            broken_np,
            kinds >= 0,
            polymer_flags,
            b.to_numpy(pbt.polymeric_conn_inds),
            empty3,
            broken_np,
        )
        _annotate_packed_block_types_w_dslf_conn_inds(pbt)
        conns_np, status_np = canonical_wiring(
            kinds.astype(np.int64),
            polymeric_np,
            first_np,
            last_np,
            broken_np,
            b.to_numpy(pbt.up_conn_inds),
            b.to_numpy(pbt.down_conn_inds),
            b.to_numpy(pbt.canonical_dslf_conn_ind),
            empty3,
            empty3,
            np.empty((0, 5), dtype=np.int64),
            pbt.max_n_conn,
        )
        if np.any(status_np):
            raise RuntimeError(
                f"malformed inter-residue connections: pose status {status_np.tolist()}"
            )
        conns = conns_np.astype(np.int32, copy=False)
        for pi, edges in enumerate(
            resolve_connection_pairs(
                pbt.active_block_types, sequences, kinds, named_conns
            )
        ):
            for left, lc, right, rc in edges:
                connect_residues(conns, pi, left, right, lc, rc)

        atom_counts = b.to_numpy(pbt.n_atoms)
        rows = [row[:n] for row, n in zip(kinds, counts)]
        with b.device_scope(dev):
            return cls.from_block_types_and_coords(
                pbt,
                rows,
                [np.zeros((int(atom_counts[r].sum()), 3), np.float32) for r in rows],
                [
                    [chr(ord("A") + int(c)) for c in row[:n]]
                    for row, n in zip(chains, counts)
                ],
                [np.arange(1, n + 1) for n in counts],
                _connection_table=conns,
                _logical_chain_ids=chains,
            )

    @classmethod
    def from_block_types_and_coords(
        cls,
        pbt: PackedBlockTypes,
        block_type_inds_per_pose: Sequence[Any],
        coords_per_pose: Sequence[Any],
        chain_id_per_pose: Sequence[Any],
        res_num_per_pose: Sequence[Any],
        res_name_per_pose: Sequence[Any] | None = None,
        disulfide_pairs_per_pose: Sequence[Any] | None = None,
        *,
        connections_per_pose: Sequence[Any] | None = None,
        _connection_table: Any = None,
        _logical_chain_ids: Any = None,
    ) -> PoseStack:
        """Pack aligned arrays; negative block types denote padding."""
        b, dev = backend_for_array(pbt.n_atoms), pbt.device
        rows = [to_numpy(row, dtype=np.int32) for row in block_type_inds_per_pose]
        if connections_per_pose is not None and len(connections_per_pose) != len(rows):
            raise ValueError("connections must match the pose batch length")
        if connections_per_pose is not None and disulfide_pairs_per_pose is not None:
            raise ValueError("use explicit connections or disulfide pairs, not both")
        if any(np.any(r >= pbt.n_types) for r in rows):
            raise ValueError("block type index is outside the residue palette")
        if res_name_per_pose is None:
            res_name_per_pose = [
                [pbt.active_block_types[int(k)].name3 if k >= 0 else "UNK" for k in row]
                for row in rows
            ]
        disulfides = (
            [()] * len(rows)
            if disulfide_pairs_per_pose is None
            else disulfide_pairs_per_pose
        )
        _validate_rows(
            rows,
            coords_per_pose,
            chain_id_per_pose,
            res_num_per_pose,
            res_name_per_pose,
            disulfides,
        )

        block_types = np.full((len(rows), max(map(len, rows))), -1, np.int32)
        for pi, row in enumerate(rows):
            block_types[pi, : len(row)] = row
        counts = np.where(
            block_types >= 0, b.to_numpy(pbt.n_atoms)[np.maximum(block_types, 0)], 0
        )
        cumulative = np.cumsum(counts, axis=1, dtype=np.int32)
        offsets, totals = cumulative - counts, cumulative[:, -1]

        coords_host = [to_numpy(x) for x in coords_per_pose]
        dtype = np.result_type(*[x.dtype for x in coords_host])
        if dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise TypeError("coordinates must have float32 or float64 dtype")
        if dtype == np.dtype("float64"):
            b.check_float64_allowed()
        coords = np.zeros((len(rows), int(totals.max()), 3), dtype)
        for pi, src in enumerate(coords_host):
            arr = np.asarray(src, dtype=dtype)
            if arr.shape != (totals[pi], 3):
                raise ValueError(
                    "coordinate shape does not match the residue atom counts"
                )
            coords[pi, : totals[pi]] = arr

        if _connection_table is None:
            conns = build_pose_connections(
                pbt, block_types, chain_id_per_pose, disulfides, connections_per_pose
            )
        else:
            if connections_per_pose is not None or disulfide_pairs_per_pose is not None:
                raise ValueError(
                    "prevalidated connections cannot be combined with bond declarations"
                )
            conns = to_numpy(_connection_table, dtype=np.int32)
            if conns.shape != (*block_types.shape, pbt.max_n_conn, 2):
                raise ValueError(
                    "prevalidated connection table must match the packed layout"
                )

        distances = bond_separation_for_pbt(pbt, block_types, conns)
        numbers = np.full(block_types.shape, -1, np.int32)
        chain_labels = np.full(block_types.shape, "", object)
        for pi, (nums, chs) in enumerate(zip(res_num_per_pose, chain_id_per_pose)):
            numbers[pi, : len(nums)] = nums
            chain_labels[pi, : len(chs)] = [str(x) for x in chs]
        pdb_info = PDBInfo(
            residue_labels=numbers,
            residue_insertion_codes=np.full(block_types.shape, "", object),
            chain_labels=chain_labels,
            atom_occupancy=np.full(
                coords.shape[:2], DEFAULT_ATOM_OCCUPANCY, np.float32
            ),
            atom_b_factor=np.full(coords.shape[:2], DEFAULT_ATOM_B_FACTOR, np.float32),
        )
        i32 = b.dtype("int32")
        with b.device_scope(dev):
            return PoseStack(
                packed_block_types=pbt,
                coords=b.from_numpy(coords, device=dev),
                block_coord_offset=b.from_numpy(offsets, device=dev, dtype=i32),
                inter_residue_connections=b.from_numpy(conns, device=dev, dtype=i32),
                inter_block_bondsep=InterBlockBondsep(
                    near_blocks=b.from_numpy(distances.near_blocks, device=dev),
                    bondsep=b.from_numpy(distances.bondsep, device=dev),
                ),
                block_type_ind=b.from_numpy(block_types, device=dev, dtype=i32),
                pdb_info=pdb_info,
                chain_id=(
                    None
                    if _logical_chain_ids is None
                    else b.from_numpy(_logical_chain_ids, device=dev, dtype=i32)
                ),
                device=dev,
            )

    @classmethod
    def _find_connections_in_sequences(
        cls, pbt: PackedBlockTypes, sequences: Sequence[Sequence[str]]
    ):
        del pbt
        return find_connections_in_sequences(sequences)

    @classmethod
    def _find_connection_pairs_for_residue_subset(
        cls,
        pbt: PackedBlockTypes,
        sequences: Sequence[Sequence[str]],
        block_types64: Array,
        residue_connections: list[list[tuple[int, str, int, str]]],
    ) -> list[list[tuple[int, int, int, int]]]:
        return resolve_connection_pairs(
            pbt.active_block_types,
            sequences,
            backend_for_array(block_types64).to_numpy(block_types64),
            residue_connections,
        )

    @classmethod
    def _incorporate_extra_connections_into_inter_res_conn_set(
        cls,
        expoly_connections: list[list[tuple[int, int, int, int]]],
        inter_residue_connections64: Array,
    ) -> None:
        if not any(expoly_connections):
            return
        b = backend_for_array(inter_residue_connections64)
        dev, i64 = b.device_of(inter_residue_connections64), b.dtype("int64")
        p = b.from_numpy(
            np.array(
                [i for i, cs in enumerate(expoly_connections) for _ in cs], np.int64
            ),
            device=dev,
            dtype=i64,
        )
        c = b.from_numpy(
            np.array([x for cs in expoly_connections for x in cs], np.int64),
            device=dev,
            dtype=i64,
        )
        b1, c1, b2, c2 = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
        (
            inter_residue_connections64[p, b1, c1, 0],
            inter_residue_connections64[p, b1, c1, 1],
        ) = (b2, c2)
        (
            inter_residue_connections64[p, b2, c2, 0],
            inter_residue_connections64[p, b2, c2, 1],
        ) = (b1, c1)

    @classmethod
    def _annotate_pbt_w_canonical_aa1lc_lookup(cls, pbt: PackedBlockTypes) -> None:
        if hasattr(pbt, "bt_mapping_w_lcaa_1lc"):
            return
        import pandas

        lcaa: dict[str, int] = {}
        for i, res in enumerate(pbt.active_block_types):
            one = _three2one(res.name)
            if one:
                assert one not in lcaa
                lcaa[one] = i
        names = [*lcaa.keys(), *[bt.name for bt in pbt.active_block_types]]
        inds = [*lcaa.values(), *range(len(pbt.active_block_types))]
        setattr(
            pbt,
            "bt_mapping_w_lcaa_1lc",
            pandas.DataFrame(dict(names=names, bt_ind=inds)),
        )
        setattr(pbt, "bt_mapping_w_lcaa_1lc_ind", pandas.Index(names))

    @classmethod
    def _annotate_pbt_w_intraresidue_connection_atom_distances(
        cls, pbt: PackedBlockTypes
    ) -> None:
        if hasattr(pbt, "conn_at_intrablock_bond_sep"):
            return
        b = backend_for_array(pbt.n_atoms)
        table = conn_intrablock_bond_sep_table(pbt.active_block_types, pbt.max_n_conn)
        setattr(
            pbt, "conn_at_intrablock_bond_sep", b.from_numpy(table, device=pbt.device)
        )

    @classmethod
    def _inter_block_bondsep_from_connections(
        cls,
        pbt: PackedBlockTypes,
        block_type_ind: Array,
        real_blocks: Array,
        inter_residue_connections: Array,
    ) -> InterBlockBondsep:
        cls._annotate_pbt_w_intraresidue_connection_atom_distances(pbt)
        b = backend_for_array(inter_residue_connections)
        safe = b.cast(b.clip_min(block_type_ind, 0), b.idx_dtype)
        return InterBlockBondsep.from_bonded_graph(
            b.where(real_blocks, pbt.n_conn[safe], 0),
            pbt.conn_at_intrablock_bond_sep[safe],
            inter_residue_connections,
        )
