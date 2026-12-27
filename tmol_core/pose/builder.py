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
    _cached_host_array,
    _store_host_cache,
)
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.pose.sequences import (
    chain_ids_from_lengths,
    find_connections_in_sequences,
    resolve_connection_pairs,
)
from tmol_core.runtime import Array, Device, backend_for_array, to_numpy


def _strided_slice_for_rows(rows: list[int]) -> slice | None:
    """Return a slice matching ``rows`` if they form a constant-step progression."""
    n = len(rows)
    if n == 0:
        return None
    if n == 1:
        return slice(rows[0], rows[0] + 1)
    step = rows[1] - rows[0]
    if step <= 0:
        return None
    for i in range(2, n):
        if rows[i] - rows[i - 1] != step:
            return None
    return slice(rows[0], rows[-1] + step, step)


def _as_device_dtype(b: Any, arr: Array, dtype: Any, device: Device) -> Array:
    out = b.to_device(arr, device)
    return b.cast(out, dtype) if out.dtype != dtype else out


def _try_strided_tail_copy(
    b: Any,
    out: Array,
    by_tail: dict[tuple[int, ...], list[tuple[int, Array]]],
) -> bool:
    slices: list[tuple[slice, tuple[int, ...], list[Array]]] = []
    for t_shape, items in by_tail.items():
        sl = _strided_slice_for_rows([r for r, _ in items])
        if sl is None:
            return False
        slices.append((sl, t_shape, [arr for _, arr in items]))
    for sl, t_shape, arrs in slices:
        stacked = arrs[0] if len(arrs) == 1 else b.concatenate(arrs, axis=0)
        out[(sl, *(slice(0, d) for d in t_shape))] = stacked
    return True


def _pad_stack_mutable(
    b: Any,
    values: Sequence[Array],
    shape: tuple[int, ...],
    *,
    dtype: Any,
    device: Device,
    fill: int | float,
) -> Array:
    out = (
        b.zeros(shape, dtype=dtype, device=device)
        if fill == 0
        else b.full(shape, fill, dtype=dtype, device=device)
    )
    converted: list[Array] = []
    by_tail: dict[tuple[int, ...], list[tuple[int, Array]]] = {}
    row = 0
    all_unit = True
    for a in values:
        arr = _as_device_dtype(b, a, dtype, device)
        converted.append(arr)
        n = arr.shape[0]
        if n != 1:
            all_unit = False
        by_tail.setdefault(arr.shape[1:], []).append((row, arr))
        row += n
    if (
        all_unit
        and len(by_tail) < len(converted)
        and _try_strided_tail_copy(b, out, by_tail)
    ):
        return out
    row = 0
    run_start = 0
    run_tail: tuple[int, ...] | None = None
    run_arrs: list[Array] = []
    for arr in converted:
        t_shape = arr.shape[1:]
        if run_tail is not None and t_shape != run_tail:
            stacked = (
                run_arrs[0] if len(run_arrs) == 1 else b.concatenate(run_arrs, axis=0)
            )
            out[(slice(run_start, row), *(slice(0, d) for d in run_tail))] = stacked
            run_start = row
            run_arrs = []
        run_tail = t_shape
        run_arrs.append(arr)
        row += arr.shape[0]
    if run_arrs and run_tail is not None:
        stacked = run_arrs[0] if len(run_arrs) == 1 else b.concatenate(run_arrs, axis=0)
        out[(slice(run_start, row), *(slice(0, d) for d in run_tail))] = stacked
    return out


def _pad_stack_arrays(
    b: Any,
    values: Sequence[Array],
    shape: tuple[int, ...],
    *,
    dtype: Any,
    device: Device,
    fill: int | float = 0,
) -> Array:
    tail = shape[1:]
    if len(values) == 1:
        arr = _as_device_dtype(b, values[0], dtype, device)
        if arr.shape[1:] == tail:
            return b.clone(arr)
        return b.pad(
            arr,
            ((0, 0), *((0, n - d) for n, d in zip(tail, arr.shape[1:]))),
            value=fill,
        )
    if all(a.shape[1:] == tail for a in values):
        return b.concatenate(
            [_as_device_dtype(b, a, dtype, device) for a in values], axis=0
        )
    if b.is_mutable:
        return _pad_stack_mutable(
            b, values, shape, dtype=dtype, device=device, fill=fill
        )
    parts = []
    for a in values:
        arr = _as_device_dtype(b, a, dtype, device)
        if arr.shape[1:] != tail:
            arr = b.pad(
                arr,
                ((0, 0), *((0, n - d) for n, d in zip(tail, arr.shape[1:]))),
                value=fill,
            )
        parts.append(arr)
    return b.concatenate(parts, axis=0)


def _assert_connections_are_well_formed(
    block_type_ind: Array, connections: Array
) -> None:
    conns_np = to_numpy(connections)
    bad = canonical_connection_errors(to_numpy(block_type_ind), conns_np)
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
    conj_host = _cached_host_array(pbt, "conjugation_conn", b)
    if conj_host is not None:
        if not bool(np.any(conj_host)):
            return []
        n_conn_host = (
            pbt.host_data.n_conn
            if isinstance(pbt, PackedBlockTypes)
            else b.to_numpy(pbt.n_conn)
        )
    else:
        if not bool(b.any(pbt.conjugation_conn)):
            _store_host_cache(
                pbt,
                "conjugation_conn",
                np.zeros(pbt.conjugation_conn.shape, dtype=bool),
                pbt.conjugation_conn,
                b,
            )
            return []
        conj_host = np.asarray(b.to_numpy(pbt.conjugation_conn), dtype=bool)
        _store_host_cache(pbt, "conjugation_conn", conj_host, pbt.conjugation_conn, b)
        n_conn_host = (
            pbt.host_data.n_conn
            if isinstance(pbt, PackedBlockTypes)
            else b.to_numpy(pbt.n_conn)
        )
    return find_conjugated_groups(
        b.to_numpy(pose_stack.block_type_ind),
        b.to_numpy(pose_stack.inter_residue_connections),
        conj_host,
        n_conn_host,
        np.asarray([bt.properties.polymer.is_polymer for bt in pbt.active_block_types]),
    )


def _lockstep_group_for_block(pose_stack: PoseStack, rotamer_set: Any) -> Array:
    del pose_stack
    if hasattr(rotamer_set, "group_for_block"):
        return rotamer_set.group_for_block
    from tmol_core.pack.rotamer_set import _correlation_indices

    return _correlation_indices(
        rotamer_set.n_rots_for_block, getattr(rotamer_set, "correlated_groups", ())
    )


def _validate_rows(
    block_types, coordinates, chains, numbers, names, disulfides
) -> None:
    poses = len(block_types)
    seq_checks = (
        (coordinates, chains, numbers, disulfides)
        if names is None
        else (coordinates, chains, numbers, names, disulfides)
    )
    if not poses or any(len(r) != poses for r in seq_checks):
        raise ValueError("pose inputs must have the same nonzero batch length")
    per_pose = (
        zip(block_types, chains, numbers)
        if names is None
        else zip(block_types, chains, numbers, names)
    )
    for types, *rest in per_pose:
        if any(len(r) != len(types) for r in rest):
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
            checked_pbts: set[int] = {id(pbt0)}
            reuse = pbt0.device == dev
            if reuse:
                for p in poses:
                    p_pbt = p.packed_block_types
                    pid = id(p_pbt)
                    if pid in checked_pbts:
                        continue
                    if not is_leading_run(
                        p_pbt.active_block_types, pbt0.active_block_types
                    ):
                        reuse = False
                        break
                    checked_pbts.add(pid)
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
            n_poses, max_b, max_a = (
                layout.n_poses,
                layout.max_n_blocks,
                layout.max_n_atoms,
            )
            i32 = b.dtype("int32")
            coords_dtype = poses[0].coords.dtype

            if reuse:
                remapped = [p.block_type_ind for p in poses]
            else:
                remapped = []
                remap_cache: dict[int, Array | None] = {}
                for p in poses:
                    bti = b.to_device(p.block_type_ind, dev)
                    p_pbt = p.packed_block_types
                    if p_pbt is pbt:
                        remapped.append(bti)
                        continue
                    pid = id(p_pbt)
                    if pid not in remap_cache:
                        if is_leading_run(
                            p_pbt.active_block_types, pbt.active_block_types
                        ):
                            remap_cache[pid] = None
                        else:
                            remap_cache[pid] = b.from_numpy(
                                pbt.inds_for_restypes(p_pbt.active_block_types).astype(
                                    np.int32
                                ),
                                device=dev,
                                dtype=i32,
                            )
                    m = remap_cache[pid]
                    if m is None:
                        remapped.append(bti)
                    else:
                        remapped.append(
                            b.where(
                                bti >= 0,
                                m[b.cast(b.clip_min(bti, 0), b.idx_dtype)],
                                -1,
                            )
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

            def _pad(values, shape, *, fill=0, dtype=i32):
                return _pad_stack_arrays(
                    b, values, shape, dtype=dtype, device=dev, fill=fill
                )

            return PoseStack._from_layout(
                packed_block_types=pbt,
                coords=_pad(
                    [p.coords for p in poses], (n_poses, max_a, 3), dtype=coords_dtype
                ),
                block_coord_offset=_pad(
                    [p.block_coord_offset for p in poses], (n_poses, max_b)
                ),
                inter_residue_connections=_pad(
                    [p.inter_residue_connections for p in poses],
                    (n_poses, max_b, pbt.max_n_conn, 2),
                    fill=-1,
                ),
                inter_block_bondsep=InterBlockBondsep.concatenate(
                    [p._ensure_bondsep().to(dev) for p in poses], max_b, pbt.max_n_conn
                ),
                block_type_ind=_pad(remapped, (n_poses, max_b), fill=-1),
                chain_id=_pad([p.chain_id for p in poses], (n_poses, max_b), fill=-1),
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
        get_idx = by_name.get
        for pi, row in enumerate(trimmed):
            mapped = [get_idx(name, -1) for name in row]
            if -1 in mapped:
                for ri, (name, idx) in enumerate(zip(row, mapped)):
                    if idx < 0:
                        missing.append(f"({name} at pose {pi} residue {ri})")
            else:
                kinds[pi, : len(row)] = mapped
        if missing:
            raise ValueError(
                f"Fatal error: could not resolve residue type by name for the following residues: {', '.join(missing)}\n"
            )

        chains = chain_ids_from_lengths(counts, max_n_res, chain_lengths)
        polymer_flags = np.array(
            [bt.properties.polymer.is_polymer for bt in pbt.active_block_types],
            dtype=bool,
        )
        broken_np = np.zeros((n_poses, max_n_res, 2), dtype=bool)
        empty3 = np.empty((0, 3), dtype=np.int64)
        host = pbt.host_data
        _, first_np, last_np, polymeric_np = canonical_chain_endings(
            chains,
            kinds,
            broken_np,
            kinds >= 0,
            polymer_flags,
            host.polymeric_conn_inds,
            empty3,
            broken_np,
        )
        _annotate_packed_block_types_w_dslf_conn_inds(pbt)
        dslf_conn_host = _cached_host_array(pbt, "canonical_dslf_conn_ind", b)
        if dslf_conn_host is None:
            dslf_conn_host = b.to_numpy(pbt.canonical_dslf_conn_ind)
            _store_host_cache(
                pbt,
                "canonical_dslf_conn_ind",
                dslf_conn_host,
                pbt.canonical_dslf_conn_ind,
                b,
            )
        conns_np, status_np = canonical_wiring(
            kinds.astype(np.int64),
            polymeric_np,
            first_np,
            last_np,
            broken_np,
            host.up_conn_inds,
            host.down_conn_inds,
            dslf_conn_host,
            empty3,
            empty3,
            np.empty((0, 5), dtype=np.int64),
            pbt.max_n_conn,
        )
        if np.any(status_np):
            _assert_connections_are_well_formed(kinds, conns_np)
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

        atom_counts = host.n_atoms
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
            block_types >= 0, pbt.host_data.n_atoms[np.maximum(block_types, 0)], 0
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
            return PoseStack._from_layout(
                packed_block_types=pbt,
                coords=b.from_numpy(coords, device=dev),
                block_coord_offset=b.from_numpy(offsets, device=dev, dtype=i32),
                inter_residue_connections=b.from_numpy(conns, device=dev, dtype=i32),
                inter_block_bondsep=InterBlockBondsep._from_host(distances, b, dev),
                block_type_ind=b.from_numpy(block_types, device=dev, dtype=i32),
                pdb_info=pdb_info,
                constraint_set=None,
                chain_id=(
                    None
                    if _logical_chain_ids is None
                    else b.from_numpy(_logical_chain_ids, device=dev, dtype=i32)
                ),
                device=dev,
            )
