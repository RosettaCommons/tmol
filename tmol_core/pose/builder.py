"""Unified PoseStackBuilder, canonical connection wiring, and conjugated groups."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tmol_core.chemical.restypes import _ONE_LETTER_CODE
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
    _host_annotation,
    _store_host_cache,
)
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.pose.sequences import (
    chain_ids_from_lengths,
    find_connections_in_sequences,
    resolve_connection_pairs,
)
from tmol_core.runtime import Array, Device, backend_for_array, to_numpy


def _as_device_dtype(b: Any, arr: Array, dtype: Any, device: Device) -> Array:
    out = b.to_device(arr, device)
    return b.cast(out, dtype) if out.dtype != dtype else out


def _pad_stack_mutable(b, values, shape, dtype, device, fill) -> Array:
    out = (
        b.zeros(shape, dtype=dtype, device=device)
        if fill == 0
        else b.full(shape, fill, dtype=dtype, device=device)
    )
    runs: list[list[Any]] = []
    by_tail: dict[tuple[int, ...], tuple[list[int], list[Array]]] = {}
    row, all_unit = 0, True
    for i, a in enumerate(values):
        arr = _as_device_dtype(b, a, dtype, device)
        n, tail = arr.shape[0], arr.shape[1:]
        if not runs or runs[-1][2] != tail:
            runs.append([row, row, tail, []])
        runs[-1][1] = row = row + n
        runs[-1][3].append(arr)
        all_unit = all_unit and n == 1
        if all_unit:
            rs, xs = by_tail.setdefault(tail, ([], []))
            rs.append(i)
            xs.append(arr)
    plans = [(slice(s, e), tail, arrs) for s, e, tail, arrs in runs]
    if all_unit and len(by_tail) < len(values):
        strided = []
        for tail, (rs, xs) in by_tail.items():
            step = 1 if len(rs) == 1 else rs[1] - rs[0]
            if step <= 0 or any(y - x != step for x, y in zip(rs, rs[1:])):
                break
            strided.append((slice(rs[0], rs[-1] + step, step), tail, xs))
        else:
            plans = strided
    for sl, tail, arrs in plans:
        dst = (sl, *(slice(0, d) for d in tail))
        out[dst] = arrs[0] if len(arrs) == 1 else b.concatenate(arrs, axis=0)
    return out


def _pad_stack_arrays(b, values, shape, *, dtype, device, fill=0) -> Array:
    tail = shape[1:]

    def pad_one(a: Array) -> Array:
        arr = _as_device_dtype(b, a, dtype, device)
        if arr.shape[1:] == tail:
            return arr
        widths = ((0, 0), *((0, n - d) for n, d in zip(tail, arr.shape[1:])))
        return b.pad(arr, widths, value=fill)

    if len(values) == 1:
        arr = pad_one(values[0])
        return b.clone(arr) if values[0].shape[1:] == tail else arr
    if b.is_mutable and not all(a.shape[1:] == tail for a in values):
        return _pad_stack_mutable(b, values, shape, dtype, device, fill)
    return b.concatenate([pad_one(a) for a in values], axis=0)


def _assert_connections_are_well_formed(
    block_type_ind: Array, connections: Array
) -> None:
    conns_np = to_numpy(connections)
    bad = canonical_connection_errors(to_numpy(block_type_ind), conns_np)
    if bad.any():
        r = np.argwhere(bad)[:20]
        rows = np.concatenate((r, conns_np[r[:, 0], r[:, 1], r[:, 2]]), axis=1)
        raise RuntimeError(
            f"malformed inter-residue connections (pose, block, port, partner, partner port): {rows.tolist()}"
        )


def _find_conjugated_groups(pose_stack: PoseStack) -> list[ConjugatedGroup]:
    pbt = pose_stack.packed_block_types
    _annotate_packed_block_types_w_conjugation_conns(pbt)
    b = backend_for_array(pose_stack.block_type_ind)
    if (conj_host := _cached_host_array(pbt, "conjugation_conn", b)) is None:
        cc = pbt.conjugation_conn
        conj_host = (
            np.asarray(b.to_numpy(cc), bool)
            if bool(b.any(cc))
            else np.zeros(cc.shape, bool)
        )
        _store_host_cache(pbt, "conjugation_conn", conj_host, cc, b)
    if not bool(np.any(conj_host)):
        return []
    n_conn = (
        pbt.host_data.n_conn
        if isinstance(pbt, PackedBlockTypes)
        else b.to_numpy(pbt.n_conn)
    )
    return find_conjugated_groups(
        b.to_numpy(pose_stack.block_type_ind),
        b.to_numpy(pose_stack.inter_residue_connections),
        conj_host,
        n_conn,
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
    extra = (names,) if names is not None else ()
    if not poses or any(
        len(r) != poses for r in (coordinates, chains, numbers, *extra, disulfides)
    ):
        raise ValueError("pose inputs must have the same nonzero batch length")
    if any(
        len(r) != len(types)
        for types, *rest in zip(block_types, chains, numbers, *extra)
        for r in rest
    ):
        raise ValueError("residue metadata must match each pose's block count")
    if not any(len(r) for r in block_types):
        raise ValueError("pose batch contains no residues")


def _pack_rows(rows, shape, fill, dtype, fn=None) -> np.ndarray:
    out = np.full(shape, fill, dtype)
    for pi, row in enumerate(rows):
        out[pi, : len(row)] = [fn(x) for x in row] if fn else row
    return out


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
            uniq = {id(p.packed_block_types): p.packed_block_types for p in poses}
            reuse = pbt0.device == dev and all(
                o is pbt0
                or is_leading_run(o.active_block_types, pbt0.active_block_types)
                for o in uniq.values()
            )
            if reuse:
                pbt = pbt0
            else:
                rset = pbt0.restype_set if pbt0._restype_context is not None else None
                pbt = type(pbt0).from_restype_list(
                    pbt0.chem_db, rset, merged_block_types(poses), device=dev
                )
            ly = concatenation_layout(poses)
            n_p, max_b, max_a = ly.n_poses, ly.max_n_blocks, ly.max_n_atoms
            i32, cdt = b.dtype("int32"), poses[0].coords.dtype

            if reuse:
                remapped = [p.block_type_ind for p in poses]
            else:
                rmap = {
                    pid: b.from_numpy(
                        pbt.inds_for_restypes(ts).astype(np.int32),
                        device=dev,
                        dtype=i32,
                    )
                    for pid, pp in uniq.items()
                    if pp is not pbt
                    and not is_leading_run(
                        ts := pp.active_block_types, pbt.active_block_types
                    )
                }
                remapped = []
                for p in poses:
                    bti = b.to_device(p.block_type_ind, dev)
                    if (m := rmap.get(id(p.packed_block_types))) is not None:
                        bti = b.where(
                            bti >= 0, m[b.cast(b.clip_min(bti, 0), b.idx_dtype)], -1
                        )
                    remapped.append(bti)

            csets = [
                None if p.constraint_set is None else p.constraint_set.to(dev)
                for p in poses
            ]
            if (cs := next((c for c in csets if c is not None), None)) is not None:
                cs = type(cs).concatenate(
                    csets,
                    from_multiple_pose_stacks=True,
                    n_poses=n_p,
                    pose_stack_offset=ly.pose_offsets,
                )

            def _pad(src, shape, *, fill=0, dtype=i32):
                vals = [getattr(p, src) for p in poses] if isinstance(src, str) else src
                return _pad_stack_arrays(
                    b, vals, shape, dtype=dtype, device=dev, fill=fill
                )

            coords = _pad("coords", (n_p, max_a, 3), dtype=cdt)
            bco = _pad("block_coord_offset", (n_p, max_b))
            irc = _pad(
                "inter_residue_connections", (n_p, max_b, pbt.max_n_conn, 2), fill=-1
            )
            ibb = InterBlockBondsep.concatenate(
                [p._ensure_bondsep().to(dev) for p in poses], max_b, pbt.max_n_conn
            )
            bti = _pad(remapped, (n_p, max_b), fill=-1)
            cid = _pad("chain_id", (n_p, max_b), fill=-1)
            pdb = PDBInfo(**concatenate_pdb_info(poses, n_p, ly.pose_offsets, max_b))
            return PoseStack._from_layout(
                packed_block_types=pbt,
                coords=coords,
                block_coord_offset=bco,
                inter_residue_connections=irc,
                inter_block_bondsep=ibb,
                block_type_ind=bti,
                chain_id=cid,
                pdb_info=pdb,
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
        active, dev = pbt.active_block_types, pbt.device
        b = backend_for_array(pbt.n_atoms)
        trimmed, named_conns = find_connections_in_sequences(sequences)

        by_name: dict[str, int] = {}
        for i, bt in enumerate(active):
            if one := _ONE_LETTER_CODE.get(bt.name):
                by_name.setdefault(one, i)
            by_name[bt.name] = i  # Explicit names always override one-letter aliases.

        counts = [len(row) for row in trimmed]
        if not counts or not max(counts):
            raise ValueError("pose batch contains no residues")
        n_poses, max_n_res = len(counts), max(counts)
        kinds, missing = np.full((n_poses, max_n_res), -1, np.int32), []
        for pi, row in enumerate(trimmed):
            mapped = [by_name.get(name, -1) for name in row]
            if -1 in mapped:
                missing.extend(
                    f"({name} at pose {pi} residue {ri})"
                    for ri, (name, idx) in enumerate(zip(row, mapped))
                    if idx < 0
                )
            else:
                kinds[pi, : len(row)] = mapped
        if missing:
            raise ValueError(
                f"Fatal error: could not resolve residue type by name for the following residues: {', '.join(missing)}\n"
            )

        chains = chain_ids_from_lengths(counts, max_n_res, chain_lengths)
        poly = np.array([bt.properties.polymer.is_polymer for bt in active], bool)
        brk, e3, e5 = (
            np.zeros((n_poses, max_n_res, 2), bool),
            np.empty((0, 3), np.int64),
            np.empty((0, 5), np.int64),
        )
        host = pbt.host_data
        _, first, last, polymeric = canonical_chain_endings(
            chains, kinds, brk, kinds >= 0, poly, host.polymeric_conn_inds, e3, brk
        )
        _annotate_packed_block_types_w_dslf_conn_inds(pbt)
        dslf = _host_annotation(pbt, "canonical_dslf_conn_ind", b)
        conns_np, status_np = canonical_wiring(
            kinds.astype(np.int64),
            polymeric,
            first,
            last,
            brk,
            host.up_conn_inds,
            host.down_conn_inds,
            dslf,
            e3,
            e3,
            e5,
            pbt.max_n_conn,
        )
        if np.any(status_np):
            _assert_connections_are_well_formed(kinds, conns_np)
            raise RuntimeError(
                f"malformed inter-residue connections: pose status {status_np.tolist()}"
            )
        conns = conns_np.astype(np.int32, copy=False)
        for pi, edges in enumerate(
            resolve_connection_pairs(active, sequences, kinds, named_conns)
        ):
            for left, lc, right, rc in edges:
                connect_residues(conns, pi, left, right, lc, rc)

        rows = [row[:n] for row, n in zip(kinds, counts)]
        zeros = [np.zeros((int(host.n_atoms[r].sum()), 3), np.float32) for r in rows]
        ch_lbls = [[chr(65 + int(c)) for c in r[:n]] for r, n in zip(chains, counts)]
        res_nums = [np.arange(1, n + 1) for n in counts]
        with b.device_scope(dev):
            return cls.from_block_types_and_coords(
                pbt,
                rows,
                zeros,
                ch_lbls,
                res_nums,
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
        if connections_per_pose is not None:
            if len(connections_per_pose) != len(rows):
                raise ValueError("connections must match the pose batch length")
            if disulfide_pairs_per_pose is not None:
                raise ValueError(
                    "use explicit connections or disulfide pairs, not both"
                )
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

        block_types = _pack_rows(rows, (len(rows), max(map(len, rows))), -1, np.int32)
        counts = np.where(
            block_types >= 0, pbt.host_data.n_atoms[np.maximum(block_types, 0)], 0
        )
        cumulative = np.cumsum(counts, axis=1, dtype=np.int32)
        offsets, totals = cumulative - counts, cumulative[:, -1]

        coords_host = [to_numpy(x) for x in coords_per_pose]
        dtype = np.result_type(*(x.dtype for x in coords_host))
        if dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise TypeError("coordinates must have float32 or float64 dtype")
        if dtype == np.dtype("float64"):
            b.check_float64_allowed()
        coords = np.zeros((len(rows), int(totals.max()), 3), dtype)
        for pi, (src, tot) in enumerate(zip(coords_host, totals)):
            arr = np.asarray(src, dtype=dtype)
            if arr.shape != (tot, 3):
                raise ValueError(
                    "coordinate shape does not match the residue atom counts"
                )
            coords[pi, :tot] = arr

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
        bshape, cshape = block_types.shape, coords.shape[:2]
        pdb_info = PDBInfo(
            residue_labels=_pack_rows(res_num_per_pose, bshape, -1, np.int32),
            residue_insertion_codes=np.full(bshape, "", object),
            chain_labels=_pack_rows(chain_id_per_pose, bshape, "", object, str),
            atom_occupancy=np.full(cshape, DEFAULT_ATOM_OCCUPANCY, np.float32),
            atom_b_factor=np.full(cshape, DEFAULT_ATOM_B_FACTOR, np.float32),
        )
        i32 = b.dtype("int32")

        def to_i32(x):
            return b.from_numpy(x, device=dev, dtype=i32)

        with b.device_scope(dev):
            return PoseStack._from_layout(
                packed_block_types=pbt,
                coords=b.from_numpy(coords, device=dev),
                block_coord_offset=to_i32(offsets),
                inter_residue_connections=to_i32(conns),
                inter_block_bondsep=InterBlockBondsep._from_host(distances, b, dev),
                block_type_ind=to_i32(block_types),
                pdb_info=pdb_info,
                constraint_set=None,
                chain_id=(
                    None if _logical_chain_ids is None else to_i32(_logical_chain_ids)
                ),
                device=dev,
            )
