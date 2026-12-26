"""Chemical-connectivity fold forests shared by the execution frontends."""

import enum
from typing import Any

import attr
import numpy


class EdgeType(enum.IntEnum):
    """Kinds of directed connections represented in a fold forest."""

    polymer = 0
    jump = enum.auto()
    root_jump = enum.auto()
    chemical = enum.auto()


_POLYMER = int(EdgeType.polymer)
_JUMP = int(EdgeType.jump)
_ROOT_JUMP = int(EdgeType.root_jump)
_CHEMICAL = int(EdgeType.chemical)


def _nonpolymeric_kinematic_mask(up_c, down_c, kinematic_c, n_conn, max_slots):
    """Boolean mask ``[n_bt, slots]`` of kinematic non-polymeric connection slots."""
    c_lim = min(max_slots, kinematic_c.shape[1] if kinematic_c.ndim == 2 else 0)
    if c_lim == 0:
        return numpy.zeros((len(n_conn), 0), dtype=bool)
    c_idx = numpy.arange(c_lim)[None, :]
    return (
        kinematic_c[:, :c_lim].astype(bool, copy=False)
        & (c_idx < n_conn[:, None])
        & (c_idx != up_c[:, None])
        & (c_idx != down_c[:, None])
    )


def _emit_chains(chains, bti_p, chain_id_p, chem_parent):
    """Emit fold-forest edge records for ordered polymer chains."""
    branch_blocks = (
        {parent_res for parent_res, _, _ in chem_parent.values()}
        if chem_parent
        else None
    )
    result = []
    jump_idx = 0
    for ci, (start, end) in enumerate(chains):
        if chem_parent and ci in chem_parent:
            parent_res, parent_conn, entry = chem_parent[ci]
            result.append([_CHEMICAL, parent_res, entry, parent_conn])
        else:
            entry = start
            prev = start - 1
            if prev >= 0 and bti_p[prev] >= 0 and chain_id_p[prev] == chain_id_p[start]:
                result.append([_JUMP, prev, start, jump_idx])
                jump_idx += 1
            else:
                result.append([_ROOT_JUMP, -1, start, -1])

        if not branch_blocks:
            if entry != start:
                result.append([_POLYMER, entry, start, -1])
            if entry != end:
                result.append([_POLYMER, entry, end, -1])
        else:
            for run_end in (start, end):
                if entry == run_end:
                    continue
                step = 1 if entry < run_end else -1
                a = entry
                for b in range(entry + step, run_end + step, step):
                    if b in branch_blocks and b != run_end:
                        result.append([_POLYMER, a, b, -1])
                        a = b
                result.append([_POLYMER, a, run_end, -1])
    return result


def _chains_from_general_polymer(real_mask, valid_r, valid_s, n_res):
    """Trace arbitrary polymer paths and cycles into sorted ``(start, end)`` pairs."""
    poly_succ_arr = numpy.full(n_res, -1, dtype=numpy.int64)
    poly_pred_arr = numpy.full(n_res, -1, dtype=numpy.int64)
    poly_succ_arr[valid_r] = valid_s
    poly_pred_arr[valid_s] = valid_r

    poly_succ = poly_succ_arr.tolist()
    visited = bytearray(n_res)
    chains = []
    for r in numpy.flatnonzero(real_mask & (poly_pred_arr < 0)).tolist():
        cur = r
        while poly_succ[cur] >= 0:
            visited[cur] = 1
            cur = poly_succ[cur]
        visited[cur] = 1
        chains.append((r, cur))

    for r in numpy.flatnonzero(real_mask).tolist():
        if visited[r]:
            continue
        cycle = []
        cur = r
        while not visited[cur]:
            visited[cur] = 1
            cycle.append(cur)
            cur = poly_succ[cur]
        n_term = min(cycle)
        c_term = int(poly_pred_arr[n_term])
        chains.append((n_term, c_term))

    chains.sort(key=lambda c: c[0])
    return chains, poly_succ_arr


def _build_pose_fold_forest(
    bti_p,
    irc_p,
    up_c,
    down_c,
    kinematic_c,
    n_conn,
    chain_id_p,
    *,
    nonpoly_kin=None,
):
    """Build fold forest edges for a single pose from its chemical connectivity.

    Backbone (up/down) connections give a disjoint union of simple paths
    (linear chains) and simple cycles (C->N cyclisation). Every other
    kinematic connection is a chemical bond joining two such chains and
    becomes a chemical edge; non-kinematic bonds (disulfides, metal-ligand
    bonds) are left to close on their own.

    Cyclic polymers are broken at the bond entering the lowest-index residue;
    that bond is dropped so the result remains a valid spanning forest.

    Returns a list of ``[type, start, end, jump_idx]`` integer lists.
    """
    n_res = len(bti_p)
    real_mask = bti_p >= 0
    if not real_mask.any():
        return []

    rows = numpy.arange(n_res)
    bt_safe = numpy.where(real_mask, bti_p, 0)
    uc_r = up_c[bt_safe]
    uc_safe = numpy.maximum(uc_r, 0)

    succ_raw = irc_p[rows, uc_safe, 0]
    succ_cs = irc_p[rows, uc_safe, 1]
    s_safe = numpy.maximum(succ_raw, 0)
    dc_s = down_c[bt_safe[s_safe]]

    valid = (
        real_mask
        & (uc_r >= 0)
        & (succ_raw >= 0)
        & real_mask[s_safe]
        & (succ_cs == dc_s)
    )
    contiguous = not bool(numpy.any(valid & (succ_raw != rows + 1)))
    if contiguous:
        has_pred = numpy.zeros(n_res, dtype=bool)
        if n_res > 1:
            has_pred[1:] = valid[:-1]
        starts = numpy.flatnonzero(real_mask & ~has_pred)
        ends = numpy.flatnonzero(real_mask & ~valid)
        chains = list(zip(starts.tolist(), ends.tolist()))
        poly_succ_arr = None
    else:
        valid_r = numpy.flatnonzero(valid)
        chains, poly_succ_arr = _chains_from_general_polymer(
            real_mask, valid_r, succ_raw[valid_r], n_res
        )

    if nonpoly_kin is None:
        nonpoly_kin = _nonpolymeric_kinematic_mask(
            up_c, down_c, kinematic_c, n_conn, irc_p.shape[1]
        )

    chem_parent = _chemical_spanning_forest(
        chains,
        poly_succ_arr,
        bti_p,
        irc_p,
        up_c,
        down_c,
        kinematic_c,
        n_conn,
        real_mask,
        nonpoly_kin=nonpoly_kin,
        bt_safe=bt_safe,
        contiguous=contiguous,
    )
    return _emit_chains(chains, bti_p, chain_id_p, chem_parent)


def _chemical_spanning_forest(
    chains,
    poly_succ_arr,
    bti_p,
    irc_p,
    up_c,
    down_c,
    kinematic_c,
    n_conn,
    real_mask,
    *,
    nonpoly_kin=None,
    bt_safe=None,
    contiguous=False,
):
    """Which chemical bond, if any, builds each polymer chain.

    Each chain is contracted to a node and non-polymeric kinematic bonds are
    spanned breadth-first from each component's lowest-index chain. Returns a
    map from chain index to ``(parent_res, parent_conn, child_res)``.
    """
    if nonpoly_kin is None:
        nonpoly_kin = _nonpolymeric_kinematic_mask(
            up_c, down_c, kinematic_c, n_conn, irc_p.shape[1]
        )
    c_lim = nonpoly_kin.shape[1]
    if c_lim == 0 or not nonpoly_kin.any():
        return {}

    if bt_safe is None:
        bt_safe = numpy.where(real_mask, bti_p, 0)
    partners = irc_p[:, :c_lim, 0]
    cand = real_mask[:, None] & nonpoly_kin[bt_safe] & (partners >= 0)
    if not cand.any():
        return {}

    rs, cs = numpy.nonzero(cand)
    ps = partners[rs, cs]
    valid_p = real_mask[ps]
    if not valid_p.any():
        return {}
    rs = rs[valid_p].tolist()
    cs = cs[valid_p].tolist()
    ps = ps[valid_p].tolist()

    n_res = len(real_mask)
    chain_of = [-1] * n_res
    if contiguous:
        for ci, (start, end) in enumerate(chains):
            chain_of[start : end + 1] = [ci] * (end - start + 1)
    else:
        poly_succ = poly_succ_arr.tolist()
        for ci, (start, end) in enumerate(chains):
            cur = start
            chain_of[cur] = ci
            while cur != end:
                cur = poly_succ[cur]
                chain_of[cur] = ci

    incident: list[list[tuple[int, int, int]]] = [[] for _ in chains]
    for r, c, partner in zip(rs, cs, ps):
        incident[chain_of[r]].append((r, c, partner))
    for bonds in incident:
        if len(bonds) > 1:
            bonds.sort()

    chem_parent = {}
    seen = bytearray(len(chains))
    for ci in range(len(chains)):
        if seen[ci]:
            continue
        seen[ci] = 1
        queue = [ci]
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            for r, c, partner in incident[cur]:
                child = chain_of[partner]
                if seen[child]:
                    continue
                seen[child] = 1
                chem_parent[child] = (r, c, partner)
                queue.append(child)
    return chem_parent


@attr.s(auto_attribs=True, frozen=True)
class FoldForest:
    """Fold trees defining directed assembly edges for each pose in a PoseStack.

    Each edge is a 4-tuple ``(type, start, end, index)`` where ``type`` is an
    :class:`EdgeType`. Jump edges use contiguous indices ``0..n_jumps-1``;
    chemical edges store the source connection slot on ``start``; root-jump
    edges originate at ``-1`` and target ``end``.
    """

    max_n_edges: int
    n_edges: numpy.ndarray
    edges: numpy.ndarray

    @classmethod
    def from_connectivity(
        cls,
        block_type_ind: numpy.ndarray,
        inter_residue_connections: numpy.ndarray,
        chain_id: numpy.ndarray,
        up_conn_inds: numpy.ndarray,
        down_conn_inds: numpy.ndarray,
        n_conn: numpy.ndarray,
        kinematic_conn: numpy.ndarray,
    ) -> "FoldForest":
        """Build batched fold edges from NumPy chemical-connectivity arrays."""
        bti = numpy.asarray(block_type_ind)
        irc = numpy.asarray(inter_residue_connections)
        chain_id = numpy.asarray(chain_id)
        up_c = numpy.asarray(up_conn_inds)
        down_c = numpy.asarray(down_conn_inds)
        n_conn = numpy.asarray(n_conn)
        kinematic_c = numpy.asarray(kinematic_conn)
        if irc.shape[2] == 0:
            if numpy.any(n_conn) or numpy.any(up_c >= 0) or numpy.any(down_c >= 0):
                raise ValueError("connection metadata requires connection slots")
            irc = numpy.full((*bti.shape, 1, 2), -1, dtype=irc.dtype)

        n_poses, n_res = bti.shape
        if n_poses == 0:
            edges = numpy.full((0, 1, 4), -1, dtype=numpy.int64)
            return cls(
                max_n_edges=1,
                n_edges=numpy.zeros(0, dtype=int),
                edges=edges,
            )

        real_mask = bti >= 0
        pose_has_real = real_mask.any(axis=1)
        if n_res == 0 or not pose_has_real.any():
            edges = numpy.full((n_poses, 0, 4), -1, dtype=numpy.int64)
            return cls(
                max_n_edges=0,
                n_edges=numpy.zeros(n_poses, dtype=int),
                edges=edges,
            )

        bt_safe = numpy.where(real_mask, bti, 0)
        uc_r = up_c[bt_safe]
        uc_safe = numpy.maximum(uc_r, 0)

        p_idx = numpy.arange(n_poses)[:, None]
        r_idx = numpy.arange(n_res)[None, :]
        succ_raw = irc[p_idx, r_idx, uc_safe, 0]
        succ_cs = irc[p_idx, r_idx, uc_safe, 1]
        s_safe = numpy.maximum(succ_raw, 0)
        dc_s = down_c[bt_safe[p_idx, s_safe]]

        valid = (
            real_mask
            & (uc_r >= 0)
            & (succ_raw >= 0)
            & real_mask[p_idx, s_safe]
            & (succ_cs == dc_s)
        )
        is_contiguous = ~numpy.any(valid & (succ_raw != r_idx + 1), axis=1)

        has_pred = numpy.zeros((n_poses, n_res), dtype=bool)
        if n_res > 1:
            has_pred[:, 1:] = valid[:, :-1]
        start_mask = real_mask & ~has_pred
        end_mask = real_mask & ~valid

        nonpoly_kin = _nonpolymeric_kinematic_mask(
            up_c, down_c, kinematic_c, n_conn, irc.shape[2]
        )
        has_nonpoly = bool(nonpoly_kin.any())

        all_pose_edges = []
        for p in range(n_poses):
            if not pose_has_real[p]:
                all_pose_edges.append([])
                continue
            if is_contiguous[p]:
                starts = numpy.flatnonzero(start_mask[p])
                ends = numpy.flatnonzero(end_mask[p])
                chains = list(zip(starts.tolist(), ends.tolist()))
                poly_succ_arr = None
            else:
                valid_r = numpy.flatnonzero(valid[p])
                chains, poly_succ_arr = _chains_from_general_polymer(
                    real_mask[p], valid_r, succ_raw[p, valid_r], n_res
                )
            chem_parent = (
                _chemical_spanning_forest(
                    chains,
                    poly_succ_arr,
                    bti[p],
                    irc[p],
                    up_c,
                    down_c,
                    kinematic_c,
                    n_conn,
                    real_mask[p],
                    nonpoly_kin=nonpoly_kin,
                    bt_safe=bt_safe[p],
                    contiguous=bool(is_contiguous[p]),
                )
                if has_nonpoly
                else {}
            )
            all_pose_edges.append(
                _emit_chains(chains, bti[p], chain_id[p], chem_parent)
            )

        max_n_edges = max((len(e) for e in all_pose_edges), default=1)
        edges = numpy.full((n_poses, max_n_edges, 4), -1, dtype=numpy.int64)
        n_edges = numpy.zeros(n_poses, dtype=int)
        for p, edges_p in enumerate(all_pose_edges):
            n = len(edges_p)
            if n > 0:
                edges[p, :n] = edges_p
            n_edges[p] = n

        return cls(max_n_edges=max_n_edges, n_edges=n_edges, edges=edges)

    @classmethod
    def reasonable_fold_forest(
        cls,
        pose_stack: Any,
        *,
        chain_id: Any = None,
    ) -> "FoldForest":
        """Create a fold forest for each pose using polymer and kinematic connectivity."""
        from tmol_core.chemical.packed import PackedBlockTypesData
        from tmol_core.pose.packed_block_types import (
            _annotate_packed_block_types_w_kinematic_conns,
        )
        from tmol_core.runtime import backend_for_array

        be = backend_for_array(pose_stack.block_type_ind)
        block_types = be.to_numpy(pose_stack.block_type_ind)
        if chain_id is None:
            if be.name == "torch":
                chain_id_arr = be.to_numpy(pose_stack.chain_id)
            else:
                info = getattr(pose_stack, "pdb_info", None)
                if info is not None and len(info.chain_labels) == len(block_types):
                    chain_id_arr = numpy.full(block_types.shape, None, dtype=object)
                    for pose, labels in enumerate(info.chain_labels):
                        real = numpy.flatnonzero(block_types[pose] >= 0)
                        needed = int(real[-1]) + 1 if len(real) else 0
                        if len(labels) < needed or len(labels) > block_types.shape[1]:
                            raise ValueError(
                                "pose chain metadata does not match its block layout"
                            )
                        chain_id_arr[pose, : len(labels)] = labels
                elif getattr(pose_stack, "_chain_id", None) is not None:
                    chain_id_arr = be.to_numpy(pose_stack._chain_id)
                else:
                    raise ValueError(
                        "chain_id is required when pose chain metadata is absent"
                    )
        else:
            chain_id_arr = (
                be.to_numpy(chain_id)
                if be.is_array(chain_id)
                else numpy.asarray(chain_id)
            )
            if chain_id_arr.shape != block_types.shape:
                raise ValueError("chain_id must have shape (poses, blocks)")
        if be.name != "torch" and any(
            label is None for label in chain_id_arr[block_types >= 0]
        ):
            raise ValueError("chain_id must identify every real block")

        pbt = pose_stack.packed_block_types
        if be.name == "torch":
            _annotate_packed_block_types_w_kinematic_conns(pbt)
            tensors = (
                pbt.down_conn_inds,
                pbt.up_conn_inds,
                pbt.n_conn,
                pbt.kinematic_conn,
            )
            can_cache = all(
                not (callable(getattr(t, "is_inference", None)) and t.is_inference())
                and hasattr(t, "_version")
                for t in tensors
            )
            cached = getattr(pbt, "_fold_forest_connections_torch", None)
            if (
                can_cache
                and cached is not None
                and all(
                    t is ct and t._version == cv
                    for t, (ct, cv) in zip(tensors, cached[0])
                )
            ):
                down, up, n_conn, flags = cached[1]
            else:
                down, up, n_conn, flags = (be.to_numpy(t) for t in tensors)
                if can_cache:
                    object.__setattr__(
                        pbt,
                        "_fold_forest_connections_torch",
                        (
                            tuple((t, t._version) for t in tensors),
                            (down, up, n_conn, flags),
                        ),
                    )
        else:
            cached = getattr(pbt, "_fold_forest_connections", None)
            if cached is None:
                host = getattr(pbt, "_host_data", None)
                if host is not None:
                    down = host.down_conn_inds
                    up = host.up_conn_inds
                    n_conn = host.n_conn
                else:
                    down, up = PackedBlockTypesData.join_polymeric_connections(
                        pbt.active_block_types
                    )
                    n_conn = be.to_numpy(pbt.n_conn)
                flags = PackedBlockTypesData.join_kinematic_connections(
                    pbt.active_block_types, pbt.max_n_conn
                )
                cached = (down, up, n_conn, flags)
                object.__setattr__(pbt, "_fold_forest_connections", cached)
            down, up, n_conn, flags = cached

        return cls.from_connectivity(
            block_types,
            be.to_numpy(pose_stack.inter_residue_connections),
            chain_id_arr,
            up,
            down,
            n_conn,
            flags,
        )

    @classmethod
    def from_edges(cls, edges: numpy.ndarray) -> "FoldForest":
        """Construct a fold forest from a padded edge array.

        Args:
            edges: Edge records shaped ``[pose, edge, 4]``. Unused entries
                have ``-1`` in their edge-type column.

        Returns:
            A fold forest with per-pose edge counts inferred from ``edges``.
        """
        return cls(
            max_n_edges=edges.shape[1],
            n_edges=numpy.sum(edges[:, :, 0] != -1, axis=1),
            edges=edges,
        )
