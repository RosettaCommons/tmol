"""Fold-forest topology, endpoint, jump-numbering, and split-edge validation."""

from bisect import bisect_right

import numpy

from .fold_forest import EdgeType

_POLYMER = int(EdgeType.polymer)
_JUMP = int(EdgeType.jump)
_ROOT_JUMP = int(EdgeType.root_jump)
_CHEMICAL = int(EdgeType.chemical)


def _mark_polymeric_bonds_in_foldforest_edges(
    n_poses: int,
    max_n_blocks: int,
    n_blocks: numpy.ndarray,
    edges: numpy.ndarray,
):
    """Make each implicit i-to-i+1 or i-to-(i-1) polymer bond explicit."""
    polymeric_connection_in_edge = numpy.zeros(
        (n_poses, max_n_blocks, max_n_blocks), dtype=numpy.int64
    )
    max_n_edges = edges.shape[1]
    bad_edges = numpy.full((n_poses, max_n_edges), -1, dtype=numpy.int64)
    count_bad_for_pose = numpy.zeros((n_poses,), dtype=numpy.int64)
    edges_list = edges.tolist()
    n_blocks_list = n_blocks.tolist()
    for i in range(n_poses):
        nb = n_blocks_list[i]
        count_bad = 0
        conn_i = polymeric_connection_in_edge[i]
        for j, (etype, start, end, _) in enumerate(edges_list[i]):
            if (
                start >= nb
                or end >= nb
                or (etype == _POLYMER and (start < 0 or end < 0))
            ):
                bad_edges[i, count_bad] = j
                count_bad += 1
                continue
            if etype == _POLYMER and start != end:
                if start < end:
                    idx = numpy.arange(start, end, dtype=numpy.intp)
                    conn_i[idx, idx + 1] += 1
                else:
                    idx = numpy.arange(start, end, -1, dtype=numpy.intp)
                    conn_i[idx, idx - 1] += 1
        count_bad_for_pose[i] = count_bad

    return (polymeric_connection_in_edge, count_bad_for_pose, bad_edges)


def _bfs_proper_forest(
    roots: numpy.ndarray,
    n_blocks: numpy.ndarray,
    connections: numpy.ndarray,
):
    n_poses, max_n_blocks = connections.shape[:2]
    assert n_blocks.shape[0] == n_poses
    assert roots.shape[0] == n_poses

    cycles_detected = numpy.zeros((n_poses, 2), dtype=numpy.int64)
    missing = numpy.zeros((n_poses, max_n_blocks), dtype=numpy.int64)
    roots_list = roots.tolist()
    n_blocks_list = n_blocks.tolist()

    for i in range(n_poses):
        found_cycle = False
        visited = bytearray(max_n_blocks)
        queue = []
        for r in roots_list[i]:
            if r == -1:
                break
            queue.append(r)
            visited[r] = 1
        conn_i = connections[i]
        head = 0
        while head < len(queue) and not found_cycle:
            row = conn_i[queue[head]]
            head += 1
            for j in numpy.flatnonzero(row).tolist():
                if row[j] > 1 or visited[j]:
                    found_cycle = True
                    cycles_detected[i, 0] = 1
                    cycles_detected[i, 1] = j
                    break
                visited[j] = 1
                queue.append(j)
        for j in range(n_blocks_list[i]):
            if not visited[j]:
                missing[i, j] = 1
    return cycles_detected, missing


def _collect_pose_intervals(pose_edges: list):
    """Parse pose edges into ``(intervals, ends, non_root_starts)`` or ``None``."""
    intervals = []
    ends = set()
    non_root_starts = []
    for etype, start, end, _ in pose_edges:
        if etype == -1:
            continue
        ends.add(end)
        if etype == _POLYMER:
            if start < 0 or end < 0 or start == end:
                return None
            non_root_starts.append(start)
            intervals.append(
                (start + 1, end, start) if start < end else (end, start - 1, start)
            )
        elif etype == _JUMP or etype == _CHEMICAL:
            if start < 0 or end < 0:
                return None
            non_root_starts.append(start)
            intervals.append((end, end, start))
        elif etype == _ROOT_JUMP:
            if end < 0:
                return None
            intervals.append((end, end, -1))
        else:
            return None
    return intervals, ends, non_root_starts


def _pose_is_valid_forest_fast(nb: int, pose_edges: list) -> tuple[bool, bool]:
    """O(m log m) fast path proving a pose's edges form a spanning forest.

    Returns ``(is_valid_forest, all_starts_rooted)``. When ``is_valid_forest``
    is False, the caller falls back to node-level BFS for exact diagnostics.
    """
    parsed = _collect_pose_intervals(pose_edges)
    if parsed is None:
        return False, False
    intervals, ends, non_root_starts = parsed

    if nb == 0:
        return (not intervals), True
    m = len(intervals)
    if m == 0:
        return False, False

    if m == 1:
        lo, hi, src = intervals[0]
        return (lo == 0 and hi == nb - 1 and src == -1), True
    if m == 2:
        a, b = intervals
        if a[0] > b[0]:
            a, b = b, a
        if a[0] == 0 and b[1] == nb - 1 and b[0] == a[1] + 1:
            if (a[2] == -1 and (b[2] == -1 or a[0] <= b[2] <= a[1])) or (
                b[2] == -1 and b[0] <= a[2] <= b[1]
            ):
                return True, all(s in ends for s in non_root_starts)
        return False, False

    intervals.sort()
    if intervals[0][0] != 0 or intervals[-1][1] != nb - 1:
        return False, False
    if any(intervals[idx][0] != intervals[idx - 1][1] + 1 for idx in range(1, m)):
        return False, False

    los = [iv[0] for iv in intervals]
    children: list[list[int]] = [[] for _ in range(m)]
    queue = []
    for idx, (_, _, src) in enumerate(intervals):
        if src == -1:
            queue.append(idx)
        else:
            children[bisect_right(los, src) - 1].append(idx)
    head = 0
    while head < len(queue):
        queue.extend(children[queue[head]])
        head += 1
    if len(queue) != m:
        return False, False
    return True, all(s in ends for s in non_root_starts)


def _pose_bfs_errors(i: int, nb: int, pose_edges: list, errors: list[str]) -> None:
    """Node-level BFS diagnostic fallback for a pose that failed the fast path."""
    adj: list[list[int]] = [[] for _ in range(nb)]
    pose_roots: list[int] = []
    for etype, start, end, _ in pose_edges:
        if etype == _POLYMER:
            if start < end:
                for k in range(start, end):
                    adj[k].append(k + 1)
            elif start > end:
                for k in range(start, end, -1):
                    adj[k].append(k - 1)
        elif etype == _JUMP or etype == _CHEMICAL:
            v = 0 if (etype == _CHEMICAL and end == -1 and nb == 1) else end
            adj[start].append(v)
        elif etype == _ROOT_JUMP:
            pose_roots.append(end)

    visited = bytearray(nb)
    queue = []
    for r in pose_roots:
        if r == -1:
            break
        queue.append(r)
        visited[r] = 1

    head = 0
    while head < len(queue):
        nbrs = adj[queue[head]]
        head += 1
        n_nbrs = len(nbrs)
        if n_nbrs > 1:
            nbrs.sort()
        for idx, j in enumerate(nbrs):
            if (idx + 1 < n_nbrs and nbrs[idx + 1] == j) or visited[j]:
                errors.append(
                    f"FOLD FOREST ERROR: Cycle detected in pose {i} at block {j}"
                )
                return
            visited[j] = 1
            queue.append(j)

    for j in range(nb):
        if not visited[j]:
            errors.append(f"FOLD FOREST ERROR: Block {j} unreachable in pose {i}")


def _append_pose_jump_errors(
    i: int, pose_edges: list, max_n_edges: int, errors: list[str]
) -> None:
    seen = [-1] * max_n_edges
    n_jumps = 0
    bad_indices: list[int] = []
    for j, (etype, _, _, jind) in enumerate(pose_edges):
        if etype == _JUMP:
            n_jumps += 1
            if jind < 0 or jind >= max_n_edges or seen[jind] != -1:
                bad_indices.append(j)
            else:
                seen[jind] = j
    for j in range(n_jumps, max_n_edges):
        if seen[j] != -1:
            bad_indices.append(seen[j])
    for edge_idx in bad_indices:
        e = pose_edges[edge_idx]
        first = -1
        for k in range(edge_idx):
            ek = pose_edges[k]
            if ek[0] == _JUMP and ek[3] == e[3]:
                first = k
                break
        tag = f"FOLD FOREST ERROR: Jump [p={e[0]}, s={e[1]}, e={e[2]}, ind={e[3]}] in pose {i}"
        if first != -1:
            ek = pose_edges[first]
            errors.append(
                f"{tag} has repeated jump index with edge {first} "
                f"[p={ek[0]}, s={ek[1]}, e={ek[2]}, ind={ek[3]}]"
            )
        elif e[3] < 0:
            errors.append(f"{tag} has negative jump index")
        else:
            errors.append(
                f"{tag} has a non-contiguous-starting-at-0 jump index "
                f"(n jumps total: {n_jumps})"
            )


def _append_pose_unrooted_start_errors(
    i: int, pose_edges: list, errors: list[str]
) -> None:
    ends = {end for etype, _, end, _ in pose_edges if etype != -1}
    for j, (edge_type, start, _, _) in enumerate(pose_edges):
        if edge_type != -1 and edge_type != _ROOT_JUMP and start not in ends:
            errors.append(
                f"FOLD FOREST ERROR: Edge {j} in pose {i} starts at block {start}, "
                "which no edge builds. Split the edge that spans it so that it ends there."
            )


def validate_fold_forest(
    n_blocks: numpy.ndarray,
    edges: numpy.ndarray,
):
    """Validate batched fold-forest edges and raise with pose-specific details.

    Args:
        n_blocks: Number of real blocks in each pose, shaped ``[pose]``.
        edges: Fold-forest edges shaped ``[pose, edge, 4]``.

    Raises:
        ValueError: If an edge is invalid, connectivity is incomplete or cyclic,
            or jump numbering is inconsistent.
    """
    if n_blocks.size == 0:
        return

    n_poses, max_n_edges = edges.shape[0], edges.shape[1]
    etype = edges[:, :, 0]
    start = edges[:, :, 1]
    end = edges[:, :, 2]
    nb_col = n_blocks[:, None]

    bad_start = (start >= nb_col) | (
        ((etype == _POLYMER) | (etype == _JUMP) | (etype == _CHEMICAL)) & (start < 0)
    )
    bad_end = (
        (end >= nb_col)
        | (((etype == _POLYMER) | (etype == _JUMP)) & (end < 0))
        | ((etype == _ROOT_JUMP) & (end < -1))
        | ((etype == _CHEMICAL) & ((end < -1) | ((end == -1) & (nb_col != 1))))
    )
    bad_any = bad_start | bad_end
    if bad_any.any():
        errors = []
        for i, j in zip(*numpy.nonzero(bad_any)):
            i = int(i)
            j = int(j)
            nb = int(n_blocks[i])
            if bad_start[i, j]:
                errors.append(
                    f"FOLD FOREST ERROR: Bad edge {j} in pose {i} gives start index "
                    f"{int(start[i, j])} out of range; (n_blocks[{i}] = {nb})"
                )
            if bad_end[i, j]:
                errors.append(
                    f"FOLD FOREST ERROR: Bad edge {j} in pose {i} gives end index "
                    f"{int(end[i, j])} out of range; (n_blocks[{i}] = {nb})"
                )
        raise ValueError("\n".join(errors))

    has_jumps = bool((etype == _JUMP).any())
    edges_list = edges.tolist()
    n_blocks_list = n_blocks.tolist()

    errors: list[str] = []
    unrooted_poses: list[int] = []
    for i in range(n_poses):
        pose_edges = edges_list[i]
        is_forest, starts_ok = _pose_is_valid_forest_fast(n_blocks_list[i], pose_edges)
        if not is_forest:
            _pose_bfs_errors(i, n_blocks_list[i], pose_edges, errors)
            unrooted_poses.append(i)
        elif not starts_ok:
            unrooted_poses.append(i)

    if has_jumps:
        for i in range(n_poses):
            _append_pose_jump_errors(i, edges_list[i], max_n_edges, errors)

    if errors:
        raise ValueError("\n".join(errors))

    if unrooted_poses:
        start_errors: list[str] = []
        for i in unrooted_poses:
            _append_pose_unrooted_start_errors(i, edges_list[i], start_errors)
        if start_errors:
            raise ValueError("\n".join(start_errors))


_validate_fold_forest = validate_fold_forest
