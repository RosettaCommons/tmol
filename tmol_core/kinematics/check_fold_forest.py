"""Fold-forest topology, endpoint, jump-numbering, and split-edge validation."""

from bisect import bisect_right

import numpy

from .fold_forest import EdgeType, _POLYMER, _JUMP, _ROOT_JUMP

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
    bad_edges = numpy.full((n_poses, edges.shape[1]), -1, dtype=numpy.int64)
    counts = numpy.zeros(n_poses, dtype=numpy.int64)
    for i, (nb, row) in enumerate(zip(n_blocks.tolist(), edges.tolist())):
        for j, (etype, start, end, _) in enumerate(row):
            if start >= nb or end >= nb or (etype == _POLYMER and min(start, end) < 0):
                bad_edges[i, counts[i]] = j
                counts[i] += 1
            elif etype == _POLYMER and start != end:
                step = 1 if start < end else -1
                idx = numpy.arange(start, end, step, dtype=numpy.intp)
                polymeric_connection_in_edge[i, idx, idx + step] += 1

    return (polymeric_connection_in_edge, counts, bad_edges)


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
    for i, (row, nb) in enumerate(zip(roots.tolist(), n_blocks.tolist())):

        def neighbors(node):
            counts = connections[i, node]
            return [(j, counts[j] > 1) for j in numpy.flatnonzero(counts).tolist()]

        visited, cycle = _walk_forest(max_n_blocks, row, neighbors)
        if cycle is not None:
            cycles_detected[i] = (1, cycle)
        missing[i, :nb] = 1 - numpy.frombuffer(visited, dtype=numpy.uint8, count=nb)
    return cycles_detected, missing


def _walk_forest(size, roots, neighbors):
    visited = bytearray(size)
    queue = []
    for root in roots:
        if root == -1:
            break
        visited[root] = 1
        queue.append(root)
    for node in queue:
        for child, repeated in neighbors(node):
            if repeated or visited[child]:
                return visited, child
            visited[child] = 1
            queue.append(child)
    return visited, None


def _collect_pose_intervals(pose_edges: list):
    intervals, ends, starts = [], set(), []
    for kind, start, end, _ in pose_edges:
        if kind == -1:
            continue
        if end < 0:
            return None
        ends.add(end)
        if kind == _ROOT_JUMP:
            intervals.append((end, end, -1))
            continue
        if start < 0:
            return None
        starts.append(start)
        if kind == _POLYMER and start != end:
            intervals.append(
                (start + 1, end, start) if start < end else (end, start - 1, start)
            )
        elif kind == _JUMP or kind == _CHEMICAL:
            intervals.append((end, end, start))
        else:
            return None
    return intervals, ends, starts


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
    for node in queue:
        queue.extend(children[node])
    if len(queue) != m:
        return False, False
    return True, all(s in ends for s in non_root_starts)


def _pose_bfs_errors(i: int, nb: int, pose_edges: list, errors: list[str]) -> None:
    """Node-level BFS diagnostic fallback for a pose that failed the fast path."""
    adj: list[list[int]] = [[] for _ in range(nb)]
    pose_roots: list[int] = []
    for etype, start, end, _ in pose_edges:
        if etype == _POLYMER:
            step = 1 if start < end else -1
            for k in range(start, end, step):
                adj[k].append(k + step)
        elif etype == _JUMP or etype == _CHEMICAL:
            v = 0 if (etype == _CHEMICAL and end == -1 and nb == 1) else end
            adj[start].append(v)
        elif etype == _ROOT_JUMP:
            pose_roots.append(end)

    def neighbors(node):
        row = sorted(adj[node])
        return ((j, k + 1 < len(row) and row[k + 1] == j) for k, j in enumerate(row))

    visited, cycle = _walk_forest(nb, pose_roots, neighbors)
    if cycle is not None:
        errors.append(f"FOLD FOREST ERROR: Cycle detected in pose {i} at block {cycle}")
        return
    for j, seen in enumerate(visited):
        if not seen:
            errors.append(f"FOLD FOREST ERROR: Block {j} unreachable in pose {i}")


def _append_pose_jump_errors(
    i: int, pose_edges: list, max_n_edges: int, errors: list[str]
) -> None:
    seen = {}
    bad_indices = []
    n_jumps = 0
    for j, (kind, _, _, index) in enumerate(pose_edges):
        if kind == _JUMP:
            n_jumps += 1
            if seen.setdefault(index, j) != j or not 0 <= index < max_n_edges:
                bad_indices.append(j)
    # Report malformed edges first, followed by gaps in jump-index order.
    for k in range(n_jumps, max_n_edges):
        if k in seen:
            bad_indices.append(seen[k])
    for edge_idx in bad_indices:
        e = pose_edges[edge_idx]
        first = seen[e[3]]
        tag = f"FOLD FOREST ERROR: Jump [p={e[0]}, s={e[1]}, e={e[2]}, ind={e[3]}] in pose {i}"
        if first != edge_idx:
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

    jumps = etype == _JUMP
    ordinary = (etype == _POLYMER) | jumps
    chemical = etype == _CHEMICAL
    bad_start = (start >= nb_col) | ((ordinary | chemical) & (start < 0))
    bad_end = (
        (end >= nb_col)
        | (ordinary & (end < 0))
        | ((etype == _ROOT_JUMP) & (end < -1))
        | (chemical & ((end < -1) | ((end == -1) & (nb_col != 1))))
    )
    bad_any = bad_start | bad_end
    if bad_any.any():
        errors = []
        for i, j in zip(*numpy.nonzero(bad_any)):
            i = int(i)
            j = int(j)
            nb = int(n_blocks[i])
            for name, bad, values in (
                ("start", bad_start, start),
                ("end", bad_end, end),
            ):
                if bad[i, j]:
                    errors.append(
                        f"FOLD FOREST ERROR: Bad edge {j} in pose {i} gives {name} index "
                        f"{int(values[i, j])} out of range; (n_blocks[{i}] = {nb})"
                    )
        raise ValueError("\n".join(errors))

    has_jumps = bool(jumps.any())
    edges_list = edges.tolist()
    n_blocks_list = n_blocks.tolist()

    errors: list[str] = []
    unrooted_poses: list[int] = []
    for i in range(n_poses):
        pose_edges = edges_list[i]
        is_forest, starts_ok = _pose_is_valid_forest_fast(n_blocks_list[i], pose_edges)
        if not is_forest:
            _pose_bfs_errors(i, n_blocks_list[i], pose_edges, errors)
        if not is_forest or not starts_ok:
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
