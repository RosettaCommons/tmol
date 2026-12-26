from bisect import bisect_right

import numpy

from .fold_forest import EdgeType


def _mark_polymeric_bonds_in_foldforest_edges(
    n_poses: int,
    max_n_blocks: int,
    n_blocks: numpy.ndarray,
    edges: numpy.ndarray,
):
    """Make each implicit i-to-i+1 or i-to-(i-1) polymer bond explicit

    Notes
    -----
    This code does not ensure that the polymeric bonds between
    these two residues are present in the PoseStack; this means
    that if there are missing loops, e.g., that we can still
    "fold through" them.
    """
    polymeric_connection_in_edge = numpy.zeros(
        (n_poses, max_n_blocks, max_n_blocks), dtype=numpy.int64
    )
    max_n_edges = edges.shape[1]
    bad_edges = numpy.full((n_poses, max_n_edges), -1, dtype=numpy.int64)
    count_bad_for_pose = numpy.zeros((n_poses,), dtype=numpy.int64)
    edges_list = edges.tolist()
    n_blocks_list = n_blocks.tolist()
    polymer_edge = int(EdgeType.polymer)
    for i in range(n_poses):
        nb = n_blocks_list[i]
        count_bad = 0
        pose_edges = edges_list[i]
        conn_i = polymeric_connection_in_edge[i]
        for j, (etype, start, end, _) in enumerate(pose_edges):
            if (
                start >= nb
                or end >= nb
                or (etype == polymer_edge and (start < 0 or end < 0))
            ):
                bad_edges[i, count_bad] = j
                count_bad += 1
                continue
            if etype == polymer_edge and start != end:
                if start < end:
                    idx = numpy.arange(start, end, dtype=numpy.intp)
                    conn_i[idx, idx + 1] += 1
                else:
                    idx = numpy.arange(start, end, -1, dtype=numpy.intp)
                    conn_i[idx, idx - 1] += 1
        count_bad_for_pose[i] = count_bad

    return (polymeric_connection_in_edge, count_bad_for_pose, bad_edges)


def _bfs_proper_forest(  # noqa: C901
    roots: numpy.ndarray,
    n_blocks: numpy.ndarray,
    connections: numpy.ndarray,
):
    n_poses = connections.shape[0]
    max_n_blocks = connections.shape[1]
    assert n_blocks.shape[0] == n_poses
    assert roots.shape[0] == n_poses

    cycles_detected = numpy.zeros((n_poses, 2), dtype=numpy.int64)
    missing = numpy.zeros((n_poses, max_n_blocks), dtype=numpy.int64)
    roots_list = roots.tolist()
    n_blocks_list = n_blocks.tolist()

    for i in range(n_poses):
        found_cycle = False
        node_colors = [0] * max_n_blocks
        visit_queue = []
        for r in roots_list[i]:
            if r == -1:
                break
            visit_queue.append(r)
            node_colors[r] = 1
        conn_i = connections[i]
        visit_front = 0
        while visit_front < len(visit_queue) and not found_cycle:
            focused = visit_queue[visit_front]
            row = conn_i[focused]
            nbrs = numpy.flatnonzero(row)
            for j in nbrs.tolist():
                if row[j] > 1 or node_colors[j] == 1:
                    found_cycle = True
                    cycles_detected[i, 0] = 1
                    cycles_detected[i, 1] = j
                    break
                node_colors[j] = 1
                visit_queue.append(j)
            visit_front += 1
        nb = n_blocks_list[i]
        for j in range(nb):
            if node_colors[j] != 1:
                missing[i, j] = 1
    return cycles_detected, missing


def _ensure_jumps_numbered_and_distinct(
    edges: numpy.ndarray,
):
    n_poses = edges.shape[0]
    max_n_edges = edges.shape[1]
    jump_numbers = numpy.full((n_poses, max_n_edges), -1, dtype=numpy.int64)
    count_n_jumps = numpy.zeros((n_poses,), dtype=numpy.int64)
    found_bad_jump = False
    bad_jump_numbers = numpy.full((n_poses, max_n_edges), -1, dtype=numpy.int64)
    count_n_bad_jumps = numpy.zeros((n_poses,), dtype=numpy.int64)
    jump_edge = int(EdgeType.jump)
    edges_list = edges.tolist()
    for i in range(n_poses):
        seen = [-1] * max_n_edges
        n_jumps = 0
        n_bad = 0
        for j, (etype, _, _, jind) in enumerate(edges_list[i]):
            if etype == jump_edge:
                n_jumps += 1
                if jind < 0 or jind >= max_n_edges or seen[jind] != -1:
                    found_bad_jump = True
                    bad_jump_numbers[i, n_bad] = j
                    n_bad += 1
                    continue
                seen[jind] = j
                jump_numbers[i, jind] = j
        count_n_jumps[i] = n_jumps
        for j in range(n_jumps, max_n_edges):
            if seen[j] != -1:
                found_bad_jump = True
                bad_jump_numbers[i, n_bad] = seen[j]
                n_bad += 1
        count_n_bad_jumps[i] = n_bad
    return found_bad_jump, count_n_bad_jumps, bad_jump_numbers, count_n_jumps


def _pose_is_valid_forest_fast(
    nb: int,
    pose_edges: list,
    polymer_edge: int,
    jump_edge: int,
    chemical_edge: int,
    root_jump_edge: int,
) -> bool:
    """O(m log m) fast path proving a pose's m fold-forest edges form a spanning forest.

    Returns True only when every block in [0, nb) has in-degree exactly 1 and is
    reachable from a root_jump edge; returns False to fall back to node-level BFS
    for exact cycle/missing diagnostics.
    """
    intervals = []
    for etype, start, end, _ in pose_edges:
        if etype == -1:
            continue
        if etype == polymer_edge:
            if start < 0 or end < 0 or start == end:
                return False
            if start < end:
                intervals.append((start + 1, end, start))
            else:
                intervals.append((end, start - 1, start))
        elif etype == jump_edge or etype == chemical_edge:
            if start < 0 or end < 0:
                return False
            intervals.append((end, end, start))
        elif etype == root_jump_edge:
            if end < 0:
                return False
            intervals.append((end, end, -1))
        else:
            return False

    if nb == 0:
        return not intervals
    if not intervals:
        return False

    intervals.sort()
    if intervals[0][0] != 0 or intervals[-1][1] != nb - 1:
        return False
    m = len(intervals)
    for idx in range(1, m):
        if intervals[idx][0] != intervals[idx - 1][1] + 1:
            return False

    # Every block in [0, nb) now has in-degree exactly 1 across the m disjoint
    # intervals. The graph is a cycle-free spanning forest iff all m intervals
    # are reachable from root_jump intervals.
    los = [iv[0] for iv in intervals]
    children: list[list[int]] = [[] for _ in range(m)]
    queue = []
    for idx, (_, _, src) in enumerate(intervals):
        if src == -1:
            queue.append(idx)
        else:
            owner = bisect_right(los, src) - 1
            children[owner].append(idx)
    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        queue.extend(children[cur])
    return len(queue) == m


def _edge_bad_endpoints(
    etype: int,
    start: int,
    end: int,
    nb: int,
    polymer_edge: int,
    jump_edge: int,
    chemical_edge: int,
    root_jump_edge: int,
) -> tuple[bool, bool]:
    bad_start = start >= nb or (
        (etype == polymer_edge or etype == jump_edge or etype == chemical_edge)
        and start < 0
    )
    bad_end = (
        end >= nb
        or ((etype == polymer_edge or etype == jump_edge) and end < 0)
        or (etype == root_jump_edge and end < -1)
        or (etype == chemical_edge and (end < -1 or (end == -1 and nb != 1)))
    )
    return bad_start, bad_end


def _validate_fold_forest_jit(  # noqa: C901
    n_blocks: numpy.ndarray,
    edges: numpy.ndarray,
):
    n_poses = n_blocks.shape[0]
    max_n_blocks = int(n_blocks.max()) if n_poses > 0 else 0
    max_n_edges = edges.shape[1]
    edges_list = edges.tolist()
    n_blocks_list = n_blocks.tolist()

    polymer_edge = int(EdgeType.polymer)
    jump_edge = int(EdgeType.jump)
    chemical_edge = int(EdgeType.chemical)
    root_jump_edge = int(EdgeType.root_jump)

    bad_edges = None
    for i in range(n_poses):
        nb = n_blocks_list[i]
        count_bad = 0
        for j, (etype, start, end, _) in enumerate(edges_list[i]):
            bad_start, bad_end = _edge_bad_endpoints(
                etype,
                start,
                end,
                nb,
                polymer_edge,
                jump_edge,
                chemical_edge,
                root_jump_edge,
            )
            if bad_start or bad_end:
                if bad_edges is None:
                    bad_edges = numpy.full(
                        (n_poses, max_n_edges), -1, dtype=numpy.int64
                    )
                bad_edges[i, count_bad] = j
                count_bad += 1
    if bad_edges is not None:
        return False, bad_edges, None, None, None, None, None

    cycles_detected = None
    missing = None
    good = True

    for i in range(n_poses):
        nb = n_blocks_list[i]
        pose_edges = edges_list[i]
        if _pose_is_valid_forest_fast(
            nb, pose_edges, polymer_edge, jump_edge, chemical_edge, root_jump_edge
        ):
            continue

        if cycles_detected is None:
            cycles_detected = numpy.zeros((n_poses, 2), dtype=numpy.int64)
            missing = numpy.zeros((n_poses, max_n_blocks), dtype=numpy.int64)

        adj: list[list[int]] = [[] for _ in range(max_n_blocks)]
        pose_roots: list[int] = []
        for etype, start, end, _ in pose_edges:
            if etype == polymer_edge:
                if start < end:
                    for k in range(start, end):
                        adj[k].append(k + 1)
                elif start > end:
                    for k in range(start, end, -1):
                        adj[k].append(k - 1)
            elif etype == jump_edge or etype == chemical_edge:
                v = 0 if (etype == chemical_edge and end == -1 and nb == 1) else end
                adj[start].append(v)
            elif etype == root_jump_edge:
                pose_roots.append(end)

        found_cycle = False
        node_colors = [0] * max_n_blocks
        visit_queue = []
        for r in pose_roots:
            if r == -1:
                break
            visit_queue.append(r)
            node_colors[r] = 1
        visit_front = 0
        while visit_front < len(visit_queue) and not found_cycle:
            focused = visit_queue[visit_front]
            nbrs = adj[focused]
            n_nbrs = len(nbrs)
            if n_nbrs > 1:
                nbrs.sort()
            for idx, j in enumerate(nbrs):
                if (idx + 1 < n_nbrs and nbrs[idx + 1] == j) or node_colors[j] == 1:
                    found_cycle = True
                    cycles_detected[i, 0] = 1
                    cycles_detected[i, 1] = j
                    break
                node_colors[j] = 1
                visit_queue.append(j)
            visit_front += 1
        if found_cycle:
            good = False
        for j in range(nb):
            if node_colors[j] != 1:
                missing[i, j] = 1
                good = False

    found_bad_jump, count_n_bad_jumps, bad_jump_numbers, count_n_jumps = (
        _ensure_jumps_numbered_and_distinct(edges)
    )
    good = good and not found_bad_jump

    if not good and bad_edges is None:
        bad_edges = numpy.full((n_poses, max_n_edges), -1, dtype=numpy.int64)

    return (
        good,
        bad_edges,
        cycles_detected,
        missing,
        count_n_bad_jumps,
        bad_jump_numbers,
        count_n_jumps,
    )


def _append_bad_edge_errors(n_poses, max_n_edges, edges, bad_edges, n_blocks, errors):
    polymer_edge = int(EdgeType.polymer)
    jump_edge = int(EdgeType.jump)
    chemical_edge = int(EdgeType.chemical)
    root_jump_edge = int(EdgeType.root_jump)
    for i in range(n_poses):
        nb = int(n_blocks[i])
        for j in range(max_n_edges):
            if bad_edges[i, j] == -1:
                # bad edges are listed first, so
                # if we hit "-1", there are none remaining
                break
            edge_index = bad_edges[i, j]
            edge_type = int(edges[i, edge_index, 0])
            edge_start = int(edges[i, edge_index, 1])
            edge_end = int(edges[i, edge_index, 2])
            bad_start, bad_end = _edge_bad_endpoints(
                edge_type,
                edge_start,
                edge_end,
                nb,
                polymer_edge,
                jump_edge,
                chemical_edge,
                root_jump_edge,
            )
            if bad_start:
                errors.append(
                    " ".join(
                        [
                            f"FOLD FOREST ERROR: Bad edge {edge_index} in pose {i}",
                            f"gives start index {edge_start} out of range; (n_blocks[{i}] = {n_blocks[i]})",
                        ]
                    )
                )
            if bad_end:
                errors.append(
                    " ".join(
                        [
                            f"FOLD FOREST ERROR: Bad edge {edge_index} in pose {i}",
                            f"gives end index {edge_end} out of range; (n_blocks[{i}] = {n_blocks[i]})",
                        ]
                    )
                )


def _append_cycle_errors(n_poses, n_blocks, cycles_detected, missing, errors):
    for i in range(n_poses):
        if cycles_detected is None:
            break
        if cycles_detected[i, 0] != 0:
            errors.append(
                " ".join(
                    [
                        "FOLD FOREST ERROR: Cycle detected in pose",
                        str(i),
                        "at block",
                        str(cycles_detected[i, 1]),
                    ]
                )
            )
            continue
        for j in range(n_blocks[i]):
            if missing[i, j] == 1:
                errors.append(
                    " ".join(
                        [
                            "FOLD FOREST ERROR: Block",
                            str(j),
                            "unreachable in pose",
                            str(i),
                        ]
                    )
                )


def _append_bad_jumps_errors(
    n_poses, count_n_bad_jumps, bad_jump_numbers, count_n_jumps, edges, errors
):
    for i in range(n_poses):
        if count_n_bad_jumps is None:
            break
        if count_n_bad_jumps[i] > 0:
            for j in range(count_n_bad_jumps[i]):
                e = edges[i, bad_jump_numbers[i, j], :]
                is_repeat_index = False
                first_edge_w_index = -1
                for k in range(bad_jump_numbers[i, j]):
                    if edges[i, k, 0] == EdgeType.jump and edges[i, k, 3] == e[3]:
                        is_repeat_index = True
                        first_edge_w_index = k
                        break
                if is_repeat_index:
                    ek = edges[i, first_edge_w_index, :]
                    errors.append(
                        " ".join(
                            [
                                "FOLD FOREST ERROR: Jump",
                                f"[p={e[0]}, s={e[1]}, e={e[2]}, ind={e[3]}]",
                                "in pose",
                                str(i),
                                "has repeated jump index with edge",
                                str(first_edge_w_index),
                                f"[p={ek[0]}, s={ek[1]}, e={ek[2]}, ind={ek[3]}]",
                            ]
                        )
                    )
                else:
                    if e[3] < 0:
                        errors.append(
                            " ".join(
                                [
                                    "FOLD FOREST ERROR: Jump",
                                    f"[p={e[0]}, s={e[1]}, e={e[2]}, ind={e[3]}]",
                                    "in pose",
                                    str(i),
                                    "has negative jump index",
                                ]
                            )
                        )
                    else:
                        errors.append(
                            " ".join(
                                [
                                    "FOLD FOREST ERROR: Jump",
                                    f"[p={e[0]}, s={e[1]}, e={e[2]}, ind={e[3]}]",
                                    "in pose",
                                    str(i),
                                    "has a non-contiguous-starting-at-0 jump index",
                                    f"(n jumps total: {count_n_jumps[i]})",
                                ]
                            )
                        )


def _append_unrooted_start_errors(n_poses, edges, errors):
    """Every edge must depart from a block some other edge builds.

    The kinematics find an edge's parent by asking which edge ENDS at its start
    block, so an edge leaving the middle of a polymer edge has no parent and its
    subtree is silently dropped. A polymer edge must therefore be split at any
    block another edge departs from -- what reasonable_fold_forest does, and
    what a hand-built fold forest has to do too.
    """
    root_jump_edge = int(EdgeType.root_jump)
    edges_list = edges.tolist()
    for i in range(n_poses):
        pose_edges = edges_list[i]
        ends = {end for etype, _, end, _ in pose_edges if etype != -1}
        for j, (edge_type, start, _, _) in enumerate(pose_edges):
            if edge_type == -1 or edge_type == root_jump_edge:
                continue
            if start not in ends:
                errors.append(
                    " ".join(
                        [
                            f"FOLD FOREST ERROR: Edge {j} in pose {i} starts at",
                            f"block {start}, which no edge builds. Split the edge",
                            "that spans it so that it ends there.",
                        ]
                    )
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
    (
        good,
        bad_edges,
        cycles_detected,
        missing,
        count_n_bad_jumps,
        bad_jump_numbers,
        count_n_jumps,
    ) = _validate_fold_forest_jit(n_blocks, edges)

    n_poses = n_blocks.shape[0]

    if not good:
        max_n_edges = edges.shape[1]
        errors = []

        _append_bad_edge_errors(
            n_poses, max_n_edges, edges, bad_edges, n_blocks, errors
        )
        _append_cycle_errors(n_poses, n_blocks, cycles_detected, missing, errors)
        _append_bad_jumps_errors(
            n_poses, count_n_bad_jumps, bad_jump_numbers, count_n_jumps, edges, errors
        )

        raise ValueError("\n".join(errors))

    # reported last: an out-of-range index or a cycle is the more basic fault
    start_errors = []
    _append_unrooted_start_errors(n_poses, edges, start_errors)
    if start_errors:
        raise ValueError("\n".join(start_errors))


_validate_fold_forest = validate_fold_forest
