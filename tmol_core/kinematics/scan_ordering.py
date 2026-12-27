"""Shared atom-tree scan planning and validated native scan metadata."""

from dataclasses import dataclass
import numpy

from . import _native_int32, _validate_parent_tree


def _build_csr_children(parents):
    """Build CSR child spans ``(starts, ends, child_list)`` in ascending child order.

    Uses flat Python lists (zero per-node container objects) so large forests do
    not trigger CPython cyclic GC sweeps.
    """
    nelts = int(parents.shape[0])
    idx = numpy.arange(nelts, dtype=numpy.int32)
    non_root = parents != idx
    counts = numpy.bincount(parents[non_root], minlength=nelts).astype(numpy.int32)
    ends = numpy.cumsum(counts, dtype=numpy.int32)
    starts = ends - counts
    total = int(ends[-1]) if nelts else 0

    parents_list = parents.tolist()
    starts_list = starts.tolist()
    ends_list = ends.tolist()
    cursor = ends_list.copy()
    child_list = [-1] * total
    for i in range(nelts - 1, 0, -1):
        p = parents_list[i]
        if p == i:
            continue
        pos = cursor[p] - 1
        cursor[p] = pos
        child_list[pos] = i
    return parents_list, starts, ends, starts_list, ends_list, child_list


def _get_children(parents):
    nelts = int(parents.shape[0])
    idx = numpy.arange(nelts, dtype=numpy.int32)
    assert bool(
        numpy.all(parents <= idx)
    ), "Invalid kinematic tree ordering, parent index >= child index."

    parents_list, starts, ends, _, _, flat_children = _build_csr_children(parents)
    child_list_span = numpy.empty((nelts, 2), dtype=numpy.int32)
    child_list_span[:, 0] = starts
    child_list_span[:, 1] = ends

    n_desc = [1] * nelts
    for i in range(nelts - 1, 0, -1):
        p = parents_list[i]
        if p != i:
            n_desc[p] += n_desc[i]

    child_list = numpy.full(nelts, -1, dtype=numpy.int32)
    if flat_children:
        child_list[: len(flat_children)] = flat_children
    return (
        numpy.asarray(n_desc, dtype=numpy.int32),
        child_list_span,
        child_list,
    )


def _get_scans(parents, roots):
    """Partition an ordered parent tree into generational linear subpaths."""
    nelts = int(parents.shape[0])
    idx = numpy.arange(nelts, dtype=numpy.int32)
    assert bool(
        numpy.all(parents <= idx)
    ), "Invalid kinematic tree ordering, parent index >= child index."

    non_root = parents != idx
    counts = numpy.bincount(parents[non_root], minlength=nelts).astype(numpy.int32)
    ends = numpy.cumsum(counts, dtype=numpy.int32)
    starts = ends - counts
    total = int(ends[-1]) if nelts else 0

    parents_list = parents.tolist()
    starts_list = starts.tolist()
    ends_list = ends.tolist()
    cursor = ends_list.copy()
    child_list = [0] * total

    # Single reverse pass populates ascending CSR children, subtree sizes, and
    # each node's heaviest child (lowest index wins ties since i decreases).
    n_desc = [1] * nelts
    best_desc = [0] * nelts
    heavy_child = [-1] * nelts
    for i in range(nelts - 1, 0, -1):
        p = parents_list[i]
        if p == i:
            continue
        pos = cursor[p] - 1
        cursor[p] = pos
        child_list[pos] = i
        di = n_desc[i]
        n_desc[p] += di
        if di >= best_desc[p]:
            best_desc[p] = di
            heavy_child[p] = i

    nodes: list[int] = []
    scan_starts: list[int] = []
    gen_starts: list[tuple[int, int]] = []

    marked = bytearray(nelts)
    remaining = nelts
    active_front = roots.tolist()
    for r in active_front:
        if 0 <= r < nelts and not marked[r]:
            marked[r] = 1
            remaining -= 1

    while remaining > 0:
        gen_node_start = len(nodes)
        gen_scan_start = len(scan_starts)
        gen_starts.append((gen_node_start, gen_scan_start))
        next_front: list[int] = []
        for curr_root in active_front:
            s0 = starts_list[curr_root]
            s1 = ends_list[curr_root]
            for pos in range(s0, s1):
                child = child_list[pos]
                if marked[child]:
                    continue
                scan_starts.append(len(nodes) - gen_node_start)
                nodes.append(curr_root)
                u = child
                while u >= 0:
                    if not marked[u]:
                        marked[u] = 1
                        remaining -= 1
                    nodes.append(u)
                    if ends_list[u] - starts_list[u] > 1:
                        next_front.append(u)
                    u = heavy_child[u]
        if gen_scan_start == len(scan_starts):
            raise ValueError(
                "Invalid kinematic tree: nodes unreachable from the roots."
            )
        active_front = next_front

    gen_starts.append((len(nodes), len(scan_starts)))
    return (
        numpy.asarray(nodes, dtype=numpy.int32),
        numpy.asarray(scan_starts, dtype=numpy.int32),
        numpy.asarray(gen_starts, dtype=numpy.int32),
    )


@dataclass(frozen=True)
class ScanPlan:
    nodes: numpy.ndarray
    scans: numpy.ndarray
    gens: numpy.ndarray


@dataclass(frozen=True)
class ScanOrdering:
    forward: ScanPlan
    backward: ScanPlan


def _reverse_plan(nodes, scans, gens):
    """Reverse generations and paths using the established derivative ordering."""
    nodes_r = numpy.ascontiguousarray(nodes[::-1])
    gens_r = numpy.zeros_like(gens)
    n_nodes = nodes.shape[0]
    n_scans = scans.shape[0]
    gens_r[1:, 0] = n_nodes - gens[:-1, 0][::-1]
    gens_r[1:, 1] = n_scans - gens[:-1, 1][::-1]
    scans_r = numpy.zeros_like(scans)
    gr = gens_r.tolist()
    for i in range(len(gr) - 1):
        start, stop = gr[i][1], gr[i + 1][1]
        if start == stop:
            continue
        count = gr[i + 1][0] - gr[i][0]
        offsets = count - scans[(n_scans - stop) : (n_scans - start)][::-1]
        scans_r[start] = 0
        scans_r[start + 1 : stop] = offsets[:-1]
    return nodes_r, scans_r, gens_r


def _snapshot_plan(nodes, scans, gens):
    return ScanPlan(
        _native_int32(nodes, "nodes"),
        _native_int32(scans, "scans"),
        _native_int32(gens, "gens", ndim=2),
    )


def _freeze_owned_plan(arrays):
    for value in arrays:
        value.flags.writeable = False
    return ScanPlan(*arrays)


def _scan_ordering_for_ordered_parent(parent):
    """Internal owned arrays for adapters with a validated ordered forest."""
    if len(parent) <= 1:
        arrays = (
            numpy.empty(0, numpy.int32),
            numpy.empty(0, numpy.int32),
            numpy.zeros((1, 2), numpy.int32),
        )
    else:
        arrays = _get_scans(parent, numpy.array([0], dtype=numpy.int32))
    return ScanOrdering(ScanPlan(*arrays), ScanPlan(*_reverse_plan(*arrays)))


def validate_scan_plan(parent, nodes, scans, gens, *, reverse=False):
    """Snapshot a native plan after checking shape, topology and dependencies.

    Generations delimit node and scan ranges; scan offsets are relative to
    their generation's node range. Every tree edge must appear exactly once.
    Paths in one generation may share an already-built starting node, but
    may not depend on writes from another path in that same generation.
    Reverse plans follow the identical invariant after reversing their paths
    and generations. Empty forests and root-only forests need no scan edges.
    """
    parent = _native_int32(parent, "parent")
    _validate_parent_tree(parent)
    plan = _snapshot_plan(nodes, scans, gens)
    nodes, scans, gens = plan.nodes, plan.scans, plan.gens
    if gens.shape[1] != 2 or not len(gens):
        raise ValueError("gens must contain start/end rows of two offsets")
    if numpy.any(gens[0] != 0) or numpy.any(gens[-1] != [len(nodes), len(scans)]):
        raise ValueError("gens endpoints must span all nodes and scans")
    if numpy.any(gens < 0) or numpy.any(gens > [len(nodes), len(scans)]):
        raise ValueError("gens offsets must stay within node and scan ranges")
    if numpy.any(numpy.diff(gens, axis=0) < 0):
        raise ValueError("gens offsets must be monotonic")
    if numpy.any(nodes < 0) or numpy.any(nodes >= len(parent)):
        raise ValueError("scan node index is outside the forest")
    for (nb, sb), (ne, se) in zip(gens[:-1].tolist(), gens[1:].tolist()):
        starts = scans[sb:se]
        if nb == ne and sb == se:
            continue
        if not len(starts) or starts[0] != 0:
            raise ValueError(
                "each nonempty generation must begin with scan offset zero"
            )
        if numpy.any(numpy.diff(starts) <= 0) or numpy.any(starts >= ne - nb):
            raise ValueError("scan offsets must define nonempty disjoint paths")
    if reverse:
        nodes, scans, gens = _reverse_plan(nodes, scans, gens)
    _validate_scan_edges(parent, nodes, scans, gens)
    return plan


def _validate_scan_edges(parent, nodes, scans, gens):
    """Validate a generation together, before exposing its writes to the next."""
    visited = numpy.zeros(len(parent), dtype=bool)
    visited_count = int(bool(len(parent)))
    if len(parent):
        visited[0] = True
    for (nb, sb), (ne, se) in zip(gens[:-1].tolist(), gens[1:].tolist()):
        if nb == ne:
            continue
        paths, starts = nodes[nb:ne], scans[sb:se]
        if numpy.any(~visited[paths[starts]]):
            raise ValueError("scan path depends on an unfinished generation")
        if len(starts) == 1:
            targets, predecessors = paths[1:], paths[:-1]
        else:
            is_target = numpy.ones(len(paths), dtype=bool)
            is_target[starts] = False
            targets = paths[is_target]
            predecessors = paths[:-1][is_target[1:]]
        if numpy.any(parent[targets] != predecessors):
            raise ValueError("scan path does not follow the forest parent edges")
        visited[targets] = True
        visited_count += len(targets)
        if numpy.count_nonzero(visited) != visited_count:
            raise ValueError("a forest edge is visited more than once")
    if visited_count != len(parent):
        raise ValueError("scan plan does not cover every forest edge")


def prepare_scan_ordering(parent):
    """Create native forward/reverse plans with the shared tree planner.

    Already topologically ordered forests preserve their existing exact scan
    order. Other valid storage orders use a stable breadth-first remapping
    around that same planner; returned node indices address the original
    forest. All arrays are owned, read-only int32 NumPy snapshots.
    """
    parent = _native_int32(parent, "parent")
    is_ordered = _validate_parent_tree(parent)
    n = len(parent)
    order = None
    ordered_parent = parent
    if not is_ordered:
        _, _, _, starts_list, ends_list, child_list = _build_csr_children(parent)
        queue = [0]
        for node in queue:
            s0 = starts_list[node]
            s1 = ends_list[node]
            if s0 < s1:
                queue.extend(child_list[s0:s1])
        order = numpy.asarray(queue, dtype=numpy.int32)
        inverse = numpy.empty(n, dtype=numpy.int32)
        inverse[order] = numpy.arange(n, dtype=numpy.int32)
        ordered_parent = inverse[parent[order]]
    plans = _scan_ordering_for_ordered_parent(ordered_parent)

    def freeze(plan):
        nodes = plan.nodes if order is None else order[plan.nodes]
        return _freeze_owned_plan((nodes, plan.scans, plan.gens))

    return ScanOrdering(freeze(plans.forward), freeze(plans.backward))


def scan_ordering_from_forward(parent, nodes, scans, gens):
    """Validate an existing forward schedule and derive its reverse schedule.

    The original path and generation order is preserved. This accepts plans
    assembled from residue-local conformer forests without rebuilding a tree
    traversal with a different ordering.
    """
    forward = validate_scan_plan(parent, nodes, scans, gens)
    backward = _freeze_owned_plan(
        _reverse_plan(forward.nodes, forward.scans, forward.gens)
    )
    return ScanOrdering(forward, backward)


def repeat_local_kinforest(rot_kf, count):
    """Repeat a local tree; copies share only the global root."""
    n_atoms = len(rot_kf.id)
    local = numpy.stack(
        [
            rot_kf.id,
            rot_kf.doftype,
            rot_kf.parent + 1,
            rot_kf.frame_x + 1,
            rot_kf.frame_y + 1,
            rot_kf.frame_z + 1,
        ],
        axis=1,
    )
    repeated = numpy.broadcast_to(local, (count, n_atoms, 6)).copy()
    offsets = numpy.arange(count, dtype=numpy.int32)[:, None] * n_atoms
    repeated[:, :, 0] += offsets
    repeated[:, :, 2:] += numpy.where(local[None, :, 2:] > 0, offsets[:, :, None], 0)
    root = numpy.array([[-1, 0, 0, 0, 0, 0]], dtype=numpy.int32)
    return numpy.asarray(
        numpy.concatenate([root, repeated.reshape(-1, 6)]), dtype=numpy.int32
    )


def repeat_local_scan_plan(rot_kf, count):
    """Repeat the generation-major forward scan plan for independent trees."""
    n_atoms = len(rot_kf.id)
    offsets = numpy.arange(count, dtype=numpy.int32)[:, None] * n_atoms
    copy_idx = numpy.arange(count, dtype=numpy.int32)[:, None]
    node_parts, scan_parts = [], []
    for (n0, s0), (n1, s1) in zip(rot_kf.gens[:-1].tolist(), rot_kf.gens[1:].tolist()):
        nodes = rot_kf.nodes[n0:n1]
        node_parts.append((nodes + numpy.where(nodes > 0, offsets, 0)).ravel())
        scan_parts.append((rot_kf.scans[s0:s1] + copy_idx * (n1 - n0)).ravel())
    return (
        numpy.asarray(numpy.concatenate(node_parts), dtype=numpy.int32),
        numpy.asarray(numpy.concatenate(scan_parts), dtype=numpy.int32),
        numpy.asarray(rot_kf.gens * count, dtype=numpy.int32),
    )
