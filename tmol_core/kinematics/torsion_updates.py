"""Named torsion ownership and updates shared by the coordinate backends."""

from collections.abc import Iterable
from functools import partial

import numpy as np
from numpy.typing import ArrayLike

from tmol_core.chemical.atom_resolution import resolve_atom_id
from tmol_core.kinematics import NodeType
from tmol_core.kinematics.fold_forest import FoldForest
from tmol_core.kinematics.scan_ordering import _build_csr_children
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.pose.query import (
    _IndexSelection,
    _measure_torsions,
    _torsion_requests,
    residue_label,
)
from tmol_core.runtime import backend_for_pose, to_numpy


def _is_strict_descendant(parents, node, ancestor):
    if node <= 0 or node == ancestor:
        return False
    cur = int(parents[node])
    limit = len(parents)
    steps = 0
    while cur > 0 and steps < limit:
        if cur == ancestor:
            return True
        nxt = int(parents[cur])
        if nxt == cur:
            break
        cur = nxt
        steps += 1
    return False


def _is_tree_edge(parents, u, v):
    return int(parents[u]) == v or int(parents[v]) == u


def _subtree_query(parents):
    """Index strict ancestry for repeated queries on this host snapshot only."""
    walk = partial(_is_strict_descendant, parents)
    # A few parent hops cost less than indexing a small residue/ligand tree.
    # Non-NumPy structural views retain their scalar indexing semantics.
    if (
        not isinstance(parents, np.ndarray)
        or parents.ndim != 1
        or parents.dtype.kind != "i"
        or len(parents) < 64
        or parents[0] != 0
        or np.any((parents < 0) | (parents >= len(parents)))
    ):
        return walk
    starts, ends, children = _build_csr_children(parents)
    entry = [0] * len(parents)
    size = [1] * len(parents)
    order = []
    pending = [0]
    while pending:
        node = pending.pop()
        entry[node] = len(order)
        order.append(node)
        pending.extend(children[starts[node] : ends[node]])
    if len(order) != len(parents):
        return walk  # Preserve scalar handling of malformed or cyclic live metadata.
    # A depth-first traversal puts a subtree in [entry, entry + size).
    parent_ids = parents.tolist()
    for node in reversed(order[1:]):
        size[parent_ids[node]] += size[node]

    def below(node, ancestor):
        try:
            return (
                ancestor > 0
                and node > 0
                and entry[ancestor] < entry[node] < entry[ancestor] + size[ancestor]
            )
        except IndexError:
            # Preserve scalar indexing errors on malformed atom maps.
            return walk(node, ancestor)

    return below


def controlling_node_and_atoms(
    block_type_ind,
    torsion_uaids,
    offsets,
    connections,
    downstream_atoms,
    max_n_pose_atoms,
    kfo_for_atom,
    parents,
    doftypes,
    pose,
    block,
    torsion,
):
    """Return (controlling_node, (a, b, c, d)) with slope +1, or (-1, None)."""
    atom_metadata = (
        block_type_ind,
        offsets,
        connections,
        downstream_atoms,
        max_n_pose_atoms,
    )
    return _resolve_torsion(
        torsion_uaids,
        atom_metadata,
        kfo_for_atom,
        parents,
        doftypes,
        pose,
        block,
        torsion,
    )


def _resolve_torsion(
    uaids,
    atom_metadata,
    kfo_for_atom,
    parents,
    doftypes,
    pose,
    block,
    torsion,
    *,
    below=None,
):
    block_types, offsets, connections, downstream, max_atoms = atom_metadata
    block_type = int(block_types[pose, block])
    if block_type < 0:
        return -1, None

    nodes = []
    for k in range(4):
        atom = resolve_atom_id(
            pose,
            block,
            uaids[block_type, torsion, k],
            block_types,
            offsets,
            connections,
            downstream,
            max_atoms,
        )
        if atom == -1:
            return -1, None
        node = int(kfo_for_atom[atom])
        if node <= 0:
            return -1, None
        nodes.append(node)

    a, b, c, d = nodes
    if int(parents[c]) == b and int(doftypes[c]) == NodeType.bond:
        child, moving, fixed = c, d, a
    elif int(parents[b]) == c and int(doftypes[b]) == NodeType.bond:
        child, moving, fixed = b, a, d
    else:
        return -1, None
    if below is None:
        controls = _is_strict_descendant(
            parents, moving, child
        ) and not _is_strict_descendant(parents, fixed, child)
    else:
        controls = below(moving, child) and not below(fixed, child)
    return (child, (a, b, c, d)) if controls else (-1, None)


def controlling_node(
    block_type_ind,
    torsion_uaids,
    offsets,
    connections,
    downstream_atoms,
    max_n_pose_atoms,
    kfo_for_atom,
    parents,
    doftypes,
    pose,
    block,
    torsion,
):
    """Forest node whose bond phi_c controls a named torsion with slope +1, or -1.

    A torsion (a, b, c, d) is controlled by the child endpoint of the KinForest
    bond edge {b, c} if and only if rotating that node's phi_c moves exactly the
    outer atom on the child's side of the bond, yielding slope +1 with respect
    to the measured dihedral. Arrays may be structural views; executors own
    their placement and any device-to-host transfer.
    """
    node, _ = controlling_node_and_atoms(
        block_type_ind,
        torsion_uaids,
        offsets,
        connections,
        downstream_atoms,
        max_n_pose_atoms,
        kfo_for_atom,
        parents,
        doftypes,
        pose,
        block,
        torsion,
    )
    return node


def plan_torsion_updates(requests, resolve_node_and_atoms, parents, doftypes):
    """Validate controlling nodes and partition coupled cross-cut torsions into layers."""
    nodes = []
    atoms_list = []
    seen = {}
    for req in requests:
        pose, block, tor_ind, name = req
        node, atoms = resolve_node_and_atoms(pose, block, tor_ind)
        require_bonded_node(node, doftypes, req)
        if node in seen:
            prev_pose, prev_block, _, prev_name = seen[node]
            raise ValueError(
                f"duplicate torsion assignment: {name!r} on block {block} of pose "
                f"{pose} shares the same kinematic bond as {prev_name!r} on block "
                f"{prev_block} of pose {prev_pose}"
            )
        seen[node] = req
        nodes.append(node)
        atoms_list.append(atoms)

    n = len(requests)
    if n == 0:
        return [], []

    # A torsion whose 4 atoms form a connected 3-edge path in the KinForest is
    # invariant under every other controlling node's phi_c rotation. Only
    # torsions with a non-tree outer bond (cross-cut or ring-spanning) can
    # depend on another requested torsion.
    cross_cut = [
        i
        for i, (a, b, c, d) in enumerate(atoms_list)
        if not (_is_tree_edge(parents, a, b) and _is_tree_edge(parents, c, d))
    ]
    if not cross_cut or n == 1:
        return nodes, [list(range(n))]

    deps = [[] for _ in range(n)]
    in_degree = [0] * n
    below = (
        _subtree_query(parents) if n > 2 else partial(_is_strict_descendant, parents)
    )
    for i in cross_cut:
        atoms = atoms_list[i]
        for j, node in enumerate(nodes):
            if j == i or not any(below(a, node) for a in atoms):
                continue
            # A rotation changes the dihedral only if some atom also lies
            # outside both the moving subtree and the central axis.
            parent = int(parents[node])
            if any(a != node and a != parent and not below(a, node) for a in atoms):
                deps[j].append(i)
                in_degree[i] += 1

    layers = []
    ready = [i for i in range(n) if in_degree[i] == 0]
    scheduled = 0
    while ready:
        layers.append(ready)
        scheduled += len(ready)
        next_ready = []
        for u in ready:
            for v in deps[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    next_ready.append(v)
        ready = next_ready

    if scheduled != n:
        raise ValueError(
            "coupled torsions form a cyclic dependency and cannot be set simultaneously"
        )
    return nodes, layers


def layer_torsion_deltas(pose_stack, requests, targets, layer):
    """Re-measure current dihedrals for a dependent layer and return deltas."""
    layer_requests = [requests[i] for i in layer]
    current = _measure_torsions(pose_stack, layer_requests, degrees=False)
    return [float(targets[i] - cur) for i, cur in zip(layer, current)]


def is_bonded_node(node, node_types):
    return node != -1 and int(node_types[node]) == NodeType.bond


def require_bonded_node(node, node_types, request):
    if not is_bonded_node(node, node_types):
        pose, block, _, name = request
        raise ValueError(
            f"torsion {name!r} on block {block} of pose {pose} is not a bonded "
            "degree of freedom under this fold forest"
        )


def torsion_targets(requests, values, degrees=True):
    """Broadcast a scalar target and convert the requested angles to radians."""
    targets = np.atleast_1d(to_numpy(values, dtype=np.float64))
    if len(targets) == 1 and len(requests) > 1:
        targets = np.repeat(targets, len(requests))
    if len(targets) != len(requests):
        raise ValueError("values must be a scalar or match the number of torsions")
    if degrees:
        targets = np.radians(targets)
    return targets


def torsion_deltas(requests, targets, current):
    """Reject undefined torsions before converting targets to angle updates."""
    if np.isnan(current).any():
        bad = requests[int(np.argmax(np.isnan(current)))]
        raise ValueError(
            f"torsion {bad[3]!r} on block {bad[1]} of pose {bad[0]} is undefined; "
            "it reaches a residue that is not present"
        )
    return targets - current


def collect_torsion_labels(pose_stack, pose, resolve_node, doftype):
    """Collect residue labels and bonded kinforest nodes for one pose."""
    labels, nodes = [], []
    pdb = getattr(pose_stack, "pdb_info", None)
    bti_row = None
    active = None
    if pdb is not None:
        bti_row = to_numpy(pose_stack.block_type_ind[pose])
        active = pose_stack.packed_block_types.active_block_types
    block_label_cache: dict[int, str] = {}
    for _, block, torsion, name in _torsion_requests(pose_stack, pose, None, None):
        node = resolve_node(pose, block, torsion)
        if is_bonded_node(node, doftype):
            res_lbl = block_label_cache.get(block)
            if res_lbl is None:
                if bti_row is not None:
                    res_lbl = (
                        f"{pdb.chain_labels[pose, block]} "
                        f"{int(pdb.residue_labels[pose, block])} "
                        f"{active[int(bti_row[block])].name3}"
                    )
                else:
                    res_lbl = residue_label(pose_stack, pose, block)
                block_label_cache[block] = res_lbl
            labels.append(f"{res_lbl} {name}")
            nodes.append(node)
    return labels, nodes


def set_named_torsions(
    pose_stack: PoseStack,
    poses: _IndexSelection,
    blocks: _IndexSelection,
    names: str | Iterable[str] | None,
    values: ArrayLike,
    fold_forest: FoldForest | None = None,
    *,
    degrees: bool = True,
) -> PoseStack:
    """Return a new pose stack with the requested torsions set.

    The fold forest determines which side of each bond moves. Supply angles
    in degrees by default, or pass ``degrees=False`` for radians. Assign each
    torsion at most once per pose and block.
    """
    requests = _torsion_requests(pose_stack, poses, blocks, names)
    # Match negative indices to their positive aliases after bounds checking.
    keys = {
        (int(p) % pose_stack.n_poses, int(b) % pose_stack.max_n_blocks, t)
        for p, b, t, _ in requests
    }
    if len(keys) != len(requests):
        raise ValueError("duplicate torsion assignment for the same pose and block")
    targets = torsion_targets(requests, values, degrees)
    current = _measure_torsions(pose_stack, requests, degrees=False)
    deltas = torsion_deltas(requests, targets, current)
    return backend_for_pose(pose_stack).apply_torsion_deltas(
        pose_stack, requests, deltas, fold_forest=fold_forest, targets=targets
    )
