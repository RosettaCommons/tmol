"""Sampler-owned sidechain regions in residue-local kinematic trees."""

import numpy


def sidechain_atoms_from_parents(parents, sc_roots):
    n_atoms = parents.shape[0]
    if len(sc_roots) == 0:
        return numpy.zeros(n_atoms, dtype=numpy.int32)

    parents_list = parents.tolist()
    children = [[] for _ in range(n_atoms)]
    for i, parent in enumerate(parents_list):
        children[parent].append(i)

    visited = [0] * n_atoms
    queue = []
    # Mark atoms when enqueued: overlapping roots must not enqueue a subtree
    # twice or overflow the one-entry-per-atom queue.
    for root in sc_roots:
        r = int(root)
        if not visited[r]:
            visited[r] = 1
            queue.append(r)
    head = 0
    while head < len(queue):
        node = queue[head]
        head += 1
        for child in children[node]:
            if not visited[child]:
                visited[child] = 1
                queue.append(child)
    return numpy.array(visited, dtype=numpy.int32)


def sidechain_region(restype, sc_roots):
    # first descend through the sidechain
    id = restype.rotamer_kinforest.id
    parents = restype.rotamer_kinforest.parent.copy()
    parents[parents < 0] = 0
    parents[id] = id[parents]
    return parents, sidechain_atoms_from_parents(
        parents, numpy.array(sc_roots, dtype=numpy.int32)
    )
