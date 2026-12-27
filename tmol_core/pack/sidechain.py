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
    # Mark on pop so overlapping roots, including a self-parent, expand once.
    queue = list(map(int, sc_roots))
    for node in queue:
        if not visited[node]:
            visited[node] = 1
            queue.extend(children[node])
    return numpy.array(visited, dtype=numpy.int32)


def sidechain_region(restype, sc_roots):
    # first descend through the sidechain
    id = restype.rotamer_kinforest.id
    parents = restype.rotamer_kinforest.parent.copy()
    parents[parents < 0] = 0
    parents[id] = id[parents]
    return parents, sidechain_atoms_from_parents(parents, sc_roots)
