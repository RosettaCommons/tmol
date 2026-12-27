"""Check strict torsion ancestry independently of parent storage order."""

import numpy as np
import pytest

from tmol_core.kinematics.torsion_updates import _subtree_query


@pytest.mark.parametrize("cycle", [False, True])
def test_strict_ancestry_with_permuted_nodes(cycle):
    rng = np.random.default_rng(839)
    parent = np.arange(80, dtype=np.int32) // 2
    if cycle:
        parent[2] = 4
    perm = np.r_[0, rng.permutation(79) + 1]
    below = _subtree_query(perm[parent[np.argsort(perm)]])
    for node in range(len(parent)):
        seen = set()
        p = parent[node]
        while p and p not in seen:
            seen.add(p)
            p = parent[p]
        seen.discard(node)
        assert {i for i in range(len(parent)) if below(perm[node], perm[i])} == seen
