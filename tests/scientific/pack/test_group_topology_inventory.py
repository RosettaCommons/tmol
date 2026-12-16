"""Grouping must retain every covalent constraint, including non-tree edges."""

from types import SimpleNamespace

import numpy as np
import pytest

from tmol_core.pose.builder import _find_conjugated_groups


def _pose_graph(n_blocks, conjugations, other_bonds, polymers, backend):
    edges = [(a, b, True) for a, b in conjugations] + [
        (a, b, False) for a, b in other_bonds
    ]
    degree = [0] * n_blocks
    ports = []
    for a, b, conjugated in edges:
        ac = degree[a]
        degree[a] += 1
        bc = degree[b]
        degree[b] += 1
        ports.append((a, ac, b, bc, conjugated))
    n_conn = [n + int(b in polymers) for b, n in enumerate(degree)]
    width = max(n_conn)
    connections = np.full((2, n_blocks, width, 2), -1, dtype=np.int32)
    conjugated = np.zeros((n_blocks, width), dtype=bool)
    for a, ac, b, bc, is_conjugated in ports:
        connections[:, a, ac] = b, bc
        connections[:, b, bc] = a, ac
        conjugated[a, ac] = conjugated[b, bc] = is_conjugated
    pbt = SimpleNamespace(
        active_block_types=[
            SimpleNamespace(
                properties=SimpleNamespace(
                    polymer=SimpleNamespace(is_polymer=b in polymers)
                )
            )
            for b in range(n_blocks)
        ],
        conjugation_conn=backend.array(conjugated),
        n_conn=backend.array(n_conn),
        up_conn_inds=backend.array(
            [degree[b] if b in polymers else -1 for b in range(n_blocks)]
        ),
        down_conn_inds=backend.array([-1] * n_blocks),
    )
    pose = SimpleNamespace(
        packed_block_types=pbt,
        n_poses=2,
        max_n_blocks=n_blocks,
        block_type_ind=backend.array([list(range(n_blocks))] * 2),
        inter_residue_connections=backend.array(connections),
    )
    return pose, ports


@pytest.mark.parametrize(
    "n_blocks,conjugations,other,polymers",
    [
        (4, [(0, 1), (1, 2), (1, 3)], [], {0}),
        (3, [(0, 1), (1, 2), (2, 0)], [], {0}),
        (2, [(0, 1), (0, 1)], [], {0}),
        (3, [(0, 1), (1, 2)], [(0, 2)], {0, 2}),
        (5, [(0, 1), (1, 2)], [(2, 3), (0, 4)], {0, 2}),
        (3, [(0, 1), (1, 2)], [], {0, 2}),
        (1, [(0, 0)], [], {0}),
    ],
)
def test_group_records_all_internal_and_external_bonds(
    n_blocks, conjugations, other, polymers, backend
):
    pose, ports = _pose_graph(n_blocks, conjugations, other, polymers, backend)
    groups = _find_conjugated_groups(pose)
    assert len(groups) == 2
    for pose_index, group in enumerate(groups):
        assert group.pose == pose_index
        internal, external = set(), set()
        for a, ac, b, bc, _ in ports:
            if a in group.blocks and b in group.blocks:
                internal.add(tuple(sorted(((a, ac), (b, bc)))))
            elif a in group.blocks:
                external.add((a, ac, b, bc))
            elif b in group.blocks:
                external.add((b, bc, a, ac))
        actual = {
            tuple(sorted(((group.blocks[a], ac), (group.blocks[b], bc))))
            for a, ac, b, bc in group.links
        }
        assert actual == internal
        assert len(group.links) == len(internal)
        assert {
            (group.blocks[a], ac, b, bc) for a, ac, b, bc in group.external_links
        } == external
