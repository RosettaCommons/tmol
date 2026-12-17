"""Cross-check native and shared resolution of local and neighboring atoms."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tmol.tests.score.common._uaid_util import resolve_uaids
from tmol_core.pack.conjugated import resolve_group_atom
from tmol_core.chemical.atom_resolution import resolve_atom_id, resolve_selected_uaids


@pytest.mark.parametrize(
    "blocks, uaids, expected",
    [
        ([0], [[0, 0, 0]], [0]),
        ([1, 2, 3, 4], [[i, 0, 0] for i in range(3, 7)], [23, 44, 65, 86]),
        ([1, 2, 3, 4], [[-1, 1, 0]] * 4, [40, 60, 80, 100]),
        (
            [1, 2, 3, 4],
            [[-1, 0, 0], [-1, 0, 1], [-1, 1, 0], [-1, 1, 1]],
            [2, 21, 80, 101],
        ),
        ([0, 5], [[-1, 0, 0], [-1, 1, 0]], [-1, -1]),
        ([1, 2], [[-1, -1, -1]] * 2, [-1, -1]),
    ],
    ids=[
        "smoke",
        "intra_res",
        "inter_res",
        "inter_res2",
        "unresolved_connection",
        "unspecified",
    ],
)
def test_resolve_uaids(blocks, uaids, expected):
    # Six 20-atom residues with two connection slots and opposite backbone order.
    types = np.zeros((1, 6), dtype=np.int32)
    offsets = np.arange(0, 120, 20, dtype=np.int32)[None, :]
    connections = np.full((1, 6, 2, 2), -1, dtype=np.int32)
    for i in range(5):
        connections[0, i, 1] = (i + 1, 0)
        connections[0, i + 1, 0] = (i, 1)
    downstream = np.zeros((1, 2, 20), dtype=np.int32)
    downstream[0, :, :3] = [[0, 1, 2], [2, 1, 0]]

    blocks = np.array(blocks, dtype=np.int32)
    poses = np.zeros_like(blocks)
    uaids = np.array(uaids, dtype=np.int32)
    native = resolve_uaids(
        *map(
            torch.from_numpy,
            (uaids, blocks, poses, offsets, types, connections, downstream),
        )
    )
    torch.testing.assert_close(
        native, torch.tensor(expected, dtype=torch.int32, device="cpu")
    )
    topology = types, offsets, connections, downstream
    _, atoms, valid = resolve_selected_uaids(uaids, poses, blocks, *topology)
    np.testing.assert_array_equal(np.where(valid, atoms, -1), expected)
    scalar = [
        resolve_atom_id(0, block, uaid, *topology, 120)
        for block, uaid in zip(blocks, uaids, strict=True)
    ]
    np.testing.assert_array_equal(scalar, expected)

    residues = [SimpleNamespace(atom_downstream_of_conn=downstream[0])] * 6
    partners = {
        (i, slot): tuple(pair)
        for i, row in enumerate(connections[0])
        for slot, pair in enumerate(row)
        if pair[0] >= 0
    }
    grouped = [
        resolve_group_atom(uaid, block, residues, offsets[0], partners)
        for block, uaid in zip(blocks, uaids, strict=True)
    ]
    np.testing.assert_array_equal(grouped, expected)
