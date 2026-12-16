"""Directed fold forest edges for six-residue and jagged ubiquitin batches."""

import pytest


def _polymer(start, end):
    from tmol_core.kinematics.fold_forest import EdgeType

    return EdgeType.polymer, start, end, -1


def _jump(start, end, number=0):
    from tmol_core.kinematics.fold_forest import EdgeType

    return EdgeType.jump, start, end, number


def _root(block):
    from tmol_core.kinematics.fold_forest import EdgeType

    return EdgeType.root_jump, -1, block, -1


def _edges(*rows):
    """Pad shorter edge lists while retaining the caller's traversal order."""
    import numpy as np

    edges = np.full((len(rows), max(map(len, rows)), 4), -1, np.int32)
    for i, row in enumerate(rows):
        edges[i, : len(row)] = row
    return edges


def _h(start, end):
    return [
        _polymer(1, 0),
        _polymer(1, 2),
        _jump(start, end),
        _polymer(4, 3),
        _polymer(4, 5),
        _root(start),
    ]


@pytest.fixture
def ff_2ubq_6res_H():
    return _edges(_h(1, 4), _h(4, 1))


@pytest.fixture
def ff_3_jagged_ubq_465res_H():
    return _edges(
        [_polymer(1, 0), _polymer(1, 2), _jump(1, 3), _root(1)],
        _h(4, 1),
        [_polymer(1, 0), _polymer(1, 2), _jump(4, 1), _polymer(4, 3), _root(4)],
    )


@pytest.fixture
def ff_3_jagged_ubq_465res_star():
    return _edges(*([_root(i) for i in range(n)] for n in (4, 6, 5)))


@pytest.fixture
def ff_2ubq_6res_U():
    return _edges(
        [_polymer(2, 0), _jump(2, 5), _polymer(5, 3), _root(2)],
        [_polymer(2, 0), _jump(5, 2), _polymer(5, 3), _root(5)],
    )


@pytest.fixture
def ff_2ubq_6res_K():
    return _edges(
        [
            _polymer(1, 0),
            _polymer(1, 2),
            _jump(1, 3),
            _jump(1, 4, 1),
            _polymer(4, 5),
            _root(1),
        ],
        [
            _polymer(4, 3),
            _polymer(4, 5),
            _jump(4, 2),
            _jump(4, 1, 1),
            _polymer(1, 0),
            _root(4),
        ],
    )
