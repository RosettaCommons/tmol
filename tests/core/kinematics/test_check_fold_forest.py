import numpy
import pytest

from tmol_core.kinematics.check_fold_forest import (
    _mark_polymeric_bonds_in_foldforest_edges,
    _bfs_proper_forest,
    _validate_fold_forest,
)
from tmol_core.kinematics.fold_forest import EdgeType, _build_pose_fold_forest


def _edges(*trees):
    """Pad ordered (type, start, end, jump index) rows with -1."""
    edges = numpy.full((len(trees), max(map(len, trees)), 4), -1, dtype=numpy.int64)
    for i, tree in enumerate(trees):
        edges[i, : len(tree)] = tree
    return edges


def _root(block=0):
    return EdgeType.root_jump, -1, block, -1


def _polymer(start, end):
    return EdgeType.polymer, start, end, -1


def _jump(start, end, index=0):
    return EdgeType.jump, start, end, index


def _connections(*paths):
    """Reference directed bonds, listed as paths through individual residues."""
    bonds = numpy.zeros((3, 11, 11), dtype=numpy.int64)
    for pose, pose_paths in enumerate(([range(8)], paths, [range(5)])):
        for path in pose_paths:
            bonds[pose, path[:-1], path[1:]] = 1
    return bonds


@pytest.mark.parametrize(
    "trees, paths",
    [
        (
            [[_polymer(0, end), _root()] for end in (7, 10, 4)],
            [range(11)],
        ),
        (
            [
                [_root(), _polymer(0, 7)],
                [_root(5), _polymer(5, 0), _polymer(5, 10)],
                [_root(), _polymer(0, 4)],
            ],
            [range(5, -1, -1), range(5, 11)],
        ),
        (
            [
                [_root(), _polymer(0, 7)],
                [_root(), _polymer(0, 5), _polymer(8, 6), _polymer(8, 10)],
                [_root(), _polymer(0, 4)],
            ],
            [range(6), [8, 7, 6], [8, 9, 10]],
        ),
    ],
    ids=["linear", "middle-root", "cutpoint"],
)
def test_mark_polymeric_bonds_in_foldforest_edges(trees, paths):
    edges = _edges(*trees)
    bonds, counts, bad = _mark_polymeric_bonds_in_foldforest_edges(
        3, 11, numpy.array([8, 11, 5], dtype=numpy.int64), edges
    )
    numpy.testing.assert_equal(_connections(*paths), bonds)
    numpy.testing.assert_equal(numpy.zeros(3, dtype=numpy.int64), counts)
    numpy.testing.assert_equal(numpy.full(edges.shape[:2], -1, dtype=numpy.int64), bad)


@pytest.mark.parametrize("broken", [False, True], ids=["valid", "cycle-and-gap"])
def test_bfs_proper_forest(broken):
    roots = numpy.zeros((3, 1), dtype=numpy.int64)
    connections = _connections(range(6), [0, 8, 7, 6], [8, 9, 10])
    expected_cycles = numpy.zeros((3, 2), dtype=numpy.int64)
    expected_missing = numpy.zeros((3, 11), dtype=numpy.int64)
    if broken:
        connections[0, 1, 3] = 1
        connections[1, 7, 6] = 0
        expected_cycles[0] = (1, 3)
        expected_missing[0, 4:8] = 1
        expected_missing[1, 6] = 1

    cycles, missing = _bfs_proper_forest(
        roots, numpy.array([8, 11, 5], dtype=numpy.int64), connections
    )
    numpy.testing.assert_equal(expected_cycles, cycles)
    numpy.testing.assert_equal(expected_missing, missing)


def _assert_forest_error(sizes, edges, message):
    with pytest.raises(ValueError) as error:
        _validate_fold_forest(numpy.array(sizes, dtype=numpy.int64), edges)
    assert error.value.args[0] == message


def _three_trees(*, before=5, after=6, extra=()):
    return _edges(
        [_root(), _polymer(0, 7), *extra],
        [
            _root(),
            _polymer(0, before),
            _jump(0, 8),
            _polymer(8, after),
            _polymer(8, 10),
        ],
        [_root(), _polymer(0, 4)],
    )


def test_validate_fold_forest_1():
    _validate_fold_forest(numpy.array([8, 11, 5], dtype=numpy.int64), _three_trees())


def test_validate_fold_forest_2():
    _assert_forest_error(
        [8, 11, 5],
        _three_trees(after=7),
        "FOLD FOREST ERROR: Block 6 unreachable in pose 1",
    )


def test_validate_fold_forest_2b():
    # A jump from 5 to 3 skips block 4, while a polymer edge visits it.
    _assert_forest_error(
        [6, 6],
        _edges(
            [_root(2), _polymer(2, 0), _jump(2, 5), _polymer(5, 3)],
            [_root(5), _polymer(2, 0), _jump(5, 2), _jump(5, 3, 1)],
        ),
        "FOLD FOREST ERROR: Block 4 unreachable in pose 1",
    )


def test_validate_fold_forest_2c():
    common = [_root(4), _polymer(1, 0), _polymer(1, 2), _jump(4, 1), _polymer(4, 3)]
    _assert_forest_error(
        [4, 5, 6],
        _edges(
            [_root(2), _polymer(1, 0), _polymer(1, 2), _jump(1, 3)],
            [*common, _polymer(4, 5)],
            common,
        ),
        "FOLD FOREST ERROR: Bad edge 5 in pose 1 gives end index 5 out of range; (n_blocks[1] = 5)",
    )


def test_validate_fold_forest_3():
    _assert_forest_error(
        [8, 11, 5],
        _three_trees(after=5, extra=[_polymer(6, 3)]),
        "FOLD FOREST ERROR: Cycle detected in pose 0 at block 3\n"
        "FOLD FOREST ERROR: Cycle detected in pose 1 at block 5",
    )


def test_validate_fold_forest_4():
    _assert_forest_error(
        [6, 11, 5],
        _three_trees(before=6, after=7),
        "FOLD FOREST ERROR: Bad edge 1 in pose 0 gives end index 7 out of range; (n_blocks[0] = 6)",
    )


@pytest.mark.parametrize(
    "index, reason",
    [
        (0, "has repeated jump index with edge 3 [p=1, s=0, e=8, ind=0]"),
        (-1, "has negative jump index"),
        (2, "has a non-contiguous-starting-at-0 jump index (n jumps total: 2)"),
        (6, "has a non-contiguous-starting-at-0 jump index (n jumps total: 2)"),
    ],
    ids=["repeated", "negative", "jump-count", "edge-count"],
)
def test_invalid_jump_index(index, reason):
    _assert_forest_error(
        [6, 11, 5],
        _edges(
            [_root(), _polymer(0, 5)],
            [
                _root(),
                _polymer(0, 3),
                _polymer(6, 4),
                _jump(0, 8),
                _jump(0, 6, index),
                _polymer(8, 7),
                _polymer(8, 10),
            ],
            [_root(), _polymer(0, 4)],
        ),
        f"FOLD FOREST ERROR: Jump [p=1, s=0, e=6, ind={index}] in pose 1 {reason}",
    )


# Two synthetic block types for the connectivity-only tests below.
# Type 0 is a polymer residue: down in slot 0, up in slot 1, a non-kinematic
# disulfide in slot 2, and slot 3 free for a conjugation. Type 1 is a non-polymer residue
# (a sugar, a ligand) whose four connections are all conjugations.
_UP_C = numpy.array([1, -1], dtype=numpy.int64)
_DOWN_C = numpy.array([0, -1], dtype=numpy.int64)
_KINEMATIC_C = numpy.array([[1, 1, 0, 1], [1, 1, 1, 1]], dtype=bool)
_N_CONN = numpy.array([4, 4], dtype=numpy.int64)


def _linear_polymer_pose(segments, chain_ids, block_types=None, bonds=()):
    """Connectivity for one pose built from disjoint polymer segments.

    segments is a list of (first, last) inclusive residue ranges bonded
    up-to-down along the backbone; chain_ids gives each residue's biological
    chain. block_types names each residue's synthetic type, defaulting to the
    polymer type; bonds adds (res1, conn1, res2, conn2) connections on top.
    """
    n_res = len(chain_ids)
    bti = numpy.zeros(n_res, dtype=numpy.int64)
    if block_types is not None:
        bti = numpy.array(block_types, dtype=numpy.int64)
    irc = numpy.full((n_res, 4, 2), -1, dtype=numpy.int64)
    for first, last in segments:
        for r in range(first, last):
            irc[r, 1] = (r + 1, 0)
            irc[r + 1, 0] = (r, 1)
    for r1, c1, r2, c2 in bonds:
        irc[r1, c1] = (r2, c2)
        irc[r2, c2] = (r1, c1)
    return (
        bti,
        irc,
        _UP_C,
        _DOWN_C,
        _KINEMATIC_C,
        _N_CONN,
        numpy.array(chain_ids, dtype=numpy.int64),
    )


def test_fold_forest_numbers_only_true_jumps():
    """A chain-internal break alongside separate chains must number contiguously.

    Residues 0-5 are one biological chain broken between 2 and 3, so the second
    segment is reached by a true jump; residues 6-8 are a second chain and are
    root-jumped. The true jump is emitted after a root jump, which is what used
    to push its index past the number of jumps.
    """
    edges = _build_pose_fold_forest(
        *_linear_polymer_pose([(0, 2), (3, 5), (6, 8)], [0] * 6 + [1] * 3)
    )
    by_type = _typed_edges(edges)

    assert by_type[EdgeType.root_jump] == [(-1, 0, -1), (-1, 6, -1)]
    assert by_type[EdgeType.jump] == [(2, 3, 0)]
    assert by_type[EdgeType.polymer] == [(0, 2, -1), (3, 5, -1), (6, 8, -1)]

    _validate_fold_forest(
        numpy.array([9], dtype=numpy.int64),
        numpy.array([edges], dtype=numpy.int64),
    )


def _typed_edges(edges):
    by_type = {}
    for edge_type, start, end, extra in edges:
        by_type.setdefault(EdgeType(edge_type), []).append((start, end, extra))
    return by_type


def test_fold_forest_routes_through_a_conjugation():
    """A glycan tree is reached through its bonds, not by jumps.

    Residues 0-3 are a protein chain; residue 2 carries a sugar at 4, which
    branches to 5 and 6. Every sugar must be built by a chemical edge naming
    the connection on its parent, so that a torsion about a glycosidic bond
    moves everything beyond it.
    """
    edges = _build_pose_fold_forest(
        *_linear_polymer_pose(
            [(0, 3)],
            [0] * 7,
            block_types=[0] * 4 + [1] * 3,
            bonds=[(2, 3, 4, 0), (4, 1, 5, 0), (4, 2, 6, 0)],
        )
    )
    by_type = _typed_edges(edges)

    assert by_type[EdgeType.root_jump] == [(-1, 0, -1)]
    # The glycan's parent must be the endpoint of an edge that builds it.
    assert by_type[EdgeType.polymer] == [(0, 2, -1), (2, 3, -1)]
    assert by_type[EdgeType.chemical] == [(2, 4, 3), (4, 5, 1), (4, 6, 2)]
    assert EdgeType.jump not in by_type

    _validate_fold_forest(
        numpy.array([7], dtype=numpy.int64),
        numpy.array([edges], dtype=numpy.int64),
    )


def test_fold_forest_leaves_disulfides_alone():
    """A disulfide is not routed through; its two chains stay independent."""
    edges = _build_pose_fold_forest(
        *_linear_polymer_pose([(0, 2), (3, 5)], [0] * 3 + [1] * 3, bonds=[(0, 2, 5, 2)])
    )
    by_type = _typed_edges(edges)

    assert by_type[EdgeType.root_jump] == [(-1, 0, -1), (-1, 3, -1)]
    assert EdgeType.chemical not in by_type


def test_fold_forest_breaks_a_cycle_at_a_chemical_bond():
    """A conjugation that would close a cycle is the bond that gets dropped."""
    edges = _build_pose_fold_forest(
        *_linear_polymer_pose(
            [(0, 3)],
            [0] * 6,
            block_types=[0] * 4 + [1] * 2,
            bonds=[(0, 3, 4, 0), (4, 1, 5, 0), (5, 1, 3, 3)],
        )
    )
    by_type = _typed_edges(edges)

    # three bonds join the two ligands to the chain, but a tree can use only
    # two of them; the chain itself is never broken
    assert by_type[EdgeType.polymer] == [(0, 3, -1)]
    assert len(by_type[EdgeType.chemical]) == 2

    _validate_fold_forest(
        numpy.array([6], dtype=numpy.int64),
        numpy.array([edges], dtype=numpy.int64),
    )


def test_fold_forest_builds_outward_from_a_mid_chain_conjugation():
    """A bond landing mid-chain builds that chain in both directions."""
    edges = _build_pose_fold_forest(
        *_linear_polymer_pose([(0, 2), (3, 6)], [0] * 3 + [1] * 4, bonds=[(1, 3, 5, 3)])
    )
    by_type = _typed_edges(edges)

    assert by_type[EdgeType.chemical] == [(1, 5, 3)]
    assert by_type[EdgeType.polymer] == [
        (0, 1, -1),
        (1, 2, -1),
        (5, 3, -1),
        (5, 6, -1),
    ]
    assert EdgeType.jump not in by_type

    _validate_fold_forest(
        numpy.array([7], dtype=numpy.int64),
        numpy.array([edges], dtype=numpy.int64),
    )


@pytest.mark.parametrize(
    "n_blocks,edges,expected_error",
    [
        ([1], [[[EdgeType.root_jump, -1, -1, -1]]], "Block 0 unreachable in pose 0"),
        ([0], [[[EdgeType.root_jump, -1, -1, -1]]], None),
        (
            [1],
            [[[EdgeType.root_jump, -1, 0, -1], [EdgeType.chemical, 0, -1, -1]]],
            "Cycle detected in pose 0 at block 0",
        ),
        (
            [1],
            [[[EdgeType.root_jump, -1, 0, -1], [EdgeType.jump, 0, -2, 0]]],
            "end index -2 out of range",
        ),
    ],
)
def test_fold_forest_negative_sentinels_and_legacy_mst(n_blocks, edges, expected_error):
    """Negative edge sentinels never wrap via Python indexing; legacy sparse MSTs rebuild."""
    import scipy.sparse as sp

    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.chemical.restypes import ResidueTypeSet
    from tmol_core.kinematics.chemical import (
        _annotate_block_type_with_gen_scan_path_segs,
        _annotate_block_type_with_residue_kinforest_data,
    )
    from tmol_core.kinematics.pose import validate_pose_kinematics_inputs

    nb = numpy.array(n_blocks, dtype=numpy.int64)
    ed = numpy.array(edges, dtype=numpy.int64)
    if expected_error is None:
        _validate_fold_forest(nb, ed)
    else:
        with pytest.raises(ValueError, match=expected_error):
            _validate_fold_forest(nb, ed)

    if n_blocks == [1]:
        with pytest.raises(ValueError, match=expected_error):
            validate_pose_kinematics_inputs(
                numpy.array([[0]], dtype=numpy.int32),
                numpy.array([[0]], dtype=numpy.int32),
                numpy.full((1, 1, 1, 2), -1, dtype=numpy.int32),
                ed.astype(numpy.int32),
                numpy.array([4], dtype=numpy.int32),
                numpy.array([1], dtype=numpy.int32),
                numpy.array([[-1, -1]], dtype=numpy.int32),
                4,
            )

    if expected_error is None:
        rts = ResidueTypeSet.from_database(default_patched_chemical_database())
        bt = next(r for r in rts.residue_types if r.name == "ALA")
        _annotate_block_type_with_residue_kinforest_data(bt)
        bt._bond_graph_mst = sp.csr_matrix((bt.n_atoms, bt.n_atoms))
        _annotate_block_type_with_gen_scan_path_segs(bt)
        assert isinstance(bt._bond_graph_mst, tuple)
        assert hasattr(bt, "gen_seg_scan_path_segs")


def test_validate_fold_forest_bfs_fallback_still_checks_split_edges():
    """BFS fallback must still reject unrooted jump starts after finding no cycle."""
    n_blocks = numpy.array([4], dtype=numpy.int64)
    edges = numpy.array(
        [
            [
                [EdgeType.root_jump, -1, 0, -1],
                [EdgeType.polymer, 0, 2, -1],
                [EdgeType.jump, 1, 3, 0],
                [EdgeType.polymer, 0, 0, -1],
            ]
        ],
        dtype=numpy.int64,
    )
    with pytest.raises(ValueError, match="starts at block 1, which no edge builds"):
        _validate_fold_forest(n_blocks, edges)


def test_fold_forest_from_connectivity_empty_inputs():
    """Zero-block and all-padding empty-palette poses preserve exact empty shapes."""
    from tmol_core.kinematics.fold_forest import FoldForest

    empty_blocks = FoldForest.from_connectivity(
        numpy.zeros((1, 0), dtype=numpy.int32),
        numpy.full((1, 0, 1, 2), -1, dtype=numpy.int32),
        numpy.zeros((1, 0), dtype=numpy.int32),
        numpy.array([-1], dtype=numpy.int32),
        numpy.array([-1], dtype=numpy.int32),
        numpy.array([0], dtype=numpy.int32),
        numpy.zeros((1, 1), dtype=bool),
    )
    assert empty_blocks.max_n_edges == 0
    assert empty_blocks.edges.shape == (1, 0, 4)
    numpy.testing.assert_array_equal(empty_blocks.n_edges, [0])

    all_padding = FoldForest.from_connectivity(
        numpy.full((1, 3), -1, dtype=numpy.int32),
        numpy.full((1, 3, 1, 2), -1, dtype=numpy.int32),
        numpy.full((1, 3), -1, dtype=numpy.int32),
        numpy.zeros((0,), dtype=numpy.int32),
        numpy.zeros((0,), dtype=numpy.int32),
        numpy.zeros((0,), dtype=numpy.int32),
        numpy.zeros((0, 1), dtype=bool),
    )
    assert all_padding.max_n_edges == 0
    assert all_padding.edges.shape == (1, 0, 4)
    numpy.testing.assert_array_equal(all_padding.n_edges, [0])
