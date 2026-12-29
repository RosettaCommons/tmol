"""Fragment grouping and index remapping use only host block metadata."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.data import data_path
from tmol_core.io.split_block_mapping import SplitBlockEntry, SplitBlockMapping
from tmol_core.ligand import load_params_file
from tmol_core.ligand._fragmentation import (
    _bond_type_name,
    _fragment_atom_tree,
    _validate_bonded_cut_layout,
    _validate_scoring_cut_layout,
)
from tmol_core.ligand.fragment_reconstruction import (
    _unsplit_group_entries,
    _unsplit_old_to_new,
    _unsplit_per_pose_blocks,
)


def _entry(pose, block, group, original):
    return SplitBlockEntry(
        pose_ind=pose,
        block_ind=block,
        group_ind=group,
        orig_block_type_ind=original,
        split_to_orig_atom_inds=np.empty(0, dtype=np.int32),
        orig_residue_label=100 + block,
        orig_chain_label="A",
        orig_ins_code="",
    )


def _reconstruct(rows, entries=()):
    pose = SimpleNamespace(block_type_ind64=np.asarray(rows, dtype=np.int64))
    _, split, lookup = _unsplit_group_entries(SplitBlockMapping(entries=entries))
    blocks = _unsplit_per_pose_blocks(pose, split, lookup)
    return blocks, _unsplit_old_to_new(blocks, pose, split, lookup)


def _fragments(n_poses=1):
    return tuple(_entry(p, b, 0, 99) for p in range(n_poses) for b in (1, 2))


def test_unsplit_group_entries_basic_grouping():
    e0, e1 = _entry(0, 2, 0, 10), _entry(0, 4, 0, 10)
    groups, split, lookup = _unsplit_group_entries(SplitBlockMapping(entries=(e0, e1)))
    assert set(groups) == {(0, 0)} and len(groups[(0, 0)]) == 2
    assert split[0] == {2, 4} and lookup[(0, 2)] is e0 and lookup[(0, 4)] is e1


def test_unsplit_group_entries_groups_sorted_by_block_ind():
    sorted_groups, _, _ = _unsplit_group_entries(
        SplitBlockMapping(entries=(_entry(0, 7, 0, 10), _entry(0, 3, 0, 10)))
    )
    assert [e.block_ind for e in sorted_groups[(0, 0)]] == [3, 7]


def test_unsplit_group_entries_multiple_groups_and_poses():
    entries = (
        _entry(0, 2, 0, 20),
        _entry(0, 4, 0, 20),
        _entry(0, 7, 1, 30),
        _entry(1, 2, 0, 20),
        _entry(1, 4, 0, 20),
    )
    groups, split, lookup = _unsplit_group_entries(SplitBlockMapping(entries=entries))
    assert {k: len(v) for k, v in groups.items()} == {(0, 0): 2, (0, 1): 1, (1, 0): 2}
    assert (
        split[0] == {2, 4, 7} and split[1] == {2, 4} and lookup[(0, 7)].group_ind == 1
    )


_RECONSTRUCT_CASES = [
    pytest.param(
        [[5, 3, 8]],
        (),
        [[(5, "orig", 0), (3, "orig", 1), (8, "orig", 2)]],
        [{0: 0, 1: 1, 2: 2}],
        id="non_split",
    ),
    pytest.param(
        [[5, -1, 8]],
        (),
        [[(5, "orig", 0), (8, "orig", 2)]],
        [{0: 0, 2: 1}],
        id="padding",
    ),
    pytest.param(
        [[5, 7, 8, 6]],
        _fragments(1),
        [[(5, "orig", 0), (99, "group", (0, 0)), (6, "orig", 3)]],
        [{0: 0, 1: 1, 2: -1, 3: 2}],
        id="single_pose_fragment",
    ),
    pytest.param(
        [[5, 7, 8, 6]] * 2,
        _fragments(2),
        [[(5, "orig", 0), (99, "group", (p, 0)), (6, "orig", 3)] for p in range(2)],
        [{0: 0, 1: 1, 2: -1, 3: 2}] * 2,
        id="two_poses",
    ),
]


@pytest.mark.parametrize(
    "rows, entries, expected_blocks, expected_map", _RECONSTRUCT_CASES
)
def test_unsplit_per_pose_blocks(rows, entries, expected_blocks, expected_map):
    blocks, _ = _reconstruct(rows, entries)
    assert blocks == expected_blocks


@pytest.mark.parametrize(
    "rows, entries, expected_blocks, expected_map", _RECONSTRUCT_CASES
)
def test_unsplit_old_to_new(rows, entries, expected_blocks, expected_map):
    _, mapping = _reconstruct(rows, entries)
    assert mapping == expected_map


def test_fragment_validation_rejects_unsupported_layouts():
    with pytest.raises(ValueError, match="one connected component"):
        _fragment_atom_tree(("A", "B"), (), {"A": np.zeros(3), "B": np.ones(3)})

    preparation = load_params_file(
        data_path("protein_ligand_test", "ace.xtal-lig.mmff94.tmol")
    )[0]
    with pytest.raises(ValueError, match="hbond/lk_ball acceptor geometry"):
        _validate_scoring_cut_layout(preparation.residue_type, (("O1", "C1"),))

    adjacency = {"A": ("B",), "B": ("A", "C"), "C": ("B", "D"), "D": ("C",)}
    with pytest.raises(ValueError, match="torsions spanning three blocks"):
        _validate_bonded_cut_layout("LG1", adjacency, (("A", "B"), ("C", "D")))


@pytest.mark.parametrize("order", [0, 5, "SINGEL"])
def test_fragment_bonds_do_not_invent_single_orders(order):
    with pytest.raises(ValueError, match="Unsupported declared bond order"):
        _bond_type_name(("A", "B", order))
