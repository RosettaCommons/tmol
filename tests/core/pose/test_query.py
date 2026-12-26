"""Regression tests for pose PDB label and range queries."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tmol_core.io.pdb_info import PDBInfo
from tmol_core.pose.query import (
    _block_for_residue_label,
    _selection_range,
    atom_for_residue_label,
    block_for_residue_label,
    constraint_atoms_for_labels,
    select_blocks_from_pose_stack,
)


def _dummy_pose_stack(labels, ins_codes=None, chains=None):
    labels_arr = np.asarray([labels], dtype=np.int32)
    n = labels_arr.shape[1]
    ins_arr = np.asarray(
        [ins_codes if ins_codes is not None else [""] * n], dtype=object
    )
    chains_arr = np.asarray([chains if chains is not None else ["A"] * n], dtype=object)
    pdb_info = PDBInfo(
        residue_labels=labels_arr,
        residue_insertion_codes=ins_arr,
        chain_labels=chains_arr,
        atom_occupancy=np.ones((1, n), dtype=np.float32),
        atom_b_factor=np.zeros((1, n), dtype=np.float32),
    )
    return SimpleNamespace(pdb_info=pdb_info)


@pytest.mark.parametrize(
    ("residue_id", "expected"),
    [
        ("-5", 0),
        ("-5A", 1),
        ("-4", 2),
        ("-3", 3),
        ("0", 4),
        ("1", 5),
    ],
)
def test_negative_residue_id_resolution(residue_id, expected):
    pose = _dummy_pose_stack([-5, -5, -4, -3, 0, 1], ["", "A", "", "", "", ""])
    bti_row = np.arange(6, dtype=np.int32)
    assert (
        _block_for_residue_label(pose, 0, "A", residue_id, bti_row=bti_row) == expected
    )


@pytest.mark.parametrize("bad_id", ["-", "--5", "2-3", "-5-", "A", "", "5-"])
def test_malformed_residue_id_rejected(bad_id):
    pose = _dummy_pose_stack([-5, -4, 0, 1])
    bti_row = np.arange(4, dtype=np.int32)
    with pytest.raises(ValueError, match="invalid residue id"):
        _block_for_residue_label(pose, 0, "A", bad_id, bti_row=bti_row)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("-5", [True, False, False, False, False, False]),
        ("-5A", [False, True, False, False, False, False]),
        ("-5--5A", [True, True, False, False, False, False]),
        ("-5--3", [True, True, True, True, False, False]),
        ("-4-0", [False, False, True, True, True, False]),
        ("~-5--4", [False, False, False, True, True, True]),
    ],
)
def test_negative_residue_selection_ranges(spec, expected):
    numbers = np.array([[-5, -5, -4, -3, 0, 1]], dtype=np.int32)
    codes = np.array([["", "A", "", "", "", ""]], dtype=object)
    mask = _selection_range(spec, numbers, codes)
    np.testing.assert_array_equal(mask, np.array([expected], dtype=bool))


@pytest.mark.parametrize("bad_range", ["-", "--5", "-5-", "1-2-3", "A-B"])
def test_malformed_residue_selection_ranges_rejected(bad_range):
    numbers = np.array([[-5, -4, 0, 1]], dtype=np.int32)
    codes = np.array([["", "", "", ""]], dtype=object)
    with pytest.raises(ValueError, match="invalid residues field"):
        _selection_range(bad_range, numbers, codes)


def test_negative_residue_ids_end_to_end():
    torch = pytest.importorskip("torch")
    import attr
    import tmol

    ps = tmol.extended_pose_stack_from_sequences(["ACDE"], device=torch.device("cpu"))
    labels = ps.pdb_info.residue_labels.copy()
    labels[0, :4] = [-5, -4, -3, 0]
    ps_neg = attr.evolve(ps, pdb_info=attr.evolve(ps.pdb_info, residue_labels=labels))

    assert block_for_residue_label(ps_neg, 0, "A", "-5") == 0
    assert block_for_residue_label(ps_neg, 0, "A", "-4") == 1
    assert block_for_residue_label(ps_neg, 0, "A", "-3") == 2
    assert block_for_residue_label(ps_neg, 0, "A", "0") == 3

    ca = atom_for_residue_label(ps_neg, 0, "A", "-5", "CA")
    assert ca.tolist()[:2] == [0, 0]
    pair = constraint_atoms_for_labels(
        ps_neg, [(0, "A", "-5", "CA"), (0, "A", "-3", "CA")]
    )
    assert pair[:, 1].tolist() == [0, 2]

    mask_single = select_blocks_from_pose_stack(ps_neg, "[0,A,-5]")
    assert mask_single.tolist() == [[True, False, False, False]]
    mask_neg_range = select_blocks_from_pose_stack(ps_neg, "[0,A,-5--3]")
    assert mask_neg_range.tolist() == [[True, True, True, False]]
    mask_cross_zero = select_blocks_from_pose_stack(ps_neg, "[0,A,-4-0]")
    assert mask_cross_zero.tolist() == [[False, True, True, True]]
