"""Regression tests for mutation bounds validation and padded-slot PackerTask masks."""

from types import SimpleNamespace

import numpy as np
import pytest

from tmol_core.pack.mutation import (
    configure_mutation_task,
    mutate_residue,
    mutate_to_sequence,
)


class _DummyTask:
    def __init__(self, orig_block_type: np.ndarray):
        self.per_block_orig_block_type = orig_block_type
        self.disabled_masks: list[np.ndarray] = []
        self.restricted: list[tuple[set[str], np.ndarray]] = []

    def disable_packing_by_block_mask(self, mask: np.ndarray) -> None:
        self.disabled_masks.append(mask)

    def restrict_absent_name3s(self, name3s: set[str], mask: np.ndarray) -> None:
        self.restricted.append((name3s, mask))


@pytest.mark.parametrize(
    ("pose_index", "targets", "match"),
    [
        (-1, {0: "ALA"}, "pose_index -1 is out of bounds"),
        (2, {0: "ALA"}, "pose_index 2 is out of bounds"),
        (True, {0: "ALA"}, "pose_index must be an integer"),
        (0, {-1: "ALA"}, "block -1 is out of bounds"),
        (0, {3: "ALA"}, "block 3 is out of bounds"),
        (0, {False: "ALA"}, "block must be an integer"),
        (1, {2: "ALA"}, "padded block and cannot be mutated"),
    ],
)
def test_configure_mutation_task_rejects_invalid_and_padded_targets(
    pose_index, targets, match
):
    orig_bt = np.array([[0, 1, 2], [0, 1, -1]], dtype=np.int32)
    task = _DummyTask(orig_bt)
    with pytest.raises(ValueError, match=match):
        configure_mutation_task(task, orig_bt.shape, pose_index, targets, lambda m: m)


def test_configure_mutation_task_accepts_valid_target():
    orig_bt = np.array([[0, 1, 2], [0, 1, -1]], dtype=np.int32)
    task = _DummyTask(orig_bt)
    configure_mutation_task(task, orig_bt.shape, 1, {1: "LEU"}, lambda m: m)
    expected_disable = np.array([[True, True, True], [True, False, True]])
    expected_restrict = np.array([[False, False, False], [False, True, False]])
    np.testing.assert_array_equal(task.disabled_masks, [expected_disable])
    assert len(task.restricted) == 1
    assert task.restricted[0][0] == {"LEU"}
    np.testing.assert_array_equal(task.restricted[0][1], expected_restrict)


def test_padded_pose_stack_task_and_mutation_guards(tmp_path):
    torch = pytest.importorskip("torch")
    from tmol import PoseStackBuilder, beta2016_score_function, pose_stack_from_file
    from tmol_core.pack.task import PackerPalette, PackerTask

    device = torch.device("cpu")
    with open("tmol/tests/data/pdb/1ubq.pdb") as fh:
        ubq_lines = fh.readlines()
    pdb1 = tmp_path / "p1.pdb"
    pdb2 = tmp_path / "p2.pdb"
    pdb1.write_text("".join(ubq_lines[:60]))
    pdb2.write_text("".join(ubq_lines[:150]))
    p1 = pose_stack_from_file(str(pdb1), device=device, optimize_hydrogens=False)
    p2 = pose_stack_from_file(str(pdb2), device=device, optimize_hydrogens=False)
    padded = PoseStackBuilder.from_poses([p1, p2], device=device)
    assert int(padded.block_type_ind[0, -1]) == -1

    task = PackerTask(padded, PackerPalette())
    padded_mask = padded.block_type_ind < 0
    assert not bool(task.per_block_is_block_type_allowed[padded_mask].any())

    # Restricting absent name3s on all blocks must not crash or activate padded slots.
    all_mask = torch.ones_like(padded_mask)
    task.restrict_absent_name3s({"ALA"}, all_mask)
    assert not bool(task.per_block_is_block_type_allowed[padded_mask].any())

    # Masking only padded slots with an absent name3 must not treat padded slots
    # as emptied real blocks (which previously indexed active_block_types[-1]).
    task.restrict_absent_name3s({"ZZZ"}, padded_mask)
    assert not bool(task.per_block_is_block_type_allowed[padded_mask].any())
    real_mask = ~padded_mask
    assert bool(task.per_block_is_block_type_allowed[real_mask].any(dim=-1).all())

    sfxn = beta2016_score_function(device=device)
    padded_block = int(padded.block_type_ind.shape[1] - 1)
    with pytest.raises(ValueError, match="block -1 is out of bounds"):
        mutate_residue(padded, 0, -1, "ALA", sfxn)
    with pytest.raises(ValueError, match="pose_index -1 is out of bounds"):
        mutate_residue(padded, -1, 0, "ALA", sfxn)
    with pytest.raises(ValueError, match="padded block and cannot be mutated"):
        mutate_residue(padded, 0, padded_block, "ALA", sfxn)
    with pytest.raises(ValueError, match="pose_index -1 is out of bounds"):
        mutate_to_sequence(padded, -1, "A", sfxn)
    # Also verify SimpleNamespace without orig_bt still validates bounds cleanly.
    configure_mutation_task(
        SimpleNamespace(
            disable_packing_by_block_mask=lambda m: None,
            restrict_absent_name3s=lambda n, m: None,
        ),
        (2, 3),
        0,
        {0: "ALA"},
        lambda m: m,
    )
