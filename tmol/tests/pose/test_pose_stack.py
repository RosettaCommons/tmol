import pytest
import torch
from tmol import extended_pose_stack_from_sequences, pose_stack_from_file


def test_pose_indices_work_in_training_after_inference(torch_device):
    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()

    def select(coords):
        return (
            coords[pose.real_atoms].sum()
            + coords[0, pose.block_coord_offset64].sum()
            + coords[pose.pose_ind_for_rot, pose.rot_coord_offset].sum()
        )

    with torch.inference_mode():
        expected = select(pose.coords)
    coords = pose.coords.detach().requires_grad_()
    value = select(coords)
    torch.testing.assert_close(value, expected)
    value.backward()
    assert torch.all(coords.grad[pose.real_atoms] >= 1)


def test_clone_sharing_topology_aliases_only_immutable_tensors(
    default_database, ubq_pdb, torch_device
):
    """Coordinates are independently owned; bond topology is shared."""
    pose_stack = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=0,
        residue_end=20,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    shared = pose_stack.clone_sharing_topology()

    # The connection tensors alias rather than duplicate.
    assert shared.inter_block_bondsep is pose_stack.inter_block_bondsep
    for name in (
        "inter_residue_connections",
        "inter_residue_connections64",
    ):
        assert (
            getattr(shared, name).data_ptr() == getattr(pose_stack, name).data_ptr()
        ), name

    # Per-pose state is owned, so writing the copy cannot disturb the original.
    for name in (
        "coords",
        "block_coord_offset",
        "block_coord_offset64",
        "block_type_ind",
        "block_type_ind64",
        "chain_id",
        "chain_id64",
    ):
        assert (
            getattr(shared, name).data_ptr() != getattr(pose_stack, name).data_ptr()
        ), name

    torch.testing.assert_close(shared.coords, pose_stack.coords)
    original_coords = pose_stack.coords.detach().clone()
    shared.coords[:] += 1.0
    torch.testing.assert_close(pose_stack.coords, original_coords)

    # A full clone still deep-copies everything, including the topology.
    deep = pose_stack.clone()
    for name in ("near_blocks", "bondsep"):
        copied = getattr(deep.inter_block_bondsep, name)
        original = getattr(pose_stack.inter_block_bondsep, name)
        assert copied.data_ptr() != original.data_ptr(), name
        torch.testing.assert_close(copied, original)


def test_padding_block_type_and_residue_label_queries(torch_device):
    from tmol import (
        PoseStackBuilder,
        block_for_residue_label,
        blocks_for_residue_labels,
    )

    p1 = extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    p2 = extended_pose_stack_from_sequences(["AG"], device=torch_device)
    pm = PoseStackBuilder.from_poses([p1, p2], device=torch_device)

    with pytest.raises(ValueError, match="padding"):
        pm.block_type(1, 2)

    pad_chain = str(pm.pdb_info.chain_labels[1, 2])
    pad_res_num = int(pm.pdb_info.residue_labels[1, 2])
    pad_res_id = f"{pad_res_num}{pm.pdb_info.residue_insertion_codes[1, 2]}"
    with pytest.raises(ValueError, match="no block found"):
        block_for_residue_label(pm, 1, pad_chain, pad_res_id)

    res_nums = torch.tensor([pad_res_num], dtype=torch.int64, device=torch_device)
    found = blocks_for_residue_labels(pm, 1, pad_chain, res_nums)
    assert int(found[0].item()) == -1

    valid_chain = str(pm.pdb_info.chain_labels[1, 1])
    valid_res = int(pm.pdb_info.residue_labels[1, 1])
    assert block_for_residue_label(pm, 1, valid_chain, str(valid_res)) == 1
    found_valid = blocks_for_residue_labels(
        pm, 1, valid_chain, torch.tensor([valid_res], device=torch_device)
    )
    assert int(found_valid[0].item()) == 1

    # Large int64 author labels must not narrow to int32 and collide with 1.
    import numpy as np

    big_pose = extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    big_pose.pdb_info.residue_labels = big_pose.pdb_info.residue_labels.astype(np.int64)
    big_pose.pdb_info.residue_labels[0, 0] = 4294967297
    res_i32 = blocks_for_residue_labels(
        big_pose, 0, "A", torch.tensor([1], dtype=torch.int32, device=torch_device)
    )
    assert res_i32.tolist() == [-1]
    res_i64 = blocks_for_residue_labels(
        big_pose,
        0,
        "A",
        torch.tensor([1, 4294967297], dtype=torch.int64, device=torch_device),
    )
    assert res_i64.tolist() == [-1, 0]
    res_f32 = blocks_for_residue_labels(
        big_pose, 0, "A", torch.tensor([1.0], dtype=torch.float32, device=torch_device)
    )
    assert res_f32.tolist() == [-1]
    res_bool = blocks_for_residue_labels(
        big_pose, 0, "A", torch.tensor([True], dtype=torch.bool, device=torch_device)
    )
    assert res_bool.tolist() == [-1]
    # Against host label 1, float32([1.0]) and bool([True]) match block 0.
    big_pose.pdb_info.residue_labels[0, 0] = 1
    assert blocks_for_residue_labels(
        big_pose,
        0,
        "A",
        torch.tensor([1.0], dtype=torch.float32, device=torch_device),
    ).tolist() == [0]
    assert blocks_for_residue_labels(
        big_pose,
        0,
        "A",
        torch.tensor([True], dtype=torch.bool, device=torch_device),
    ).tolist() == [0]

    # Authoritative block_type_ind validity: valid ("", "0") found; padded ("B", "7") rejected.
    pm.pdb_info.chain_labels[1, 0] = ""
    pm.pdb_info.residue_labels[1, 0] = 0
    pm.pdb_info.chain_labels[1, 2] = "B"
    pm.pdb_info.residue_labels[1, 2] = 7
    assert block_for_residue_label(pm, 1, "", "0") == 0
    with pytest.raises(ValueError, match="no block found"):
        block_for_residue_label(pm, 1, "B", "7")

    # Subnormal floats must not match integer label 0; +0.0 and -0.0 match 0.
    sub_f32 = float(np.nextafter(np.float32(0), np.float32(1)))
    sub_f64 = float(np.nextafter(np.float64(0), np.float64(1)))
    assert blocks_for_residue_labels(
        pm,
        1,
        "",
        torch.tensor(
            [sub_f32, -sub_f32, 0.0, -0.0], dtype=torch.float32, device=torch_device
        ),
    ).tolist() == [-1, -1, 0, 0]
    assert blocks_for_residue_labels(
        pm,
        1,
        "",
        torch.tensor(
            [sub_f64, -sub_f64, 0.0, -0.0], dtype=torch.float64, device=torch_device
        ),
    ).tolist() == [-1, -1, 0, 0]


def test_pdb_info_select_poses_from_promotes_string_width():
    import numpy as np
    from tmol import PDBInfo

    info1 = PDBInfo(
        residue_labels=np.array([[1, 2], [1, 2]], dtype=np.int32),
        residue_insertion_codes=np.array([["", ""], ["", ""]], dtype="<U1"),
        chain_labels=np.array([["A", "A"], ["A", "A"]], dtype="<U1"),
        atom_occupancy=np.ones((2, 4), dtype=np.float32),
        atom_b_factor=np.ones((2, 4), dtype=np.float32),
    )
    info2 = PDBInfo(
        residue_labels=np.array([[1, 2], [1, 2]], dtype=np.int32),
        residue_insertion_codes=np.array([["", ""], ["AB", ""]], dtype="<U2"),
        chain_labels=np.array([["AA", "AA"], ["BB", "BB"]], dtype="<U2"),
        atom_occupancy=np.ones((2, 4), dtype=np.float32),
        atom_b_factor=np.ones((2, 4), dtype=np.float32),
    )
    merged = info1.select_poses_from(info2, [False, True])
    assert merged.chain_labels[0, 0] == "A"
    assert merged.chain_labels[1, 0] == "BB"
    assert merged.residue_insertion_codes[1, 0] == "AB"

    # Mixed int64/uint64 integer labels must not promote to float64 and lose precision.
    big = 9007199254740993
    int_info = PDBInfo(
        residue_labels=np.array([[big, 2], [1, 2]], dtype=np.int64),
        residue_insertion_codes=np.array([["", ""], ["", ""]], dtype="<U1"),
        chain_labels=np.array([["A", "A"], ["A", "A"]], dtype="<U1"),
        atom_occupancy=np.ones((2, 4), dtype=np.float32),
        atom_b_factor=np.ones((2, 4), dtype=np.float32),
    )
    uint_info = PDBInfo(
        residue_labels=np.array([[1, 2], [big, 4]], dtype=np.uint64),
        residue_insertion_codes=np.array([["", ""], ["", ""]], dtype="<U1"),
        chain_labels=np.array([["A", "A"], ["A", "A"]], dtype="<U1"),
        atom_occupancy=np.ones((2, 4), dtype=np.float32),
        atom_b_factor=np.ones((2, 4), dtype=np.float32),
    )
    merged_int = int_info.select_poses_from(uint_info, [False, True])
    assert merged_int.residue_labels.dtype == np.int64
    assert int(merged_int.residue_labels[0, 0]) == big
    assert int(merged_int.residue_labels[1, 0]) == big

    # Out-of-range integer values must raise OverflowError instead of wrapping.
    overflow_info = PDBInfo(
        residue_labels=np.array([[1, 2], [9223372036854775809, 4]], dtype=np.uint64),
        residue_insertion_codes=np.array([["", ""], ["", ""]], dtype="<U1"),
        chain_labels=np.array([["A", "A"], ["A", "A"]], dtype="<U1"),
        atom_occupancy=np.ones((2, 4), dtype=np.float32),
        atom_b_factor=np.ones((2, 4), dtype=np.float32),
    )
    with pytest.raises(OverflowError, match="residue_labels"):
        int_info.select_poses_from(overflow_info, [False, True])
