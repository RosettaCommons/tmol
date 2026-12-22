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
