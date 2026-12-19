"""Torch optimizer network layout and coordinate storage."""

import torch

from tmol import FoldForest, beta2016_score_function
from tmol.optimization._sfxn_modules import CartesianSfxnNetwork
from tmol.optimization import KinForestSfxnNetwork
from tmol.kinematics import PoseStackKinematicsModule


def test_cart_network_segment_ids(
    distinct_pose_stacks, stack_of_distinct_poses, torch_device
):
    """Each pose's coordinate DOFs must be labelled with that pose."""
    sfxn = beta2016_score_function(device=torch_device)
    network = CartesianSfxnNetwork(sfxn, stack_of_distinct_poses)

    segment_ids = network.segment_ids
    assert segment_ids.shape == (network.masked_coords.numel(),)
    counts = torch.bincount(segment_ids)
    assert len(counts) == len(distinct_pose_stacks)
    solo_counts = torch.tensor(
        [
            CartesianSfxnNetwork(sfxn, pose).masked_coords.numel()
            for pose in distinct_pose_stacks
        ],
        device=counts.device,
    )
    # Padding in a heterogeneous stack must not create optimizer variables.
    assert torch.all(counts == solo_counts), f"{counts} != {solo_counts}"
    # coords are laid out pose-major, so the labels come in contiguous runs
    assert torch.all(segment_ids[1:] >= segment_ids[:-1])


def test_cart_network_all_coords_fast_path(distinct_pose_stacks, torch_device):
    """An all-true mask keeps coordinates as a view and reconstructs a copy."""
    pose_stack = distinct_pose_stacks[0]
    original_coords = pose_stack.coords.clone()
    sfxn = beta2016_score_function(device=torch_device)
    coord_mask = torch.ones_like(pose_stack.real_atoms)
    network = CartesianSfxnNetwork(sfxn, pose_stack, coord_mask)

    assert network._all_coords_movable
    energy = network().sum()
    energy.backward()

    assert network.full_coords.data_ptr() == network.masked_coords.data_ptr()
    assert network.masked_coords.grad is not None

    reconstructed = network.pose_stack_from_dofs()
    torch.testing.assert_close(reconstructed.coords, network.full_coords)
    assert reconstructed.coords.data_ptr() != network.masked_coords.data_ptr()
    torch.testing.assert_close(pose_stack.coords, original_coords)


def test_kin_network_segment_ids(
    distinct_pose_stacks, stack_of_distinct_poses, torch_device
):
    """Each pose's torsion DOFs must be labelled with that pose."""
    sfxn = beta2016_score_function(device=torch_device)

    def network_for(pose_stack):
        kin_module = PoseStackKinematicsModule(
            pose_stack, FoldForest.reasonable_fold_forest(pose_stack)
        )
        return KinForestSfxnNetwork(
            pose_stack=pose_stack, score_function=sfxn, kin_module=kin_module
        )

    network = network_for(stack_of_distinct_poses)
    segment_ids = network.segment_ids
    assert segment_ids.shape == (network.masked_dofs.numel(),)

    counts = torch.bincount(segment_ids, minlength=len(distinct_pose_stacks))
    solo_counts = torch.tensor(
        [network_for(p).masked_dofs.numel() for p in distinct_pose_stacks],
        device=counts.device,
    )
    # a pose contributes the same dofs whether it is minimized alone or in a stack
    assert torch.all(counts == solo_counts), f"{counts} != {solo_counts}"
