import torch

from tmol.score import DunbrackEnergyTerm


def test_annotate_block_types(
    fresh_default_packed_block_types, default_database, torch_device: torch.device
):
    dunbrack_energy = DunbrackEnergyTerm(param_db=default_database, device=torch_device)

    pbt = fresh_default_packed_block_types
    bt_list = pbt.active_block_types

    for bt in bt_list:
        dunbrack_energy.setup_block_type(bt)
    dunbrack_energy.setup_packed_block_types(pbt)

    assert hasattr(pbt, "dunbrack_packed_block_data")

    first_tensor = pbt.dunbrack_packed_block_data[0]

    assert first_tensor.device == torch_device
    dunbrack_energy.setup_packed_block_types(pbt)
    assert first_tensor is pbt.dunbrack_packed_block_data[0]


def test_rotamer_dun_rejects_truncated_pose_ind_for_atom(torch_device):
    """rotamer_dun must validate pose_ind_for_atom shape against rot_coords."""
    import pytest

    from tmol._load_ext import _load_bridge

    bridge = _load_bridge()
    n_atoms, n_rots, n_poses, n_blocks = 4, 1, 1, 1
    coords = torch.zeros((n_atoms, 3), dtype=torch.float32, device=torch_device)
    base_args = [
        torch.zeros(
            (n_rots,), dtype=torch.int32, device=torch_device
        ),  # rot_coord_offset
        torch.zeros(
            (n_atoms - 1,), dtype=torch.int32, device=torch_device
        ),  # truncated a[1]
        torch.zeros((n_poses, n_blocks), dtype=torch.int32, device=torch_device),
        torch.zeros((n_poses, n_blocks), dtype=torch.int32, device=torch_device),
        torch.zeros((n_rots,), dtype=torch.int32, device=torch_device),
        torch.zeros((n_rots,), dtype=torch.int32, device=torch_device),
        torch.zeros((n_rots,), dtype=torch.int32, device=torch_device),
        torch.zeros((1,), dtype=torch.int32, device=torch_device),
        torch.zeros((1,), dtype=torch.int32, device=torch_device),
        torch.ones((n_poses, n_blocks), dtype=torch.int32, device=torch_device),
        torch.zeros((1,), dtype=torch.int32, device=torch_device),
    ]
    with pytest.raises(RuntimeError, match="pose_ind_for_atom"):
        bridge.rotamer_dunbrack(coords, base_args, False, True)

    bad_dim_args = list(base_args)
    bad_dim_args[1] = torch.zeros((1, n_atoms), dtype=torch.int32, device=torch_device)
    with pytest.raises(RuntimeError, match="pose_ind_for_atom"):
        bridge.rotamer_dunbrack(coords, bad_dim_args, False, True)
