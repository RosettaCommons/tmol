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


def test_dunbrack_chi_well_boundary_collapsed_and_near_collinear(
    default_database, torch_device: torch.device
):
    """Exact well ties, collapsed planes, and near-collinear dihedrals stay accurate and finite."""
    from tmol import extended_pose_stack_from_sequences

    pose = extended_pose_stack_from_sequences(
        ["ASL", "ASL", "ASL", "ASL"], device=torch_device
    )
    ala = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
    ser = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
    chi1 = [
        int(pose.block_coord_offset[0, 1]) + ser.atom_to_idx[a]
        for a in ("N", "CA", "CB", "OG")
    ]
    phi = [
        int(pose.block_coord_offset[0, 0]) + ala.atom_to_idx["C"],
        int(pose.block_coord_offset[0, 1]) + ser.atom_to_idx["N"],
        int(pose.block_coord_offset[0, 1]) + ser.atom_to_idx["CA"],
        int(pose.block_coord_offset[0, 1]) + ser.atom_to_idx["C"],
    ]
    coords64 = pose.coords.detach().to(torch.float64).clone()
    # Pose 0: exact FP64 tie boundary -> well 0 (previously misclassified in FP32).
    coords64[0, chi1] = torch.tensor(
        [[1.0, 2.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float64,
        device=torch_device,
    )
    # Pose 1: collapsed plane -> consistent well classification across FP32/FP64.
    coords64[1, chi1] = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=torch.float64,
        device=torch_device,
    )
    # Pose 2: near-collinear nonsingular chi1 (b2 = 1e-40) -> finite FP32 gradient.
    coords64[2, chi1] = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 1e-18, 0.0]],
        dtype=torch.float64,
        device=torch_device,
    )
    # Pose 3: near-collinear nonsingular phi (a2 = 1e-40) -> finite FP32 gradient.
    coords64[3, phi] = torch.tensor(
        [[0.01, 1e-18, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device=torch_device,
    )

    term = DunbrackEnergyTerm(param_db=default_database, device=torch_device)
    for bt in pose.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    scorer = term.render_whole_pose_scoring_module(pose)

    c32 = coords64.to(torch.float32).detach().requires_grad_(True)
    e32 = scorer(c32)
    (g32,) = torch.autograd.grad(e32.sum(), c32)

    c64 = c32.detach().to(torch.float64).requires_grad_(True)
    e64 = scorer(c64)
    (g64,) = torch.autograd.grad(e64.sum(), c64)

    torch.testing.assert_close(
        e32[:, 0], e64[:, 0].to(torch.float32), rtol=1e-5, atol=1e-4
    )
    torch.testing.assert_close(g32[0], g64[0].to(torch.float32), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        e32[:, 1], e64[:, 1].to(torch.float32), rtol=1e-5, atol=1e-4
    )
    assert torch.isfinite(e32[:, 2:]).all()
    assert torch.isfinite(g32[2:]).all()
