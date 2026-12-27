import torch

from tests.scientific.score import fresh_pose
from tmol import pose_stack_from_file
from tmol.score import DisulfideEnergyTerm


def test_annotate_disulfide_conns(
    fresh_default_packed_block_types, default_database, torch_device: torch.device
):
    disulfide_energy = DisulfideEnergyTerm(
        param_db=default_database, device=torch_device
    )

    pbt = fresh_default_packed_block_types
    bt_list = pbt.active_block_types

    annotations = [disulfide_energy.setup_block_type(bt) for bt in bt_list]
    conns, mirrored = disulfide_energy.setup_packed_block_types(pbt)
    assert conns.device == torch_device
    del pbt.disulfide_conns, bt_list[0].disulfide_connections
    disulfide_energy.setup_packed_block_types(pbt)
    assert pbt.disulfide_conns is conns
    assert pbt.disulfide_bt_is_mirrored is mirrored
    for bt, annotation in zip(bt_list, annotations):
        assert bt.disulfide_connections is annotation


def test_direct_render_prepares_connections_and_reads_live_parameters(
    disulfide_pdb, default_database, torch_device
):
    pose = fresh_pose(
        pose_stack_from_file(
            disulfide_pdb, device=torch_device, optimize_hydrogens=False
        ),
        ("disulfide_", "_disulfide_"),
    )
    term = DisulfideEnergyTerm(default_database, device=torch_device)
    initial = term.render_whole_pose_scoring_module(pose)
    energy = initial(pose.coords)
    term.global_params.shift.add_(1)
    updated = term.render_whole_pose_scoring_module(pose)
    assert (updated(pose.coords) < energy).all()
    torch.testing.assert_close(initial(pose.coords), energy)


def test_disulfide_movable_blocks_and_multi_connection_continue(
    default_database, torch_device
):
    """Disulfide honors movable_blocks and continues past non-disulfide slots."""
    from tests.data import DATA
    import tmol

    pose = pose_stack_from_file(
        DATA / "pdb/3plc.pdb", device=torch_device, optimize_hydrogens=False
    )
    sfxn = tmol.ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(tmol.ScoreType.disulfide, 1.0)
    full = sfxn.render_whole_pose_scoring_module(pose)
    c_full = pose.coords.detach().clone().requires_grad_(True)
    e_full = full(c_full)
    (g_full,) = torch.autograd.grad(e_full.sum(), c_full)
    assert float(e_full.detach().abs().max()) > 0.1
    assert float(g_full.norm()) > 0.1

    types = pose.packed_block_types.active_block_types
    cyd_blocks = [
        b
        for b in range(pose.max_n_blocks)
        if int(pose.block_type_ind[0, b]) >= 0
        and "CYD" in types[int(pose.block_type_ind[0, b])].name
    ]
    assert len(cyd_blocks) >= 2
    for b_idx in cyd_blocks:
        mb = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=torch_device)
        mb[0, b_idx] = True
        masked = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mb)
        c_m = pose.coords.detach().clone().requires_grad_(True)
        e_m = masked(c_m)
        (g_m,) = torch.autograd.grad(e_m.sum(), c_m)
        off = int(pose.block_coord_offset[0, b_idx])
        n_atoms = types[int(pose.block_type_ind[0, b_idx])].n_atoms
        torch.testing.assert_close(e_m, e_full, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(
            g_m[0, off : off + n_atoms],
            g_full[0, off : off + n_atoms],
            rtol=1e-5,
            atol=1e-4,
        )

    # Regression check for Bug 2: a non-disulfide partner on an earlier connection
    # slot must not abort evaluation of a later disulfide connection on the same block.
    term = DisulfideEnergyTerm(default_database, device=torch_device)
    for bt in types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    whole = term.render_whole_pose_scoring_module(pose)
    expected = whole(pose.coords)
    assert abs(float(expected.item())) > 1.0
    conns = whole.term_parameters[1]
    cyd_bt = int(pose.block_type_ind[0, cyd_blocks[0]])
    # Mark slot 1 (backbone up connection to a later non-CYD partner, second > first)
    # as disulfide-flagged in place so the bound kernel table sees it.
    assert not bool(conns[cyd_bt, 1])
    with torch.no_grad():
        conns[cyd_bt, 1] = True
    try:
        torch.testing.assert_close(whole(pose.coords), expected, rtol=1e-5, atol=1e-4)
    finally:
        with torch.no_grad():
            conns[cyd_bt, 1] = False
