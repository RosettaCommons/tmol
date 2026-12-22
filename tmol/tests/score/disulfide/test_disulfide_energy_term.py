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
