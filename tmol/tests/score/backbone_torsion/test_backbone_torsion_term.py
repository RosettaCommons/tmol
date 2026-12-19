import pytest

from tmol import pose_stack_from_file
from tmol.score import BackboneTorsionEnergyTerm


def test_annotate_restypes(
    fresh_default_packed_block_types, default_database, torch_device
):
    backbone_torsion_energy = BackboneTorsionEnergyTerm(
        param_db=default_database, device=torch_device
    )

    pbt = fresh_default_packed_block_types

    first_params = {}
    for bt in pbt.active_block_types:
        backbone_torsion_energy.setup_block_type(bt)
        assert hasattr(bt, "backbone_torsion_params")
        first_params[bt.name] = bt.backbone_torsion_params

    for bt in pbt.active_block_types:
        # test that block-type annotation is not repeated;
        # original annotation is still present in the bt
        backbone_torsion_energy.setup_block_type(bt)
        assert first_params[bt.name] is bt.backbone_torsion_params

    backbone_torsion_energy.setup_packed_block_types(pbt)
    assert hasattr(pbt, "backbone_torsion_params")

    init_pbt_backbone_torsion_params = pbt.backbone_torsion_params
    backbone_torsion_energy.setup_packed_block_types(pbt)

    # test that the initial packed-block-types annotation
    # has not been repeated; initial annotation is still
    # present in the pbt
    assert init_pbt_backbone_torsion_params is pbt.backbone_torsion_params

    assert pbt.backbone_torsion_params.bt_rama_table.device == torch_device
    assert pbt.backbone_torsion_params.bt_omega_table.device == torch_device
    assert pbt.backbone_torsion_params.bt_upper_conn_ind.device == torch_device
    assert pbt.backbone_torsion_params.bt_is_pro.device == torch_device
    assert pbt.backbone_torsion_params.bt_backbone_torsion_atoms.device == torch_device


def test_reject_incomplete_omega_table(ubq_pdb, default_database, torch_device):
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    term = BackboneTorsionEnergyTerm(param_db=default_database, device=torch_device)
    term.setup_poses(pose)
    term.setup_packed_block_types(pose.packed_block_types)
    # Keep the dtype and rank valid but omit one table's grid parameters.
    term.omega_table_params = term.omega_table_params[:-1]
    scorer = term.render_whole_pose_scoring_module(pose)
    with pytest.raises((ValueError, RuntimeError), match="buffer shape mismatch"):
        scorer(pose.coords)
