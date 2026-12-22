import attr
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
    tables = backbone_torsion_energy.setup_packed_block_types(pbt)
    assert hasattr(pbt, "_backbone_torsion_annotation")
    assert all(t.device == torch_device for t in tables)
    # The packed annotation is reused, not rebuilt.
    repeated = backbone_torsion_energy.setup_packed_block_types(pbt)
    assert all(a is b for a, b in zip(tables, repeated))


def test_reject_incomplete_omega_table(ubq_pdb, default_database, torch_device):
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    # A private database keeps the broken tables out of shared annotations.
    database = attr.evolve(default_database)
    term = BackboneTorsionEnergyTerm(param_db=database, device=torch_device)
    prepare = term.prepare_native

    def incomplete(pbt):
        # Keep the dtype and rank valid but omit one table's grid parameters.
        *tables, omega_params = prepare(pbt)
        return (*tables, omega_params[:-1])

    term.prepare_native = incomplete
    term.setup_poses(pose)
    term.setup_packed_block_types(pose.packed_block_types)
    scorer = term.render_whole_pose_scoring_module(pose)
    with pytest.raises((ValueError, RuntimeError), match="buffer shape mismatch"):
        scorer(pose.coords)
