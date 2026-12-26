import math

import attr
import numpy as np
import pytest
import torch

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


@pytest.mark.parametrize("grid_size", [1, 2, 3])
def test_small_periodic_rama_tables_preserve_constant_energy_and_zero_gradient(
    ubq_pdb, default_database, torch_device, grid_size
):
    rama = default_database.scoring.rama
    step = 2.0 * math.pi / grid_size
    tables = tuple(
        attr.evolve(
            row,
            table=np.full((grid_size, grid_size), float(idx + 1), dtype=np.float32),
            bbstep=(step, step),
            bbstart=(0.0, 0.0),
        )
        for idx, row in enumerate(rama.rama_tables)
    )
    local_db = attr.evolve(
        default_database,
        scoring=attr.evolve(
            default_database.scoring, rama=attr.evolve(rama, rama_tables=tables)
        ),
    )
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    term = BackboneTorsionEnergyTerm(param_db=local_db, device=torch_device)
    for bt in pose.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    scorer = term.render_whole_pose_scoring_module(pose)

    coords = pose.coords.to(torch.float64).detach().requires_grad_(True)
    values = scorer(coords)
    (grad,) = torch.autograd.grad(values[0].sum(), coords)

    expected = torch.tensor(830.0, device=torch_device, dtype=torch.float64)
    tol = 1e-12 if grid_size == 1 else 1e-4
    torch.testing.assert_close(values[0].sum(), expected, rtol=0.0, atol=tol)
    assert grad.abs().max().item() < tol
