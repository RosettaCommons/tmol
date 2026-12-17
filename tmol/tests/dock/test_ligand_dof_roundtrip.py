"""Phase-1 gates for Rosetta-faithful ligand docking DOFs."""

from __future__ import annotations


import numpy
import pytest
import torch

from tmol.dock.ligand_dofs import build_ligand_docking_dofs, repeat_docking_dofs
from tmol.pose import repeat_pose_stack
from tmol.optimization._minimizers import _build_kinforest_network
from tmol.score import ScoreFunction
from tmol.tests.ligand.complexes import find_ligand_block


def _empty_score_function(param_db, device):
    # Kinematic round trips need the production network surface but no energies.
    return ScoreFunction(param_db, device=device)


def _network(pose_stack, param_db, docking_dofs, kin_dtype=torch.float64):
    return _build_kinforest_network(
        pose_stack,
        _empty_score_function(param_db, pose_stack.device),
        docking_dofs.fold_forest,
        docking_dofs.move_map,
        kin_dtype=kin_dtype,
    )


@pytest.mark.parametrize(
    ("coord_dtype", "kin_dtype", "bound"),
    [
        (torch.float64, torch.float64, 1.0e-9),
        # fp32 coords through inverse+forward kinematics accumulate ~1e-4 A
        # (measured 1.09e-4 on cdk2); this loose bound catches gross errors while
        # tolerating fp32 kinematic round-off. The exact value is printed.
        (torch.float32, torch.float32, 5.0e-4),
    ],
)
def test_cdk2_coords_dofs_coords_roundtrip(
    cdk2_pose_and_db, coord_dtype, kin_dtype, bound
):
    original, param_db = cdk2_pose_and_db
    pose_stack = original.clone()
    pose_stack.coords = pose_stack.coords.to(coord_dtype)
    ligand_block = find_ligand_block(pose_stack)
    docking_dofs = build_ligand_docking_dofs(pose_stack, ligand_block)
    network = _network(pose_stack, param_db, docking_dofs, kin_dtype=kin_dtype)
    rebuilt = network.pose_stack_from_dofs()
    error = float(torch.max(torch.abs(rebuilt.coords - pose_stack.coords)))

    print(f"cdk2 {coord_dtype} coords->DOFs->coords max_abs_error={error:.9e}")
    assert error < bound


def test_repeated_single_pose_dofs_match_dofs_built_on_copies(cdk2_pose_and_db):
    pose_stack, _ = cdk2_pose_and_db
    ligand_block = find_ligand_block(pose_stack)
    single = build_ligand_docking_dofs(pose_stack, ligand_block)
    tiled = repeat_docking_dofs(single, 3)
    built = build_ligand_docking_dofs(repeat_pose_stack(pose_stack, 3), ligand_block)

    numpy.testing.assert_array_equal(tiled.fold_forest.edges, built.fold_forest.edges)
    for name in ("move_jump_dof", "move_root_jump_dof", "move_atom_dof"):
        torch.testing.assert_close(
            getattr(tiled.move_map, name), getattr(built.move_map, name)
        )
    assert len(tiled.torsions) == len(built.torsions)
    for a, b in zip(tiled.torsions, built.torsions):
        assert (a.name, a.raw_atom, a.dof_type, a.sign) == (
            b.name,
            b.raw_atom,
            b.dof_type,
            b.sign,
        )
        torch.testing.assert_close(a.offset, b.offset)
