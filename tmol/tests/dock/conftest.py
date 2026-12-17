"""Fixtures shared by the docking tests."""

from types import SimpleNamespace

import pytest
import torch

from tmol.dock import GridBackend
from tmol.dock.ga import LigandGeneLayout
from tmol.dock.ligand_dofs import build_ligand_docking_dofs
from tmol.pose import repeat_pose_stack
from tmol.tests.ligand.complexes import find_ligand_block, load_target_pose


@pytest.fixture(scope="module")
def cdk2_pose_and_db():
    return load_target_pose()


@pytest.fixture(scope="module")
def cpu_grid_case():
    reference, param_db = load_target_pose()
    ligand_block = find_ligand_block(reference)
    backend = GridBackend.from_pose_stack(
        reference, ligand_block, param_db, kin_dtype=torch.float64
    )
    population = repeat_pose_stack(reference, 2)
    docking_dofs = build_ligand_docking_dofs(population, ligand_block)
    layout = LigandGeneLayout.from_pose_stack(population, docking_dofs)
    return SimpleNamespace(
        reference=reference,
        param_db=param_db,
        ligand_block=ligand_block,
        backend=backend,
        population=population,
        docking_dofs=docking_dofs,
        layout=layout,
    )
