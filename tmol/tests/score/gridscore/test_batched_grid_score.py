from __future__ import annotations

import pytest
import torch

from tmol import ScoreType
from tmol.score.gridscore import GridScorer, build_grid
from tmol.score.gridscore.grid import probe_atom_types_from_name3
from tmol.score.gridscore.live_ligand_intra import (
    build_live_ligand_intra_data,
    score_ligand_intra_with_gradients,
)
from tmol.score.gridscore.potentials.compiled import grid_score_atoms, grid_score_waters
from tests.scientific.ligand.interface import LIGAND_RES_NAME
from tmol.tests.ligand.complexes import (
    find_ligand_block,
    ligand_scoring_inputs,
    load_target_pose,
)


@pytest.fixture(scope="module")
def cdk2_grid_and_ligand():
    pose_stack, param_db = load_target_pose()
    probe_names = probe_atom_types_from_name3(pose_stack, LIGAND_RES_NAME)
    grids = build_grid(
        pose_stack,
        probe_names,
        param_db,
        ligand_name3=LIGAND_RES_NAME,
    )
    intra = build_live_ligand_intra_data(
        pose_stack, find_ligand_block(pose_stack), param_db
    )
    return grids, ligand_scoring_inputs(pose_stack), intra


@pytest.mark.parametrize(
    "dtype,rtol,atol",
    (
        (torch.float32, 2.0e-6, 2.0e-5),
        (torch.float64, 1.0e-12, 1.0e-10),
    ),
)
def test_batched_grid_score_matches_individual_cdk2_poses(
    cdk2_grid_and_ligand, torch_device, dtype, rtol, atol
):
    cpu_grids, ligand_inputs, _ = cdk2_grid_and_ligand
    base_coords, atom_types, base_charges = ligand_inputs
    grids = cpu_grids.to(torch_device, dtype=dtype)
    base_coords = base_coords.to(device=torch_device, dtype=dtype)
    charges = base_charges.to(device=torch_device, dtype=dtype)
    shifts = torch.tensor(
        [[0.0, 0.0, 0.0], [0.05, -0.1, 0.15], [-0.125, 0.075, -0.05]],
        device=torch_device,
        dtype=dtype,
    )
    contiguous_pose_coords = base_coords.unsqueeze(0) + shifts.unsqueeze(1)
    coordinate_storage = torch.empty(
        (*contiguous_pose_coords.shape[:-1], 6),
        device=torch_device,
        dtype=dtype,
    )
    coordinate_storage[..., ::2] = contiguous_pose_coords
    pose_coords = coordinate_storage[..., ::2]
    assert not pose_coords.is_contiguous()

    scorer = GridScorer(grids, atom_types, charges, device=torch_device, dtype=dtype)
    actual = scorer(pose_coords)
    expected = torch.stack(
        [scorer.grid_channels(coords[None]).sum() for coords in pose_coords]
    )

    assert actual.shape == (pose_coords.shape[0],)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def test_single_block_intra_rep_scale(cdk2_grid_and_ligand, torch_device):
    grids, (_, types, charges), intra = cdk2_grid_and_ligand
    grid = GridScorer(
        grids,
        types,
        charges,
        device=torch_device,
        dtype=torch.float64,
        live_ligand_intra=intra,
    )
    data = grid.live_ligand_intra
    pose = data.ligand_pose_stack
    scorer = data.score_function.render_whole_pose_scoring_module(pose)
    rep = data.score_function.all_score_types().index(ScoreType.fa_ljrep)
    configured = data.score_function.weights_tensor().clone()
    for scale in (0.1, 0.0, 1.0):
        grid.set_rep_scale(scale)
        coords = pose.coords.detach().requires_grad_(True)
        terms = scorer(coords, sum_terms=False)
        expected = terms.sum(dim=0) + (scale - 1) * terms[rep]
        (gradient,) = torch.autograd.grad(expected.sum(), coords)
        actual = score_ligand_intra_with_gradients(data, coords)
        torch.testing.assert_close(actual, (expected, gradient))
        torch.testing.assert_close(
            grid.block_pair_energies(coords), expected[:, None, None]
        )
        torch.testing.assert_close(data.score_function.weights_tensor(), configured)


@pytest.mark.parametrize(
    "error", ["contiguous", "spatial dimensions", "4D", "32-bit voxel"]
)
def test_grid_layout_checked_before_dispatch(torch_device, error):
    grid = torch.zeros(1, 5, 5, 5, device=torch_device)
    if error == "32-bit voxel":
        # Empty channel axis: check the 3D bound without allocating 8 GiB.
        grid = grid.new_empty(0, 2048, 2048, 512)
        bad = grid
    else:
        bad = {
            "contiguous": grid.transpose(1, 2),
            "spatial dimensions": grid[:, :4],
            "4D": grid[0],
        }[error]
    x = grid.new_zeros(1, 1, 3)
    indices = torch.zeros(1, dtype=torch.int32, device=torch_device)
    with pytest.raises(RuntimeError, match=error):
        grid_score_atoms(
            x,
            indices,
            indices[None],
            x[..., 0],
            grid,
            grid,
            grid,
            bad,
            grid[:0],
            x.flatten(),
            1.0,
            grid.new_ones(5),
            0.0,
        )
    with pytest.raises(RuntimeError, match=error):
        grid_score_waters(
            x,
            indices[None],
            indices,
            indices,
            x,
            indices.bool(),
            indices[None],
            grid,
            bad,
            x.flatten(),
            1.0,
            1.0,
            1.0,
            True,
            grid.new_zeros(1),
            torch.zeros_like(x),
        )
