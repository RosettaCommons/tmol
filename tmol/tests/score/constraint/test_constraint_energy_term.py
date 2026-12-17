"""Capture and replay of the Torch CUDA constraint scorer."""

import pytest
import torch

import tmol
from tmol import ScoreFunction, ScoreType
from tests.scientific.score.constraints import jagged_constraints


def test_cuda_graphed_constraint_score_matches_eager(
    ubq_pdb, default_database, torch_device
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    stack = jagged_constraints(tmol, ubq_pdb, torch_device, sfxn)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)

    eager_coords = stack.coords.detach().clone().requires_grad_(True)
    expected = sfxn.render_whole_pose_scoring_module(stack)(eager_coords)
    (expected_grad,) = torch.autograd.grad(expected.sum(), eager_coords)

    graphed = sfxn.render_whole_pose_scoring_module(stack, cuda_graph=True)
    for _ in range(2):  # capture, then replay
        coords = stack.coords.detach().clone().requires_grad_(True)
        score = graphed(coords)
        (grad,) = torch.autograd.grad(score.sum(), coords)
        torch.testing.assert_close(score, expected, rtol=1e-5, atol=1e-3)
        torch.testing.assert_close(grad, expected_grad, rtol=1e-4, atol=1e-3)
