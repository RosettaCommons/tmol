"""CUDA graph replay of a full Torch score on DNA."""

import pytest
import torch

from tests.scientific.execution import torch_pdb_pose
from tmol import beta2016_score_function


def test_cuda_graphed_na_score_matches_eager_forward_and_backward(
    dna_pdb, torch_device
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    pose_stack = torch_pdb_pose(dna_pdb, torch_device)
    sfxn = beta2016_score_function(device=torch_device)

    eager_coords = pose_stack.coords.detach().clone().requires_grad_(True)
    eager_score = sfxn.render_whole_pose_scoring_module(pose_stack)(eager_coords)
    eager_score.sum().backward()
    expected_score = eager_score.detach().clone()
    expected_grad = eager_coords.grad.detach().clone()
    del eager_score, eager_coords

    graphed = sfxn.render_whole_pose_scoring_module(pose_stack, cuda_graph=True)
    graph_coords = pose_stack.coords.detach().clone().requires_grad_(True)
    graph_score = graphed(graph_coords)
    (graph_grad,) = torch.autograd.grad(graph_score.sum(), graph_coords)

    torch.testing.assert_close(graph_score, expected_score, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(graph_grad, expected_grad, rtol=1e-4, atol=1e-3)
    with torch.no_grad():
        torch.testing.assert_close(
            graphed(pose_stack.coords),
            expected_score,
            rtol=1e-5,
            atol=1e-3,
        )
