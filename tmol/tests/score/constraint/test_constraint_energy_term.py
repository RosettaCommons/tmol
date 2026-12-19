"""PyTorch execution paths for constraint scoring."""

import pytest
import torch

import tmol
from tmol import ScoreFunction, ScoreType
from tests.scientific.score.constraints import jagged_constraints


def test_cpu_parallel_score_keeps_restraint_gradients(
    default_database, torch_device, monkeypatch
):
    if torch_device.type != "cpu":
        pytest.skip("CPU term-parallel scoring test")
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    pose = tmol.extended_pose_stack_from_sequences("VVVV", device=torch_device)
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    (term,) = sfxn.all_terms()
    sfxn.set_weight(ScoreType.fa_ljatr, 0.1)
    params = torch.tensor([[0.0, 0.3, -0.5, 0.7, 1.5]], requires_grad=True)
    cs = tmol.ConstraintSet.create_empty(device=torch_device).add_constraints(
        term.harmonic_coordinate, torch.tensor([[[0, 0, 0]]]), params
    )
    scorer = sfxn.render_whole_pose_scoring_module(pose.replace(constraint_set=cs))
    x = pose.coords.detach().requires_grad_()
    dx, dp = torch.autograd.grad(scorer(x).sum(), (x, params))
    assert torch.isfinite(dx).all()
    expected = 2 * (params[0, 1:4] - x[0, 0]) / params[0, 4] ** 2
    torch.testing.assert_close(dp[0, 1:4], expected)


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
