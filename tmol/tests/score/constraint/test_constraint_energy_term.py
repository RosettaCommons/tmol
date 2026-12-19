"""PyTorch execution paths for constraint scoring."""

import pytest
import torch

import tmol
from tmol import ScoreFunction, ScoreType
from tests.scientific.score.constraints import jagged_constraints


@pytest.mark.parametrize("block_pair", [False, True])
def test_prepared_constraints_reuse_indices_and_read_current_parameters(
    default_database, torch_device, monkeypatch, block_pair
):
    from tmol.score.constraint.potentials import _compiled

    pose = tmol.extended_pose_stack_from_sequences("VVVV", device=torch_device)
    term = tmol.score.ConstraintEnergyTerm(default_database, device=torch_device)

    def custom(atoms, params):
        return (atoms[:, :, 0] * params).sum(dim=1)

    # Two restraints on the same pair must both contribute.
    cs = tmol.ConstraintSet.create_empty(device=torch_device).add_constraints(
        custom,
        torch.tensor([[[0, 0, 1], [0, 1, 0]]] * 2, device=torch_device),
        torch.ones((2, 4), device=torch_device),
    )
    render = (
        term.render_block_pair_scoring_module
        if block_pair
        else term.render_whole_pose_scoring_module
    )
    with torch.inference_mode():
        module = render(pose.replace(constraint_set=cs))
    params = cs.constraint_params.requires_grad_()
    x = pose.coords.detach().requires_grad_()
    for step in (0, 1):
        with torch.no_grad():
            params[:, 0].add_(step)
        expected, _ = term.constraint_pose_scores(
            x.flatten(0, 1), *module.common_parameters, cs, None, _sparse_rotamers=False
        )
        with monkeypatch.context() as m:
            m.setattr(_compiled, "_expand_constraint_candidates", pytest.fail)
            m.setattr(torch.Tensor, "item", pytest.fail)
            actual = module(x)
        if block_pair:
            actual = actual[:, :, 0, 1]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), (x, params)),
            torch.autograd.grad(expected.sum(), (x, params)),
        )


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
