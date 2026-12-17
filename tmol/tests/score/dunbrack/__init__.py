"""Evaluation of private Torch Dunbrack terms and coefficient tables."""

import torch

from tests.scientific.execution import prepare_torch_term


def render(term, pose, block_pairs):
    prepare_torch_term(term, pose)
    return (
        term.render_block_pair_scoring_module
        if block_pairs
        else term.render_whole_pose_scoring_module
    )(pose)


def evaluate(module, pose, *, normalize=True):
    coords = pose.coords.detach().double().requires_grad_(True)
    scores = module(coords)
    if normalize:
        # Keep the gradient tolerance independent of the number of block pairs.
        weights = torch.linspace(
            0.5, 1.5, scores.numel(), device=pose.device, dtype=scores.dtype
        )
    else:
        weights = torch.arange(1, scores.numel() + 1, device=pose.device)
    gradient = torch.autograd.grad(
        (scores * weights.reshape(scores.shape)).sum(), coords
    )[0]
    assert torch.isfinite(scores).all() and torch.isfinite(gradient).all()
    return scores.detach(), gradient
