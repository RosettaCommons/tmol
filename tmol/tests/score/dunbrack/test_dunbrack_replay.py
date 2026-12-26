"""Replay Dunbrack score and derivative work on a partial warp of residues."""

import pytest
import torch

from tests.scientific.execution import setup_torch_term
from tmol import extended_pose_stack_from_sequences


@pytest.mark.parametrize("block_pairs", [False, True])
def test_dunbrack_replay(default_database, torch_device, block_pairs):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph replay requires CUDA")
    pose = extended_pose_stack_from_sequences(["G", "FKL", "Y"], device=torch_device)
    term = setup_torch_term("DunbrackEnergyTerm", default_database, pose)
    render = (
        term.render_block_pair_scoring_module
        if block_pairs
        else term.render_whole_pose_scoring_module
    )
    module = render(pose)
    stream = torch.cuda.Stream(device=torch_device)
    stream.wait_stream(torch.cuda.current_stream(torch_device))
    # Allocate the grad leaf and warm up its autograd nodes on the capture stream.
    with torch.cuda.stream(stream):
        x = pose.coords.clone().requires_grad_()
        w = torch.ones_like(module(x))

        def evaluate(coords, weights):
            values = module(coords)
            return values.detach(), torch.autograd.grad(values, coords, weights)[0]

        reference = evaluate(x, w)
        for _ in range(2):
            for got, expected in zip(evaluate(x, w), reference, strict=True):
                torch.testing.assert_close(got, expected, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replay = evaluate(x, w)
    torch.cuda.current_stream(torch_device).wait_stream(stream)
    graph.replay()
    for got, expected in zip(replay, reference, strict=True):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)
    # Fresh eager buffers must agree after both captured inputs change.
    with torch.no_grad():
        x.add_(0.02 * torch.sin(x))
        w[1].fill_(-0.5)
        w[2].zero_()
    graph.replay()
    reference = evaluate(x.detach().clone().requires_grad_(), w.clone())
    for got, expected in zip(replay, reference, strict=True):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)
    assert torch.count_nonzero(replay[0][:, 0]) == 0  # Glycine-only pose.
