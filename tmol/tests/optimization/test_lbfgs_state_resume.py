import copy

import pytest
import torch

from tmol.optimization._lbfgs_armijo import LBFGS_Armijo


@pytest.mark.parametrize(
    "dtype,lengths",
    [
        (torch.float32, (7, 7)),
        (torch.float64, (5, 9)),
        (torch.float64, (64, 64)),
        (torch.float64, (33, 97)),
    ],
)
def test_checkpoint_resume_preserves_trajectory(torch_device, dtype, lengths):
    device = torch.device(torch_device)
    initial = torch.linspace(-2, 2, sum(lengths), device=device, dtype=dtype)
    target = initial.sin()
    curvature = torch.logspace(-2, 2, sum(lengths), device=device, dtype=dtype)
    segments = torch.repeat_interleave(
        torch.arange(2, device=device), torch.tensor(lengths, device=device)
    )

    def optimizer_for(x):
        return LBFGS_Armijo(
            [x],
            segment_ids=segments,
            history_size=3,
            max_iter=6,
            fixed_iterations=True,
            rtol=0,
            atol=0,
            gradtol=0,
        )

    def step(x, optimizer):
        losses = []

        def closure():
            optimizer.zero_grad()
            terms = curvature * (x - target).square()
            energies = torch.stack([part.sum() for part in terms.split(lengths)])
            energies.sum().backward()
            losses.append(energies.detach())
            return energies

        optimizer.step(closure)
        return torch.stack(losses)

    x = torch.nn.Parameter(initial.clone())
    optimizer = optimizer_for(x)
    step(x, optimizer)
    checkpoint = copy.deepcopy(optimizer.state_dict())
    checkpoint_x = x.detach().clone()
    expected_losses = step(x, optimizer)

    resumed_x = torch.nn.Parameter(checkpoint_x.clone())
    resumed = optimizer_for(resumed_x)
    resumed.load_state_dict(copy.deepcopy(checkpoint))
    actual_losses = step(resumed_x, resumed)
    torch.testing.assert_close(resumed_x, x, atol=0, rtol=0)
    torch.testing.assert_close(actual_losses, expected_losses, atol=0, rtol=0)
    for key, expected in optimizer.state[x].items():
        actual = resumed.state[resumed_x][key]
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        else:
            assert actual == expected

    # Rolling back the original optimizer must also discard its later history.
    with torch.no_grad():
        x.copy_(checkpoint_x)
    optimizer.load_state_dict(checkpoint)
    replayed_losses = step(x, optimizer)
    torch.testing.assert_close(x, resumed_x, atol=0, rtol=0)
    torch.testing.assert_close(replayed_losses, expected_losses, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ragged_cuda_graph_matches_padded_trajectory_and_resume(dtype):
    # Interleaved variables, a stationary segment and a trailing empty pose.
    ids = torch.tensor([1, 0, 1, 1, 2], device="cuda")
    idx = torch.tensor([3, 0, 4, 5, 6], device="cuda")
    start = torch.tensor([-2.5, 0.0, 1.75, -1.5, 0.125], device="cuda", dtype=dtype)
    packed = torch.nn.Parameter(start.clone())
    dense = torch.nn.Parameter(start.new_zeros(12).scatter_(0, idx, start))
    options = dict(n_segments=4, max_iter=17, history_size=3, fixed_iterations=True)
    ref = LBFGS_Armijo(
        [dense], segment_ids=torch.arange(4).repeat_interleave(3), **options
    )
    opt = LBFGS_Armijo([packed], segment_ids=ids, **options)

    def advance(param, opt, compact):
        @torch.no_grad()
        def closure():
            x = param if compact else param[idx]
            diff = x.square() - 1
            grad = 4 * x * diff
            energies = (
                x.new_zeros(12).scatter_(0, idx, diff.square()).view(4, 3).sum(-1)
            )
            param.grad = grad if compact else x.new_zeros(12).scatter_(0, idx, grad)
            return energies

        closure._graph_objective = True
        closure._graph_owner = opt
        opt.step(closure)

    for stage in range(3):
        if stage == 2:
            checkpoint = copy.deepcopy(opt.state_dict())
            packed = torch.nn.Parameter(packed.detach().clone())
            opt = LBFGS_Armijo([packed], segment_ids=ids, **options)
            opt.load_state_dict(checkpoint)
        advance(dense, ref, False)
        advance(packed, opt, True)
        assert opt._outer_graph_cache is not None
        if stage == 0:
            graph = opt._outer_graph_cache[2]
        elif stage == 1:
            assert opt._outer_graph_cache[2] is graph
        torch.testing.assert_close(
            packed.grad, 4 * packed * (packed.square() - 1), rtol=0, atol=0
        )
        for a, b in [(packed, dense), (packed.grad, dense.grad)] + [
            (opt.state[packed][key], ref.state[dense][key])
            for key in ("d", "x_ref", "x_backup", "prev_flat_grad")
        ]:
            torch.testing.assert_close(a, b[idx], rtol=0, atol=0)
        for key in ("old_dirs_mat", "old_stps_mat", "t", "n_iter", "func_evals"):
            torch.testing.assert_close(
                opt.state[packed][key], ref.state[dense][key], rtol=0, atol=0
            )
