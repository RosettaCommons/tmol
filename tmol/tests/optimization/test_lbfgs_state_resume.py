import copy

import pytest
import torch
from torch.nn import Parameter
from torch.testing import assert_close

from tmol.optimization._lbfgs_armijo import LBFGS_Armijo


def _exact(actual, expected):
    assert_close(actual, expected, rtol=0, atol=0)


def _resume(values, checkpoint, **opts):
    param = Parameter(values.detach().clone())
    opt = LBFGS_Armijo([param], **opts)
    opt.load_state_dict(checkpoint)
    return param, opt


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
    device, n = torch.device(torch_device), sum(lengths)
    kw = dict(device=device, dtype=dtype)
    initial, curvature = torch.linspace(-2, 2, n, **kw), torch.logspace(-2, 2, n, **kw)
    target = initial.sin()
    segments = torch.repeat_interleave(
        torch.arange(2, device=device), torch.tensor(lengths, device=device)
    )
    opts = dict(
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
            terms = (curvature * (x - target).square()).split(lengths)
            energies = torch.stack([part.sum() for part in terms])
            energies.sum().backward()
            losses.append(energies.detach())
            return energies

        optimizer.step(closure)
        return torch.stack(losses)

    x = Parameter(initial.clone())
    optimizer = LBFGS_Armijo([x], **opts)
    step(x, optimizer)
    ckpt, ckpt_x = copy.deepcopy(optimizer.state_dict()), x.detach().clone()
    expected_losses = step(x, optimizer)

    resumed_x, resumed = _resume(ckpt_x, copy.deepcopy(ckpt), **opts)
    actual_losses = step(resumed_x, resumed)
    _exact(
        (resumed_x, actual_losses, resumed.state[resumed_x]),
        (x, expected_losses, optimizer.state[x]),
    )

    # Rolling back the original optimizer must also discard its later history.
    with torch.no_grad():
        x.copy_(ckpt_x)
    optimizer.load_state_dict(ckpt)
    _exact((x, step(x, optimizer)), (resumed_x, expected_losses))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ragged_cuda_graph_matches_padded_trajectory_and_resume(dtype):
    # Interleaved variables, a stationary segment and a trailing empty pose.
    ids = torch.tensor([1, 0, 1, 1, 2], device="cuda")
    idx = torch.tensor([3, 0, 4, 5, 6], device="cuda")
    start = torch.tensor([-2.5, 0.0, 1.75, -1.5, 0.125], device="cuda", dtype=dtype)

    def scatter(vals):
        return vals.new_zeros(12).scatter_(0, idx, vals)

    packed, dense = Parameter(start.clone()), Parameter(scatter(start))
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
            energy = scatter(diff.square()).view(4, 3).sum(-1)
            param.grad = grad if compact else scatter(grad)
            return energy

        closure._graph_objective, closure._graph_owner = True, opt
        opt.step(closure)

    for stage in range(3):
        if stage == 2:
            ckpt = copy.deepcopy(opt.state_dict())
            packed, opt = _resume(packed, ckpt, segment_ids=ids, **options)
        advance(dense, ref, False)
        advance(packed, opt, True)
        assert opt._outer_graph_cache is not None
        if stage == 0:
            graph = opt._outer_graph_cache[2]
        elif stage == 1:
            assert opt._outer_graph_cache[2] is graph
        _exact(packed.grad, 4 * packed * (packed.square() - 1))
        ps, rs = opt.state[packed], ref.state[dense]
        _exact((packed, packed.grad), (dense[idx], dense.grad[idx]))
        for k in ("d", "x_ref", "x_backup", "prev_flat_grad"):
            _exact(ps[k], rs[k][idx])
        for k in ("old_dirs_mat", "old_stps_mat", "t", "n_iter", "func_evals"):
            _exact(ps[k], rs[k])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ragged_cuda_graph_early_stop_from_zero_iteration_checkpoint(dtype):
    ids = torch.tensor([1, 0, 1], device="cuda")
    start = torch.tensor([2.0, 1.0, -1.0], device="cuda", dtype=dtype)
    curvature = start.new_tensor([2.0, 0.5, 2.0])
    options = dict(
        n_segments=3,
        segment_ids=ids,
        history_size=3,
        atol=None,
        gradtol=0.25,
        fixed_iterations=False,
    )

    def run(graph):
        x = Parameter(start.clone())
        opt, calls = LBFGS_Armijo([x], max_iter=0, **options), ids.new_zeros(())

        @torch.no_grad()
        def closure():
            calls.add_(1)
            x.grad = curvature * x
            terms = 0.5 * x * x.grad
            return torch.stack((terms[1], terms[0] + terms[2], terms.new_zeros(())))

        closure._graph_objective = graph
        _exact(
            (opt.step(closure), x, x.grad),
            (start.new_tensor(5.25), start, curvature * start),
        )
        checkpoint = copy.deepcopy(opt.state_dict())
        state = checkpoint["state"][0]
        assert state["func_evals"] == calls.item() == 1
        assert state["n_iter"] == state["history_count"] == state["history_start"] == 0
        _exact((state["d"], state["x_backup"]), (torch.zeros_like(start), start))
        for key in ("t", "prev_flat_grad", "prev_loss_vec"):
            assert state[key] is None, key
        for key in ("converged", "stalled", "needs_reset", "was_reset", "small_steps"):
            assert not state[key].any(), key

        x, opt = _resume(x, checkpoint, **options)
        opt.param_groups[0]["max_iter"] = 16
        closure._graph_owner = opt
        calls.zero_()
        opt.step(closure)
        assert (opt._outer_graph_cache is not None) == graph
        state = opt.state[x]
        # Pose 0 freezes on iter 1, pose 1 backtracks + 2 iters, pose 2 is empty.
        _exact((x, x.grad), (start.new_tensor([0, 0.5, 0]), curvature * x))
        assert state["converged"].all() and state["n_iter"] == 3
        assert state["func_evals"] == 1 + 5
        assert calls.item() == (1 + 16 if graph else 5)

        # A subsequent zero-budget call must preserve the populated checkpoint.
        expected = copy.deepcopy(state)
        expected["func_evals"] += 1
        opt.param_groups[0]["max_iter"] = 0
        opt.step(closure)
        _exact(state, expected)
        return x, x.grad, {k: state[k] for k in opt._step_fields}

    _exact(run(True), run(False))
