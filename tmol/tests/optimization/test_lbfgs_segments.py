"""Per-segment L-BFGS: minimizing blocks together must match minimizing them alone."""

from types import SimpleNamespace

import pytest
import torch

from tmol.optimization._lbfgs_armijo import LBFGS_Armijo, _lbfgs_two_loop
from tmol.tests import requires_cuda


@pytest.mark.parametrize("starts", [(0.0,), (0.125,), (0.0, 0.125, -2.5)])
def test_trial_trajectory_matches_expanded_steps(torch_device, starts):
    """Compare every trial, including negative curvature and stationary blocks."""

    class ExpandedSteps(LBFGS_Armijo):
        def _update_trial(self, ctx, step):
            if len(starts) == 1:
                torch.add(ctx.x_backup, ctx.d, alpha=float(step.item()), out=ctx.x)
            else:
                torch.addcmul(ctx.x_backup, ctx.d, self._per_element(step), out=ctx.x)

        def _steepest_direction(self, d, g):
            return d.copy_(g).neg_()

    def run(cls):
        x = torch.nn.Parameter(
            torch.tensor(
                starts, device=torch_device, dtype=torch.float64
            ).repeat_interleave(4)
        )
        opt = cls(
            [x],
            segment_ids=torch.arange(
                len(starts), device=torch_device
            ).repeat_interleave(4),
            history_size=2,
            max_iter=10,
            value_only_line_search=True,
        )
        trials = []

        def values():
            loss = (x.square() - 1).square().view(-1, 4).sum(1)
            trials.append(loss.detach().clone())
            return loss

        def closure():
            opt.zero_grad()
            loss = values()
            loss.sum().backward()
            return loss

        initial = opt.step(closure, values)
        assert torch.equal(initial, trials[0].sum())
        return torch.stack(trials), x.detach(), opt.state[x]["n_iter"]

    torch.testing.assert_close(run(LBFGS_Armijo), run(ExpandedSteps), rtol=0, atol=0)


@pytest.mark.parametrize(
    "seg_list,is_dense,expected_sum,expected_pad",
    [
        (
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
            True,
            [6.0, 22.0, 38.0],
            [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]],
        ),
        (
            [0, 0, 0, 0, 1, 1, 1],
            False,
            [6.0, 15.0],
            [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 0.0]],
        ),
        ([0, 1, 0, 1, 0, 1], False, [6.0, 9.0], None),
    ],
    ids=["dense_equal", "contiguous_unequal", "interleaved"],
)
def test_segment_layout_helpers(
    torch_device, seg_list, is_dense, expected_sum, expected_pad
):
    """Contiguous equal segments are dense; unequal or interleaved use indexed padding."""
    n = len(seg_list)
    x = torch.nn.Parameter(torch.zeros(n, device=torch_device))
    optimizer = LBFGS_Armijo(
        [x], segment_ids=torch.tensor(seg_list, device=torch_device)
    )
    values = torch.arange(n, dtype=x.dtype, device=torch_device)

    assert optimizer._segments_are_dense is is_dense
    if is_dense:
        exp = torch.tensor(expected_pad, dtype=x.dtype, device=torch_device)
        torch.testing.assert_close(optimizer._pad(values), exp)
        torch.testing.assert_close(optimizer._unpad(exp), values)
    torch.testing.assert_close(
        optimizer._seg_sum(values), torch.tensor(expected_sum, device=torch_device)
    )
    if is_dense:
        torch.testing.assert_close(optimizer._seg_amax(values), exp.amax(-1))
    if expected_pad is not None:
        exp = torch.tensor(expected_pad, dtype=x.dtype, device=torch_device)
        out = torch.empty_like(exp)
        assert optimizer._pad(values, out=out) is out
        torch.testing.assert_close(out, exp)


def test_idle_reset_mask_retains_storage(torch_device):
    """The ordinary no-failure path does not allocate replacement masks."""
    x = torch.nn.Parameter(torch.zeros(4, device=torch_device))
    optimizer = LBFGS_Armijo([x])
    was_reset = torch.zeros(1, dtype=torch.bool, device=torch_device)
    ctx = SimpleNamespace(
        any_needs_reset=False,
        any_was_reset=False,
        needs_reset=torch.zeros_like(was_reset),
        was_reset=was_reset,
    )
    storage = was_reset.data_ptr()

    optimizer._restart_failed_segments(ctx)
    assert ctx.was_reset.data_ptr() == storage

    ctx.was_reset.fill_(True)
    ctx.any_was_reset = True
    optimizer._restart_failed_segments(ctx)
    assert ctx.was_reset.data_ptr() == storage
    assert not ctx.was_reset.any() and not ctx.any_was_reset


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
@pytest.mark.benchmark(group="lbfgs_two_loop")
@requires_cuda
def test_lbfgs_two_loop_benchmark(benchmark, dtype):
    device = torch.device("cuda")
    torch.manual_seed(0)
    grad = torch.randn(1024, dtype=dtype, device=device)
    stps = torch.randn(128, 1024, dtype=dtype, device=device)
    dirs = torch.randn_like(stps)
    positive = (stps * dirs).sum(dim=1, keepdim=True) >= 0
    dirs = torch.where(positive, dirs, -dirs) + 0.5 * stps
    _lbfgs_two_loop(grad, dirs, stps)
    torch.cuda.synchronize()

    @benchmark
    def run():
        out = _lbfgs_two_loop(grad, dirs, stps)
        torch.cuda.synchronize()
        return out


@pytest.mark.parametrize("layout", ["single", "batched", "broadcast"])
def test_double_scratch_matches_fresh_promotion(layout, torch_device):
    torch.manual_seed(29)
    batch = 1 if layout == "single" else 3
    history_batch = 1 if layout == "broadcast" else batch
    steps = torch.randn(8, history_batch, 37, device=torch_device)
    directions = 2 * steps + 0.1 * torch.randn_like(steps)
    grad = torch.randn(batch, 37, device=torch_device)
    scratch = tuple(
        torch.full(steps.shape, float("nan"), dtype=torch.float64, device=torch_device)
        for _ in range(2)
    )
    # Growing and wrapped histories reuse the same buffers.
    for count, start in ((3, 0), (5, 0), (8, 2)):
        expected = _lbfgs_two_loop(grad, directions[:count], steps[:count], start)
        actual = _lbfgs_two_loop(
            grad, directions[:count], steps[:count], start, scratch
        )
        assert torch.equal(actual, expected)


def _quadratic(center, scale=1.0, offset=0.0):
    return lambda x: offset + scale * 0.5 * ((x - center) ** 2).sum()


def _rosenbrock(x):
    a, b = x[:-1], x[1:]
    return (100.0 * (b - a * a) ** 2 + (1.0 - a) ** 2).sum()


class _FakeGradient(torch.autograd.Function):
    """Constant energy that claims a downhill gradient: no step can ever help."""

    @staticmethod
    def forward(ctx, x):
        return torch.zeros((), dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, grad_out):
        return None


def _inconsistent(x):
    """An objective whose gradient disagrees with its values."""
    return _FakeGradient.apply(x) + (x * 0.0).sum() + x.sum() - x.sum().detach()


class BlockProblem:
    """A sum of independent per-block objectives over disjoint DOFs."""

    def __init__(self, blocks, starts, device):
        self.blocks = blocks
        self.starts = [s.to(device) for s in starts]
        self.sizes = [s.numel() for s in self.starts]
        self.segment_ids = torch.cat(
            [
                torch.full((n,), i, dtype=torch.int64, device=device)
                for i, n in enumerate(self.sizes)
            ]
        )

    def energies(self, x):
        return torch.stack(
            [f(xi) for f, xi in zip(self.blocks, torch.split(x, self.sizes))]
        )

    def minimize_together(self, segmented=True, **kwargs):
        """Returns (optimizer, parameter, per-block parameters)."""
        x = torch.nn.Parameter(torch.cat(self.starts))
        if segmented:
            kwargs = dict(kwargs, segment_ids=self.segment_ids)
        optimizer = LBFGS_Armijo([x], **kwargs)

        def closure():
            optimizer.zero_grad()
            E = self.energies(x)
            E.sum().backward()
            return E if segmented else E.sum()

        optimizer.step(closure)
        return optimizer, x, list(torch.split(x.detach(), self.sizes))

    def minimize_alone(self, **kwargs):
        finals = []
        for block, start in zip(self.blocks, self.starts):
            x = torch.nn.Parameter(start.clone())
            optimizer = LBFGS_Armijo([x], **kwargs)

            def closure(block=block, x=x, optimizer=optimizer):
                optimizer.zero_grad()
                E = block(x)
                E.backward()
                return E

            optimizer.step(closure)
            finals.append(x.detach().clone())
        return finals


def _mixed_curvature(device):
    """Blocks that want very different step sizes: gentle, stiff, and a valley."""
    gen = torch.Generator().manual_seed(3)
    return BlockProblem(
        blocks=[_quadratic(3.0), _quadratic(0.0, scale=1.0e4), _rosenbrock],
        starts=[
            torch.randn(6, generator=gen, dtype=torch.float64),
            torch.randn(6, generator=gen, dtype=torch.float64),
            torch.full((8,), -1.2, dtype=torch.float64),
        ],
        device=device,
    )


def _offset_and_rosenbrock(device, offset):
    return BlockProblem(
        blocks=[_quadratic(0.0, offset=offset), _rosenbrock],
        starts=[
            torch.ones(8, dtype=torch.float64),
            torch.full((10,), -1.2, dtype=torch.float64),
        ],
        device=device,
    )


def test_segmented_min_matches_one_block_at_a_time_and_unsegmented_differs(
    torch_device,
):
    """A stack minimizes as its blocks do alone; unsegmented breaks the invariant."""
    problem = _mixed_curvature(torch_device)
    kwargs = dict(lr=1.0, max_iter=50, gradtol=1e-10)

    alone = problem.minimize_alone(**kwargs)
    _, _, together = problem.minimize_together(**kwargs)
    for i, (a, b) in enumerate(zip(together, alone)):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-9, msg=f"block {i}")

    _, _, unseg = problem.minimize_together(segmented=False, **kwargs)
    worst = max(float((a - b).abs().max()) for a, b in zip(unseg, alone))
    assert worst > 1e-3, worst


def test_constant_energy_offset_and_energy_convergence_isolation(torch_device):
    """Constant energy offsets and faster stack-mates must not perturb other blocks."""
    kwargs = dict(lr=1.0, max_iter=300, gradtol=1e-10)
    _, _, plain = _offset_and_rosenbrock(torch_device, 0.0).minimize_together(**kwargs)
    _, _, offset = _offset_and_rosenbrock(torch_device, 1.0e8).minimize_together(
        **kwargs
    )
    torch.testing.assert_close(offset[1], plain[1], rtol=1e-6, atol=1e-8)
    assert _rosenbrock(offset[1]) < 1e-4, _rosenbrock(offset[1])

    prob = _offset_and_rosenbrock(torch_device, 1.0e8)
    kw50 = dict(lr=1.0, max_iter=50, gradtol=0.0)
    for i, (in_stack, by_itself) in enumerate(
        zip(prob.minimize_together(**kw50)[2], prob.minimize_alone(**kw50))
    ):
        torch.testing.assert_close(
            in_stack, by_itself, rtol=1e-8, atol=1e-9, msg=f"block {i}"
        )


def test_noise_floor_stops_before_grinding_on_noise(torch_device):
    """The floor scales with |f|, so a huge objective stops at a coarser dE."""
    kwargs = dict(lr=1.0, max_iter=300, gradtol=0.0, rtol=0.0, atol=0.0)
    coarse_opt, coarse_x, _ = BlockProblem(
        [_quadratic(0.0, offset=1.0e8)],
        [torch.ones(8, dtype=torch.float64)],
        torch_device,
    ).minimize_together(**kwargs)
    fine_opt, fine_x, _ = BlockProblem(
        [_quadratic(0.0)], [torch.ones(8, dtype=torch.float64)], torch_device
    ).minimize_together(**kwargs)
    assert coarse_opt.state[coarse_x]["n_iter"] < 300
    assert coarse_opt.state[coarse_x]["n_iter"] <= fine_opt.state[fine_x]["n_iter"]


def test_gradtol_does_not_freeze_nonstationary_segment(torch_device):
    """The gradient criterion alone must not freeze a large-gradient segment."""
    problem = BlockProblem(
        [_quadratic(0.0), _rosenbrock],
        [
            torch.ones(4, dtype=torch.float64),
            torch.full((8,), -1.2, dtype=torch.float64),
        ],
        torch_device,
    )
    optimizer, x, _ = problem.minimize_together(
        lr=1.0, max_iter=20, gradtol=1e-8, rtol=0.0, atol=0.0
    )
    grads = torch.split(x.grad.detach(), problem.sizes)
    assert grads[0].abs().max() <= 1e-8, grads[0]
    assert grads[1].abs().max() > 1.0, grads[1]
    assert optimizer.state[x]["converged"].tolist() == [True, False]


def test_failed_line_search_retires_only_that_segment(torch_device):
    """A segment whose line search cannot succeed is retired, not retried forever."""
    problem = BlockProblem(
        [_inconsistent, _rosenbrock],
        [
            torch.ones(4, dtype=torch.float64),
            torch.full((8,), -1.2, dtype=torch.float64),
        ],
        torch_device,
    )
    optimizer, x, finals = problem.minimize_together(lr=1.0, max_iter=50, gradtol=1e-10)
    state = optimizer.state[x]
    assert state["stalled"].tolist() == [True, False]
    assert state["func_evals"] < 4 * state["n_iter"], state["func_evals"]
    alone = problem.minimize_alone(lr=1.0, max_iter=50, gradtol=1e-10)
    torch.testing.assert_close(finals[1], alone[1], rtol=1e-8, atol=1e-9)


def test_gradtol_uses_gradient_magnitude(torch_device):
    """A large negative gradient component must not read as converged."""
    start = torch.zeros(4, dtype=torch.float64, device=torch_device)
    seg_ids = torch.zeros(4, dtype=torch.int64, device=torch_device)
    for kw in ({}, {"segment_ids": seg_ids}):
        x = torch.nn.Parameter(start.clone())
        opt = LBFGS_Armijo([x], lr=1.0, max_iter=50, gradtol=1.0, **kw)

        def closure(opt=opt, x=x):
            opt.zero_grad()
            E = ((x - 10.0) ** 2).sum()
            E.backward()
            return E

        opt.step(closure)
        torch.testing.assert_close(
            x.detach(), torch.full_like(x, 10.0), rtol=1e-6, atol=1e-6
        )


def test_stack_composition_does_not_change_a_block(torch_device):
    """One block alone matches both identical copies and mixed stacks."""
    kwargs = dict(lr=1.0, max_iter=60, gradtol=1e-10)
    start = torch.full((8,), -1.2, dtype=torch.float64)

    alone = BlockProblem(
        [_rosenbrock], [start.clone()], torch_device
    ).minimize_together(**kwargs)[2][0]
    copies = BlockProblem(
        [_rosenbrock] * 4, [start.clone() for _ in range(4)], torch_device
    ).minimize_together(**kwargs)[2]
    for i, in_stack in enumerate(copies):
        torch.testing.assert_close(
            in_stack, alone, rtol=1e-8, atol=1e-9, msg=f"copy {i}"
        )

    mixed = BlockProblem(
        [_quadratic(0.0, scale=1.0e4, offset=1.0e8), _rosenbrock],
        [torch.ones(6, dtype=torch.float64), start.clone()],
        torch_device,
    ).minimize_together(**kwargs)[2][1]
    torch.testing.assert_close(mixed, alone, rtol=1e-8, atol=1e-9)


@requires_cuda
@pytest.mark.parametrize("fixed_iterations", [False, True])
def test_device_polling_preserves_segment_state(fixed_iterations):
    """Mix stationary and backtracking segments across a partial poll window."""

    def run(graph_objective):
        x = torch.nn.Parameter(
            torch.tensor([0.0, 0.125, -2.5], device="cuda", dtype=torch.float64)
        )
        opt = LBFGS_Armijo(
            [x],
            segment_ids=torch.arange(3, device=x.device),
            history_size=3,
            max_iter=17,
            fixed_iterations=fixed_iterations,
        )

        @torch.no_grad()
        def closure():
            delta = x.square() - 1
            x.grad = 4 * x * delta
            return delta.square()

        closure._graph_objective = graph_objective
        opt.step(closure)
        state = opt.state[x]
        keys = (
            "n_iter",
            "func_evals",
            "converged",
            "stalled",
            "history_count",
            "history_start",
            "old_dirs_mat",
            "old_stps_mat",
        )
        return x.detach(), x.grad, {k: state[k] for k in keys}

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def test_segmented_lbfgs_subnormal_rtol_zero_converges(torch_device):
    """With atol=0.0 and rtol=0.0, FP32 subnormal losses (1e-40) do not prematurely stop."""
    p = torch.nn.Parameter(torch.zeros((1,), device=torch_device, dtype=torch.float32))
    opt = LBFGS_Armijo([p], rtol=0.0, atol=0.0, gradtol=None, patience=1)
    smallest = float(
        torch.nextafter(
            torch.tensor(0.0, dtype=torch.float32),
            torch.tensor(1.0, dtype=torch.float32),
        ).item()
    )
    ctx = SimpleNamespace(
        loss_vec=torch.tensor([1.0e-40], device=torch_device, dtype=torch.float32),
        prev_loss_vec=torch.tensor(
            [1.0e-40 + smallest], device=torch_device, dtype=torch.float32
        ),
        flat_grad=torch.tensor([1.0], device=torch_device, dtype=torch.float32),
        small_steps=torch.zeros((1,), device=torch_device, dtype=torch.int64),
        converged=torch.zeros((1,), device=torch_device, dtype=torch.bool),
        stalled=torch.zeros((1,), device=torch_device, dtype=torch.bool),
        needs_reset=torch.zeros((1,), device=torch_device, dtype=torch.bool),
        atol=0.0,
        rtol=0.0,
        gradtol=None,
        patience=1,
    )
    opt._update_convergence(ctx)
    assert not bool(ctx.converged.item())

    x = torch.nn.Parameter(
        torch.tensor([1.0e-20], device=torch_device, dtype=torch.float32)
    )
    opt2 = LBFGS_Armijo(
        [x],
        segment_ids=torch.zeros(1, dtype=torch.int64, device=torch_device),
        max_iter=20,
        rtol=0.0,
        atol=0.0,
        gradtol=0.0,
    )

    @torch.no_grad()
    def closure():
        x.grad = 2.0 * x
        return (x * x).sum()

    opt2.step(closure)
    state = opt2.state[x]
    assert bool(state["converged"].item())
    assert int(state["n_iter"]) < 20
    assert float(x.item()) == 0.0
