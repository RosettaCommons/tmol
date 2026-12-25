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


def test_dense_segment_layout_helpers(torch_device):
    """Contiguous equal segments need no indexed padding or gathering."""
    x = torch.nn.Parameter(torch.zeros(12, device=torch_device))
    segment_ids = torch.arange(3, device=torch_device).repeat_interleave(4)
    optimizer = LBFGS_Armijo([x], segment_ids=segment_ids)
    values = torch.arange(12, dtype=x.dtype, device=torch_device)
    expected = values.view(3, 4)

    assert optimizer._segments_are_dense
    torch.testing.assert_close(optimizer._pad(values), expected)
    torch.testing.assert_close(optimizer._unpad(expected), values)
    torch.testing.assert_close(optimizer._seg_sum(values), expected.sum(-1))
    torch.testing.assert_close(optimizer._seg_amax(values), expected.amax(-1))

    out = torch.empty_like(expected)
    assert optimizer._pad(values, out=out) is out
    torch.testing.assert_close(out, expected)


def test_contiguous_unequal_segments_use_padding(torch_device):
    """Contiguous segments are dense only when they also have equal lengths."""
    x = torch.nn.Parameter(torch.zeros(7, device=torch_device))
    segment_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1], device=torch_device)
    optimizer = LBFGS_Armijo([x], segment_ids=segment_ids)
    values = torch.arange(7, dtype=x.dtype, device=torch_device)

    assert not optimizer._segments_are_dense
    torch.testing.assert_close(
        optimizer._seg_sum(values), torch.tensor([6.0, 15.0], device=torch_device)
    )
    out = torch.empty((2, 4), dtype=x.dtype, device=torch_device)
    assert optimizer._pad(values, out=out) is out
    torch.testing.assert_close(
        out,
        torch.tensor(
            [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 0.0]],
            dtype=x.dtype,
            device=torch_device,
        ),
    )


def test_equal_interleaved_segments_use_indexed_padding(torch_device):
    x = torch.nn.Parameter(torch.zeros(6, device=torch_device))
    segment_ids = torch.tensor([0, 1, 0, 1, 0, 1], device=torch_device)
    optimizer = LBFGS_Armijo([x], segment_ids=segment_ids)
    values = torch.arange(6, dtype=x.dtype, device=torch_device)

    assert not optimizer._segments_are_dense
    torch.testing.assert_close(
        optimizer._seg_sum(values), torch.tensor([6.0, 9.0], device=torch_device)
    )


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
    assert not ctx.was_reset.any()
    assert not ctx.any_was_reset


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
    _lbfgs_two_loop(grad, dirs, stps)  # warmup / load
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
    capacity = 8
    steps = torch.randn(capacity, history_batch, 37, device=torch_device)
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
    def energy(x):
        return offset + scale * 0.5 * ((x - center) ** 2).sum()

    return energy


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
        blocks=[
            _quadratic(3.0),
            _quadratic(0.0, scale=1.0e4),
            _rosenbrock,
        ],
        starts=[
            torch.randn(6, generator=gen, dtype=torch.float64),
            torch.randn(6, generator=gen, dtype=torch.float64),
            torch.full((8,), -1.2, dtype=torch.float64),
        ],
        device=device,
    )


def test_segmented_min_matches_one_block_at_a_time(torch_device):
    """The headline invariant: a stack minimizes exactly as its blocks do alone."""
    problem = _mixed_curvature(torch_device)
    kwargs = dict(lr=1.0, max_iter=50, gradtol=1e-10)

    _, _, together = problem.minimize_together(**kwargs)
    alone = problem.minimize_alone(**kwargs)

    for i, (a, b) in enumerate(zip(together, alone)):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-9, msg=f"block {i}")


def test_unsegmented_min_does_not_match(torch_device):
    """Guard on the premise: one shared step size is what breaks the invariant."""
    problem = _mixed_curvature(torch_device)
    kwargs = dict(lr=1.0, max_iter=50, gradtol=1e-10)

    _, _, together = problem.minimize_together(segmented=False, **kwargs)
    alone = problem.minimize_alone(**kwargs)

    worst = max(float((a - b).abs().max()) for a, b in zip(together, alone))
    assert worst > 1e-3, worst


def test_constant_energy_offset_does_not_change_where_a_block_stops(torch_device):
    """Convergence must not depend on a constant part of the objective.

    A kinematic minimization carries bond and angle energies it cannot change,
    which used to enter the relative tolerance and stop the run thousands of
    times too early.
    """

    def problem_with(offset):
        return BlockProblem(
            blocks=[_quadratic(0.0, offset=offset), _rosenbrock],
            starts=[
                torch.ones(8, dtype=torch.float64),
                torch.full((10,), -1.2, dtype=torch.float64),
            ],
            device=torch_device,
        )

    kwargs = dict(lr=1.0, max_iter=300, gradtol=1e-10)
    _, _, plain = problem_with(0.0).minimize_together(**kwargs)
    _, _, offset = problem_with(1.0e8).minimize_together(**kwargs)

    # the offset lives entirely in block 0, so block 1 must be untouched by it
    torch.testing.assert_close(offset[1], plain[1], rtol=1e-6, atol=1e-8)
    assert _rosenbrock(offset[1]) < 1e-4, _rosenbrock(offset[1])


def test_energy_converged_block_stops_where_it_would_alone(torch_device):
    """A block must not keep moving while a slower stack-mate finishes."""
    problem = BlockProblem(
        blocks=[_quadratic(0.0, offset=1.0e8), _rosenbrock],
        starts=[
            torch.ones(8, dtype=torch.float64),
            torch.full((10,), -1.2, dtype=torch.float64),
        ],
        device=torch_device,
    )
    kwargs = dict(lr=1.0, max_iter=50, gradtol=0.0)
    together = problem.minimize_together(**kwargs)[2]
    alone = problem.minimize_alone(**kwargs)

    for i, (in_stack, by_itself) in enumerate(zip(together, alone)):
        torch.testing.assert_close(
            in_stack, by_itself, rtol=1e-8, atol=1e-9, msg=f"block {i}"
        )


def test_noise_floor_stops_before_grinding_on_noise(torch_device):
    """The floor scales with |f|, so a huge objective stops at a coarser dE."""
    coarse = BlockProblem(
        blocks=[_quadratic(0.0, offset=1.0e8)],
        starts=[torch.ones(8, dtype=torch.float64)],
        device=torch_device,
    )
    fine = BlockProblem(
        blocks=[_quadratic(0.0)],
        starts=[torch.ones(8, dtype=torch.float64)],
        device=torch_device,
    )
    kwargs = dict(lr=1.0, max_iter=300, gradtol=0.0, rtol=0.0, atol=0.0)

    coarse_opt, coarse_x, _ = coarse.minimize_together(**kwargs)
    fine_opt, fine_x, _ = fine.minimize_together(**kwargs)

    # both stop on the floor rather than at max_iter, and the offset objective
    # stops first because 100 * eps * 1e8 is a much larger absolute change
    assert coarse_opt.state[coarse_x]["n_iter"] < 300
    assert coarse_opt.state[coarse_x]["n_iter"] <= fine_opt.state[fine_x]["n_iter"]


def test_gradtol_does_not_freeze_nonstationary_segment(torch_device):
    """The gradient criterion alone must not freeze a large-gradient segment."""
    problem = BlockProblem(
        blocks=[_quadratic(0.0), _rosenbrock],
        starts=[
            torch.ones(4, dtype=torch.float64),
            torch.full((8,), -1.2, dtype=torch.float64),
        ],
        device=torch_device,
    )
    optimizer, x, _ = problem.minimize_together(
        lr=1.0,
        max_iter=20,
        gradtol=1e-8,
        # Isolate the gradient criterion tested here. Energy convergence is
        # independently covered by test_energy_converged_block_stops_where_it_would_alone.
        rtol=0.0,
        atol=0.0,
    )

    # the quadratic block reaches its minimum; the rosenbrock valley does not
    grads = torch.split(x.grad.detach(), problem.sizes)
    assert grads[0].abs().max() <= 1e-8, grads[0]
    assert grads[1].abs().max() > 1.0, grads[1]
    assert optimizer.state[x]["converged"].tolist() == [True, False]


def test_failed_line_search_retires_only_that_segment(torch_device):
    """A segment whose line search cannot succeed is retired, not retried forever.

    Its objective reports a downhill gradient but never changes value, so no step
    is ever accepted; it backtracks to the floor and fails every time it is
    asked. Retiring it after one restart keeps it from spending a full
    backtracking sweep per iteration for the rest of the run.
    """
    problem = BlockProblem(
        blocks=[_inconsistent, _rosenbrock],
        starts=[
            torch.ones(4, dtype=torch.float64),
            torch.full((8,), -1.2, dtype=torch.float64),
        ],
        device=torch_device,
    )
    optimizer, x, finals = problem.minimize_together(lr=1.0, max_iter=50, gradtol=1e-10)
    state = optimizer.state[x]

    assert state["stalled"].tolist() == [True, False]
    # a failing segment costs a full backtracking sweep (~20 evals); once retired
    # the per-iteration cost is the healthy segment's alone
    assert state["func_evals"] < 4 * state["n_iter"], state["func_evals"]
    # and the healthy segment still reaches the minimum it reaches alone
    alone = problem.minimize_alone(lr=1.0, max_iter=50, gradtol=1e-10)
    torch.testing.assert_close(finals[1], alone[1], rtol=1e-8, atol=1e-9)


def test_gradtol_uses_gradient_magnitude(torch_device):
    """A large negative gradient component must not read as converged."""
    # minimum at x = 10, so the gradient at the start is large and negative
    start = torch.zeros(4, dtype=torch.float64, device=torch_device)

    def run(**kwargs):
        x = torch.nn.Parameter(start.clone())
        optimizer = LBFGS_Armijo([x], lr=1.0, max_iter=50, gradtol=1.0, **kwargs)

        def closure():
            optimizer.zero_grad()
            E = ((x - 10.0) ** 2).sum()
            E.backward()
            return E

        optimizer.step(closure)
        return x.detach().clone()

    segment_ids = torch.zeros(4, dtype=torch.int64, device=torch_device)
    for minimized in (run(), run(segment_ids=segment_ids)):
        torch.testing.assert_close(
            minimized, torch.full_like(minimized, 10.0), rtol=1e-6, atol=1e-6
        )


def test_stack_size_does_not_change_a_block(torch_device):
    """One block alone must follow the path it follows in a stack.

    Everything the optimizer decides -- step size, history, convergence -- has
    to be per segment for this to hold, including when there is only one. Not
    bit-identical: batched reductions tile differently for one segment than for
    four, and a rosenbrock valley amplifies the last bits.
    """
    start = torch.full((8,), -1.2, dtype=torch.float64, device=torch_device)
    kwargs = dict(lr=1.0, max_iter=60, gradtol=1e-10)

    def run(n_copies):
        problem = BlockProblem(
            blocks=[_rosenbrock] * n_copies,
            starts=[start.clone() for _ in range(n_copies)],
            device=torch_device,
        )
        return problem.minimize_together(**kwargs)[2]

    alone = run(1)[0]
    for i, in_stack in enumerate(run(4)):
        torch.testing.assert_close(
            in_stack, alone, rtol=1e-8, atol=1e-9, msg=f"copy {i}"
        )


def test_mixed_stack_does_not_change_a_block(torch_device):
    """Nor may the *other* blocks in the stack change where a block lands."""
    kwargs = dict(lr=1.0, max_iter=60, gradtol=1e-10)
    start = torch.full((8,), -1.2, dtype=torch.float64, device=torch_device)

    alone = BlockProblem([_rosenbrock], [start.clone()], torch_device)
    mixed = BlockProblem(
        [_quadratic(0.0, scale=1.0e4, offset=1.0e8), _rosenbrock],
        [torch.ones(6, dtype=torch.float64), start.clone()],
        torch_device,
    )
    torch.testing.assert_close(
        mixed.minimize_together(**kwargs)[2][1],
        alone.minimize_together(**kwargs)[2][0],
        rtol=1e-8,
        atol=1e-9,
    )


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
    import types

    p = torch.nn.Parameter(torch.zeros((1,), device=torch_device, dtype=torch.float32))
    opt = LBFGS_Armijo([p], rtol=0.0, atol=0.0, gradtol=None, patience=1)
    smallest = float(
        torch.nextafter(
            torch.tensor(0.0, dtype=torch.float32),
            torch.tensor(1.0, dtype=torch.float32),
        ).item()
    )
    ctx = types.SimpleNamespace(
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

    # End-to-end optimization starting at subnormal loss x^2 = 1e-40 with atol=0.0, rtol=0.0.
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
