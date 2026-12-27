import weakref
from copy import deepcopy

import torch
import pytest

from tmol.optimization._lbfgs_armijo import LBFGS_Armijo


def test_lbfgs_releases_closure_after_step(torch_device):
    x = torch.nn.Parameter(torch.tensor([2.0, -3.0], device=torch_device))
    optimizer = LBFGS_Armijo([x], max_iter=3)
    optimizer_ref = weakref.ref(optimizer)

    class Closure:
        def __call__(self):
            optimizer_ref().zero_grad()
            loss = x.square().sum()
            loss.backward()
            return loss

    closure = Closure()
    closure_ref = weakref.ref(closure)
    optimizer.step(closure)
    del closure
    assert closure_ref() is None
    del optimizer
    assert optimizer_ref() is None


class SimpleLJScore:
    def __init__(self, r_m=1.0, epsilon=1.0):
        self.r_m = r_m
        self.epsilon = epsilon

    def __call__(self, coords):
        N = coords.shape[0]
        row, col = torch.tril_indices(N, N, offset=-1)
        deltas = coords[row] - coords[col]
        dist = torch.norm(deltas, 2, -1)
        fd = self.r_m / dist

        fd2 = fd * fd
        fd6 = fd2 * fd2 * fd2
        fd12 = fd6 * fd6
        self.lj = self.epsilon * (fd12 - 3 * fd6)

        self.total_score = 2 * torch.sum(self.lj)

        return self


def _run_counted_quadratic(value_only_line_search=None, *, max_iter=6):
    x = torch.tensor([8.0, -3.0], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([1.0, 2.0], dtype=x.dtype)
    kwargs = dict(
        lr=1.0,
        max_iter=max_iter,
        rtol=1.0e-8,
        atol=1.0e-8,
        gradtol=1.0e-12,
        history_size=4,
    )
    if value_only_line_search is not None:
        kwargs["value_only_line_search"] = value_only_line_search
    optimizer = LBFGS_Armijo([x], **kwargs)
    full_history = []
    value_history = []

    def energy():
        return torch.sum((x - target) ** 2)

    def closure():
        optimizer.zero_grad()
        loss = energy()
        loss.backward()
        full_history.append(loss.detach().clone())
        return loss

    def value_only_closure():
        with torch.no_grad():
            loss = energy()
        assert not loss.requires_grad
        value_history.append(loss.detach().clone())
        return loss

    if value_only_line_search:
        optimizer.step(closure, value_only_closure)
    else:
        optimizer.step(closure)
    state = optimizer.state[x]
    state_snapshot = {
        key: value.detach().clone() if torch.is_tensor(value) else value
        for key, value in state.items()
        if key
        in (
            "func_evals",
            "n_iter",
            "t",
            "history_start",
            "history_count",
            "prev_flat_grad",
            "prev_loss_vec",
            "x_ref",
            "old_dirs_mat",
            "old_stps_mat",
        )
    }
    return (
        x.detach().clone(),
        x.grad.detach().clone(),
        tuple(full_history),
        tuple(value_history),
        state_snapshot,
    )


def _assert_counted_runs_equal(actual, expected):
    for actual_value, expected_value in zip(actual[:-1], expected[:-1]):
        if torch.is_tensor(actual_value):
            assert torch.equal(actual_value, expected_value)
        else:
            assert len(actual_value) == len(expected_value)
            assert all(
                torch.equal(actual_item, expected_item)
                for actual_item, expected_item in zip(actual_value, expected_value)
            )
    assert actual[-1].keys() == expected[-1].keys()
    for key in actual[-1]:
        actual_value = actual[-1][key]
        expected_value = expected[-1][key]
        if key in ("old_dirs_mat", "old_stps_mat"):
            # Only populated history slots are initialized and consumed.
            actual_value = actual_value[: actual[-1]["history_count"]]
            expected_value = expected_value[: expected[-1]["history_count"]]
        if torch.is_tensor(actual_value):
            assert torch.equal(actual_value, expected_value), key
        else:
            assert actual_value == expected_value, key


def test_full_gradient_trial_default_matches_explicit_false_bit_exactly():
    _assert_counted_runs_equal(
        _run_counted_quadratic(None),
        _run_counted_quadratic(False),
    )


def test_value_only_trials_refresh_gradient_and_are_self_deterministic():
    first = _run_counted_quadratic(True)
    second = _run_counted_quadratic(True)
    _assert_counted_runs_equal(first, second)

    x, gradient, full_history, value_history, state = first
    assert len(full_history) == state["n_iter"] + 1
    assert len(value_history) > 0
    standard = _run_counted_quadratic(False)
    assert len(full_history) < len(standard[2])
    assert state["func_evals"] == len(full_history) + len(value_history)
    # Both evaluators implement the same objective: accepted minima and
    # gradients must agree, in addition to value-only self-determinism.
    torch.testing.assert_close(x, standard[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(gradient, standard[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(full_history[-1], standard[2][-1], rtol=0.0, atol=0.0)
    target = torch.tensor([1.0, 2.0], dtype=x.dtype)
    torch.testing.assert_close(gradient, 2 * (x - target))


def test_value_only_line_search_requires_value_closure():
    x = torch.zeros(1, requires_grad=True)
    optimizer = LBFGS_Armijo([x], value_only_line_search=True)

    with pytest.raises(ValueError, match="value_only_closure is required"):
        optimizer.step(lambda: x.sum())


@pytest.mark.parametrize("max_iter", [1, 2])
def test_value_only_matches_standard_at_accepted_iteration_prefix(max_iter):
    standard = _run_counted_quadratic(False, max_iter=max_iter)
    value_only = _run_counted_quadratic(True, max_iter=max_iter)
    for actual, expected in zip(value_only[:2], standard[:2]):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(value_only[2][-1], standard[2][-1], rtol=0.0, atol=0.0)
    x, gradient = value_only[:2]
    torch.testing.assert_close(gradient, 2 * (x - x.new_tensor([1.0, 2.0])))


def test_lbfgs_requires_one_parameter_tensor():
    x = torch.nn.Parameter(torch.zeros(1))
    y = torch.nn.Parameter(torch.zeros(1))

    with pytest.raises(ValueError, match="exactly one parameter tensor"):
        LBFGS_Armijo([x, y])


def test_lbfgs_accepts_one_named_parameter():
    x = torch.nn.Parameter(torch.zeros(1))

    optimizer = LBFGS_Armijo([("x", x)])

    assert optimizer.param_groups[0]["params"][0] is x
    assert optimizer.param_groups[0]["param_names"] == ["x"]


def test_lbfgs_preserves_positional_arguments():
    x = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    segments = torch.tensor([0, 1])
    optimizer = LBFGS_Armijo(
        [x],
        0.5,
        3,
        1e-5,
        1e-6,
        1e-3,
        4,
        1e-9,
        False,
        segments,
        True,
        patience=2,
    )
    group = optimizer.param_groups[0]
    assert (group["lr"], group["max_iter"], group["history_size"]) == (0.5, 3, 4)
    assert (group["rtol"], group["atol"], group["gradtol"]) == (1e-5, 1e-6, 1e-3)
    assert group["patience"] == 2 and group["fixed_iterations"] is True
    assert optimizer._minstep == 1e-9 and optimizer.verbose is False
    assert optimizer._n_segments == 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rtol,atol", [(None, None), (0.0, None), (None, 0.0)])
def test_lbfgs_resumes_checkpoint_before_patience(dtype, rtol, atol):
    """Legacy None tolerances and one-step stopping survive a checkpoint load."""
    tolerance = float(torch.finfo(dtype).eps ** 0.5)
    x = torch.nn.Parameter(torch.tensor([3.0, -2.0, 1.0], dtype=dtype))
    optimizer = LBFGS_Armijo(
        [x],
        max_iter=1,
        history_size=1,
        gradtol=0.0,
        patience=1,
        rtol=tolerance if rtol is None else rtol,
        atol=tolerance if atol is None else atol,
    )

    def step(opt, param):
        def closure():
            opt.zero_grad()
            loss = (param.square() * param.new_tensor([1.0, 10.0, 100.0])).sum()
            loss.backward()
            return loss

        opt.step(closure)

    step(optimizer, x)
    checkpoint = deepcopy(optimizer.state_dict())
    # Recreate the old serialized schema after a real unfinished trajectory.
    group = checkpoint["param_groups"][0]
    del group["patience"]
    group.update(rtol=rtol, atol=atol)
    for state in checkpoint["state"].values():
        del state["small_steps"]
    resumed_x = torch.nn.Parameter(x.detach().clone())
    resumed = LBFGS_Armijo([resumed_x])
    resumed.load_state_dict(checkpoint)
    loaded = resumed.param_groups[0]
    assert loaded["patience"] == 1
    for name in ("rtol", "atol"):
        assert loaded[name] == optimizer.param_groups[0][name]
    # Loading must not rewrite the caller's checkpoint or the new defaults.
    assert "patience" not in checkpoint["param_groups"][0]
    assert resumed.defaults["patience"] == 5
    step(optimizer, x)
    step(resumed, resumed_x)
    torch.testing.assert_close(resumed_x, x)
    assert resumed.state[resumed_x]["n_iter"] == optimizer.state[x]["n_iter"]


def test_lbfgs_new_checkpoint_keeps_disabled_tolerances():
    x = torch.nn.Parameter(torch.ones(1))
    saved = LBFGS_Armijo([x], rtol=None, atol=None, gradtol=None, patience=7)
    resumed = LBFGS_Armijo([torch.nn.Parameter(torch.ones(1))])
    resumed.load_state_dict(saved.state_dict())
    group = resumed.param_groups[0]
    assert group["patience"] == 7
    assert all(group[name] is None for name in ("rtol", "atol", "gradtol"))


def test_lbfgs_zero_grad_supports_both_reset_modes():
    x = torch.nn.Parameter(torch.ones(2))
    optimizer = LBFGS_Armijo([x])

    x.sum().backward()
    optimizer.zero_grad(set_to_none=False)
    torch.testing.assert_close(x.grad, torch.zeros_like(x))

    x.sum().backward()
    optimizer.zero_grad()
    assert x.grad is None


def test_lbfgs_armijo():
    dtype = torch.float
    device = torch.device("cpu")

    Natoms = 100
    x = torch.randn(Natoms, 3, device=device, dtype=dtype, requires_grad=True)
    scorefunc = SimpleLJScore(r_m=1.0, epsilon=1.0)

    optimizer = LBFGS_Armijo([x], lr=1.0, rtol=1e-2, gradtol=1e-2)

    def closure():
        optimizer.zero_grad()
        E = scorefunc(10 * x)
        E.total_score.backward()
        return E.total_score

    score_start = closure()
    optimizer.step(closure)
    score_stop = closure()

    assert score_start > score_stop


def test_large_negative_gradient_does_not_converge():
    x = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = LBFGS_Armijo([x], max_iter=2, rtol=1e-6, atol=1e-6, gradtol=1.0)

    def closure():
        optimizer.zero_grad()
        loss = -10 * x.sum()
        loss.backward()
        return loss

    optimizer.step(closure)

    assert optimizer.state[x]["n_iter"] == 2
    torch.testing.assert_close(x.grad, torch.tensor([-10.0], dtype=x.dtype))


def test_short_run_allocates_only_reachable_history():
    x = torch.nn.Parameter(torch.tensor([3.0, -2.0]))
    optimizer = LBFGS_Armijo(
        [x], max_iter=3, history_size=128, rtol=0.0, atol=0.0, gradtol=0.0
    )

    def closure():
        optimizer.zero_grad()
        loss = (x * x).sum()
        loss.backward()
        return loss

    optimizer.step(closure)

    assert optimizer.state[x]["old_dirs_mat"].shape[0] == 2
    assert optimizer.state[x]["old_stps_mat"].shape[0] == 2


@pytest.mark.parametrize("resume", [False, True])
def test_short_steps_preserve_reachable_history(torch_device, resume):
    def run(schedule):
        x = torch.nn.Parameter(
            torch.tensor([3.0, -2.0, 1.0], dtype=torch.float64, device=torch_device)
        )
        weights = x.new_tensor([0.25, 1.5, 3.0])
        opt = LBFGS_Armijo([x], history_size=8, fixed_iterations=True)

        def closure():
            opt.zero_grad()
            loss = (weights * x.square()).sum()
            loss.backward()
            return loss

        for i, steps in enumerate(schedule):
            if resume and i:
                state = opt.state_dict()
                opt = LBFGS_Armijo([x])
                opt.load_state_dict(state)
            opt.param_groups[0]["max_iter"] = steps
            opt.step(closure)
        return x.detach()

    expected = run([6])
    torch.testing.assert_close(run([2, 4]), expected)
    torch.testing.assert_close(run([2, 2, 2]), expected)


def test_reset_reuses_scratch_and_restarts_trajectory():
    initial = torch.tensor([3.0, -2.0])
    x = torch.nn.Parameter(initial.clone())
    optimizer = LBFGS_Armijo([x], max_iter=3, rtol=0.0, atol=0.0, gradtol=0.0)

    def closure():
        optimizer.zero_grad()
        loss = (x * x).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    first = x.detach().clone()
    history_ptr = optimizer.state[x]["old_dirs_mat"].data_ptr()
    with torch.no_grad():
        x.copy_(initial)
    optimizer.reset()
    optimizer.step(closure)

    torch.testing.assert_close(x, first)
    assert optimizer.state[x]["old_dirs_mat"].data_ptr() == history_ptr


def test_fixed_iterations_skips_early_convergence():
    x = torch.nn.Parameter(torch.zeros(2))
    optimizer = LBFGS_Armijo([x], max_iter=4, fixed_iterations=True)

    def closure():
        optimizer.zero_grad()
        loss = (x * x).sum()
        loss.backward()
        return loss

    optimizer.step(closure)

    assert optimizer.state[x]["n_iter"] == 4


def test_default_tolerances_do_not_stop_a_descending_run():
    """Many small gradients can still mean a large energy drop.

    Guards LBFGS_Armijo's defaults in optimization/_lbfgs_armijo.py, which had
    gradtol=1.0: a segment with max |dE/dx| <= 1 was converged however much
    energy each iteration still removed.
    """
    x = torch.nn.Parameter(torch.zeros(10000, dtype=torch.float64))
    optimizer = LBFGS_Armijo([x], max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = 0.25 * ((x - 1.0) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)

    torch.testing.assert_close(x.detach(), torch.ones_like(x), rtol=0, atol=1e-3)


@pytest.mark.parametrize("patience", [1, 3, 5])
def test_convergence_needs_patience_small_iterations(patience):
    """A segment converges only after patience consecutive small iterations.

    Guards _check_segment_convergence in optimization/_lbfgs_armijo.py, which
    stopped on the first iteration whose energy change was under atol or rtol.
    """
    x = torch.nn.Parameter(torch.tensor([3.0, -2.0, 1.0], dtype=torch.float64))
    scale = torch.tensor([1.0, 10.0, 100.0], dtype=torch.float64)
    # every iteration counts as small
    optimizer = LBFGS_Armijo([x], max_iter=50, atol=1e9, patience=patience)

    def closure():
        optimizer.zero_grad()
        loss = ((x * scale) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)

    assert optimizer.state[x]["n_iter"] == patience


@pytest.mark.parametrize("bad_idx", [32, 100, 257])
def test_nan_gradient_does_not_falsely_converge(torch_device, bad_idx):
    """A NaN gradient entry in any warp or loop stride must not trigger convergence."""
    x = torch.nn.Parameter(
        torch.zeros((1, 300), device=torch_device, dtype=torch.float32)
    )
    optimizer = LBFGS_Armijo([x], max_iter=2, gradtol=1e-3, atol=None, rtol=None)

    def closure():
        optimizer.zero_grad()
        loss = torch.zeros((1,), device=torch_device, dtype=torch.float32)
        grad = torch.zeros_like(x)
        grad[0, bad_idx] = float("nan")
        x.grad = grad
        return loss

    optimizer.step(closure)
    assert not bool(optimizer.state[x]["converged"].any())


def test_rtol_convergence_avoids_premature_float32_scaling_cancellation(torch_device):
    """Normal-magnitude float32 losses near rtol must not prematurely converge due to prescaling."""
    import types

    p = torch.nn.Parameter(torch.zeros((1,), device=torch_device, dtype=torch.float32))
    opt = LBFGS_Armijo([p], rtol=0.01, atol=None, gradtol=None, patience=1)
    ctx = types.SimpleNamespace(
        loss_vec=torch.tensor(
            [1.981386661529541], device=torch_device, dtype=torch.float32
        ),
        prev_loss_vec=torch.tensor(
            [2.001300096511841], device=torch_device, dtype=torch.float32
        ),
        flat_grad=torch.tensor([1.0], device=torch_device, dtype=torch.float32),
        small_steps=torch.zeros((1,), device=torch_device, dtype=torch.int64),
        converged=torch.zeros((1,), device=torch_device, dtype=torch.bool),
        stalled=torch.zeros((1,), device=torch_device, dtype=torch.bool),
        needs_reset=torch.zeros((1,), device=torch_device, dtype=torch.bool),
        atol=None,
        rtol=0.01,
        gradtol=None,
        patience=1,
    )
    opt._update_convergence(ctx)
    assert not bool(ctx.converged.item())


@pytest.mark.xfail(reason="sparse tensor _copy failure in torch 1.6")
def test_lbfgs_armijo_sparse():
    indices = torch.LongTensor([[0, 0, 1], [0, 1, 1]])
    values = torch.FloatTensor([2, 3, 4])
    sizes = [2, 2]
    a = torch.sparse_coo_tensor(indices, values, sizes, requires_grad=True)

    optimizer = LBFGS_Armijo([a], lr=0.1, rtol=1e-8, atol=1e-8, gradtol=1e-8)

    def closure():
        optimizer.zero_grad()
        E = (a.coalesce().values().sum()) ** 2
        E.backward()
        return E

    score_start = closure()
    optimizer.step(closure)
    score_stop = closure()

    assert score_start > score_stop


def test_lbfgs_armijo_short_history():
    dtype = torch.float
    device = torch.device("cpu")

    Natoms = 20
    x = torch.randn(Natoms, 3, device=device, dtype=dtype, requires_grad=True)
    scorefunc = SimpleLJScore(r_m=1.0, epsilon=1.0)

    optimizer = LBFGS_Armijo([x], lr=1.0, rtol=1e-2, gradtol=1e-2, history_size=2)

    def closure():
        optimizer.zero_grad()
        E = scorefunc(10 * x)
        E.total_score.backward()
        return E.total_score

    score_start = closure()
    optimizer.step(closure)
    score_stop = closure()

    assert score_start > score_stop


@pytest.mark.parametrize("first_segment_size", [6, 7])
def test_lbfgs_armijo_wrapped_segment_histories(torch_device, first_segment_size):
    x = torch.nn.Parameter(
        torch.linspace(-2, 2, 12, dtype=torch.float64, device=torch_device)
    )
    segment_ids = torch.tensor(
        [0] * first_segment_size + [1] * (12 - first_segment_size), device=torch_device
    )
    curvature = torch.tensor(
        [1, 2, 4, 8, 1, 2, 4, 8, 4, 2, 1, 8],
        dtype=x.dtype,
        device=torch_device,
    )
    optimizer = LBFGS_Armijo(
        [x],
        segment_ids=segment_ids,
        history_size=2,
        max_iter=80,
        rtol=0,
        atol=0,
        gradtol=1e-8,
    )

    def closure():
        optimizer.zero_grad()
        terms = curvature * (x - 1).square()
        energies = torch.stack(
            (terms[:first_segment_size].sum(), terms[first_segment_size:].sum())
        )
        energies.sum().backward()
        return energies

    optimizer.step(closure)
    assert optimizer.state[x]["n_iter"] > 4
    torch.testing.assert_close(x, torch.ones_like(x), atol=1e-6, rtol=0)


def test_lbfgs_armijo_huge_loss_convergence_no_overflow(torch_device):
    """Relative tolerance check on ~1e38 float32 losses must not overflow to Inf/NaN."""
    seg_ids = torch.zeros(2, dtype=torch.int64, device=torch_device)

    x = torch.nn.Parameter(
        torch.tensor([1.0, 2.0], dtype=torch.float32, device=torch_device)
    )
    optimizer = LBFGS_Armijo(
        [x],
        max_iter=3,
        rtol=1e-3,
        atol=None,
        gradtol=None,
        patience=1,
        lr=1.0,
        segment_ids=seg_ids,
    )
    drop_losses = iter([2.4e38, 2.2e38, 2.0e38, 1.8e38, 1.6e38, 1.4e38])

    def drop_closure():
        optimizer.zero_grad()
        val = next(drop_losses, 1.2e38)
        x.grad = torch.ones_like(x)
        return torch.tensor([val], dtype=torch.float32, device=torch_device)

    optimizer.step(drop_closure)
    assert torch.isfinite(x).all()
    assert not bool(optimizer.state[x]["converged"].any())

    x2 = torch.nn.Parameter(
        torch.tensor([1.0, 2.0], dtype=torch.float32, device=torch_device)
    )
    opt2 = LBFGS_Armijo(
        [x2],
        max_iter=5,
        rtol=1e-3,
        atol=None,
        gradtol=None,
        patience=2,
        lr=1.0,
        segment_ids=seg_ids,
    )
    small_drop_losses = iter([2.0e38, 1.9998e38, 1.9996e38, 1.9994e38, 1.9992e38])

    def flat_closure():
        opt2.zero_grad()
        val = next(small_drop_losses, 1.9990e38)
        x2.grad = torch.ones_like(x2)
        return torch.tensor([val], dtype=torch.float32, device=torch_device)

    opt2.step(flat_closure)
    assert torch.isfinite(x2).all()
    assert bool(opt2.state[x2]["converged"].all())
    assert opt2.state[x2]["n_iter"] == 2

    x3 = torch.nn.Parameter(
        torch.tensor([1.0, 2.0], dtype=torch.float32, device=torch_device)
    )
    opt3 = LBFGS_Armijo(
        [x3],
        max_iter=2,
        rtol=1e-2,
        atol=None,
        gradtol=None,
        patience=1,
        lr=1.0,
        segment_ids=seg_ids,
    )
    borderline_losses = iter(
        [4.0591188297280775e31, 4.0187295852354084e31, 3.978742289383054e31]
    )

    def borderline_closure():
        opt3.zero_grad()
        val = next(borderline_losses, 3.93e31)
        x3.grad = torch.ones_like(x3)
        return torch.tensor([val], dtype=torch.float32, device=torch_device)

    opt3.step(borderline_closure)
    assert not bool(opt3.state[x3]["converged"].any())


def test_lbfgs_op3_requires_contiguous_flat_grad():
    """lbfgs_op(3) writes back into flat_grad and must reject non-contiguous buffers."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for lbfgs_op(3)")
    from tmol._load_ext import _load_bridge

    bridge = _load_bridge()
    dev = torch.device("cuda")
    P, N = 1, 4
    args = [
        torch.zeros((P, N), dtype=torch.float32, device=dev),  # x
        torch.zeros((P, N), dtype=torch.float32, device=dev),  # x_backup
        torch.zeros((P, N), dtype=torch.float32, device=dev),  # d
        torch.zeros((P, N * 2), dtype=torch.float32, device=dev)[
            :, ::2
        ],  # non-contig flat_grad
        torch.zeros((P, N), dtype=torch.float32, device=dev),  # grad_accepted
        torch.zeros((P,), dtype=torch.float32, device=dev),  # phi_eval
        torch.zeros((8 * P,), dtype=torch.float32, device=dev),  # ls_scalars
        torch.zeros((P,), dtype=torch.int64, device=dev),  # status
        torch.zeros((4 * P,), dtype=torch.bool, device=dev),  # ls_bools
        torch.zeros((P,), dtype=torch.float32, device=dev),  # t
        torch.zeros((P,), dtype=torch.bool, device=dev),  # converged
        torch.zeros((P,), dtype=torch.bool, device=dev),  # stalled
        torch.zeros((P,), dtype=torch.bool, device=dev),  # needs_reset
        torch.zeros((P,), dtype=torch.bool, device=dev),  # was_reset
        torch.zeros((P,), dtype=torch.int64, device=dev),  # small_steps
        torch.zeros((7,), dtype=torch.int32, device=dev),  # hist_meta
        torch.zeros((10,), dtype=torch.float64, device=dev),  # params
    ]
    with pytest.raises(RuntimeError, match="contiguous"):
        bridge.lbfgs_op(3, args, 0, 0)


def test_lbfgs_op1_readonly_y_grad_and_latency(torch_device):
    """lbfgs_op(1) treats y as read-only for autograd/version tracking and stays fast."""
    import time

    from tmol._load_ext import _load_bridge

    bridge = _load_bridge()
    P, M_cap, N = 1, 1, 16384
    old_dirs_slot = torch.zeros((P, N), dtype=torch.float32, device=torch_device)
    old_stps_slot = torch.zeros((P, N), dtype=torch.float32, device=torch_device)
    Y = torch.zeros((P, M_cap, N), dtype=torch.float64, device=torch_device)
    S = torch.zeros((P, M_cap, N), dtype=torch.float64, device=torch_device)
    SY = torch.zeros((P, M_cap, M_cap), dtype=torch.float64, device=torch_device)
    x_ref = torch.zeros((P, N), dtype=torch.float32, device=torch_device)
    y_base = torch.ones((P, N), dtype=torch.float32, device=torch_device)
    y_base.requires_grad_(True)
    y = y_base * 2.0
    s = torch.ones((P, N), dtype=torch.float32, device=torch_device)
    x = torch.ones((P, N), dtype=torch.float32, device=torch_device)
    keep = torch.empty((0,), dtype=torch.bool, device=torch_device)
    args = [old_dirs_slot, old_stps_slot, Y, S, SY, x_ref, y, s, x, keep]

    # Allowed under grad enabled because y (slot 6) is read-only.
    bridge.lbfgs_op(1, args, 0, 1)

    # Under no_grad, y's version counter must not advance so saved backward succeeds.
    loss = y.square().sum()
    v_y = y._version
    v_dirs = old_dirs_slot._version
    with torch.no_grad():
        bridge.lbfgs_op(1, args, 0, 1)
    assert y._version == v_y
    assert old_dirs_slot._version == v_dirs + 1
    loss.backward()
    torch.testing.assert_close(y_base.grad, torch.full_like(y_base, 8.0))

    # Latency check: P=1, N=16384, history=1 must execute well below 5 ms.
    y_ro = y.detach()
    fast_args = [old_dirs_slot, old_stps_slot, Y, S, SY, x_ref, y_ro, s, x, keep]
    for _ in range(3):
        bridge.lbfgs_op(1, fast_args, 0, 1)
    if torch_device.type == "cuda":
        torch.cuda.synchronize(torch_device)
    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        bridge.lbfgs_op(1, fast_args, 0, 1)
    if torch_device.type == "cuda":
        torch.cuda.synchronize(torch_device)
    elapsed = (time.perf_counter() - t0) / iters
    assert elapsed < 5e-3, f"lbfgs_op(1) too slow: {elapsed * 1e3:.3f} ms"


def test_lbfgs_op1_rejects_aliased_grad_readonly_y(torch_device):
    """Writable DLPack alias of a grad-tracked read-only y must fail before mutation."""
    from tmol._load_ext import _load_bridge

    bridge = _load_bridge()
    P, M_cap, N = 1, 1, 16
    old_dirs_slot = torch.full((P, N), 3.0, dtype=torch.float32, device=torch_device)
    old_stps_slot = torch.full((P, N), 4.0, dtype=torch.float32, device=torch_device)
    Y = torch.zeros((P, M_cap, N), dtype=torch.float64, device=torch_device)
    S = torch.zeros((P, M_cap, N), dtype=torch.float64, device=torch_device)
    SY = torch.zeros((P, M_cap, M_cap), dtype=torch.float64, device=torch_device)
    y_base = torch.ones((P, N), dtype=torch.float32, device=torch_device)
    y_base.requires_grad_(True)
    y = y_base * 2.0
    loss = y.square().sum()
    x_ref_alias = torch.from_dlpack(y.detach())
    s = torch.ones((P, N), dtype=torch.float32, device=torch_device)
    x = torch.full((P, N), 9.0, dtype=torch.float32, device=torch_device)
    keep = torch.empty((0,), dtype=torch.bool, device=torch_device)
    args = [old_dirs_slot, old_stps_slot, Y, S, SY, x_ref_alias, y, s, x, keep]

    dirs_orig = old_dirs_slot.clone()
    y_orig = y.detach().clone()
    v_dirs = old_dirs_slot._version
    v_x_ref = x_ref_alias._version
    v_y = y._version

    with pytest.raises(RuntimeError, match="aliases"):
        bridge.lbfgs_op(1, args, 0, 1)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="aliases"):
            bridge.lbfgs_op(1, args, 0, 1)

    assert old_dirs_slot._version == v_dirs
    assert x_ref_alias._version == v_x_ref
    assert y._version == v_y
    torch.testing.assert_close(old_dirs_slot, dirs_orig, atol=0, rtol=0)
    torch.testing.assert_close(y.detach(), y_orig, atol=0, rtol=0)
    loss.backward()
    torch.testing.assert_close(y_base.grad, torch.full_like(y_base, 8.0))


def test_lbfgs_op1_rejects_aliased_saved_nograd_readonly_y(torch_device):
    """Writable DLPack alias of a requires_grad=False saved operand must fail before mutation."""
    from tmol._load_ext import _load_bridge

    bridge = _load_bridge()
    P, M_cap, N = 1, 1, 16
    old_dirs_slot = torch.full((P, N), 3.0, dtype=torch.float32, device=torch_device)
    old_stps_slot = torch.full((P, N), 4.0, dtype=torch.float32, device=torch_device)
    Y = torch.zeros((P, M_cap, N), dtype=torch.float64, device=torch_device)
    S = torch.zeros((P, M_cap, N), dtype=torch.float64, device=torch_device)
    SY = torch.zeros((P, M_cap, M_cap), dtype=torch.float64, device=torch_device)
    p = torch.ones((P, N), dtype=torch.float32, device=torch_device, requires_grad=True)
    y = torch.full((P, N), 2.0, dtype=torch.float32, device=torch_device)
    assert not y.requires_grad
    loss = (p * y).sum()
    x_ref_alias = torch.from_dlpack(y)
    s = torch.ones((P, N), dtype=torch.float32, device=torch_device)
    x = torch.full((P, N), 9.0, dtype=torch.float32, device=torch_device)
    keep = torch.empty((0,), dtype=torch.bool, device=torch_device)
    args = [old_dirs_slot, old_stps_slot, Y, S, SY, x_ref_alias, y, s, x, keep]

    dirs_orig = old_dirs_slot.clone()
    v_dirs = old_dirs_slot._version
    v_x_ref = x_ref_alias._version
    v_y = y._version

    with pytest.raises(RuntimeError, match="aliases"):
        bridge.lbfgs_op(1, args, 0, 1)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="aliases"):
            bridge.lbfgs_op(1, args, 0, 1)

    assert old_dirs_slot._version == v_dirs
    assert x_ref_alias._version == v_x_ref
    assert y._version == v_y
    torch.testing.assert_close(old_dirs_slot, dirs_orig, atol=0, rtol=0)
    torch.testing.assert_close(y, torch.full_like(y, 2.0), atol=0, rtol=0)
    loss.backward()
    torch.testing.assert_close(p.grad, torch.full_like(p, 2.0))


@pytest.mark.parametrize("same_wrapper", [False, True])
def test_lbfgs_op1_rejects_inference_mode_dlpack_alias(torch_device, same_wrapper):
    """Inference-mode DLPack aliases of a saved tensor must fail before mutation."""
    from tmol._load_ext import _load_bridge

    bridge = _load_bridge()
    P, M_cap, N = 1, 1, 16
    p = torch.ones((P, N), dtype=torch.float32, device=torch_device, requires_grad=True)
    y = torch.full((P, N), 2.0, dtype=torch.float32, device=torch_device)
    loss = (p * y).sum()
    assert y._version == 0

    with torch.inference_mode():
        old_dirs_slot = torch.full(
            (P, N), 3.0, dtype=torch.float32, device=torch_device
        )
        old_stps_slot = torch.full(
            (P, N), 4.0, dtype=torch.float32, device=torch_device
        )
        Y = torch.zeros((P, M_cap, N), dtype=torch.float64, device=torch_device)
        S = torch.zeros((P, M_cap, N), dtype=torch.float64, device=torch_device)
        SY = torch.zeros((P, M_cap, M_cap), dtype=torch.float64, device=torch_device)
        w = torch.from_dlpack(y)
        ro = w if same_wrapper else torch.from_dlpack(y)
        s = torch.ones((P, N), dtype=torch.float32, device=torch_device)
        x = torch.full((P, N), 9.0, dtype=torch.float32, device=torch_device)
        keep = torch.empty((0,), dtype=torch.bool, device=torch_device)
        args = [old_dirs_slot, old_stps_slot, Y, S, SY, w, ro, s, x, keep]
        dirs_orig = old_dirs_slot.clone()

        with pytest.raises(RuntimeError, match="aliases"):
            bridge.lbfgs_op(1, args, 0, 1)

        torch.testing.assert_close(old_dirs_slot, dirs_orig, atol=0, rtol=0)

    torch.testing.assert_close(y, torch.full_like(y, 2.0), atol=0, rtol=0)
    assert y._version == 0
    loss.backward()
    torch.testing.assert_close(p.grad, torch.full_like(p, 2.0))


def test_lbfgs_op2_converged_stalled_readonly():
    """lbfgs_op(2) reads converged/stalled (slots 15, 16) without bumping their versions."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for lbfgs_op(2)")
    from tmol._load_ext import _load_bridge

    bridge = _load_bridge()
    dev = torch.device("cuda")
    P, M_cap, N = 1, 2, 4
    with torch.inference_mode():
        converged_inf = torch.zeros((P,), dtype=torch.bool, device=dev)
        stalled_inf = torch.zeros((P,), dtype=torch.bool, device=dev)

    def _make_args(converged, stalled):
        hist_meta = torch.zeros((7,), dtype=torch.int32, device=dev)
        hist_meta[2] = -1
        params = torch.tensor(
            [1.0, 1e-12, 0.5, 0.1, 0.8, 1e-5, 1e-5, 1e-5, 1.0, 0.0],
            dtype=torch.float64,
            device=dev,
        )
        return [
            torch.ones((P, N), dtype=torch.float32, device=dev),  # 0 x
            torch.zeros((P, N), dtype=torch.float32, device=dev),  # 1 x_backup
            torch.zeros((P, N), dtype=torch.float32, device=dev),  # 2 x_ref
            torch.ones((P, N), dtype=torch.float32, device=dev),  # 3 flat_grad
            torch.zeros((P, N), dtype=torch.float32, device=dev),  # 4 prev_g
            torch.zeros((P, N), dtype=torch.float32, device=dev),  # 5 d
            torch.zeros((M_cap, P, N), dtype=torch.float32, device=dev),  # 6 old_dirs
            torch.zeros((M_cap, P, N), dtype=torch.float32, device=dev),  # 7 old_stps
            torch.zeros((P, M_cap, N), dtype=torch.float64, device=dev),  # 8 Y
            torch.zeros((P, M_cap, N), dtype=torch.float64, device=dev),  # 9 S
            torch.zeros((P, M_cap, M_cap), dtype=torch.float64, device=dev),  # 10 SY
            torch.zeros((P, N), dtype=torch.float64, device=dev),  # 11 q_buf
            torch.zeros((P * 8 * M_cap * M_cap,), dtype=torch.float64, device=dev),
            torch.ones((P,), dtype=torch.float32, device=dev),  # 13 t
            torch.zeros((8, P), dtype=torch.float32, device=dev),  # 14 ls_scalars
            converged,  # 15 converged (read-only)
            stalled,  # 16 stalled (read-only)
            torch.zeros((P,), dtype=torch.bool, device=dev),  # 17 needs_reset
            torch.zeros((P,), dtype=torch.bool, device=dev),  # 18 was_reset
            torch.zeros((4, P), dtype=torch.bool, device=dev),  # 19 ls_bools
            hist_meta,  # 20 hist_meta
            params,  # 21 params
        ]

    converged = torch.zeros((P,), dtype=torch.bool, device=dev)
    stalled = torch.zeros((P,), dtype=torch.bool, device=dev)
    args = _make_args(converged, stalled)
    v_conv = converged._version
    v_stall = stalled._version
    v_d = args[5]._version
    bridge.lbfgs_op(2, args, 0, 0)
    assert converged._version == v_conv
    assert stalled._version == v_stall
    assert args[5]._version == v_d + 1

    # Inference tensors in read-only slots 15 and 16 are allowed outside inference_mode.
    bridge.lbfgs_op(2, _make_args(converged_inf, stalled_inf), 0, 0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("first_segment_size", [2, 3])
@pytest.mark.parametrize("gradtol", [None, 1e-4])
def test_lbfgs_armijo_nan_gradient_preserves_coords_and_convergence(
    torch_device, dtype, first_segment_size, gradtol
):
    total = 4
    start = torch.tensor([3.0, -2.0, 1.5, -0.5], dtype=dtype, device=torch_device)
    x = torch.nn.Parameter(start.clone())
    segment_ids = torch.tensor(
        [0] * first_segment_size + [1] * (total - first_segment_size),
        device=torch_device,
    )
    opt_kwargs = dict(max_iter=20, rtol=1e-4, atol=1e-4, segment_ids=segment_ids)
    if gradtol is not None:
        opt_kwargs["gradtol"] = gradtol
    optimizer = LBFGS_Armijo([x], **opt_kwargs)

    def closure():
        optimizer.zero_grad()
        sq = x.square()
        loss = torch.stack(
            (sq[:first_segment_size].sum(), sq[first_segment_size:].sum())
        )
        loss.sum().backward()
        x.grad.data[first_segment_size] = float("nan")
        return loss

    optimizer.step(closure)
    assert torch.isfinite(x.data).all()
    torch.testing.assert_close(
        x.data[:first_segment_size],
        torch.zeros(first_segment_size, dtype=dtype, device=torch_device),
        atol=1e-4,
        rtol=0,
    )
    torch.testing.assert_close(
        x.data[first_segment_size:],
        start[first_segment_size:],
        atol=0,
        rtol=0,
    )
    assert optimizer.state[x]["converged"].cpu().tolist() == [True, False]

    # Single-segment NaN gradient must also preserve coordinates and stay unconverged.
    x_single = torch.nn.Parameter(start.clone())
    single_kwargs = dict(max_iter=10, rtol=1e-4, atol=1e-4)
    if gradtol is not None:
        single_kwargs["gradtol"] = gradtol
    opt_single = LBFGS_Armijo([x_single], **single_kwargs)

    def single_closure():
        opt_single.zero_grad()
        loss = x_single.square().sum()
        loss.backward()
        x_single.grad.data[0] = float("nan")
        return loss

    opt_single.step(single_closure)
    assert torch.isfinite(x_single.data).all()
    torch.testing.assert_close(x_single.data, start, atol=0, rtol=0)
    assert opt_single.state[x_single]["converged"].cpu().tolist() == [False]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("energy_tol", [(1e-4, 1e-4), (None, None)])
@pytest.mark.parametrize("first_segment_size", [2, 3])
def test_lbfgs_armijo_nan_loss_zero_grad_does_not_converge(
    torch_device, dtype, energy_tol, first_segment_size
):
    rtol, atol = energy_tol
    total = 4
    start = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=dtype, device=torch_device)
    x = torch.nn.Parameter(start.clone())
    segment_ids = torch.tensor(
        [0] * first_segment_size + [1] * (total - first_segment_size),
        device=torch_device,
    )
    optimizer = LBFGS_Armijo(
        [x],
        max_iter=10,
        rtol=rtol,
        atol=atol,
        gradtol=1e-4,
        segment_ids=segment_ids,
    )

    def closure():
        optimizer.zero_grad()
        x.grad = torch.zeros_like(x.data)
        return torch.tensor([0.0, float("nan")], dtype=dtype, device=torch_device)

    optimizer.step(closure)
    assert torch.isfinite(x.data).all()
    assert optimizer.state[x]["converged"].cpu().tolist() == [True, False]

    x_single = torch.nn.Parameter(start.clone())
    opt_single = LBFGS_Armijo(
        [x_single], max_iter=10, rtol=rtol, atol=atol, gradtol=1e-4
    )

    def single_closure():
        opt_single.zero_grad()
        x_single.grad = torch.zeros_like(x_single.data)
        return torch.tensor(float("nan"), dtype=dtype, device=torch_device)

    opt_single.step(single_closure)
    assert torch.isfinite(x_single.data).all()
    assert opt_single.state[x_single]["converged"].cpu().tolist() == [False]


@pytest.mark.parametrize("first_segment_size", [1, 2])
def test_lbfgs_armijo_divergent_exp_rejects_nonfinite_trial(
    torch_device, first_segment_size
):
    x = torch.nn.Parameter(
        torch.tensor([0.85], dtype=torch.float32, device=torch_device)
    )
    optimizer = LBFGS_Armijo([x], max_iter=5)

    def closure():
        optimizer.zero_grad()
        loss = -torch.exp(100.0 * x).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    assert torch.isfinite(x.data).all()
    torch.testing.assert_close(
        x.data,
        torch.tensor([0.85], dtype=torch.float32, device=torch_device),
        atol=0,
        rtol=0,
    )
    assert optimizer.state[x]["converged"].cpu().tolist() == [False]

    # Two-pose run (dense for size=1, ragged for size=2): well-behaved pose 0
    # converges while divergent pose 1 keeps finite coordinates and does not converge.
    start = torch.tensor(
        [2.0] * first_segment_size + [0.85], dtype=torch.float32, device=torch_device
    )
    x_multi = torch.nn.Parameter(start.clone())
    seg_ids = torch.tensor(
        [0] * first_segment_size + [1], dtype=torch.int64, device=torch_device
    )
    opt_multi = LBFGS_Armijo(
        [x_multi], max_iter=20, rtol=1e-4, atol=1e-4, segment_ids=seg_ids
    )

    def multi_closure():
        opt_multi.zero_grad()
        e0 = x_multi[:first_segment_size].square().sum()
        e1 = -torch.exp(100.0 * x_multi[first_segment_size:]).sum()
        loss = torch.stack((e0, e1))
        loss.sum().backward()
        return loss

    opt_multi.step(multi_closure)
    assert torch.isfinite(x_multi.data).all()
    torch.testing.assert_close(
        x_multi.data[:first_segment_size],
        torch.zeros(first_segment_size, dtype=torch.float32, device=torch_device),
        atol=1e-4,
        rtol=0,
    )
    torch.testing.assert_close(
        x_multi.data[first_segment_size:],
        start[first_segment_size:],
        atol=0,
        rtol=0,
    )
    assert opt_multi.state[x_multi]["converged"].cpu().tolist() == [True, False]


@pytest.mark.parametrize("value_only", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_lbfgs_armijo_pickle_roundtrip_preserves_state_and_step(
    torch_device, value_only, ragged
):
    import pickle

    x = torch.nn.Parameter(
        torch.tensor([3.0, -2.0, 4.0, -1.0], dtype=torch.float64, device=torch_device)
    )
    seg = (
        torch.tensor([0, 0, 0, 1], dtype=torch.int64, device=torch_device)
        if ragged
        else None
    )
    opt = LBFGS_Armijo(
        [x],
        max_iter=2,
        minstep=1e-9,
        verbose=False,
        segment_ids=seg,
        value_only_line_search=value_only,
    )

    def make_closures(param):
        def value_only_fn():
            sq = param.square()
            return torch.stack((sq[:3].sum(), sq[3:].sum())) if ragged else sq.sum()

        def closure():
            param.grad = None
            loss = value_only_fn()
            loss.sum().backward()
            return loss

        return closure, value_only_fn

    c1, vc1 = make_closures(x)
    opt.step(c1, value_only_closure=vc1 if value_only else None)

    restored = pickle.loads(pickle.dumps(opt))
    assert restored._minstep == 1e-9
    assert restored.value_only_line_search is value_only
    assert restored._n_segments == (2 if ragged else 1)

    p = restored.param_groups[0]["params"][0]
    c2, vc2 = make_closures(p)
    restored.step(c2, value_only_closure=vc2 if value_only else None)
    assert torch.isfinite(p).all()

    restored.reset()
    restored.param_groups[0]["max_iter"] = 40
    restored.step(c2, value_only_closure=vc2 if value_only else None)
    torch.testing.assert_close(p.data, torch.zeros_like(p), atol=1e-5, rtol=0)

    # Legacy state dict without custom fields still restores safely.
    lp = torch.nn.Parameter(
        torch.tensor([2.0, -1.0], dtype=torch.float64, device=torch_device)
    )
    legacy = LBFGS_Armijo.__new__(LBFGS_Armijo)
    legacy.__setstate__(
        {
            "defaults": dict(opt.defaults),
            "state": {lp: {}},
            "param_groups": [
                {
                    **opt.param_groups[0],
                    "params": [lp],
                }
            ],
        }
    )
    legacy.reset()
    legacy.step(lambda: _simple_quad_step(lp))
    assert torch.isfinite(lp).all()


def _simple_quad_step(param):
    param.grad = None
    loss = param.square().sum()
    loss.backward()
    return loss


@pytest.mark.parametrize(
    "bad_minstep", [None, 0, 0.0, -1e-6, float("nan"), float("inf"), True]
)
def test_lbfgs_armijo_rejects_nonpositive_or_nonfinite_minstep(
    bad_minstep, torch_device
):
    from tmol_core.optimization.setup import validate_settings

    x = torch.nn.Parameter(torch.ones(2, device=torch_device))
    with pytest.raises(ValueError, match="minstep"):
        LBFGS_Armijo([x], minstep=bad_minstep)

    # A group dict entry must not mask an invalid effective constructor minstep.
    group = {
        "lr": 1.0,
        "max_iter": 5,
        "rtol": 1e-4,
        "atol": 1e-4,
        "gradtol": 1e-4,
        "history_size": 5,
        "patience": 1,
        "minstep": 1e-6,
    }
    with pytest.raises(ValueError, match="minstep"):
        validate_settings(group, False, minstep=bad_minstep)


def test_lbfgs_armijo_fp32_underflowing_minstep_with_nan_objective_terminates(
    torch_device,
):
    x = torch.nn.Parameter(
        torch.tensor([2.0, -3.0], dtype=torch.float32, device=torch_device)
    )
    opt = LBFGS_Armijo([x], max_iter=2, minstep=1e-100)
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        assert calls <= 256, f"line search did not terminate (calls={calls})"
        opt.zero_grad()
        if calls == 1:
            loss = x.square().sum()
            loss.backward()
            return loss
        x.grad = torch.ones_like(x)
        return torch.tensor(float("nan"), dtype=torch.float32, device=torch_device)

    opt.step(closure)
    assert calls <= 256
    assert torch.isfinite(x.data).all()


def test_lbfgs_armijo_scalar_tensor_lr_accepted_and_invalid_rejected(torch_device):
    import numpy as np

    for good_lr in (
        torch.tensor(0.5, dtype=torch.float32, device=torch_device),
        torch.tensor(0.5, dtype=torch.bfloat16, device=torch_device),
        np.float32(0.5),
        np.array(0.5, dtype=np.float64),
    ):
        x = torch.nn.Parameter(
            torch.tensor([3.0, -2.0], dtype=torch.float32, device=torch_device)
        )
        opt = LBFGS_Armijo([x], lr=good_lr, atol=x.new_tensor(1e-2), max_iter=10)
        opt.step(lambda: _simple_quad_step(x))
        assert float(x.detach().square().sum()) < 1e-3

    for bad_lr in (
        torch.tensor([0.5], dtype=torch.float32, device=torch_device),
        torch.tensor(True, device=torch_device),
        torch.tensor(float("nan"), device=torch_device),
        torch.tensor(0.0, device=torch_device),
        np.array([0.5]),
        np.bool_(True),
    ):
        x = torch.nn.Parameter(torch.ones(2, device=torch_device))
        with pytest.raises(ValueError, match="lr"):
            LBFGS_Armijo([x], lr=bad_lr)


def test_lbfgs_armijo_legacy_multisegment_unpickle_raises(torch_device):
    x = torch.nn.Parameter(
        torch.tensor([3.0, -2.0, 4.0, -1.0], dtype=torch.float64, device=torch_device)
    )
    seg = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=torch_device)
    opt = LBFGS_Armijo([x], max_iter=2, segment_ids=seg)

    def closure():
        opt.zero_grad()
        sq = x.square()
        loss = torch.stack((sq[:2].sum(), sq[2:].sum()))
        loss.sum().backward()
        return loss

    opt.step(closure)

    legacy = LBFGS_Armijo.__new__(LBFGS_Armijo)
    legacy_state = {x: dict(opt.state[x])}
    with pytest.raises(ValueError, match="segment metadata"):
        legacy.__setstate__(
            {
                "defaults": dict(opt.defaults),
                "state": legacy_state,
                "param_groups": [dict(opt.param_groups[0])],
            }
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_masked_history_slot_and_gram_update(
    torch_device: torch.device, dtype: torch.dtype
) -> None:
    """Only the selected slot and Gram row/column change for each pose."""
    from tmol._load_ext import _load_bridge

    # Integer-valued floats give an exact oracle across both reduction orders.
    poses, capacity, size = 3, 4, 257
    data = torch.arange(poses * size, device=torch_device).reshape(poses, size)
    y, s = (data % 7).to(dtype), (data % 5 - 2).to(dtype)
    x = -y
    keep = torch.tensor([False, True, False], device=torch_device)
    Y = y.double()[:, None].repeat(1, capacity, 1)
    S = s.double()[:, None].repeat(1, capacity, 1)
    SY = torch.full((poses, capacity, capacity), -1.0, device=torch_device).double()
    ref = torch.ones_like(x)
    dirs, steps = (torch.full_like(x, float("nan")) for _ in range(2))
    _load_bridge().lbfgs_op(1, [dirs, steps, Y, S, SY, ref, y, s, x, keep], 2, 3)

    y_slot, s_slot = (torch.where(keep[:, None], v, 0) for v in (y, s))
    expected_y = y.double()[:, None].repeat(1, capacity, 1)
    expected_s = s.double()[:, None].repeat(1, capacity, 1)
    expected_y[:, 2], expected_s[:, 2] = y_slot, s_slot
    gram = expected_s @ expected_y.transpose(1, 2)
    expected_sy = torch.full_like(SY, -1)
    expected_sy[:, 2, :3] = gram[:, 2, :3]
    expected_sy[:, :3, 2] = gram[:, :3, 2]
    torch.testing.assert_close(
        (dirs, steps, Y, S, SY, ref),
        (
            y_slot,
            s_slot,
            expected_y,
            expected_s,
            expected_sy,
            torch.where(keep[:, None], x, 1),
        ),
        atol=0,
        rtol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("depth", [1, 31, 32, 33])
def test_rotated_direction_across_warp_boundary(depth: int) -> None:
    from tmol.tests.optimization.test_lbfgs_native_direction import _direction, _history

    # Keep unpublished slots poisoned and wrap the oldest pair across slot 0.
    history = _history(2, 40, 67, depth, torch.float64)
    expected = _direction(*history, depth, depth - 1)
    actual = _direction(*(t.cuda() for t in history), depth, depth - 1)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-12, rtol=1e-12)
