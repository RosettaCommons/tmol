import gc

import pytest
import torch

from tmol.dock._batched_lbfgs import BatchedLBFGS
from tmol.dock._lbfgs_compiled import (
    lbfgs_direction,
    lbfgs_direction_ring,
    lbfgs_update,
    lbfgs_update_ring,
)


def _quadratic_evaluate(centers, scales):
    def evaluate(x):  # x [pose, trial, dof]
        delta = x - centers[:, None]
        return (scales[:, None] * delta**2).sum(-1), 2 * scales[:, None] * delta

    return evaluate


def _make_lbfgs_update_inputs(n_poses, n_dofs, m, device, dtype=torch.float64):
    gen = torch.Generator().manual_seed(123)
    x = torch.randn((n_poses, n_dofs), generator=gen, dtype=dtype).to(device)
    f = torch.full((n_poses,), 10.0, dtype=dtype, device=device)
    g = torch.randn((n_poses, n_dofs), generator=gen, dtype=dtype).to(device)
    s_hist = torch.zeros((n_poses, m, n_dofs), dtype=dtype, device=device)
    y_hist = torch.zeros_like(s_hist)
    rho = torch.zeros((n_poses, m), dtype=dtype, device=device)
    gamma = torch.ones((n_poses,), dtype=dtype, device=device)
    shrink = torch.ones((n_poses,), dtype=dtype, device=device)
    small = torch.zeros((n_poses,), dtype=torch.int64, device=device)
    active = torch.ones((n_poses,), dtype=torch.bool, device=device)
    trial_x = x[:, None, :] - 0.5 * g[:, None, :]
    trial_f = torch.full((n_poses, 1), 1.0, dtype=dtype, device=device)
    trial_g = 0.5 * g[:, None, :]
    alpha = torch.ones((n_poses, 1), dtype=dtype, device=device)
    gd = -(g.square().sum(dim=1) + 1.0)
    return [
        x,
        f,
        g,
        s_hist,
        y_hist,
        rho,
        gamma,
        shrink,
        small,
        active,
        trial_x,
        trial_f,
        trial_g,
        alpha,
        gd,
    ]


def _assert_close_all(actuals, expecteds, *, atol=0, rtol=0):
    for actual, expected in zip(actuals, expecteds, strict=True):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("graph", [False, True])
def test_batched_lbfgs_minimizes_independent_poses(torch_device, graph):
    if graph and torch_device.type != "cuda":
        pytest.skip("CUDA graphs need CUDA")
    gen = torch.Generator().manual_seed(7)
    centers = torch.randn(5, 4, generator=gen).to(torch_device, torch.float64)
    scales = (1.0 + 20.0 * torch.rand(5, 4, generator=gen)).to(
        torch_device, torch.float64
    )
    x0 = torch.zeros_like(centers)
    minimizer = BatchedLBFGS(
        _quadratic_evaluate(centers, scales), x0, n_trials=4, atol=1e-12, graph=graph
    )
    torch.testing.assert_close(minimizer.minimize(x0, 60), centers, rtol=0.0, atol=1e-6)
    # The minimizer is reusable: a second run restarts from the new start.
    torch.testing.assert_close(
        minimizer.minimize(x0 + 1.0, 60), centers, rtol=0.0, atol=1e-6
    )


def test_population_readback_interval_preserves_frozen_rows(torch_device):
    # Include a converged row and anisotropic rows so poses stop at different
    # iterations. An extra replay must leave *both* x and its cached f/g fixed.
    center = torch.tensor(
        [[0.0, 0.0], [3.0, -4.0], [0.1, 0.2]], dtype=torch.float64, device=torch_device
    )
    scales = center.new_tensor([[1.0, 1.0], [0.5, 11.0], [2.0, 7.0]])
    x = torch.zeros_like(center)
    optimizer = BatchedLBFGS(_quadratic_evaluate(center, scales), x, graph=x.is_cuda)

    def result(interval):
        final = optimizer.minimize(x, 50, check_every=interval)
        assert not optimizer.active.any()
        return final, optimizer.f.clone(), optimizer.g.clone()

    reference = result(1)
    _assert_close_all(result(32), reference)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_capture_preserves_gc_state(monkeypatch, enabled, fails):
    original = gc.isenabled()
    (gc.enable if enabled else gc.disable)()
    minimizer = object.__new__(BatchedLBFGS)

    def capture(self):
        assert not gc.isenabled()
        if fails:
            raise RuntimeError("capture failed")

    monkeypatch.setattr(BatchedLBFGS, "_capture_locked", capture)
    try:
        if fails:
            with pytest.raises(RuntimeError, match="capture failed"):
                minimizer._capture()
        else:
            minimizer._capture()
        assert gc.isenabled() == enabled
    finally:
        (gc.enable if original else gc.disable)()


def test_zero_trials_rejected_before_evaluation(torch_device):
    x = torch.zeros(2, 3, device=torch_device)
    with pytest.raises(ValueError, match="n_trials"):
        BatchedLBFGS(_quadratic_evaluate(x, x), x, n_trials=0)
    hist = x[:, None, :]
    rho, scale = x.new_zeros(2, 1), x.new_ones(2)
    with pytest.raises(RuntimeError, match="n_trials"):
        lbfgs_direction(x, x, hist, hist, rho, scale, scale, 0)


@pytest.mark.parametrize("n_dofs", [7, 35])
def test_direction_emits_contiguous_pose_major_trials(torch_device, n_dofs):
    # Exercise both CUDA direction paths and a non-square pose/trial layout.
    x = torch.arange(3 * n_dofs, device=torch_device, dtype=torch.float64).reshape(
        3, -1
    )
    g = x + 1
    hist = torch.zeros_like(x[:, None])
    rho, scale = x.new_zeros(3, 1), x.new_ones(3)
    trial, alpha, gd = lbfgs_direction(x, g, hist, hist, rho, scale, scale, 4)
    expected = 0.5 ** torch.arange(4, device=torch_device, dtype=x.dtype) / g.amax(
        1, keepdim=True
    )
    assert trial.stride() == (4 * n_dofs, n_dofs, 1) and alpha.stride() == (4, 1)
    _assert_close_all(
        (alpha, trial, gd),
        (expected, x[:, None] - expected[..., None] * g[:, None], -g.square().sum(1)),
        atol=1e-12,
    )


def test_lbfgs_direction_mutable_rho_guards_and_overlap(torch_device):
    """rho is mutated in place: check autograd/inference/version guards and overlap validation."""
    n_poses, n_dofs, m = 2, 3, 2
    kw = dict(device=torch_device, dtype=torch.float64)
    x, g = torch.zeros((n_poses, n_dofs), **kw), torch.ones((n_poses, n_dofs), **kw)
    s_hist = torch.randn((n_poses, m, n_dofs), **kw)
    y_hist = torch.randn((n_poses, m, n_dofs), **kw)
    scale = torch.ones((n_poses,), **kw)

    def fresh_rho():
        return torch.zeros((n_poses, m), **kw)

    def call(*, g_=g, rho_=None, gamma_=scale):
        return lbfgs_direction(
            x,
            g_,
            s_hist,
            y_hist,
            fresh_rho() if rho_ is None else rho_,
            gamma_,
            scale,
            1,
        )

    with torch.inference_mode():
        inf_rho = fresh_rho()
    grad_rho = torch.zeros((n_poses, m), requires_grad=True, **kw)
    shared_rho = torch.zeros((1, m), **kw).expand(n_poses, m)

    for match, overrides in (
        ("inference", dict(rho_=inf_rho)),
        ("in-place", dict(rho_=grad_rho)),
        ("in-place", dict(rho_=grad_rho * 2.0)),
        ("shape", dict(gamma_=torch.tensor(1.0, **kw))),
        ("non-overlapping|overlap", dict(rho_=shared_rho)),
        ("alias|overlap", dict(rho_=s_hist[:, :, 0])),
        ("dtype", dict(g_=g.float())),
        ("shape", dict(rho_=torch.zeros((n_poses, m + 1), **kw))),
    ):
        with pytest.raises(RuntimeError, match=match):
            call(**overrides)

    # Under no_grad, mutating a tensor saved for backward bumps its version counter.
    saved = torch.ones((n_poses, m), requires_grad=True, **kw) * 2.0
    loss = (saved * saved).sum()
    v0, v_x = saved._version, x._version
    with torch.no_grad():
        call(rho_=saved)
    assert saved._version == v0 + 1 and x._version == v_x
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    # 0-row poses still increment writable rho version by 1.
    z_x = torch.zeros((0, n_dofs), **kw)
    z_s = torch.zeros((0, m, n_dofs), **kw)
    z_rho = torch.zeros((0, m), **kw)
    z_scale = torch.ones((0,), **kw)
    zv0 = z_rho._version
    lbfgs_direction(z_x, z_x.clone(), z_s, z_s.clone(), z_rho, z_scale, z_scale, 1)
    assert z_rho._version == zv0 + 1


def test_lbfgs_update_negative_view_writeback(torch_device):
    """Compiled lbfgs_update writes back into negated views without corrupting values."""
    tensors = _make_lbfgs_update_inputs(1, 2, 2, torch_device, dtype=torch.float32)
    base_x = torch.tensor([[1.0, 2.0]], dtype=torch.float32, device=torch_device)
    neg_x = base_x._neg_view()
    tensors[0] = neg_x
    tensors[2] = torch.tensor([[1.0, -1.0]], dtype=torch.float32, device=torch_device)
    tensors[10] = torch.tensor(
        [[[3.0, -4.0]]], dtype=torch.float32, device=torch_device
    )
    tensors[12] = torch.tensor(
        [[[0.5, -0.5]]], dtype=torch.float32, device=torch_device
    )
    tensors[14] = torch.tensor([-2.0], dtype=torch.float32, device=torch_device)

    out = lbfgs_update(*tensors, 1e-4, 1e-6, 5)
    assert out is tensors[9]
    torch.testing.assert_close(neg_x, tensors[10][:, 0], atol=0, rtol=0)
    torch.testing.assert_close(base_x, -tensors[10][:, 0], atol=0, rtol=0)


def test_lbfgs_update_version_deltas_empty_and_scalar(torch_device):
    """lbfgs_update bumps writable versions by exactly 1 and validates 0-row / 0-D shapes."""
    for n_poses in (2, 0):
        tensors = _make_lbfgs_update_inputs(n_poses, 3, 2, torch_device)
        v0 = [t._version for t in tensors]
        out = lbfgs_update(*tensors, 1e-4, 1e-6, 5)
        if n_poses:
            assert out is tensors[9]
        for i, t in enumerate(tensors):
            assert t._version == v0[i] + (1 if i < 10 else 0)

    bad = _make_lbfgs_update_inputs(2, 3, 2, torch_device)
    bad[1] = torch.tensor(10.0, dtype=torch.float64, device=torch_device)
    with pytest.raises(RuntimeError, match="shape"):
        lbfgs_update(*bad, 1e-4, 1e-6, 5)


def test_lbfgs_update_aliased_and_expanded_negative_views_fail_atomically(torch_device):
    """Aliased or expanded negative views fail before mutating any state tensor."""
    # 1. g = x._neg_view() aliases x; 2. expanded negative x has internal overlap.
    t1 = _make_lbfgs_update_inputs(2, 3, 2, torch_device)
    t1[2] = t1[0]._neg_view()
    t2 = _make_lbfgs_update_inputs(2, 3, 2, torch_device)
    t2[0] = (
        torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64, device=torch_device)
        .expand(2, 3)
        ._neg_view()
    )
    for tensors, check_ids, match in (
        (t1, (0, 1), "alias|overlap"),
        (t2, (1,), "memory location|overlap"),
    ):
        orig = [(tensors[i].clone(), tensors[i]._version) for i in check_ids]
        with pytest.raises(RuntimeError, match=match):
            lbfgs_update(*tensors, 1e-4, 1e-6, 5)
        for i, (saved, ver) in zip(check_ids, orig):
            torch.testing.assert_close(tensors[i], saved, atol=0, rtol=0)
            assert tensors[i]._version == ver


def test_lbfgs_update_legal_strided_and_interleaved_views(torch_device):
    """Non-overlapping strided (3, 2) and interleaved views match contiguous reference."""
    kw = dict(dtype=torch.float64, device=torch_device)

    def _check_views(n_poses, replacements_fn):
        ref = _make_lbfgs_update_inputs(n_poses, 3, 2, torch_device)
        views = [t.clone() for t in ref]
        for idx, view in replacements_fn(ref).items():
            view.copy_(ref[idx])
            views[idx] = view
        lbfgs_update(*ref, 1e-4, 1e-6, 5)
        lbfgs_update(*views, 1e-4, 1e-6, 5)
        _assert_close_all(views[:10], ref[:10])

    # 1. Legal non-contiguous [2, 3] view + disjoint interleaved g/rho views.
    def interleaved(_):
        buf = torch.zeros((2, 6), **kw)
        return {
            0: torch.as_strided(torch.zeros(8, **kw), (2, 3), (3, 2)),
            2: buf[:, ::2],
            5: buf[:, 1::2][:, :2],
        }

    # 2. Disjoint periodic-slab slices: x = buf[:, :3], g = buf[:, 3:].
    def slab(_):
        buf = torch.zeros((2, 6), **kw)
        return {0: buf[:, :3], 2: buf[:, 3:]}

    # 3. Large outer-peeled strided tensor (11000, 2, 3), strides (8, 3, 2).
    def outer_peeled(_):
        return {
            3: torch.as_strided(torch.zeros(11000 * 8, **kw), (11000, 2, 3), (8, 3, 2))
        }

    # 4. Large residue-peeled strided tensor (11000, 2, 3), strides (6, 3, 4).
    def res_peeled(_):
        buf = torch.zeros(10999 * 6 + 3 + 2 * 4 + 1, **kw)
        return {3: torch.as_strided(buf, (11000, 2, 3), (6, 3, 4))}

    for n_poses, fn in (
        (2, interleaved),
        (2, slab),
        (11000, outer_peeled),
        (11000, res_peeled),
    ):
        _check_views(n_poses, fn)


def test_lbfgs_direction_disjoint_nonperiodic_small_views(torch_device):
    """Exact small-tensor interval check accepts disjoint non-periodic slices rho={0,3}, x={1,5}."""
    gen = torch.Generator().manual_seed(321)
    kw = dict(dtype=torch.float64, device=torch_device)
    x_ref = torch.randn((2, 1), generator=gen, dtype=torch.float64).to(torch_device)
    g = torch.randn((2, 1), generator=gen, dtype=torch.float64).to(torch_device)
    s_hist = torch.randn((2, 1, 1), generator=gen, dtype=torch.float64).to(torch_device)
    y_hist = torch.randn((2, 1, 1), generator=gen, dtype=torch.float64).to(torch_device)
    rho_ref = torch.zeros((2, 1), **kw)
    gamma, shrink = torch.ones((2,), **kw), torch.ones((2,), **kw)

    buf = torch.zeros(7, **kw)
    rho, x = buf[0:6:3].reshape(2, 1), buf[1:7:4].reshape(2, 1)
    rho.copy_(rho_ref)
    x.copy_(x_ref)

    out_ref = lbfgs_direction(x_ref, g, s_hist, y_hist, rho_ref, gamma, shrink, 2)
    out = lbfgs_direction(x, g, s_hist, y_hist, rho, gamma, shrink, 2)
    _assert_close_all((*out, rho, x), (*out_ref, rho_ref, x_ref))


@pytest.mark.parametrize(
    "init_kwargs",
    [{"n_trials": v} for v in (0, True, 1.5, float("nan"))]
    + [{"history": v} for v in (0, -2, False, 1.5, float("nan"))]
    + [{"patience": v} for v in (0, -1, True, 2.5, float("nan"))],
)
def test_batched_lbfgs_rejects_invalid_init_args(init_kwargs, torch_device):
    x0 = torch.ones((2, 3), device=torch_device)
    called = False

    def fail_if_called(v):
        nonlocal called
        called = True
        return ((v**2).sum(-1), 2 * v)

    with pytest.raises(ValueError):
        BatchedLBFGS(fail_if_called, x0, **init_kwargs)
    assert not called


@pytest.mark.parametrize(
    "min_kwargs",
    [{"max_iter": v} for v in (-1, True, 1.5, float("nan"))]
    + [{"check_every": v} for v in (0, -3, False, 1.5, float("nan"))],
)
def test_batched_lbfgs_rejects_invalid_minimize_args(min_kwargs, torch_device):
    x0 = torch.ones((2, 3), device=torch_device)
    calls = 0

    def counting_eval(v):
        nonlocal calls
        calls += 1
        return ((v**2).sum(-1), 2 * v)

    opt = BatchedLBFGS(counting_eval, x0)
    calls_after_init = calls
    with pytest.raises(ValueError):
        opt.minimize(x0, **({"max_iter": 3} | min_kwargs))
    assert calls == calls_after_init


@pytest.mark.parametrize("n_dofs", [18, 32, 33, 64, 128, 160])
@pytest.mark.parametrize("history", [1, 3, 10])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lbfgs_ring_matches_reference_across_dof_tiers_and_wrap(
    torch_device, n_dofs, history, dtype
):
    """Ring L-BFGS matches shift-based lbfgs_direction/lbfgs_update across wraparound and all CUDA tiers."""
    n_poses, n_trials, n_steps = 6, 4, 25
    gen = torch.Generator().manual_seed(100 + n_dofs + history)
    a = torch.randn((n_poses, n_dofs), generator=gen, dtype=dtype).to(torch_device)
    b = (0.5 + 4.0 * torch.rand((n_poses, n_dofs), generator=gen, dtype=dtype)).to(
        torch_device
    )
    x0 = torch.randn((n_poses, n_dofs), generator=gen, dtype=dtype).to(torch_device)

    def evaluate(x):
        d = x - a[:, None]
        # Coupled quartic + quadratic to trigger Armijo backtracks & curvature updates.
        return (b[:, None] * d**2 + 0.1 * d**4).sum(-1), 2 * b[:, None] * d + 0.4 * d**3

    opt_kw = dict(history=history, n_trials=n_trials, c1=1e-4, atol=0.0, patience=100)
    opt = BatchedLBFGS(evaluate, x0, graph=False, **opt_kw)
    x_ring = opt.minimize(x0, n_steps)

    # Reference step-by-step using legacy shift-based ops.
    x = x0.clone()
    f0, g0 = evaluate(x[:, None].expand(-1, n_trials, -1))
    f, g = f0[:, 0].clone(), g0[:, 0].clone()
    s_hist = torch.zeros((n_poses, history, n_dofs), dtype=dtype, device=torch_device)
    y_hist = torch.zeros_like(s_hist)
    rho = torch.zeros((n_poses, history), dtype=dtype, device=torch_device)
    gamma = torch.ones(n_poses, dtype=dtype, device=torch_device)
    shrink = torch.ones_like(gamma)
    small = torch.zeros(n_poses, dtype=torch.int64, device=torch_device)
    active = torch.ones(n_poses, dtype=torch.bool, device=torch_device)
    for _ in range(n_steps):
        tx, alpha, gd = lbfgs_direction(
            x, g, s_hist, y_hist, rho, gamma, shrink, n_trials
        )
        tf, tg = evaluate(tx)
        lbfgs_update(
            x,
            f,
            g,
            s_hist,
            y_hist,
            rho,
            gamma,
            shrink,
            small,
            active,
            tx,
            tf,
            tg,
            alpha,
            gd,
            1e-4,
            0.0,
            100,
        )

    tol = 1e-5 if dtype == torch.float32 else 1e-12
    _assert_close_all((x_ring, opt.f, opt.g), (x, f, g), atol=tol, rtol=tol)

    # CUDA graph capture + replay + reset matches eager exactly.
    if (
        torch_device.type == "cuda"
        and dtype == torch.float64
        and history == 10
        and n_dofs in (18, 128)
    ):
        opt_graph = BatchedLBFGS(evaluate, x0, graph=True, **opt_kw)
        torch.testing.assert_close(
            opt_graph.minimize(x0, n_steps), x_ring, atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            opt_graph.minimize(x0 + 0.25, n_steps),
            opt.minimize(x0 + 0.25, n_steps),
            atol=0.0,
            rtol=0.0,
        )


def test_lbfgs_ring_aliasing_and_shape_validation(torch_device):
    n_poses, history, n_dofs, n_trials = 3, 4, 8, 2
    kw = dict(dtype=torch.float64, device=torch_device)
    x = torch.zeros(n_poses, n_dofs, **kw)
    g = torch.ones_like(x)
    s_hist = torch.zeros(n_poses, history, n_dofs, **kw)
    y_hist = torch.zeros_like(s_hist)
    rho = torch.zeros(n_poses, history, **kw)
    hist_state = torch.zeros(2, n_poses, dtype=torch.int32, device=torch_device)
    pose_scalars = torch.ones(4, n_poses, **kw)
    trial_x = torch.zeros(n_poses, n_trials, n_dofs, **kw)
    alpha = torch.zeros(n_poses, n_trials, **kw)
    small = torch.zeros(n_poses, dtype=torch.int64, device=torch_device)
    active = torch.ones(n_poses, dtype=torch.bool, device=torch_device)
    trial_f = torch.zeros(n_poses, n_trials, **kw)
    trial_g = torch.zeros_like(trial_x)

    for match, hs, ps, tx in (
        ("alias", hist_state, pose_scalars, s_hist[:, :n_trials]),
        ("non-overlapping", hist_state[:1].expand(2, n_poses), pose_scalars, trial_x),
        ("pose_scalars", hist_state, pose_scalars[:3], trial_x),
    ):
        with pytest.raises(RuntimeError, match=match):
            lbfgs_direction_ring(x, g, s_hist, y_hist, rho, hs, ps, tx, alpha)

    with pytest.raises(RuntimeError, match="alias"):
        lbfgs_update_ring(
            trial_x[:, 0],
            g,
            s_hist,
            y_hist,
            rho,
            hist_state,
            pose_scalars,
            small,
            active,
            trial_x,
            trial_f,
            trial_g,
            alpha,
            1e-4,
            1e-6,
            5,
        )


def test_batched_lbfgs_fixed_trial_callback_contract(torch_device):
    """BatchedLBFGS never probes generic evaluate with trial=1; uses evaluate_initial only when provided."""
    n_poses, n_trials, n_dofs = 3, 4, 5
    x0 = torch.randn(n_poses, n_dofs, dtype=torch.float64, device=torch_device)
    seen_shapes: list[tuple[int, ...]] = []

    def strict_evaluate(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seen_shapes.append(tuple(x.shape))
        if x.shape != (n_poses, n_trials, n_dofs):
            raise AssertionError(f"unexpected shape {tuple(x.shape)}")
        return (x * x).sum(-1), 2.0 * x

    graph = torch_device.type == "cuda"
    out = BatchedLBFGS(strict_evaluate, x0, n_trials=n_trials, graph=graph).minimize(
        x0, 5
    )
    assert all(s == (n_poses, n_trials, n_dofs) for s in seen_shapes)
    assert out.norm().item() < x0.norm().item()

    init_calls = 0

    def evaluate_initial(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal init_calls
        init_calls += 1
        assert x.shape == (n_poses, n_dofs)
        return (x * x).sum(-1), 2.0 * x

    out_init = BatchedLBFGS(
        strict_evaluate,
        x0,
        n_trials=n_trials,
        graph=graph,
        evaluate_initial=evaluate_initial,
    ).minimize(x0, 5)
    assert init_calls >= 1
    torch.testing.assert_close(out_init, out, atol=1e-12, rtol=1e-12)
