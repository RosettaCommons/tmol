import pytest
import torch

from tmol.dock._batched_lbfgs import BatchedLBFGS
from tmol.dock._lbfgs_compiled import (
    lbfgs_direction,
    lbfgs_direction_ring,
    lbfgs_update_ring,
)


def _quadratic_evaluate(centers, scales):
    def evaluate(x):  # x [pose, trial, dof]
        delta = x - centers[:, None]
        return (scales[:, None] * delta**2).sum(-1), 2 * scales[:, None] * delta

    return evaluate


@pytest.mark.parametrize("graph", [False, True])
def test_batched_lbfgs_minimizes_independent_poses(torch_device, graph):
    if graph and torch_device.type != "cuda":
        pytest.skip("CUDA graphs need CUDA")
    generator = torch.Generator().manual_seed(7)
    centers = torch.randn(5, 4, generator=generator).to(torch_device, torch.float64)
    scales = (1.0 + 20.0 * torch.rand(5, 4, generator=generator)).to(
        torch_device, torch.float64
    )
    x0 = torch.zeros_like(centers)
    minimizer = BatchedLBFGS(
        _quadratic_evaluate(centers, scales), x0, n_trials=4, atol=1e-12, graph=graph
    )
    first = minimizer.minimize(x0, 60)
    torch.testing.assert_close(first, centers, rtol=0.0, atol=1e-6)
    # The minimizer is reusable: a second run restarts from the new start.
    second = minimizer.minimize(x0 + 1.0, 60)
    torch.testing.assert_close(second, centers, rtol=0.0, atol=1e-6)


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
    for actual, expected in zip(result(32), reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_capture_preserves_gc_state(monkeypatch, enabled, fails):
    import gc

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
    rho = x.new_zeros(2, 1)
    scale = x.new_ones(2)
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
    rho = x.new_zeros(3, 1)
    scale = x.new_ones(3)
    trial, alpha, gd = lbfgs_direction(x, g, hist, hist, rho, scale, scale, 4)
    expected = 0.5 ** torch.arange(4, device=torch_device, dtype=x.dtype) / g.amax(
        1, keepdim=True
    )
    assert trial.stride() == (4 * n_dofs, n_dofs, 1) and alpha.stride() == (4, 1)
    torch.testing.assert_close(alpha, expected, rtol=0, atol=1e-12)
    torch.testing.assert_close(
        trial, x[:, None] - expected[..., None] * g[:, None], rtol=0, atol=1e-12
    )
    torch.testing.assert_close(gd, -g.square().sum(1), rtol=0, atol=1e-12)


def test_lbfgs_direction_mutable_rho_guards_and_overlap(torch_device):
    """rho is mutated in place: check autograd/inference/version guards and overlap validation."""
    n_poses, n_dofs, m = 2, 3, 2
    x = torch.zeros((n_poses, n_dofs), device=torch_device, dtype=torch.float64)
    g = torch.ones((n_poses, n_dofs), device=torch_device, dtype=torch.float64)
    s_hist = torch.randn((n_poses, m, n_dofs), device=torch_device, dtype=torch.float64)
    y_hist = torch.randn((n_poses, m, n_dofs), device=torch_device, dtype=torch.float64)
    scale = torch.ones((n_poses,), device=torch_device, dtype=torch.float64)

    # 1. Inference-mode rho is rejected (no silent mutation).
    with torch.inference_mode():
        inf_rho = torch.zeros((n_poses, m), device=torch_device, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="inference"):
        lbfgs_direction(x, g, s_hist, y_hist, inf_rho, scale, scale, 1)

    # 2. Leaf and non-leaf requires_grad rho are rejected when grad is enabled.
    grad_rho = torch.zeros(
        (n_poses, m), device=torch_device, dtype=torch.float64, requires_grad=True
    )
    with pytest.raises(RuntimeError, match="in-place"):
        lbfgs_direction(x, g, s_hist, y_hist, grad_rho, scale, scale, 1)
    with pytest.raises(RuntimeError, match="in-place"):
        lbfgs_direction(x, g, s_hist, y_hist, grad_rho * 2.0, scale, scale, 1)

    # 3. Under no_grad, mutating a tensor saved for backward bumps its version counter.
    base = torch.ones(
        (n_poses, m), device=torch_device, dtype=torch.float64, requires_grad=True
    )
    saved = base * 2.0
    loss = (saved * saved).sum()
    v0 = saved._version
    v_x = x._version
    with torch.no_grad():
        lbfgs_direction(x, g, s_hist, y_hist, saved, scale, scale, 1)
    assert saved._version == v0 + 1
    assert x._version == v_x
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    # 3b. 0-row poses still increment writable rho version by 1; 0-D scalar is rejected.
    z_x = torch.zeros((0, n_dofs), device=torch_device, dtype=torch.float64)
    z_g = torch.zeros((0, n_dofs), device=torch_device, dtype=torch.float64)
    z_s = torch.zeros((0, m, n_dofs), device=torch_device, dtype=torch.float64)
    z_y = torch.zeros((0, m, n_dofs), device=torch_device, dtype=torch.float64)
    z_rho = torch.zeros((0, m), device=torch_device, dtype=torch.float64)
    z_scale = torch.ones((0,), device=torch_device, dtype=torch.float64)
    zv0 = z_rho._version
    lbfgs_direction(z_x, z_g, z_s, z_y, z_rho, z_scale, z_scale, 1)
    assert z_rho._version == zv0 + 1
    with pytest.raises(RuntimeError, match="shape"):
        lbfgs_direction(
            x,
            g,
            s_hist,
            y_hist,
            torch.zeros((n_poses, m), device=torch_device, dtype=torch.float64),
            torch.tensor(1.0, device=torch_device, dtype=torch.float64),
            scale,
            1,
        )

    # 4. Internal overlap in rho (e.g. expanded/broadcast rho) is rejected.
    shared_rho = torch.zeros((1, m), device=torch_device, dtype=torch.float64).expand(
        n_poses, m
    )
    with pytest.raises(RuntimeError, match="non-overlapping|overlap"):
        lbfgs_direction(x, g, s_hist, y_hist, shared_rho, scale, scale, 1)

    # 5. Any overlap between mutable rho and another operand (including s_hist) is rejected.
    with pytest.raises(RuntimeError, match="alias|overlap"):
        lbfgs_direction(x, g, s_hist, y_hist, s_hist[:, :, 0], scale, scale, 1)

    # 6. Mismatched dtype or shape is rejected cleanly before dispatch.
    with pytest.raises(RuntimeError, match="dtype"):
        lbfgs_direction(
            x,
            g.float(),
            s_hist,
            y_hist,
            torch.zeros((n_poses, m), device=torch_device, dtype=torch.float64),
            scale,
            scale,
            1,
        )
    with pytest.raises(RuntimeError, match="shape"):
        lbfgs_direction(
            x,
            g,
            s_hist,
            y_hist,
            torch.zeros((n_poses, m + 1), device=torch_device, dtype=torch.float64),
            scale,
            scale,
            1,
        )


def test_lbfgs_update_negative_view_writeback(torch_device):
    """Compiled lbfgs_update writes back into negated views without corrupting values."""
    from tmol.dock._lbfgs_compiled import lbfgs_update

    base_x = torch.tensor([[1.0, 2.0]], dtype=torch.float32, device=torch_device)
    neg_x = base_x._neg_view()
    f = torch.tensor([10.0], dtype=torch.float32, device=torch_device)
    g = torch.tensor([[1.0, -1.0]], dtype=torch.float32, device=torch_device)
    s_hist = torch.zeros((1, 2, 2), dtype=torch.float32, device=torch_device)
    y_hist = torch.zeros((1, 2, 2), dtype=torch.float32, device=torch_device)
    rho = torch.zeros((1, 2), dtype=torch.float32, device=torch_device)
    gamma = torch.ones((1,), dtype=torch.float32, device=torch_device)
    shrink = torch.ones((1,), dtype=torch.float32, device=torch_device)
    small = torch.zeros((1,), dtype=torch.int64, device=torch_device)
    active = torch.ones((1,), dtype=torch.bool, device=torch_device)
    trial_x = torch.tensor([[[3.0, -4.0]]], dtype=torch.float32, device=torch_device)
    trial_f = torch.tensor([[1.0]], dtype=torch.float32, device=torch_device)
    trial_g = torch.tensor([[[0.5, -0.5]]], dtype=torch.float32, device=torch_device)
    alpha = torch.tensor([[1.0]], dtype=torch.float32, device=torch_device)
    gd = torch.tensor([-2.0], dtype=torch.float32, device=torch_device)

    out = lbfgs_update(
        neg_x,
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
        1e-4,
        1e-6,
        5,
    )
    assert out is active
    torch.testing.assert_close(neg_x, trial_x[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(base_x, -trial_x[:, 0], atol=0, rtol=0)


def _make_lbfgs_update_inputs(n_poses, n_dofs, m, device, dtype=torch.float64):
    gen = torch.Generator().manual_seed(123)
    x = torch.randn((n_poses, n_dofs), generator=gen, dtype=dtype).to(device)
    f = torch.full((n_poses,), 10.0, dtype=dtype, device=device)
    g = torch.randn((n_poses, n_dofs), generator=gen, dtype=dtype).to(device)
    s_hist = torch.zeros((n_poses, m, n_dofs), dtype=dtype, device=device)
    y_hist = torch.zeros((n_poses, m, n_dofs), dtype=dtype, device=device)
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


def test_lbfgs_update_version_deltas_empty_and_scalar(torch_device):
    """lbfgs_update bumps writable versions by exactly 1 and validates 0-row / 0-D shapes."""
    from tmol.dock._lbfgs_compiled import lbfgs_update

    tensors = _make_lbfgs_update_inputs(2, 3, 2, torch_device)
    versions_before = [t._version for t in tensors]
    out = lbfgs_update(*tensors, 1e-4, 1e-6, 5)
    assert out is tensors[9]
    for i, t in enumerate(tensors):
        expected = versions_before[i] + (1 if i < 10 else 0)
        assert t._version == expected

    # 0-row batch succeeds and bumps writable tensor versions by exactly 1.
    empty_tensors = _make_lbfgs_update_inputs(0, 3, 2, torch_device)
    empty_v0 = [t._version for t in empty_tensors]
    lbfgs_update(*empty_tensors, 1e-4, 1e-6, 5)
    for i, t in enumerate(empty_tensors):
        assert t._version == empty_v0[i] + (1 if i < 10 else 0)

    # 0-D scalar f is rejected cleanly.
    bad = _make_lbfgs_update_inputs(2, 3, 2, torch_device)
    bad[1] = torch.tensor(10.0, dtype=torch.float64, device=torch_device)
    with pytest.raises(RuntimeError, match="shape"):
        lbfgs_update(*bad, 1e-4, 1e-6, 5)


def test_lbfgs_update_aliased_and_expanded_negative_views_fail_atomically(torch_device):
    """Aliased or expanded negative views fail before mutating any state tensor."""
    from tmol.dock._lbfgs_compiled import lbfgs_update

    # 1. g = x._neg_view() aliases x: must raise and leave x (and f) untouched.
    tensors = _make_lbfgs_update_inputs(2, 3, 2, torch_device)
    x_orig = tensors[0].clone()
    f_orig = tensors[1].clone()
    v_x = tensors[0]._version
    v_f = tensors[1]._version
    tensors[2] = tensors[0]._neg_view()
    with pytest.raises(RuntimeError, match="alias|overlap"):
        lbfgs_update(*tensors, 1e-4, 1e-6, 5)
    torch.testing.assert_close(tensors[0], x_orig, atol=0, rtol=0)
    torch.testing.assert_close(tensors[1], f_orig, atol=0, rtol=0)
    assert tensors[0]._version == v_x
    assert tensors[1]._version == v_f

    # 2. Expanded negative x has internal overlap: must raise BEFORE mutating f.
    tensors2 = _make_lbfgs_update_inputs(2, 3, 2, torch_device)
    base_row = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64, device=torch_device)
    tensors2[0] = base_row.expand(2, 3)._neg_view()
    f_orig2 = tensors2[1].clone()
    v_f2 = tensors2[1]._version
    with pytest.raises(RuntimeError, match="memory location|overlap"):
        lbfgs_update(*tensors2, 1e-4, 1e-6, 5)
    torch.testing.assert_close(tensors2[1], f_orig2, atol=0, rtol=0)
    assert tensors2[1]._version == v_f2


def test_lbfgs_update_legal_strided_and_interleaved_views(torch_device):
    """Non-overlapping strided (3, 2) and interleaved views match contiguous reference."""
    from tmol.dock._lbfgs_compiled import lbfgs_update

    ref = _make_lbfgs_update_inputs(2, 3, 2, torch_device)
    strided = [t.clone() for t in ref]

    # Legal non-contiguous [2, 3] view with strides (3, 2) (offsets {0, 2, 4, 3, 5, 7}).
    x_buf = torch.zeros(8, dtype=torch.float64, device=torch_device)
    x_view = torch.as_strided(x_buf, (2, 3), (3, 2))
    x_view.copy_(ref[0])
    strided[0] = x_view

    # Disjoint interleaved views from one backing buffer: g = buf[:, ::2], rho = buf[:, 1::2].
    buf = torch.zeros((2, 6), dtype=torch.float64, device=torch_device)
    g_view = buf[:, ::2]
    rho_view = buf[:, 1::2][:, :2]
    g_view.copy_(ref[2])
    rho_view.copy_(ref[5])
    strided[2] = g_view
    strided[5] = rho_view

    lbfgs_update(*ref, 1e-4, 1e-6, 5)
    lbfgs_update(*strided, 1e-4, 1e-6, 5)
    for actual, expected in zip(strided[:10], ref[:10], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Disjoint periodic-slab slices from one backing buffer: x = buf[:, :3], g = buf[:, 3:].
    ref2 = _make_lbfgs_update_inputs(2, 3, 2, torch_device)
    slab = [t.clone() for t in ref2]
    slab_buf = torch.zeros((2, 6), dtype=torch.float64, device=torch_device)
    slab_x = slab_buf[:, :3]
    slab_g = slab_buf[:, 3:]
    slab_x.copy_(ref2[0])
    slab_g.copy_(ref2[2])
    slab[0] = slab_x
    slab[2] = slab_g
    lbfgs_update(*ref2, 1e-4, 1e-6, 5)
    lbfgs_update(*slab, 1e-4, 1e-6, 5)
    for actual, expected in zip(slab[:10], ref2[:10], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Large outer-peeled strided tensor (11000, 2, 3) with strides (8, 3, 2) (> 65536 elems).
    ref3 = _make_lbfgs_update_inputs(11000, 3, 2, torch_device)
    peeled = [t.clone() for t in ref3]
    s_buf = torch.zeros(11000 * 8, dtype=torch.float64, device=torch_device)
    s_view = torch.as_strided(s_buf, (11000, 2, 3), (8, 3, 2))
    s_view.copy_(ref3[3])
    peeled[3] = s_view
    lbfgs_update(*ref3, 1e-4, 1e-6, 5)
    lbfgs_update(*peeled, 1e-4, 1e-6, 5)
    for actual, expected in zip(peeled[:10], ref3[:10], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Large residue-peeled strided tensor (11000, 2, 3) with strides (6, 3, 4) (66,000 distinct offsets).
    ref4 = _make_lbfgs_update_inputs(11000, 3, 2, torch_device)
    res_peeled = [t.clone() for t in ref4]
    r_buf = torch.zeros(
        10999 * 6 + 3 + 2 * 4 + 1, dtype=torch.float64, device=torch_device
    )
    r_view = torch.as_strided(r_buf, (11000, 2, 3), (6, 3, 4))
    r_view.copy_(ref4[3])
    res_peeled[3] = r_view
    lbfgs_update(*ref4, 1e-4, 1e-6, 5)
    lbfgs_update(*res_peeled, 1e-4, 1e-6, 5)
    for actual, expected in zip(res_peeled[:10], ref4[:10], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_lbfgs_direction_disjoint_nonperiodic_small_views(torch_device):
    """Exact small-tensor interval check accepts disjoint non-periodic slices rho={0,3}, x={1,5}."""
    gen = torch.Generator().manual_seed(321)
    x_ref = torch.randn((2, 1), generator=gen, dtype=torch.float64).to(torch_device)
    g = torch.randn((2, 1), generator=gen, dtype=torch.float64).to(torch_device)
    s_hist = torch.randn((2, 1, 1), generator=gen, dtype=torch.float64).to(torch_device)
    y_hist = torch.randn((2, 1, 1), generator=gen, dtype=torch.float64).to(torch_device)
    rho_ref = torch.zeros((2, 1), dtype=torch.float64, device=torch_device)
    gamma = torch.ones((2,), dtype=torch.float64, device=torch_device)
    shrink = torch.ones((2,), dtype=torch.float64, device=torch_device)

    buf = torch.zeros(7, dtype=torch.float64, device=torch_device)
    rho = buf[0:6:3].reshape(2, 1)
    x = buf[1:7:4].reshape(2, 1)
    rho.copy_(rho_ref)
    x.copy_(x_ref)

    out_ref = lbfgs_direction(x_ref, g, s_hist, y_hist, rho_ref, gamma, shrink, 2)
    out = lbfgs_direction(x, g, s_hist, y_hist, rho, gamma, shrink, 2)
    for actual, expected in zip(out, out_ref, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(rho, rho_ref, atol=0, rtol=0)
    torch.testing.assert_close(x, x_ref, atol=0, rtol=0)


@pytest.mark.parametrize(
    "init_kwargs",
    [
        {"n_trials": 0},
        {"n_trials": True},
        {"n_trials": 1.5},
        {"n_trials": float("nan")},
        {"history": 0},
        {"history": -2},
        {"history": False},
        {"history": 1.5},
        {"history": float("nan")},
        {"patience": 0},
        {"patience": -1},
        {"patience": True},
        {"patience": 2.5},
        {"patience": float("nan")},
    ],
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
    [
        {"max_iter": -1},
        {"max_iter": True},
        {"max_iter": 1.5},
        {"max_iter": float("nan")},
        {"check_every": 0},
        {"check_every": -3},
        {"check_every": False},
        {"check_every": 1.5},
        {"check_every": float("nan")},
    ],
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
    from tmol.dock._lbfgs_compiled import lbfgs_update

    n_poses = 6
    n_trials = 4
    n_steps = 25
    gen = torch.Generator().manual_seed(100 + n_dofs + history)
    a = torch.randn((n_poses, n_dofs), generator=gen, dtype=dtype).to(torch_device)
    b = (0.5 + 4.0 * torch.rand((n_poses, n_dofs), generator=gen, dtype=dtype)).to(
        torch_device
    )
    x0 = torch.randn((n_poses, n_dofs), generator=gen, dtype=dtype).to(torch_device)

    def evaluate(x):
        d = x - a[:, None]
        # Coupled quartic + quadratic to trigger Armijo backtracks & curvature updates.
        f = (b[:, None] * d**2 + 0.1 * d**4).sum(-1)
        g = 2 * b[:, None] * d + 0.4 * d**3
        return f, g

    opt = BatchedLBFGS(
        evaluate,
        x0,
        history=history,
        n_trials=n_trials,
        c1=1e-4,
        atol=0.0,
        patience=100,
        graph=False,
    )
    x_ring = opt.minimize(x0, n_steps)

    # Reference step-by-step using legacy shift-based ops.
    x = x0.clone()
    f0, g0 = evaluate(x[:, None].expand(-1, n_trials, -1))
    f = f0[:, 0].clone()
    g = g0[:, 0].clone()
    s_hist = torch.zeros((n_poses, history, n_dofs), dtype=dtype, device=torch_device)
    y_hist = torch.zeros_like(s_hist)
    rho = torch.zeros((n_poses, history), dtype=dtype, device=torch_device)
    gamma = torch.ones(n_poses, dtype=dtype, device=torch_device)
    shrink = torch.ones(n_poses, dtype=dtype, device=torch_device)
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

    atol = 1e-5 if dtype == torch.float32 else 1e-12
    rtol = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(x_ring, x, atol=atol, rtol=rtol)
    torch.testing.assert_close(opt.f, f, atol=atol, rtol=rtol)
    torch.testing.assert_close(opt.g, g, atol=atol, rtol=rtol)

    # CUDA graph capture + replay + reset matches eager exactly.
    if (
        torch_device.type == "cuda"
        and dtype == torch.float64
        and history == 10
        and n_dofs in (18, 128)
    ):
        opt_graph = BatchedLBFGS(
            evaluate,
            x0,
            history=history,
            n_trials=n_trials,
            c1=1e-4,
            atol=0.0,
            patience=100,
            graph=True,
        )
        x_graph = opt_graph.minimize(x0, n_steps)
        torch.testing.assert_close(x_graph, x_ring, atol=0.0, rtol=0.0)
        x_graph2 = opt_graph.minimize(x0 + 0.25, n_steps)
        x_eager2 = opt.minimize(x0 + 0.25, n_steps)
        torch.testing.assert_close(x_graph2, x_eager2, atol=0.0, rtol=0.0)


def test_lbfgs_ring_aliasing_and_shape_validation(torch_device):
    n_poses, history, n_dofs, n_trials = 3, 4, 8, 2
    x = torch.zeros(n_poses, n_dofs, dtype=torch.float64, device=torch_device)
    g = torch.ones_like(x)
    s_hist = torch.zeros(
        n_poses, history, n_dofs, dtype=torch.float64, device=torch_device
    )
    y_hist = torch.zeros_like(s_hist)
    rho = torch.zeros(n_poses, history, dtype=torch.float64, device=torch_device)
    hist_state = torch.zeros(2, n_poses, dtype=torch.int32, device=torch_device)
    pose_scalars = torch.ones(4, n_poses, dtype=torch.float64, device=torch_device)
    trial_x = torch.zeros(
        n_poses, n_trials, n_dofs, dtype=torch.float64, device=torch_device
    )
    alpha = torch.zeros(n_poses, n_trials, dtype=torch.float64, device=torch_device)
    small = torch.zeros(n_poses, dtype=torch.int64, device=torch_device)
    active = torch.ones(n_poses, dtype=torch.bool, device=torch_device)
    trial_f = torch.zeros(n_poses, n_trials, dtype=torch.float64, device=torch_device)
    trial_g = torch.zeros_like(trial_x)

    # Aliasing trial_x with s_hist slice must be rejected.
    with pytest.raises(RuntimeError, match="alias"):
        lbfgs_direction_ring(
            x,
            g,
            s_hist,
            y_hist,
            rho,
            hist_state,
            pose_scalars,
            s_hist[:, :n_trials],
            alpha,
        )
    # Self-overlapping broadcast hist_state must be rejected.
    bad_hist = hist_state[:1].expand(2, n_poses)
    with pytest.raises(RuntimeError, match="non-overlapping"):
        lbfgs_direction_ring(
            x, g, s_hist, y_hist, rho, bad_hist, pose_scalars, trial_x, alpha
        )
    # Aliasing x with trial_x slice in update_ring must be rejected.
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
    # Bad pose_scalars row count must be rejected.
    with pytest.raises(RuntimeError, match="pose_scalars"):
        lbfgs_direction_ring(
            x, g, s_hist, y_hist, rho, hist_state, pose_scalars[:3], trial_x, alpha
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

    opt = BatchedLBFGS(
        strict_evaluate, x0, n_trials=n_trials, graph=(torch_device.type == "cuda")
    )
    out = opt.minimize(x0, 5)
    assert all(s == (n_poses, n_trials, n_dofs) for s in seen_shapes)
    assert out.norm().item() < x0.norm().item()

    init_calls = 0

    def evaluate_initial(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal init_calls
        init_calls += 1
        assert x.shape == (n_poses, n_dofs)
        return (x * x).sum(-1), 2.0 * x

    opt_init = BatchedLBFGS(
        strict_evaluate,
        x0,
        n_trials=n_trials,
        graph=(torch_device.type == "cuda"),
        evaluate_initial=evaluate_initial,
    )
    out_init = opt_init.minimize(x0, 5)
    assert init_calls >= 1
    torch.testing.assert_close(out_init, out, atol=1e-12, rtol=1e-12)
