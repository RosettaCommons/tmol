import pytest
import torch

from tmol.dock._batched_lbfgs import BatchedLBFGS
from tmol.dock._lbfgs_compiled import lbfgs_direction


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
    scale = x.new_ones(2)
    with pytest.raises(RuntimeError, match="n_trials"):
        lbfgs_direction(x, x, hist, hist, hist[:, :, 0], scale, scale, 0)


@pytest.mark.parametrize("n_dofs", [7, 35])
def test_direction_emits_contiguous_pose_major_trials(torch_device, n_dofs):
    # Exercise both CUDA direction paths and a non-square pose/trial layout.
    x = torch.arange(3 * n_dofs, device=torch_device, dtype=torch.float64).reshape(
        3, -1
    )
    g = x + 1
    hist = torch.zeros_like(x[:, None])
    scale = x.new_ones(3)
    trial, alpha, gd = lbfgs_direction(x, g, hist, hist, hist[:, :, 0], scale, scale, 4)
    expected = 0.5 ** torch.arange(4, device=torch_device, dtype=x.dtype) / g.amax(
        1, keepdim=True
    )
    assert trial.stride() == (4 * n_dofs, n_dofs, 1) and alpha.stride() == (4, 1)
    torch.testing.assert_close(alpha, expected, rtol=0, atol=1e-12)
    torch.testing.assert_close(
        trial, x[:, None] - expected[..., None] * g[:, None], rtol=0, atol=1e-12
    )
    torch.testing.assert_close(gd, -g.square().sum(1), rtol=0, atol=1e-12)
