import pytest
import torch

from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _history(P: int, M_cap: int, N: int, m: int, dtype: torch.dtype):
    """Build an L-BFGS history from a well-conditioned SPD quadratic per segment."""
    gen = torch.Generator().manual_seed(1234 + 7 * m + N)
    Q, _ = torch.linalg.qr(torch.randn(P, N, N, generator=gen, dtype=torch.float64))
    eig = torch.logspace(0, 3, N, dtype=torch.float64)
    A = (Q * eig) @ Q.transpose(1, 2)
    S = torch.zeros(P, M_cap, N, dtype=torch.float64)
    S[:, :m] = torch.randn(P, m, N, generator=gen, dtype=torch.float64)
    Y = S @ A
    SY = S @ Y.transpose(1, 2)  # SY[p, a, b] = s_a . y_b
    # Unpublished slots and scratch can contain arbitrary values after reset.
    for matrix in (Y, S, SY):
        matrix[:, m:] = float("nan")
    SY[:, :, m:] = float("nan")
    grad = torch.randn(P, N, generator=gen, dtype=torch.float64).to(dtype)
    return grad, Y, S, SY


def _direction(grad, Y, S, SY, m: int, history_start: int) -> torch.Tensor:
    P, N = grad.shape
    d = torch.empty_like(grad)
    q_buf = torch.empty(P, N, dtype=torch.float64, device=grad.device)
    small = torch.empty(4 * P * Y.shape[1], dtype=torch.float64, device=grad.device)
    for buf in (d, q_buf, small):
        buf.fill_(float("nan"))
    _bridge.lbfgs_op(0, [grad, Y, S, SY, q_buf, small, d], m, history_start)
    return d


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    ("poses", "capacity", "width"), [(3, 0, 17), (3, 4, 1025), (65536, 0, 1)]
)
def test_empty_history_direction(
    torch_device: torch.device,
    dtype: torch.dtype,
    poses: int,
    capacity: int,
    width: int,
) -> None:
    """An empty history gives steepest descent even with stale history slots."""
    grad = torch.arange(-width, (poses - 1) * width, dtype=dtype, device=torch_device)
    grad = grad.reshape(poses, width)
    Y = torch.full(
        (poses, capacity, width), torch.nan, dtype=torch.float64, device=torch_device
    )
    S = torch.full_like(Y, torch.nan)
    SY = Y.new_full((poses, capacity, capacity), torch.nan)
    d = _direction(grad, Y, S, SY, m=0, history_start=0)
    torch.testing.assert_close(d, -grad, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("P", "M_cap", "m", "history_start"),
    [
        (1, 4, 4, 0),
        (3, 40, 8, 7),
        (3, 40, 9, 8),
        (3, 40, 20, 7),
        (2, 32, 32, 31),
        (3, 40, 37, 11),
        (2, 64, 64, 63),
        (1, 256, 256, 97),
    ],
)
def test_cuda_direction_matches_cpu_fp64(P, M_cap, m, history_start):
    """CUDA triangular solves (right-looking lower) match the CPU two-loop."""
    grad, Y, S, SY = _history(P, M_cap, 300, m, torch.float64)
    expected = _direction(grad, Y, S, SY, m, history_start)
    dev = torch.device("cuda")
    actual = _direction(
        grad.to(dev), Y.to(dev), S.to(dev), SY.to(dev), m, history_start
    ).cpu()
    scale = expected.abs().max()
    assert (actual - expected).abs().max() <= 1e-12 * scale
