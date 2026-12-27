import gc
import weakref

import pytest
import torch

from tmol.score.common._cuda_graph import CapturedScoringGraph
from tmol.tests import requires_cuda

pytestmark = [
    requires_cuda,
    pytest.mark.filterwarnings(
        "ignore:The AccumulateGrad node's stream does not match"
    ),
]


@pytest.fixture
def torch_device():
    return torch.device("cuda", torch.cuda.current_device())


class _ScoringExample(torch.nn.Module):
    def __init__(self, device, dtype, trainable=True, unused_coords=False):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(1, 6, device=device, dtype=dtype) / 4,
            requires_grad=trainable,
        )
        self.register_buffer("offset", torch.ones(5, device=device, dtype=dtype) / 2)
        self.unused_coords = unused_coords

    def forward(self, coords):
        if self.unused_coords:
            return self.weight.unsqueeze(0).expand(3, -1) + self.offset
        if self.training:
            return coords.square() * self.weight + self.offset
        return coords * self.weight - self.offset


@pytest.mark.parametrize("trainable,layout", [(False, "strided"), (True, "negative")])
def test_cuda_scoring_capture_replays_values_and_parameter_gradients(
    torch_device, trainable, layout
):
    dtype = torch.float32
    module = _ScoringExample(torch_device, dtype, trainable)
    sample = torch.zeros((3, 5), device=torch_device, dtype=dtype, requires_grad=True)
    capture = CapturedScoringGraph(module, sample)
    replays = []
    for shift in (0, -2):
        coords = (
            torch.arange(15, device=torch_device, dtype=dtype).reshape(3, 5) + shift
        ) / 8
        if layout == "strided":
            coords = coords.T.contiguous().T
        elif layout == "negative":
            coords = torch._neg_view(coords)
        coords = coords.detach().requires_grad_(True)
        actual = capture(coords)
        expected = coords.square() * module.weight + module.offset
        inputs = (coords, module.weight) if trainable else (coords,)
        actual_grads = torch.autograd.grad(actual.sum(), inputs)
        expected_grads = torch.autograd.grad(expected.sum(), inputs)
        replays.append(((actual, actual_grads), (expected, expected_grads)))

    # The second backward must leave the first result and gradients intact.
    for result, reference in replays:
        torch.testing.assert_close(result, reference, atol=0, rtol=0)
    capture.eval()
    torch.testing.assert_close(
        capture(coords), coords * module.weight - module.offset, atol=0, rtol=0
    )


def test_cuda_scoring_replays_pending_backwards(torch_device):
    module = _ScoringExample(torch_device, torch.float32)
    x = torch.ones((3, 5), device=torch_device, requires_grad=True)
    y = torch.full_like(x, 4, requires_grad=True)
    capture = CapturedScoringGraph(module, torch.zeros_like(x, requires_grad=True))
    a, b = capture(x), capture(y)
    # Both backwards need their own coordinates and forward intermediates.
    inputs = (x, y, module.weight)
    actual = torch.autograd.grad((a + 2 * b).sum(), inputs, retain_graph=True)
    expected = torch.autograd.grad((module(x) + 2 * module(y)).sum(), inputs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(a, module(x))
    torch.testing.assert_close(b, module(y))
    torch.testing.assert_close(
        torch.autograd.grad(b.sum(), y), (2 * y * module.weight,)
    )


def test_cuda_scoring_capture_preserves_unused_coordinate_gradients(torch_device):
    module = _ScoringExample(torch_device, torch.float32, unused_coords=True)
    sample = torch.zeros((3, 5), device=torch_device, requires_grad=True)
    capture = CapturedScoringGraph(module, sample)
    coords = torch.ones_like(sample, requires_grad=True)
    coord_grad, weight_grad = torch.autograd.grad(
        capture(coords).sum(), (coords, module.weight), allow_unused=True
    )
    assert coord_grad is None
    torch.testing.assert_close(
        weight_grad, torch.full_like(module.weight, 3), atol=0, rtol=0
    )


def test_cuda_scoring_capture_lives_until_pending_backward_finishes(torch_device):
    gc.collect()
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        module = _ScoringExample(torch_device, torch.float64)
        sample = torch.zeros(
            (3, 5), device=torch_device, dtype=torch.float64, requires_grad=True
        )
        capture = CapturedScoringGraph(module, sample)
        capture_ref = weakref.ref(capture)
        module_ref = weakref.ref(module)
        coords = torch.ones_like(sample, requires_grad=True)
        output = capture(coords)
        weight = module.weight
        del capture, module, sample
        assert capture_ref() is not None
        assert module_ref() is not None
        coord_grad, weight_grad = torch.autograd.grad(output.sum(), (coords, weight))
        del output
        assert capture_ref() is None
        assert module_ref() is None
        # Returned gradients own their storage even after the graphs die.
        torch.testing.assert_close(
            coord_grad, 2 * weight.expand_as(coords), atol=0, rtol=0
        )
        torch.testing.assert_close(
            weight_grad, torch.full_like(weight, 3), atol=0, rtol=0
        )
    finally:
        if gc_enabled:
            gc.enable()


@pytest.mark.parametrize("device_index", [0, 1])
def test_cuda_scoring_capture_preserves_device_and_caller_stream(device_index):
    if torch.cuda.device_count() <= device_index:
        pytest.skip("Requested CUDA device is unavailable")
    original_device = torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    module = _ScoringExample(device, torch.float32)
    sample = torch.zeros((3, 5), device=device, requires_grad=True)
    capture = CapturedScoringGraph(module, sample)
    assert torch.cuda.current_device() == original_device
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        coords = torch.full_like(sample, 2, requires_grad=True)
        score = capture(coords)
        (grad,) = torch.autograd.grad(score.sum(), coords)
    stream.synchronize()
    torch.testing.assert_close(
        score, 4 * module.weight.expand_as(coords) + module.offset, atol=0, rtol=0
    )
    torch.testing.assert_close(
        grad, 4 * module.weight.expand_as(coords), atol=0, rtol=0
    )
    assert torch.cuda.current_device() == original_device


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_scoring_capture_preserves_uncached_autocast(torch_device, dtype):
    module = torch.nn.Linear(5, 3, bias=False, device=torch_device)
    with torch.no_grad():
        module.weight.copy_(torch.arange(15, device=torch_device).reshape(3, 5) / 8)
    sample = torch.zeros((4, 5), device=torch_device, requires_grad=True)
    with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
        capture = CapturedScoringGraph(module, sample)
    for shift in (0, -2):
        coords = (
            (torch.arange(20, device=torch_device).reshape(4, 5) + shift) / 8
        ).requires_grad_(True)
        with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
            actual = capture(coords)
            expected = torch.nn.functional.linear(coords, module.weight)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual_grads = torch.autograd.grad(actual.sum(), (coords, module.weight))
        expected_grads = torch.autograd.grad(expected.sum(), (coords, module.weight))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)


@pytest.mark.parametrize(
    "misuse",
    [
        "forward_hook",
        "forward_pre_hook",
        "full_backward_hook",
        "full_backward_pre_hook",
        "trainable_buffer",
    ],
)
def test_cuda_scoring_capture_rejects_hooks_and_trainable_buffers(torch_device, misuse):
    inner = _ScoringExample(torch_device, torch.float32)
    if misuse == "trainable_buffer":
        inner.offset.requires_grad_(True)
    else:
        getattr(inner, f"register_{misuse}")(lambda *args: None)
    sample = torch.zeros((3, 5), device=torch_device, requires_grad=True)
    match = "requires_grad=False" if misuse == "trainable_buffer" else "have hooks"
    with pytest.raises(AssertionError, match=match):
        CapturedScoringGraph(torch.nn.Sequential(inner), sample)


def test_cuda_scoring_capture_trainable_weights_without_coord_grad(torch_device):
    module = _ScoringExample(torch_device, torch.float32, trainable=True)
    sample = torch.randn((3, 5), device=torch_device, dtype=torch.float32)
    capture = CapturedScoringGraph(module, sample)
    coords = torch.randn((3, 5), device=torch_device, dtype=torch.float32)
    actual = capture(coords)
    expected = coords.square() * module.weight + module.offset
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    (actual_wgrad,) = torch.autograd.grad(actual.sum(), (module.weight,))
    (expected_wgrad,) = torch.autograd.grad(expected.sum(), (module.weight,))
    torch.testing.assert_close(actual_wgrad, expected_wgrad, atol=0, rtol=0)


def test_cuda_graph_handles_aliased_views(torch_device):
    from tmol.score.common._cuda_graph import _InferenceCUDAGraph

    scale = torch.arange(1, 10, device=torch_device, dtype=torch.float32).reshape(3, 3)

    def fn(x):
        return (x * scale).sum()

    base = torch.arange(9, device=torch_device, dtype=torch.float32).reshape(3, 3)
    graph = _InferenceCUDAGraph(fn, base)
    expanded = graph._coords[:1].expand(3, 3)
    torch.testing.assert_close(graph(expanded), fn(expanded.clone()), atol=0, rtol=0)

    graph2 = _InferenceCUDAGraph(fn, base)
    with pytest.raises(RuntimeError, match="single memory location"):
        graph2(graph2._coords.transpose(0, 1))

    class _ScaleModule(torch.nn.Module):
        def forward(self, x):
            return (x * scale).sum()

    sample = base.clone().requires_grad_(True)
    capture = CapturedScoringGraph(_ScaleModule(), sample)
    exp_view = sample[:1].expand(3, 3)
    torch.testing.assert_close(capture(exp_view), fn(exp_view.clone()), atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="single memory location"):
        capture(sample.transpose(0, 1))

    class _SquareModule(torch.nn.Module):
        def forward(self, x):
            return x.square().sum()

    sq_sample = torch.arange(
        4, device=torch_device, dtype=torch.float32
    ).requires_grad_(True)
    sq_cap = CapturedScoringGraph(_SquareModule(), sq_sample)
    same_view = sq_sample.view_as(sq_sample)
    out1 = sq_cap(same_view)
    out2 = sq_cap(same_view)
    (grad,) = torch.autograd.grad(out1 + out2, (sq_sample,))
    torch.testing.assert_close(grad, 4.0 * sq_sample.detach(), atol=0, rtol=0)

    neg_graph = _InferenceCUDAGraph(lambda x: x, base)
    pos_out = neg_graph(base)
    neg_out = neg_graph(pos_out._neg_view())
    torch.testing.assert_close(neg_out, -base, atol=0, rtol=0)
