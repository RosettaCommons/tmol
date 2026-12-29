import gc
import weakref

import pytest
import torch

from tmol.score.common._cuda_graph import (
    CapturedScoringGraph,
    _capture_stream,
    _capture_with_oom_retry,
    _InferenceCUDAGraph,
)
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


class _FnModule(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def _assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _assert_exact_fwd_and_grads(actual, expected, inputs):
    _assert_exact(actual, expected)
    _assert_exact(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
    )


def _val_and_grads(out, inputs):
    return out, torch.autograd.grad(out.sum(), inputs)


def _make_capture(
    device,
    dtype=torch.float32,
    *,
    sample_dtype=None,
    trainable=True,
    unused_coords=False,
):
    module = _ScoringExample(device, dtype, trainable, unused_coords)
    sample = torch.zeros((3, 5), device=device, dtype=sample_dtype, requires_grad=True)
    return module, sample, CapturedScoringGraph(module, sample)


@pytest.mark.parametrize("trainable,layout", [(False, "strided"), (True, "negative")])
def test_cuda_scoring_capture_replays_values_and_parameter_gradients(
    torch_device, trainable, layout
):
    dtype = torch.float32
    module, _, capture = _make_capture(
        torch_device, dtype, sample_dtype=dtype, trainable=trainable
    )
    replays = []
    for shift in (0, -2):
        coords = (
            torch.arange(15, device=torch_device, dtype=dtype).reshape(3, 5) + shift
        ) / 8
        coords = (
            coords.T.contiguous().T if layout == "strided" else torch._neg_view(coords)
        )
        coords = coords.detach().requires_grad_(True)
        inputs = (coords, module.weight) if trainable else (coords,)
        actual = capture(coords)
        expected = coords.square() * module.weight + module.offset
        replays.append(
            (_val_and_grads(actual, inputs), _val_and_grads(expected, inputs))
        )

    # The second backward must leave the first result and gradients intact.
    for result, reference in replays:
        _assert_exact(result, reference)
    capture.eval()
    _assert_exact(capture(coords), coords * module.weight - module.offset)


def test_cuda_scoring_replays_pending_backwards(torch_device):
    module = _ScoringExample(torch_device, torch.float32)
    x = torch.ones((3, 5), device=torch_device, requires_grad=True)
    y = torch.full_like(x, 4, requires_grad=True)
    capture = CapturedScoringGraph(module, torch.zeros_like(x, requires_grad=True))
    a, b = capture(x), capture(y)
    # Both backwards need their own coordinates and forward intermediates.
    inputs = (x, y, module.weight)
    torch.testing.assert_close(
        torch.autograd.grad((a + 2 * b).sum(), inputs, retain_graph=True),
        torch.autograd.grad((module(x) + 2 * module(y)).sum(), inputs),
    )
    torch.testing.assert_close((a, b), (module(x), module(y)))
    torch.testing.assert_close(
        torch.autograd.grad(b.sum(), y), (2 * y * module.weight,)
    )


def test_cuda_scoring_capture_preserves_unused_coordinate_gradients(torch_device):
    module, sample, capture = _make_capture(torch_device, unused_coords=True)
    coords = torch.ones_like(sample, requires_grad=True)
    coord_grad, weight_grad = torch.autograd.grad(
        capture(coords).sum(), (coords, module.weight), allow_unused=True
    )
    assert coord_grad is None
    _assert_exact(weight_grad, torch.full_like(module.weight, 3))


def test_cuda_scoring_capture_lives_until_pending_backward_finishes(torch_device):
    gc.collect()
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        module, sample, capture = _make_capture(
            torch_device, torch.float64, sample_dtype=torch.float64
        )
        capture_ref, module_ref = weakref.ref(capture), weakref.ref(module)
        coords = torch.ones_like(sample, requires_grad=True)
        output = capture(coords)
        weight = module.weight
        del capture, module, sample
        assert capture_ref() is not None and module_ref() is not None
        coord_grad, weight_grad = torch.autograd.grad(output.sum(), (coords, weight))
        del output
        assert capture_ref() is None and module_ref() is None
        # Returned gradients own their storage even after the graphs die.
        _assert_exact(coord_grad, 2 * weight.expand_as(coords))
        _assert_exact(weight_grad, torch.full_like(weight, 3))
    finally:
        if gc_enabled:
            gc.enable()


@pytest.mark.parametrize("device_index", [0, 1])
def test_cuda_scoring_capture_preserves_device_and_caller_stream(device_index):
    if torch.cuda.device_count() <= device_index:
        pytest.skip("Requested CUDA device is unavailable")
    original_device = torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    module, sample, capture = _make_capture(device)
    assert torch.cuda.current_device() == original_device
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        coords = torch.full_like(sample, 2, requires_grad=True)
        score = capture(coords)
        (grad,) = torch.autograd.grad(score.sum(), coords)
    stream.synchronize()
    _assert_exact(score, 4 * module.weight.expand_as(coords) + module.offset)
    _assert_exact(grad, 4 * module.weight.expand_as(coords))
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
        _assert_exact_fwd_and_grads(actual, expected, (coords, module.weight))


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
    _assert_exact(actual, expected)
    (actual_wgrad,) = torch.autograd.grad(actual.sum(), (module.weight,))
    (expected_wgrad,) = torch.autograd.grad(expected.sum(), (module.weight,))
    _assert_exact(actual_wgrad, expected_wgrad)


def test_cuda_graph_handles_aliased_views(torch_device):
    scale = torch.arange(1, 10, device=torch_device, dtype=torch.float32).reshape(3, 3)

    def fn(x):
        return (x * scale).sum()

    base = torch.arange(9, device=torch_device, dtype=torch.float32).reshape(3, 3)

    graph = _InferenceCUDAGraph(fn, base)
    expanded = graph._coords[:1].expand(3, 3)
    _assert_exact(graph(expanded), fn(expanded.clone()))
    graph2 = _InferenceCUDAGraph(fn, base)
    with pytest.raises(RuntimeError, match="single memory location"):
        graph2(graph2._coords.transpose(0, 1))

    sample = base.clone().requires_grad_(True)
    capture = CapturedScoringGraph(_FnModule(fn), sample)
    exp_view = sample[:1].expand(3, 3)
    _assert_exact(capture(exp_view), fn(exp_view.clone()))
    with pytest.raises(RuntimeError, match="single memory location"):
        capture(sample.transpose(0, 1))

    sq_sample = torch.arange(
        4, device=torch_device, dtype=torch.float32
    ).requires_grad_(True)
    sq_cap = CapturedScoringGraph(_FnModule(lambda x: x.square().sum()), sq_sample)
    same_view = sq_sample.view_as(sq_sample)
    out1 = sq_cap(same_view)
    out2 = sq_cap(same_view)
    (grad,) = torch.autograd.grad(out1 + out2, (sq_sample,))
    _assert_exact(grad, 4.0 * sq_sample.detach())

    neg_graph = _InferenceCUDAGraph(lambda x: x, base)
    pos_out = neg_graph(base)
    neg_out = neg_graph(pos_out._neg_view())
    _assert_exact(neg_out, -base)


@pytest.mark.parametrize("capture", [_InferenceCUDAGraph, CapturedScoringGraph])
@pytest.mark.parametrize("fail_in", ["warmup", "recording"])
def test_cuda_scoring_failure_joins_caller(torch_device, capture, fail_in, monkeypatch):
    caller = torch.cuda.Stream(device=torch_device)
    streams, waits = [], []
    wait_stream = torch.cuda.Stream.wait_stream

    def track_wait(stream, other):
        waits.append((stream, other))
        wait_stream(stream, other)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", track_wait)

    def forward(x):
        streams.append(torch.cuda.current_stream())
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("recording failed")
        torch.cuda._sleep(100_000_000)
        marker.fill_(17)
        if fail_in == "warmup":
            raise ValueError("warmup failed")
        return x.square()

    with torch.cuda.stream(caller):
        marker = torch.zeros(1, device=torch_device)
        sample = torch.zeros_like(marker, requires_grad=True)
        with pytest.raises(ValueError, match=f"{fail_in} failed"):
            capture(_FnModule(forward), sample)
        assert torch.cuda.current_stream() == caller
        observed = marker.clone()
    caller.synchronize()
    assert len(streams) == (1 if fail_in == "warmup" else 2)
    assert streams[0] != caller and all(s == streams[0] for s in streams)
    streams[0].synchronize()  # Finish the write even if the join regressed.
    assert observed.item() == 17
    # Graph teardown can itself outlast the queued write on some drivers.
    assert (streams[0], caller) in waits and (caller, streams[0]) in waits


@pytest.mark.parametrize("capture", [_InferenceCUDAGraph, CapturedScoringGraph])
def test_cuda_scoring_retries_allocator_oom(torch_device, capture, monkeypatch):
    if torch.cuda.get_allocator_backend() != "native":
        pytest.skip("Requires the native caching allocator's process memory limit")
    size = 32 * 1024**2
    calls, outputs = [], []
    warmup_done = torch.cuda.Event()

    def workspace(x):
        return x.new_empty(size // x.element_size())[:1].copy_(x)

    class Workspace(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return workspace(x)

        @staticmethod
        def backward(ctx, grad):
            calls.append(("backward", torch.cuda.is_current_stream_capturing()))
            return workspace(grad)

    def forward(x):
        recording = torch.cuda.is_current_stream_capturing()
        calls.append(("forward", recording))
        y = Workspace.apply(x)
        if recording:
            outputs.append(weakref.ref(y))
        output = workspace(y) if capture is _InferenceCUDAGraph else y
        if not recording:
            torch.cuda._sleep(100_000_000)
            warmup_done.record()
        return output

    sample = torch.ones(1, device=torch_device, requires_grad=True)
    torch.cuda.empty_cache()
    previous = torch.cuda.get_per_process_memory_fraction(torch_device)
    # Warmup caches two 32 MiB workspaces; a fourth forces releasing warmup blocks.
    total = torch.cuda.get_device_properties(torch_device).total_memory
    limit = (torch.cuda.memory_reserved(torch_device) + 3 * size + size // 4) / total
    empty_cache = torch.cuda.empty_cache

    def release_warmup_cache():
        assert warmup_done.query(), "pending warmup work during OOM recovery"
        assert outputs[0]() is None, "OOM traceback still owns pool storage"
        empty_cache()

    try:
        torch.cuda.set_per_process_memory_fraction(min(previous, limit), torch_device)
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "empty_cache", release_warmup_cache)
            graph = capture(_FnModule(forward), sample)
    finally:
        torch.cuda.set_per_process_memory_fraction(previous, torch_device)
        torch.cuda.empty_cache()
    stages = ["forward"] if capture is _InferenceCUDAGraph else ["forward", "backward"]
    assert calls == [(stage, rec) for rec in (False, True, True) for stage in stages]
    x = torch.full_like(sample, 7, requires_grad=True)
    y = graph(x)
    torch.testing.assert_close(y, x)
    if capture is CapturedScoringGraph:
        (grad,) = torch.autograd.grad(y, x, torch.full_like(y, 3))
        torch.testing.assert_close(grad, torch.full_like(x, 3))


@pytest.mark.parametrize("capture", [_InferenceCUDAGraph, CapturedScoringGraph])
@pytest.mark.parametrize("error", [ValueError, torch.cuda.OutOfMemoryError])
def test_cuda_scoring_propagates_recording_failure(
    torch_device, capture, error, monkeypatch
):
    calls, failed_outputs = [], []
    capture_end = torch.cuda.CUDAGraph.capture_end

    def failed_end(graph):
        capture_end(graph)
        raise RuntimeError("capture_end failed")

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_end", failed_end)

    def forward(x):
        recording = torch.cuda.is_current_stream_capturing()
        calls.append(recording)
        y = x.square()
        if recording:
            failed_outputs.append(weakref.ref(y))
            raise error("recording failed")
        return y

    sample = torch.ones(1, device=torch_device, requires_grad=True)
    with pytest.raises(error, match="recording failed") as failure:
        capture(_FnModule(forward), sample)
    assert "capture_end failed" in failure.value.__notes__[0]
    if error is torch.cuda.OutOfMemoryError:
        assert calls == [False, True, True]
        assert all(ref() is None for ref in failed_outputs)
    else:
        assert calls == [False, True]


@pytest.mark.parametrize("fail_at", ["sync", "cache"])
def test_cuda_scoring_recovery_failure_preserves_oom(monkeypatch, fail_at):
    oom = torch.cuda.OutOfMemoryError("record failed")
    calls = []

    def step(name):
        calls.append(name)
        if name == "record":
            raise oom
        if name == fail_at:
            raise RuntimeError(f"{name} failed")

    monkeypatch.setattr(torch.cuda.Stream, "synchronize", lambda self: step("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: step("cache"))
    with pytest.raises(torch.cuda.OutOfMemoryError) as failure:
        _capture_with_oom_retry(step, "record")
    assert failure.value is oom and f"{fail_at} failed" in oom.__notes__[0]
    assert calls == ["record", "sync"] + (["cache"] if fail_at == "cache" else [])


@pytest.mark.parametrize("body_fails", [False, True])
def test_cuda_scoring_join_failure_preserves_primary(
    torch_device, monkeypatch, body_fails
):
    caller = torch.cuda.current_stream(torch_device)
    wait_stream = torch.cuda.Stream.wait_stream
    join_error, body_error = RuntimeError("join failed"), ValueError("body failed")

    def fail_join(stream, other):
        if stream == caller:
            raise join_error
        wait_stream(stream, other)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", fail_join)
    expected = body_error if body_fails else join_error
    try:
        raise LookupError("unrelated outer exception")
    except LookupError:
        with pytest.raises(type(expected)) as failure, _capture_stream(torch_device):
            if body_fails:
                raise body_error
    assert failure.value is expected
    if body_fails:
        assert "join failed" in body_error.__notes__[0]
