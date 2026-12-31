"""CUDA scoring capture with ownership that follows its pending backwards."""

from collections.abc import Iterator
from contextlib import contextmanager
import gc
import threading
import traceback
import warnings

import torch

from tmol.score.common._scoring_module import (
    _forward_ad,
    _has_forward_ad_or_functorch,
    _is_functorch_wrapped_tensor,
    _peek_functorch,
)

_CAPTURE_LOCK = threading.RLock()
_CAPTURE_STATE = threading.local()
_CUDA_EMPTY_CACHE_SLACK_BYTES = 2 * 1024**3


def in_capture_guard() -> bool:
    """Return whether the current thread is inside ``capture_guard()``."""
    return getattr(_CAPTURE_STATE, "depth", 0) > 0


def _trim_cuda_cache(device: torch.device) -> None:
    """Trim excessive allocator slack without racing a TMol capture."""
    if device.type != "cuda" or in_capture_guard() or not torch.cuda.is_available():
        return
    if not _CAPTURE_LOCK.acquire(blocking=False):
        return
    try:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return
            # Read both counters from one snapshot, even if other threads are allocating.
            stats = torch.cuda.memory_stats(device)
            slack = stats.get("reserved_bytes.all.current", 0) - stats.get(
                "allocated_bytes.all.current", 0
            )
            if slack >= _CUDA_EMPTY_CACHE_SLACK_BYTES:
                torch.cuda.empty_cache()
    finally:
        _CAPTURE_LOCK.release()


@contextmanager
def capture_guard():
    """Serialize CUDA capture and keep cyclic finalizers outside recording."""
    with _CAPTURE_LOCK:
        enabled = gc.isenabled()
        gc.disable()
        _CAPTURE_STATE.depth = getattr(_CAPTURE_STATE, "depth", 0) + 1
        try:
            yield
        finally:
            _CAPTURE_STATE.depth -= 1
            if enabled:
                gc.enable()


def capture_scoring_graphs(graphs, weights, example, mode, *, forward, autograd):
    """Keep each replay tied to the weight buffer used during capture."""
    if mode not in ("forward", "forward_backward", "both"):
        raise ValueError(f"unsupported CUDA graph mode: {mode!r}")

    def needs_capture(key):
        entry = graphs.get(key)
        return (
            entry is None
            or entry[0] is not weights
            or (key == "autograd" and not entry[1].matches_trainable())
        )

    if mode in ("forward", "both") and needs_capture("forward"):
        graphs["forward"] = weights, _InferenceCUDAGraph(forward, example)
    if mode in ("forward_backward", "both") and needs_capture("autograd"):
        sample = example.detach().clone().requires_grad_(True)
        with (
            torch.cuda.device(sample.device),
            torch.enable_grad(),
            warnings.catch_warnings(),
        ):
            warnings.filterwarnings(
                "ignore", message="The AccumulateGrad node's stream does not match"
            )
            graphs["autograd"] = weights, CapturedScoringGraph(autograd, sample)


def replay_scoring_graph(graphs, scorer, coords):
    """Replay for the current inputs, or let the caller use eager scoring."""
    if not graphs:
        return None
    if not isinstance(coords, torch.Tensor):
        raise TypeError(
            f"expected torch.Tensor coordinates, got {type(coords).__name__}"
        )
    weights = scorer.weights
    if _forward_ad._current_level >= 0 or _peek_functorch() is not None:
        if (
            _has_forward_ad_or_functorch(coords)
            or _has_forward_ad_or_functorch(weights)
            or any(
                _has_forward_ad_or_functorch(p)
                for p in getattr(scorer, "_score_parameters", ())
            )
            or any(
                _has_forward_ad_or_functorch(cs.constraint_params)
                for cs, _, _ in getattr(scorer, "_constraint_param_snapshots", ())
            )
        ):
            return None
    elif _is_functorch_wrapped_tensor(coords) or _is_functorch_wrapped_tensor(weights):
        return None
    changed = getattr(scorer, "_constraint_params_changed", None)
    if changed is not None and changed():
        return None
    grad = torch.is_grad_enabled() and (coords.requires_grad or weights.requires_grad)
    entry = graphs.get("autograd" if grad else "forward")
    if entry is None:
        return None
    captured_weights, graph = entry
    if captured_weights is not weights or scorer._requires_eager_terms():
        return None
    if not grad:
        return graph(coords)
    # Only registered Parameters participate in the captured backward.
    if not graph.matches_trainable() or (
        weights.requires_grad and not isinstance(weights, torch.nn.Parameter)
    ):
        return None
    return graph._replay(coords)


def _validate_graph_input(coords, sample):
    if coords.shape != sample.shape:
        raise ValueError(
            "CUDA graph coordinates must have shape "
            f"{tuple(sample.shape)}; got {tuple(coords.shape)}"
        )
    if coords.dtype != sample.dtype:
        raise TypeError(
            f"CUDA graph coordinates must have dtype {sample.dtype}; got {coords.dtype}"
        )
    if coords.device != sample.device:
        raise ValueError(
            f"CUDA graph coordinates must be on {sample.device}; got {coords.device}"
        )


def _same_logical_buffer(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a is b or (
        a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype == b.dtype
        and a.is_neg() == b.is_neg()
        and a.is_conj() == b.is_conj()
    )


@contextmanager
def _capture_stream(device: torch.device) -> Iterator[torch.cuda.Stream]:
    """Fork from the caller and join even if warmup or recording fails."""
    with torch.cuda.device(device):
        caller = torch.cuda.current_stream()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(caller)
        primary_error = None
        try:
            with torch.cuda.stream(stream):
                yield stream
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                caller.wait_stream(stream)
            except Exception as join_error:
                if primary_error is None:
                    raise
                primary_error.add_note(
                    f"CUDA caller stream join also failed: {join_error}"
                )
            finally:
                del primary_error  # Do not retain the traceback in its own frame.


@contextmanager
def _record(graph, pool=None, *, capture_error_mode="global"):
    # torch.cuda.graph drains the entire device and empties both allocators at
    # entry. Here warmup and recording are ordered on the same private stream.
    graph.capture_begin(pool=pool, capture_error_mode=capture_error_mode)
    try:
        yield
    except BaseException as error:
        try:
            graph.capture_end()
        except Exception as end_error:
            error.add_note(f"CUDA capture_end also failed: {end_error}")
        raise
    else:
        graph.capture_end()


def _capture_with_oom_retry(record, *args):
    # Warmup allocations can sit unused in the ordinary allocator while the
    # graph needs a fresh private pool. Drain caches only after a real OOM.
    for retry in (False, True):
        try:
            return record(*args)
        except torch.cuda.OutOfMemoryError as error:
            # Failed frames own graphs and pool tensors, including any saved by
            # autograd. Drop them before empty_cache, also on a terminal OOM.
            traceback.clear_frames(error.__traceback__)
            if retry:
                raise
            try:
                torch.cuda.current_stream().synchronize()
                torch.cuda.empty_cache()
            except Exception as recovery_error:
                error.add_note(f"CUDA OOM recovery also failed: {recovery_error}")
            else:
                continue
            raise


def _record_forward(module, coords, pool=None):
    graph = torch.cuda.CUDAGraph()
    with _record(graph, pool):
        output = module(coords)
    return graph, output


def _record_autograd(module, coords, differentiable):
    pool = torch.cuda.graph_pool_handle()
    forward, output = _record_forward(module, coords, pool)
    if not output.requires_grad or not differentiable:
        return forward, output, None, None, ()
    grad_output = torch.empty_like(output)
    backward = torch.cuda.CUDAGraph()
    with _record(backward, pool):
        gradients = torch.autograd.grad(
            output, differentiable, grad_output, allow_unused=True
        )
    return forward, output, backward, grad_output, gradients


def _replay_with_input(graph, buffer, value):
    if not _same_logical_buffer(value, buffer):
        buffer.copy_(value)
    graph.replay()


class _InferenceCUDAGraph:
    """Forward-only graph replay with a fixed-address input buffer."""

    def __init__(self, module, example_coords):
        self._coords = example_coords.detach().clone()
        with capture_guard(), _capture_stream(example_coords.device), torch.no_grad():
            module(self._coords)
            self._graph, self._output = _capture_with_oom_retry(
                _record_forward, module, self._coords
            )

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        _validate_graph_input(coords, self._coords)
        _replay_with_input(self._graph, self._coords, coords)
        return self._output


class _ReplayScoringGraph(torch.autograd.Function):
    @staticmethod
    def forward(ctx, capture, coords, *trainable_parameters):
        ctx.capture = capture
        ctx.save_for_backward(coords, *capture._parameters_for_capture)
        token = object()
        ctx.token = capture._pending[0] = token
        _replay_with_input(capture._forward_graph, capture._coords, coords)
        return capture._output.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        capture = ctx.capture
        if capture._backward_graph is None:
            return capture._empty_grads
        # Accessing saved_tensors enforces PyTorch's in-place version checks.
        coords = ctx.saved_tensors[0]
        if capture._pending[0] is not ctx.token:
            _replay_with_input(capture._forward_graph, capture._coords, coords)
        capture._pending[0] = None
        _replay_with_input(capture._backward_graph, capture._grad_output, grad_output)
        grad_inputs = capture._grad_inputs
        if len(grad_inputs) == 1:
            g0 = grad_inputs[0]
            return None, (
                g0.clone() if ctx.needs_input_grad[1] and g0 is not None else None
            )
        return (None,) + tuple(
            grad.clone() if needed and grad is not None else None
            for grad, needed in zip(grad_inputs, ctx.needs_input_grad[1:])
        )


class CapturedScoringGraph(torch.nn.Module):
    """Capture one coordinate-input, tensor-output scoring module."""

    def __init__(self, module: torch.nn.Module, example_coords: torch.Tensor):
        super().__init__()
        if torch.is_autocast_enabled() and torch.is_autocast_cache_enabled():
            raise RuntimeError("Captured scoring requires autocast cache_enabled=False")
        for name, child in module.named_modules():
            if (
                child._backward_hooks
                or child._backward_pre_hooks
                or child._forward_hooks
                or child._forward_pre_hooks
            ):
                raise AssertionError(
                    f"Scoring modules must not have hooks before capture: {name or 'the module'}"
                )
        if any(buffer.requires_grad for buffer in module.buffers()):
            raise AssertionError(
                "Captured scoring buffers must have requires_grad=False"
            )
        self.module = module
        self.training = module.training
        self._graph_training_state = module.training
        self._coords = example_coords
        self._pending = [None]
        self._parameters_for_capture = tuple(module.parameters())
        self._param_trainable = tuple(
            (p, p.requires_grad) for p in self._parameters_for_capture
        )
        self._trainable_parameters = tuple(p for p, req in self._param_trainable if req)
        inputs = (example_coords,) + self._trainable_parameters
        differentiable = tuple(value for value in inputs if value.requires_grad)

        with (
            capture_guard(),
            _capture_stream(example_coords.device),
            torch.enable_grad(),
        ):
            output = module(example_coords)
            if output.requires_grad and differentiable:
                torch.autograd.grad(
                    output, differentiable, torch.zeros_like(output), allow_unused=True
                )
            del output
            (
                self._forward_graph,
                self._output,
                self._backward_graph,
                self._grad_output,
                gradients,
            ) = _capture_with_oom_retry(
                _record_autograd, module, example_coords, differentiable
            )
        gradient_iter = iter(gradients)
        self._grad_inputs = tuple(
            next(gradient_iter) if value.requires_grad and gradients else None
            for value in inputs
        )
        self._empty_grads = (None,) * (len(inputs) + 1)

    def matches_trainable(self) -> bool:
        return all(p.requires_grad is req for p, req in self._param_trainable)

    def _replay(self, coords: torch.Tensor) -> torch.Tensor:
        if self.module.training != self._graph_training_state:
            return self.module(coords)
        _validate_graph_input(coords, self._coords)
        return _ReplayScoringGraph.apply(self, coords, *self._trainable_parameters)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self._replay(coords)
