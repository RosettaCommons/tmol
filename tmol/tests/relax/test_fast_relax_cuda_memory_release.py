from contextlib import contextmanager, nullcontext
import gc
from threading import Event, Thread
from types import SimpleNamespace
import weakref

import pytest
import torch

import tmol
import tmol.relax._fast_relax as relax
from tmol.score.common import _cuda_graph as cg


class _Graph:
    def replay(self):
        pass


@contextmanager
def _without_cyclic_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@pytest.fixture
def cpu_inputs(ubq_pdb):
    dev = torch.device("cpu")
    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=dev, residue_end=5, optimize_hydrogens=False
    )
    return pose, tmol.beta2016_score_function(device=dev)


@pytest.mark.parametrize("kinematic", [False, True])
@pytest.mark.parametrize("replace", [False, True])
def test_release_graph_owners_without_cyclic_gc(
    monkeypatch, cpu_inputs, kinematic, replace
):
    pose, sf = cpu_inputs
    cls = tmol.KinematicRelaxMinimizer if kinematic else tmol.CartesianRelaxMinimizer
    minimizer = cls(max_iter=1)
    minimizer(pose, sf)
    runner = minimizer.minimizer
    net = runner.network
    scorer = net.whole_pose_scoring_module
    refs = [weakref.ref(net), weakref.ref(scorer)]

    def graph(owner):
        # A graph may retain Python objects for the lifetime of its capture.
        g = _Graph()
        g.owner = owner
        refs.append(weakref.ref(g))
        return g

    def record_forward(module, coords):
        return graph(module), module(coords)

    monkeypatch.setattr(cg, "_capture_stream", lambda dev: nullcontext())
    monkeypatch.setattr(cg, "_record_forward", record_forward)
    capture = cg._InferenceCUDAGraph(scorer, pose.coords)
    scorer._cuda_graphs["forward"] = scorer.weights, capture
    plan = scorer._whole_pose_plan
    plan._vg_graphs[0] = (graph(plan),)
    plan._last_vg = 0, plan._vg_graphs[0]
    opt = runner.optimizer
    opt._outer_graph_cache = (0, weakref.ref(net), graph(opt), None)
    if kinematic:
        net._direct_cg = (graph(net),)
        net._cuda_graphs["forward"] = scorer.weights, capture
    with _without_cyclic_gc():
        del capture, plan, net, scorer, opt
        if replace:
            minimizer(pose, sf.clone())
        else:
            minimizer.release_retained_state()
        assert all(ref() is None for ref in refs)


def test_pending_backward_outlives_minimizer(monkeypatch, cpu_inputs):
    tapes = []

    class AddOne(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            tapes.append(weakref.ref(ctx))
            return x + 1

        @staticmethod
        def backward(ctx, up):
            return up

    class Module(torch.nn.Module):
        def forward(self, x):
            return AddOne.apply(x)

    pose, sf = cpu_inputs
    minimizer = tmol.CartesianRelaxMinimizer(max_iter=1)
    minimizer(pose, sf)
    monkeypatch.setattr(cg, "_capture_stream", lambda dev: nullcontext())
    monkeypatch.setattr(cg, "_record", lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _Graph)
    with _without_cyclic_gc():
        sample = torch.ones(3, requires_grad=True)
        capture = cg.CapturedScoringGraph(Module(), sample)
        scorer = minimizer.minimizer.network.whole_pose_scoring_module
        scorer._cuda_graphs["autograd"] = scorer.weights, capture
        ref = weakref.ref(capture._backward_graph)
        score = capture(sample)
        del capture, scorer
        minimizer.release_retained_state()
        assert ref() is not None  # The caller still owns a pending backward.
        (grad,) = torch.autograd.grad(score.sum(), sample)
        torch.testing.assert_close(grad, torch.ones_like(sample))
        del score
        assert ref() is None and all(tape() is None for tape in tapes)


@pytest.mark.parametrize(
    "device, slack, available, capturing, guarded, release, trim",
    [
        ("cuda:1", 2**31, True, False, False, True, True),
        ("cuda:1", 2**31 - 1, True, False, False, True, False),
        ("cpu", 2**32, True, False, False, True, False),
        ("cuda:1", 2**32, False, False, False, True, False),
        ("cuda:1", 2**32, True, True, False, True, False),
        ("cuda:1", 2**32, True, False, True, True, False),
        ("cuda:1", 2**32, True, False, False, False, False),
    ],
)
def test_fast_relax_trims_only_excess_idle_cuda_cache(
    monkeypatch, device, slack, available, capturing, guarded, release, trim
):
    pose = SimpleNamespace(device=torch.device(device))
    active = []
    trims = []
    retained = []

    def protocol(p, sf, *, minimizer, **kwargs):
        # Keep the wrapper alive to observe explicit teardown before trim.
        minimizer.minimizer.network = _Graph()
        retained.append(minimizer)
        return p

    @contextmanager
    def device_scope(dev):
        assert dev == pose.device and dev.type == "cuda" and available
        active.append(dev)
        try:
            yield
        finally:
            active.pop()

    def stream_capturing():
        assert active == [pose.device]
        return capturing

    def stats(dev):
        assert active == [dev] == [pose.device] and not (guarded or capturing)
        assert retained[0].minimizer.network is None
        return {
            "allocated_bytes.all.current": 1024,
            "reserved_bytes.all.current": 1024 + slack,
        }

    monkeypatch.setattr(torch.cuda, "device", device_scope)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", stream_capturing)
    monkeypatch.setattr(torch.cuda, "memory_stats", stats)
    # Separate reads can overestimate slack under concurrent allocation.
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 4 * 1024**3)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 2 * 1024**3)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: trims.append(active[-1]))
    monkeypatch.setattr(relax, "_check_finite_real_coords", lambda p: None)
    monkeypatch.setattr(relax, "_shared_fast_relax", protocol)
    with cg.capture_guard() if guarded else nullcontext():
        assert relax.fast_relax(pose, pose, release_between_stages=release) is pose
    assert trims == ([pose.device] if trim else [])


def test_fast_relax_does_not_trim_during_concurrent_capture(monkeypatch):
    pose = SimpleNamespace(device=torch.device("cuda:1"))
    entered, leave = Event(), Event()

    def capture():
        with cg.capture_guard():
            entered.set()
            leave.wait(10)

    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda dev: {
            "reserved_bytes.all.current": 2**31,
            "allocated_bytes.all.current": 0,
        },
    )
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: pytest.fail("concurrent trim")
    )
    monkeypatch.setattr(relax, "_check_finite_real_coords", lambda p: None)
    monkeypatch.setattr(relax, "_shared_fast_relax", lambda p, sf, **kw: p)
    thread = Thread(target=capture)
    thread.start()
    try:
        assert entered.wait(10)
        assert relax.fast_relax(pose, pose) is pose
    finally:
        leave.set()
        thread.join()


@pytest.mark.parametrize(
    "owned, failure, release",
    [
        (True, None, False),
        (True, "minimize", True),
        (True, "score", True),
        (False, None, False),
    ],
)
def test_fast_relax_minimizer_ownership(
    monkeypatch, cpu_inputs, owned, failure, release
):
    pose, sf = cpu_inputs
    external = None if owned else tmol.CartesianRelaxMinimizer(max_iter=1)
    refs = []
    original = tmol.CartesianRelaxMinimizer.__call__

    def track(minimizer, *args, **kwargs):
        minimizer.max_iter = 1
        result = original(minimizer, *args, **kwargs)
        runner = minimizer.minimizer
        refs.extend(
            map(
                weakref.ref,
                (
                    runner.optimizer,
                    runner.network,
                    runner.network.whole_pose_scoring_module,
                    runner.network.whole_pose_scoring_module._whole_pose_plan,
                ),
            )
        )
        if failure == "minimize":
            raise RuntimeError("failed minimize")
        return result

    monkeypatch.setattr(tmol.CartesianRelaxMinimizer, "__call__", track)
    if failure == "score":

        def fail_scoring(*args, **kwargs):
            raise RuntimeError("failed score")

        monkeypatch.setattr(
            relax._TorchRelaxExecution,
            "score_with_minimizer",
            staticmethod(fail_scoring),
        )
    with _without_cyclic_gc():
        with (
            pytest.raises(RuntimeError, match=f"failed {failure}")
            if failure
            else nullcontext()
        ) as error:
            out = relax.fast_relax(
                pose,
                sf,
                minimizer=external,
                schedule=[1.0],
                num_repeats=1,
                release_between_stages=release,
                seed=7,
            )
            assert torch.isfinite(out.coords).all()
        # On failure the live traceback still owns the shared protocol's minimizer.
        assert not failure or error.traceback
        assert len(refs) == 4
        if external is not None:
            assert refs[1]() is external.minimizer.network
            external.release_retained_state()
        assert all(ref() is None for ref in refs)


def test_owned_minimizer_preserves_original_error_on_cleanup_failure(monkeypatch):
    class BrokenMinimizer:
        def release_retained_state(self):
            raise RuntimeError("release failed")

    def failed_minimization(*args, **kwargs):
        raise ValueError("stage failed")

    pose = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(relax, "_check_finite_real_coords", lambda p: None)
    monkeypatch.setattr(relax, "CartesianRelaxMinimizer", BrokenMinimizer)
    monkeypatch.setattr(relax, "_shared_fast_relax", failed_minimization)
    with pytest.raises(ValueError, match="stage failed") as error:
        relax.fast_relax(pose, pose)
    assert any("release failed" in note for note in error.value.__notes__)
