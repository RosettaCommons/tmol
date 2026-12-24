"""Weak identity cache publication must respect owner and CUDA lifetimes."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading

import pytest
import torch

from tests.scientific.database import Owner, cached_resolver
from tmol.tests._torch import requires_cuda
from tmol.utility.weak_identity_cache import WeakIdentityLRU, _cuda_devices


def test_cuda_devices_skips_uninitialized_cuda(monkeypatch):
    @dataclass
    class _Forbidden:
        x: int = 1

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        "tmol.utility.weak_identity_cache._plan_for_type",
        lambda cls: (_ for _ in ()).throw(AssertionError("should not plan types")),
    )
    assert _cuda_devices(_Forbidden()) == set()


def test_cuda_devices_host_only_marker_applies_to_exact_class_only(monkeypatch):
    @dataclass
    class _HostOnly:
        _tmol_host_only = True
        payload: object

    @dataclass
    class _HostOnlySubclass(_HostOnly):
        extra: object = None

    class _FakeCudaTensor(torch.Tensor):
        pass

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)

    class _MockTensor:
        device = torch.device("cuda:0")

    monkeypatch.setattr(
        "tmol.utility.weak_identity_cache._plan_for_type",
        lambda cls, _orig=_cuda_devices.__globals__["_plan_for_type"]: (
            (1, None) if cls is _MockTensor else _orig(cls)
        ),
    )
    fake = _MockTensor()

    # Exact host-only class is skipped without descending into its fields.
    assert _cuda_devices(_HostOnly(fake)) == set()
    # A subclass inheriting _tmol_host_only must still be traversed.
    assert _cuda_devices(_HostOnlySubclass(None, [fake])) == {torch.device("cuda:0")}
    # Cyclic graphs terminate and still discover CUDA tensors.
    cycle = []
    cycle.append(cycle)
    cycle.append({"t": fake})
    assert _cuda_devices(cycle) == {torch.device("cuda:0")}


@requires_cuda
def test_cuda_hit_waits_for_subclass_of_host_only_marker(cuda_waits):
    @dataclass
    class _HostBase:
        _tmol_host_only = True

    @dataclass
    class _DeviceChild(_HostBase):
        tensor: torch.Tensor

    cache = WeakIdentityLRU()
    owner = Owner("host-subclass")
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()

    with torch.cuda.stream(producer):
        tensor = torch.zeros(1, device="cuda")
        tensor.fill_(41)
        value = cache.get_or_create(owner, "child", lambda: _DeviceChild(tensor))

    with torch.cuda.stream(consumer):
        cached = cache.get_or_create(owner, "child", pytest.fail)
        observed = cached.tensor.clone()
        consumed = torch.cuda.Event()
        consumed.record(consumer)

    assert cached is value
    consumed.synchronize()
    readiness = next(event for stream, event in cuda_waits if stream == producer)
    assert (consumer, readiness) in cuda_waits
    assert observed.item() == 41


@pytest.fixture
def cuda_waits(monkeypatch):
    waits = []
    wait_event = torch.cuda.Stream.wait_event

    def record_wait(stream, event):
        waits.append((stream, event))
        return wait_event(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", record_wait)
    return waits


@requires_cuda
def test_cuda_hit_waits_for_nested_value_producer_stream(cuda_waits):
    cache = WeakIdentityLRU()
    owner = Owner("cuda")
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()

    with torch.cuda.stream(producer):
        tensor = torch.zeros(1, device="cuda")
        torch.cuda._sleep(200_000_000)
        tensor.fill_(17)
        value = cache.get_or_create(owner, "table", lambda: cached_resolver(tensor))

    with torch.cuda.stream(consumer):
        cached = cache.get_or_create(owner, "table", pytest.fail)
        observed = cached.nested.by_name["table"][0].clone()
        consumed = torch.cuda.Event()
        consumed.record(consumer)

    assert cached is value
    consumed.synchronize()
    # Host scheduling can outlast the GPU sleep. Verify the stream dependency
    # itself, even when the event has already completed by assertion time.
    readiness = next(event for stream, event in cuda_waits if stream == producer)
    assert (consumer, readiness) in cuda_waits
    assert observed.item() == 17


@requires_cuda
def test_simultaneous_cuda_miss_loser_waits_for_winner_value(cuda_waits):
    cache = WeakIdentityLRU()
    owner = Owner("shared")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    entered = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]

    def build_and_consume(index):
        with torch.cuda.stream(streams[index]):

            def factory():
                tensor = torch.zeros(1, device="cuda")
                if index == 0:
                    torch.cuda._sleep(200_000_000)
                tensor.fill_(29 + 12 * index)
                entered[index].set()
                assert release[index].wait(timeout=10)
                return cached_resolver(tensor)

            result = cache.get_or_create(owner, "table", factory)
            observed = result.nested.by_name["table"][0].clone()
            consumed = torch.cuda.Event()
            consumed.record(streams[index])
            return result, observed, consumed

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(build_and_consume, index) for index in range(2)]
        assert all(event.wait(timeout=10) for event in entered)

        release[0].set()
        winner, _, _ = futures[0].result(timeout=10)
        release[1].set()
        loser, observed, consumed = futures[1].result(timeout=10)

    assert loser is winner
    consumed.synchronize()
    readiness = next(event for stream, event in cuda_waits if stream == streams[0])
    assert (streams[1], readiness) in cuda_waits
    assert observed.item() == 29
