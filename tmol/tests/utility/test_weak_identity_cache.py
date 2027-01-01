"""Weak identity cache publication must respect owner and CUDA lifetimes."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading

import attr
import pytest
import torch

from tests.scientific.database import Owner, cached_resolver
from tmol.tests._torch import requires_cuda
import tmol.utility.weak_identity_cache as wic
from tmol.utility.weak_identity_cache import WeakIdentityLRU, _cuda_devices


class _MockCudaTensor:
    device = torch.device("cuda:0")


def _patch_mock_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    orig = wic._plan_for_type

    def patch(cls):
        return (wic._KIND_TENSOR, None) if cls is _MockCudaTensor else orig(cls)

    monkeypatch.setattr(wic, "_plan_for_type", patch)
    return _MockCudaTensor()


def _assert_stream_wait(waits, producer, consumer, consumed, observed, expected):
    consumed.synchronize()
    # Host scheduling can outlast GPU sleep; verify the stream dependency itself.
    readiness = next(ev for s, ev in waits if s == producer)
    assert (consumer, readiness) in waits and observed.item() == expected


def _run_cuda_hit_wait(waits, name, key, fill_val, wrap, unwrap, *, sleep=0):
    cache, owner = WeakIdentityLRU(), Owner(name)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        t = torch.zeros(1, device="cuda")
        if sleep:
            torch.cuda._sleep(sleep)
        t.fill_(fill_val)
        value = cache.get_or_create(owner, key, lambda: wrap(t))
    with torch.cuda.stream(consumer):
        cached = cache.get_or_create(owner, key, pytest.fail)
        observed, consumed = unwrap(cached).clone(), torch.cuda.Event()
        consumed.record(consumer)
    assert cached is value
    _assert_stream_wait(waits, producer, consumer, consumed, observed, fill_val)


def test_type_plan_and_device_traversal_containers(monkeypatch):
    """Device discovery plans dataclasses, attrs, mappings, sequences, and cycles."""
    from dataclasses import make_dataclass

    class _CustomMapping(Mapping):
        def __init__(self, data):
            self._data = data

        __getitem__ = lambda self, k: self._data[k]  # noqa: E731
        __iter__ = lambda self: iter(self._data)  # noqa: E731
        __len__ = lambda self: len(self._data)  # noqa: E731

    _SubList, _Plain = type("_SubList", (list,), {}), type("_Plain", (), {})
    _EmptyDC, _OneDC, _TwoDC = (
        make_dataclass(f"_DC{n}", [(f"f{i}", object) for i in range(n)])
        for n in range(3)
    )
    _EmptyAttrs, _OneAttrs, _TwoAttrs = (
        attr.make_class(f"_A{n}", [f"f{i}" for i in range(n)]) for n in range(3)
    )

    monkeypatch.setattr(wic, "_TYPE_PLAN_MAXSIZE", 4)
    monkeypatch.setattr(wic, "_TYPE_PLAN", {})
    fake = _patch_mock_cuda(monkeypatch)
    container = {
        "dc": (_EmptyDC(), _OneDC(torch.zeros(1)), _TwoDC(_Plain(), _SubList([fake]))),
        "attrs": (
            _EmptyAttrs(),
            _OneAttrs(1),
            _TwoAttrs(frozenset(), _CustomMapping({"k": fake})),
        ),
        "empty": ({}, []),
    }
    assert _cuda_devices(container) == {torch.device("cuda:0")}
    # Uninitialized CUDA skips planning completely.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert _cuda_devices(container) == set()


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

    fake = _patch_mock_cuda(monkeypatch)
    # Exact host-only class is skipped; subclasses and cyclic graphs are traversed.
    assert _cuda_devices(_HostOnly(fake)) == set()
    assert _cuda_devices(_HostOnlySubclass(None, [fake])) == {torch.device("cuda:0")}
    cycle = []
    cycle.extend((cycle, {"t": fake}))
    assert _cuda_devices(cycle) == {torch.device("cuda:0")}


@requires_cuda
def test_cuda_hit_waits_for_subclass_of_host_only_marker(cuda_waits):
    @dataclass
    class _HostBase:
        _tmol_host_only = True

    @dataclass
    class _DeviceChild(_HostBase):
        tensor: torch.Tensor

    _run_cuda_hit_wait(
        cuda_waits, "host-subclass", "child", 41, _DeviceChild, lambda c: c.tensor
    )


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
    _run_cuda_hit_wait(
        cuda_waits,
        "cuda",
        "table",
        17,
        cached_resolver,
        lambda c: c.nested.by_name["table"][0],
        sleep=200_000_000,
    )


@requires_cuda
def test_simultaneous_cuda_miss_loser_waits_for_winner_value(cuda_waits):
    cache, owner = WeakIdentityLRU(), Owner("shared")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    entered, release = [threading.Event(), threading.Event()], [
        threading.Event(),
        threading.Event(),
    ]

    def build_and_consume(i):
        with torch.cuda.stream(streams[i]):

            def factory():
                t = torch.zeros(1, device="cuda")
                if i == 0:
                    torch.cuda._sleep(200_000_000)
                t.fill_(29 + 12 * i)
                entered[i].set()
                assert release[i].wait(timeout=10)
                return cached_resolver(t)

            res = cache.get_or_create(owner, "table", factory)
            obs, done = res.nested.by_name["table"][0].clone(), torch.cuda.Event()
            done.record(streams[i])
            return res, obs, done

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(build_and_consume, i) for i in range(2)]
        assert all(ev.wait(timeout=10) for ev in entered)
        release[0].set()
        winner, _, _ = futs[0].result(timeout=10)
        release[1].set()
        loser, observed, consumed = futs[1].result(timeout=10)

    assert loser is winner
    _assert_stream_wait(cuda_waits, streams[0], streams[1], consumed, observed, 29)
