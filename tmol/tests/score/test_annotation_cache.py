"""Bounded annotations preserve identity, ownership, and stream readiness."""

from dataclasses import dataclass
import gc
import random
import weakref
from types import SimpleNamespace

import torch
import pytest

from tmol.score._annotation_cache import (
    AnnotationKey,
    _AnnotationLRU,
    _cached_annotation,
    _invalidate_annotation,
    _store_annotation,
    restore_annotation_caches,
)
from tmol.tests._torch import requires_cuda


def test_bulk_restore_validates_before_publishing_and_keeps_weak_keys():
    source = Source()
    first, second = _AnnotationLRU(), _AnnotationLRU()
    snapshot = (((source,), (), torch.ones(3), (), ()),)
    with pytest.raises(ValueError, match="only once"):
        restore_annotation_caches(((first, snapshot), (first, snapshot)))
    assert len(first) == 0
    with pytest.raises(TypeError):
        restore_annotation_caches(
            ((first, snapshot), (second, (((1,), (), 0, (), ()),)))
        )
    assert len(first) == len(second) == 0
    restore_annotation_caches(((first, snapshot), (second, snapshot)))
    assert first.get(AnnotationKey.from_sources(source)) is second.get(
        AnnotationKey.from_sources(source)
    )
    with pytest.raises(ValueError, match="fresh"):
        restore_annotation_caches(((first, snapshot),))


@requires_cuda
def test_bulk_restore_device_qualified_and_cross_stream(monkeypatch):
    from tmol.score import _annotation_cache
    from tmol.utility import weak_identity_cache

    visits = []
    discover = _annotation_cache._cuda_devices

    def counted(value):
        visits.append(value)
        return discover(value)

    monkeypatch.setattr(_annotation_cache, "_cuda_devices", counted)
    monkeypatch.setattr(weak_identity_cache, "_cuda_devices", counted)
    source = Source()
    cache = _AnnotationLRU()
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        value = torch.arange(10000, device="cuda").square()
        snapshot = (((source,), (value.device,), value, (), ()),)
        restore_annotation_caches(((cache, snapshot),), device=value.device)
    assert len(visits) == 1
    with torch.cuda.stream(consumer):
        actual = (
            cache.get(AnnotationKey.from_sources(source, settings=(value.device,))) + 1
        )
    consumer.synchronize()
    torch.testing.assert_close(actual.cpu(), torch.arange(10000).square() + 1)
    with pytest.raises(ValueError, match="different CUDA"):
        restore_annotation_caches(((_AnnotationLRU(), snapshot),), device="cpu")


@dataclass
class Source:
    label: str = "same"

    def __eq__(self, other):
        return isinstance(other, Source)


def test_host_snapshot_rekeys_sources_restores_bindings_and_lru():
    import copy

    sources = [Source(str(i)) for i in range(3)]
    target = Source("target")
    target.published = torch.arange(3)
    cache = _AnnotationLRU(capacity=2)
    for source in sources:
        cache.store(
            AnnotationKey.from_sources(source, settings=([1],)),
            target.published,
            (("published", target.published),),
            ((weakref.ref(target), "published", target.published),),
        )
    cache.get(AnnotationKey.from_sources(sources[1], settings=([1],)))
    new_sources, new_target, snapshot = copy.deepcopy(
        (sources, target, cache.snapshot_host())
    )
    restored = _AnnotationLRU(capacity=2)
    restored.restore_host(snapshot)
    assert len(restored) == 2
    assert restored.get(AnnotationKey.from_sources(sources[1], settings=([1],))) is None
    new_target.published = None
    owner = SimpleNamespace()
    value = restored.get(
        AnnotationKey.from_sources(new_sources[1], settings=([1],)), restore_owner=owner
    )
    assert value is new_target.published is owner.published
    torch.testing.assert_close(value, torch.arange(3))
    restored.store(AnnotationKey.from_sources(new_sources[0]), "new", (), ())
    assert (
        restored.get(AnnotationKey.from_sources(new_sources[2], settings=([1],)))
        is None
    )
    refs = [weakref.ref(source) for source in new_sources]
    del snapshot, new_sources
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_host_snapshot_omits_expired_sources_and_binding_targets():
    source, target = Source(), Source()
    cache = _AnnotationLRU()
    cache.store(
        AnnotationKey.from_sources(source), 1, (), ((weakref.ref(target), "value", 1),)
    )
    del target
    gc.collect()
    assert cache.snapshot_host()[0][-1] == ()
    del source
    gc.collect()
    assert cache.snapshot_host() == ()


@requires_cuda
@pytest.mark.parametrize("location", ["value", "attribute", "binding"])
def test_host_snapshot_and_restore_reject_cuda_values(location):
    source = Source()
    tensor = torch.ones(1, device="cuda")
    value = tensor if location == "value" else 1
    attributes = (("published", tensor),) if location == "attribute" else ()
    bindings = (
        ((weakref.ref(source), "published", tensor),) if location == "binding" else ()
    )
    cache = _AnnotationLRU()
    cache.store(AnnotationKey.from_sources(source), value, attributes, bindings)
    with pytest.raises(ValueError, match="Only host"):
        cache.snapshot_host()
    with pytest.raises(ValueError, match="Only host"):
        _AnnotationLRU().restore_host(
            (
                (
                    (source,),
                    (),
                    value,
                    attributes,
                    tuple((ref(), name, v) for ref, name, v in bindings),
                ),
            )
        )


def test_annotation_keys_match_identity_and_expire_without_retaining_sources():
    first, second = Source(), Source()
    key = AnnotationKey.from_sources(first, second, settings=(32, "cpu"))
    same = AnnotationKey.from_sources(first, second, settings=(32, "cpu"))
    assert key.matches(same)
    assert not key.matches(
        AnnotationKey.from_sources(Source(), second, settings=(32, "cpu"))
    )
    assert not key.matches(
        AnnotationKey.from_sources(first, second, settings=(64, "cpu"))
    )
    owner = SimpleNamespace()
    value = object()
    assert _store_annotation(owner, "annotation", key, value) is value
    assert _cached_annotation(owner, "annotation", same) is value
    reference = weakref.ref(first)
    del first
    gc.collect()
    assert reference() is None
    assert not key.matches(same)
    assert _cached_annotation(owner, "annotation", same) is None
    # The same compiled term can still use its own snapshot after source expiry.
    assert _cached_annotation(owner, "annotation", key) is value


def test_equal_content_sources_do_not_claim_content_sharing():
    owner = SimpleNamespace()
    first = Source()
    equal = Source()
    first_key = AnnotationKey.from_sources(first)
    equal_key = AnnotationKey.from_sources(equal)
    value = object()
    _store_annotation(owner, "annotation", first_key, value)

    assert first == equal
    assert _cached_annotation(owner, "annotation", equal_key) is None
    assert _cached_annotation(owner, "annotation", first_key) is value


def test_equivalent_device_settings_match(torch_device):
    source = Source()
    alias = torch.device("cuda" if torch_device.type == "cuda" else "cpu:0")
    first = AnnotationKey.from_sources(source, settings=(torch_device,))
    second = AnnotationKey.from_sources(source, settings=(alias,))
    assert first.matches(second)


@requires_cuda
def test_alternating_cuda_and_cpu_devices_retain_both_bounded_entries():
    owner = SimpleNamespace()
    source = Source()
    keys = [
        AnnotationKey.from_sources(source, settings=(torch.device(device),))
        for device in ("cpu", "cuda")
    ]
    values = [object(), object()]
    for key, value in zip(keys, values):
        _store_annotation(owner, "annotation", key, value)

    for _ in range(3):
        assert _cached_annotation(owner, "annotation", keys[0]) is values[0]
        assert _cached_annotation(owner, "annotation", keys[1]) is values[1]
    assert len(owner.annotation) == 2


def test_annotation_lru_is_bounded_and_invalidates_mutated_sources():
    owner = SimpleNamespace()
    sources = [Source(str(index)) for index in range(3)]
    keys = [AnnotationKey.from_sources(source) for source in sources]
    values = [object() for _ in sources]
    for key, value in zip(keys, values):
        _store_annotation(owner, "annotation", key, value)

    assert len(owner.annotation) == 2
    assert _cached_annotation(owner, "annotation", keys[0]) is None
    assert _cached_annotation(owner, "annotation", keys[1]) is values[1]
    sources[1].label = "mutated"
    # Identity keys require explicit invalidation after unsupported mutation.
    _invalidate_annotation(owner, "annotation", keys[1])
    assert _cached_annotation(owner, "annotation", keys[1]) is None
    assert len(owner.annotation) == 1


def test_indexed_annotations_match_reference_lru_for_mixed_operations():
    sources = [Source(str(i)) for i in range(7)]
    # Include unhashable settings: the index is only a candidate selector.
    keys = [
        AnnotationKey.from_sources(source, settings=([setting],))
        for source in sources
        for setting in range(3)
    ]
    cache = _AnnotationLRU(capacity=5)
    expected = []
    rng = random.Random(719)
    for _ in range(1000):
        key = rng.choice(keys)
        operation = rng.choice(("store", "get", "get", "invalidate", "clear"))
        if operation == "store":
            value = object()
            expected = [(k, v) for k, v in expected if not key.matches(k)]
            expected.append((key, value))
            expected = expected[-5:]
            assert cache.store(key, value, (), ()) is value
        elif operation == "get":
            # A distinct key object with the same live sources must also hit.
            query = AnnotationKey(key.sources, key.settings)
            value = None
            for i in range(len(expected) - 1, -1, -1):
                if query.matches(expected[i][0]):
                    _, value = expected[i]
                    expected.append(expected.pop(i))
                    break
            assert cache.get(query) is value
        elif operation == "invalidate":
            expected = [(k, v) for k, v in expected if not key.matches(k)]
            cache.invalidate(key)
        else:
            expected.clear()
            cache.invalidate()
        assert len(cache) == len(expected) <= 5
        assert cache.latest() is (expected[-1][1] if expected else None)
        assert sum(map(len, cache._by_source.values())) == len(cache)


def test_index_candidate_collision_still_checks_live_source_identity():
    first, second = Source(), Source()
    key = AnnotationKey.from_sources(first)
    other = AnnotationKey.from_sources(second)
    # Simulate an identity-token collision without relying on allocator reuse.
    object.__setattr__(other, "_source_ids", key._source_ids)
    cache = _AnnotationLRU(capacity=2)
    value = object()
    cache.store(key, value, (), ())
    assert cache.get(other) is None
    cache.invalidate(other)
    assert cache.get(key) is value
    other_value = object()
    cache.store(other, other_value, (), ())
    assert cache.get(key) is value
    assert cache.get(other) is other_value
    cache.invalidate(key)
    assert cache.get(other) is other_value
    assert len(cache) == len(cache._by_source) == 1


def test_cache_hit_restores_owner_attributes_and_does_not_retain_owner():
    source = Source()
    key = AnnotationKey.from_sources(source)
    owner = SimpleNamespace(published=object())
    expected = owner.published
    child = Source("child")
    child.published = object()
    expected_child = child.published
    _store_annotation(
        owner,
        "annotation",
        key,
        "snapshot",
        fields=("published",),
        bindings=((child, "published"),),
    )
    owner.published = object()
    child.published = object()

    assert _cached_annotation(owner, "annotation", key) == "snapshot"
    assert owner.published is expected
    assert child.published is expected_child

    class WeakOwner:
        pass

    weak_owner = WeakOwner()
    _store_annotation(weak_owner, "annotation", key, object())
    cache = weak_owner.annotation
    reference = weakref.ref(weak_owner)
    del weak_owner
    gc.collect()
    assert reference() is None
    assert len(cache) == 1


@dataclass(frozen=True)
class NestedTensor:
    values: tuple


@requires_cuda
def test_cuda_hit_waits_for_nested_annotation_producer_stream():
    owner = SimpleNamespace()
    source = Source()
    key = AnnotationKey.from_sources(source, settings=(torch.device("cuda"),))
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()

    with torch.cuda.stream(producer):
        tensor = torch.zeros(1, device="cuda")
        torch.cuda._sleep(200_000_000)
        tensor.fill_(17)
        value = NestedTensor((tensor,))
        _store_annotation(owner, "annotation", key, value)

    with torch.cuda.stream(consumer):
        cached = _cached_annotation(owner, "annotation", key)
        observed = cached.values[0].clone()
        consumed = torch.cuda.Event()
        consumed.record(consumer)

    assert cached is value
    assert not consumed.query()
    consumed.synchronize()
    assert observed.item() == 17
