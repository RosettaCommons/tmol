"""Shared annotation limits, source identity, ownership and eviction."""

from dataclasses import dataclass
import gc
import random
from types import SimpleNamespace
import weakref

import pytest

from tmol_core.cache import (
    AnnotationKey,
    _AnnotationLRU,
    _annotation_cache_size,
    _cached_annotation,
    _invalidate_annotation,
    _store_annotation,
)


@dataclass
class Source:
    label: str = "same"

    def __eq__(self, other):
        return isinstance(other, Source)


@pytest.mark.parametrize("value", ["", "bad", "1.5", "0", "-3"])
def test_invalid_cache_size_uses_reported_preset(value, monkeypatch, caplog):
    monkeypatch.setenv("TMOL_ANNOTATION_CACHE_SIZE", value)
    assert _annotation_cache_size() == 2
    assert "expected a positive integer; using 2" in caplog.text
    assert repr(value) in caplog.text


@pytest.mark.parametrize("value,expected", [(None, 2), ("1", 1), ("32", 32)])
def test_valid_cache_size(value, expected, monkeypatch, caplog):
    if value is None:
        monkeypatch.delenv("TMOL_ANNOTATION_CACHE_SIZE", raising=False)
    else:
        monkeypatch.setenv("TMOL_ANNOTATION_CACHE_SIZE", value)
    assert _annotation_cache_size() == expected
    assert not caplog.records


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


def test_annotation_lru_is_bounded_and_invalidates_mutated_sources():
    owner = SimpleNamespace()
    sources = [Source(str(index)) for index in range(3)]
    keys = [AnnotationKey.from_sources(source) for source in sources]
    values = [object() for _ in sources]
    for key, value in zip(keys, values):
        _store_annotation(owner, "annotation", key, value, capacity=2)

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
