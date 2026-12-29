"""Shared annotation limits, source identity, ownership and eviction."""

from dataclasses import dataclass
import gc
import random
from types import SimpleNamespace
import weakref

import pytest

from tmol_core import cache as _c


@dataclass
class Source:
    label: str = "same"

    def __eq__(self, other):
        return isinstance(other, Source)


def _key(*sources, **kw):
    return _c.AnnotationKey.from_sources(*sources, **kw)


def _store(owner, key, value, **kw):
    return _c._store_annotation(owner, "annotation", key, value, **kw)


def _get(owner, key):
    return _c._cached_annotation(owner, "annotation", key)


@pytest.mark.parametrize("value", ["", "bad", "1.5", "0", "-3"])
def test_invalid_cache_size_uses_reported_preset(value, monkeypatch, caplog):
    monkeypatch.setenv("TMOL_ANNOTATION_CACHE_SIZE", value)
    assert _c._annotation_cache_size() == 2
    assert "expected a positive integer; using 2" in caplog.text
    assert repr(value) in caplog.text


@pytest.mark.parametrize("value,expected", [(None, 2), ("1", 1), ("32", 32)])
def test_valid_cache_size(value, expected, monkeypatch, caplog):
    if value is None:
        monkeypatch.delenv("TMOL_ANNOTATION_CACHE_SIZE", raising=False)
    else:
        monkeypatch.setenv("TMOL_ANNOTATION_CACHE_SIZE", value)
    assert _c._annotation_cache_size() == expected
    assert not caplog.records


def test_host_snapshot_omits_expired_sources_and_binding_targets():
    source, target, cache = Source(), Source(), _c._AnnotationLRU()
    cache.store(_key(source), 1, (), ((weakref.ref(target), "value", 1),))
    del target
    gc.collect()
    assert cache.snapshot_host()[0][-1] == ()
    del source
    gc.collect()
    assert cache.snapshot_host() == ()


def test_annotation_keys_match_identity_and_expire_without_retaining_sources():
    first, second = Source(), Source()
    key = _key(first, second, settings=(32, "cpu"))
    same = _key(first, second, settings=(32, "cpu"))
    assert key.matches(same)
    assert not key.matches(_key(Source(), second, settings=(32, "cpu")))
    assert not key.matches(_key(first, second, settings=(64, "cpu")))
    owner, value = SimpleNamespace(), object()
    assert _store(owner, key, value) is value and _get(owner, same) is value
    reference = weakref.ref(first)
    del first
    gc.collect()
    assert reference() is None and not key.matches(same)
    assert _get(owner, same) is None
    # The same compiled term can still use its own snapshot after source expiry.
    assert _get(owner, key) is value


def test_equal_content_sources_do_not_claim_content_sharing():
    owner, value, first, equal = SimpleNamespace(), object(), Source(), Source()
    first_key, equal_key = _key(first), _key(equal)
    _store(owner, first_key, value)
    assert first == equal
    assert _get(owner, equal_key) is None and _get(owner, first_key) is value


def test_annotation_lru_is_bounded_and_invalidates_mutated_sources():
    owner = SimpleNamespace()
    sources = [Source(str(i)) for i in range(3)]
    keys, values = [_key(s) for s in sources], [object() for _ in sources]
    for key, value in zip(keys, values):
        _store(owner, key, value, capacity=2)
    assert len(owner.annotation) == 2
    assert _get(owner, keys[0]) is None and _get(owner, keys[1]) is values[1]
    sources[1].label = "mutated"
    _c._invalidate_annotation(owner, "annotation", keys[1])
    assert _get(owner, keys[1]) is None and len(owner.annotation) == 1


def test_indexed_annotations_match_reference_lru_for_mixed_operations():
    sources = [Source(str(i)) for i in range(7)]
    # Include unhashable settings: the index is only a candidate selector.
    keys = [_key(src, settings=([s],)) for src in sources for s in range(3)]
    cache, expected, rng = _c._AnnotationLRU(capacity=5), [], random.Random(719)
    for _ in range(1000):
        key = rng.choice(keys)
        op = rng.choice(("store", "get", "get", "invalidate", "clear"))
        if op == "store":
            value = object()
            expected = [kv for kv in expected if not key.matches(kv[0])][-4:] + [
                (key, value)
            ]
            assert cache.store(key, value, (), ()) is value
        elif op == "get":
            query, value = _c.AnnotationKey(key.sources, key.settings), None
            for i in range(len(expected) - 1, -1, -1):
                if query.matches(expected[i][0]):
                    _, value = expected[i]
                    expected.append(expected.pop(i))
                    break
            assert cache.get(query) is value
        elif op == "invalidate":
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
    key, other = _key(first), _key(second)
    # Simulate an identity-token collision without relying on allocator reuse.
    object.__setattr__(other, "_source_ids", key._source_ids)
    cache, value, other_value = _c._AnnotationLRU(capacity=2), object(), object()
    cache.store(key, value, (), ())
    assert cache.get(other) is None
    cache.invalidate(other)
    assert cache.get(key) is value
    cache.store(other, other_value, (), ())
    assert cache.get(key) is value and cache.get(other) is other_value
    cache.invalidate(key)
    assert cache.get(other) is other_value
    assert len(cache) == len(cache._by_source) == 1


def test_cache_hit_restores_owner_attributes_and_does_not_retain_owner():
    source = Source()
    key = _key(source)
    owner, child = SimpleNamespace(published=object()), Source("child")
    child.published = object()
    expected, expected_child = owner.published, child.published
    _store(
        owner, key, "snapshot", fields=("published",), bindings=((child, "published"),)
    )
    owner.published, child.published = object(), object()
    assert _get(owner, key) == "snapshot"
    assert owner.published is expected and child.published is expected_child

    weak_owner = type("WeakOwner", (), {})()
    _store(weak_owner, key, object())
    cache, reference = weak_owner.annotation, weakref.ref(weak_owner)
    del weak_owner
    gc.collect()
    assert reference() is None and len(cache) == 1
