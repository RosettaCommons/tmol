"""Bounded owner annotations keyed by weak source identity."""

from collections import OrderedDict
from dataclasses import dataclass, field
import logging
import os
import threading
import weakref

import torch

from tmol.utility import resolve_device
from tmol.utility.weak_identity_cache import (
    _record_cuda_readiness,
    _wait_for_cuda_readiness,
)

# Training can alternate among many ligand databases on shared canonical types.
# Keep the small interactive default, with an explicit bounded training override.
_DEFAULT_ANNOTATION_CACHE_SIZE = 2


def _annotation_cache_size() -> int:
    """Read the performance hint; report invalid values and use the documented preset."""
    raw = os.environ.get("TMOL_ANNOTATION_CACHE_SIZE")
    if raw is None:
        return _DEFAULT_ANNOTATION_CACHE_SIZE
    try:
        size = int(raw)
    except ValueError:
        size = 0
    if size > 0:
        return size
    logging.getLogger(__name__).warning(
        "Ignoring TMOL_ANNOTATION_CACHE_SIZE=%r: expected a positive integer; "
        "using %d",
        raw,
        _DEFAULT_ANNOTATION_CACHE_SIZE,
    )
    return _DEFAULT_ANNOTATION_CACHE_SIZE


_ANNOTATION_CACHE_SIZE = _annotation_cache_size()


def _normalize_setting(value):
    if isinstance(value, torch.device):
        value = resolve_device(value)
        return torch.device("cpu") if value.type == "cpu" else value
    if isinstance(value, tuple):
        return tuple(_normalize_setting(item) for item in value)
    return value


@dataclass(frozen=True, slots=True, eq=False)
class AnnotationKey:
    """Identify an annotation by live source objects and scalar settings.

    Equal but distinct sources intentionally do not match. Sources are expected
    to be immutable snapshots; call :func:`_invalidate_annotation` after an
    unsupported in-place mutation of data used by an annotation.
    """

    sources: tuple
    settings: tuple = ()
    _source_ids: tuple = field(init=False, repr=False)

    def __post_init__(self):
        # Candidate lookup only: matches() still verifies live weak referents
        # and settings. Keep this token after source expiry so a compiled term
        # can retrieve its own snapshot without retaining its source objects.
        object.__setattr__(
            self, "_source_ids", tuple(id(ref()) for ref in self.sources)
        )

    @classmethod
    def from_sources(cls, *sources, settings=()):
        return cls(
            tuple(weakref.ref(source) for source in sources),
            tuple(_normalize_setting(setting) for setting in settings),
        )

    def matches(self, other):
        # A compiled configuration remains valid after its source expires.
        # Distinct keys still require live, identical source referents.
        if self is other:
            return True
        return (
            isinstance(other, AnnotationKey)
            and self.settings == other.settings
            and len(self.sources) == len(other.sources)
            and all(
                (source := first()) is not None and source is second()
                for first, second in zip(self.sources, other.sources)
            )
        )


@dataclass(frozen=True, slots=True)
class _AnnotationEntry:
    key: AnnotationKey
    value: object
    attributes: tuple
    bindings: tuple
    readiness: tuple


class _AnnotationLRU:
    """Small per-owner LRU that does not retain annotation key sources."""

    def __init__(self, capacity=_ANNOTATION_CACHE_SIZE):
        self.capacity = capacity
        self._entries = OrderedDict()
        self._by_source = {}
        self._lock = threading.RLock()

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def get(self, key, *, restore_owner=None):
        with self._lock:
            candidates = (
                self._by_source[key._source_ids]
                if key._source_ids in self._by_source
                else {}
            )
            for token in reversed(candidates):
                entry = self._entries[token]
                if key.matches(entry.key):
                    self._entries.move_to_end(token)
                    candidates.move_to_end(token)
                    break
            else:
                return None
        _wait_for_cuda_readiness(entry.readiness)
        if restore_owner is not None:
            for name, value in entry.attributes:
                setattr(restore_owner, name, value)
            for target_ref, name, value in entry.bindings:
                target = target_ref()
                if target is not None:
                    setattr(target, name, value)
        return entry.value

    def latest(self):
        with self._lock:
            entry = next(reversed(self._entries.values()), None)
        if entry is None:
            return None
        _wait_for_cuda_readiness(entry.readiness)
        return entry.value

    def store(self, key, value, attributes, bindings):
        readiness = _record_cuda_readiness(
            (
                value,
                tuple(item[1] for item in attributes),
                tuple(item[2] for item in bindings),
            )
        )
        entry = _AnnotationEntry(key, value, attributes, bindings, readiness)
        with self._lock:
            self._invalidate_matching(key)
            token = id(key)
            self._entries[token] = entry
            self._by_source.setdefault(key._source_ids, OrderedDict())[token] = None
            while len(self._entries) > self.capacity:
                self._remove(next(iter(self._entries)))
        _wait_for_cuda_readiness(readiness)
        return value

    def invalidate(self, key=None):
        with self._lock:
            if key is None:
                self._entries.clear()
                self._by_source.clear()
            else:
                self._invalidate_matching(key)

    def _invalidate_matching(self, key):
        # Called with the lock held. Settings need not be hashable.
        for token in tuple(
            (
                self._by_source[key._source_ids]
                if key._source_ids in self._by_source
                else ()
            )
        ):
            if key.matches(self._entries[token].key):
                self._remove(token)

    def _remove(self, token):
        entry = self._entries.pop(token)
        candidates = self._by_source[entry.key._source_ids]
        del candidates[token]
        if not candidates:
            del self._by_source[entry.key._source_ids]


def _cache(owner, attribute):
    cache = getattr(owner, attribute, None)
    if not isinstance(cache, _AnnotationLRU):
        cache = _AnnotationLRU()
        setattr(owner, attribute, cache)
    return cache


def _cached_annotation(owner, attribute, key):
    cache = getattr(owner, attribute, None)
    if not isinstance(cache, _AnnotationLRU):
        return None
    return cache.get(key, restore_owner=owner)


def _store_annotation(owner, attribute, key, value, *, fields=(), bindings=()):
    """Store a snapshot and owner attributes that must be restored on a hit."""
    attributes = tuple((name, getattr(owner, name)) for name in fields)
    weak_bindings = tuple(
        (weakref.ref(target), name, getattr(target, name)) for target, name in bindings
    )
    return _cache(owner, attribute).store(key, value, attributes, weak_bindings)


def _latest_annotation(owner, attribute):
    """Return the newest snapshot regardless of key, without republishing it."""
    cache = getattr(owner, attribute, None)
    return cache.latest() if isinstance(cache, _AnnotationLRU) else None


def _invalidate_annotation(owner, attribute, key=None):
    """Invalidate one matching annotation or every entry for an owner field."""
    cache = getattr(owner, attribute, None)
    if isinstance(cache, _AnnotationLRU):
        cache.invalidate(key)
