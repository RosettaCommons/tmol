"""Framework-neutral weak source identity and bounded LRU preparation caches."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import logging
from numbers import Integral
import os
import threading
import weakref

_DEFAULT_ANNOTATION_CACHE_SIZE = 2
_CUDA_HOOKS: dict[str, object] = {}
_STORE_LOCK = threading.RLock()


def register_annotation_hooks(
    *,
    cuda_devices=None,
    record_readiness=None,
    wait_readiness=None,
    normalize_setting=None,
) -> None:
    """Register optional backend hooks (CUDA stream readiness & device normalization)."""
    if cuda_devices is not None:
        _CUDA_HOOKS["cuda_devices"] = cuda_devices
    if record_readiness is not None:
        _CUDA_HOOKS["record_readiness"] = record_readiness
    if wait_readiness is not None:
        _CUDA_HOOKS["wait_readiness"] = wait_readiness
    if normalize_setting is not None:
        _CUDA_HOOKS["normalize_setting"] = normalize_setting


def _annotation_cache_size() -> int:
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
        "Ignoring TMOL_ANNOTATION_CACHE_SIZE=%r: expected a positive integer; using %d",
        raw,
        _DEFAULT_ANNOTATION_CACHE_SIZE,
    )
    return _DEFAULT_ANNOTATION_CACHE_SIZE


@dataclass(frozen=True, slots=True, eq=False)
class AnnotationKey:
    """Identify an annotation by live weak source objects and scalar settings."""

    sources: tuple
    settings: tuple = ()
    _source_ids: tuple = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(
            self, "_source_ids", tuple(id(ref()) for ref in self.sources)
        )

    @classmethod
    def from_sources(cls, *sources, settings=()):
        norm = _CUDA_HOOKS.get("normalize_setting")
        if norm is not None:
            settings = tuple(norm(v) for v in settings)
        return cls(tuple(weakref.ref(s) for s in sources), tuple(settings))

    def matches(self, other):
        if self is other:
            return True
        return (
            isinstance(other, AnnotationKey)
            and self.settings == other.settings
            and len(self.sources) == len(other.sources)
            and all(
                (src := a()) is not None and src is b()
                for a, b in zip(self.sources, other.sources)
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

    def __init__(self, capacity=None):
        self.capacity = _annotation_cache_size() if capacity is None else capacity
        self._entries: OrderedDict = OrderedDict()
        self._by_source: dict = {}
        self._lock = threading.RLock()

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def _wait(self, readiness):
        if readiness and (fn := _CUDA_HOOKS.get("wait_readiness")) is not None:
            fn(readiness)

    def get(self, key, *, restore_owner=None):
        with self._lock:
            candidates = self._by_source.get(key._source_ids, {})
            for token in reversed(candidates):
                entry = self._entries[token]
                if key.matches(entry.key):
                    self._entries.move_to_end(token)
                    candidates.move_to_end(token)
                    break
            else:
                return None
        self._wait(entry.readiness)
        if restore_owner is not None:
            with self._lock:
                for name, value in entry.attributes:
                    setattr(restore_owner, name, value)
                for target_ref, name, value in entry.bindings:
                    target = target_ref()
                    if target is not None:
                        setattr(target, name, value)
        return entry.value

    def latest(self, key=None):
        """Read the active entry without restoring fields or changing LRU order."""
        with self._lock:
            entry = next(reversed(self._entries.values()), None)
        if entry is None or (key is not None and not key.matches(entry.key)):
            return None
        self._wait(entry.readiness)
        return entry.value

    def store(self, key, value, attributes, bindings):
        rec = _CUDA_HOOKS.get("record_readiness")
        readiness = (
            rec((value, tuple(x[1] for x in attributes), tuple(x[2] for x in bindings)))
            if rec is not None
            else ()
        )
        return self._publish(key, value, attributes, bindings, readiness)

    def _publish(self, key, value, attributes, bindings, readiness):
        entry = _AnnotationEntry(key, value, attributes, bindings, readiness)
        with self._lock:
            self._invalidate_matching(key)
            token = id(key)
            self._entries[token] = entry
            self._by_source.setdefault(key._source_ids, OrderedDict())[token] = None
            while len(self._entries) > self.capacity:
                self._remove(next(iter(self._entries)))
        self._wait(readiness)
        return value

    def invalidate(self, key=None):
        with self._lock:
            if key is None:
                self._entries.clear()
                self._by_source.clear()
            else:
                self._invalidate_matching(key)

    def snapshot_host(self):
        cuda_devs = _CUDA_HOOKS.get("cuda_devices")
        with self._lock:
            entries = tuple(self._entries.values())
        result = []
        for entry in entries:
            sources = tuple(ref() for ref in entry.key.sources)
            if any(s is None for s in sources):
                continue
            bindings = tuple(
                (t, n, v) for ref, n, v in entry.bindings if (t := ref()) is not None
            )
            payload = (entry.value, entry.attributes, tuple(v for _, _, v in bindings))
            if entry.readiness or (cuda_devs is not None and cuda_devs(payload)):
                raise ValueError("Only host annotations can be archived")
            result.append(
                (sources, entry.key.settings, entry.value, entry.attributes, bindings)
            )
        return tuple(result)

    def restore_host(self, snapshot):
        if len(self):
            raise ValueError("Restore host annotations into a fresh cache")
        cuda_devs = _CUDA_HOOKS.get("cuda_devices")
        for sources, settings, value, attributes, bindings in snapshot:
            if cuda_devs is not None and cuda_devs(
                (value, attributes, tuple(v for _, _, v in bindings))
            ):
                raise ValueError("Only host annotations can be restored")
            self._publish(
                AnnotationKey.from_sources(*sources, settings=settings),
                value,
                attributes,
                tuple((weakref.ref(t), n, v) for t, n, v in bindings),
                (),
            )

    def _invalidate_matching(self, key):
        for token in tuple(self._by_source.get(key._source_ids, ())):
            if key.matches(self._entries[token].key):
                self._remove(token)

    def _remove(self, token):
        entry = self._entries.pop(token)
        candidates = self._by_source[entry.key._source_ids]
        del candidates[token]
        if not candidates:
            del self._by_source[entry.key._source_ids]


def _cached_annotation(owner, attribute, key):
    cache = getattr(owner, attribute, None)
    return (
        cache.get(key, restore_owner=owner)
        if isinstance(cache, _AnnotationLRU)
        else None
    )


def _store_annotation(
    owner, attribute, key, value, *, fields=(), bindings=(), capacity=None
):
    with _STORE_LOCK:
        cache = getattr(owner, attribute, None)
        if not isinstance(cache, _AnnotationLRU):
            cache = _AnnotationLRU(capacity=capacity)
            setattr(owner, attribute, cache)
    attrs = tuple((n, getattr(owner, n)) for n in fields)
    weak_binds = tuple((weakref.ref(t), n, getattr(t, n)) for t, n in bindings)
    return cache.store(key, value, attrs, weak_binds)


def _latest_annotation(owner, attribute, key=None):
    cache = getattr(owner, attribute, None)
    return cache.latest(key) if isinstance(cache, _AnnotationLRU) else None


def _invalidate_annotation(owner, attribute, key=None):
    cache = getattr(owner, attribute, None)
    if isinstance(cache, _AnnotationLRU):
        cache.invalidate(key)


class PreparationCache:
    """Bounded owner-local annotations for immutable source snapshots."""

    def __init__(self, max_entries=32):
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, Integral)
            or max_entries <= 0
        ):
            raise (
                TypeError
                if isinstance(max_entries, bool)
                or not isinstance(max_entries, Integral)
                else ValueError
            )("max_entries must be a positive integer")
        self._max_entries = int(max_entries)
        self._entries: dict = {}

    def get_or_create(self, name, key, prepare):
        old = self._entries.get(name)
        if old is not None and old[0].matches(key):
            return old[1]
        value = prepare()
        if name not in self._entries and len(self._entries) == self._max_entries:
            del self._entries[next(iter(self._entries))]
        self._entries[name] = (key, value)
        return value

    def copy(self):
        """Share prepared values while keeping future updates and evictions local."""
        other = type(self)(self._max_entries)
        other._entries = self._entries.copy()
        return other

    def clear(self):
        self._entries.clear()
