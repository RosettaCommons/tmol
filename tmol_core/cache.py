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


def arrays_equal(backend, left: tuple, right: tuple) -> bool:
    """Compare parallel array tuples with at most one host-device sync."""
    if len(left) != len(right):
        return False
    eq = None
    for x, y in zip(left, right):
        if x is y:
            continue
        if (
            not backend.is_array(x)
            or not backend.is_array(y)
            or x.shape != y.shape
            or x.dtype != y.dtype
            or backend.device_of(x) != backend.device_of(y)
        ):
            return False
        c = (x == y).all()
        eq = c if eq is None else (eq & c)
    return True if eq is None else bool(backend.to_numpy(eq))


@dataclass(frozen=True, slots=True)
class PoseTopologySignature:
    """Cached versioned topology snapshot for fast pose-reuse checks."""

    packed_block_types: object
    coords_shape: tuple
    device: object
    constraint_set: object
    inter_block_bondsep: object
    arrays: tuple[tuple[object, int | None], ...]
    chain_id: tuple[object, int | None] | None = None

    @property
    def block_type_ind(self):
        return self.arrays[0][0]

    @classmethod
    def from_pose(cls, pose_stack, *, allow_unversioned: bool = False):
        ver = pose_stack._backend().array_version
        arrays = tuple(
            (arr, ver(arr))
            for arr in (
                pose_stack.block_type_ind,
                pose_stack.block_coord_offset,
                pose_stack.inter_residue_connections,
            )
        )
        cid = getattr(pose_stack, "_chain_id", None)
        cid_entry = None if cid is None else (cid, ver(cid))
        if not allow_unversioned and (
            any(v is None for _, v in arrays)
            or (cid_entry is not None and cid_entry[1] is None)
        ):
            return None
        return cls(
            pose_stack.packed_block_types,
            pose_stack.coords.shape,
            pose_stack.device,
            pose_stack.constraint_set,
            pose_stack.inter_block_bondsep,
            arrays,
            cid_entry,
        )

    def matches(
        self,
        pose_stack,
        *,
        check_values: bool = False,
        check_metadata: bool = True,
    ) -> bool:
        if check_metadata and (
            pose_stack.packed_block_types is not self.packed_block_types
            or pose_stack.coords.shape != self.coords_shape
            or pose_stack.device != self.device
            or pose_stack.constraint_set is not self.constraint_set
        ):
            return False
        backend = pose_stack._backend()
        ver = backend.array_version
        current = (
            pose_stack.block_type_ind,
            pose_stack.block_coord_offset,
            pose_stack.inter_residue_connections,
        )
        if any(ver(old) != old_v for old, old_v in self.arrays):
            return False
        cur_cid = getattr(pose_stack, "_chain_id", None)
        if (self.chain_id is None) != (cur_cid is None):
            return False
        cid_same_ref = True
        if self.chain_id is not None:
            old_cid, old_cid_v = self.chain_id
            if ver(old_cid) != old_cid_v:
                return False
            cid_same_ref = cur_cid is old_cid and old_cid_v is not None
        if (
            all(
                cur is old and old_v is not None
                for (old, old_v), cur in zip(self.arrays, current)
            )
            and cid_same_ref
            and (
                not check_metadata
                or pose_stack.inter_block_bondsep is self.inter_block_bondsep
            )
        ):
            return True
        if not check_values:
            return False
        old_arrs = tuple(old for old, _ in self.arrays)
        cur_arrs = current
        if self.chain_id is not None:
            old_arrs = (*old_arrs, self.chain_id[0])
            cur_arrs = (*cur_arrs, cur_cid)
        return arrays_equal(backend, old_arrs, cur_arrs)


@dataclass(frozen=True, slots=True)
class MoveMapSignature:
    """Cached versioned snapshot of an attrs MoveMap."""

    ref: object
    fields: tuple[tuple[str, bool, object, int | None], ...]

    @classmethod
    def from_move_map(cls, move_map, backend):
        import attrs

        ver = backend.array_version
        items = []
        for f in attrs.fields(type(move_map)):
            val = getattr(move_map, f.name)
            if backend.is_array(val):
                items.append((f.name, True, val, ver(val)))
            else:
                items.append((f.name, False, val, None))
        return cls(move_map, tuple(items))

    def matches_fast(self, move_map, backend) -> bool:
        if move_map is not self.ref:
            return False
        ver = backend.array_version
        for name, is_arr, saved, saved_v in self.fields:
            cur = getattr(move_map, name)
            if is_arr:
                if cur is not saved or saved_v is None or ver(cur) != saved_v:
                    return False
            elif cur != saved:
                return False
        return True

    def matches_values(self, move_map, backend) -> bool:
        ver = backend.array_version
        saved_arrs, cur_arrs = [], []
        for name, is_arr, saved, saved_v in self.fields:
            cur = getattr(move_map, name)
            if is_arr:
                if saved_v is not None and ver(saved) != saved_v:
                    return False
                saved_arrs.append(saved)
                cur_arrs.append(cur)
            elif cur != saved:
                return False
        return arrays_equal(backend, tuple(saved_arrs), tuple(cur_arrs))


def same_move_map(backend, left, right) -> bool:
    """Compare two attrs MoveMap instances with at most one host-device sync."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    import attrs

    left_arrs, right_arrs = [], []
    for f in attrs.fields(type(left)):
        lv, rv = getattr(left, f.name), getattr(right, f.name)
        if lv is rv:
            continue
        if backend.is_array(lv) or backend.is_array(rv):
            left_arrs.append(lv)
            right_arrs.append(rv)
        elif lv != rv:
            return False
    return arrays_equal(backend, tuple(left_arrs), tuple(right_arrs))
