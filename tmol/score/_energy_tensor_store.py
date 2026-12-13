"""Dataset-scale precompiled energy tensor store with bounded GPU LRU and DMA prefetch."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from typing import Any

import torch
import zstandard

from tmol.pose._pose_stack import PoseStack
from tmol.score._energy_tensor_plan import (
    BoundEnergyTensors,
    EnergyTensorPlan,
    _AttachHeavyGrad,
    _tensor_runtime_id,
)
from tmol.score._score_function import ScoreFunction, WholePoseScoringModule
from tmol.score._tensor_scoring import ScoringTensorParameters
from tmol.utility import resolve_device

_STORE_SCHEMA = "tmol.energy-tensor-store.v1"
_STRUCTURE_SUFFIXES = frozenset({".pdb", ".cif", ".bcif", ".ent"})

_STREAM_POOL_LOCK = threading.Lock()
_EXEC_STREAMS: dict[torch.device, list[torch.cuda.Stream]] = {}
_PREFETCH_STREAMS: dict[torch.device, tuple[torch.cuda.Stream, threading.Lock]] = {}


def _get_exec_streams(
    device: torch.device, count: int
) -> tuple[torch.cuda.Stream, ...]:
    """Return persistent per-device execution streams without growing mgpu contexts."""
    with _STREAM_POOL_LOCK:
        pool = _EXEC_STREAMS.setdefault(device, [])
        while len(pool) < count:
            pool.append(torch.cuda.Stream(device=device))
        return tuple(pool[:count])


def _get_prefetch_stream(
    device: torch.device,
) -> tuple[torch.cuda.Stream, threading.Lock]:
    """Return persistent per-device DMA prefetch stream and its serialization lock."""
    with _STREAM_POOL_LOCK:
        entry = _PREFETCH_STREAMS.get(device)
        if entry is None:
            entry = (torch.cuda.Stream(device=device), threading.Lock())
            _PREFETCH_STREAMS[device] = entry
        return entry


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)


def _storage_digest(key: str) -> str:
    if len(key) == 64 and all(c in "0123456789abcdef" for c in key):
        return key
    return hashlib.sha256(key.encode()).hexdigest()


_HELD_FILE_LOCKS = threading.local()


def _lock_key(locks_dir: Path, digest: str):
    @contextmanager
    def _locked() -> Iterator[None]:
        held: set[Path] | None = getattr(_HELD_FILE_LOCKS, "paths", None)
        if held is None:
            held = set()
            _HELD_FILE_LOCKS.paths = held
        bucket = locks_dir / digest[:2]
        bucket.mkdir(parents=True, exist_ok=True)
        lock_path = (bucket / f"{digest}.lock").resolve()
        if lock_path in held:
            yield
            return
        try:
            import fcntl
        except ImportError:
            yield
            return
        with lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            held.add(lock_path)
            try:
                yield
            finally:
                held.discard(lock_path)
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    return _locked()


def _collect_owned_gpu_storages(
    obj: Any,
    device: torch.device,
    excluded_ptrs: set[int],
    storages: dict[int, int],
    visited: set[int],
    depth: int = 0,
) -> None:
    if depth > 8 or obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return
    if isinstance(obj, torch.Tensor):
        if obj.device == device and obj.numel() > 0:
            storage = obj.untyped_storage()
            ptr = storage.data_ptr()
            if ptr and ptr not in excluded_ptrs and ptr not in storages:
                storages[ptr] = int(storage.nbytes())
        return
    oid = id(obj)
    if oid in visited:
        return
    visited.add(oid)
    if isinstance(obj, Mapping):
        for value in obj.values():
            _collect_owned_gpu_storages(
                value, device, excluded_ptrs, storages, visited, depth + 1
            )
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_owned_gpu_storages(
                item, device, excluded_ptrs, storages, visited, depth + 1
            )
    elif isinstance(obj, torch.nn.Module):
        for tensor in obj.parameters(recurse=True):
            _collect_owned_gpu_storages(
                tensor, device, excluded_ptrs, storages, visited, depth + 1
            )
        for tensor in obj.buffers(recurse=True):
            _collect_owned_gpu_storages(
                tensor, device, excluded_ptrs, storages, visited, depth + 1
            )
        for value in obj.__dict__.values():
            if not isinstance(value, Mapping):
                _collect_owned_gpu_storages(
                    value, device, excluded_ptrs, storages, visited, depth + 1
                )
    elif hasattr(obj, "__dict__"):
        for value in obj.__dict__.values():
            _collect_owned_gpu_storages(
                value, device, excluded_ptrs, storages, visited, depth + 1
            )


class _SqliteRowMap(Mapping[str, dict[str, Any]]):
    """Read-only SQLite row index with bounded per-process LRU decode cache."""

    def __init__(
        self,
        path: Path,
        *,
        expected_count: int | None = None,
        cache_entries: int = 8192,
    ) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Tensor row SQLite index missing: {self.path}")
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            f"file:{self.path}?mode=ro",
            uri=True,
            check_same_thread=False,
        )
        self._decompressor = zstandard.ZstdDecompressor()
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._id_cache: OrderedDict[str, tuple[str, ...]] = OrderedDict()
        self._cache_entries = max(int(cache_entries), 64)
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM rows").fetchone()
        self._count = int(row[0]) if row is not None else 0
        if expected_count is not None and self._count != int(expected_count):
            self.close()
            raise ValueError("Tensor row SQLite count differs from manifest")

    def __len__(self) -> int:
        return self._count

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self.get(key) is not None

    def get(self, key: str, default: Any = None) -> Any:
        if not isinstance(key, str):
            return default
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            if self._conn is None:
                raise ValueError("Tensor row SQLite index is closed")
            found = self._conn.execute(
                "SELECT payload FROM rows WHERE key = ?", (key,)
            ).fetchone()
            if found is None:
                return default
            decoded = json.loads(self._decompressor.decompress(found[0]))
            self._cache[key] = decoded
            while len(self._cache) > self._cache_entries:
                self._cache.popitem(last=False)
            return decoded

    def __getitem__(self, key: str) -> dict[str, Any]:
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            if self._conn is None:
                raise ValueError("Tensor row SQLite index is closed")
            keys = [
                r[0]
                for r in self._conn.execute(
                    "SELECT key FROM rows ORDER BY key"
                ).fetchall()
            ]
        return iter(keys)

    def keys_for_id(self, record_id: str) -> tuple[str, ...]:
        rid = str(record_id)
        with self._lock:
            cached = self._id_cache.get(rid)
            if cached is not None:
                self._id_cache.move_to_end(rid)
                return cached
            if self._conn is None:
                raise ValueError("Tensor row SQLite index is closed")
            matches = tuple(
                r[0]
                for r in self._conn.execute(
                    "SELECT key FROM rows WHERE id = ? ORDER BY key", (rid,)
                ).fetchall()
            )
            self._id_cache[rid] = matches
            while len(self._id_cache) > self._cache_entries:
                self._id_cache.popitem(last=False)
            return matches

    def close(self) -> None:
        with self._lock:
            self._cache.clear()
            self._id_cache.clear()
            if self._conn is not None:
                self._conn.close()
                self._conn = None


class _EnergyTensorStoreWriter:
    """Sharded offline writer for :class:`EnergyTensorStore`."""

    def __init__(
        self,
        root: Path,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        shard_tag: str | None = None,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
        read_only: bool = False,
    ) -> None:
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError("Invalid shard_index / shard_count")
        self.root = Path(root).resolve()
        self.shard_index = shard_index
        self.shard_count = shard_count
        self.read_only = read_only
        self.runtime_id = (
            _tensor_runtime_id() if runtime_id is None else str(runtime_id)
        )
        if not self.runtime_id:
            raise ValueError("runtime_id must be non-empty")
        self.records_dir = self.root / "records"
        self.rows_dir = self.root / "rows"
        self.locks_dir = self.root / "locks"
        self.param_shards_dir = self.root / "parameter_shards"
        ws_path = self.root / "workspace.json"
        manifest_path = self.root / "manifest.json"
        meta_source = manifest_path if manifest_path.is_file() else ws_path
        if read_only and not meta_source.is_file():
            raise FileNotFoundError(
                f"EnergyTensorStore workspace metadata missing under {self.root}"
            )
        if meta_source.is_file():
            existing = json.loads(meta_source.read_text())
            if existing.get("runtime_id") != self.runtime_id:
                raise ValueError(
                    "EnergyTensorStore workspace runtime_id differs from current runtime"
                )
            if manifest_extra is not None:
                for mk, mv in manifest_extra.items():
                    if mk in existing and existing[mk] != mv:
                        raise ValueError(
                            f"EnergyTensorStore workspace {mk!r} differs from current runtime"
                        )
        if not read_only:
            for folder in (
                self.records_dir,
                self.rows_dir,
                self.locks_dir,
                self.param_shards_dir,
            ):
                folder.mkdir(parents=True, exist_ok=True)
            if not ws_path.is_file():
                ws_payload: dict[str, Any] = {
                    "schema": _STORE_SCHEMA,
                    "runtime_id": self.runtime_id,
                }
                if manifest_extra is not None:
                    ws_payload.update(dict(manifest_extra))
                _atomic_json(ws_path, ws_payload)
        self.parameters = ScoringTensorParameters(self.runtime_id)
        tag = f"-{shard_tag}" if shard_tag else ""
        self._shard_param_path = (
            self.param_shards_dir
            / f"parameters{tag}-{self.shard_index}-of-{self.shard_count}.pt"
        )
        if self._shard_param_path.is_file():
            loaded = ScoringTensorParameters.load(
                self._shard_param_path,
                self.runtime_id,
                device=torch.device("cpu"),
            )
            self.parameters._tables.update(loaded._tables)
        self._dirty_params = False

    def __enter__(self) -> _EnergyTensorStoreWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.flush()

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.has(key)

    def flush(self) -> None:
        if self._dirty_params and not self.read_only:
            tmp = self._shard_param_path.with_suffix(".pt.tmp")
            self.parameters.save(tmp)
            os.replace(tmp, self._shard_param_path)
            self._dirty_params = False

    def save_parameters(self) -> Path:
        """Persist this shard's shared parameter table file and return its path."""
        if self.read_only:
            raise ValueError("Cannot write parameter shards on a read-only writer")
        self._dirty_params = True
        self.flush()
        return self._shard_param_path

    def lock(self, key: str):
        """Acquire an exclusive filesystem lock for ``key``."""
        return _lock_key(self.locks_dir, _storage_digest(key))

    def _row_path(self, digest: str) -> Path:
        flat = self.rows_dir / f"{digest}.json"
        if flat.is_file():
            return flat
        return self.rows_dir / digest[:2] / f"{digest}.json"

    def _record_path(self, digest: str) -> Path:
        flat = self.records_dir / f"{digest}.bin"
        if flat.is_file():
            return flat
        return self.records_dir / digest[:2] / f"{digest}.bin"

    def record_dir(self, key: str) -> Path:
        """Return the directory containing ``key``'s ``.bin`` record."""
        return self._record_path(_storage_digest(key)).parent

    def has(self, key: str) -> bool:
        """Return ``True`` when both row metadata and ``.bin`` record exist for ``key``."""
        digest = _storage_digest(key)
        return self._row_path(digest).is_file() and self._record_path(digest).is_file()

    def read_row(self, key: str, *, verify_sha256: bool = True) -> dict[str, Any]:
        """Read and validate the stored row metadata and ``.bin`` record for ``key``."""
        digest = _storage_digest(key)
        row_file = self._row_path(digest)
        rec_file = self._record_path(digest)
        if not row_file.is_file() or not rec_file.is_file():
            raise FileNotFoundError(f"Prepared tensor record missing for {key!r}")
        row = json.loads(row_file.read_text())
        _verify_store_record(
            self.records_dir, row, digest, check_sha=bool(verify_sha256)
        )
        return row

    def update_metadata(self, key: str, updates: Mapping[str, Any]) -> dict[str, Any]:
        """Atomically merge ``updates`` into ``key``'s stored row metadata."""
        if self.read_only:
            raise ValueError("Cannot update metadata on a read-only writer")
        digest = _storage_digest(key)
        with _lock_key(self.locks_dir, digest):
            row = self.read_row(key, verify_sha256=False)
            meta = dict(row.get("metadata", {}))
            meta.update(dict(updates))
            row["metadata"] = meta
            for uk, uv in updates.items():
                if uk not in {"key", "digest", "record", "metadata"}:
                    row[uk] = uv
            _atomic_json(self._row_path(digest), row)
            return row

    def merge_parameters(
        self, *, device: torch.device | None = None
    ) -> ScoringTensorParameters:
        """Merge all parameter shards written so far onto ``device``."""
        self.flush()
        merged = _merge_parameter_shards(self.root, self.runtime_id)
        return merged if device is None else merged.to(resolve_device(device))

    def load_plan(
        self,
        key: str,
        parameters: ScoringTensorParameters | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> BoundEnergyTensors:
        """Load and bind ``key``'s saved ``.bin`` plan prior to :meth:`EnergyTensorStore.seal`."""
        row = self.read_row(key, verify_sha256=False)
        active_params = self.parameters if parameters is None else parameters
        target = resolve_device(device) if device is not None else active_params.device
        if active_params.device != target:
            active_params = active_params.to(target)
        return EnergyTensorPlan._load_plan(
            self.record_dir(key),
            row["record"],
            self.runtime_id,
            device=target,
        ).bind(active_params, dtype=dtype, device=target)

    def to_store(
        self,
        keys: Sequence[str],
        parameters: ScoringTensorParameters | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> EnergyTensorStore:
        """Return an in-memory :class:`EnergyTensorStore` for ``keys`` (for pre-seal qualification)."""
        active_params = self.parameters if parameters is None else parameters
        target = resolve_device(device) if device is not None else active_params.device
        if active_params.device != target:
            active_params = active_params.to(target)
        rows_map: dict[str, dict[str, Any]] = {}
        bounds_map: dict[str, BoundEnergyTensors] = {}
        for k in dict.fromkeys(str(item) for item in keys):
            row = self.read_row(k, verify_sha256=False)
            rows_map[k] = row
            bounds_map[k] = EnergyTensorPlan._load_plan(
                self.record_dir(k),
                row["record"],
                self.runtime_id,
                device=target,
            ).bind(active_params, dtype=dtype, device=target)
        return EnergyTensorStore.from_bound(
            rows_map,
            bounds_map,
            runtime_id=self.runtime_id,
            device=target,
        )

    def add_pose(
        self,
        key: str,
        pose_stack: PoseStack,
        source_heavy_to_packed: torch.Tensor | None = None,
        scorer: WholePoseScoringModule | None = None,
        orientation_score: ScoreFunction | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        record_id: str | None = None,
        optimize_hydrogens: bool = True,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Compile and persist one singleton ``PoseStack`` under ``key``."""
        if self.read_only:
            raise ValueError("Cannot add poses on a read-only writer")
        if not isinstance(key, str) or not key:
            raise ValueError("Structure key must be a non-empty string")
        digest = _storage_digest(key)
        rec_path = self.records_dir / digest[:2] / f"{digest}.bin"
        row_path = self._row_path(digest)
        with _lock_key(self.locks_dir, digest):
            if not overwrite and self.has(key):
                existing = self.read_row(key, verify_sha256=True)
                if existing.get("key", key) != key:
                    raise ValueError(f"Key digest collision for {key!r}")
                return existing
            prev_tables = len(self.parameters._tables)
            plan = EnergyTensorPlan.from_pose(
                pose_stack,
                self.parameters,
                source_heavy_to_packed=source_heavy_to_packed,
                scorer=scorer,
                orientation_score=orientation_score,
                optimize_hydrogens=optimize_hydrogens,
            )
            rec_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_rec = rec_path.with_suffix(".bin.tmp")
            spec = plan.save(tmp_rec)
            os.replace(tmp_rec, rec_path)
            spec["file"] = rec_path.name
            n_heavy = int(plan._state["leaf"]["source"].numel())
            meta_dict = dict(metadata) if metadata is not None else {}
            resolved_id = (
                str(record_id)
                if record_id is not None
                else str(meta_dict.get("id", key))
            )
            row: dict[str, Any] = {
                **{
                    k: v
                    for k, v in meta_dict.items()
                    if k not in {"key", "digest", "record", "metadata"}
                },
                "key": key,
                "id": resolved_id,
                "digest": digest,
                "n_heavy": n_heavy,
                "record": spec,
                "metadata": meta_dict,
            }
            _atomic_json(row_path, row)
            if (
                len(self.parameters._tables) != prev_tables
                or not self._shard_param_path.is_file()
            ):
                self._dirty_params = True
                self.flush()
            return row


def _merge_parameter_shards(
    store_root: Path, expected_rid: str
) -> ScoringTensorParameters:
    param_shards_dir = store_root / "parameter_shards"
    params_path = store_root / "parameters.pt"
    shard_files = (
        sorted(param_shards_dir.glob("parameters*.pt"))
        if param_shards_dir.is_dir()
        else []
    )
    if not shard_files and not params_path.is_file():
        raise FileNotFoundError(f"No parameter shards found under {store_root}")
    merged = ScoringTensorParameters(expected_rid)
    if params_path.is_file():
        existing_params = ScoringTensorParameters.load(
            params_path, expected_rid, device=torch.device("cpu")
        )
        merged._tables.update(existing_params._tables)
    for sf in shard_files:
        loaded = ScoringTensorParameters.load(
            sf, expected_rid, device=torch.device("cpu")
        )
        merged._tables.update(loaded._tables)
    return merged


def _collect_row_files(rows_dir: Path) -> list[Path]:
    by_digest: dict[str, Path] = {}
    if rows_dir.is_dir():
        for pattern in ("*.json", "*/*.json"):
            for p in rows_dir.glob(pattern):
                if p.name.endswith(".qualification.json"):
                    continue
                by_digest[p.stem] = p
    return [by_digest[k] for k in sorted(by_digest)]


def _check_reusable_manifest(
    store_root: Path,
    expected_rid: str,
    merged_nbytes: int,
    n_rows: int,
    sqlite_threshold: int,
    extra: Mapping[str, Any],
) -> dict[str, Any] | None:
    manifest_path = store_root / "manifest.json"
    params_path = store_root / "parameters.pt"
    db_path = store_root / "rows.sqlite"
    if not (manifest_path.is_file() and params_path.is_file()):
        return None
    existing = json.loads(manifest_path.read_text())
    pspec = existing.get("parameters", {})
    params_ok = (
        existing.get("runtime_id") == expected_rid
        and all(existing.get(k) == v for k, v in extra.items())
        and pspec.get("nbytes") == merged_nbytes
        and params_path.stat().st_size == pspec.get("bytes")
        and _sha256_file(params_path) == pspec.get("sha256")
    )
    if not params_ok:
        return None
    if n_rows > sqlite_threshold and "rows_sqlite" in existing and db_path.is_file():
        rspec = existing["rows_sqlite"]
        if (
            rspec.get("count") == n_rows
            and db_path.stat().st_size == rspec.get("bytes")
            and _sha256_file(db_path) == rspec.get("sha256")
        ):
            return existing
    if (
        n_rows <= sqlite_threshold
        and "rows" in existing
        and len(existing["rows"]) == n_rows
    ):
        return existing
    return None


def _verify_store_record(
    records_dir: Path, row: dict[str, Any], digest: str, *, check_sha: bool
) -> None:
    spec = row["record"]
    sharded = records_dir / digest[:2] / str(spec["file"])
    rec_file = sharded if sharded.is_file() else (records_dir / str(spec["file"]))
    if not rec_file.is_file() or rec_file.stat().st_size != spec["bytes"]:
        raise ValueError(
            f"Missing or truncated tensor record for {row.get('key', digest)}"
        )
    if check_sha and _sha256_file(rec_file) != spec["sha256"]:
        raise ValueError(f"Tensor record SHA-256 mismatch for {row.get('key', digest)}")


def _write_sqlite_rows(
    store_root: Path,
    records_dir: Path,
    row_files: list[Path],
    db_path: Path,
    row_validator: Callable[[str, Mapping[str, Any]], None] | None,
) -> dict[str, Any]:
    tmp_db = store_root / f"rows.sqlite.{os.getpid()}.tmp"
    if tmp_db.exists():
        tmp_db.unlink()
    compressor = zstandard.ZstdCompressor(level=3)
    conn = sqlite3.connect(str(tmp_db))
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute(
            "CREATE TABLE rows ("
            "key TEXT PRIMARY KEY, "
            "id TEXT NOT NULL, "
            "decoded_bytes INTEGER NOT NULL, "
            "payload BLOB NOT NULL)"
        )
        batch: list[tuple[str, str, int, bytes]] = []
        for rf in row_files:
            row = json.loads(rf.read_text())
            user_key = str(row.get("key", rf.stem))
            digest = str(row.get("digest", rf.stem))
            _verify_store_record(records_dir, row, digest, check_sha=False)
            if row_validator is not None:
                row_validator(user_key, row)
            encoded = json.dumps(
                row, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
            batch.append(
                (
                    user_key,
                    str(row.get("id", user_key)),
                    int(row["record"]["decoded_bytes"]),
                    compressor.compress(encoded),
                )
            )
            if len(batch) >= 2048:
                conn.executemany("INSERT INTO rows VALUES (?, ?, ?, ?)", batch)
                batch.clear()
        if batch:
            conn.executemany("INSERT INTO rows VALUES (?, ?, ?, ?)", batch)
            batch.clear()
        conn.execute("CREATE INDEX idx_rows_id ON rows(id)")
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp_db, db_path)
    return {
        "file": db_path.name,
        "bytes": db_path.stat().st_size,
        "sha256": _sha256_file(db_path),
        "count": len(row_files),
    }


def _discover_structure_files(
    files: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
) -> list[tuple[str, Path]]:
    if isinstance(files, Mapping):
        items = [(str(k), Path(v)) for k, v in files.items()]
    elif isinstance(files, (str, Path)):
        base = Path(files)
        if base.is_dir():
            found = sorted(
                p
                for p in base.rglob("*")
                if p.is_file() and p.suffix.lower() in _STRUCTURE_SUFFIXES
            )
            items = [(p.relative_to(base).with_suffix("").as_posix(), p) for p in found]
        elif base.is_file():
            items = [(base.stem, base)]
        else:
            raise FileNotFoundError(base)
    elif isinstance(files, Sequence):
        seen: set[str] = set()
        items = []
        for entry in files:
            p = Path(entry)
            stem = p.stem
            if stem in seen:
                raise ValueError(
                    f"Duplicate structure filename stem {stem!r}; pass a {{key: path}} mapping"
                )
            seen.add(stem)
            items.append((stem, p))
    else:
        raise TypeError(
            "files must be a directory path, sequence of paths, or {key: path} mapping"
        )
    if not items:
        raise ValueError("No structure files found to prepare")
    return items


class EnergyTensorStore:
    """Dataset-scale precompiled energy store with GPU LRU, DMA prefetch, and multi-stream scoring.

    Offline preparation deduplicates shared force-field and canonical residue
    tables once into ``parameters.pt``, writes per-structure compressed tensor
    plans into ``records/00..ff/``, and indexes large datasets in read-only
    ``rows.sqlite``. At training time, :class:`EnergyTensorStore` loads
    ``parameters.pt`` once per GPU, retains hot plans in a byte-bounded GPU LRU
    cache, prefetches upcoming batch plans asynchronously via background CPU
    ``zstandard`` decode into pinned host memory + a dedicated side CUDA stream,
    and executes :meth:`score_batch` across persistent CUDA streams with eager
    first-order heavy-atom derivative capture and a single batch finiteness check.

    Args:
        root: Sealed dataset directory created by :meth:`from_files` or
            :meth:`writer` + :meth:`seal`.
        max_cached_gpu_bytes: Maximum unique GPU bytes retained in the per-rank
            plan LRU cache (``0`` disables cross-step caching).
        max_batch_bytes: Maximum decoded bytes staged concurrently for one batch.
        max_parameter_bytes: Maximum allowed size of shared ``parameters.pt``.
        prefetch_workers: Background CPU decode worker threads (``0`` disables
            async prefetching).
        cuda_streams: Number of persistent CUDA execution streams used by
            :meth:`score_batch` to overlap small-pose kernels (``1`` runs serially).
        runtime_id: Optional explicit runtime digest override.
        dtype: Final whole-pose scoring precision (defaults to ``torch.float64``).
        device: Target torch device (defaults to PyTorch's active device).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        max_cached_gpu_bytes: int = 512 * 2**20,
        max_batch_bytes: int = 512 * 2**20,
        max_parameter_bytes: int = 512 * 2**20,
        prefetch_workers: int = 4,
        cuda_streams: int = 4,
        runtime_id: str | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        for budget in (max_batch_bytes, max_parameter_bytes, cuda_streams):
            if type(budget) is not int or budget < 1:
                raise ValueError(
                    "Byte budgets and cuda_streams must be positive integers"
                )
        for nonneg in (max_cached_gpu_bytes, prefetch_workers):
            if type(nonneg) is not int or nonneg < 0:
                raise ValueError(
                    "max_cached_gpu_bytes and prefetch_workers must be >= 0"
                )
        score_dtype = torch.float64 if dtype is None else dtype
        if score_dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")

        self.root = Path(root).resolve()
        self.records_root = (
            self.root / "records" if (self.root / "records").is_dir() else self.root
        )
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Sealed manifest.json missing under {self.root}; run EnergyTensorStore.seal()"
            )
        manifest = json.loads(manifest_path.read_text())
        expected_rid = _tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if manifest.get("runtime_id") != expected_rid:
            raise ValueError(
                "EnergyTensorStore runtime_id differs from current runtime"
            )
        self.manifest: dict[str, Any] = manifest
        self.runtime_id = expected_rid
        self.score_dtype = score_dtype
        self.device = torch.empty(0, device=resolve_device(device)).device
        self.max_cached_gpu_bytes = max_cached_gpu_bytes
        self.max_batch_bytes = max_batch_bytes
        self.max_parameter_bytes = max_parameter_bytes
        self.prefetch_workers = prefetch_workers
        self.cuda_streams = cuda_streams

        params_path = self.root / "parameters.pt"
        pspec = manifest["parameters"]
        if (
            not params_path.is_file()
            or not 0
            < params_path.stat().st_size
            == pspec["bytes"]
            <= max_parameter_bytes
            or _sha256_file(params_path) != pspec["sha256"]
        ):
            raise ValueError(
                "Shared parameters.pt missing, oversized, or checksum differs"
            )
        self.parameters = ScoringTensorParameters.load(
            params_path, self.runtime_id, device=self.device
        )
        if self.score_dtype == torch.float64:
            for tk, tv in self.parameters._tables.items():
                if tv.dtype == torch.float32:
                    self.parameters._tables_f64[tk] = tv.double()
        if self.parameters.nbytes > max_parameter_bytes:
            raise ValueError("Shared parameters exceed max_parameter_bytes")

        if "rows_sqlite" in manifest:
            rspec = manifest["rows_sqlite"]
            db_path = (self.root / str(rspec["file"])).resolve()
            if (
                not db_path.is_relative_to(self.root)
                or not db_path.is_file()
                or db_path.stat().st_size != rspec["bytes"]
                or _sha256_file(db_path) != rspec["sha256"]
            ):
                raise ValueError("Tensor row SQLite index missing or checksum differs")
            self.rows: Mapping[str, dict[str, Any]] = _SqliteRowMap(
                db_path, expected_count=int(rspec["count"])
            )
            self._keys_by_id: dict[str, tuple[str, ...]] = {}
        else:
            self.rows = manifest["rows"]
            by_id: dict[str, list[str]] = {}
            for rk, rv in self.rows.items():
                rid = rv.get("id")
                if isinstance(rid, str):
                    by_id.setdefault(rid, []).append(rk)
            self._keys_by_id = {rid: tuple(ks) for rid, ks in by_id.items()}

        self._gpu_cache: OrderedDict[str, tuple[int, BoundEnergyTensors, int]] = (
            OrderedDict()
        )
        self._cached_gpu_bytes = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_evictions = 0
        self._loads = 0
        self._prefetch_batches = 0
        self._prefetch_hits = 0
        self._prefetch_lock = threading.Lock()
        self._prefetched: OrderedDict[str, tuple[int, Future]] = OrderedDict()
        self._prefetched_bytes = 0
        self._deferred_keys: tuple[str, ...] | None = None
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(
                max_workers=prefetch_workers, thread_name_prefix="tmol-energy-store"
            )
            if prefetch_workers > 0
            else None
        )
        if prefetch_workers > 0 and self.device.type == "cuda":
            self._prefetch_stream, self._stream_lock = _get_prefetch_stream(self.device)
        else:
            self._prefetch_stream = None
            self._stream_lock = threading.Lock()

    def __enter__(self) -> EnergyTensorStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, key: object) -> bool:
        return key in self.rows

    def to(self, device: torch.device | str) -> EnergyTensorStore:
        """Return a new :class:`EnergyTensorStore` bound to ``device``."""
        target = torch.empty(0, device=device).device
        return type(self)(
            self.root,
            max_cached_gpu_bytes=self.max_cached_gpu_bytes,
            max_batch_bytes=self.max_batch_bytes,
            max_parameter_bytes=self.max_parameter_bytes,
            prefetch_workers=self.prefetch_workers,
            cuda_streams=self.cuda_streams,
            runtime_id=self.runtime_id,
            dtype=self.score_dtype,
            device=target,
        )

    @classmethod
    def writer(
        cls,
        root: str | Path,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        shard_tag: str | None = None,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
        read_only: bool = False,
    ) -> _EnergyTensorStoreWriter:
        """Open a sharded offline writer (or read-only inspector) for ``root``."""
        return _EnergyTensorStoreWriter(
            Path(root),
            shard_index=shard_index,
            shard_count=shard_count,
            shard_tag=shard_tag,
            runtime_id=runtime_id,
            manifest_extra=manifest_extra,
            read_only=read_only,
        )

    @classmethod
    def seal(
        cls,
        root: str | Path,
        *,
        sqlite_threshold: int = 4096,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
        row_validator: Callable[[str, Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Merge parameter shards and seal ``manifest.json`` (and ``rows.sqlite``)."""
        store_root = Path(root).resolve()
        expected_rid = _tensor_runtime_id() if runtime_id is None else str(runtime_id)
        params_path = store_root / "parameters.pt"
        manifest_path = store_root / "manifest.json"
        ws_path = store_root / "workspace.json"
        db_path = store_root / "rows.sqlite"
        records_dir = store_root / "records"

        ws_extra: dict[str, Any] = {}
        if ws_path.is_file():
            ws_data = json.loads(ws_path.read_text())
            for wk, wv in ws_data.items():
                if wk not in {"schema", "runtime_id"}:
                    ws_extra[wk] = wv

        row_files = _collect_row_files(store_root / "rows")
        if not row_files:
            raise ValueError(f"Cannot seal empty EnergyTensorStore at {store_root}")
        merged = _merge_parameter_shards(store_root, expected_rid)

        initial_extra = {
            **ws_extra,
            **(dict(manifest_extra) if manifest_extra is not None else {}),
        }
        if row_validator is None:
            reused = _check_reusable_manifest(
                store_root,
                expected_rid,
                merged.nbytes,
                len(row_files),
                sqlite_threshold,
                initial_extra,
            )
            if reused is not None:
                return reused

        tmp_params = params_path.with_suffix(".pt.tmp")
        merged.save(tmp_params)
        os.replace(tmp_params, params_path)

        rows_payload: dict[str, Any]
        if len(row_files) <= sqlite_threshold:
            rows_dict: dict[str, dict[str, Any]] = {}
            for rf in row_files:
                row = json.loads(rf.read_text())
                user_key = str(row.get("key", rf.stem))
                digest = str(row.get("digest", rf.stem))
                _verify_store_record(records_dir, row, digest, check_sha=True)
                if row_validator is not None:
                    row_validator(user_key, row)
                rows_dict[user_key] = row
            if db_path.is_file():
                db_path.unlink()
            rows_payload = {"rows": rows_dict}
        else:
            rows_payload = {
                "rows_sqlite": _write_sqlite_rows(
                    store_root, records_dir, row_files, db_path, row_validator
                )
            }

        final_extra = {
            **ws_extra,
            **(dict(manifest_extra) if manifest_extra is not None else {}),
        }
        manifest: dict[str, Any] = {
            **final_extra,
            "schema": _STORE_SCHEMA,
            "runtime_id": expected_rid,
            "parameters": {
                "file": "parameters.pt",
                "bytes": params_path.stat().st_size,
                "nbytes": merged.nbytes,
                "sha256": _sha256_file(params_path),
            },
            **rows_payload,
        }
        _atomic_json(manifest_path, manifest)
        return manifest

    @classmethod
    def from_files(
        cls,
        root: str | Path,
        files: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        runtime_id: str | None = None,
        optimize_hydrogens: bool = True,
        seal: bool = True,
        device: torch.device | None = None,
    ) -> Path:
        """Precompile a directory, list, or ``{key: path}`` mapping of PDB/CIF/BCIF files."""
        if seal and shard_count != 1:
            raise ValueError(
                "Pass seal=False when shard_count > 1, then call EnergyTensorStore.seal(root) once"
            )
        from tmol.io._structure_io import pose_stack_from_file

        resolved_device = resolve_device(device)
        items = _discover_structure_files(files)
        store_root = Path(root).resolve()
        with cls.writer(
            store_root,
            shard_index=shard_index,
            shard_count=shard_count,
            runtime_id=runtime_id,
        ) as writer:
            for key, file_path in items[shard_index::shard_count]:
                pose = pose_stack_from_file(
                    file_path,
                    optimize_hydrogens=False,
                    device=resolved_device,
                )
                writer.add_pose(
                    key,
                    pose,
                    metadata={"source_file": str(file_path)},
                    optimize_hydrogens=optimize_hydrogens,
                )
        if seal:
            cls.seal(store_root, runtime_id=runtime_id)
        return store_root

    @classmethod
    def from_bound(
        cls,
        rows: Mapping[str, dict[str, Any]],
        bounds: Mapping[str, BoundEnergyTensors],
        *,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
        device: torch.device | None = None,
    ) -> EnergyTensorStore:
        """Construct an in-memory store from already-bound plans (for qualification/tests)."""
        expected_rid = _tensor_runtime_id() if runtime_id is None else str(runtime_id)
        resolved = torch.empty(0, device=resolve_device(device)).device
        inst = cls.__new__(cls)
        inst.root = Path(".")
        inst.records_root = inst.root
        inst.runtime_id = expected_rid
        inst.manifest = {
            **(dict(manifest_extra) if manifest_extra is not None else {}),
            "schema": _STORE_SCHEMA,
            "runtime_id": expected_rid,
        }
        sample_bound = next(iter(bounds.values()), None)
        inst.score_dtype = (
            sample_bound.scorer._dtype if sample_bound is not None else torch.float64
        )
        inst.device = resolved
        inst.parameters = ScoringTensorParameters(expected_rid)
        inst.parameters.device = resolved
        inst.parameters._sealed = True
        inst.rows = {str(k): dict(v) for k, v in rows.items()}
        by_id: dict[str, list[str]] = {}
        for rk, rv in inst.rows.items():
            rid = rv.get("id")
            if isinstance(rid, str):
                by_id.setdefault(rid, []).append(rk)
        inst._keys_by_id = {rid: tuple(ks) for rid, ks in by_id.items()}
        total_bytes = sum(
            max(int(inst.rows[k].get("record", {}).get("decoded_bytes", 1)), 1)
            for k in bounds
        )
        inst.max_cached_gpu_bytes = max(total_bytes * 4, 64 * 2**20)
        inst.max_batch_bytes = inst.max_cached_gpu_bytes
        inst.max_parameter_bytes = inst.max_cached_gpu_bytes
        inst.prefetch_workers = 0
        inst.cuda_streams = 4
        inst._gpu_cache = OrderedDict()
        inst._cached_gpu_bytes = 0
        inst._cache_hits = 0
        inst._cache_misses = 0
        inst._cache_evictions = 0
        inst._loads = len(bounds)
        inst._prefetch_batches = 0
        inst._prefetch_hits = 0
        inst._prefetch_lock = threading.Lock()
        inst._stream_lock = threading.Lock()
        inst._prefetched = OrderedDict()
        inst._prefetched_bytes = 0
        inst._deferred_keys = None
        inst._executor = None
        inst._prefetch_stream = None
        for k, b in bounds.items():
            eb = max(int(inst.rows[k].get("record", {}).get("decoded_bytes", 1)), 1)
            inst._gpu_cache[str(k)] = (eb, b, b.source_heavy_to_packed._version)
            inst._cached_gpu_bytes += eb
        return inst

    def metadata(self, key: str) -> dict[str, Any]:
        """Return merged row and user metadata dictionary for ``key``."""
        row = self.rows[key]
        nested = row.get("metadata")
        if isinstance(nested, Mapping):
            merged = {k: v for k, v in row.items() if k != "metadata"}
            merged.update(nested)
            return merged
        return dict(row)

    def keys_for_id(self, record_id: str) -> tuple[str, ...]:
        """Return all keys matching secondary ``record_id``."""
        if isinstance(self.rows, _SqliteRowMap):
            return self.rows.keys_for_id(str(record_id))
        return self._keys_by_id.get(str(record_id), ())

    def has_inflight_prefetch(self) -> bool:
        """Return ``True`` when background DMA futures are currently staged."""
        with self._prefetch_lock:
            return bool(self._prefetched)

    def stats(self) -> dict[str, int]:
        """Return GPU LRU cache and async prefetcher telemetry counters."""
        with self._prefetch_lock:
            inflight = len(self._prefetched)
        return {
            "loads": self._loads,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_evictions": self._cache_evictions,
            "cached_entries": len(self._gpu_cache),
            "cached_gpu_bytes": self._cached_gpu_bytes,
            "prefetch_batches": self._prefetch_batches,
            "prefetch_hits": self._prefetch_hits,
            "prefetch_inflight": inflight,
        }

    def clear_cache(self) -> None:
        """Release all cached GPU plans and cancel pending prefetched transfers."""
        self._deferred_keys = None
        with self._prefetch_lock:
            futures = [fut for _, fut in self._prefetched.values()]
            self._prefetched.clear()
            self._prefetched_bytes = 0
        for fut in futures:
            fut.cancel()
        self._gpu_cache.clear()
        self._cached_gpu_bytes = 0

    def close(self) -> None:
        """Shut down background prefetch workers, SQLite handles, and cached GPU plans."""
        self.clear_cache()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._prefetch_stream = None
        if isinstance(self.rows, _SqliteRowMap):
            self.rows.close()

    def _record_dir(self, key: str, row: Mapping[str, Any]) -> Path:
        digest = str(row.get("digest") or _storage_digest(key))
        spec_file = str(row["record"]["file"])
        sharded = self.records_root / digest[:2]
        if (sharded / spec_file).is_file():
            return sharded
        return self.records_root

    def _parameter_storage_ptrs(self) -> set[int]:
        ptrs: set[int] = set()
        for table_map in (self.parameters._tables, self.parameters._tables_f64):
            for tensor in table_map.values():
                if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
                    ptrs.add(tensor.untyped_storage().data_ptr())
        return ptrs

    def _entry_gpu_bytes(
        self, bound: BoundEnergyTensors, row: Mapping[str, Any]
    ) -> int:
        declared = int(row.get("record", {}).get("decoded_bytes", 0))
        storages: dict[int, int] = {}
        _collect_owned_gpu_storages(
            bound,
            self.device,
            self._parameter_storage_ptrs(),
            storages,
            set(),
        )
        return max(sum(storages.values()), declared)

    def _load_plan_worker(self, key: str) -> tuple[EnergyTensorPlan, Any]:
        row = self.rows[key]
        rec_dir = self._record_dir(key, row)
        pin = self.device.type == "cuda"
        parsed = EnergyTensorPlan._load_host(
            rec_dir,
            row["record"],
            self.runtime_id,
            max_bytes=self.max_batch_bytes,
            pin_memory=pin,
        )
        if pin and self._prefetch_stream is not None:
            with (
                self._stream_lock,
                torch.cuda.device(self.device),
                torch.cuda.stream(self._prefetch_stream),
            ):
                plan = EnergyTensorPlan._from_host(
                    parsed,
                    self.runtime_id,
                    non_blocking=True,
                    device=self.device,
                )
                event = torch.cuda.Event()
                event.record(self._prefetch_stream)
            return plan, event
        return (
            EnergyTensorPlan._from_host(
                parsed,
                self.runtime_id,
                non_blocking=False,
                device=self.device,
            ),
            None,
        )

    def _bind_plan(self, key: str, plan: EnergyTensorPlan) -> BoundEnergyTensors:
        row = self.rows[key]
        bound = plan.bind(self.parameters, dtype=self.score_dtype)
        if "n_heavy" in row and bound.source_heavy_to_packed.numel() != int(
            row["n_heavy"]
        ):
            raise ValueError(f"Tensor record heavy-atom count mismatch for {key!r}")
        if self.parameters.nbytes > self.max_parameter_bytes:
            raise ValueError(
                "Shared parameters including float64 tables exceed max_parameter_bytes"
            )
        self._loads += 1
        return bound

    def _cache_lookup(self, key: str) -> BoundEnergyTensors | None:
        item = self._gpu_cache.get(key)
        if item is None:
            return None
        ebytes, bound, version = item
        if bound.source_heavy_to_packed._version != version:
            self._cached_gpu_bytes -= ebytes
            del self._gpu_cache[key]
            return None
        self._gpu_cache.move_to_end(key)
        self._cache_hits += 1
        return bound

    def _cache_insert(
        self, key: str, bound: BoundEnergyTensors, protected: set[str]
    ) -> None:
        if self.max_cached_gpu_bytes <= 0:
            return
        if key in self._gpu_cache:
            old_bytes, _, _ = self._gpu_cache.pop(key)
            self._cached_gpu_bytes -= old_bytes
        ebytes = self._entry_gpu_bytes(bound, self.rows[key])
        if ebytes > self.max_cached_gpu_bytes:
            return
        while (
            self._gpu_cache
            and self._cached_gpu_bytes + ebytes > self.max_cached_gpu_bytes
        ):
            victim = next((k for k in self._gpu_cache if k not in protected), None)
            if victim is None:
                return
            vbytes, _, _ = self._gpu_cache.pop(victim)
            self._cached_gpu_bytes -= vbytes
            self._cache_evictions += 1
        if self._cached_gpu_bytes + ebytes <= self.max_cached_gpu_bytes:
            self._gpu_cache[key] = (
                ebytes,
                bound,
                bound.source_heavy_to_packed._version,
            )
            self._cached_gpu_bytes += ebytes

    def prefetch(self, keys: Sequence[str]) -> None:
        """Asynchronously decode and DMA upcoming structure keys onto ``device``."""
        if self._executor is None:
            return
        unique = list(dict.fromkeys(str(k) for k in keys))
        if not unique or any(k not in self.rows for k in unique):
            return
        sizes = [int(self.rows[k]["record"]["decoded_bytes"]) for k in unique]
        if any(s < 0 for s in sizes) or sum(sizes) > self.max_batch_bytes:
            return
        needed = [k for k in unique if k not in self._gpu_cache]
        if not needed:
            return
        keep = set(needed)
        needed_bytes = sum(int(self.rows[k]["record"]["decoded_bytes"]) for k in needed)
        evicted: list[Future] = []
        with self._prefetch_lock:
            while (
                self._prefetched
                and self._prefetched_bytes + needed_bytes > self.max_batch_bytes
            ):
                stale = next((k for k in self._prefetched if k not in keep), None)
                if stale is None:
                    break
                sbytes, sfut = self._prefetched.pop(stale)
                self._prefetched_bytes -= sbytes
                evicted.append(sfut)
            submitted = False
            for key in needed:
                if key in self._prefetched:
                    self._prefetched.move_to_end(key)
                    continue
                kbytes = int(self.rows[key]["record"]["decoded_bytes"])
                if self._prefetched_bytes + kbytes > self.max_batch_bytes:
                    break
                self._prefetched[key] = (
                    kbytes,
                    self._executor.submit(self._load_plan_worker, key),
                )
                self._prefetched_bytes += kbytes
                submitted = True
            if submitted:
                self._prefetch_batches += 1
        for sfut in evicted:
            sfut.cancel()

    def prefetch_ids(self, record_ids: Sequence[str]) -> None:
        """Prefetch upcoming structures by secondary ``record_id`` when unambiguous."""
        if self._executor is None:
            return
        resolved: list[str] = []
        for rid in record_ids:
            matches = self.keys_for_id(str(rid))
            if len(matches) == 1:
                resolved.append(matches[0])
        if resolved:
            self.prefetch(resolved)

    def prefetch_loader(
        self,
        loader: Iterable[Any],
        batch_keys: Callable[[Any], Sequence[str]] | str | None = None,
        *,
        by_id: bool = False,
    ) -> Iterator[Any]:
        """Wrap a PyTorch ``DataLoader`` to stage batch ``k+1`` while batch ``k`` runs.

        Args:
            loader: Iterable yielding training batches.
            batch_keys: Field name (e.g. ``"ids"``), callable extracting keys
                from a batch, or ``None`` (auto-selects ``"keys"``/``"key"`` or
                ``"ids"``/``"id"`` on mapping batches).
            by_id: Resolve extracted values through :meth:`keys_for_id` when ``True``.
        """
        iterator = iter(loader)
        try:
            current = next(iterator)
        except StopIteration:
            return

        def _extract_raw(batch: Any) -> Sequence[Any]:
            if callable(batch_keys):
                return batch_keys(batch)
            if isinstance(batch_keys, str):
                val = batch[batch_keys]
                return (val,) if isinstance(val, str) else val
            if isinstance(batch, Mapping):
                candidates = (
                    ("ids", "id", "keys", "key")
                    if by_id
                    else ("keys", "key", "ids", "id")
                )
                for field_name in candidates:
                    if field_name in batch:
                        val = batch[field_name]
                        return (val,) if isinstance(val, str) else val
            raise TypeError(
                "Pass batch_keys='<field>' or a callable to EnergyTensorStore.prefetch_loader"
            )

        def _extract(batch: Any) -> tuple[str, ...]:
            raw = [str(x) for x in _extract_raw(batch)]
            if not by_id:
                return tuple(raw)
            out: list[str] = []
            for rid in raw:
                matches = self.keys_for_id(rid)
                if len(matches) == 1:
                    out.append(matches[0])
            return tuple(out)

        self.prefetch(_extract(current))
        while True:
            try:
                upcoming = next(iterator)
            except StopIteration:
                self._deferred_keys = None
                yield current
                return
            upcoming_keys = _extract(upcoming)
            if not self.has_inflight_prefetch():
                self._deferred_keys = None
                self.prefetch(upcoming_keys)
            else:
                self._deferred_keys = upcoming_keys
            yield current
            if self._deferred_keys is upcoming_keys:
                self._deferred_keys = None
                self.prefetch(upcoming_keys)
            current = upcoming

    def acquire_batch(self, keys: Sequence[str]) -> dict[str, BoundEnergyTensors]:
        """Stage all unique ``keys`` within ``max_batch_bytes`` and return bound plans."""
        unique_keys = tuple(dict.fromkeys(str(k) for k in keys))
        if not unique_keys:
            return {}
        if any(k not in self.rows for k in unique_keys):
            missing_key = next(k for k in unique_keys if k not in self.rows)
            raise KeyError(
                f"Structure key {missing_key!r} not found in EnergyTensorStore"
            )
        sizes = [int(self.rows[k]["record"]["decoded_bytes"]) for k in unique_keys]
        if any(s < 0 for s in sizes) or sum(sizes) > self.max_batch_bytes:
            raise ValueError("Batch exceeds EnergyTensorStore max_batch_bytes budget")

        staged: dict[str, BoundEnergyTensors] = {}
        missing: list[str] = []
        for key in unique_keys:
            cached = self._cache_lookup(key)
            if cached is not None:
                staged[key] = cached
            else:
                missing.append(key)

        if not missing:
            if self._deferred_keys is not None:
                deferred = self._deferred_keys
                self._deferred_keys = None
                self.prefetch(deferred)
            return staged

        self._cache_misses += len(missing)
        prefetched_futures: dict[str, Future] = {}
        cold_keys: list[str] = []
        with self._prefetch_lock:
            for key in missing:
                item = self._prefetched.pop(key, None)
                if item is not None:
                    pbytes, fut = item
                    self._prefetched_bytes -= pbytes
                    prefetched_futures[key] = fut
                else:
                    cold_keys.append(key)

        if self._deferred_keys is not None:
            deferred = self._deferred_keys
            self._deferred_keys = None
            self.prefetch(deferred)

        cold_futures: dict[str, Future] = {}
        if len(cold_keys) > 1 and self._executor is not None:
            cold_futures = {
                key: self._executor.submit(self._load_plan_worker, key)
                for key in cold_keys
            }

        protected = set(unique_keys)
        with torch.no_grad():
            for key in missing:
                if key in prefetched_futures:
                    plan, event = prefetched_futures[key].result()
                    self._prefetch_hits += 1
                    if event is not None:
                        torch.cuda.current_stream(self.device).wait_event(event)
                    bound = self._bind_plan(key, plan)
                elif key in cold_futures:
                    plan, event = cold_futures[key].result()
                    if event is not None:
                        torch.cuda.current_stream(self.device).wait_event(event)
                    bound = self._bind_plan(key, plan)
                else:
                    row = self.rows[key]
                    plan = EnergyTensorPlan._load_plan(
                        self._record_dir(key, row),
                        row["record"],
                        self.runtime_id,
                        max_bytes=self.max_batch_bytes,
                        device=self.device,
                    )
                    bound = self._bind_plan(key, plan)
                staged[key] = bound
                self._cache_insert(key, bound, protected)
        return staged

    def __getitem__(self, key: str) -> BoundEnergyTensors:
        """Stage ``key`` and return an isolated :class:`BoundEnergyTensors` scorer."""
        staged = self.acquire_batch((str(key),))[str(key)]
        return staged.fork() if self.max_cached_gpu_bytes > 0 else staged

    def score(
        self,
        key: str,
        heavy_coords: torch.Tensor,
        seed: int = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        """Stage ``key`` and evaluate its differentiable energy score."""
        bound = self.acquire_batch((str(key),))[str(key)]
        return bound.score(
            heavy_coords,
            seed=seed,
            sum_terms=sum_terms,
            apply_weights=apply_weights,
        )

    def _run_pose_streamed(
        self,
        key_list: list[str],
        unique_keys: tuple[str, ...],
        staged: Mapping[str, BoundEnergyTensors],
        heavies: list[torch.Tensor],
        seeds: list[int],
        *,
        sum_terms: bool,
        apply_weights: bool,
    ) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
        cuda = self.device.type == "cuda"
        use_streams = (
            cuda
            and sum_terms
            and len(key_list) > 1
            and self.cuda_streams > 1
            and not torch.cuda.is_current_stream_capturing()
        )
        results: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        with torch.random.fork_rng(devices=[self.device] if cuda else []):
            if not use_streams:
                for k, h_i, s_i in zip(key_list, heavies, seeds):
                    results.append(
                        staged[k]._score_pose_unchecked(
                            h_i,
                            s_i,
                            sum_terms=sum_terms,
                            apply_weights=apply_weights,
                            _fork_rng=False,
                        )
                    )
                return results

            streams = _get_exec_streams(
                self.device, min(len(unique_keys), self.cuda_streams)
            )
            caller_stream = torch.cuda.current_stream(self.device)
            for s in streams:
                s.wait_stream(caller_stream)
            stream_for_key = {
                uk: streams[idx % len(streams)] for idx, uk in enumerate(unique_keys)
            }
            for k, h_i, s_i in zip(key_list, heavies, seeds):
                exec_stream = stream_for_key[k]
                h_i.record_stream(exec_stream)
                with torch.cuda.device(self.device), torch.cuda.stream(exec_stream):
                    e_i, g_i = staged[k]._score_pose_unchecked(
                        h_i,
                        s_i,
                        sum_terms=True,
                        apply_weights=apply_weights,
                        _fork_rng=False,
                    )
                results.append((e_i, g_i))
            for s in streams:
                caller_stream.wait_stream(s)
            for e_i, g_i in results:
                e_i.record_stream(caller_stream)
                if g_i is not None:
                    g_i.record_stream(caller_stream)
        return results

    def score_batch(
        self,
        keys: Sequence[str],
        heavy_coords: Sequence[torch.Tensor] | torch.Tensor,
        seed: int | Sequence[int] = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        """Stage all ``keys`` and return differentiable energies across the batch.

        Executes distinct topologies concurrently across ``self.cuda_streams``
        persistent CUDA streams with eager first-order heavy-atom derivative
        capture and a single batch-end finiteness check.

        Args:
            keys: Sequence of ``batch_size`` structure keys in this store.
            heavy_coords: Sequence of ``[n_heavy_i, 3]`` tensors, or a padded
                ``Tensor[float32 | float64]`` of shape ``[batch_size, max_n_heavy, 3]``
                (automatically sliced to ``[:n_heavy_i]`` per structure).
            seed: Deterministic OptH simulated-annealing seed (int or per-pose sequence).
            sum_terms: Sum across score terms when ``True``.
            apply_weights: Apply score-function weights when ``True``.

        Returns:
            ``Tensor[score_dtype]`` of shape ``[batch_size]`` when ``sum_terms=True``,
            else ``[batch_size, n_terms]``.
        """
        key_list = [str(k) for k in keys]
        if not key_list:
            raise ValueError("keys must be non-empty")
        if isinstance(heavy_coords, torch.Tensor):
            if heavy_coords.ndim != 3 or heavy_coords.shape[0] != len(key_list):
                raise ValueError(
                    "Padded heavy_coords tensor must have shape [batch_size, max_n_heavy, 3]"
                )
            coord_items: list[torch.Tensor] = [
                heavy_coords[i] for i in range(len(key_list))
            ]
            is_padded = True
        else:
            if len(heavy_coords) != len(key_list):
                raise ValueError("heavy_coords length must match keys length")
            coord_items = list(heavy_coords)
            is_padded = False

        if isinstance(seed, Sequence):
            if len(seed) != len(key_list):
                raise ValueError("Per-pose seed sequence must match keys length")
            seeds = [int(s) for s in seed]
        else:
            seeds = [int(seed)] * len(key_list)

        unique_keys = tuple(dict.fromkeys(key_list))
        staged = self.acquire_batch(unique_keys)

        heavies: list[torch.Tensor] = []
        for k, coords in zip(key_list, coord_items):
            bound = staged[k]
            n_heavy = bound.source_heavy_to_packed.numel()
            raw = coords[:n_heavy] if is_padded else coords
            heavies.append(bound._normalize_heavy(raw))

        results = self._run_pose_streamed(
            key_list,
            unique_keys,
            staged,
            heavies,
            seeds,
            sum_terms=sum_terms,
            apply_weights=apply_weights,
        )

        raw_energies = [
            (
                e.squeeze(0)
                if sum_terms and e.ndim > 0 and e.shape[0] == 1
                else (
                    e.squeeze(-1)
                    if not sum_terms and e.ndim == 2 and e.shape[-1] == 1
                    else e
                )
            )
            for e, _ in results
        ]
        stacked_detached = torch.stack([e.detach() for e in raw_energies], dim=0)
        flat_heavies = torch.cat([h.detach().reshape(-1) for h in heavies])
        finite = (
            torch.isfinite(stacked_detached).all() & torch.isfinite(flat_heavies).all()
        )
        grads = [g.reshape(-1) for _, g in results if g is not None]
        if grads:
            finite = finite & torch.isfinite(torch.cat(grads)).all()
        if not bool(finite):
            raise ValueError(
                "Nonfinite coordinates, energy, or gradient in EnergyTensorStore.score_batch"
            )

        outputs: list[torch.Tensor] = []
        for h_i, e_out, (_, g_i) in zip(heavies, raw_energies, results):
            if g_i is not None:
                outputs.append(_AttachHeavyGrad.apply(h_i, e_out, g_i))
            else:
                outputs.append(e_out)
        return torch.stack(outputs, dim=0)

    __call__ = score_batch
