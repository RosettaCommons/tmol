"""Dataset-scale precompiled energy store with GPU LRU and async prefetch."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any

import torch
import zstandard

from tmol.pose._pose_stack import PoseStack
from tmol.score._energy_tensor_plan import (
    BoundEnergyTensors,
    EnergyTensorPlan,
    ScoringTensorParameters,
    _AttachHeavyGrad,
    _tensor_runtime_id,
)
from tmol.score._score_function import ScoreFunction, WholePoseScoringModule
from tmol.utility import resolve_device

_STORE_SCHEMA = "tmol.energy_tensor_store.v2"
_DEFAULT_SQLITE_THRESHOLD = 4096
_STRUCTURE_SUFFIXES = frozenset({".pdb", ".cif", ".mmcif", ".bcif"})
_exec_streams: dict[int, list[torch.cuda.Stream]] = {}
_prefetch_streams: dict[int, tuple[torch.cuda.Stream, threading.Lock]] = {}
_STREAM_GUARD = threading.Lock()
_HELD_LOCKS = threading.local()


def _get_exec_streams(device: torch.device, count: int) -> list[torch.cuda.Stream]:
    idx = 0 if device.index is None else int(device.index)
    with _STREAM_GUARD:
        pool = _exec_streams.setdefault(idx, [])
        while len(pool) < count:
            pool.append(torch.cuda.Stream(device=device))
        return list(pool[:count])


def _get_prefetch_stream(
    device: torch.device,
) -> tuple[torch.cuda.Stream, threading.Lock]:
    idx = 0 if device.index is None else int(device.index)
    with _STREAM_GUARD:
        if idx not in _prefetch_streams:
            _prefetch_streams[idx] = (
                torch.cuda.Stream(device=device),
                threading.Lock(),
            )
        return _prefetch_streams[idx]


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    os.replace(tmp, path)


def _storage_digest(key: str) -> str:
    return (
        key
        if len(key) == 64 and all(c in "0123456789abcdef" for c in key)
        else hashlib.sha256(key.encode()).hexdigest()
    )


def _sharded_file(base: Path, digest: str, name: str) -> Path:
    flat = base / name
    return flat if flat.is_file() else (base / digest[:2] / name)


def _matches_file_spec(
    path: Path,
    spec: Mapping[str, Any],
    *,
    check_sha: bool = True,
    max_bytes: int | None = None,
) -> bool:
    size = spec.get("bytes")
    if not path.is_file() or type(size) is not int or path.stat().st_size != size:
        return False
    if max_bytes is not None and not 0 < size <= max_bytes:
        return False
    return not check_sha or _sha256_file(path) == spec.get("sha256")


@contextmanager
def _lock_key(locks_dir: Path, digest: str) -> Iterator[None]:
    held: set[Path] = getattr(_HELD_LOCKS, "paths", None) or set()
    _HELD_LOCKS.paths = held
    lock_path = (locks_dir / digest[:2] / f"{digest}.lock").resolve()
    if lock_path in held:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        held.add(lock_path)
        try:
            yield
        finally:
            held.discard(lock_path)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _verify_store_record(
    records_dir: Path, row: Mapping[str, Any], digest: str, *, check_sha: bool
) -> None:
    spec = row["record"]
    rec = _sharded_file(records_dir, digest, str(spec["file"]))
    if not _matches_file_spec(rec, spec, check_sha=False):
        raise ValueError(
            f"Missing or truncated tensor record: {row.get('key', digest)}"
        )
    if check_sha and _sha256_file(rec) != spec["sha256"]:
        raise ValueError(f"Tensor record SHA-256 mismatch: {row.get('key', digest)}")


def _merge_parameter_shards(root: Path, expected_rid: str) -> ScoringTensorParameters:
    sdir, ppath = root / "parameter_shards", root / "parameters.pt"
    shards = ([ppath] if ppath.is_file() else []) + (
        sorted(sdir.glob("parameters*.pt")) if sdir.is_dir() else []
    )
    if not shards:
        raise FileNotFoundError(f"No parameter shards found under {root}")
    merged, cpu = ScoringTensorParameters(expected_rid), torch.device("cpu")
    for sf in shards:
        merged._tables.update(
            ScoringTensorParameters.load(sf, expected_rid, device=cpu)._tables
        )
    return merged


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
        for p in map(Path, files):
            if p.stem in seen:
                raise ValueError(
                    f"Duplicate filename stem {p.stem!r}; pass a {{key: path}} mapping"
                )
            seen.add(p.stem)
            items.append((p.stem, p))
    else:
        raise TypeError(
            "files must be a directory path, sequence of paths, or {key: path} mapping"
        )
    if not items:
        raise ValueError("No structure files found to prepare")
    return items


class _SqliteRowMap(Mapping[str, dict[str, Any]]):
    def __init__(self, db_path: Path, *, expected_count: int) -> None:
        self._count = expected_count
        self._lock = threading.Lock()
        self._dctx = zstandard.ZstdDecompressor()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            f"file:{db_path}?mode=ro", uri=True, check_same_thread=False
        )
        self._conn.execute("PRAGMA query_only = ON")
        actual = self._conn.execute("SELECT COUNT(*) FROM rows").fetchone()
        if not actual or int(actual[0]) != expected_count:
            self.close()
            raise ValueError("Tensor row SQLite count differs from manifest")
        self._fetch_row = lru_cache(maxsize=8192)(self._query_row)
        self._fetch_ids = lru_cache(maxsize=8192)(self._query_ids)

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Tensor row SQLite store is closed")
        return self._conn

    def _query_row(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            cur = (
                self._require_conn()
                .execute("SELECT payload FROM rows WHERE key = ?", (key,))
                .fetchone()
            )
            return None if cur is None else json.loads(self._dctx.decompress(cur[0]))

    def _query_ids(self, record_id: str) -> tuple[str, ...]:
        with self._lock:
            rows = self._require_conn().execute(
                "SELECT key FROM rows WHERE id = ? ORDER BY key", (record_id,)
            )
            return tuple(str(r[0]) for r in rows)

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, key: str) -> dict[str, Any]:
        if (row := self._fetch_row(key)) is None:
            raise KeyError(key)
        return row

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            rows = self._require_conn().execute("SELECT key FROM rows ORDER BY key")
            return iter([r[0] for r in rows])

    def keys_for_id(self, record_id: str) -> tuple[str, ...]:
        return self._fetch_ids(record_id)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            self._fetch_row.cache_clear()
            self._fetch_ids.cache_clear()


class _EnergyTensorStoreWriter:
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
        ws_path, mf_path = self.root / "workspace.json", self.root / "manifest.json"
        meta_src = mf_path if mf_path.is_file() else ws_path
        if read_only and not meta_src.is_file():
            raise FileNotFoundError(f"Workspace metadata missing under {self.root}")
        if meta_src.is_file():
            ex = json.loads(meta_src.read_text())
            bad_extra = manifest_extra and any(
                k in ex and ex[k] != v for k, v in manifest_extra.items()
            )
            if ex.get("runtime_id") != self.runtime_id or bad_extra:
                raise ValueError(
                    "EnergyTensorStore workspace metadata differs from current runtime"
                )
        if not read_only:
            for d in (
                self.records_dir,
                self.rows_dir,
                self.locks_dir,
                self.param_shards_dir,
            ):
                d.mkdir(parents=True, exist_ok=True)
            if not ws_path.is_file():
                _atomic_json(
                    ws_path,
                    {
                        "schema": _STORE_SCHEMA,
                        "runtime_id": self.runtime_id,
                        **dict(manifest_extra or {}),
                    },
                )
        self.parameters = ScoringTensorParameters(self.runtime_id)
        tag = f"-{shard_tag}" if shard_tag else ""
        self._shard_param_path = (
            self.param_shards_dir / f"parameters{tag}-{shard_index}-of-{shard_count}.pt"
        )
        if self._shard_param_path.is_file():
            loaded = ScoringTensorParameters.load(
                self._shard_param_path, self.runtime_id, device=torch.device("cpu")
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
        if self.read_only:
            raise ValueError("Cannot write parameter shards on a read-only writer")
        self._dirty_params = True
        self.flush()
        return self._shard_param_path

    def lock(self, key: str):
        return _lock_key(self.locks_dir, _storage_digest(key))

    def _file(self, base: Path, digest: str, suffix: str) -> Path:
        return _sharded_file(base, digest, f"{digest}{suffix}")

    def has(self, key: str) -> bool:
        d = _storage_digest(key)
        return (
            self._file(self.rows_dir, d, ".json").is_file()
            and self._file(self.records_dir, d, ".bin").is_file()
        )

    def read_row(self, key: str, *, verify_sha256: bool = True) -> dict[str, Any]:
        d = _storage_digest(key)
        rf = self._file(self.rows_dir, d, ".json")
        if not rf.is_file() or not self._file(self.records_dir, d, ".bin").is_file():
            raise FileNotFoundError(f"Prepared tensor record missing for {key!r}")
        row = json.loads(rf.read_text())
        _verify_store_record(self.records_dir, row, d, check_sha=bool(verify_sha256))
        return row

    def update_metadata(self, key: str, updates: Mapping[str, Any]) -> dict[str, Any]:
        if self.read_only:
            raise ValueError("Cannot update metadata on a read-only writer")
        d = _storage_digest(key)
        with _lock_key(self.locks_dir, d):
            row = self.read_row(key, verify_sha256=False)
            row["metadata"] = {**dict(row.get("metadata", {})), **dict(updates)}
            for k, v in updates.items():
                if k not in {"key", "digest", "record", "metadata"}:
                    row[k] = v
            _atomic_json(self._file(self.rows_dir, d, ".json"), row)
            return row

    def merge_parameters(
        self, *, device: torch.device | str | None = None
    ) -> ScoringTensorParameters:
        self.flush()
        merged = _merge_parameter_shards(self.root, self.runtime_id)
        return merged if device is None else merged.to(resolve_device(device))

    def to_store(
        self,
        keys: Sequence[str],
        parameters: ScoringTensorParameters | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> EnergyTensorStore:
        active = self.parameters if parameters is None else parameters
        target = resolve_device(device) if device is not None else active.device
        if active.device != target:
            active = active.to(target)
        rows_map, bounds_map = {}, {}
        for k in dict.fromkeys(str(x) for x in keys):
            row = self.read_row(k, verify_sha256=False)
            rows_map[k] = row
            rdir = self._file(self.records_dir, _storage_digest(k), ".bin").parent
            plan = EnergyTensorPlan._load_plan(
                rdir, row["record"], self.runtime_id, device=target
            )
            bounds_map[k] = plan.bind(active, dtype=dtype, device=target)
        return EnergyTensorStore.from_bound(
            rows_map, bounds_map, runtime_id=self.runtime_id, device=target
        )

    def add_file(
        self,
        key: str,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
        *,
        record_id: str | None = None,
        optimize_hydrogens: bool = True,
        overwrite: bool = False,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        from tmol.io._structure_io import pose_stack_from_file

        pose = pose_stack_from_file(
            path, optimize_hydrogens=False, device=resolve_device(device)
        )
        meta = {"source_file": str(path), **dict(metadata or {})}
        return self.add_pose(
            key,
            pose,
            metadata=meta,
            record_id=record_id,
            optimize_hydrogens=optimize_hydrogens,
            overwrite=overwrite,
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
        if self.read_only or not isinstance(key, str) or not key:
            raise ValueError(
                "Writable EnergyTensorStore writer and non-empty string key required"
            )
        digest = _storage_digest(key)
        rec_path = self.records_dir / digest[:2] / f"{digest}.bin"
        with _lock_key(self.locks_dir, digest):
            if not overwrite and self.has(key):
                existing = self.read_row(key, verify_sha256=True)
                if existing.get("key", key) != key:
                    raise ValueError(f"Key digest collision for {key!r}")
                return existing
            prev_n = len(self.parameters._tables)
            plan = EnergyTensorPlan.from_pose(
                pose_stack,
                self.parameters,
                source_heavy_to_packed,
                scorer,
                orientation_score,
                optimize_hydrogens=optimize_hydrogens,
            )
            rec_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_rec = rec_path.with_suffix(".bin.tmp")
            spec = plan.save(tmp_rec)
            os.replace(tmp_rec, rec_path)
            spec["file"] = rec_path.name
            meta = dict(metadata or {})
            rid = str(record_id) if record_id is not None else str(meta.get("id", key))
            top = {
                k: v
                for k, v in meta.items()
                if k not in {"key", "digest", "record", "metadata"}
            }
            row = {
                **top,
                "key": key,
                "id": rid,
                "digest": digest,
                "n_heavy": int(plan._state["leaf"]["source"].numel()),
                "record": spec,
                "metadata": meta,
            }
            _atomic_json(self._file(self.rows_dir, digest, ".json"), row)
            if (
                len(self.parameters._tables) != prev_n
                or not self._shard_param_path.is_file()
            ):
                self._dirty_params = True
                self.flush()
            return row


class EnergyTensorStore:
    """Dataset-scale precompiled energy store with GPU LRU and async prefetch."""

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
        device: torch.device | str | None = None,
    ) -> None:
        if any(
            type(b) is not int or b < 1
            for b in (max_batch_bytes, max_parameter_bytes, cuda_streams)
        ):
            raise ValueError("Byte budgets and cuda_streams must be positive integers")
        if any(
            type(n) is not int or n < 0
            for n in (max_cached_gpu_bytes, prefetch_workers)
        ):
            raise ValueError("max_cached_gpu_bytes and prefetch_workers must be >= 0")
        score_dtype = torch.float64 if dtype is None else dtype
        if score_dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")

        self.root = Path(root).resolve()
        self.records_root = (
            rec_sub if (rec_sub := self.root / "records").is_dir() else self.root
        )
        if not (mf_path := self.root / "manifest.json").is_file():
            raise FileNotFoundError(
                f"Sealed manifest.json missing under {self.root}; call seal()"
            )
        manifest = json.loads(mf_path.read_text())
        expected_rid = _tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if manifest.get("runtime_id") != expected_rid:
            raise ValueError(
                "EnergyTensorStore runtime_id differs from current runtime"
            )
        target_dev = torch.empty(0, device=resolve_device(device)).device
        ppath = self.root / "parameters.pt"
        if not _matches_file_spec(
            ppath, manifest["parameters"], max_bytes=max_parameter_bytes
        ):
            raise ValueError(
                "Shared parameters.pt missing, oversized, or checksum differs"
            )
        params = ScoringTensorParameters.load(
            ppath, expected_rid, device=target_dev, _verify_keys=False
        )
        if score_dtype == torch.float64:
            for k, v in params._tables.items():
                if v.dtype == torch.float32:
                    params._tables_f64[k] = v.double()
        if params.nbytes > max_parameter_bytes:
            raise ValueError("Shared parameters exceed max_parameter_bytes")

        if "rows_sqlite" in manifest:
            rs = manifest["rows_sqlite"]
            db = (self.root / str(rs["file"])).resolve()
            if not (db.is_relative_to(self.root) and _matches_file_spec(db, rs)):
                raise ValueError("Tensor row SQLite index missing or checksum differs")
            rows: Mapping[str, dict[str, Any]] = _SqliteRowMap(
                db, expected_count=int(rs["count"])
            )
        else:
            rows = manifest["rows"]
        self._configure(
            manifest,
            expected_rid,
            score_dtype,
            target_dev,
            params,
            rows,
            (max_cached_gpu_bytes, max_batch_bytes, max_parameter_bytes),
            prefetch_workers,
            cuda_streams,
        )

    def _configure(
        self,
        manifest: dict[str, Any],
        runtime_id: str,
        score_dtype: torch.dtype,
        device: torch.device,
        parameters: ScoringTensorParameters,
        rows: Mapping[str, dict[str, Any]],
        budgets: tuple[int, int, int],
        prefetch_workers: int,
        cuda_streams: int,
    ) -> None:
        self.manifest = manifest
        self.runtime_id = runtime_id
        self.score_dtype = score_dtype
        self.device = device
        self.parameters = parameters
        self.rows = rows
        self._ids_lookup = lru_cache(maxsize=8192)(
            lambda rid: tuple(k for k, v in self.rows.items() if v.get("id") == rid)
        )
        self.max_cached_gpu_bytes, self.max_batch_bytes, self.max_parameter_bytes = (
            budgets
        )
        self.prefetch_workers, self.cuda_streams = prefetch_workers, cuda_streams
        self._gpu_cache: OrderedDict[str, tuple[int, BoundEnergyTensors, int]] = (
            OrderedDict()
        )
        self._cached_gpu_bytes = self._cache_hits = self._cache_misses = (
            self._cache_evictions
        ) = 0
        self._loads = self._prefetch_batches = self._prefetch_hits = (
            self._prefetched_bytes
        ) = 0
        self._prefetch_lock = threading.Lock()
        self._prefetched: OrderedDict[str, tuple[int, Future]] = OrderedDict()
        self._deferred_keys: tuple[str, ...] | None = None
        self._executor = (
            ThreadPoolExecutor(
                max_workers=prefetch_workers, thread_name_prefix="tmol-energy-store"
            )
            if prefetch_workers > 0
            else None
        )
        if prefetch_workers > 0 and device.type == "cuda":
            self._prefetch_stream, self._stream_lock = _get_prefetch_stream(device)
        else:
            self._prefetch_stream, self._stream_lock = None, threading.Lock()

    def __enter__(self) -> EnergyTensorStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, key: object) -> bool:
        return key in self.rows

    def to(self, device: torch.device | str) -> EnergyTensorStore:
        return type(self)(
            self.root,
            max_cached_gpu_bytes=self.max_cached_gpu_bytes,
            max_batch_bytes=self.max_batch_bytes,
            max_parameter_bytes=self.max_parameter_bytes,
            prefetch_workers=self.prefetch_workers,
            cuda_streams=self.cuda_streams,
            runtime_id=self.runtime_id,
            dtype=self.score_dtype,
            device=torch.empty(0, device=device).device,
        )

    @classmethod
    def writer(cls, root: str | Path, **kwargs: Any) -> _EnergyTensorStoreWriter:
        return _EnergyTensorStoreWriter(Path(root), **kwargs)

    @staticmethod
    def _reusable_sealed_manifest(
        root: Path,
        rid: str,
        nbytes: int,
        n_rows: int,
        thresh: int,
        extra: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        if not (mf_path := root / "manifest.json").is_file():
            return None
        ex = json.loads(mf_path.read_text())
        ps = ex.get("parameters", {})
        if (
            ex.get("runtime_id") != rid
            or any(ex.get(k) != v for k, v in extra.items())
            or ps.get("nbytes") != nbytes
            or not _matches_file_spec(root / "parameters.pt", ps)
        ):
            return None
        if n_rows > thresh:
            rs = ex.get("rows_sqlite", {})
            return (
                ex
                if rs.get("count") == n_rows
                and _matches_file_spec(root / "rows.sqlite", rs)
                else None
            )
        return ex if len(ex.get("rows", {})) == n_rows else None

    @staticmethod
    def _write_sqlite_index(
        root: Path, iter_rows: Iterable[tuple[str, dict[str, Any]]]
    ) -> dict[str, Any]:
        db_path, tmp_db = root / "rows.sqlite", root / f".rows.sqlite.{os.getpid()}.tmp"
        tmp_db.unlink(missing_ok=True)
        cctx, count = zstandard.ZstdCompressor(level=3), 0
        conn = sqlite3.connect(tmp_db)
        try:
            conn.execute("PRAGMA journal_mode = OFF")
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute(
                "CREATE TABLE rows "
                "(key TEXT PRIMARY KEY, id TEXT NOT NULL, payload BLOB NOT NULL)"
            )
            batch: list[tuple[str, str, bytes]] = []
            for ukey, row in iter_rows:
                count += 1
                raw = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
                batch.append((ukey, str(row.get("id", ukey)), cctx.compress(raw)))
                if len(batch) >= 4096:
                    conn.executemany("INSERT INTO rows VALUES (?, ?, ?)", batch)
                    batch.clear()
            if batch:
                conn.executemany("INSERT INTO rows VALUES (?, ?, ?)", batch)
            conn.execute("CREATE INDEX idx_rows_id ON rows(id)")
            conn.commit()
        finally:
            conn.close()
        os.replace(tmp_db, db_path)
        return {
            "file": db_path.name,
            "bytes": db_path.stat().st_size,
            "sha256": _sha256_file(db_path),
            "count": count,
        }

    @classmethod
    def seal(
        cls,
        root: str | Path,
        *,
        sqlite_threshold: int = _DEFAULT_SQLITE_THRESHOLD,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
        row_validator: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        sroot = Path(root).resolve()
        records_dir, rows_dir = sroot / "records", sroot / "rows"
        rid = _tensor_runtime_id() if runtime_id is None else str(runtime_id)
        ws_meta = (
            json.loads(wf.read_text())
            if (wf := sroot / "workspace.json").is_file()
            else {}
        )
        if "runtime_id" in ws_meta and ws_meta["runtime_id"] != rid:
            raise ValueError(
                "EnergyTensorStore workspace runtime_id differs from current runtime"
            )
        extra = {
            **{k: v for k, v in ws_meta.items() if k not in {"schema", "runtime_id"}},
            **dict(manifest_extra or {}),
        }
        merged = _merge_parameter_shards(sroot, rid)
        by_digest = {
            p.stem: p
            for pat in ("*.json", "*/*.json")
            for p in (rows_dir.glob(pat) if rows_dir.is_dir() else ())
            if not p.name.endswith(".qualification.json")
        }
        if not (row_files := [by_digest[k] for k in sorted(by_digest)]):
            raise FileNotFoundError(f"No prepared row files found under {rows_dir}")
        if (
            reused := cls._reusable_sealed_manifest(
                sroot, rid, merged.nbytes, len(row_files), sqlite_threshold, extra
            )
        ) is not None:
            return reused

        ppath, tmp_p = sroot / "parameters.pt", sroot / "parameters.pt.tmp"
        merged.save(tmp_p)
        os.replace(tmp_p, ppath)
        check_sha = len(row_files) <= sqlite_threshold

        def iter_validated() -> Iterator[tuple[str, dict[str, Any]]]:
            seen: set[str] = set()
            for rf in row_files:
                row = json.loads(rf.read_text())
                if (ukey := str(row.get("key", rf.stem))) in seen:
                    raise ValueError(f"Duplicate structure key {ukey!r} while sealing")
                seen.add(ukey)
                if row_validator is not None:
                    row_validator(ukey, row)
                _verify_store_record(records_dir, row, rf.stem, check_sha=check_sha)
                yield ukey, row

        manifest: dict[str, Any] = {
            **extra,
            "schema": _STORE_SCHEMA,
            "runtime_id": rid,
            "parameters": {
                "file": ppath.name,
                "bytes": ppath.stat().st_size,
                "nbytes": merged.nbytes,
                "sha256": _sha256_file(ppath),
            },
        }
        if len(row_files) > sqlite_threshold:
            manifest["rows_sqlite"] = cls._write_sqlite_index(sroot, iter_validated())
        else:
            manifest["rows"] = dict(iter_validated())
        if manifest_extra is not None:
            manifest.update(dict(manifest_extra))
        _atomic_json(sroot / "manifest.json", manifest)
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
        overwrite: bool = False,
        seal: bool = True,
        device: torch.device | str | None = None,
    ) -> Path:
        if seal and shard_count != 1:
            raise ValueError(
                "Pass seal=False when shard_count > 1, then call seal(root) once"
            )
        sroot = Path(root).resolve()
        items = _discover_structure_files(files)[shard_index::shard_count]
        with cls.writer(
            sroot,
            shard_index=shard_index,
            shard_count=shard_count,
            runtime_id=runtime_id,
        ) as w:
            for k, fp in items:
                w.add_file(
                    k,
                    fp,
                    optimize_hydrogens=optimize_hydrogens,
                    overwrite=overwrite,
                    device=device,
                )
        if seal:
            cls.seal(sroot, runtime_id=runtime_id)
        return sroot

    @classmethod
    def from_poses(
        cls,
        root: str | Path,
        pose_stacks: Mapping[str, PoseStack] | Sequence[tuple[str, PoseStack]],
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        runtime_id: str | None = None,
        optimize_hydrogens: bool = True,
        overwrite: bool = False,
        seal: bool = True,
    ) -> Path:
        if seal and shard_count != 1:
            raise ValueError(
                "Pass seal=False when shard_count > 1, then call seal(root) once"
            )
        raw = pose_stacks.items() if isinstance(pose_stacks, Mapping) else pose_stacks
        if not (items := [(str(k), p) for k, p in raw]):
            raise ValueError("pose_stacks must be non-empty")
        sroot = Path(root).resolve()
        with cls.writer(
            sroot,
            shard_index=shard_index,
            shard_count=shard_count,
            runtime_id=runtime_id,
        ) as w:
            for k, p in items[shard_index::shard_count]:
                w.add_pose(
                    k, p, optimize_hydrogens=optimize_hydrogens, overwrite=overwrite
                )
        if seal:
            cls.seal(sroot, runtime_id=runtime_id)
        return sroot

    @classmethod
    def from_bound(
        cls,
        rows: Mapping[str, dict[str, Any]],
        bounds: Mapping[str, BoundEnergyTensors],
        *,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
        device: torch.device | str | None = None,
    ) -> EnergyTensorStore:
        rid = _tensor_runtime_id() if runtime_id is None else str(runtime_id)
        resolved = torch.empty(0, device=resolve_device(device)).device
        inst = cls.__new__(cls)
        inst.root = inst.records_root = Path(".")
        sample = next(iter(bounds.values()), None)
        params = ScoringTensorParameters(rid)
        params.device, params._sealed = resolved, True
        rows_copy = {str(k): dict(v) for k, v in rows.items()}
        budget = max(
            sum(
                max(int(rows_copy[k].get("record", {}).get("decoded_bytes", 1)), 1)
                for k in bounds
            )
            * 4,
            64 * 2**20,
        )
        score_dt = getattr(
            sample,
            "_score_dtype",
            getattr(getattr(sample, "scorer", None), "_dtype", torch.float64),
        )
        inst._configure(
            {**dict(manifest_extra or {}), "schema": _STORE_SCHEMA, "runtime_id": rid},
            rid,
            score_dt,
            resolved,
            params,
            rows_copy,
            (budget, budget, budget),
            0,
            4,
        )
        inst._loads = len(bounds)
        for k, b in bounds.items():
            eb = max(int(rows_copy[k].get("record", {}).get("decoded_bytes", 1)), 1)
            inst._gpu_cache[str(k)] = (eb, b, b.source_heavy_to_packed._version)
            inst._cached_gpu_bytes += eb
        return inst

    def metadata(self, key: str) -> dict[str, Any]:
        row = self.rows[key]
        nested = row.get("metadata")
        return (
            {**{k: v for k, v in row.items() if k != "metadata"}, **nested}
            if isinstance(nested, Mapping)
            else dict(row)
        )

    def keys_for_id(self, record_id: str) -> tuple[str, ...]:
        if isinstance(self.rows, _SqliteRowMap):
            return self.rows.keys_for_id(record_id)
        return self._ids_lookup(record_id)

    def has_inflight_prefetch(self) -> bool:
        with self._prefetch_lock:
            return any(not fut.done() for _, fut in self._prefetched.values())

    def stats(self) -> dict[str, int]:
        return {
            "cached_entries": len(self._gpu_cache),
            "cached_gpu_bytes": self._cached_gpu_bytes,
            "parameter_gpu_bytes": (
                self.parameters.nbytes if self.device.type == "cuda" else 0
            ),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_evictions": self._cache_evictions,
            "loads": self._loads,
            "prefetch_batches": self._prefetch_batches,
            "prefetch_hits": self._prefetch_hits,
        }

    def clear_cache(self) -> None:
        self._gpu_cache.clear()
        self._cached_gpu_bytes = 0
        self._deferred_keys = None
        with self._prefetch_lock:
            futs = [fut for _, fut in self._prefetched.values()]
            self._prefetched.clear()
            self._prefetched_bytes = 0
        for fut in futs:
            fut.cancel()

    def close(self) -> None:
        self.clear_cache()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        if isinstance(self.rows, _SqliteRowMap):
            self.rows.close()

    def _record_dir(self, key: str, row: Mapping[str, Any]) -> Path:
        return _sharded_file(
            self.records_root,
            str(row.get("digest") or _storage_digest(key)),
            str(row["record"]["file"]),
        ).parent

    def _entry_gpu_bytes(
        self, bound: BoundEnergyTensors, row: Mapping[str, Any]
    ) -> int:
        declared = int(row.get("record", {}).get("decoded_bytes", 0))
        return (
            max(int(fn()), declared)
            if callable(fn := getattr(bound, "_owned_gpu_bytes", None))
            else declared
        )

    def _load_plan_worker(self, key: str) -> tuple[EnergyTensorPlan, Any]:
        row, pin = self.rows[key], self.device.type == "cuda"
        parsed = EnergyTensorPlan._load_host(
            self._record_dir(key, row),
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
                    parsed, self.runtime_id, non_blocking=True, device=self.device
                )
                ev = torch.cuda.Event()
                ev.record(self._prefetch_stream)
            return plan, ev
        return (
            EnergyTensorPlan._from_host(
                parsed, self.runtime_id, non_blocking=False, device=self.device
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
        if (item := self._gpu_cache.get(key)) is None:
            return None
        ebytes, bound, ver = item
        if bound.source_heavy_to_packed._version != ver:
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
            self._cached_gpu_bytes -= self._gpu_cache.pop(key)[0]
        if (
            ebytes := self._entry_gpu_bytes(bound, self.rows[key])
        ) > self.max_cached_gpu_bytes:
            return
        while (
            self._gpu_cache
            and self._cached_gpu_bytes + ebytes > self.max_cached_gpu_bytes
        ):
            if (
                victim := next((k for k in self._gpu_cache if k not in protected), None)
            ) is None:
                return
            self._cached_gpu_bytes -= self._gpu_cache.pop(victim)[0]
            self._cache_evictions += 1
        self._gpu_cache[key] = (ebytes, bound, bound.source_heavy_to_packed._version)
        self._cached_gpu_bytes += ebytes

    def prefetch(self, keys: Sequence[str]) -> None:
        if self._executor is None or isinstance(keys, str):
            return
        if not (unique := list(dict.fromkeys(str(k) for k in keys))) or any(
            k not in self.rows for k in unique
        ):
            return
        sizes = [int(self.rows[k]["record"]["decoded_bytes"]) for k in unique]
        if any(s < 0 for s in sizes) or sum(sizes) > self.max_batch_bytes:
            return
        if not (needed := [k for k in unique if k not in self._gpu_cache]):
            return
        keep, need_b = set(needed), sum(
            int(self.rows[k]["record"]["decoded_bytes"]) for k in needed
        )
        evicted: list[Future] = []
        with self._prefetch_lock:
            while (
                self._prefetched
                and self._prefetched_bytes + need_b > self.max_batch_bytes
            ):
                if (
                    stale := next((k for k in self._prefetched if k not in keep), None)
                ) is None:
                    break
                sb, sf = self._prefetched.pop(stale)
                self._prefetched_bytes -= sb
                evicted.append(sf)
            submitted = False
            for key in needed:
                if key in self._prefetched:
                    self._prefetched.move_to_end(key)
                    continue
                if (
                    self._prefetched_bytes
                    + (kb := int(self.rows[key]["record"]["decoded_bytes"]))
                    > self.max_batch_bytes
                ):
                    break
                self._prefetched[key] = (
                    kb,
                    self._executor.submit(self._load_plan_worker, key),
                )
                self._prefetched_bytes += kb
                submitted = True
            self._prefetch_batches += int(submitted)
        for sf in evicted:
            sf.cancel()

    def prefetch_loader(
        self,
        loader: Iterable[Any],
        batch_keys: Callable[[Any], Sequence[str]] | str | None = None,
        *,
        by_id: bool = False,
    ) -> Iterator[Any]:
        it = iter(loader)
        try:
            current = next(it)
        except StopIteration:
            return

        def extract(batch: Any) -> tuple[str, ...]:
            fields = (
                ("ids", "id", "keys", "key") if by_id else ("keys", "key", "ids", "id")
            )
            if callable(batch_keys):
                seq = batch_keys(batch)
            else:
                name = batch_keys or next(
                    (
                        x
                        for x in fields
                        if (isinstance(batch, Mapping) and x in batch)
                        or hasattr(batch, x)
                    ),
                    None,
                )
                if not isinstance(name, str):
                    raise TypeError(
                        "Pass batch_keys='<field>' or a callable to prefetch_loader"
                    )
                v = batch[name] if isinstance(batch, Mapping) else getattr(batch, name)
                seq = (v,) if isinstance(v, str) else v
            if not by_id:
                return tuple(str(x) for x in seq)
            return tuple(m[0] for x in seq if len(m := self.keys_for_id(str(x))) == 1)

        self.prefetch(extract(current))
        for upcoming in it:
            up_keys = extract(upcoming)
            if not self.has_inflight_prefetch():
                self._deferred_keys = None
                self.prefetch(up_keys)
            else:
                self._deferred_keys = up_keys
            yield current
            if self._deferred_keys is up_keys:
                self._deferred_keys = None
                self.prefetch(up_keys)
            current = upcoming
        self._deferred_keys = None
        yield current

    def acquire_batch(self, keys: Sequence[str]) -> dict[str, BoundEnergyTensors]:
        if isinstance(keys, str):
            raise TypeError("Pass a sequence of keys to acquire_batch")
        if not (unique := tuple(dict.fromkeys(str(k) for k in keys))):
            return {}
        if missing_k := next((k for k in unique if k not in self.rows), None):
            raise KeyError(
                f"Structure key {missing_k!r} not found in EnergyTensorStore"
            )
        sizes = [int(self.rows[k]["record"]["decoded_bytes"]) for k in unique]
        if any(s < 0 for s in sizes) or sum(sizes) > self.max_batch_bytes:
            raise ValueError("Batch exceeds EnergyTensorStore max_batch_bytes budget")

        staged: dict[str, BoundEnergyTensors] = {}
        missing = [
            k
            for k in unique
            if (c := self._cache_lookup(k)) is None or staged.setdefault(k, c) is None
        ]
        if not missing:
            if (deferred := self._deferred_keys) is not None:
                self._deferred_keys = None
                self.prefetch(deferred)
            return staged

        self._cache_misses += len(missing)
        pf_futs, cold = {}, []
        with self._prefetch_lock:
            for k in missing:
                if (item := self._prefetched.pop(k, None)) is not None:
                    self._prefetched_bytes -= item[0]
                    pf_futs[k] = item[1]
                else:
                    cold.append(k)
        if (deferred := self._deferred_keys) is not None:
            self._deferred_keys = None
            self.prefetch(deferred)
        cold_futs = (
            {k: self._executor.submit(self._load_plan_worker, k) for k in cold}
            if len(cold) > 1 and self._executor
            else {}
        )
        protected = set(unique)
        with torch.no_grad():
            for k in missing:
                if (fut := pf_futs.get(k) or cold_futs.get(k)) is not None:
                    plan, ev = fut.result()
                    self._prefetch_hits += int(k in pf_futs)
                    if ev is not None:
                        torch.cuda.current_stream(self.device).wait_event(ev)
                else:
                    row = self.rows[k]
                    plan = EnergyTensorPlan._load_plan(
                        self._record_dir(k, row),
                        row["record"],
                        self.runtime_id,
                        max_bytes=self.max_batch_bytes,
                        device=self.device,
                    )
                staged[k] = bound = self._bind_plan(k, plan)
                self._cache_insert(k, bound, protected)
        return staged

    def __getitem__(self, key: str) -> BoundEnergyTensors:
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
        return self.acquire_batch((str(key),))[str(key)].score(
            heavy_coords, seed=seed, sum_terms=sum_terms, apply_weights=apply_weights
        )

    @staticmethod
    def _unpack_batch_inputs(
        keys: Sequence[str],
        heavy_coords: Sequence[torch.Tensor] | torch.Tensor,
        seed: int | Sequence[int],
    ) -> tuple[list[str], list[Any], list[int], bool]:
        if isinstance(keys, str):
            raise TypeError(
                "Pass a key sequence to score_batch, or use store.score(key, coords)"
            )
        if not (key_list := [str(k) for k in keys]):
            raise ValueError("keys must be non-empty")
        is_padded = isinstance(heavy_coords, torch.Tensor)
        if is_padded:
            assert isinstance(heavy_coords, torch.Tensor)
            if heavy_coords.ndim != 3 or heavy_coords.shape[0] != len(key_list):
                raise ValueError(
                    "Padded heavy_coords must have shape [batch, max_n_heavy, 3]"
                )
            coord_items: list[Any] = [heavy_coords[i] for i in range(len(key_list))]
        else:
            if len(heavy_coords) != len(key_list):
                raise ValueError("heavy_coords length must match keys length")
            coord_items = list(heavy_coords)
        if isinstance(seed, Sequence):
            if len(seed) != len(key_list):
                raise ValueError("Per-pose seed sequence must match keys length")
            seeds = [int(s) for s in seed]
        else:
            seeds = [int(seed)] * len(key_list)
        return key_list, coord_items, seeds, is_padded

    def score_batch(
        self,
        keys: Sequence[str],
        heavy_coords: Sequence[torch.Tensor] | torch.Tensor,
        seed: int | Sequence[int] = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        key_list, coord_items, seeds, is_padded = self._unpack_batch_inputs(
            keys, heavy_coords, seed
        )
        unique = tuple(dict.fromkeys(key_list))
        staged = self.acquire_batch(unique)
        heavies = [
            staged[k]._normalize_heavy(
                c[: staged[k].source_heavy_to_packed.numel()] if is_padded else c
            )
            for k, c in zip(key_list, coord_items, strict=True)
        ]

        cuda = self.device.type == "cuda"
        use_streams = (
            cuda
            and sum_terms
            and len(key_list) > 1
            and self.cuda_streams > 1
            and not torch.cuda.is_current_stream_capturing()
        )
        streams = (
            _get_exec_streams(self.device, min(len(unique), self.cuda_streams))
            if use_streams
            else []
        )
        caller = torch.cuda.current_stream(self.device) if streams else None
        for s in streams:
            s.wait_stream(caller)  # type: ignore[arg-type]
        by_key = (
            {uk: streams[i % len(streams)] for i, uk in enumerate(unique)}
            if streams
            else {}
        )

        results: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        with torch.random.fork_rng(devices=[self.device] if cuda else []):
            for k, h, s_seed in zip(key_list, heavies, seeds, strict=True):
                if (es := by_key.get(k)) is not None:
                    h.record_stream(es)
                with (
                    torch.cuda.device(self.device) if es is not None else nullcontext()
                ), (torch.cuda.stream(es) if es is not None else nullcontext()):
                    results.append(
                        staged[k]._score_pose_unchecked(
                            h,
                            s_seed,
                            sum_terms=sum_terms,
                            apply_weights=apply_weights,
                            _fork_rng=False,
                        )
                    )
            for s in streams:
                caller.wait_stream(s)  # type: ignore[union-attr]
            if caller is not None:
                for e_i, g_i in results:
                    e_i.record_stream(caller)
                    if g_i is not None:
                        g_i.record_stream(caller)

        def trim(e: torch.Tensor) -> torch.Tensor:
            if sum_terms and e.ndim > 0 and e.shape[0] == 1:
                return e.squeeze(0)
            return (
                e.squeeze(-1)
                if not sum_terms and e.ndim == 2 and e.shape[-1] == 1
                else e
            )

        raw_e = [trim(e) for e, _ in results]
        grads = [g.reshape(-1) for _, g in results if g is not None]
        e_ok = torch.isfinite(torch.stack([e.detach() for e in raw_e])).all()
        h_ok = torch.isfinite(
            torch.cat([h.detach().reshape(-1) for h in heavies])
        ).all()
        if not bool(
            e_ok
            & h_ok
            & (True if not grads else torch.isfinite(torch.cat(grads)).all())
        ):
            raise ValueError(
                "Nonfinite coordinates, energy, or gradient in score_batch"
            )
        return torch.stack(
            [
                _AttachHeavyGrad.apply(h, eo, g) if g is not None else eo
                for h, eo, (_, g) in zip(heavies, raw_e, results, strict=True)
            ],
            dim=0,
        )

    __call__ = score_batch
