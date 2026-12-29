"""Sharded datasets, sealed indexes, caching and prefetch for tensor energy plans."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from copy import deepcopy
from functools import lru_cache
import fcntl
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Self, TYPE_CHECKING
from weakref import ref

import numpy as np
import zstandard

from tmol_core.pack.tensor_opth import pack_rotamer_layouts, validate_seed
from tmol_core.runtime import Array, Device
from tmol_core.scoring.tensor_energy import (
    HEADER_LIMIT,
    is_zstd_tensor_record,
    tensor_runtime_id,
)

if TYPE_CHECKING:
    from tmol_core.io.methyl_branches import MethylBranch
    from tmol_core.pose.pose_stack import PoseStack

TENSOR_STORE_SCHEMA = "tmol.energy_tensor_store.v2"
DEFAULT_SQLITE_THRESHOLD = 4096
_JSON_SCALARS = frozenset((str, int, float, bool, type(None)))
_MANIFEST_FIELDS = frozenset(
    ("schema", "runtime_id", "parameters", "rows", "rows_sqlite")
)
_RECORD_FIELDS = frozenset(("key", "digest", "record", "metadata"))
_dump_row_json = json.JSONEncoder(sort_keys=True, separators=(",", ":")).encode
_UNSET = object()


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _file_spec(path: Path, saved=None) -> dict[str, Any]:
    if isinstance(saved, Mapping) and "bytes" in saved:
        sz, digest = int(saved["bytes"]), str(saved["sha256"])
    else:
        sz, digest = path.stat().st_size, sha256_file(path)
    return {"file": path.name, "bytes": sz, "sha256": digest}


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(_dump_row_json(payload))
    os.replace(tmp, path)


def storage_digest(key: str) -> str:
    if len(key) == 64 and all(c in "0123456789abcdef" for c in key):
        return key
    return hashlib.sha256(key.encode()).hexdigest()


def sharded_file(base: Path, digest: str, name: str) -> Path:
    root, cand = base.resolve(), base / name
    if not cand.is_file():
        s = digest[:2]
        if len(s) != 2 or s in (".", "..") or "/" in s or "\\" in s:
            raise ValueError("Tensor record path leaves its archive")
        cand = base / s / name
    res = cand.resolve()
    if res == root or not res.is_relative_to(root):
        raise ValueError("Tensor record path leaves its archive")
    return cand


def matches_file_spec(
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
    return not check_sha or sha256_file(path) == spec.get("sha256")


@contextmanager
def lock_key(locks_dir: Path, digest: str) -> Iterator[None]:
    lp = (locks_dir / digest[:2] / f"{digest}.lock").resolve()
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield


def verify_store_record(
    records_dir: Path, row: Mapping[str, Any], digest: str, *, check_sha: bool
) -> None:
    spec, label = row["record"], row.get("key", digest)
    rec = sharded_file(records_dir, digest, str(spec["file"]))
    if not matches_file_spec(rec, spec, check_sha=False):
        raise ValueError(f"Missing or truncated tensor record: {label}")
    if check_sha and sha256_file(rec) != spec["sha256"]:
        raise ValueError(f"Tensor record SHA-256 mismatch: {label}")


def _check_keys(items, empty_msg):
    if not items:
        raise ValueError(empty_msg)
    seen = set()
    for key, _ in items:
        if not key or (d := storage_digest(key)) in seen:
            raise ValueError(
                f"Duplicate or empty storage key for {key!r}. "
                "Pass a mapping with unique keys."
            )
        seen.add(d)


def discover_structure_files(
    files: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
) -> list[tuple[str, Path]]:
    from tmol_core.io.structure_io import _format_from_extension, _uncompressed_path

    if isinstance(files, Mapping):
        items = [(str(k), Path(v)) for k, v in files.items()]
    elif isinstance(files, (str, Path)):
        base = Path(files)
        if base.is_dir():
            items = [
                (_uncompressed_path(p).relative_to(base).with_suffix("").as_posix(), p)
                for p in sorted(
                    p
                    for p in base.rglob("*")
                    if p.is_file() and _format_from_extension(p) in ("pdb", "cif")
                )
            ]
        elif base.is_file():
            items = [(_uncompressed_path(base).stem, base)]
        else:
            raise FileNotFoundError(base)
    elif isinstance(files, Sequence):
        items = [(_uncompressed_path(p).stem, p) for p in map(Path, files)]
    else:
        raise TypeError(
            "files must be a directory path, sequence of paths, or {key: path} mapping"
        )
    _check_keys(items, "No structure files found to prepare")
    return items


class SqliteRowMap(Mapping[str, dict[str, Any]]):
    def __init__(
        self, db_path: Path, *, expected_count: int, max_row_bytes: int = HEADER_LIMIT
    ) -> None:
        self._db_path, self._pid = db_path.resolve(), os.getpid()
        self._count, self._max_row_bytes = expected_count, max_row_bytes
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = self._connect()
        actual = self._conn.execute("SELECT COUNT(*) FROM rows").fetchone()
        if not actual or int(actual[0]) != expected_count:
            self._conn.close()
            raise ValueError("Tensor row SQLite count differs from manifest")

    def _connect(self) -> sqlite3.Connection:
        uri = f"{self._db_path.as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
        self._dctx = zstandard.ZstdDecompressor()
        self._fetch_row = lru_cache(maxsize=8192)(self._query_row)
        return conn

    def _ensure_local(self, *, closing=False) -> None:
        if self._pid == (pid := os.getpid()):
            return
        # Never reuse an inherited lock or SQLite connection across os.fork().
        self._lock = threading.Lock()
        if self._conn is not None:
            self._conn = None if closing else self._connect()
        self._pid = pid

    def _conn_or_raise(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Tensor row SQLite store is closed")
        return self._conn

    def _query_row(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn_or_raise().execute(
                "SELECT payload FROM rows WHERE key = ?", (key,)
            )
            if (row := cur.fetchone()) is None:
                return None
            raw = row[0]
            if not isinstance(raw, (bytes, bytearray, memoryview)):
                raise ValueError("Corrupt SQLite tensor row payload")
            try:
                fr, lim = zstandard.get_frame_parameters(raw), self._max_row_bytes
                bad_sz = fr.content_size == zstandard.CONTENTSIZE_UNKNOWN or not (
                    2 <= fr.content_size <= lim
                )
                if bad_sz or fr.window_size > lim:
                    raise ValueError("Tensor row decoded size or window exceeds limit")
                decoded = self._dctx.decompress(
                    raw, max_output_size=lim, allow_extra_data=False
                )
            except zstandard.ZstdError as err:
                raise ValueError("Invalid compressed SQLite tensor row") from err
            if not isinstance(parsed := json.loads(decoded), dict):
                raise ValueError("Corrupt SQLite tensor row JSON")
            return parsed

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, key: str) -> dict[str, Any]:
        # A cache hit skips _query_row, including on the first read after fork.
        self._ensure_local()
        if (row := self._fetch_row(key)) is None:
            raise KeyError(key)
        return row

    def __iter__(self) -> Iterator[str]:
        self._ensure_local()
        with self._lock:
            rows = self._conn_or_raise().execute("SELECT key FROM rows ORDER BY key")
        while True:
            with self._lock:
                self._conn_or_raise()
                if not (chunk := rows.fetchmany(1024)):
                    return
            yield from (k for (k,) in chunk)

    def close(self) -> None:
        self._ensure_local(closing=True)
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            # Detach LRU so in-flight misses cannot serve after close.
            self._fetch_row = self._query_row


def _is_row_file(name: str) -> bool:
    return name.endswith(".json") and not name.endswith(".qualification.json")


def _invalidate_seal(root: Path) -> None:
    if (root / "manifest.json").is_file():
        (root / ".unsealed").touch()


def _publish(root: Path, tmp: Path, path: Path) -> None:
    _invalidate_seal(root)
    os.replace(tmp, path)


def _iter_row_entries(rows_dir: Path):
    if not rows_dir.is_dir():
        return
    with os.scandir(rows_dir) as rows:
        for e in rows:
            if e.is_dir():
                with os.scandir(e.path) as shard:
                    yield from (r for r in shard if _is_row_file(r.name))
            elif _is_row_file(e.name):
                yield e


def reusable_sealed_manifest(
    root: Path, rid: str, nbytes: int, thresh: int, extra: Mapping[str, Any]
) -> dict[str, Any] | None:
    if (root / ".unsealed").exists() or not (mf := root / "manifest.json").is_file():
        return None
    try:
        ex = json.loads(mf.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(ex, dict) or not isinstance(ps := ex.get("parameters"), Mapping):
        return None
    pf = str(ps.get("file", "parameters.bin"))
    if (
        ex.get("schema") != TENSOR_STORE_SCHEMA
        or ex.get("runtime_id") != rid
        or any(k not in ex or ex[k] != v for k, v in extra.items())
        or ps.get("nbytes") != nbytes
        or pf not in ("parameters.bin", "parameters.pt")
        or (root / pf).resolve().parent != root
        or not matches_file_spec(root / pf, ps)
        or not (n_rows := sum(1 for _ in _iter_row_entries(root / "rows")))
    ):
        return None
    if n_rows > thresh:
        rs = ex.get("rows_sqlite")
        return (
            ex
            if isinstance(rs, Mapping)
            and rs.get("count") == n_rows
            and rs.get("file") == "rows.sqlite"
            and matches_file_spec(root / "rows.sqlite", rs)
            else None
        )
    r = ex.get("rows")
    return ex if isinstance(r, Mapping) and len(r) == n_rows else None


def write_sqlite_index(
    root: Path, iter_rows: Iterable[tuple[str, dict[str, Any]]]
) -> dict[str, Any]:
    db_path, tmp_db = root / "rows.sqlite", root / f".rows.sqlite.{os.getpid()}.tmp"
    tmp_db.unlink(missing_ok=True)
    cctx = zstandard.ZstdCompressor(level=3)

    def encoded():
        for key, row in iter_rows:
            raw = _dump_row_json(row).encode()
            if len(raw) > HEADER_LIMIT:
                raise ValueError(f"SQLite row {key!r} exceeds {HEADER_LIMIT} bytes")
            yield key, str(row.get("id", key)), cctx.compress(raw)

    ddl = "CREATE TABLE rows (key TEXT PRIMARY KEY, id TEXT NOT NULL, payload BLOB NOT NULL)"
    with closing(sqlite3.connect(tmp_db)) as conn:
        for sql in ("PRAGMA journal_mode = OFF", "PRAGMA synchronous = OFF", ddl):
            conn.execute(sql)
        count = conn.executemany(
            "INSERT INTO rows VALUES (?, ?, ?)", encoded()
        ).rowcount
        conn.execute("CREATE INDEX idx_rows_id ON rows(id)")
        conn.commit()
    os.replace(tmp_db, db_path)
    return {**_file_spec(db_path), "count": count}


def extract_loader_keys(
    batch: Any, batch_keys: Callable[[Any], Sequence[str]] | str | None
) -> tuple[str, ...]:
    if callable(batch_keys):
        seq = batch_keys(batch)
    else:
        is_map = isinstance(batch, Mapping)
        has = (lambda k: k in batch) if is_map else (lambda k: hasattr(batch, k))
        name = batch_keys or next(
            (k for k in ("keys", "key", "ids", "id") if has(k)), None
        )
        if not isinstance(name, str):
            raise TypeError(
                "Pass batch_keys='<field>' or a callable to prefetch_loader"
            )
        seq = batch[name] if is_map else getattr(batch, name)
    return tuple(str(x) for x in ((seq,) if isinstance(seq, str) else seq))


def _json_obj(fields, *, manifest: bool = False, n_heavy: Any = _UNSET):
    if manifest:
        fields = {} if fields is None else dict(fields)
        if conflicts := _MANIFEST_FIELDS.intersection(fields):
            raise ValueError(f"Reserved fields in manifest_extra: {sorted(conflicts)}")
    elif n_heavy is not _UNSET:
        if (
            _RECORD_FIELDS.intersection(fields)
            or fields.get("n_heavy", n_heavy) != n_heavy
        ):
            raise ValueError("Metadata cannot replace tensor record fields")
        fields = {k: v for k, v in fields.items() if k != "n_heavy"}
    if not fields:
        return {}
    if not all(isinstance(k, str) for k in fields):
        raise TypeError("JSON metadata keys must be strings")
    return json.loads(json.dumps(fields, sort_keys=True, allow_nan=False))


def _read_json(path: Path, invalid_msg: str, not_dict_msg: str | None = None):
    try:
        saved = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise ValueError(invalid_msg) from err
    if not isinstance(saved, dict):
        raise ValueError(invalid_msg if not_dict_msg is None else not_dict_msg)
    return saved


def _workspace_fields(root: Path, rid: str) -> dict[str, Any]:
    fields = {}
    for name in ("workspace.json", "manifest.json"):
        if (p := root / name).is_file():
            saved = _read_json(
                p, f"Invalid JSON in {name}", f"Expected JSON object in {name}"
            )
            if saved.get("runtime_id") != rid:
                raise ValueError(
                    "EnergyTensorStore workspace runtime_id differs from current runtime"
                )
            fields.update((k, v) for k, v in saved.items() if k not in _MANIFEST_FIELDS)
    return fields


def _flat_row(row):
    fields = dict(row)
    nested = fields.pop("metadata", None)
    return {**nested, **fields} if isinstance(nested, Mapping) else fields


def _shard_ver(path: Path):
    st = path.stat()
    return st.st_ino, st.st_mtime_ns, st.st_size


def _merge_shard(params, path: Path):
    loaded = type(params).load(path, params.runtime_id, device="cpu")
    params._tables.update(loaded._tables)


@contextmanager
def _append_tables(tables, hints=None):
    """Keep earlier records' tables if preparing or binding a new record fails."""
    prev = len(tables)
    try:
        yield
    except Exception:
        while len(tables) > prev:
            tables.popitem()
        if hints is not None:
            hints.clear()
        raise


class BaseEnergyTensorStoreWriter:
    """Framework-neutral sharded writer for EnergyTensorStore archives."""

    def __init__(
        self,
        store_cls: type[BaseEnergyTensorStore],
        root: Path,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
    ) -> None:
        self._store_cls = store_cls
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError("Invalid shard_index / shard_count")
        self.root = Path(root).resolve()
        self.runtime_id = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if not self.runtime_id:
            raise ValueError("runtime_id must be non-empty")
        extra = _json_obj(manifest_extra, manifest=True)
        self.records_dir, self.rows_dir = self.root / "records", self.root / "rows"
        self.locks_dir = self.root / "locks"
        self.param_shards_dir = self.root / "parameter_shards"
        with lock_key(self.locks_dir, "workspace"):
            saved = _workspace_fields(self.root, self.runtime_id)
            for k, v in extra.items():
                if k in saved and saved[k] != v:
                    raise ValueError(f"Conflicting manifest_extra value for {k!r}")
            ws, added = self.root / "workspace.json", extra.keys() - saved.keys()
            if added:
                _invalidate_seal(self.root)
            if added or not ws.is_file():
                payload = {
                    "schema": TENSOR_STORE_SCHEMA,
                    "runtime_id": self.runtime_id,
                    **saved,
                    **extra,
                }
                atomic_json(ws, payload)
        for d in (self.records_dir, self.rows_dir, self.param_shards_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.parameters = store_cls._param_cls(self.runtime_id)
        self._parameter_lock = threading.Lock()
        fname = f"parameters-{shard_index}-of-{shard_count}.bin"
        self._shard_param_path = self.param_shards_dir / fname
        self._saved_version, self._saved_table_count = None, -1
        for sfx in store_cls._parameter_suffixes:
            if (p := self._shard_param_path.with_suffix(sfx)).is_file():
                self._saved_version = _shard_ver(p)
                _merge_shard(self.parameters, p)
                if p == self._shard_param_path:
                    self._saved_table_count = len(self.parameters._tables)
                break

    def _save_parameters(self):
        if len(self.parameters._tables) == self._saved_table_count:
            return
        p = self._shard_param_path
        with lock_key(self.locks_dir, p.stem):
            if p.is_file() and _shard_ver(p) != self._saved_version:
                _merge_shard(self.parameters, p)
            tmp = p.with_suffix(".bin.tmp")
            self.parameters.save(tmp)
            _publish(self.root, tmp, p)
            self._saved_version = _shard_ver(p)
            self._saved_table_count = len(self.parameters._tables)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        pass

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.has(key)

    def _file(self, base: Path, digest: str, suffix: str) -> Path:
        return sharded_file(base, digest, f"{digest}{suffix}")

    def _lookup(self, key, digest, *, adding=False):
        if not (p := self._file(self.rows_dir, digest, ".json")).is_file():
            return None
        row = json.loads(p.read_text())
        if row.get("key", key) != key:
            if adding:
                raise ValueError(
                    f"Key digest collision for {key!r} with {row['key']!r}"
                )
            return None
        if not self._file(self.records_dir, digest, ".bin").is_file():
            return None
        return _flat_row(row)

    def has(self, key: str) -> bool:
        return self._lookup(key, storage_digest(key)) is not None

    def read_row(self, key: str, *, verify_sha256: bool = True) -> dict[str, Any]:
        d = storage_digest(key)
        if (row := self._lookup(key, d)) is None:
            raise FileNotFoundError(f"Prepared tensor record missing for {key!r}")
        verify_store_record(self.records_dir, row, d, check_sha=bool(verify_sha256))
        return row

    def update_metadata(self, key: str, updates: Mapping[str, Any]) -> dict[str, Any]:
        d = storage_digest(key)
        with lock_key(self.locks_dir, d):
            row = self.read_row(key, verify_sha256=False)
            row.update(_json_obj(updates, n_heavy=row["n_heavy"]))
            _invalidate_seal(self.root)
            atomic_json(self._file(self.rows_dir, d, ".json"), row)
            return row

    def add_file(
        self,
        key: str,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
        *,
        record_id: str | None = None,
        optimize_hydrogens: bool = True,
        overwrite: bool = False,
        device: Any = None,
    ) -> dict[str, Any]:
        pose = self._store_cls._plan_cls._pose_from_file(path, device)
        meta = {"source_file": str(path), **({} if metadata is None else metadata)}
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
        pose_stack: Any,
        source_heavy_to_packed: Any = None,
        scorer: Any = None,
        orientation_score: Any = None,
        metadata: dict[str, Any] | None = None,
        *,
        record_id: str | None = None,
        optimize_hydrogens: bool = True,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(key, str) or not key:
            raise ValueError("Expected a non-empty string key")
        d = storage_digest(key)
        with lock_key(self.locks_dir, d):
            if (ex := self._lookup(key, d, adding=True)) is not None and not overwrite:
                verify_store_record(self.records_dir, ex, d, check_sha=True)
                return ex
            rec_p = self._file(self.records_dir, d, ".bin")
            tmp_rec, params = rec_p.with_suffix(".bin.tmp"), self.parameters
            with (
                self._parameter_lock,
                _append_tables(params._tables, params._last_key_by_slot),
            ):
                plan = self._store_cls._plan_cls.from_pose(
                    pose_stack,
                    params,
                    source_heavy_to_packed,
                    scorer,
                    orientation_score,
                    optimize_hydrogens=optimize_hydrogens,
                )
                n_heavy = len(plan._state["leaf"]["source"])
                meta = _json_obj({} if metadata is None else metadata, n_heavy=n_heavy)
                rid = str(meta.get("id", key) if record_id is None else record_id)
                spec = plan.save(tmp_rec)
                # Publish tables before the first row that needs them.
                self._save_parameters()
            _publish(self.root, tmp_rec, rec_p)
            spec["file"] = rec_p.name
            row = dict(meta, key=key, id=rid, digest=d, n_heavy=n_heavy, record=spec)
            atomic_json(self._file(self.rows_dir, d, ".json"), row)
            return row


def _layout_bytes(v) -> int:
    if isinstance(v, dict):
        return sum(map(_layout_bytes, v.values()))
    if isinstance(v, tuple):
        return sum(map(_layout_bytes, v))
    return 0 if isinstance(v, int) else v.nbytes


class BaseEnergyTensorStore:
    """Framework-neutral sharded EnergyTensorStore base (LRU + async prefetch)."""

    _plan_cls: Any
    _param_cls: Any
    _parameter_suffixes = (".bin",)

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
        dtype: Any = None,
        device: Any = None,
    ) -> None:
        pos = (max_batch_bytes, max_parameter_bytes, cuda_streams)
        if any(type(b) is not int or b < 1 for b in pos):
            raise ValueError("Byte budgets and cuda_streams must be positive integers")
        nonneg = (max_cached_gpu_bytes, prefetch_workers)
        if any(type(n) is not int or n < 0 for n in nonneg):
            raise ValueError("max_cached_gpu_bytes and prefetch_workers must be >= 0")
        score_dtype = self._resolve_score_dtype(dtype)
        dev = self._param_cls._resolve_device(device)
        self.root = Path(root).resolve()
        rec = self.root / "records"
        self.records_root = rec if rec.is_dir() else self.root
        if (self.root / ".unsealed").exists():
            raise ValueError(
                "Tensor workspace changed after sealing. Call seal() again."
            )
        if not (mf := self.root / "manifest.json").is_file():
            raise FileNotFoundError(
                f"Sealed manifest.json missing under {self.root}; call seal()"
            )
        manifest = _read_json(mf, "Invalid EnergyTensorStore manifest JSON")
        rid = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if manifest.get("schema") != TENSOR_STORE_SCHEMA:
            raise ValueError("Unsupported EnergyTensorStore schema")
        if manifest.get("runtime_id") != rid:
            raise ValueError(
                "EnergyTensorStore runtime_id differs from current runtime"
            )
        if not isinstance(pspec := manifest.get("parameters"), Mapping):
            raise ValueError("Invalid EnergyTensorStore parameter manifest")
        pf = str(pspec.get("file", "parameters.bin"))
        if (ppath := (self.root / pf).resolve()).parent != self.root:
            raise ValueError(f"Shared {pf} missing, oversized, or checksum differs")
        params = self._param_cls._load_checked(
            ppath,
            rid,
            device=dev,
            max_bytes=max_parameter_bytes,
            verify_keys=False,
            file_spec=pspec,
        )
        self._prepare_parameters(params, score_dtype)
        if params.nbytes > max_parameter_bytes:
            raise ValueError("Shared parameters exceed max_parameter_bytes")
        if "rows_sqlite" in manifest:
            rs = manifest["rows_sqlite"]
            if (
                not isinstance(rs, Mapping)
                or not isinstance(rs.get("file"), str)
                or type(rs.get("count")) is not int
                or rs["count"] < 0
            ):
                raise ValueError("Invalid EnergyTensorStore SQLite row index manifest")
            db = (self.root / rs["file"]).resolve()
            if not (db.is_relative_to(self.root) and matches_file_spec(db, rs)):
                raise ValueError("Tensor row SQLite index missing or checksum differs")
            rows: Any = SqliteRowMap(db, expected_count=rs["count"])
        elif not isinstance(rows := manifest.get("rows"), dict):
            raise ValueError("Invalid EnergyTensorStore row manifest")
        self.manifest, self.runtime_id, self.score_dtype = manifest, rid, score_dtype
        self.device, self.parameters, self.rows = dev, params, rows
        self.max_parameter_bytes, self.cuda_streams = max_parameter_bytes, cuda_streams
        self._init_cache(max_cached_gpu_bytes, max_batch_bytes, prefetch_workers)
        self._init_backend_streams()

    def _init_cache(self, cache_bytes, batch_bytes, prefetch_workers, *, closed=False):
        self.max_cached_gpu_bytes, self.max_batch_bytes = cache_bytes, batch_bytes
        self.prefetch_workers, self._closed = prefetch_workers, closed
        self._gpu_cache: OrderedDict[str, tuple[int, Any, int]] = OrderedDict()
        self._cached_gpu_bytes = self._prefetched_bytes = self._loads = 0
        self._cache_hits = self._cache_misses = self._cache_evictions = 0
        self._prefetch_batches = self._prefetch_hits = self._packed_bytes = 0
        self._prefetch_lock, self._bind_lock = threading.Lock(), threading.Lock()
        self._prefetched: OrderedDict[str, tuple[int, Future]] = OrderedDict()
        self._deferred_keys: tuple[str, ...] | None = None
        self._executor = (
            ThreadPoolExecutor(prefetch_workers, thread_name_prefix="tmol-energy-store")
            if prefetch_workers > 0 and not closed
            else None
        )
        self._packed_batches: OrderedDict = OrderedDict()
        self._pid = os.getpid()

    def _trim_batches(self):
        avail = self.max_cached_gpu_bytes - self._cached_gpu_bytes
        while self._packed_bytes > avail or len(self._packed_batches) > 256:
            self._packed_bytes -= self._packed_batches.popitem(last=False)[1][0]

    def _pack_batch(self, build: Callable, plans: Sequence[Any]) -> Any:
        key = build, tuple(map(ref, plans))
        with self._bind_lock:
            self._require_open()
            if (item := self._packed_batches.get(key)) is not None:
                self._packed_batches.move_to_end(key)
                return item[1]
            rots = [p._rot_np for p in plans]
            packed = build(pack_rotamer_layouts(rots), self.device)
            size = _layout_bytes(packed)
            if 0 < size <= self.max_cached_gpu_bytes - self._cached_gpu_bytes:
                self._packed_batches[key] = size, packed
                self._packed_bytes += size
                self._trim_batches()
            return packed

    @staticmethod
    def _resolve_score_dtype(dtype: Any) -> Any:
        raise NotImplementedError

    def _init_backend_streams(self) -> None:
        pass

    def _is_gpu_device(self) -> bool:
        raise NotImplementedError

    def _bound_version(self, bound: Any) -> int:
        return int(getattr(bound.source_heavy_to_packed, "_version", 0))

    def _prepare_parameters(self, parameters, score_dtype):
        pass

    def _load_sync(self, key):
        row = self.rows[key]
        return self._plan_cls._load_plan(
            self._record_dir(key, row),
            row["record"],
            self.runtime_id,
            max_bytes=self.max_batch_bytes,
            device=self.device,
        )

    def _load_plan_worker(self, key):
        return self._load_sync(key), None

    def _wait_worker_event(self, ev: Any) -> None:
        pass

    @classmethod
    def _collect_shards(cls, root: Path) -> list[Path]:
        paths: dict[Path, Path] = {}
        for sfx in cls._parameter_suffixes:
            if (base := root / f"parameters{sfx}").is_file():
                paths.setdefault(base.with_suffix(""), base)
            for s in (root / "parameter_shards").glob(f"parameters*{sfx}"):
                paths.setdefault(s.with_suffix(""), s)
        if not paths:
            raise FileNotFoundError(f"No parameter shards found under {root}")
        return sorted(paths.values())

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, key: object) -> bool:
        self._require_open()
        return key in self.rows

    def to(self, device: Device) -> Self:
        return type(self)(  # type: ignore[call-arg]
            self.root,
            max_cached_gpu_bytes=self.max_cached_gpu_bytes,
            max_batch_bytes=self.max_batch_bytes,
            max_parameter_bytes=self.max_parameter_bytes,
            prefetch_workers=self.prefetch_workers,
            cuda_streams=self.cuda_streams,
            runtime_id=self.runtime_id,
            dtype=self.score_dtype,
            device=device,
        )

    @classmethod
    def writer(cls, root: str | Path, **kwargs: Any) -> BaseEnergyTensorStoreWriter:
        """Open a writer for incremental preparation. Call ``seal`` after all writers finish."""
        return BaseEnergyTensorStoreWriter(cls, Path(root), **kwargs)

    @classmethod
    def seal(
        cls,
        root: str | Path,
        *,
        sqlite_threshold: int = DEFAULT_SQLITE_THRESHOLD,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Seal prepared records for training, reusing an unchanged index."""
        return cls._seal(root, sqlite_threshold, runtime_id, manifest_extra)

    @classmethod
    def _seal(
        cls, root, thresh=DEFAULT_SQLITE_THRESHOLD, rid=None, extra=None, known=None
    ):
        sroot = Path(root).resolve()
        records_dir, rows_dir = sroot / "records", sroot / "rows"
        rid = tensor_runtime_id() if rid is None else str(rid)
        ext = {**_workspace_fields(sroot, rid), **_json_obj(extra, manifest=True)}
        shards = cls._collect_shards(sroot)
        sole, merged = (shards[0] if len(shards) == 1 else None), None
        if known is not None and sole is not None:
            kp, kv, kparams = known
            if (
                sole.resolve() == kp.resolve()
                and is_zstd_tensor_record(kp)
                and kparams.runtime_id == rid
                and not kparams._derived
                and _shard_ver(kp) == kv
            ):
                merged, sole = kparams, kp
        if merged is None:
            merged = cls._param_cls(rid)
            for p in shards:
                _merge_shard(merged, p)
            if sole is not None and not is_zstd_tensor_record(sole):
                sole = None
        nbytes = merged.nbytes
        reused = reusable_sealed_manifest(sroot, rid, nbytes, thresh, ext)
        if reused is not None:
            return reused
        by_digest = {
            p.stem: p
            for pat in ("*.json", "*/*.json")
            for p in rows_dir.glob(pat)
            if _is_row_file(p.name)
        }
        if not by_digest:
            raise FileNotFoundError(f"No prepared row files found under {rows_dir}")
        ppath, tmp_p = sroot / "parameters.bin", sroot / "parameters.bin.tmp"
        if sole is not None and sole.resolve() == ppath.resolve():
            _invalidate_seal(sroot)
            saved = None
        else:
            if sole is None:
                saved = merged.save(tmp_p)
            else:
                buf, h = memoryview(bytearray(1 << 20)), hashlib.sha256()
                with buf, sole.open("rb", buffering=0) as fin, tmp_p.open("wb") as fout:
                    while n := fin.readinto(buf):
                        fout.write(buf[:n])
                        h.update(buf[:n])
                    saved = {"bytes": fout.tell(), "sha256": h.hexdigest()}
            _publish(sroot, tmp_p, ppath)
        check_sha = len(by_digest) <= thresh

        def iter_rows():
            seen: set[str] = set()
            for d in sorted(by_digest):
                row = _flat_row(json.loads(by_digest[d].read_text()))
                if (ukey := str(row.get("key", d))) in seen:
                    raise ValueError(f"Duplicate structure key {ukey!r} while sealing")
                seen.add(ukey)
                verify_store_record(records_dir, row, d, check_sha=check_sha)
                yield ukey, row

        manifest = {
            **ext,
            "schema": TENSOR_STORE_SCHEMA,
            "runtime_id": rid,
            "parameters": {**_file_spec(ppath, saved), "nbytes": nbytes},
        }
        if check_sha:
            manifest["rows"] = dict(iter_rows())
        else:
            manifest["rows_sqlite"] = write_sqlite_index(sroot, iter_rows())
        atomic_json(sroot / "manifest.json", manifest)
        (sroot / ".unsealed").unlink(missing_ok=True)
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
        device: Any = None,
    ) -> Path:
        """Prepare and seal files, using relative paths without extensions as directory keys."""
        kw = dict(
            device=device, optimize_hydrogens=optimize_hydrogens, overwrite=overwrite
        )
        items = discover_structure_files(files)
        return cls._prep_shard(
            root, items, kw, shard_index, shard_count, runtime_id, seal, True
        )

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
        """Prepare and seal uniquely keyed, unpadded singleton poses."""
        raw = pose_stacks.items() if isinstance(pose_stacks, Mapping) else pose_stacks
        items = [(str(k), pose) for k, pose in raw]
        _check_keys(items, "pose_stacks must be non-empty")
        kw = dict(optimize_hydrogens=optimize_hydrogens, overwrite=overwrite)
        return cls._prep_shard(
            root, items, kw, shard_index, shard_count, runtime_id, seal, False
        )

    @classmethod
    def _prep_shard(cls, root, items, kw, si, sc, rid, seal, files):
        if seal and sc != 1:
            raise ValueError(
                "Pass seal=False when shard_count > 1, then call seal(root) once"
            )
        with cls.writer(root, shard_index=si, shard_count=sc, runtime_id=rid) as w:
            add = w.add_file if files else w.add_pose
            for k, item in islice(items, si, None, sc):
                add(k, item, **kw)
        if seal:
            ver = w._saved_version
            known = None if ver is None else (w._shard_param_path, ver, w.parameters)
            cls._seal(w.root, rid=rid, known=known)
        return w.root

    def _reset_after_fork(self, *, closing=False) -> None:
        if self._pid != os.getpid():
            self._init_cache(
                self.max_cached_gpu_bytes,
                self.max_batch_bytes,
                self.prefetch_workers,
                closed=closing or self._closed,
            )

    def _require_open(self) -> None:
        self._reset_after_fork()
        if self._closed:
            raise RuntimeError("EnergyTensorStore is closed")

    def metadata(self, key: str) -> dict[str, Any]:
        """Return a copy, including nested fields and the record descriptor."""
        self._require_open()
        row, memo = _flat_row(self.rows[key]), {}
        for k, v in row.items():
            if type(v) not in _JSON_SCALARS:
                row[k] = deepcopy(v, memo)
        return row

    def stats(self) -> dict[str, int]:
        self._reset_after_fork()
        with self._bind_lock:
            pbytes = self.parameters.nbytes if self._is_gpu_device() else 0
            return {
                "cached_entries": len(self._gpu_cache),
                "cached_gpu_bytes": self._cached_gpu_bytes + self._packed_bytes,
                "parameter_gpu_bytes": pbytes,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "cache_evictions": self._cache_evictions,
                "loads": self._loads,
                "prefetch_batches": self._prefetch_batches,
                "prefetch_hits": self._prefetch_hits,
            }

    def clear_cache(self) -> None:
        self._reset_after_fork()
        with self._bind_lock:
            self._packed_batches.clear()
            self._gpu_cache.clear()
            self._packed_bytes = self._cached_gpu_bytes = 0
        self._deferred_keys = None
        with self._prefetch_lock:
            pending, self._prefetched = self._prefetched, OrderedDict()
            self._prefetched_bytes = 0
        for _, fut in pending.values():
            fut.cancel()

    def close(self) -> None:
        """Stop prefetching and release cached plans. Acquired plans remain usable."""
        self._reset_after_fork(closing=True)
        with self._prefetch_lock:
            self._closed = True
            ex, self._executor = self._executor, None
        self.clear_cache()
        if ex is not None:
            ex.shutdown(wait=True, cancel_futures=True)
        if isinstance(self.rows, SqliteRowMap):
            self.rows.close()

    def _record_dir(self, key: str, row: Mapping[str, Any]) -> Path:
        dig = str(row.get("digest") or storage_digest(key))
        return sharded_file(self.records_root, dig, str(row["record"]["file"])).parent

    def _bind_plan(self, key: str, plan: Any) -> Any:
        row = self.rows[key]
        with _append_tables(self.parameters._derived):
            bound = plan.bind(self.parameters, dtype=self.score_dtype)
            bound._score_terms = tuple(
                t["name"] for t in plan._state["scoring"]["terms"]
            )
            if "n_heavy" in row and bound.n_heavy != int(row["n_heavy"]):
                raise ValueError(f"Tensor record heavy-atom count mismatch for {key!r}")
            if self.parameters.nbytes > self.max_parameter_bytes:
                raise ValueError(
                    "Shared parameters including derived tables exceed max_parameter_bytes"
                )
        self._loads += 1
        return bound

    def _cache_lookup(self, key: str) -> Any:
        if (item := self._gpu_cache.get(key)) is None:
            return None
        ebytes, bound, ver = item
        if self._bound_version(bound) != ver:
            self._cached_gpu_bytes -= ebytes
            del self._gpu_cache[key]
            return None
        self._gpu_cache.move_to_end(key)
        self._cache_hits += 1
        return bound

    def _cache_insert(self, key: str, bound: Any, protected: Collection[str]) -> None:
        if self.max_cached_gpu_bytes <= 0:
            return
        if (prev := self._gpu_cache.pop(key, None)) is not None:
            self._cached_gpu_bytes -= prev[0]
        declared = int(self.rows[key].get("record", {}).get("decoded_bytes", 0))
        fn = getattr(bound, "_owned_gpu_bytes", None)
        ebytes = max(int(fn()), declared) if callable(fn) else declared
        if ebytes > self.max_cached_gpu_bytes:
            return
        avail = self.max_cached_gpu_bytes - ebytes
        while self._cached_gpu_bytes > avail:
            victim = next((k for k in self._gpu_cache if k not in protected), None)
            if victim is None:
                return
            self._cached_gpu_bytes -= self._gpu_cache.pop(victim)[0]
            self._cache_evictions += 1
        self._gpu_cache[key] = (ebytes, bound, self._bound_version(bound))
        self._cached_gpu_bytes += ebytes
        self._trim_batches()

    def _batch_sizes(self, keys: Sequence[str]) -> dict[str, int]:
        sizes, total = {}, 0
        for key in map(str, keys):
            if key in sizes:
                continue
            try:
                row = self.rows[key]
            except KeyError:
                raise KeyError(
                    f"Structure key {key!r} not found in EnergyTensorStore"
                ) from None
            size = int(row["record"]["decoded_bytes"])
            total += size
            if size < 0 or total > self.max_batch_bytes:
                raise ValueError(
                    "Batch exceeds EnergyTensorStore max_batch_bytes budget"
                )
            sizes[key] = size
        return sizes

    def _pop_pf(self, key):
        size, fut = self._prefetched.pop(key)
        self._prefetched_bytes -= size
        return fut

    def prefetch(self, keys: Sequence[str]) -> None:
        """Stage missing plans asynchronously. Call before the model forward pass."""
        self._require_open()
        if self._executor is None or isinstance(keys, str):
            return
        if not isinstance(keys, Sequence):
            keys = tuple(keys)
        if self._prefetched or self._gpu_cache:
            with self._prefetch_lock:
                if all(k in self._prefetched or k in self._gpu_cache for k in keys):
                    for k in keys:
                        if k in self._prefetched:
                            self._prefetched.move_to_end(k)
                    return
        try:
            sizes = self._batch_sizes(keys)
        except (KeyError, ValueError):
            return
        needed = {k: n for k, n in sizes.items() if k not in self._gpu_cache}
        if not needed:
            return
        evicted: list[Future] = []
        with self._prefetch_lock:
            if self._executor is None:
                return
            add_b = sum(n for k, n in needed.items() if k not in self._prefetched)
            avail = self.max_batch_bytes - add_b
            for k in tuple(self._prefetched) if self._prefetched_bytes > avail else ():
                if self._prefetched_bytes <= avail:
                    break
                if k not in needed:
                    evicted.append(self._pop_pf(k))
            before = len(self._prefetched)
            for k, sz in needed.items():
                if k in self._prefetched:
                    self._prefetched.move_to_end(k)
                else:
                    fut = self._executor.submit(self._load_plan_worker, k)
                    self._prefetched[k] = (sz, fut)
                    self._prefetched_bytes += sz
            self._prefetch_batches += int(len(self._prefetched) > before)
        for fut in evicted:
            fut.cancel()

    def prefetch_loader(
        self,
        loader: Iterable[Any],
        batch_keys: Callable[[Any], Sequence[str]] | str | None = None,
    ) -> Iterator[Any]:
        """Yield batches unchanged while prefetching plans for the following batch."""
        it = iter(loader)
        try:
            cur = next(it)
        except StopIteration:
            return
        self.prefetch(extract_loader_keys(cur, batch_keys))
        for upcoming in it:
            up_keys = extract_loader_keys(upcoming, batch_keys)
            self._deferred_keys = up_keys
            try:
                yield cur
            finally:
                if pending := self._deferred_keys is up_keys:
                    self._deferred_keys = None
            if pending:
                self.prefetch(up_keys)
            cur = upcoming
        self._deferred_keys = None
        yield cur

    def _acquire_batch(self, keys: Sequence[str]) -> dict[str, Any]:
        self._require_open()
        if not (sizes := self._batch_sizes(keys)):
            return {}
        with self._bind_lock:
            staged = {k: self._cache_lookup(k) for k in sizes}
            missing = [k for k, p in staged.items() if p is None]
            self._cache_misses += len(missing)
        futs = {}
        if missing:
            with self._prefetch_lock:
                futs = {k: self._pop_pf(k) for k in missing if k in self._prefetched}
                self._prefetch_hits += len(futs)
                if self._executor is not None and len(missing) - len(futs) > 1:
                    for k in missing:
                        if k not in futs:
                            futs[k] = self._executor.submit(self._load_plan_worker, k)
        for k in missing:
            if (fut := futs.pop(k, None)) is not None:
                plan, ev = fut.result()
                if ev is not None:
                    self._wait_worker_event(ev)
            else:
                plan = self._load_sync(k)
            with self._bind_lock:
                self._require_open()
                staged[k] = bound = self._bind_plan(k, plan)
                self._cache_insert(k, bound, sizes)
        if (deferred := self._deferred_keys) is not None:
            self._deferred_keys = None
            self.prefetch(deferred)
        return staged

    def acquire_batch(self, keys: Sequence[str]) -> dict[str, Any]:
        """Return one plan per distinct key in order, isolating editable weights."""
        if isinstance(keys, str):
            raise TypeError("Pass a sequence of keys to acquire_batch")
        return {k: p.fork() for k, p in self._acquire_batch(keys).items()}

    def __getitem__(self, key: str) -> Any:
        key = str(key)
        return self.acquire_batch((key,))[key]

    def score(
        self,
        key: str,
        heavy_coords: Array,
        seed: int = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> Array:
        """Score one key using its heavy coordinates or a matching pose."""
        key = str(key)
        return self._acquire_batch((key,))[key].score(
            heavy_coords, seed=seed, sum_terms=sum_terms, apply_weights=apply_weights
        )

    def _normalize_methyl(self, keys, unique, heavies, plans):
        from tmol_core.io.methyl_branches import _branch_rows, _packed_indices, _relabel
        from tmol_core.runtime import backend_for_array

        be = backend_for_array(heavies[0])
        if not (norm := {k: tuple(p) for k in unique if (p := plans.get(k))}):
            return heavies
        cached = {k: unique[k]._methyl for k in norm}
        if missing := [k for k, v in cached.items() if v is None or v[0] != norm[k]]:
            maps = [unique[k].source_heavy_to_packed for k in missing]
            flat, start = be.to_numpy(be.concatenate(maps)), 0
            for k, mp in zip(missing, maps, strict=True):
                plan = norm[k]
                pi = _packed_indices(flat[start : start + len(mp)])
                rows = _branch_rows(pi, plan)
                idx = np.array(
                    [r + [p.desired_sign] for r, p in zip(rows, plan, strict=True)],
                    dtype=np.int64,
                ).reshape(-1, 5)
                cached[k] = unique[k]._methyl = (plan, idx)
                start += len(mp)
        counts = list(map(len, heavies))
        rows = [cached[k][1] for k in keys if k in cached]
        if len(keys) == 1:
            table = rows[0]
        else:
            table = np.concatenate(rows)
            mask = [k in cached for k in keys]
            offs = np.cumsum([0, *counts[:-1]], dtype=np.int64)[mask]
            table[:, :4] += np.repeat(offs, list(map(len, rows)))[:, None]
        idx = be.from_numpy(table, device=self.device, dtype=be.idx_dtype)
        coords = be.concatenate(heavies)
        order = be.arange(len(coords), device=self.device, dtype=be.idx_dtype)
        res, _ = _relabel(coords, idx[:, :4], idx[:, 4], order)
        parts = self._split_heavy(res, counts)
        return [be.cast(x, h.dtype) for x, h in zip(parts, heavies, strict=True)]

    def score_batch(
        self,
        keys: Sequence[str],
        heavy_coords: Sequence[Array] | Array,
        seed: int | Sequence[int] = 0,
        *,
        methyl_branches: Mapping[str, Sequence[MethylBranch]] | None = None,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> Array:
        """Score in key order, optionally normalizing VAL/LEU labels."""
        if isinstance(keys, str):
            raise TypeError(
                "Pass a key sequence to score_batch, or use store.score(key, coords)"
            )
        if not (kl := [str(k) for k in keys]):
            raise ValueError("keys must be non-empty")
        is_pad = hasattr(heavy_coords, "ndim")
        if is_pad and (
            heavy_coords.ndim != 3 or heavy_coords.shape[::2] != (len(kl), 3)
        ):
            raise ValueError(
                "Padded heavy_coords must have shape [batch, max_n_heavy, 3]"
            )
        if not is_pad and len(heavy_coords) != len(kl):
            raise ValueError("heavy_coords length must match keys length")
        if isinstance(seed, np.ndarray):
            seed = seed.tolist()
        if isinstance(seed, Sequence) and not isinstance(seed, (str, bytes, bytearray)):
            if len(seed) != len(kl):
                raise ValueError("Per-pose seed sequence must match keys length")
            seeds = [validate_seed(s) for s in seed]
        else:
            seeds = [validate_seed(seed)] * len(kl)
        staged = self._acquire_batch(kl)
        bounds = [staged[k] for k in kl]
        t0 = bounds[0]._score_terms
        if not sum_terms and any(b._score_terms != t0 for b in staged.values()):
            raise ValueError(
                "sum_terms=False requires matching score channels across keys. "
                "Use store.score(key, coords, sum_terms=False) for separate reports."
            )
        heavies = [
            b.heavy_coords(c[: b.n_heavy] if is_pad else c)
            for b, c in zip(bounds, heavy_coords, strict=True)
        ]
        if methyl_branches:
            heavies = self._normalize_methyl(kl, staged, heavies, methyl_branches)
        return self._evaluate_batch(
            kl, bounds, heavies, seeds, sum_terms=sum_terms, apply_weights=apply_weights
        )

    __call__ = score_batch
