"""Atomic versioned binary disk cache for default parameter databases."""

from __future__ import annotations

from contextlib import suppress
import hashlib
import os
import pickle
import sys
import tempfile
from collections.abc import Callable
from typing import Any, TypeVar

import numpy

T = TypeVar("T")

_CACHE_FORMAT_VERSION = "v2"
_MAGIC = b"TMOLDB01"


def _cache_disabled() -> bool:
    return os.environ.get("TMOL_DISABLE_PARAM_CACHE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }


def _cache_root() -> str:
    override = os.environ.get("TMOL_CACHE_DIR", "").strip()
    if override:
        return os.path.join(override, "param_db")
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = xdg if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "tmol", "param_db")


def _directory_content_digest(directories: tuple[str, ...]) -> str:
    """Compute a deterministic SHA-256 digest over all files in ``directories``."""
    digest = hashlib.sha256()
    for root in directories:
        entries: list[tuple[str, str]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for filename in sorted(filenames):
                full_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(full_path, root).replace(os.sep, "/")
                entries.append((rel_path, full_path))
        digest.update(b"dir:")
        digest.update(len(entries).to_bytes(8, "big"))
        for rel_path, full_path in entries:
            rel_bytes = rel_path.encode("utf-8")
            digest.update(len(rel_bytes).to_bytes(8, "big"))
            digest.update(rel_bytes)
            with open(full_path, "rb") as infile:
                size = os.fstat(infile.fileno()).st_size
                digest.update(size.to_bytes(8, "big"))
                chunk_size = min(size + 1, 8 * 1024 * 1024)
                while chunk := infile.read(chunk_size):
                    digest.update(chunk)
                    del chunk  # Release the buffer before reading the next block.
                if infile.tell() != size:
                    raise OSError(f"Size changed while hashing {full_path}")
    return digest.hexdigest()


def _snapshot_key(
    namespace: str,
    directories: tuple[str, ...],
    extra_versions: tuple[str, ...] = (),
) -> str:
    digest = hashlib.sha256()
    parts = (
        _CACHE_FORMAT_VERSION,
        namespace,
        f"py{sys.version_info.major}.{sys.version_info.minor}",
        f"np{numpy.__version__}",
        *extra_versions,
        _directory_content_digest(directories),
    )
    for part in parts:
        raw = part.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


_RACY_CLEAN_NS = 10_000_000


def _directory_stat_key(
    namespace: str,
    directories: tuple[str, ...],
    extra_versions: tuple[str, ...] = (),
) -> tuple[str, int]:
    """Compute a fast stat-metadata digest and max file timestamp for ``directories``."""
    digest = hashlib.sha256()
    for part in (
        _CACHE_FORMAT_VERSION,
        namespace,
        f"py{sys.version_info.major}.{sys.version_info.minor}",
        f"np{numpy.__version__}",
        *extra_versions,
    ):
        raw = part.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    max_ts_ns = 0
    for root in directories:
        entries: list[tuple[str, os.stat_result]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for filename in sorted(filenames):
                full_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(full_path, root).replace(os.sep, "/")
                entries.append((rel_path, os.stat(full_path)))
        digest.update(b"dir:")
        digest.update(len(entries).to_bytes(8, "big"))
        for rel_path, st in entries:
            rel_bytes = rel_path.encode("utf-8")
            digest.update(len(rel_bytes).to_bytes(8, "big"))
            digest.update(rel_bytes)
            ts_ns = max(st.st_mtime_ns, st.st_ctime_ns)
            if ts_ns > max_ts_ns:
                max_ts_ns = ts_ns
            digest.update(
                f"{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}:{st.st_ino}:{st.st_dev}".encode(
                    "ascii"
                )
            )
    return digest.hexdigest(), max_ts_ns


def _write_atomic(
    cache_dir: str, prefix: str, target_path: str, payload: bytes
) -> None:
    tmp_path: str | None = None
    try:
        os.makedirs(cache_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=cache_dir,
            prefix=prefix,
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(payload)
        os.replace(tmp_path, target_path)
        tmp_path = None
    except Exception:
        pass
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                os.unlink(tmp_path)


def _try_load_snapshot(cache_path: str, header: bytes) -> tuple[bool, Any]:
    if not os.path.isfile(cache_path):
        return False, None
    try:
        with open(cache_path, "rb") as infile:
            if infile.read(len(header)) == header:
                return True, pickle.load(infile)
    except Exception:
        pass  # Corrupt or incompatible snapshot.
    return False, None


def load_or_build_snapshot(
    namespace: str,
    directories: tuple[str, ...],
    builder: Callable[[], T],
    *,
    extra_versions: tuple[str, ...] = (),
) -> T:
    """Return a validated disk snapshot for ``directories`` or build and save one."""
    if _cache_disabled():
        return builder()

    try:
        cache_dir = _cache_root()
        stat_key, max_ts_ns = _directory_stat_key(
            namespace, directories, extra_versions=extra_versions
        )
    except OSError:
        return builder()

    idx_path = os.path.join(cache_dir, f".{namespace}-{stat_key}.idx")
    # Fast stat-manifest hit when all source files strictly predate the index
    # beyond the filesystem timestamp granularity (Git racy-clean guard).
    try:
        idx_st = os.stat(idx_path)
        if max_ts_ns < idx_st.st_mtime_ns - _RACY_CLEAN_NS:
            with open(idx_path, "rb") as idx_file:
                idx_header = idx_file.read(len(_MAGIC) + 64)
            if len(idx_header) == len(_MAGIC) + 64 and idx_header.startswith(_MAGIC):
                fast_key = idx_header[len(_MAGIC) :].decode("ascii")
                fast_path = os.path.join(cache_dir, f"{namespace}-{fast_key}.pkl")
                loaded, value = _try_load_snapshot(fast_path, idx_header)
                if loaded:
                    return value
    except (OSError, UnicodeDecodeError):
        pass

    try:
        key = _snapshot_key(namespace, directories, extra_versions=extra_versions)
        cache_path = os.path.join(cache_dir, f"{namespace}-{key}.pkl")
    except OSError:
        return builder()

    header = _MAGIC + key.encode("ascii")
    loaded, value = _try_load_snapshot(cache_path, header)
    if loaded:
        _write_atomic(cache_dir, f".{namespace}-{stat_key[:12]}-", idx_path, header)
        return value

    value = builder()

    tmp_path: str | None = None
    try:
        os.makedirs(cache_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=cache_dir,
            prefix=f".{namespace}-{key[:12]}-",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(header)
            pickle.dump(value, tmp_file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
        tmp_path = None
        _write_atomic(cache_dir, f".{namespace}-{stat_key[:12]}-", idx_path, header)
    except Exception:
        pass
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                os.unlink(tmp_path)

    return value
