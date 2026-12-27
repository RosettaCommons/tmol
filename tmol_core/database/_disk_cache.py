"""Atomic versioned binary disk cache for default parameter databases."""

from __future__ import annotations

from contextlib import suppress
import hashlib
import os
import pickle
import sys
import tempfile
from collections.abc import Callable
from typing import TypeVar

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
        key = _snapshot_key(namespace, directories, extra_versions=extra_versions)
        cache_dir = _cache_root()
        cache_path = os.path.join(cache_dir, f"{namespace}-{key}.pkl")
    except OSError:
        return builder()

    header = _MAGIC + key.encode("ascii")
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "rb") as infile:
                if infile.read(len(header)) == header:
                    return pickle.load(infile)
        except Exception:
            pass  # Corrupt or incompatible snapshot.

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
    except Exception:
        pass
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                os.unlink(tmp_path)

    return value
