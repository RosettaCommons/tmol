"""Optional, data-only cache for seeded ligand preparations."""

import hashlib
import json
import math
import os
import platform
import sys
from contextlib import suppress
from dataclasses import fields, is_dataclass
from functools import cache
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile

import atomworks
import attr
import biotite
import cattrs
import networkx
import numpy
import rdkit
import scipy

from tmol_core.data import chemical_directory
from tmol_core.database._disk_cache import _cache_root
from tmol_core.ligand._registry import LigandPreparation

try:
    _VERSION = metadata.version("tmol-core")
except metadata.PackageNotFoundError:
    _VERSION = None


_SCHEMA = 2
_VALIDATION_ERROR = getattr(cattrs, "BaseValidationError", Exception)


@cache
def _source_fingerprint() -> str:
    """Hash the loaded checkout once per process, including editable installs."""
    core = Path(__file__).resolve().parents[1]
    chemical = chemical_directory().resolve()
    digest = hashlib.sha256()
    for root, pattern in ((core, "*.py"), (chemical, "*")):
        digest.update(pattern.encode() + b"\0")
        for source in sorted(root.rglob(pattern)):
            if source.is_file():
                digest.update(os.fsencode(source.relative_to(root)) + b"\0")
                digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def _cache_path(key: tuple) -> Path | None:
    disabled = os.getenv("TMOL_DISABLE_LIGAND_CACHE", "").strip().lower()
    if _VERSION is None or disabled in {"1", "true", "yes", "y", "on"}:
        return None
    try:
        fingerprint = _source_fingerprint()
    except OSError:
        return None
    identity = (
        _SCHEMA,
        _VERSION,
        fingerprint,
        sys.version_info[:2],
        sys.platform,
        platform.machine(),
        atomworks.__version__,
        networkx.__version__,
        numpy.__version__,
        scipy.__version__,
        biotite.__version__,
        rdkit.__version__,
        key,
    )
    digest = hashlib.sha256(repr(identity).encode()).hexdigest()
    return Path(_cache_root()).with_name("ligand") / digest


def _checksum(path: Path, payload: bytes) -> bytes:
    return hashlib.sha256(path.name.encode() + payload).hexdigest().encode()


def _reject_constant(value: str) -> None:
    raise ValueError(value)


def _parse_finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(value)
    return result


def _finite(value: object) -> bool:
    if isinstance(value, (numpy.ndarray, numpy.generic)):
        if value.dtype.hasobject:
            return all(map(_finite, value.flat))
        return value.dtype.kind in "SU" or bool(numpy.isfinite(value).all())
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (tuple, list)):
        return all(map(_finite, value))
    if isinstance(value, dict):
        return all(map(_finite, value)) and all(map(_finite, value.values()))
    if is_dataclass(value):
        return all(_finite(getattr(value, field.name)) for field in fields(value))
    if attr.has(type(value)):
        return all(map(_finite, attr.astuple(value, recurse=False)))
    return True


def _load(path: Path | None) -> LigandPreparation | None:
    if path is None:
        return None
    with suppress(OSError, ValueError, TypeError, _VALIDATION_ERROR):
        digest, payload = path.read_bytes().split(b"\n", 1)
        if _checksum(path, payload) == digest:
            data = json.loads(
                payload,
                parse_constant=_reject_constant,
                parse_float=_parse_finite_float,
            )
            prep = cattrs.structure(data, LigandPreparation)
            if _finite(prep):
                return prep
    return None


def _record_fields(record: object) -> dict[str, object]:
    # Let JSON traverse nested attrs records without generating cattrs
    # conversion functions on the first miss in each process.
    return attr.asdict(record, recurse=False)


def _store(path: Path | None, prep: LigandPreparation) -> None:
    if path is None or prep.adds_patches:
        return
    with suppress(OSError, ValueError, TypeError):
        payload = json.dumps(
            {field.name: getattr(prep, field.name) for field in fields(prep)},
            default=_record_fields,
            allow_nan=False,
        ).encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(dir=path.parent, prefix=".tmp", delete=False)
        tmp_name = tmp.name
        try:
            with tmp:
                tmp.write(_checksum(path, payload) + b"\n" + payload)
            os.replace(tmp_name, path)
            tmp_name = None
        finally:
            if tmp_name is not None:
                Path(tmp_name).unlink(missing_ok=True)
