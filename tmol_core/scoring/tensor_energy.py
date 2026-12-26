"""Reusable coordinate modules, scoring plans and their binary records."""

from __future__ import annotations

from collections import ChainMap
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from functools import cache
import hashlib
import json
import math
from pathlib import Path
import threading
from typing import Any, Self, TYPE_CHECKING

import numpy as np
import zstandard

from tmol_core.runtime import Array, Device, DType
from tmol_core.scoring.score_record import TENSOR_SCORE_SCHEMA

if TYPE_CHECKING:
    from tmol_core.pose.pose_stack import PoseStack

TENSOR_MODULE_SCHEMA = "tmol.tensor-module.v1"
TENSOR_PLAN_SCHEMA = "tmol.energy-tensors.v1"
ALIGNMENT = 64
HEADER_LIMIT = 16 * 2**20
_TABLE_CHUNK = 256 * 1024
NP_DTYPES: dict[str, np.dtype[Any]] = {
    "bool": np.dtype(np.bool_),
    "uint8": np.dtype(np.uint8),
    "int8": np.dtype(np.int8),
    "int16": np.dtype(np.int16),
    "int32": np.dtype(np.int32),
    "int64": np.dtype(np.int64),
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
}
_DTYPE_TO_NAME = {dt: name for name, dt in NP_DTYPES.items()}


def aligned_offset(size: int) -> int:
    return (size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def _record_array_norm(arr: np.ndarray) -> tuple[np.ndarray, str]:
    """Normalize once for both the content key and the on-disk payload."""
    # ascontiguousarray would give a scalar and a length-one vector the same key.
    c = np.asarray(arr, order="C")
    if c.dtype.byteorder not in ("=", "<", "|"):
        c = c.astype(c.dtype.newbyteorder("<"), copy=False)
    kind = _DTYPE_TO_NAME.get(c.dtype.newbyteorder("="))
    if kind is None:
        raise ValueError(f"Unsupported tensor record dtype: {arr.dtype}")
    return c, kind


def _record_array(arr: np.ndarray) -> tuple[np.ndarray, str, str]:
    """Normalize once for both the content key and the on-disk payload."""
    c, kind = _record_array_norm(arr)
    h = hashlib.sha256(f"torch.{kind}:{c.shape}:".encode())
    if c.nbytes:
        h.update(memoryview(c).cast("B"))
    return c, kind, h.hexdigest()


def array_sha256_key(arr: np.ndarray) -> str:
    return _record_array(arr)[2]


def _same_table(a: np.ndarray, b: np.ndarray) -> bool:
    """Compare exact bytes, including NaN payloads and signed zeros."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    # Bound the comparison buffer for multi-megabyte rotamer tables.
    left, right = a.ravel().view(np.uint8), b.ravel().view(np.uint8)
    n = left.size
    words = n // 8
    if words:
        wchunk = _TABLE_CHUNK // 8
        lw = left[: words * 8].view(np.uint64)
        rw = right[: words * 8].view(np.uint64)
        if not all(
            np.array_equal(lw[i : i + wchunk], rw[i : i + wchunk])
            for i in range(0, words, wchunk)
        ):
            return False
    tail = words * 8
    return tail == n or np.array_equal(left[tail:], right[tail:])


_DEFAULT_SCORER_LOCK = threading.Lock()


@cache
def tensor_runtime_id() -> str:
    """Backend-independent SHA-256 of shared chemistry, scoring, and database tables."""
    from importlib.util import find_spec

    from tmol_core.data import chemical_directory

    core_root = Path(__file__).resolve().parents[1]
    repo_root = core_root.parent
    h = hashlib.sha256(b"tmol.tensor-runtime.shared.v2\0")
    for sub in ("chemical", "scoring", "pack", "database"):
        folder = core_root / sub
        if folder.is_dir():
            for p in sorted(folder.rglob("*.py")):
                if p.name != "tensor_store.py":
                    rel = p.relative_to(core_root).as_posix().encode()
                    h.update(rel + b"\0" + p.read_bytes() + b"\0")
    for io_name in (
        "missing_atoms.py",
        "methyl_branches.py",
        "metal_detection.py",
        "metal_geometry.py",
        "context.py",
        "tensor_plan.py",
    ):
        p = core_root / "io" / io_name
        if p.is_file():
            rel = p.relative_to(core_root).as_posix().encode()
            h.update(rel + b"\0" + p.read_bytes() + b"\0")
    # The wheel ships these tables under tmol_core/default/chemical.
    # Hash the same logical paths when running directly from a checkout.
    for p in sorted(chemical_directory().glob("*.yaml")):
        rel = f"default/chemical/{p.name}".encode()
        h.update(rel + b"\0" + p.read_bytes() + b"\0")
    db_candidates = [
        repo_root / "tmol" / "database" / "default",
        repo_root / "tmol_jax" / "database" / "default",
    ]
    for pkg_name in ("tmol", "tmol_jax"):
        spec = find_spec(pkg_name)
        if spec is not None and spec.origin is not None:
            db_candidates.append(
                Path(spec.origin).resolve().parent / "database" / "default"
            )
    for db_candidate in db_candidates:
        if (db_candidate / "scoring" / "cartbonded.yaml").is_file():
            for p in sorted(x for x in db_candidate.rglob("*.yaml") if x.is_file()):
                rel_p = p.relative_to(db_candidate)
                if rel_p.parts[0] != "chemical" and p.name not in (
                    "rama.yaml",
                    "omega_bbdep.yaml",
                ):
                    h.update(
                        b"db/" + rel_p.as_posix().encode() + b"\0" + p.read_bytes()
                    )
            break
    return h.hexdigest()


def encode_tensor_record(
    state: Any,
    *,
    to_numpy: Callable[[Any], np.ndarray | None] | None = None,
    known_keys: Mapping[int, str] | None = None,
) -> bytes:
    indices: dict[str, int] = {}
    index = []
    payload = []
    size = 0

    def encode(val: Any) -> Any:
        nonlocal size
        arr = val if isinstance(val, np.ndarray) else None
        if arr is None and to_numpy is not None:
            arr = to_numpy(val)
        if arr is not None:
            if (
                known_keys is not None
                and (prekey := known_keys.get(id(val))) is not None
            ):
                data, kind = _record_array_norm(arr)
                key = prekey
            else:
                data, kind, key = _record_array(arr)
            if key not in indices:
                indices[key] = len(index)
                index.append((size, data.shape, kind))
                padded = aligned_offset(data.nbytes)
                payload.extend((data, bytes(padded - data.nbytes)))
                size += padded
            return {"tensor": indices[key]}
        if type(val) is dict and all(type(k) is str for k in val):
            return {"dict": {k: encode(v) for k, v in val.items()}}
        if type(val) in (tuple, list):
            return {type(val).__name__: [encode(v) for v in val]}
        if isinstance(val, np.generic):
            val = val.item()
        if type(val) in (str, int, float, bool, type(None)):
            return val
        raise ValueError(f"Unsupported tensor record value: {type(val).__name__}")

    tree = encode(state)
    hdr = json.dumps([tree, index], separators=(",", ":"), allow_nan=False).encode()
    if len(hdr) > HEADER_LIMIT:
        raise ValueError("Tensor record header exceeds its byte budget")
    # Join contiguous array buffers directly into the final immutable record.
    prefix = len(hdr).to_bytes(8, "little")
    padding = bytes(aligned_offset(8 + len(hdr)) - 8 - len(hdr))
    return b"".join((prefix, hdr, padding, *payload))


def decode_tree(tree: Any, tensors: Sequence[Any]) -> Any:
    if type(tree) is not dict:
        if type(tree) not in (str, int, float, bool, type(None)):
            raise ValueError("Invalid tensor record value")
        return tree
    if len(tree) == 1:
        tag, val = next(iter(tree.items()))
        if tag == "tensor" and type(val) is int and 0 <= val < len(tensors):
            return tensors[val]
        if tag == "dict" and type(val) is dict:
            return {k: decode_tree(v, tensors) for k, v in val.items()}
        if tag in ("tuple", "list") and type(val) is list:
            items = [decode_tree(v, tensors) for v in val]
            return tuple(items) if tag == "tuple" else items
    raise ValueError("Invalid tensor record tag")


def write_tensor_record(
    path: Path,
    state: Any,
    *,
    to_numpy: Callable[[Any], np.ndarray | None] | None = None,
    known_keys: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    raw = encode_tensor_record(state, to_numpy=to_numpy, known_keys=known_keys)
    comp = zstandard.ZstdCompressor(level=1).compress(raw)
    path.write_bytes(comp)
    return {
        "file": path.name,
        "bytes": len(comp),
        "decoded_bytes": len(raw),
        "sha256": hashlib.sha256(comp).hexdigest(),
    }


def decompress_record_bytes(
    path: Path, *, spec: dict[str, Any] | None = None, max_bytes: int = 256 * 2**20
) -> bytes:
    if spec is not None:
        req = {"file", "bytes", "decoded_bytes", "sha256"}
        if (
            type(spec) is not dict
            or set(spec) != req
            or type(spec["file"]) is not str
            or Path(spec["file"]).name != spec["file"]
            or type(spec["sha256"]) is not str
            or type(spec["bytes"]) is not int
            or type(spec["decoded_bytes"]) is not int
        ):
            raise ValueError("Invalid tensor record specification")
        sb, sd = spec["bytes"], spec["decoded_bytes"]
        resolved = (path / spec["file"]).resolve()
        if resolved.parent != path.resolve():
            raise ValueError("Tensor record path leaves its archive")
        if not (8 <= sd <= max_bytes and 0 < sb <= max_bytes):
            raise ValueError("Tensor record exceeds its byte budget")
        with resolved.open("rb") as fh:
            comp = fh.read(sb + 1)
        if len(comp) != sb or hashlib.sha256(comp).hexdigest() != spec["sha256"]:
            raise ValueError("Tensor record checksum differs")
        want: int | None = sd
    else:
        if not path.is_file():
            raise FileNotFoundError(path)
        if not 0 < path.stat().st_size <= max_bytes:
            raise ValueError("Tensor record exceeds its byte budget")
        comp, want = path.read_bytes(), None
    try:
        frame = zstandard.get_frame_parameters(comp)
        exp = frame.content_size if want is None else want
        if (
            not 8 <= exp <= max_bytes
            or frame.content_size != exp
            or frame.window_size > max_bytes
        ):
            raise ValueError("Tensor record decoded size or window differs")
        data = zstandard.ZstdDecompressor().decompress(
            comp, max_output_size=exp, allow_extra_data=False
        )
    except zstandard.ZstdError as error:
        raise ValueError("Invalid compressed tensor record") from error
    if len(data) != exp:
        raise ValueError("Truncated tensor record")
    return data


def parse_record_header(
    data: bytes, *, allowed_dtypes: Mapping[str, Any] | None = None
) -> tuple[Any, list[tuple[int, int, str, list[int]]], int]:
    dtypes = NP_DTYPES if allowed_dtypes is None else allowed_dtypes
    hlen = int.from_bytes(data[:8], "little")
    start = aligned_offset(hlen + 8)
    if hlen > HEADER_LIMIT or start > len(data):
        raise ValueError("Invalid tensor record header size")

    def bad_const(value):
        raise ValueError(value)

    try:
        header = json.loads(data[8 : 8 + hlen], parse_constant=bad_const)
    except ValueError as error:
        raise ValueError("Invalid tensor record header") from error
    if type(header) is not list or len(header) != 2 or type(header[1]) is not list:
        raise ValueError("Invalid tensor record index")
    tree, index = header
    width, off_acc = len(data) - start, 0
    checked: list[tuple[int, int, str, list[int]]] = []
    for item in index:
        ok = (
            type(item) is list
            and len(item) == 3
            and type(item[0]) is int
            and item[0] == off_acc
            and type(item[2]) is str
            and item[2] in dtypes
            and type(item[1]) is list
            and len(item[1]) <= 64
            and all(type(d) is int and 0 <= d < 2**63 for d in item[1])
        )
        if not ok:
            raise ValueError("Invalid tensor record layout")
        off, shape, kind = item
        sz = math.prod(shape) * dtypes[kind].itemsize
        if off + sz > width or math.prod(max(d, 1) for d in shape) >= 2**63:
            raise ValueError("Tensor extends beyond its record")
        checked.append((off, sz, kind, shape))
        off_acc += aligned_offset(sz)
    if off_acc != width:
        raise ValueError("Tensor record has trailing or missing bytes")
    decode_tree(tree, [None] * len(checked))
    return tree, checked, start


def read_record_numpy(
    path: Path,
    *,
    spec: dict[str, Any] | None = None,
    max_bytes: int = 256 * 2**20,
) -> tuple[Any, int]:
    data = decompress_record_bytes(path, spec=spec, max_bytes=max_bytes)
    tree, checked, start = parse_record_header(data)
    views = [
        np.frombuffer(
            data, dtype=NP_DTYPES[kind], count=math.prod(sh), offset=start + off
        ).reshape(sh)
        for off, _sz, kind, sh in checked
    ]
    return decode_tree(tree, views), len(data) - start


def is_zstd_tensor_record(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        magic = fh.read(4)
    return magic == b"\x28\xb5\x2f\xfd"


class BaseScoringTensorParameters:
    """One versioned parameter table shared by every plan in an archive."""

    _backend_name: str

    def __init__(self, runtime_id: str | None = None) -> None:
        self.runtime_id = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if not self.runtime_id:
            raise ValueError("An explicit qualified runtime identity is required")
        self.device = self._resolve_device("cpu")
        self._tables = {}
        self._derived = {}
        self._last_key_by_slot = {}
        self._sealed = False
        self._trust_default_tables = False

    def to(self, device: Device) -> Self:
        """Move the parameter bundle and its already prepared device tables."""
        target = self._resolve_device(device)
        res = type(self)(self.runtime_id)
        res.device, res._sealed = target, self._sealed
        res._tables = {k: self._table(t, target) for k, t in self._tables.items()}
        res._derived = {k: self._move(t, target) for k, t in self._derived.items()}
        return res

    @classmethod
    def _write(cls, target, payload, *, known_keys=None):
        return write_tensor_record(
            target, payload, to_numpy=cls._to_numpy, known_keys=known_keys
        )

    @classmethod
    def _check_instance(cls, parameters: Any) -> None:
        if not isinstance(parameters, cls):
            raise TypeError(
                f"Expected {cls.__module__}.{cls.__qualname__}, "
                f"got {type(parameters).__module__}.{type(parameters).__qualname__}"
            )

    @classmethod
    @contextmanager
    def _for_plan(cls, shared, *, trust_default_tables: bool = False):
        """Publish new tables only after the entire plan has been prepared."""
        if shared is None:
            fresh = cls()
            fresh._trust_default_tables = trust_default_tables
            yield fresh
            return
        # Look up prior tables without copying the archive or exposing a partial
        # export to another plan that uses the same parameter bundle.
        staged = copy(shared)
        staged._trust_default_tables = trust_default_tables
        tables, hints = {}, {}
        staged._tables = ChainMap(tables, shared._tables)
        staged._last_key_by_slot = ChainMap(hints, shared._last_key_by_slot)
        yield staged
        shared._tables.update(tables)
        shared._last_key_by_slot.update(hints)

    def _cached_default_table(self, value):
        return None

    def _copy_cached_table(self, stored):
        return stored

    def _same_stored_value(self, value: Any, stored: Any) -> bool | None:
        return None

    def _same_stored_table(self, arr: np.ndarray, stored: Any) -> bool:
        return _same_table(arr, self._to_numpy(stored))

    def _add(self, value, slot=None):
        if self._sealed:
            raise ValueError("A loaded parameter bundle cannot be extended")
        slot_checked = False
        if slot is not None and (key := self._last_key_by_slot.get(slot)) is not None:
            matched = self._same_stored_value(value, self._tables[key])
            if matched is True:
                return key
            slot_checked = matched is False
        if self._trust_default_tables:
            cached = self._cached_default_table(value)
            if cached is not None:
                key, stored = cached
                if key not in self._tables:
                    self._tables[key] = self._copy_cached_table(stored)
                if slot is not None:
                    self._last_key_by_slot[slot] = key
                return key
        arr = self._to_numpy(value)
        if arr is None:
            raise ValueError("Unsupported shared scoring tensor")
        # Treat the previous table for this term and argument as a hint only.
        # A new pose can use different chemistry or an in-place parameter edit.
        if (
            not slot_checked
            and slot is not None
            and (key := self._last_key_by_slot.get(slot)) is not None
        ):
            if self._same_stored_table(arr, self._tables[key]):
                return key
        key = array_sha256_key(arr)
        if key not in self._tables:
            self._tables[key] = self._table(arr.copy(), self.device)
        if slot is not None:
            self._last_key_by_slot[slot] = key
        return key

    def save(self, path: str | Path) -> dict[str, Any] | None:
        """Write shared tables once for plans prepared with this object."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return self._write(
            target,
            {
                "schema": TENSOR_SCORE_SCHEMA,
                "kind": "parameters",
                "runtime_id": self.runtime_id,
                "tables": self._tables,
            },
            known_keys={id(t): k for k, t in self._tables.items()},
        )

    @classmethod
    def _from_tables(cls, rid, tables, device, *, verify_keys=True):
        res = cls(rid)
        res.device = cls._resolve_device(device)
        for key, raw in tables.items():
            if verify_keys:
                array = cls._to_numpy(raw)
                if array is None or array_sha256_key(array) != key:
                    raise ValueError("Corrupt shared scoring tensor")
            res._tables[key] = cls._table(raw, res.device)
        res._sealed = True
        return res

    @classmethod
    def load(
        cls,
        path: str | Path,
        runtime_id: str | None = None,
        *,
        max_bytes: int = 512 * 2**20,
        device: Device = None,
        _verify_keys: bool = True,
    ) -> Self:
        """Load the shared parameter table for plans with the same runtime ID."""
        rid = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        target = cls._resolve_device(device)
        st = cls._read(Path(path), max_bytes)
        if (
            type(st) is not dict
            or st.get("schema") != TENSOR_SCORE_SCHEMA
            or st.get("runtime_id") != rid
            or st.get("kind") != "parameters"
            or type(st.get("tables")) is not dict
        ):
            raise ValueError("Tensor scoring schema, runtime or artifact kind differs")
        return cls._from_tables(rid, st["tables"], target, verify_keys=_verify_keys)


class _TensorRecord:
    @staticmethod
    def _host_state(state):
        return state

    def save(self, path: str | Path) -> dict[str, Any]:
        """Write the binary record and return its size and checksum metadata."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return write_tensor_record(
            target, self._state, to_numpy=self._param_cls._to_numpy
        )


def validate_pose_coords(coords, shape, device, dtype, *, tracers=()):
    """Check the full-pose inputs to a bound scoring or OptH kernel."""
    if (
        not hasattr(coords, "shape")
        or not hasattr(coords, "dtype")
        or (not isinstance(coords, tracers) and not hasattr(coords, "device"))
    ):
        raise TypeError(f"Expected tensor coordinates, got {type(coords).__name__}")
    if (
        coords.shape != shape
        or coords.dtype != dtype
        or (not isinstance(coords, tracers) and coords.device != device)
    ):
        raise ValueError(
            f"Expected full-pose coordinate layout {tuple(shape)} "
            f"with dtype {dtype} on {device}"
        )


class BaseTensorModule(_TensorRecord):
    """A portable, callable stage of a fixed-topology energy calculation."""

    @classmethod
    def _check_pose(cls, pose_stack: Any):
        from tmol_core.pose.pose_stack import PoseStack
        from tmol_core.runtime import backend_for_pose

        if not isinstance(pose_stack, PoseStack):
            raise TypeError(f"Expected PoseStack, got {type(pose_stack).__name__}")
        backend = backend_for_pose(pose_stack)
        expected = cls._param_cls._backend_name
        if backend.name != expected:
            raise TypeError(
                f"{cls.__module__}.{cls.__qualname__} requires a {expected} "
                f"PoseStack, got {backend.name}"
            )
        return backend

    @staticmethod
    def _prepare_pose(pose):
        return pose._snapshot_host_topology()

    @classmethod
    def _default_scorer_dtype(cls, backend):
        if backend.name == "jax":
            import jax

            return "float64" if jax.config.x64_enabled else "float32"
        return None

    @classmethod
    def _build_default_scorer(cls, backend, kind, db, device):
        if kind == "beta2016":
            return backend.beta2016_score_function(param_db=db, device=device)
        return backend.opth_score_function(db, device=device)

    @classmethod
    def _default_scorer(cls, backend, kind, device):
        """Cache private default score functions on the active default database.

        Storing the cache on ``db`` itself avoids module-level strong references
        so replacing and dropping the default database allows immediate GC.
        """
        db = backend.default_param_db()
        cache_key = (
            backend.name,
            kind,
            str(device),
            cls._default_scorer_dtype(backend),
        )
        if not hasattr(db, "__dict__"):
            return cls._build_default_scorer(backend, kind, db, device)
        with _DEFAULT_SCORER_LOCK:
            cache = db.__dict__.get("_default_plan_scorers")
            if (
                cache is not None
                and (cached := cache.get(cache_key)) is not None
                and getattr(cached, "param_db", db) is db
            ):
                return cached
        built = cls._build_default_scorer(backend, kind, db, device)
        with _DEFAULT_SCORER_LOCK:
            cache = db.__dict__.get("_default_plan_scorers")
            if cache is None:
                cache = {}
                object.__setattr__(db, "_default_plan_scorers", cache)
            existing = cache.get(cache_key)
            if existing is not None and getattr(existing, "param_db", db) is db:
                return existing
            cache[cache_key] = built
            return built

    @classmethod
    def _prepare_packing(
        cls, pose, orientation_score, parameters, share_blocks, scorer=None
    ):
        from tmol_core.runtime import backend_for_pose

        if orientation_score is None:
            backend = backend_for_pose(pose)
            ref = getattr(scorer, "_param_db_ref", None)
            db = ref() if ref is not None else getattr(scorer, "param_db", None)
            if ref is not None and db is None:
                raise ValueError(
                    "The rendered scorer's parameter database has expired. "
                    "Pass orientation_score explicitly or keep the ScoreFunction "
                    "alive until the plan is prepared."
                )
            default_db = backend.default_param_db()
            if db is None or db is default_db:
                orientation_score = cls._default_scorer(
                    backend, "opth", pose.coords.device
                )
            else:
                orientation_score = backend.opth_score_function(
                    db,
                    device=pose.coords.device,
                )
        return cls._export_opth(
            pose, orientation_score, parameters, share_block_types=share_blocks
        )

    @classmethod
    def render_leaf_atom_module(
        cls, pose_stack: PoseStack, source_heavy_to_packed: Array | None = None
    ) -> Self:
        """Build full float32 coordinates from one pose's heavy atoms in source order."""
        cls._check_pose(pose_stack)
        pose_stack = cls._prepare_pose(pose_stack)
        leaf, _ = cls._prepare_leaf(pose_stack, source_heavy_to_packed)
        return cls._render(pose_stack, "leaf", cls._param_cls(), leaf=leaf)

    @classmethod
    def render_opt_h_module(
        cls,
        pose_stack: PoseStack,
        orientation_score: Any = None,
        *,
        flip_NHQ: bool = False,
    ) -> Self:
        """Orient hydrogens in complete float32 coordinates, preserving heavy atoms."""
        if flip_NHQ:
            raise ValueError("Fixed-topology OptH requires flip_NHQ=False")
        cls._check_pose(pose_stack)
        pose_stack = cls._prepare_pose(pose_stack)
        parameters = cls._param_cls()
        leaf, hydrogen = cls._prepare_leaf(pose_stack, None)
        packing = cls._prepare_packing(pose_stack, orientation_score, parameters, False)
        return cls._render(
            pose_stack,
            "opth",
            parameters,
            leaf=leaf,
            hydrogen=hydrogen,
            packing=packing,
        )

    @classmethod
    def render_scoring_module(cls, pose_stack: PoseStack, scorer: Any) -> Self:
        """Render a portable whole-pose scorer for complete float32 coordinates."""
        cls._check_pose(pose_stack)
        pose_stack = cls._prepare_pose(pose_stack)
        parameters = cls._param_cls()
        scoring = cls._prepare_scorer(scorer, pose_stack, parameters)
        return cls._render(pose_stack, "scoring", parameters, scoring=scoring)

    @classmethod
    def _render(cls, pose, kind, parameters, **state):
        state.update(
            schema=TENSOR_MODULE_SCHEMA,
            kind=kind,
            runtime_id=parameters.runtime_id,
            tables=parameters._tables,
        )
        return cls._from_state(
            cls._host_state(state), device=pose.coords.device, verify_keys=False
        )

    @classmethod
    def _from_state(cls, state, *, device, verify_keys: bool = True):
        obj = cls.__new__(cls)
        obj._init_from_state(state, device=device, verify_keys=verify_keys)
        return obj

    def _init_from_state(self, state, *, device, verify_keys: bool = True):
        self._state = state
        parameters = self._param_cls._from_tables(
            state["runtime_id"], state["tables"], device, verify_keys=verify_keys
        )
        self.device = parameters.device
        kind = state["kind"]
        if kind == "scoring":
            self._call, _, _ = self._bind_scorer(state["scoring"], parameters)
        else:
            coords = self._coordinates_cls(state, parameters)
            if kind == "leaf":
                self.source_heavy_to_packed = coords.source_heavy_to_packed
                self._call = coords.complete
            else:
                self._call = coords.optimize_hydrogens

    def __init__(self, state, *, device):
        self._init_from_state(state, device=device, verify_keys=True)

    def __call__(self, coords: Array, **kwargs: Any) -> Array:
        """Evaluate this stage with new coordinates."""
        return self._call(coords, **kwargs)

    def to(self, device: Device) -> Self:
        """Return this module bound to the requested device."""
        return type(self)(self._state, device=device)

    @classmethod
    def load(
        cls, path: str | Path, *, device: Device = None, max_bytes: int = 256 * 2**20
    ) -> Self:
        """Restore one module on either backend."""
        if not is_zstd_tensor_record(Path(path)):
            raise ValueError("Expected a binary tensor module")
        state = cls._param_cls._read(Path(path), max_bytes)
        if (
            type(state) is not dict
            or state.get("schema") != TENSOR_MODULE_SCHEMA
            or state.get("runtime_id") != tensor_runtime_id()
            or state.get("kind") not in ("leaf", "opth", "scoring")
        ):
            raise ValueError("Tensor module schema or runtime differs")
        return cls(state, device=device)


class BaseEnergyTensorPlan(_TensorRecord):
    """Shared single-plan persistence and binding of inline or external tables."""

    def __init__(
        self,
        state: dict[str, Any],
        *,
        _decoded_bytes: int | None = None,
        _default_device: Device = None,
    ) -> None:
        self._state = state
        self._decoded_bytes = _decoded_bytes
        self._default_device = _default_device

    @classmethod
    def _pose_from_file(cls, path, device):
        from tmol_core.io.structure_io import pose_stack_from_file

        target = cls._param_cls._resolve_device(device)
        return pose_stack_from_file(path, optimize_hydrogens=False, device=target)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        parameters: BaseScoringTensorParameters | None = None,
        source_heavy_to_packed: Array | None = None,
        scorer: Any = None,
        orientation_score: Any = None,
        *,
        optimize_hydrogens: bool = True,
        device: Device = None,
    ) -> Self:
        """Prepare one PDB, CIF or BCIF file with the options of ``from_pose``."""
        return cls.from_pose(
            cls._pose_from_file(path, device),
            parameters,
            source_heavy_to_packed,
            scorer,
            orientation_score,
            optimize_hydrogens=optimize_hydrogens,
        )

    @classmethod
    def from_pose(
        cls,
        pose_stack: PoseStack,
        parameters: BaseScoringTensorParameters | None = None,
        source_heavy_to_packed: Array | None = None,
        scorer: Any = None,
        orientation_score: Any = None,
        *,
        optimize_hydrogens: bool = True,
    ) -> Self:
        """Prepare one unpadded pose for repeated scoring with new coordinates.

        By default, use the standard beta2016 weights and all physical heavy
        atoms in packed order.
        Pass a configured ``ScoreFunction`` as ``scorer`` for the final energy
        or as ``orientation_score`` for OptH. Both default to the same parameter database.
        Pass ``optimize_hydrogens=False`` to skip OptH export and annealing when
        leaf-reconstructed hydrogen positions suffice.
        To set the input order, pass integer indices ``source_heavy_to_packed``
        of shape [n_heavy]. Supplying ``parameters`` stores shared tables separately.
        """
        modules = cls._module_cls
        backend = modules._check_pose(pose_stack)
        if parameters is not None:
            cls._param_cls._check_instance(parameters)
        device = pose_stack.coords.device
        share_blocks = (
            parameters is not None
            and pose_stack.packed_block_types.chem_db
            is backend.default_param_db().chemical
        )
        default_scorers = scorer is None and orientation_score is None
        if scorer is None:
            # An explicit database keeps the plan independent of edits to
            # the process-wide PyTorch score function.
            db = getattr(orientation_score, "param_db", None)
            if db is None or db is backend.default_param_db():
                scorer = modules._default_scorer(backend, "beta2016", device)
            else:
                scorer = backend.beta2016_score_function(param_db=db, device=device)
        pose_stack = modules._prepare_pose(pose_stack)
        leaf, hydrogen = modules._prepare_leaf(pose_stack, source_heavy_to_packed)
        with cls._param_cls._for_plan(
            parameters, trust_default_tables=default_scorers
        ) as active:
            packing = None
            if optimize_hydrogens:
                packing = modules._prepare_packing(
                    pose_stack, orientation_score, active, share_blocks, scorer
                )
            scoring = modules._prepare_scorer(
                scorer, pose_stack, active, share_block_types=share_blocks
            )
            state = {
                "schema": TENSOR_PLAN_SCHEMA,
                "runtime_id": active.runtime_id,
                "scoring": scoring,
                "packing": packing,
                "leaf": leaf,
                "hydrogen": hydrogen,
                "inline_tables": active._tables if parameters is None else None,
            }
            return cls(modules._host_state(state), _default_device=device)

    @staticmethod
    def _verify_header(state, runtime_id):
        expected = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if (
            type(state) is not dict
            or state.get("schema") != TENSOR_PLAN_SCHEMA
            or state.get("runtime_id") != expected
        ):
            raise ValueError("Energy tensor schema or runtime differs")

    @classmethod
    def load(
        cls,
        path: str | Path,
        parameters: BaseScoringTensorParameters | None = None,
        *,
        max_bytes: int = 256 * 2**20,
        dtype: DType = None,
        device: Device = None,
    ) -> BaseBoundCoordinates:
        """Read and bind a saved plan, returning a callable scorer.

        Supply the matching parameter table if it was stored separately.
        """
        if parameters is not None:
            cls._param_cls._check_instance(parameters)
        target = (
            parameters.device
            if parameters is not None and device is None
            else cls._param_cls._resolve_device(device)
        )
        rid = parameters.runtime_id if parameters is not None else tensor_runtime_id()
        plan = cls._load_plan(path, None, rid, max_bytes=max_bytes, device=target)
        return plan.bind(parameters, dtype=dtype, device=target)

    def _bind(self, bound_cls, parameters, dtype, gpu_bytes):
        scorer, shape, local_bytes = self._module_cls._bind_scorer(
            self._state["scoring"], parameters, dtype
        )
        if gpu_bytes is not None:
            gpu_bytes += local_bytes
        bound = bound_cls(self._state, parameters, gpu_bytes)
        if bound.coordinate_shape != tuple(shape):
            raise ValueError("Scorer and leaf layouts differ")
        bound.scorer = scorer
        bound._score_dtype = dtype
        return bound

    def _parameters(self, parameters, device):
        if parameters is None:
            if (inline := self._state.get("inline_tables")) is None:
                raise ValueError("Plan requires shared ScoringTensorParameters")
            target = self._default_device if device is None else device
            parameters = self._param_cls._from_tables(
                self._state["runtime_id"],
                inline,
                target,
            )
        else:
            self._param_cls._check_instance(parameters)
            if device is not None:
                target = self._param_cls._resolve_device(device)
                if parameters.device != target:
                    parameters = parameters.to(target)
        self._verify_header(self._state, parameters.runtime_id)
        return parameters


class BaseBoundCoordinates:
    """Fixed topology shared by standalone coordinate modules and energy plans."""

    _methyl = None

    def __init__(self, state, parameters, gpu_bytes=None):
        self._leaf = self._bind_leaf(state["leaf"], parameters.device)
        self.source_heavy_to_packed = self._leaf.source
        self.coordinate_shape = (*self._leaf.leaf_args[1].shape, 3)
        packing = state.get("packing")
        opth = self._bind_opth(packing, parameters) if packing is not None else None
        self._opth = opth
        self._hydrogen_mask = None
        # A CPU binding has no device allocation, even for the hydrogen mask.
        self._gpu_bytes = gpu_bytes or 0
        if opth is not None and opth._has_molten_blocks:
            self._hydrogen_mask = self._make_hydrogen_mask(state["hydrogen"])
            if gpu_bytes is not None:
                self._gpu_bytes += (
                    self._hydrogen_mask.nbytes + opth._owned_static_gpu_bytes
                )

    def _owned_gpu_bytes(self) -> int:
        return self._gpu_bytes

    def _apply_opth(self, coords, seed, pullbacks=None):
        if self._hydrogen_mask is None:
            return coords
        selected = self._opth(coords, seed=seed)
        return self._rebuild_selected(coords, selected, pullbacks)

    def _check_opth_layout(self, coords):
        if isinstance(coords, self._tracers):
            raise ValueError("OptH coordinates differ from the prepared layout")
        validate_pose_coords(
            coords,
            self.coordinate_shape,
            self.source_heavy_to_packed.device,
            self._float_dtypes[0],
        )

    @property
    def n_heavy(self) -> int:
        """Number of input atoms, excluding padding."""
        return self.source_heavy_to_packed.shape[0]

    def heavy_coords(self, pose_stack: PoseStack | Array) -> Array:
        """Return float32 or float64 coordinates [n_heavy, 3] in source order.

        Pass a matching pose or the heavy coordinates in angstroms on the bound device.
        """
        from tmol_core.pose.pose_stack import PoseStack

        is_pose = isinstance(pose_stack, PoseStack)
        h = pose_stack.coords if is_pose else pose_stack
        if not isinstance(h, self._tracers):
            if not hasattr(h, "device"):
                raise TypeError(
                    f"Expected PoseStack or tensor coordinates, "
                    f"got {type(pose_stack).__name__}"
                )
            if h.device != self.source_heavy_to_packed.device:
                raise ValueError("Coordinates and energy plan must share a device")
        if is_pose:
            if h.shape != self.coordinate_shape:
                raise ValueError("PoseStack layout differs from the prepared plan")
            h = h[0, self.source_heavy_to_packed]
        elif h.ndim == 3 and h.shape[0] == 1:
            h = h[0]
        if h.shape != (self.n_heavy, 3) or h.dtype not in self._float_dtypes:
            raise ValueError(
                "heavy_coords must be float32 or float64 with shape [n_heavy, 3]"
            )
        return h

    _tracers = ()
