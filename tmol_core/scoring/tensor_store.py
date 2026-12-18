"""Framework-neutral binary tensor-plan codec, OptH batching, and store index."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from functools import cache, lru_cache
import fcntl
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Self, TYPE_CHECKING
from weakref import ref

import numpy as np
import zstandard

from tmol_core.pack.annealing import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    validate_anneal_trajectories,
)
from tmol_core.pack.correlation import _ROTAMER_LAYOUT_FIELDS
from tmol_core.pack.streaming import interaction_graph_chunk_size
from tmol_core.runtime import Array, Device, DType
from tmol_core.scoring.channels import (
    NATIVE_SCORES,
    PAIR_LAYOUTS,
    RESIDUE_SCORES,
    TERM_CLASSES,
    term_name,
)
from tmol_core.scoring.na_torsion_params import (
    NA_NATIVE_PARAMETER_FIELDS,
    NA_SCALAR_ATTRIBUTE_FIELDS,
)

if TYPE_CHECKING:
    from tmol_core.io.methyl_branches import MethylBranch
    from tmol_core.pose.pose_stack import PoseStack

TENSOR_MODULE_SCHEMA = "tmol.tensor-module.v1"
TENSOR_PLAN_SCHEMA = "tmol.energy-tensors.v1"
TENSOR_SCORE_SCHEMA = "tmol.tensor-scoring.v1"
TENSOR_STORE_SCHEMA = "tmol.energy_tensor_store.v2"
DEFAULT_SQLITE_THRESHOLD = 4096
ALIGNMENT = 64
HEADER_LIMIT = 16 * 2**20
_TABLE_CHUNK = 256 * 1024
STRUCTURE_SUFFIXES = frozenset({".pdb", ".cif", ".mmcif", ".bcif"})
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
_HELD_LOCKS = threading.local()


def aligned_offset(size: int) -> int:
    return (size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def _record_array(arr: np.ndarray) -> tuple[np.ndarray, str, str]:
    """Normalize once for both the content key and the on-disk payload."""
    c = np.ascontiguousarray(arr)
    if c.dtype.byteorder not in ("=", "<", "|"):
        c = c.astype(c.dtype.newbyteorder("<"), copy=False)
    kind = _DTYPE_TO_NAME.get(c.dtype.newbyteorder("="))
    if kind is None:
        raise ValueError(f"Unsupported tensor record dtype: {arr.dtype}")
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
    chunk = _TABLE_CHUNK
    return all(
        np.array_equal(left[i : i + chunk], right[i : i + chunk])
        for i in range(0, left.size, chunk)
    )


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
        "metal_geometry.py",
        "context.py",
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
) -> dict[str, Any]:
    raw = encode_tensor_record(state, to_numpy=to_numpy)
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


# Pose and rotamer records have the same layout: presence flag, seven
# resolved topology arrays, native parameter tables, then scalar attributes.
NA_PARAMETER_SLOTS = range(8, 8 + len(NA_NATIVE_PARAMETER_FIELDS))
_NA_ARGUMENT_COUNT = NA_PARAMETER_SLOTS.stop + len(NA_SCALAR_ATTRIBUTE_FIELDS)


def _check_na_arguments(count):
    if count != _NA_ARGUMENT_COUNT:
        raise ValueError(
            "Incompatible NaTorsion tensor layout. Rebuild the tensor store."
        )


# Radial pairs store bond separation instead of connections. Two layouts
# have an extra block type table before the connections.
CONNECTION_INDEX = {
    term_name(key): int(key in ("backbone_torsion", "disulfide"))
    for key, spec in NATIVE_SCORES.items()
    if spec.family != "atom_pair"
}
PAIR_LAYOUT = {term_name(key): layout for key, layout in PAIR_LAYOUTS.items()}
RESIDUE_NAMES = frozenset(map(term_name, RESIDUE_SCORES))

_SHARED_SPECS = {
    **{
        term_name(key): ((), slice(CONNECTION_INDEX[term_name(key)] + 1, None))
        for key, spec in NATIVE_SCORES.items()
        if spec.family in ("bonded", "connection")
    },
    "BackboneTorsion": ((9, 10, 11, 12), range(2, 9)),
    "Dunbrack": (tuple(range(2, 20)), (1, slice(20, None))),
    "Elec": ((9,), range(2, 9)),
    "HBond": ((18, 19, 20), tuple(range(3, 18))),
    "LJLK": ((10, 11), range(2, 10)),
    "LKBall": ((16, 17, 18, 19, 27), (*range(1, 16), 22, 23, 24, 25, 26)),
    "NaTorsion": (NA_PARAMETER_SLOTS, ()),
    **{name: ((), (2,)) for name in RESIDUE_NAMES},
}


def shared_score_arguments(name: str, count: int, share_blocks: bool) -> frozenset[int]:
    """Indices into the on-disk argument list, shared by both exporters."""
    if name == "NaTorsion":
        _check_na_arguments(count)
    # New terms are local unless a family or a term declares reusable tables.
    if name in PAIR_LAYOUT:
        name = term_name(PAIR_LAYOUT[name])
    global_args, block_args = _SHARED_SPECS.get(name, ((), ()))
    indices = set(global_args)
    if share_blocks:
        for item in (block_args,) if isinstance(block_args, slice) else block_args:
            if isinstance(item, slice):
                indices.update(range(*item.indices(count)))
            else:
                indices.add(item)
    return frozenset(indices)


def native_term_classes(module):
    """Resolve archived term names against the selected backend's native registry."""
    return {term_name(k): getattr(module, TERM_CLASSES[k]) for k in NATIVE_SCORES}


def score_topology(terms, decode):
    """Find the shared connection and neighbor tables in either backend's record."""
    args = {t["name"]: t["arguments"] for t in terms if not t["zero"]}
    conn = next((args[k][i] for k, i in CONNECTION_INDEX.items() if k in args), None)
    sep = None
    for name, layout in PAIR_LAYOUT.items():
        if name in args:
            i = {"lk_ball": 20, "hbond": 1}.get(layout, 0)
            sep = args[name][i : i + 2]
            break
    if conn is not None:
        return decode(conn).shape[2], conn, sep
    return (decode(sep[1]).shape[3] if sep else 0), None, sep


class ScoreRecord:
    """Encode a scorer using one table of local tensors and shared parameter keys."""

    def __init__(self, parameters, *, rotamers, share_blocks):
        self.parameters = parameters
        self.rotamers = rotamers
        self.share_blocks = share_blocks
        self.local = {}
        self._local_refs = {}

    @staticmethod
    def validate(state, parameters, *, rotamers):
        if (
            state.get("schema") != TENSOR_SCORE_SCHEMA
            or state.get("runtime_id") != parameters.runtime_id
            or state.get("kind") != "plan"
            or state.get("rotamers") is not rotamers
        ):
            raise ValueError("Incompatible tensor scoring schema or runtime")
        for term in state["terms"]:
            if term["name"] == "NaTorsion" and not term["zero"]:
                _check_na_arguments(len(term["arguments"]))

    def encode(self, value, shared=False, *, slot=None):
        if type(value) in (int, float, bool, type(None)):
            return ("scalar", value)
        if shared:
            return ("shared", self.parameters._add(value, slot))
        # Multiple terms use the very same topology tensors. Keep each source
        # alive until export finishes so its id cannot be reused.
        if (cached := self._local_refs.get(id(value))) is not None:
            return cached[1]
        key = str(len(self.local))
        self.local[key] = self.parameters._local(value)
        ref = ("local", key)
        self._local_refs[id(value)] = (value, ref)
        return ref

    def term(self, name, channels, common, args, cutoff, *, n_parameters=None):
        count = len(args) if n_parameters is None else n_parameters
        shared = shared_score_arguments(name, count, self.share_blocks)
        return {
            "name": name,
            "zero": False,
            "n_score_types": channels,
            "common": tuple(self.encode(p) for p in common),
            "arguments": tuple(
                self.encode(p, i in shared, slot=(name, i)) for i, p in enumerate(args)
            ),
            "cutoff": cutoff,
        }

    def finish(self, shape, terms, weights):
        return {
            "schema": TENSOR_SCORE_SCHEMA,
            "kind": "plan",
            "rotamers": self.rotamers,
            "runtime_id": self.parameters.runtime_id,
            "coordinate_shape": tuple(shape),
            "terms": terms,
            "weights": self.encode(weights, True),
            "tensors": self.local,
        }


class BaseScoringTensorParameters:
    """One versioned parameter table shared by every plan in an archive."""

    def __init__(self, runtime_id: str | None = None) -> None:
        self.runtime_id = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if not self.runtime_id:
            raise ValueError("An explicit qualified runtime identity is required")
        self.device = self._resolve_device("cpu")
        self._tables = {}
        self._last_key_by_slot = {}
        self._sealed = False

    def _add(self, value, slot=None):
        if self._sealed:
            raise ValueError("A loaded parameter bundle cannot be extended")
        arr = self._to_numpy(value)
        if arr is None:
            raise ValueError("Unsupported shared scoring tensor")
        # Treat the previous table for this term and argument as a hint only.
        # A new pose can use different chemistry or an in-place parameter edit.
        large = slot is not None and arr.nbytes >= _TABLE_CHUNK
        if large and (key := self._last_key_by_slot.get(slot)) is not None:
            if _same_table(arr, self._to_numpy(self._tables[key])):
                return key
        key = array_sha256_key(arr)
        if key not in self._tables:
            self._tables[key] = self._table(arr.copy(), self.device)
        if large:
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


class BaseTensorModule(_TensorRecord):
    """A portable, callable stage of a fixed-topology energy calculation."""

    @classmethod
    def _prepare_packing(
        cls, pose, orientation_score, parameters, share_blocks, scorer=None
    ):
        from tmol_core.runtime import backend_for_pose

        if orientation_score is None:
            backend = backend_for_pose(pose)
            db = getattr(scorer, "param_db", None)
            orientation_score = backend.opth_score_function(
                db if db is not None else backend.default_param_db(),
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
        return cls(cls._host_state(state), device=pose.coords.device)

    def __init__(self, state, *, device):
        self._state = state
        parameters = self._param_cls._from_tables(
            state["runtime_id"], state["tables"], device
        )
        self.device = parameters.device
        kind = state["kind"]
        if kind == "scoring":
            self._call, shape, _ = self._bind_scorer(state["scoring"], parameters)
            self._score_shape = tuple(shape)
        else:
            coords = self._coordinates_cls(state, parameters)
            if kind == "leaf":
                self.source_heavy_to_packed = coords.source_heavy_to_packed
                self._call = coords.complete
            else:
                self._call = coords.optimize_hydrogens

    def __call__(self, coords: Array, **kwargs: Any) -> Array:
        """Evaluate this stage with new coordinates."""
        if self._state["kind"] == "scoring" and (
            coords.shape != self._score_shape
            or coords.dtype != self._coordinates_cls._float_dtypes[0]
            or (
                not isinstance(coords, self._coordinates_cls._tracers)
                and coords.device != self.device
            )
        ):
            raise ValueError(
                "Scoring requires the prepared float32 coordinate layout and device"
            )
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

        By default, use beta2016 and all physical heavy atoms in packed order.
        Pass a configured ``ScoreFunction`` as ``scorer`` for the final energy
        or as ``orientation_score`` for OptH. Both default to the same parameter database.
        To set the input order, pass integer indices ``source_heavy_to_packed``
        of shape [n_heavy]. Supplying ``parameters`` stores shared tables separately.
        """
        from tmol_core.runtime import backend_for_pose

        backend = backend_for_pose(pose_stack)
        device = pose_stack.coords.device
        active = cls._param_cls() if parameters is None else parameters
        share_blocks = (
            parameters is not None
            and pose_stack.packed_block_types.chem_db
            is backend.default_param_db().chemical
        )
        if scorer is None:
            scorer = backend.beta2016_score_function(
                param_db=getattr(orientation_score, "param_db", None), device=device
            )
        modules = cls._module_cls
        leaf, hydrogen = modules._prepare_leaf(pose_stack, source_heavy_to_packed)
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
            "inline_tables": dict(active._tables) if parameters is None else None,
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
                self._state["runtime_id"], inline, target
            )
        elif device is not None:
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
        validate_opth_coords(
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
        if (
            not isinstance(h, self._tracers)
            and h.device != self.source_heavy_to_packed.device
        ):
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


def validate_opth_coords(coords, shape, device, dtype):
    if tuple(coords.shape) != shape or coords.dtype != dtype or coords.device != device:
        raise ValueError(
            "Tensor OptH requires its prepared float32 coordinate layout and device"
        )


def opth_atom_layout(rot, coord_offsets, topology):
    """Resolve the atom source for choice k as base + k * stride in pose order.

    OptH changes torsions only. Each rotamer of a block has the same atom
    layout, so no block selection or atom scatter is needed during scoring.
    """
    counts = rot["n_rots_for_block"]
    blocks = np.asarray(topology["block_for_atom"])
    dest = np.asarray(topology["destination"])
    atoms = np.asarray(topology["atom_in_block"])
    if len(counts) != 1 or not np.array_equal(np.sort(dest), np.arange(len(dest))):
        raise ValueError("Tensor OptH requires one unpadded pose")
    counts = counts[0]
    widths = np.bincount(blocks, minlength=len(counts))
    offsets = np.asarray(coord_offsets, dtype=np.int64)
    starts = rot["rot_offset_for_block"][0]
    if (
        len(widths) != len(counts)
        or np.any((widths > 0) & (counts < 1))
        or counts.sum() != len(offsets)
        or not np.array_equal(starts, counts.cumsum() - counts)
    ):
        raise ValueError("Invalid OptH block offsets or counts")
    sizes = np.repeat(widths, counts)
    if (
        not np.array_equal(offsets, sizes.cumsum() - sizes)
        or np.any((atoms < 0) | (atoms >= widths[blocks]))
        or sizes.sum() > np.iinfo(np.int32).max
    ):
        raise ValueError("OptH rotamer coordinates differ from the block layout")
    movable = counts > 1
    # Fixed blocks use a valid slot but have zero stride.
    layout = np.empty((3, len(dest)), np.int32)
    layout[:, dest] = (
        offsets[starts[blocks]] + atoms,
        (widths * movable)[blocks],
        np.maximum(movable.cumsum() - 1, 0)[blocks],
    )
    return layout


class BaseTensorOptH:
    """Static topology and annealing order shared by the two native adapters."""

    _stream = staticmethod(nullcontext)
    _layout_fields = _ROTAMER_LAYOUT_FIELDS

    def _prepare_topology(self, rot, topology, platform):
        self.chunk_size = interaction_graph_chunk_size(platform)
        self._rot_np = {k: np.asarray(rot[k]) for k in self._layout_fields}
        self._has_molten_blocks = bool((self._rot_np["n_rots_for_block"] > 1).any())
        if self._has_molten_blocks:
            self._layout = opth_atom_layout(
                self._rot_np, rot["coord_offset_for_rot"], topology
            )
            self._ig = self._ig_tensors(self._rot_np, self.device)

    def _entries(self, coords):
        rot = self.conformers.build(coords)
        return rot, *self.scorer.forward_sparse_entries(rot)

    def __call__(
        self, coords, *, seed, n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
    ):
        if not self._has_molten_blocks:
            return coords
        trajectories = validate_anneal_trajectories(n_anneal_trajectories)
        rot, indices, values = self._entries(coords)
        top = self._anneal(self._ig, indices, values, (seed,), trajectories)
        return self._gather_chosen(rot, top[0])

    @classmethod
    def _batch_static(cls, data, device):
        rot, shifts = data
        return cls._ig_tensors(rot, device), cls._put_shifts(shifts, device)

    def _anneal_batch(self, active, indices, values, seeds, pack_batch, streams):
        ig, shifts = pack_batch(self._batch_static, active)
        shifted = [ii + shifts[m] if m else ii for m, ii in enumerate(indices)]
        return self._anneal(
            ig,
            self._cat(shifted, axis=1),
            self._cat(values),
            seeds,
            DEFAULT_ANNEAL_TRAJECTORIES,
        )


def run_batch_opth(bounds, coords, seeds, pack_batch, *, streams=None, pullbacks=None):
    """Anneal movable poses together on CUDA and keep each pose's seed and frame."""
    indices = [i for i, b in enumerate(bounds) if b._hydrogen_mask is not None]
    if not indices:
        return
    active = [bounds[i]._opth for i in indices]
    streams = [streams[i] for i in indices] if streams else [None] * len(indices)
    first = active[0]
    batch = len(active) > 1 and first.plat == "cuda"
    if batch:
        entries = []
        for i, opth, stream in zip(indices, active, streams, strict=True):
            with first._stream(stream):
                entries.append(opth._entries(coords[i]))
        rotamers, rows, values = zip(*entries, strict=True)
        assignment = first._anneal_batch(
            active, rows, values, [seeds[i] for i in indices], pack_batch, streams
        )
        del entries, rows, values
    for m, i in enumerate(indices):
        steps = None if pullbacks is None else pullbacks[i]
        with first._stream(streams[m]):
            if batch:
                chosen = active[m]._gather_chosen(rotamers[m], assignment[m])
                coords[i] = bounds[i]._rebuild_selected(coords[i], chosen, steps)
            else:
                coords[i] = bounds[i]._apply_opth(coords[i], seeds[i], steps)


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    os.replace(tmp, path)


def storage_digest(key: str) -> str:
    return (
        key
        if len(key) == 64 and all(c in "0123456789abcdef" for c in key)
        else hashlib.sha256(key.encode()).hexdigest()
    )


def sharded_file(base: Path, digest: str, name: str) -> Path:
    flat = base / name
    return flat if flat.is_file() else (base / digest[:2] / name)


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


def verify_store_record(
    records_dir: Path, row: Mapping[str, Any], digest: str, *, check_sha: bool
) -> None:
    spec = row["record"]
    rec = sharded_file(records_dir, digest, str(spec["file"]))
    if not matches_file_spec(rec, spec, check_sha=False):
        raise ValueError(
            f"Missing or truncated tensor record: {row.get('key', digest)}"
        )
    if check_sha and sha256_file(rec) != spec["sha256"]:
        raise ValueError(f"Tensor record SHA-256 mismatch: {row.get('key', digest)}")


def discover_structure_files(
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
                if p.is_file() and p.suffix.lower() in STRUCTURE_SUFFIXES
            )
            items = [(p.relative_to(base).with_suffix("").as_posix(), p) for p in found]
        elif base.is_file():
            items = [(base.stem, base)]
        else:
            raise FileNotFoundError(base)
    elif isinstance(files, Sequence):
        items = [(p.stem, p) for p in map(Path, files)]
    else:
        raise TypeError(
            "files must be a directory path, sequence of paths, or {key: path} mapping"
        )
    if not items:
        raise ValueError("No structure files found to prepare")
    _check_structure_keys(items)
    return items


def _check_structure_keys(items):
    seen = set()
    for key, _ in items:
        if not key or key in seen:
            raise ValueError(
                f"Duplicate or empty structure key {key!r}. Pass a mapping with unique keys."
            )
        seen.add(key)


class SqliteRowMap(Mapping[str, dict[str, Any]]):
    def __init__(self, db_path: Path, *, expected_count: int) -> None:
        self._count = expected_count
        self._lock = threading.Lock()
        self._dctx = zstandard.ZstdDecompressor()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False
        )
        self._conn.execute("PRAGMA query_only = ON")
        actual = self._conn.execute("SELECT COUNT(*) FROM rows").fetchone()
        if not actual or int(actual[0]) != expected_count:
            self._conn.close()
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
        while True:
            with self._lock:
                self._require_conn()
                chunk = rows.fetchmany(1024)
            if not chunk:
                return
            for (key,) in chunk:
                yield key

    def keys_for_id(self, record_id: str) -> tuple[str, ...]:
        return self._fetch_ids(record_id)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            self._fetch_row.cache_clear()
            self._fetch_ids.cache_clear()


def _is_row_file(name: str) -> bool:
    return name.endswith(".json") and not name.endswith(".qualification.json")


def _invalidate_seal(root: Path) -> None:
    # A rewrite can change qualifications without changing row or byte counts.
    if (root / "manifest.json").is_file():
        (root / ".unsealed").touch()


def reusable_sealed_manifest(
    root: Path,
    rid: str,
    nbytes: int,
    thresh: int,
    extra: Mapping[str, Any],
) -> dict[str, Any] | None:
    if (root / ".unsealed").exists() or not (
        mf_path := root / "manifest.json"
    ).is_file():
        return None
    ex = json.loads(mf_path.read_text())
    ps = ex.get("parameters", {})
    pfile = str(ps.get("file", "parameters.bin"))
    if (
        ex.get("schema") != TENSOR_STORE_SCHEMA
        or ex.get("runtime_id") != rid
        or any(ex.get(k) != v for k, v in extra.items())
        or ps.get("nbytes") != nbytes
        or pfile not in ("parameters.bin", "parameters.pt")
        or (root / pfile).resolve().parent != root
        or not matches_file_spec(root / pfile, ps)
    ):
        return None
    # Count without building and sorting a Path for every record on a cache hit.
    n_rows = 0
    if not (root / "rows").is_dir():
        return None
    with os.scandir(root / "rows") as rows:
        for entry in rows:
            if entry.is_dir():
                with os.scandir(entry.path) as shard:
                    n_rows += sum(_is_row_file(r.name) for r in shard)
            elif _is_row_file(entry.name):
                n_rows += 1
    if not n_rows:
        return None
    if n_rows > thresh:
        rs = ex.get("rows_sqlite", {})
        return (
            ex
            if rs.get("count") == n_rows
            and rs.get("file") == "rows.sqlite"
            and matches_file_spec(root / "rows.sqlite", rs)
            else None
        )
    return ex if len(ex.get("rows", {})) == n_rows else None


def _indexed_rows(
    root: Path, manifest: dict[str, Any], keys: Collection[str] | None = None
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Read selected keys or stream a verified index for a full validation."""
    if "rows_sqlite" not in manifest:
        for key, row in manifest["rows"].items():
            if keys is None or key in keys:
                yield key, row
        return
    spec = manifest["rows_sqlite"]
    db = root / spec["file"]
    decoder = zstandard.ZstdDecompressor()
    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as conn:
        if keys is not None and len(keys) * 8 < spec["count"]:
            # A caller may remove keys as they are returned.
            for key in tuple(keys):
                row = conn.execute(
                    "SELECT payload FROM rows WHERE key = ?", (key,)
                ).fetchone()
                if row is not None:
                    yield key, json.loads(decoder.decompress(row[0]))
        else:
            for key, payload in conn.execute("SELECT key, payload FROM rows"):
                if keys is None or key in keys:
                    yield key, json.loads(decoder.decompress(payload))


def write_sqlite_index(
    root: Path, iter_rows: Iterable[tuple[str, dict[str, Any]]]
) -> dict[str, Any]:
    db_path, tmp_db = root / "rows.sqlite", root / f".rows.sqlite.{os.getpid()}.tmp"
    tmp_db.unlink(missing_ok=True)
    cctx = zstandard.ZstdCompressor(level=3)

    def encoded_rows():
        for key, row in iter_rows:
            raw = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
            yield key, str(row.get("id", key)), cctx.compress(raw)

    with closing(sqlite3.connect(tmp_db)) as conn:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute(
            "CREATE TABLE rows "
            "(key TEXT PRIMARY KEY, id TEXT NOT NULL, payload BLOB NOT NULL)"
        )
        count = conn.executemany(
            "INSERT INTO rows VALUES (?, ?, ?)", encoded_rows()
        ).rowcount
        conn.execute("CREATE INDEX idx_rows_id ON rows(id)")
        conn.commit()
    os.replace(tmp_db, db_path)
    return {
        "file": db_path.name,
        "bytes": db_path.stat().st_size,
        "sha256": sha256_file(db_path),
        "count": count,
    }


def extract_loader_keys(
    batch: Any,
    batch_keys: Callable[[Any], Sequence[str]] | str | None,
    *,
    by_id: bool,
    keys_for_id: Callable[[str], tuple[str, ...]],
) -> tuple[str, ...]:
    fields = ("ids", "id", "keys", "key") if by_id else ("keys", "key", "ids", "id")
    if callable(batch_keys):
        seq = batch_keys(batch)
    else:
        name = batch_keys or next(
            (
                x
                for x in fields
                if (x in batch if isinstance(batch, Mapping) else hasattr(batch, x))
            ),
            None,
        )
        if not isinstance(name, str):
            raise TypeError(
                "Pass batch_keys='<field>' or a callable to prefetch_loader"
            )
        seq = batch[name] if isinstance(batch, Mapping) else getattr(batch, name)
    if isinstance(seq, str):
        seq = (seq,)
    if not by_id:
        return tuple(str(x) for x in seq)
    return tuple(m[0] for x in seq if len(m := keys_for_id(str(x))) == 1)


def pack_rotamer_layouts(rows):
    """Stack singleton layouts, translating local offsets to batch offsets."""
    counts = np.concatenate([row["n_rots_for_pose"] for row in rows]).astype(np.int64)
    offsets = counts.cumsum() - counts
    width = max(row["n_rots_for_block"].shape[1] for row in rows)
    per_block = np.zeros((len(rows), width), np.int64)
    starts = np.zeros_like(per_block)
    for i, row in enumerate(rows):
        n = row["n_rots_for_block"].shape[1]
        per_block[i, :n] = row["n_rots_for_block"][0]
        starts[i, :n] = row["rot_offset_for_block"][0] + offsets[i]
    poses = np.arange(len(rows))
    rot = {
        "n_rots_for_pose": counts,
        "rot_offset_for_pose": offsets,
        "n_rots_for_block": per_block,
        "rot_offset_for_block": starts,
        "pose_for_rot": np.repeat(poses, counts),
        "block_ind_for_rot": np.concatenate(
            [r["block_ind_for_rot"] for r in rows]
        ).astype(np.int32),
    }
    shifts = np.stack([poses, offsets, offsets], axis=1).astype(np.int32)[..., None]
    return rot, shifts


def _user_fields(metadata, n_heavy):
    if {"key", "digest", "record", "metadata"}.intersection(metadata) or metadata.get(
        "n_heavy", n_heavy
    ) != n_heavy:
        raise ValueError("Metadata cannot replace tensor record fields")
    return {k: v for k, v in metadata.items() if k != "n_heavy"}


def _flat_row(row):
    # Older archives may duplicate user fields under "metadata". The record
    # header always owns the atom count, key, digest, and payload descriptor.
    fields = dict(row)
    nested = fields.pop("metadata", None)
    return {**nested, **fields} if isinstance(nested, Mapping) else fields


class BaseEnergyTensorStoreWriter:
    """Framework-neutral sharded writer for EnergyTensorStore archives."""

    def __init__(
        self,
        store_cls: type[BaseEnergyTensorStore],
        root: Path,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        shard_tag: str | None = None,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
        read_only: bool = False,
    ) -> None:
        self._store_cls = store_cls
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError("Invalid shard_index / shard_count")
        self.root = Path(root).resolve()
        self.shard_index = shard_index
        self.shard_count = shard_count
        self.read_only = read_only
        self.runtime_id = tensor_runtime_id() if runtime_id is None else str(runtime_id)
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
            bad = manifest_extra and any(
                k in ex and ex[k] != v for k, v in manifest_extra.items()
            )
            if ex.get("runtime_id") != self.runtime_id or bad:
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
                atomic_json(
                    ws_path,
                    {
                        "schema": TENSOR_STORE_SCHEMA,
                        "runtime_id": self.runtime_id,
                        **dict(manifest_extra or {}),
                    },
                )
        self._manifest_extra = dict(manifest_extra or {})
        self.parameters = self._store_cls._param_cls(self.runtime_id)
        tag = f"-{shard_tag}" if shard_tag else ""
        self._shard_param_path = (
            self.param_shards_dir
            / f"parameters{tag}-{shard_index}-of-{shard_count}.bin"
        )
        for suffix in self._store_cls._parameter_suffixes:
            path = self._shard_param_path.with_suffix(suffix)
            if path.is_file():
                loaded = self._store_cls._param_cls.load(
                    path, self.runtime_id, device="cpu"
                )
                self.parameters._tables.update(loaded._tables)
                break
        self._dirty_params = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.flush()

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.has(key)

    def flush(self) -> None:
        if self._dirty_params and not self.read_only:
            tmp = self._shard_param_path.with_suffix(".bin.tmp")
            self.parameters.save(tmp)
            _invalidate_seal(self.root)
            os.replace(tmp, self._shard_param_path)
            self._dirty_params = False

    def save_parameters(self) -> Path:
        if self.read_only:
            raise ValueError("Cannot write parameter shards on a read-only writer")
        self._dirty_params = True
        self.flush()
        return self._shard_param_path

    def lock(self, key: str):
        return lock_key(self.locks_dir, storage_digest(key))

    def _file(self, base: Path, digest: str, suffix: str) -> Path:
        return sharded_file(base, digest, f"{digest}{suffix}")

    def has(self, key: str) -> bool:
        d = storage_digest(key)
        return (
            self._file(self.rows_dir, d, ".json").is_file()
            and self._file(self.records_dir, d, ".bin").is_file()
        )

    def read_row(self, key: str, *, verify_sha256: bool = True) -> dict[str, Any]:
        d = storage_digest(key)
        rf = self._file(self.rows_dir, d, ".json")
        if not rf.is_file() or not self._file(self.records_dir, d, ".bin").is_file():
            raise FileNotFoundError(f"Prepared tensor record missing for {key!r}")
        row = json.loads(rf.read_text())
        verify_store_record(self.records_dir, row, d, check_sha=bool(verify_sha256))
        return _flat_row(row)

    def update_metadata(self, key: str, updates: Mapping[str, Any]) -> dict[str, Any]:
        if self.read_only:
            raise ValueError("Cannot update metadata on a read-only writer")
        d = storage_digest(key)
        with lock_key(self.locks_dir, d):
            row = self.read_row(key, verify_sha256=False)
            row.update(_user_fields(updates, row["n_heavy"]))
            _invalidate_seal(self.root)
            atomic_json(self._file(self.rows_dir, d, ".json"), row)
            return row

    def reusable_manifest(
        self, *, sqlite_threshold: int = DEFAULT_SQLITE_THRESHOLD
    ) -> dict[str, Any] | None:
        """Check a completed seal against the workspace and its parameter and index checksums.

        Finish all writes before inspecting or sealing a workspace. This check
        does not read individual record payloads.
        """
        if (self.root / ".unsealed").exists() or not (
            self.root / "manifest.json"
        ).is_file():
            return None
        return reusable_sealed_manifest(
            self.root,
            self.runtime_id,
            self.merge_parameters().nbytes,
            sqlite_threshold,
            self._manifest_extra,
        )

    def indexed_rows(
        self, keys: Collection[str], *, sqlite_threshold: int = DEFAULT_SQLITE_THRESHOLD
    ) -> Iterator[tuple[str, dict[str, Any]]] | None:
        """Return matching metadata from a verified seal, or None if it needs rebuilding.

        Missing keys are omitted. This checks the index, not the record contents.
        """
        manifest = self.reusable_manifest(sqlite_threshold=sqlite_threshold)
        if manifest is None:
            return None
        return _indexed_rows(self.root, manifest, keys)

    def merge_parameters(self, *, device: Any = None) -> Any:
        self.flush()
        merged = self._store_cls._merge_parameter_shards(self.root, self.runtime_id)
        return merged if device is None else merged.to(device)

    def to_store(
        self,
        keys: Sequence[str],
        parameters: Any = None,
        *,
        dtype: Any = None,
        device: Any = None,
    ) -> Any:
        active = self.parameters if parameters is None else parameters
        target = active.device if device is None else active._resolve_device(device)
        if active.device != target:
            active = active.to(target)
        rows_map, bounds_map = {}, {}
        for k in dict.fromkeys(str(x) for x in keys):
            row = self.read_row(k, verify_sha256=False)
            rows_map[k] = row
            rdir = self._file(self.records_dir, storage_digest(k), ".bin").parent
            plan = self._store_cls._plan_cls._load_plan(
                rdir, row["record"], self.runtime_id, device=target
            )
            bounds_map[k] = plan.bind(active, dtype=dtype, device=target)
        return self._store_cls.from_bound(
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
        device: Any = None,
    ) -> dict[str, Any]:
        pose = self._store_cls._plan_cls._pose_from_file(path, device)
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
        if self.read_only or not isinstance(key, str) or not key:
            raise ValueError(
                "Writable EnergyTensorStore writer and non-empty string key required"
            )
        digest = storage_digest(key)
        rec_path = self.records_dir / digest[:2] / f"{digest}.bin"
        with lock_key(self.locks_dir, digest):
            if not overwrite and self.has(key):
                existing = self.read_row(key, verify_sha256=True)
                if existing.get("key", key) != key:
                    raise ValueError(f"Key digest collision for {key!r}")
                return existing
            prev_n = len(self.parameters._tables)
            plan = self._store_cls._plan_cls.from_pose(
                pose_stack,
                self.parameters,
                source_heavy_to_packed,
                scorer,
                orientation_score,
                optimize_hydrogens=optimize_hydrogens,
            )
            n_heavy = len(plan._state["leaf"]["source"])
            meta = _user_fields(metadata or {}, n_heavy)
            rec_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_rec = rec_path.with_suffix(".bin.tmp")
            spec = plan.save(tmp_rec)
            _invalidate_seal(self.root)
            os.replace(tmp_rec, rec_path)
            spec["file"] = rec_path.name
            rid = str(record_id) if record_id is not None else str(meta.get("id", key))
            row = {
                **meta,
                "key": key,
                "id": rid,
                "digest": digest,
                "n_heavy": n_heavy,
                "record": spec,
            }
            atomic_json(self._file(self.rows_dir, digest, ".json"), row)
            if (
                len(self.parameters._tables) != prev_n
                or not self._shard_param_path.is_file()
            ):
                self._dirty_params = True
                self.flush()
            return row


def _pack_static_batch(build, device, refs):
    # The caller owns the plans throughout the lookup. The cache must not pin them.
    data = pack_rotamer_layouts([r()._rot_np for r in refs])
    return build(data, device)


class BaseEnergyTensorStore:
    """Framework-neutral sharded EnergyTensorStore base (LRU + async prefetch)."""

    _plan_cls: Any
    _param_cls: Any

    @classmethod
    def open(cls, root: str | Path, **kwargs: Any) -> Self:
        return cls(root, **kwargs)

    _parameter_suffixes = (".bin",)
    _resident = False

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
        score_dtype = self._resolve_score_dtype(dtype)
        target_dev = self._param_cls._resolve_device(device)
        self.root = Path(root).resolve()
        self.records_root = (
            rec_sub if (rec_sub := self.root / "records").is_dir() else self.root
        )
        if (self.root / ".unsealed").exists():
            raise ValueError(
                "Tensor workspace changed after sealing. Call seal() again."
            )
        if not (mf_path := self.root / "manifest.json").is_file():
            raise FileNotFoundError(
                f"Sealed manifest.json missing under {self.root}; call seal()"
            )
        manifest = json.loads(mf_path.read_text())
        expected_rid = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if manifest.get("schema") != TENSOR_STORE_SCHEMA:
            raise ValueError("Unsupported EnergyTensorStore schema")
        if manifest.get("runtime_id") != expected_rid:
            raise ValueError(
                "EnergyTensorStore runtime_id differs from current runtime"
            )
        pspec = manifest.get("parameters", {})
        pfile = str(pspec.get("file", "parameters.bin"))
        ppath = (self.root / pfile).resolve()
        if ppath.parent != self.root or not matches_file_spec(
            ppath, pspec, max_bytes=max_parameter_bytes
        ):
            raise ValueError(f"Shared {pfile} missing, oversized, or checksum differs")
        params = self._param_cls.load(
            ppath,
            expected_rid,
            device=target_dev,
            max_bytes=max_parameter_bytes,
            _verify_keys=False,
        )
        self._prepare_parameters(params, score_dtype)
        if params.nbytes > max_parameter_bytes:
            raise ValueError("Shared parameters exceed max_parameter_bytes")

        if "rows_sqlite" in manifest:
            rs = manifest["rows_sqlite"]
            db = (self.root / str(rs["file"])).resolve()
            if not (db.is_relative_to(self.root) and matches_file_spec(db, rs)):
                raise ValueError("Tensor row SQLite index missing or checksum differs")
            rows: Mapping[str, dict[str, Any]] = SqliteRowMap(
                db, expected_count=int(rs["count"])
            )
        else:
            rows = manifest["rows"]
        self._configure_common(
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

    def _configure_common(
        self,
        manifest: dict[str, Any],
        runtime_id: str,
        score_dtype: Any,
        device: Any,
        parameters: Any,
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
            lambda rid: tuple(k for k, v in rows.items() if v.get("id") == rid)
        )
        self.max_cached_gpu_bytes, self.max_batch_bytes, self.max_parameter_bytes = (
            budgets
        )
        self.prefetch_workers, self.cuda_streams = prefetch_workers, cuda_streams
        self._gpu_cache: OrderedDict[str, tuple[int, Any, int]] = OrderedDict()
        self._cached_gpu_bytes = self._prefetched_bytes = self._loads = 0
        self._cache_hits = self._cache_misses = self._cache_evictions = 0
        self._prefetch_batches = self._prefetch_hits = 0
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
        self._packed_batches = lru_cache(
            maxsize=256 if self.max_cached_gpu_bytes else 0
        )(_pack_static_batch)
        self._init_backend_streams()

    def _pack_batch(self, build: Callable, plans: Sequence[Any]) -> Any:
        # Object addresses can be reused as plans leave the LRU. Weak keys
        # distinguish the replacement and do not retain the original plan.
        return self._packed_batches(build, self.device, tuple(map(ref, plans)))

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
        """Allow a frontend to stage derived parameter tables before concurrent reads."""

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
    def _merge_parameter_shards(cls, root: Path, expected_rid: str) -> Any:
        # A migrated binary shard takes precedence over its old Torch copy.
        paths: dict[Path, Path] = {}
        for suffix in cls._parameter_suffixes:
            base = root / f"parameters{suffix}"
            if base.is_file():
                paths.setdefault(base.with_suffix(""), base)
            for shard in (root / "parameter_shards").glob(f"parameters*{suffix}"):
                paths.setdefault(shard.with_suffix(""), shard)
        if not paths:
            raise FileNotFoundError(f"No parameter shards found under {root}")
        merged = cls._param_cls(expected_rid)
        for path in sorted(paths.values()):
            loaded = cls._param_cls.load(path, expected_rid, device="cpu")
            merged._tables.update(loaded._tables)
        return merged

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, key: object) -> bool:
        return key in self.rows

    def to(self, device: Device) -> Self:
        if self._resident:
            raise ValueError("Bind in-memory plans on the requested device first")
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
        row_validator: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Seal the store and run any supplied row validator even on index reuse."""
        sroot = Path(root).resolve()
        records_dir, rows_dir = sroot / "records", sroot / "rows"
        rid = tensor_runtime_id() if runtime_id is None else str(runtime_id)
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
        merged = cls._merge_parameter_shards(sroot, rid)
        reused = reusable_sealed_manifest(
            sroot, rid, merged.nbytes, sqlite_threshold, extra
        )
        if reused is not None:
            if row_validator is not None:
                for key, row in _indexed_rows(sroot, reused):
                    row_validator(key, row)
            return reused

        by_digest = {
            p.stem: p
            for pat in ("*.json", "*/*.json")
            for p in (rows_dir.glob(pat) if rows_dir.is_dir() else ())
            if _is_row_file(p.name)
        }
        if not (row_files := [by_digest[k] for k in sorted(by_digest)]):
            raise FileNotFoundError(f"No prepared row files found under {rows_dir}")

        ppath, tmp_p = sroot / "parameters.bin", sroot / "parameters.bin.tmp"
        merged.save(tmp_p)
        _invalidate_seal(sroot)
        os.replace(tmp_p, ppath)
        check_sha = len(row_files) <= sqlite_threshold

        def iter_validated() -> Iterator[tuple[str, dict[str, Any]]]:
            seen: set[str] = set()
            for rf in row_files:
                row = _flat_row(json.loads(rf.read_text()))
                if (ukey := str(row.get("key", rf.stem))) in seen:
                    raise ValueError(f"Duplicate structure key {ukey!r} while sealing")
                seen.add(ukey)
                if row_validator is not None:
                    row_validator(ukey, row)
                verify_store_record(records_dir, row, rf.stem, check_sha=check_sha)
                yield ukey, row

        manifest: dict[str, Any] = {
            **extra,
            "schema": TENSOR_STORE_SCHEMA,
            "runtime_id": rid,
            "parameters": {
                "file": ppath.name,
                "bytes": ppath.stat().st_size,
                "nbytes": merged.nbytes,
                "sha256": sha256_file(ppath),
            },
        }
        if len(row_files) > sqlite_threshold:
            manifest["rows_sqlite"] = write_sqlite_index(sroot, iter_validated())
        else:
            manifest["rows"] = dict(iter_validated())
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
        items = discover_structure_files(files)
        with cls._prepare_shard(
            root, shard_index, shard_count, runtime_id, seal
        ) as writer:
            for key, path in islice(items, shard_index, None, shard_count):
                writer.add_file(
                    key,
                    path,
                    device=device,
                    optimize_hydrogens=optimize_hydrogens,
                    overwrite=overwrite,
                )
        return writer.root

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
        if not items:
            raise ValueError("pose_stacks must be non-empty")
        _check_structure_keys(items)
        with cls._prepare_shard(
            root, shard_index, shard_count, runtime_id, seal
        ) as writer:
            for key, pose in islice(items, shard_index, None, shard_count):
                writer.add_pose(
                    key,
                    pose,
                    optimize_hydrogens=optimize_hydrogens,
                    overwrite=overwrite,
                )
        return writer.root

    @classmethod
    @contextmanager
    def _prepare_shard(cls, root, shard_index, shard_count, runtime_id, seal):
        if seal and shard_count != 1:
            raise ValueError(
                "Pass seal=False when shard_count > 1, then call seal(root) once"
            )
        with cls.writer(
            root,
            shard_index=shard_index,
            shard_count=shard_count,
            runtime_id=runtime_id,
        ) as writer:
            yield writer
        if seal:
            cls.seal(writer.root, runtime_id=runtime_id)

    @classmethod
    def from_bound(
        cls,
        rows: Mapping[str, dict[str, Any]],
        bounds: Mapping[str, BaseBoundCoordinates],
        *,
        runtime_id: str | None = None,
        manifest_extra: Mapping[str, Any] | None = None,
        device: Any = None,
    ) -> Self:
        """Reuse in-memory scorers that share a device and scoring dtype."""
        rid = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        inst = cls.__new__(cls)
        # Bound plans are the source of truth. There is no backing directory.
        inst._resident = True
        if rows.keys() != bounds.keys():
            raise ValueError("Expected one bound plan per row")
        sample = next(iter(bounds.values()), None)
        if device is None and sample is not None:
            device = sample.source_heavy_to_packed.device
        resolved = cls._param_cls._resolve_device(device)
        dtype = cls._resolve_score_dtype(getattr(sample, "_score_dtype", None))
        sizes = {}
        for key, bound in bounds.items():
            if (
                bound.source_heavy_to_packed.device != resolved
                or bound._score_dtype != dtype
            ):
                raise ValueError("Bound plans must share a device and scoring dtype")
            record = rows[key].get("record", {})
            sizes[key] = max(int(record.get("decoded_bytes", 1)), 1)
        params = cls._param_cls(rid)
        params.device, params._sealed = resolved, True
        rows_copy = {str(k): dict(v) for k, v in rows.items()}
        budget = max(sum(sizes.values()) * 4, 64 * 2**20)
        inst._configure_common(
            {
                **dict(manifest_extra or {}),
                "schema": TENSOR_STORE_SCHEMA,
                "runtime_id": rid,
            },
            rid,
            dtype,
            resolved,
            params,
            rows_copy,
            (budget, budget, budget),
            0,
            4,
        )
        inst._loads = len(bounds)
        for k, b in bounds.items():
            inst._gpu_cache[k] = (sizes[k], b, inst._bound_version(b))
        inst._cached_gpu_bytes = sum(sizes.values())
        return inst

    def metadata(self, key: str) -> dict[str, Any]:
        return _flat_row(self.rows[key])

    def keys_for_id(self, record_id: str) -> tuple[str, ...]:
        if isinstance(self.rows, SqliteRowMap):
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
                self.parameters.nbytes if self._is_gpu_device() else 0
            ),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_evictions": self._cache_evictions,
            "loads": self._loads,
            "prefetch_batches": self._prefetch_batches,
            "prefetch_hits": self._prefetch_hits,
        }

    def clear_cache(self) -> None:
        self._packed_batches.cache_clear()
        if not self._resident:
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
        if self._resident:
            self._gpu_cache.clear()
            self._cached_gpu_bytes = 0
        self.clear_cache()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        if isinstance(self.rows, SqliteRowMap):
            self.rows.close()

    def _record_dir(self, key: str, row: Mapping[str, Any]) -> Path:
        return sharded_file(
            self.records_root,
            str(row.get("digest") or storage_digest(key)),
            str(row["record"]["file"]),
        ).parent

    def _entry_gpu_bytes(self, bound: Any, row: Mapping[str, Any]) -> int:
        declared = int(row.get("record", {}).get("decoded_bytes", 0))
        return (
            max(int(fn()), declared)
            if callable(fn := getattr(bound, "_owned_gpu_bytes", None))
            else declared
        )

    def _bind_plan(self, key: str, plan: Any) -> Any:
        row = self.rows[key]
        bound = plan.bind(self.parameters, dtype=self.score_dtype)
        if "n_heavy" in row and bound.n_heavy != int(row["n_heavy"]):
            raise ValueError(f"Tensor record heavy-atom count mismatch for {key!r}")
        if self.parameters.nbytes > self.max_parameter_bytes:
            raise ValueError(
                "Shared parameters including float64 tables exceed max_parameter_bytes"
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
        self._gpu_cache[key] = (ebytes, bound, self._bound_version(bound))
        self._cached_gpu_bytes += ebytes

    def _batch_sizes(self, keys: Sequence[str]) -> dict[str, int]:
        sizes = {}
        total = 0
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

    def prefetch(self, keys: Sequence[str]) -> None:
        """Stage missing plans asynchronously. Call before the model forward pass."""
        if self._executor is None or isinstance(keys, str):
            return
        # A warm request needs no row reads, budget calculation or new futures.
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
            # Speculation is optional. acquire_batch reports errors to the caller.
            return
        needed = {k: n for k, n in sizes.items() if k not in self._gpu_cache}
        if not needed:
            return
        evicted: list[Future] = []
        with self._prefetch_lock:
            # Count overlapping futures only once. All requested rows together
            # fit, so evicting older, unrequested keys always makes enough room.
            extra = sum(n for k, n in needed.items() if k not in self._prefetched)
            if self._prefetched_bytes + extra > self.max_batch_bytes:
                for key in tuple(self._prefetched):
                    if key in needed:
                        continue
                    size, future = self._prefetched.pop(key)
                    self._prefetched_bytes -= size
                    evicted.append(future)
                    if self._prefetched_bytes + extra <= self.max_batch_bytes:
                        break
            submitted = False
            for key, size in needed.items():
                if key in self._prefetched:
                    self._prefetched.move_to_end(key)
                else:
                    self._prefetched[key] = (
                        size,
                        self._executor.submit(self._load_plan_worker, key),
                    )
                    self._prefetched_bytes += size
                    submitted = True
            self._prefetch_batches += int(submitted)
        for future in evicted:
            future.cancel()

    def prefetch_loader(
        self,
        loader: Iterable[Any],
        batch_keys: Callable[[Any], Sequence[str]] | str | None = None,
        *,
        by_id: bool = False,
    ) -> Iterator[Any]:
        """Yield batches unchanged while prefetching plans for the following batch."""
        it = iter(loader)
        try:
            current = next(it)
        except StopIteration:
            return

        def extract(batch: Any) -> tuple[str, ...]:
            return extract_loader_keys(
                batch, batch_keys, by_id=by_id, keys_for_id=self.keys_for_id
            )

        self.prefetch(extract(current))
        for upcoming in it:
            up_keys = extract(upcoming)
            # Even a completed future occupies the budget until acquired.
            # Let acquisition claim this batch before scheduling the next one.
            self._deferred_keys = up_keys
            try:
                yield current
            finally:
                pending = self._deferred_keys is up_keys
                if pending:
                    self._deferred_keys = None
            if pending:
                self.prefetch(up_keys)
            current = upcoming
        self._deferred_keys = None
        yield current

    def _acquire_missing_plans(self, unique: Collection[str]) -> dict[str, Any]:
        staged = {k: b for k in unique if (b := self._cache_lookup(k)) is not None}
        missing = [k for k in unique if k not in staged]
        self._cache_misses += len(missing)
        futures = {}
        if missing:
            with self._prefetch_lock:
                for key in missing:
                    if (item := self._prefetched.pop(key, None)) is not None:
                        self._prefetched_bytes -= item[0]
                        futures[key] = item[1]
            self._prefetch_hits += len(futures)
            if self._executor and len(missing) - len(futures) > 1:
                for k in missing:
                    if k not in futures:
                        futures[k] = self._executor.submit(self._load_plan_worker, k)
        for k in missing:
            if k in futures:
                plan, ev = futures[k].result()
                if ev is not None:
                    self._wait_worker_event(ev)
            else:
                plan = self._load_sync(k)
            staged[k] = bound = self._bind_plan(k, plan)
            self._cache_insert(k, bound, unique)
        # Submit lookahead after admission so overlapping keys hit the cache.
        if (deferred := self._deferred_keys) is not None:
            self._deferred_keys = None
            self.prefetch(deferred)
        return staged

    def acquire_batch(self, keys: Sequence[str]) -> dict[str, Any]:
        if isinstance(keys, str):
            raise TypeError("Pass a sequence of keys to acquire_batch")
        if self._resident:
            staged = {}
            for key in map(str, keys):
                if key in staged:
                    continue
                _, bound, version = self._gpu_cache[key]
                if self._bound_version(bound) != version:
                    raise ValueError(f"Bound atom mapping changed for {key!r}")
                staged[key] = bound
            self._cache_hits += len(staged)
            return staged
        sizes = self._batch_sizes(keys)
        return self._acquire_missing_plans(sizes) if sizes else {}

    def __getitem__(self, key: str) -> Any:
        staged = self.acquire_batch((str(key),))[str(key)]
        return staged.fork() if self.max_cached_gpu_bytes > 0 else staged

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
        return self.acquire_batch((str(key),))[str(key)].score(
            heavy_coords, seed=seed, sum_terms=sum_terms, apply_weights=apply_weights
        )

    def _normalize_methyl(self, keys, bounds, heavies, plans):
        """Cache host rows per bound plan, then resolve live signs in one batch."""
        from tmol_core.io.methyl_branches import _branch_rows, _packed_indices, _relabel
        from tmol_core.runtime import backend_for_array

        be = backend_for_array(heavies[0])
        unique = dict(zip(keys, bounds, strict=True))
        cached = {k: b._methyl for k, b in unique.items() if plans[k]}
        if not cached:
            return heavies
        missing = [k for k, v in cached.items() if v is None or v[0] != plans[k]]
        if missing:
            # One download, even for an uncached batch. Aliased keys can have
            # different naming conventions, so retain each result for this call.
            mappings = [unique[k].source_heavy_to_packed for k in missing]
            flat = be.to_numpy(be.concatenate(mappings))
            start = 0
            for key, mapping in zip(missing, mappings, strict=True):
                plan = tuple(plans[key])
                packed = _packed_indices(flat[start : start + len(mapping)])
                rows = _branch_rows(packed, plan)
                indices = np.array(
                    [r + [p.desired_sign] for r, p in zip(rows, plan, strict=True)],
                    dtype=np.int64,
                ).reshape(-1, 5)
                cached[key] = unique[key]._methyl = (plan, indices)
                start += len(mapping)

        counts = [len(h) for h in heavies]
        table = np.concatenate([cached[k][1] for k in keys if k in cached])
        start = offset = 0
        for key, count in zip(keys, counts, strict=True):
            if key in cached:
                end = start + len(cached[key][1])
                table[start:end, :4] += offset
                start = end
            offset += count
        indices = be.from_numpy(table, device=self.device, dtype=be.idx_dtype)
        coords = be.concatenate(heavies)
        order = be.arange(len(coords), device=self.device, dtype=be.idx_dtype)
        result, _ = _relabel(coords, indices[:, :4], indices[:, 4], order)
        return [
            be.cast(x, h.dtype)
            for x, h in zip(self._split_heavy(result, counts), heavies, strict=True)
        ]

    def score_batch(
        self,
        keys: Sequence[str],
        heavy_coords: Sequence[Array] | Array,
        seed: int | Sequence[int] = 0,
        *,
        methyl_branches: Mapping[str, tuple[MethylBranch, ...]] | None = None,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> Array:
        """Score in key order, optionally normalizing VAL/LEU labels.

        Pass float32 or float64 coordinates in angstroms as [n_heavy, 3] per key
        or [batch, max_n_heavy, 3] with ignored trailing padding. Returns [batch]
        or [batch, n_score_types] when sum_terms=False. JAX uses eager execution.
        """
        if isinstance(keys, str):
            raise TypeError(
                "Pass a key sequence to score_batch, or use store.score(key, coords)"
            )
        if not (key_list := [str(k) for k in keys]):
            raise ValueError("keys must be non-empty")
        is_padded_array = hasattr(heavy_coords, "ndim")
        if is_padded_array:
            if heavy_coords.ndim != 3 or heavy_coords.shape[::2] != (len(key_list), 3):
                raise ValueError(
                    "Padded heavy_coords must have shape [batch, max_n_heavy, 3]"
                )
        elif len(heavy_coords) != len(key_list):
            raise ValueError("heavy_coords length must match keys length")
        if isinstance(seed, np.ndarray):
            seed = seed.tolist()
        if isinstance(seed, Sequence):
            if len(seed) != len(key_list):
                raise ValueError("Per-pose seed sequence must match keys length")
            seeds = [int(s) for s in seed]
        else:
            seeds = [int(seed)] * len(key_list)
        staged = self.acquire_batch(key_list)
        bounds = [staged[k] for k in key_list]
        heavies = [
            b.heavy_coords(c[: b.n_heavy] if is_padded_array else c)
            for b, c in zip(bounds, heavy_coords, strict=True)
        ]
        if methyl_branches:
            heavies = self._normalize_methyl(key_list, bounds, heavies, methyl_branches)
        return self._evaluate_batch(
            key_list,
            bounds,
            heavies,
            seeds,
            sum_terms=sum_terms,
            apply_weights=apply_weights,
        )

    __call__ = score_batch
