"""Portable score arguments and topology for whole poses and rotamers."""

from __future__ import annotations

from typing import Any

import numpy as np

from tmol_core.scoring.channels import (
    MOVABLE_BLOCK_TERMS,
    NATIVE_SCORES,
    RESIDUE_SCORES,
    TERM_CHANNELS,
    TERM_KEY_BY_NAME,
)
from tmol_core.scoring.na_torsion_params import (
    NA_NATIVE_PARAMETER_FIELDS,
    NA_SCALAR_ATTRIBUTE_FIELDS,
)

TENSOR_SCORE_SCHEMA = "tmol.tensor-scoring.v2"
_TABLE_CHUNK = 256 * 1024
_DEDUP_INLINE_BYTES = 64


def _same_table(a: np.ndarray, b: np.ndarray) -> bool:
    """Compare exact bytes, including NaN payloads and signed zeros."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a is b:
        return True
    # Bound the comparison buffer for multi-megabyte rotamer tables.
    left, right = a.ravel().view(np.uint8), b.ravel().view(np.uint8)
    chunk = _TABLE_CHUNK
    return all(
        np.array_equal(left[i : i + chunk], right[i : i + chunk])
        for i in range(0, left.size, chunk)
    )


def _array_dedup_lookup(
    small_index: dict[tuple[Any, tuple[int, ...], bytes], Any],
    large_buckets: dict[tuple[Any, ...], list[tuple[np.ndarray, Any]]],
    data: np.ndarray,
    kind: Any,
) -> tuple[Any | None, tuple[Any, ...], bool]:
    """Exact byte-identity lookup without hashing multi-megabyte tables."""
    if data.nbytes <= _DEDUP_INLINE_BYTES:
        key = (kind, data.shape, data.tobytes())
        return small_index.get(key), key, True
    raw = data.ravel().view(np.uint8)
    mid = (raw.size - 16) // 2
    bucket_key = (
        kind,
        data.shape,
        raw[:16].tobytes(),
        raw[mid : mid + 16].tobytes(),
        raw[-16:].tobytes(),
    )
    bucket = large_buckets.get(bucket_key)
    if bucket is not None:
        for prev, idx in bucket:
            if _same_table(data, prev):
                return idx, bucket_key, False
    return None, bucket_key, False


# Both records start with a presence flag and seven topology arrays, then
# the native parameter tables and scalar attributes.
NA_PARAMETER_SLOTS = range(8, 8 + len(NA_NATIVE_PARAMETER_FIELDS))
_NA_ARGUMENT_COUNT = NA_PARAMETER_SLOTS.stop + len(NA_SCALAR_ATTRIBUTE_FIELDS)


def _check_na_arguments(count):
    if count != _NA_ARGUMENT_COUNT:
        raise ValueError(
            "Incompatible NaTorsion tensor layout. Rebuild the tensor store."
        )


# Global tables and additional palette tables by argument layout. Terms using
# an existing layout inherit its sharing policy, including new pair potentials.
_SHARED_SLOTS = {
    "backbone_torsion": (range(9, 13), range(2, 9)),
    "elec": ((9,), range(2, 9)),
    "hbond": (range(18, 21), range(3, 18)),
    "ljlk": ((8, 9), range(2, 8)),
    "lk_ball": ((16, 17, 18, 19, 27), (*range(1, 16), *range(22, 27))),
}


def _term_key(name):
    key = TERM_KEY_BY_NAME.get(name)
    if key in NATIVE_SCORES or key in RESIDUE_SCORES or key == "na_torsion":
        return key
    raise ValueError(f"Unsupported score kernel: {name}")


def _shared_slots(key: str, count: int, share_blocks: bool) -> frozenset[int]:
    """Indices into the on-disk argument list, shared by both exporters."""
    if key == "na_torsion":
        _check_na_arguments(count)
        return frozenset(NA_PARAMETER_SLOTS)
    if key in RESIDUE_SCORES:
        return frozenset((2,)) if share_blocks else frozenset()
    spec = NATIVE_SCORES[key]
    if spec.family in ("bonded", "connection", "dunbrack"):
        # All tables following the pose connections can share a palette.
        if share_blocks:
            return frozenset(range(1, count))
        return frozenset(range(2, 20)) if spec.family == "dunbrack" else frozenset()
    global_args, block_args = _SHARED_SLOTS.get(
        spec.pair_layout or spec.family, ((), ())
    )
    return frozenset((*global_args, *block_args) if share_blocks else global_args)


def score_term_class(base, name):
    """Resolve a saved name through the same factory as a live score function."""
    return base._registered_term_class(_term_key(name))


def term_channel_count(term):
    return term["shape"][0] if term["zero"] else term["n_score_types"]


def score_topology(terms, decode):
    """Find the shared connection and neighbor tables in either backend's record."""
    conn = sep = None
    for term in terms:
        spec = NATIVE_SCORES.get(_term_key(term["name"]))
        if term["zero"] or spec is None:
            continue
        args = term["arguments"]
        if conn is None and spec.family != "atom_pair":
            conn = args[spec.connection_index]
        if sep is None and spec.pair_layout:
            start = {"lk_ball": 20, "hbond": 1}.get(spec.pair_layout, 0)
            sep = args[start : start + 2]
    if conn is not None:
        return decode(conn).shape[2], conn, sep
    return (decode(sep[1]).shape[3] if sep else 0), None, sep


class ScoreRecord:
    """Encode a scorer using one table of local tensors and shared parameter keys."""

    def __init__(self, parameters, *, rotamers, share_blocks):
        self.parameters = parameters
        self.rotamers = rotamers
        self.share_blocks = share_blocks
        # Different term wrappers can refer to the same arrays. Deduplicate
        # them within this pose and keep the short local keys on disk.
        self._local_small: dict[tuple[Any, tuple[int, ...], bytes], str] = {}
        self._local_large: dict[tuple[Any, ...], list[tuple[np.ndarray, str]]] = {}
        self._local_tensors: dict[str, Any] = {}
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
            name = term["name"]
            key = _term_key(name)
            width = len(TERM_CHANNELS[key])
            if term_channel_count(term) != width:
                raise ValueError(f"{name} requires {width} score channels")
            if key == "na_torsion" and not term["zero"]:
                _check_na_arguments(len(term["arguments"]))

    def _add_local(self, value) -> str:
        arr = self.parameters._to_numpy(value)
        if arr is None:
            raise ValueError("Unsupported shared scoring tensor")
        data = np.asarray(arr, order="C")
        found, dedup_key, is_small = _array_dedup_lookup(
            self._local_small, self._local_large, data, data.dtype
        )
        if found is not None:
            return found
        key = str(len(self._local_tensors))
        owned = data.copy()
        if is_small:
            self._local_small[dedup_key] = key
        else:
            self._local_large.setdefault(dedup_key, []).append((owned, key))
        self._local_tensors[key] = self.parameters._table(owned, self.parameters.device)
        return key

    def _encode(self, value, shared=False, *, slot=None):
        if type(value) in (int, float, bool, type(None)):
            return ("scalar", value)
        if shared:
            return ("shared", self.parameters._add(value, slot))
        # Multiple terms use the very same topology tensors. Keep each source
        # alive until export finishes so its id cannot be reused.
        if (cached := self._local_refs.get(id(value))) is not None:
            return cached[1]
        key = self._add_local(value)
        ref = ("local", key)
        self._local_refs[id(value)] = (value, ref)
        return ref

    def term(self, name, channels, common, args, cutoff, n_atoms):
        # A pose's trailing mobility mask is local even for a shared palette.
        key = _term_key(name)
        count = len(args) - int(not self.rotamers and key in MOVABLE_BLOCK_TERMS)
        shared = _shared_slots(key, count, self.share_blocks)
        entry = {
            "name": name,
            "zero": False,
            "n_score_types": channels,
            "common": tuple(self._encode(p) for p in common),
            "arguments": tuple(
                self._encode(p, i in shared, slot=(name, i)) for i, p in enumerate(args)
            ),
            "cutoff": cutoff,
        }
        if not self.rotamers:
            entry["n_atoms"] = self._encode(
                n_atoms, self.share_blocks, slot=("_n_atoms", name)
            )
        return entry

    def finish(self, shape, terms, weights):
        return {
            "schema": TENSOR_SCORE_SCHEMA,
            "kind": "plan",
            "rotamers": self.rotamers,
            "runtime_id": self.parameters.runtime_id,
            "coordinate_shape": tuple(shape),
            "terms": terms,
            "weights": self._encode(weights, True),
            "tensors": self._local_tensors,
        }
