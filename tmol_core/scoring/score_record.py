"""Portable score arguments and topology for whole poses and rotamers."""

from tmol_core.scoring.channels import (
    MOVABLE_BLOCK_TERMS,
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

TENSOR_SCORE_SCHEMA = "tmol.tensor-scoring.v1"

# Both records start with a presence flag and seven topology arrays, then
# the native parameter tables and scalar attributes.
NA_PARAMETER_SLOTS = range(8, 8 + len(NA_NATIVE_PARAMETER_FIELDS))
_NA_ARGUMENT_COUNT = NA_PARAMETER_SLOTS.stop + len(NA_SCALAR_ATTRIBUTE_FIELDS)


def _check_na_arguments(count):
    if count != _NA_ARGUMENT_COUNT:
        raise ValueError(
            "Incompatible NaTorsion tensor layout. Rebuild the tensor store."
        )


_NATIVE_BY_NAME = {term_name(key): spec for key, spec in NATIVE_SCORES.items()}
PAIR_LAYOUT = {term_name(key): layout for key, layout in PAIR_LAYOUTS.items()}
RESIDUE_NAMES = frozenset(map(term_name, RESIDUE_SCORES))
MOVABLE_NAMES = frozenset(map(term_name, MOVABLE_BLOCK_TERMS))

# Global tables and additional palette tables by argument layout. Terms using
# an existing layout inherit its sharing policy, including new pair potentials.
_SHARED_SLOTS = {
    "backbone_torsion": (range(9, 13), range(2, 9)),
    "elec": ((9,), range(2, 9)),
    "hbond": (range(18, 21), range(3, 18)),
    "ljlk": ((10, 11), range(2, 10)),
    "lk_ball": ((16, 17, 18, 19, 27), (*range(1, 16), *range(22, 27))),
}


def shared_score_arguments(name: str, count: int, share_blocks: bool) -> frozenset[int]:
    """Indices into the on-disk argument list, shared by both exporters."""
    if name == "NaTorsion":
        _check_na_arguments(count)
        return frozenset(NA_PARAMETER_SLOTS)
    if name in RESIDUE_NAMES:
        return frozenset((2,)) if share_blocks else frozenset()
    spec = _NATIVE_BY_NAME.get(name)
    if spec is None:
        return frozenset()
    if spec.family in ("bonded", "connection", "dunbrack"):
        # All tables following the pose connections can share a palette.
        if share_blocks:
            return frozenset(range(1 + spec.block_type_prefix, count))
        return frozenset(range(2, 20)) if spec.family == "dunbrack" else frozenset()
    global_args, block_args = _SHARED_SLOTS.get(
        spec.pair_layout or spec.family, ((), ())
    )
    return frozenset((*global_args, *block_args) if share_blocks else global_args)


def score_term_classes(module, keys=(*NATIVE_SCORES, *RESIDUE_SCORES, "na_torsion")):
    """Resolve portable term names against the selected frontend's registry."""
    return {term_name(k): getattr(module, TERM_CLASSES[k]) for k in keys}


def score_topology(terms, decode):
    """Find the shared connection and neighbor tables in either backend's record."""
    conn = sep = None
    for term in terms:
        spec = _NATIVE_BY_NAME.get(term["name"])
        if term["zero"] or spec is None:
            continue
        args = term["arguments"]
        if conn is None and spec.family != "atom_pair":
            conn = args[int(spec.block_type_prefix)]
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

    def _encode(self, value, shared=False, *, slot=None):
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

    def term(self, name, channels, common, args, cutoff, n_atoms):
        # A pose's trailing mobility mask is local even for a shared palette.
        count = len(args) - int(not self.rotamers and name in MOVABLE_NAMES)
        shared = shared_score_arguments(name, count, self.share_blocks)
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
            entry["n_atoms"] = self._encode(n_atoms, self.share_blocks)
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
            "tensors": self.local,
        }
