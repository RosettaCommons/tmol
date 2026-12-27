import copy
from collections import OrderedDict
from enum import IntEnum
import typing
from typing import Dict, List, Mapping, NewType, Optional, Sequence, Set, Tuple, Union
import weakref

import attr
import cattr
from frozendict import frozendict
import numpy
from scipy.sparse import csr_matrix

from tmol_core.chemical import RawResidueType, _l_base_name  # noqa: F401
from tmol_core.chemical.all_bonds import _bonds_and_bond_ranges
from tmol_core.chemical.constants import (
    MAX_PATHS_FROM_CONNECTION,
    MAX_SIG_BOND_SEPARATION,
)
from tmol_core.chemical.ideal_coords import (
    _build_coords_from_icoors,
    _build_coords_from_icoors_batch,
)
from tmol_core.weak_identity_cache import WeakIdentityLRU

AtomIndex = NewType("AtomIndex", int)
ConnectionIndex = NewType("ConnectionIndex", int)
BondCount = NewType("BondCount", int)


class BondType(IntEnum):
    """Supported covalent bond orders for residue-type topology."""

    SINGLE = 1
    DOUBLE = 2
    TRIPLE = 3
    AROMATIC = 4


BOND_TYPE_FROM_STR = {
    "SINGLE": BondType.SINGLE,
    "DOUBLE": BondType.DOUBLE,
    "TRIPLE": BondType.TRIPLE,
    "AROMATIC": BondType.AROMATIC,
}


def _bond_type(value):
    """Resolve a declared symbolic or numeric bond order without inventing one."""
    try:
        return BOND_TYPE_FROM_STR[value] if isinstance(value, str) else BondType(value)
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"Unsupported declared bond order: {value!r}") from error


# As of cattr 24.1.0, more types must be explicitly registered for cattr.structure.
cattr.register_structure_hook(numpy.dtype, lambda d, _: numpy.dtype(d))
cattr.register_structure_hook(numpy.ndarray, lambda d, _: numpy.array(d))

UnresolvedAtomID = Tuple[AtomIndex, ConnectionIndex, BondCount]
uaid_t = numpy.dtype(
    [
        ("atom_id", numpy.int32),
        ("conn_id", numpy.int32),
        ("n_bonds_from_conn", numpy.int32),
    ]
)

ResName3 = typing.NewType("ResName3", str)
IcoorIndex = NewType("AtomIndex", int)

_ONE_LETTER_CODE = dict(
    zip(
        "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
        "ACDEFGHIKLMNPQRSTVWY",
    )
)
_THREE_LETTER_CODE = {one: three for three, one in _ONE_LETTER_CODE.items()}
_TWO_LETTER_ELEMENTS = frozenset(("FE", "MG", "CL", "ZN", "NA", "CU"))


def _three2one(three: str) -> Union[str, None]:
    """Return the one-letter amino acid code for a three-letter code, or None."""
    return _ONE_LETTER_CODE.get(three)


def _one2three(one: str) -> Union[str, None]:
    """Return the three-letter amino acid code for a one-letter code, or None."""
    return _THREE_LETTER_CODE.get(one)


def _get_element_from_atom_name(atom_name: str) -> str:
    """Parse a PDB atom name and return the element symbol."""
    stripped = atom_name.strip()
    if stripped[0].isdigit() or (len(atom_name) == 4 and atom_name[0] == "H"):
        return "H"
    element = ""
    for char in stripped:
        if not char.isalpha():
            break
        element += char
        if len(element) == 2:
            if element.upper() in _TWO_LETTER_ELEMENTS:
                return element.capitalize()
            return element[0].upper()
    return element.upper()


def _readonly_array(data, dtype):
    arr = numpy.array(data, dtype=dtype)
    arr.flags.writeable = False
    return arr


@attr.s
class RefinedResidueType(RawResidueType):
    """Residue type augmented with indexed atoms, bonds, and kinematic metadata."""

    _tmol_host_only = True

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)

    atom_names_set: Set[str] = attr.ib(kw_only=True)

    @atom_names_set.default
    def _setup_atom_names_set(self):
        return {a.name for a in self.atoms}

    atom_to_idx: Mapping[str, AtomIndex] = attr.ib(kw_only=True)

    @atom_to_idx.default
    def _setup_atom_to_idx(self):
        return frozendict((a.name, i) for i, a in enumerate(self.atoms))

    aliases_map: Mapping[str, str] = attr.ib(kw_only=True)

    @aliases_map.default
    def _setup_atom_aliases_mapping(self):
        aliases = set()
        for a in self.atom_aliases:
            assert a.alt_name not in self.atom_to_idx and a.alt_name not in aliases
            aliases.add(a.alt_name)
        return frozendict((a.alt_name, a.name) for a in self.atom_aliases)

    coord_dtype: numpy.dtype = attr.ib(kw_only=True)

    @coord_dtype.default
    def _setup_coord_dtype(self):
        return numpy.dtype([(a.name, float, 3) for a in self.atoms])

    bond_indices: numpy.ndarray = attr.ib(kw_only=True)

    @bond_indices.default
    def _setup_bond_indices(self):
        return _bond_tables(self.bonds, self.atom_to_idx)[0]

    bond_to_type: Mapping = attr.ib(kw_only=True)

    @bond_to_type.default
    def _setup_bond_to_type(self):
        return _bond_tables(self.bonds, self.atom_to_idx)[1]

    bond_to_ringness: Mapping = attr.ib(kw_only=True)

    @bond_to_ringness.default
    def _setup_bond_to_ringness(self):
        return _bond_tables(self.bonds, self.atom_to_idx)[2]

    @property
    def n_conn(self) -> int:
        return len(self.connections)

    connection_to_idx: Mapping[str, AtomIndex] = attr.ib(kw_only=True)

    @connection_to_idx.default
    def _setup_connection_to_idx(self):
        return frozendict((c.name, self.atom_to_idx[c.atom]) for c in self.connections)

    connection_to_cidx: Mapping[Optional[str], ConnectionIndex] = attr.ib(kw_only=True)

    @connection_to_cidx.default
    def _setup_connection_to_cidx(self):
        return frozendict(
            [(None, -1), *((c.name, i) for i, c in enumerate(self.connections))]
        )

    ordered_connection_atoms: numpy.ndarray = attr.ib(kw_only=True)

    @ordered_connection_atoms.default
    def _setup_ordered_connection_atoms(self):
        return numpy.array(
            [self.atom_to_idx[c.atom] for c in self.connections], dtype=numpy.int32
        )

    connection_bond_types: numpy.ndarray = attr.ib(kw_only=True)

    @connection_bond_types.default
    def _setup_connection_bond_types(self):
        return _readonly_array(
            [int(_bond_type(c.type)) for c in self.connections], numpy.int32
        )

    connection_bond_in_ring: numpy.ndarray = attr.ib(kw_only=True)

    @connection_bond_in_ring.default
    def _setup_connection_bond_in_ring(self):
        return _readonly_array([bool(c.in_ring) for c in self.connections], bool)

    # Intra- and inter-block chemical bonds as (atom_ind1, intra_atom_ind, conn_id)
    # where intra_atom_ind >= 0 for intra-block bonds and conn_id >= 0 for inter-block.
    all_bonds: numpy.ndarray = attr.ib(kw_only=True)

    # NOTE: this also creates self.atom_all_bond_ranges
    @all_bonds.default
    def _setup_all_bonds(self):
        all_bonds, self.atom_all_bond_ranges = _bonds_and_bond_ranges(
            self.n_atoms, self.bond_indices, self.ordered_connection_atoms
        )
        return all_bonds

    down_connection_ind: int = attr.ib(kw_only=True)

    @down_connection_ind.default
    def _setup_down_connection_ind(self):
        return self.connection_to_cidx.get("down", -1)

    up_connection_ind: int = attr.ib(kw_only=True)

    @up_connection_ind.default
    def _setup_up_connection_ind(self):
        return self.connection_to_cidx.get("up", -1)

    def _repr_pretty_(self, p, _cycle):
        p.text(f"RefinedResidueType(name={self.name},...)")

    torsion_to_uaids: Mapping[str, Tuple[UnresolvedAtomID]] = attr.ib(kw_only=True)

    @torsion_to_uaids.default
    def _setup_torsion_to_uaids(self):
        a2i, c2i = self.atom_to_idx, self.connection_to_cidx
        return frozendict(
            (
                tor.name,
                [
                    (
                        (a2i[at.atom], -1, -1)
                        if at.atom is not None
                        else (-1, c2i[at.connection], at.bond_sep_from_conn)
                    )
                    for at in (tor.a, tor.b, tor.c, tor.d)
                ],
            )
            for tor in self.torsions
        )

    ordered_torsions: numpy.ndarray = attr.ib(kw_only=True)

    @ordered_torsions.default
    def _setup_ordered_torsions(self):
        if not self.torsions:
            return numpy.full((0, 4, 3), -1, dtype=numpy.int32)
        return numpy.asarray(
            [self.torsion_to_uaids[tor.name] for tor in self.torsions],
            dtype=numpy.int32,
        )

    @property
    def n_torsions(self) -> int:
        return self.ordered_torsions.shape[0]

    is_torsion_mc: numpy.ndarray = attr.ib(kw_only=True)

    @is_torsion_mc.default
    def _setup_is_torsion_mc(self):
        # Mainchain torsions use only mainchain atoms or inter-residue atoms.
        if not self.properties.polymer.is_polymer:
            return numpy.zeros(self.n_torsions, dtype=bool)
        mc_atoms = self.properties.polymer.mainchain_atoms
        mc = set(mc_atoms) if mc_atoms is not None else mc_atoms
        return numpy.array(
            [
                all(
                    at.atom is None or at.atom in mc
                    for at in (tor.a, tor.b, tor.c, tor.d)
                )
                for tor in self.torsions
            ],
            dtype=bool,
        )

    mc_torsions: numpy.ndarray = attr.ib(kw_only=True)

    @mc_torsions.default
    def _setup_mc_torsions(self):
        return numpy.nonzero(self.is_torsion_mc)[0].astype(numpy.int32)

    @property
    def n_mc_torsions(self) -> int:
        return len(self.mc_torsions)

    sc_torsions: numpy.ndarray = attr.ib(kw_only=True)

    @sc_torsions.default
    def _setup_sc_torsions(self):
        return numpy.nonzero(~self.is_torsion_mc)[0].astype(numpy.int32)

    @property
    def n_sc_torsions(self) -> int:
        return len(self.sc_torsions)

    which_mcsc_torsion: numpy.ndarray = attr.ib(kw_only=True)

    @which_mcsc_torsion.default
    def _setup_which_mcsc_torsion(self):
        out = numpy.full(self.n_torsions, -1, dtype=numpy.int32)
        out[self.mc_torsions] = numpy.arange(self.n_mc_torsions, dtype=numpy.int32)
        out[self.sc_torsions] = numpy.arange(self.n_sc_torsions, dtype=numpy.int32)
        return out

    path_distance: numpy.ndarray = attr.ib(kw_only=True)

    @path_distance.default
    def _setup_path_distance(self):
        return _path_distance_from_bonds(self.n_atoms, self.bond_indices)

    atom_paths_from_conn: numpy.ndarray = attr.ib(kw_only=True)

    @atom_paths_from_conn.default
    def _setup_atom_paths_from_conn(self):
        n_conns = len(self.connections)
        atom_paths = numpy.full(
            (n_conns, MAX_PATHS_FROM_CONNECTION, 3), -1, dtype=numpy.int32
        )
        if n_conns == 0:
            return atom_paths

        # Paths of length <= 3 from each connection, excluding virtual atoms.
        a2i = self.atom_to_idx
        virtual = {a2i[name] for name in self.properties.virtual}
        bondmap = {i: [] for i in range(-1, self.n_atoms)}
        for u, v in self.bond_indices.tolist():
            if u not in virtual and v not in virtual:
                bondmap[u].append(v)

        def partners(atom, back=None):
            out = bondmap[atom]
            rest = [a for a in out if a != back]
            if len(rest) > 3:
                out = ([back] if back in out else []) + rest[:3]
            return out + [-1] * (3 - len(out))

        for i, connection in enumerate(self.connections):
            paths, atom0 = atom_paths[i], a2i[connection.atom]
            paths[0, 0] = atom0
            p0 = partners(atom0)
            idx = 1
            for atom1 in p0:
                if atom1 != -1:
                    paths[idx, :2] = (atom0, atom1)
                idx += 1
            for atom1 in p0:
                for atom2 in partners(atom1, atom0):
                    if atom2 != atom0:
                        if atom2 != -1:
                            paths[idx] = (atom0, atom1, atom2)
                        idx += 1
        return atom_paths

    atom_downstream_of_conn: numpy.ndarray = attr.ib(kw_only=True)

    @atom_downstream_of_conn.default
    def _setup_atom_downstream_of_conn(self):
        n_atoms = self.n_atoms
        downstream = numpy.full((len(self.connections), n_atoms), -1, dtype=numpy.int32)
        a2i, mc_ats = self.atom_to_idx, self.properties.polymer.mainchain_atoms
        parent_of = None
        for i, conn in enumerate(self.connections):
            i_conn_atom = a2i[conn.atom]
            if conn.name in ("down", "up"):
                if mc_ats is None:
                    downstream[i, :] = i_conn_atom
                else:
                    seq = mc_ats if conn.name == "down" else mc_ats[::-1]
                    assert seq[0] == conn.atom
                    if len(seq) == 1:
                        # A cap has no farther backbone atom; keep sentinel -1.
                        downstream[i, 0] = i_conn_atom
                        continue
                    mc_idx = [a2i[name] for name in seq]
                    k = min(len(mc_idx), n_atoms)
                    downstream[i, :k] = mc_idx[:k]
                    if k < n_atoms:
                        downstream[i, k:] = mc_idx[-1]
            else:
                parent = conn.atom
                for j in range(n_atoms):
                    atom_index = a2i[parent]
                    downstream[i, j] = atom_index
                    if self.icoors[atom_index].name == parent:
                        parent = self.icoors[atom_index].parent
                    else:
                        if parent_of is None:
                            parent_of = {x.name: x.parent for x in self.icoors}
                        parent = parent_of[parent]
        return downstream

    @property
    def n_icoors(self) -> int:
        return len(self.icoors)

    icoors_index: Mapping[str, IcoorIndex] = attr.ib(kw_only=True)

    @icoors_index.default
    def _setup_icoors_index(self):
        return {icoor.name: i for i, icoor in enumerate(self.icoors)}

    at_to_icoor_ind: numpy.ndarray = attr.ib(kw_only=True)

    @at_to_icoor_ind.default
    def _setup_at_to_icoor_ind(self):
        return numpy.array(
            [self.icoors_index[at.name] for at in self.atoms], dtype=numpy.int32
        )

    icoors_ancestors: numpy.ndarray = attr.ib(kw_only=True)

    @icoors_ancestors.default
    def _setup_icoors_ancestors(self):
        return _icoors_arrays(self.icoors, self.icoors_index)[1]

    icoors_geom: numpy.ndarray = attr.ib(kw_only=True)

    @icoors_geom.default
    def _setup_icoors_geom(self):
        return _icoors_arrays(self.icoors, self.icoors_index)[2]

    ideal_coords: numpy.ndarray = attr.ib(kw_only=True)

    @ideal_coords.default
    def compute_ideal_coords(self) -> numpy.ndarray:
        return _build_coords_from_icoors(self.icoors_ancestors, self.icoors_geom)

    default_jump_connection_atom_index: int = attr.ib(kw_only=True)

    @default_jump_connection_atom_index.default
    def get_default_jump_connection_atom_index(self) -> int:
        return self.atom_to_idx[self.default_jump_connection_atom]

    @property
    def intrares_path_distance(self) -> numpy.ndarray:
        """Compatibility spelling for the per-residue clipped bond distances."""
        return self.path_distance


def _shortest_paths_from_adj(adj: numpy.ndarray) -> numpy.ndarray:
    limit = MAX_SIG_BOND_SEPARATION
    dist = numpy.full(adj.shape, limit, dtype=numpy.int32)
    idx = numpy.arange(adj.shape[-1])
    dist[..., idx, idx] = 0
    reach = adj
    dist[reach > 0] = 1
    for d in range(2, limit):
        reach = reach @ adj
        mask = (reach > 0) & (dist == limit)
        if not mask.any():
            break
        dist[mask] = d
    return dist


def _path_distance_from_bonds(
    n_atoms: int, bond_indices: numpy.ndarray
) -> numpy.ndarray:
    limit = MAX_SIG_BOND_SEPARATION
    if n_atoms == 0:
        return numpy.empty((0, 0), dtype=numpy.int32)
    dist = numpy.full((n_atoms, n_atoms), limit, dtype=numpy.int32)
    numpy.fill_diagonal(dist, 0)
    if not bond_indices.size:
        return dist
    if n_atoms <= 64:
        adj = numpy.zeros((n_atoms, n_atoms), dtype=numpy.float32)
        adj[bond_indices[:, 0], bond_indices[:, 1]] = 1.0
        return _shortest_paths_from_adj(adj)
    adj = csr_matrix(
        (
            numpy.ones(len(bond_indices), dtype=bool),
            (bond_indices[:, 0], bond_indices[:, 1]),
        ),
        shape=(n_atoms, n_atoms),
        dtype=bool,
    )
    r, c = adj.nonzero()
    dist[r, c] = 1
    frontier = adj
    for d in range(2, limit):
        cand = frontier @ adj
        r, c = cand.nonzero()
        mask = dist[r, c] == limit
        if not mask.any():
            break
        r, c = r[mask], c[mask]
        dist[r, c] = d
        if d + 1 < limit:
            frontier = csr_matrix(
                (numpy.ones(r.size, dtype=bool), (r, c)),
                shape=(n_atoms, n_atoms),
                dtype=bool,
            )
    return dist


def _path_distance_batch(specs):
    out = [None] * len(specs)
    small = []
    for i, (n, bi) in enumerate(specs):
        if 0 < n <= 64:
            small.append((i, n, bi))
        else:
            out[i] = _path_distance_from_bonds(n, bi)
    if small:
        max_n = max(n for _, n, _ in small)
        adj = numpy.zeros((len(small), max_n, max_n), dtype=numpy.float32)
        for k, (_, _, bi) in enumerate(small):
            if bi.size:
                adj[k, bi[:, 0], bi[:, 1]] = 1.0
        dist = _shortest_paths_from_adj(adj)
        for k, (i, n, _) in enumerate(small):
            out[i] = dist[k, :n, :n].copy()
    return out


def _bond_tables(bonds, a2i):
    pairs, bt_map, ring_map = set(), {}, {}
    for b in bonds:
        ai, bi = a2i.get(b[0]), a2i.get(b[1])
        pairs.add((ai, bi))
        pairs.add((bi, ai))
        if ai is not None and bi is not None:
            bt_map[(ai, bi)] = bt_map[(bi, ai)] = int(_bond_type(b[2]))
            ring_map[(ai, bi)] = ring_map[(bi, ai)] = (
                bool(b[3]) if len(b) > 3 else False
            )
    arr = numpy.array(sorted(pairs), dtype=numpy.int32).reshape(-1, 2)
    arr.flags.writeable = False
    return arr, frozendict(bt_map), frozendict(ring_map)


def _icoors_arrays(icoors, index=None):
    if index is None:
        index = {icoor.name: i for i, icoor in enumerate(icoors)}
    n = len(icoors)
    ancestors = numpy.array(
        [
            (index[ic.parent], index[ic.grand_parent], index[ic.great_grand_parent])
            for ic in icoors
        ],
        dtype=numpy.int32,
    ).reshape(n, 3)
    geom = numpy.array(
        [(ic.phi, ic.theta, ic.d) for ic in icoors], dtype=numpy.float64
    ).reshape(n, 3)
    return index, ancestors, geom


def _refined_from_raw(raw: RawResidueType, **precomputed) -> RefinedResidueType:
    kwargs = {name: getattr(raw, name) for name in _RAW_FIELDS}
    if precomputed:
        kwargs.update(precomputed)
    elif raw.bonds:
        a2i = frozendict((a.name, i) for i, a in enumerate(raw.atoms))
        bi, bt, br = _bond_tables(raw.bonds, a2i)
        kwargs.update(
            atom_to_idx=a2i, bond_indices=bi, bond_to_type=bt, bond_to_ringness=br
        )
    return RefinedResidueType(**kwargs)


def refined_from_raw(raw: RawResidueType) -> RefinedResidueType:
    """Refine a raw residue without loading any framework or default database."""
    return _refined_from_raw(raw)


class _CachedInputs:
    __slots__ = ("values", "_hash")

    def __init__(self, values):
        self.values = values
        self._hash = hash(values)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return (
            self is other
            or isinstance(other, _CachedInputs)
            and self.values == other.values
        )


_REFINED = WeakIdentityLRU(capacity=512)
_RAW_FIELDS = tuple(field.name for field in attr.fields(RawResidueType))
_IMMUTABLE_DERIVED = frozenset(
    (
        "atom_to_idx",
        "aliases_map",
        "bond_to_type",
        "bond_to_ringness",
        "connection_to_idx",
        "connection_to_cidx",
        "down_connection_ind",
        "up_connection_ind",
        "torsion_to_uaids",
        "default_jump_connection_atom_index",
    )
)
_COPY_METHOD_FIELDS = (
    *(
        f.name
        for f in attr.fields(RefinedResidueType)
        if f.name not in _RAW_FIELDS
        and f.name not in _IMMUTABLE_DERIVED
        and f.name != "coord_dtype"
    ),
    "atom_all_bond_ranges",
)


def _clone_refined(prototype: RefinedResidueType, copy_derived: bool):
    # Preserve raw-field and immutable-derived sharing while giving each caller
    # an independent instance so in-place annotations/array/dtype writes do not leak.
    result = object.__new__(type(prototype))
    d = prototype.__dict__.copy()
    if copy_derived:
        for name in _COPY_METHOD_FIELDS:
            d[name] = d[name].copy()
        d["coord_dtype"] = copy.copy(d["coord_dtype"])
    result.__dict__ = d
    return result


def _fast_lookup_locked(cache, raw):
    by_id = cache.__dict__.get("_by_id")
    if by_id is None:
        return None
    rid = id(raw)
    rec = by_id.get(rid)
    if rec is None or rec[0]() is not raw:
        return None
    key = rec[1]
    if any(getattr(raw, n) is not v for n, v in zip(_RAW_FIELDS, key[1].values)):
        return None
    entries = cache._entries
    entry = entries.get(key)
    if entry is None or entry[0][0]() is not raw:
        by_id.pop(rid, None)
        return None
    entries.move_to_end(key)
    by_id.move_to_end(rid)
    return entry


def _remember_fast_key_locked(cache, raw, cached_inputs):
    rid = id(raw)
    key = ((rid,), cached_inputs)
    entries = cache._entries
    if key not in entries:
        return
    by_id = cache.__dict__.setdefault("_by_id", OrderedDict())
    lock = cache._lock

    def _discard(ref):
        with lock:
            cur = by_id.get(rid)
            if cur is not None and cur[0] is ref:
                del by_id[rid]

    by_id[rid] = (weakref.ref(raw, _discard), key)
    by_id.move_to_end(rid)
    cap = min(cache.capacity, len(entries))
    while len(by_id) > cap:
        by_id.popitem(last=False)


def _lookup_entry_locked(cache, raw):
    entry = _fast_lookup_locked(cache, raw)
    if entry is not None:
        return entry, None
    try:
        cached_inputs = _CachedInputs(tuple(getattr(raw, n) for n in _RAW_FIELDS))
    except TypeError:
        return None, None
    key = ((id(raw),), cached_inputs)
    entries = cache._entries
    hit = entries.get(key)
    if hit is not None and hit[0][0]() is raw:
        entries.move_to_end(key)
        _remember_fast_key_locked(cache, raw, cached_inputs)
        return hit, cached_inputs
    return None, cached_inputs


def cached_refined_from_raw(raw, *, copy_derived: bool = True):
    cache = _REFINED
    with cache._lock:
        entry, cached_inputs = _lookup_entry_locked(cache, raw)
    if entry is not None:
        if len(entry) > 2 and entry[2]:
            cache._wait_readiness(entry[2])
        return _clone_refined(entry[1], copy_derived)
    if cached_inputs is None:
        return refined_from_raw(raw)
    prototype = cache.get_or_create(raw, cached_inputs, lambda: refined_from_raw(raw))
    with cache._lock:
        _remember_fast_key_locked(cache, raw, cached_inputs)
    return _clone_refined(prototype, copy_derived)


def _cached_refined_from_raw_batch(raws, *, copy_derived: bool = True):
    raws = list(raws)
    if len(raws) <= 1:
        return [cached_refined_from_raw(r, copy_derived=copy_derived) for r in raws]

    cache = _REFINED
    results, readiness_list, misses = [None] * len(raws), [], []
    with cache._lock:
        for i, raw in enumerate(raws):
            entry, cached_inputs = _lookup_entry_locked(cache, raw)
            if entry is not None:
                if len(entry) > 2 and entry[2]:
                    readiness_list.append(entry[2])
                results[i] = _clone_refined(entry[1], copy_derived)
            else:
                misses.append((i, raw, cached_inputs))
    for readiness in readiness_list:
        cache._wait_readiness(readiness)

    if misses:
        icoor_data = [_icoors_arrays(raw.icoors) for _, raw, _ in misses]
        coords_batch = _build_coords_from_icoors_batch(
            [(anc, geom) for _, anc, geom in icoor_data]
        )
        bond_data = [
            (a2i, *_bond_tables(raw.bonds, a2i))
            for _, raw, _ in misses
            for a2i in (frozendict((a.name, idx) for idx, a in enumerate(raw.atoms)),)
        ]
        pd_batch = _path_distance_batch(
            [
                (len(raw.atoms), bi)
                for (_, raw, _), (_, bi, _, _) in zip(misses, bond_data)
            ]
        )
        for (
            (i, raw, cached_inputs),
            (idx, anc, geom),
            coords,
            (a2i, bi, bt, br),
            pd,
        ) in zip(misses, icoor_data, coords_batch, bond_data, pd_batch):
            pre = dict(
                icoors_index=idx,
                icoors_ancestors=anc,
                icoors_geom=geom,
                ideal_coords=coords,
                atom_to_idx=a2i,
                bond_indices=bi,
                bond_to_type=bt,
                bond_to_ringness=br,
                path_distance=pd,
            )
            if cached_inputs is None:
                results[i] = _refined_from_raw(raw, **pre)
            else:
                prototype = cache.get_or_create(
                    raw,
                    cached_inputs,
                    lambda _r=raw, _p=pre: _refined_from_raw(_r, **_p),
                )
                with cache._lock:
                    _remember_fast_key_locked(cache, raw, cached_inputs)
                results[i] = _clone_refined(prototype, copy_derived)
    return results


@attr.s(auto_attribs=True)
class ResidueTypeSet:
    """A set of residue types grouped by their ``name3`` code."""

    _tmol_host_only = True
    _copy_derived = True
    _refine = staticmethod(refined_from_raw)

    residue_types: Sequence[RefinedResidueType]
    restype_map: Mapping[ResName3, Sequence[RefinedResidueType]]
    chem_db: typing.Any  # PatchedChemicalDatabase (avoid cyclic import)

    @classmethod
    def from_restype_list(
        cls, chemical_db: typing.Any, restypes: Sequence[RefinedResidueType]
    ) -> "ResidueTypeSet":
        restype_map: Dict[ResName3, List[RefinedResidueType]] = {}
        for rt in restypes:
            restype_map.setdefault(rt.name3, []).append(rt)
        return cls(
            residue_types=list(restypes),
            restype_map=restype_map,
            chem_db=chemical_db,
        )

    @classmethod
    def from_database(cls, chemical_db: typing.Any) -> "ResidueTypeSet":
        residue_types = _cached_refined_from_raw_batch(
            chemical_db.residues, copy_derived=cls._copy_derived
        )
        return cls.from_restype_list(chemical_db, residue_types)

    def extended(self, chemical_db: typing.Any) -> "ResidueTypeSet":
        """This set grown to ``chemical_db``, keeping existing residue objects intact."""
        old = self.chem_db.residues
        if (
            len(self.residue_types) != len(old)
            or len(chemical_db.residues) < len(old)
            or any(a is not b for a, b in zip(chemical_db.residues, old))
        ):
            raise ValueError("chemical_db does not extend this residue type set")
        added = _cached_refined_from_raw_batch(
            chemical_db.residues[len(old) :], copy_derived=self._copy_derived
        )
        return self.from_restype_list(chemical_db, [*self.residue_types, *added])
