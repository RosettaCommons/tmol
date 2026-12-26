import copy
from enum import IntEnum

from frozendict import frozendict
from toolz.curried import concat, compose
import typing
from typing import Dict, List, Mapping, Optional, NewType, Sequence, Tuple, Set, Union
import attr
import cattr

import numpy

from tmol_core.chemical import RawResidueType, _l_base_name  # noqa: F401
from tmol_core.chemical.constants import (
    MAX_SIG_BOND_SEPARATION,
    MAX_PATHS_FROM_CONNECTION,
)
from tmol_core.chemical.ideal_coords import (
    _build_coords_from_icoors,
    _build_coords_from_icoors_batch,
)
from tmol_core.chemical.all_bonds import _bonds_and_bond_ranges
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


# As of cattr 24.1.0, more types must be explicitly registered in order to
# use cattr.structure. We use that here
cattr.register_structure_hook(numpy.dtype, lambda d, _: numpy.dtype(d))
cattr.register_structure_hook(numpy.ndarray, lambda d, _: numpy.array(d))


# perhaps deserving of its own file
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


_ONE_LETTER_CODE = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}
_THREE_LETTER_CODE = {one: three for three, one in _ONE_LETTER_CODE.items()}


def _three2one(three: str) -> Union[str, None]:
    """Return the one-letter amino acid code given its three letter code,
    or None if not a valid three-letter code
    """
    return _ONE_LETTER_CODE.get(three)


def _one2three(one: str) -> Union[str, None]:
    """Return the three-letter amino acid code given its one-letter code,
    or None if not a valid one-letter code.
    """
    return _THREE_LETTER_CODE.get(one)


def _get_element_from_atom_name(atom_name: str) -> str:
    """Parse a PDB atom name and return the element symbol.

    PDB columns 13-16: two-letter elements start at col 13, one-letter at col 14.
    """
    stripped = atom_name.strip()

    if stripped[0].isdigit():
        return "H"

    if len(atom_name) == 4 and atom_name[0] == "H":
        return "H"

    element = ""
    for char in stripped:
        if char.isalpha():
            element += char
            if len(element) == 2:
                if element.upper() in ["FE", "MG", "CL", "ZN", "NA", "CU"]:
                    return element.capitalize()
                return element[0].upper()
        else:
            break

    return element.upper()


@attr.s
class RefinedResidueType(RawResidueType):
    """Residue type augmented with indexed atoms, bonds, and kinematic metadata."""

    _tmol_host_only = True

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)

    atom_names_set: Set[str] = attr.ib(kw_only=True)

    @atom_names_set.default
    def _atom_names_set(self):
        return set([a.name for a in self.atoms])

    atom_to_idx: Mapping[str, AtomIndex] = attr.ib(kw_only=True)

    @atom_to_idx.default
    def _setup_atom_to_idx(self):
        return frozendict((a.name, i) for i, a in enumerate(self.atoms))

    aliases_map: Mapping[str, str] = attr.ib(kw_only=True)

    @aliases_map.default
    def _setup_atom_aliases_mapping(self):
        # make sure no alias is for an existing atom
        # and that there are no name colisions among
        # the aliases
        aliases = set([])
        for a in self.atom_aliases:
            assert a.alt_name not in self.atom_to_idx
            assert a.alt_name not in aliases
            aliases.add(a.alt_name)
        return frozendict((a.alt_name, a.name) for a in self.atom_aliases)

    coord_dtype: numpy.dtype = attr.ib(kw_only=True)

    @coord_dtype.default
    def _setup_coord_dtype(self):
        return numpy.dtype([(a.name, float, 3) for a in self.atoms])

    bond_indices: numpy.ndarray = attr.ib(kw_only=True)

    @bond_indices.default
    def _setup_bond_indices(self):
        bondi = compose(list, sorted, set, concat)(
            [(ai, bi), (bi, ai)]
            for ai, bi in (
                (self.atom_to_idx.get(b[0]), self.atom_to_idx.get(b[1]))
                for b in self.bonds
            )
        )
        bond_array = numpy.array(bondi, dtype=numpy.int32).reshape(-1, 2)
        bond_array.flags.writeable = False
        return bond_array

    bond_to_type: Mapping = attr.ib(kw_only=True)

    @bond_to_type.default
    def _setup_bond_to_type(self):
        bt_map = {}
        for b in self.bonds:
            a0, a1, btype_str = b[0], b[1], b[2]
            ai = self.atom_to_idx.get(a0)
            bi = self.atom_to_idx.get(a1)
            if ai is not None and bi is not None:
                bt_int = int(_bond_type(btype_str))
                bt_map[(ai, bi)] = bt_int
                bt_map[(bi, ai)] = bt_int
        return frozendict(bt_map)

    bond_to_ringness: Mapping = attr.ib(kw_only=True)

    @bond_to_ringness.default
    def _setup_bond_to_ringness(self):
        ring_map = {}
        for b in self.bonds:
            a0, a1 = b[0], b[1]
            is_ring = bool(b[3]) if len(b) > 3 else False
            ai = self.atom_to_idx.get(a0)
            bi = self.atom_to_idx.get(a1)
            if ai is not None and bi is not None:
                ring_map[(ai, bi)] = is_ring
                ring_map[(bi, ai)] = is_ring
        return frozendict(ring_map)

    @property
    def n_conn(self) -> int:
        return len(self.connections)

    # The index of the atom for a given inter-residue connection point
    connection_to_idx: Mapping[str, AtomIndex] = attr.ib(kw_only=True)

    @connection_to_idx.default
    def _setup_connection_to_idx(self):
        return frozendict((c.name, self.atom_to_idx[c.atom]) for c in self.connections)

    connection_to_cidx: Mapping[Optional[str], ConnectionIndex] = attr.ib(kw_only=True)

    @connection_to_cidx.default
    def _setup_connection_to_cidx(self):
        centries = [(None, -1)] + [(c.name, i) for i, c in enumerate(self.connections)]
        return frozendict(centries)

    ordered_connection_atoms: numpy.ndarray = attr.ib(kw_only=True)

    @ordered_connection_atoms.default
    def _setup_ordered_connections(self):
        return numpy.array(
            [self.atom_to_idx[c.atom] for c in self.connections], dtype=numpy.int32
        )

    connection_bond_types: numpy.ndarray = attr.ib(kw_only=True)

    @connection_bond_types.default
    def _setup_connection_bond_types(self):
        arr = numpy.array(
            [int(_bond_type(c.type)) for c in self.connections],
            dtype=numpy.int32,
        )
        arr.flags.writeable = False
        return arr

    connection_bond_in_ring: numpy.ndarray = attr.ib(kw_only=True)

    @connection_bond_in_ring.default
    def _setup_connection_bond_in_ring(self):
        """Whether each connection's bond closes a ring, as bond_to_ringness is."""
        arr = numpy.array([bool(c.in_ring) for c in self.connections], dtype=bool)
        arr.flags.writeable = False
        return arr

    # The set of "all-bonds" includes both inter- and intra- block chemical bonds
    # Each all-bond (think of "all" here as an adjective like "inter" or "intra")
    # is described as a pair (atom-ind1, unresolved-atom id) where the
    # unresolved-atom id is a tuple (intra-block-atom-ind, conn-id)
    # following the same rules for undresolved-atom ids for describing
    # torsions, except that the "bond sep from conn" integer is always 0
    # because the chemical bond is always defined as to the connection
    # atom on the other residue, so it is omitted from the all-bonds info.
    # That is, the "intra-block-atom-ind" is >= 0 if the atom to which atom_ind1
    # is chemically bound and is in the same block as it, and is -1 otherwise;
    # conn-id is >= 0 and represents the index of the connection on *this*
    # block that connects atom_ind1 to its partner when the partner is
    # on a different block and is -1 otherwise.
    all_bonds: numpy.ndarray = attr.ib(kw_only=True)

    # NOTE: this also creates self.atom_all_bond_ranges
    @all_bonds.default
    def _setup_all_bonds(self):
        all_bonds, atom_all_bond_ranges = _bonds_and_bond_ranges(
            self.n_atoms, self.bond_indices, self.ordered_connection_atoms
        )
        self.atom_all_bond_ranges = atom_all_bond_ranges
        return all_bonds

    down_connection_ind: int = attr.ib(kw_only=True)

    @down_connection_ind.default
    def _setup_down_connection_ind(self):
        if "down" in self.connection_to_cidx:
            return self.connection_to_cidx["down"]
        return -1

    up_connection_ind: int = attr.ib(kw_only=True)

    @up_connection_ind.default
    def _setup_up_connection_ind(self):
        if "up" in self.connection_to_cidx:
            return self.connection_to_cidx["up"]
        return -1

    def _repr_pretty_(self, p, _cycle):
        p.text(f"RefinedResidueType(name={self.name},...)")

    torsion_to_uaids: Mapping[str, Tuple[UnresolvedAtomID]] = attr.ib(kw_only=True)

    @torsion_to_uaids.default
    def _setup_torsion_to_uaids(self):
        torsion_to_uaids = {}
        for tor in self.torsions:
            ats = []
            for at in (tor.a, tor.b, tor.c, tor.d):
                if at.atom is not None:
                    ats.append((self.atom_to_idx[at.atom], -1, -1))
                else:
                    ats.append(
                        (
                            -1,
                            next(
                                i
                                for i, conn in enumerate(self.connections)
                                if conn.name == at.connection
                            ),
                            at.bond_sep_from_conn,
                        )
                    )
            torsion_to_uaids[tor.name] = ats
        return frozendict(torsion_to_uaids)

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
        # A torsion is a "main chain" torsion if all of its atoms are
        # listed as main chain atoms, or if they are listed as parts of
        # other residues. E.g., omega is a main chain torsion because
        # CA and C are both main chain atoms, and the other two atoms
        # belong to the next residue; however, chi 1 is not main chain
        # because, even though N and CA are listed as main chain atoms,
        # CB and CG are not.
        def all_torsion_atoms_are_mainchain(tor_ind):
            if not self.properties.polymer.is_polymer:
                return False
            # check that all atoms in the torsion are either part of the
            # mainchain or are atoms from other residues
            for i in range(4):
                at_i = self.ordered_torsions[tor_ind, i, 0]
                if at_i == -1:
                    continue
                atname = self.atoms[at_i].name
                if atname not in self.properties.polymer.mainchain_atoms:
                    return False
            return True

        return numpy.array(
            [all_torsion_atoms_are_mainchain(tor) for tor in range(self.n_torsions)],
            dtype=bool,
        )

    # torsions are either "main chain" or they are "side chain"; if a residue is not
    # polymeric, then all of its named torsions are side chain.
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
        return numpy.nonzero(numpy.logical_not(self.is_torsion_mc))[0].astype(
            numpy.int32
        )

    @property
    def n_sc_torsions(self) -> int:
        return len(self.sc_torsions)

    which_mcsc_torsion: numpy.ndarray = attr.ib(kw_only=True)

    @which_mcsc_torsion.default
    def _setup_which_mcsc_torsion(self):
        which_mcsc_torsion = numpy.full(self.n_torsions, -1, dtype=numpy.int32)
        for i in range(self.n_mc_torsions):
            which_mcsc_torsion[self.mc_torsions[i]] = i
        for i in range(self.n_sc_torsions):
            which_mcsc_torsion[self.sc_torsions[i]] = i
        return which_mcsc_torsion

    path_distance: numpy.ndarray = attr.ib(kw_only=True)

    @path_distance.default
    def _setup_path_distance(self):
        n_atoms = self.n_atoms
        limit = MAX_SIG_BOND_SEPARATION
        if n_atoms == 0:
            return numpy.empty((0, 0), dtype=numpy.int32)
        adj = [0] * n_atoms
        for u, v in self.bond_indices.tolist():
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        rows = [[limit] * n_atoms for _ in range(n_atoms)]
        for u in range(n_atoms):
            row = rows[u]
            row[u] = 0
            visited = 1 << u
            frontier = adj[u] & ~visited
            d = 1
            while frontier and d < limit:
                visited |= frontier
                nxt = 0
                f = frontier
                while f:
                    lsb = f & -f
                    v = lsb.bit_length() - 1
                    row[v] = d
                    nxt |= adj[v]
                    f ^= lsb
                frontier = nxt & ~visited
                d += 1
        return numpy.array(rows, dtype=numpy.int32)

    atom_paths_from_conn: numpy.ndarray = attr.ib(kw_only=True)

    @atom_paths_from_conn.default
    def _setup_atom_paths_from_conn(self):  # noqa: C901
        n_conns = len(self.connections)

        atom_paths = numpy.full(
            (n_conns, MAX_PATHS_FROM_CONNECTION, 3), -1, dtype=numpy.int32
        )

        if n_conns == 0:
            return atom_paths

        # Create a numpy array with the paths coming from a connection.
        # The first entry will be the immediate atom, followed by the
        # 3 paths coming from that atom, followed by the 3 coming out
        # of each of those in turn. If a path doesn't exist, it is
        # filled with -1s to ensure deterministic indexing of the paths.
        # bonds to follow, built once for every connection; virtual atoms have no
        #    bonded geometry to reach
        virtual = {self.atom_to_idx[name] for name in self.properties.virtual}
        bondmap = {i: [] for i in range(-1, self.n_atoms)}
        for bond in self.bond_indices:
            if bond[0] not in virtual and bond[1] not in virtual:
                bondmap.setdefault(bond[0], list()).append(bond[1])

        def get_paths_length_3(connection):
            paths = numpy.full((MAX_PATHS_FROM_CONNECTION, 3), -1, dtype=numpy.int32)
            atom0 = self.atom_to_idx[connection.atom]
            # Add the immediate atom
            paths[0] = (atom0, -1, -1)

            # an atom with more than three partners besides the way back (a
            #    cluster metal or a bridging oxide) keeps the first three
            def partners(atom, back=None):
                out = bondmap[atom]
                rest = [a for a in out if a != back]
                if len(rest) > 3:
                    out = ([back] if back in out else []) + rest[:3]
                return out + [-1] * (3 - len(out))

            idx = 1
            # Add the 3 paths connecting to the immediate atom
            for atom1 in partners(atom0):
                if atom1 != -1:
                    paths[idx] = (atom0, atom1, -1)
                idx += 1

            # Add the 9 paths connecting to the 3 from the previous step
            for atom1 in partners(atom0):
                for atom2 in partners(atom1, atom0):
                    if atom2 != atom0 and atom2 != -1:
                        paths[idx] = (atom0, atom1, atom2)
                    if atom2 != atom0:
                        idx += 1

            return paths

        # construct a list of paths starting from each connection point of length 3 and record the atom indices of the atoms in those paths
        for i, connection in enumerate(self.connections):
            paths = get_paths_length_3(connection)
            atom_paths[i][: len(paths)] = paths

        return atom_paths

    atom_downstream_of_conn: numpy.ndarray = attr.ib(kw_only=True)

    @atom_downstream_of_conn.default
    def _setup_atom_downstream_of_conn(self):
        n_conns = len(self.connections)
        atom_downstream_of_conn = numpy.full(
            (n_conns, self.n_atoms), -1, dtype=numpy.int32
        )
        for i in range(n_conns):
            i_conn_atom = self.atom_to_idx[self.connections[i].atom]
            if self.connections[i].name == "down":
                # walk up through the mainchain atoms
                mc_ats = self.properties.polymer.mainchain_atoms
                if mc_ats is None:
                    # weird case? The user has a "down" connection but no
                    # atoms are part of the mainchain?
                    atom_downstream_of_conn[i, :] = i_conn_atom
                else:
                    assert mc_ats[0] == self.connections[i].atom
                    if len(mc_ats) == 1:
                        # A cap has no atom farther along its backbone. Keep
                        # the undefined-depth sentinel instead of repeating
                        # the connection atom into a degenerate torsion.
                        atom_downstream_of_conn[i, 0] = i_conn_atom
                        continue
                    for j in range(self.n_atoms):
                        atom_downstream_of_conn[i, j] = self.atom_to_idx[
                            mc_ats[j] if j < len(mc_ats) else mc_ats[-1]
                        ]
            elif self.connections[i].name == "up":
                # walk up through the mainchain atoms untill we
                # hit the first mainchain atom and then report all
                # the other atoms downstream of the connection as the first
                mc_ats = self.properties.polymer.mainchain_atoms
                if mc_ats is None:
                    # weird case? The user has a "down" connection but no
                    # atoms are part of the mainchain?
                    atom_downstream_of_conn[i, :] = i_conn_atom
                else:
                    assert mc_ats[-1] == self.connections[i].atom
                    if len(mc_ats) == 1:
                        atom_downstream_of_conn[i, 0] = i_conn_atom
                        continue
                    for j in range(self.n_atoms):
                        atom_downstream_of_conn[i, j] = self.atom_to_idx[
                            (
                                mc_ats[len(mc_ats) - j - 1]
                                if j < len(mc_ats)
                                else mc_ats[0]
                            )
                        ]

            else:
                # we walk backwards through the parents of the the
                # connection atom; when we hit the root atom, just
                # keep going -- report all the other atoms downstream of
                # the connection as the root atom.
                parent = self.connections[i].atom
                parent_of = None
                for j in range(self.n_atoms):
                    atom_downstream_of_conn[i, j] = self.atom_to_idx[parent]
                    atom_index = atom_downstream_of_conn[i, j]
                    atom = parent
                    if self.icoors[atom_index].name == atom:
                        parent = self.icoors[atom_index].parent
                    else:
                        if parent_of is None:
                            parent_of = {x.name: x.parent for x in self.icoors}
                        parent = parent_of[atom]
        return atom_downstream_of_conn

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
        icoors_ancestors = numpy.full((len(self.icoors), 3), -1, dtype=numpy.int32)
        for i in range(len(self.icoors)):
            for j in range(3):
                at = (
                    self.icoors[i].parent
                    if j == 0
                    else (
                        self.icoors[i].grand_parent
                        if j == 1
                        else self.icoors[i].great_grand_parent
                    )
                )
                icoors_ancestors[i, j] = self.icoors_index[at]

        return icoors_ancestors

    icoors_geom: numpy.ndarray = attr.ib(kw_only=True)

    @icoors_geom.default
    def _setup_icoors_geom(self):
        icoors_geom = numpy.zeros((len(self.icoors), 3), dtype=numpy.float64)
        for i in range(len(self.icoors)):
            for j in range(3):
                icoors_geom[i, j] = (
                    self.icoors[i].phi
                    if j == 0
                    else (self.icoors[i].theta if j == 1 else self.icoors[i].d)
                )
        return icoors_geom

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


def _icoors_arrays(icoors):
    index = {icoor.name: i for i, icoor in enumerate(icoors)}
    ancestors = numpy.array(
        [
            (
                index[ic.parent],
                index[ic.grand_parent],
                index[ic.great_grand_parent],
            )
            for ic in icoors
        ],
        dtype=numpy.int32,
    ).reshape(len(icoors), 3)
    geom = numpy.array(
        [(ic.phi, ic.theta, ic.d) for ic in icoors], dtype=numpy.float64
    ).reshape(len(icoors), 3)
    return index, ancestors, geom


def _refined_from_raw_with_icoors(
    raw: RawResidueType,
    *,
    icoors_index=None,
    icoors_ancestors=None,
    icoors_geom=None,
    ideal_coords=None,
) -> RefinedResidueType:
    kwargs = {name: getattr(raw, name) for name in _RAW_FIELDS}
    if icoors_index is not None:
        kwargs["icoors_index"] = icoors_index
        kwargs["icoors_ancestors"] = icoors_ancestors
        kwargs["icoors_geom"] = icoors_geom
        kwargs["ideal_coords"] = ideal_coords
    return RefinedResidueType(**kwargs)


def refined_from_raw(raw: RawResidueType) -> RefinedResidueType:
    """Refine a raw residue without loading any framework or default database."""
    return _refined_from_raw_with_icoors(raw)


_REFINED = WeakIdentityLRU(capacity=512)
_RAW_FIELDS = tuple(field.name for field in attr.fields(RawResidueType))
_DERIVED_FIELDS = tuple(
    field.name
    for field in attr.fields(RefinedResidueType)
    if field.name not in _RAW_FIELDS
)


def _clone_refined(prototype: RefinedResidueType, copy_derived: bool):
    # Preserve raw-field sharing while giving each caller an independent instance
    # so in-place annotations cannot leak across ResidueTypeSets.
    result = copy.copy(prototype)
    if copy_derived:
        for name in _DERIVED_FIELDS:
            # Common refinement produces arrays, scalars and flat immutable-value
            # mappings/sets. Copy their storage without traversing chemistry again.
            setattr(result, name, copy.copy(getattr(prototype, name)))
    return result


def cached_refined_from_raw(raw, *, copy_derived: bool = True):
    # Raw records are mutable; include every input field so replacing geometry,
    # identities or connectivity on the same owner cannot reuse stale topology.
    inputs = tuple(getattr(raw, name) for name in _RAW_FIELDS)
    try:
        hash(inputs)
    except TypeError:
        return refined_from_raw(raw)
    prototype = _REFINED.get_or_create(raw, inputs, lambda: refined_from_raw(raw))
    return _clone_refined(prototype, copy_derived)


def _cached_refined_from_raw_batch(raws, *, copy_derived: bool = True):
    raws = list(raws)
    n = len(raws)
    if n <= 1:
        return [cached_refined_from_raw(r, copy_derived=copy_derived) for r in raws]

    results = [None] * n
    readiness_list = []
    misses = []
    with _REFINED._lock:
        entries = _REFINED._entries
        for i, raw in enumerate(raws):
            inputs = tuple(getattr(raw, name) for name in _RAW_FIELDS)
            try:
                hash(inputs)
            except TypeError:
                misses.append((i, raw, None))
                continue
            key = ((id(raw),), inputs)
            entry = entries.get(key)
            if entry is not None and entry[0][0]() is raw:
                entries.move_to_end(key)
                if len(entry) > 2 and entry[2]:
                    readiness_list.append(entry[2])
                results[i] = _clone_refined(entry[1], copy_derived)
            else:
                misses.append((i, raw, inputs))
    for readiness in readiness_list:
        _REFINED._wait_readiness(readiness)

    if misses:
        icoor_data = [_icoors_arrays(raw.icoors) for _, raw, _ in misses]
        coords_batch = _build_coords_from_icoors_batch(
            [(anc, geom) for _, anc, geom in icoor_data]
        )
        for (i, raw, inputs), (idx, anc, geom), coords in zip(
            misses, icoor_data, coords_batch
        ):

            def _build(
                _raw=raw, _idx=idx, _anc=anc, _geom=geom, _coords=coords
            ) -> RefinedResidueType:
                return _refined_from_raw_with_icoors(
                    _raw,
                    icoors_index=_idx,
                    icoors_ancestors=_anc,
                    icoors_geom=_geom,
                    ideal_coords=_coords,
                )

            if inputs is None:
                results[i] = _build()
            else:
                prototype = _REFINED.get_or_create(raw, inputs, _build)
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
