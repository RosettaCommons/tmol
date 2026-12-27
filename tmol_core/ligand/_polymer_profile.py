"""Declarative description of each polymer backbone the NCAA path supports.

A noncanonical polymer residue is prepared as a molecule: its polymer connections
are replaced by chemical stubs (caps), the ligand pipeline types and charges the
capped molecule, then the caps are stripped back to connections. A profile says
which atoms form the backbone, what the caps are, and what the resulting residue
type must declare.
"""

from tmol_core.chemical.default import default_patched_chemical_database

import functools
import logging
import math
from collections import Counter, deque
from typing import Optional, Tuple

import attr
import networkx as nx
import numpy
import biotite.structure as struc
from rdkit import Chem
from rdkit.Chem import rdFMCS
from atomworks.io.utils.atom_array_plus import concatenate_atom_array_plus
from atomworks.io.utils.link_chemistry import get_leaving_atom_groups

from tmol_core.chemical.bond_orders import _chemical_bond_orders, _order_name
from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.ligand._graph_utils import (
    _atom_type_elements,
    _bond_adjacency,
    _shortest_path,
)
from tmol_core.ligand._input_repair import _fit_missing_coordinates
from tmol_core.weak_identity_cache import WeakIdentityLRU

logger = logging.getLogger(__name__)

# Synthetic backbone/cap atoms remain part of the same residue instance.
_RESIDUE_IDENTITY = (
    "res_name",
    "chain_id",
    "res_id",
    "hetero",
    "ins_code",
    "sym_id",
    "transformation_id",
    "chain_iid",
)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class CapAtom:
    """One stub atom, placed by internal coordinates against three placed atoms."""

    name: str
    element: str
    refs: Tuple[str, ...]
    d: float
    angle: float
    dihedral: float
    bond_to: str
    bond_order: str = "SINGLE"


@attr.s(auto_attribs=True, frozen=True, slots=True)
class PolymerProfile:
    """How to cap, build and declare one class of polymer residue."""

    name: str
    polymer_type: str
    backbone_type: str
    reference_restype: Optional[str]
    mainchain_atoms: Tuple[str, ...]
    down: Optional[Tuple[str, str]]
    up: Optional[Tuple[str, str]]
    connection_bond_type: str
    caps: Tuple[CapAtom, ...]
    down_partner: Optional[str]
    up_partner: Optional[str]
    sidechain_root_atoms: Optional[Tuple[str, ...]]
    backbone_types: Tuple[Tuple[str, str], ...]
    amide_n_types: Tuple[str, str]
    backbone_h_types: Tuple[Tuple[str, str], ...]
    mainchain_torsions: Tuple[Tuple[str, Tuple[str, str, str, str]], ...]
    transplant_icoors: Tuple[str, ...]
    renamed_h_parents: Tuple[str, ...] = ()
    glycosidic_torsion: Optional[str] = None
    terminus_template_backbone: str = "alpha_aa"
    icoor_root: Optional[str] = None

    @property
    def cap_names(self):
        return tuple(c.name for c in self.caps)

    @property
    def connections(self):
        """(name, atom) of each polymer connection the backbone actually has."""
        return tuple(c for c in (self.down, self.up) if c is not None)

    @property
    def connection_partners(self):
        """(connection name, cap atom standing in for the neighbour) per connection."""
        return tuple(
            (conn[0], partner)
            for conn, partner in (
                (self.down, self.down_partner),
                (self.up, self.up_partner),
            )
            if conn is not None
        )

    def required_atoms(self):
        """Backbone atoms an input residue must carry to match this profile."""
        return frozenset(self.mainchain_atoms) | {a for _, a in self.connections}


def _canonical_alpha_residues(chemdb):
    """The database's own alpha amino acids, which the profile is read from."""
    return [
        r
        for r in chemdb.residues
        if r.name == r.base_name
        and r.properties.is_canonical
        and r.properties.polymer.is_polymer
        and r.properties.polymer.backbone_type == "alpha_aa"
    ]


def _commonest(counter):
    return counter.most_common(1)[0][0] if counter else None


def _stub_from_icoor(
    name, element, refs, icoor, dihedral, bond_to, order="SINGLE", distance=None
):
    """Build a cap stub from a reference residue's internal coordinates."""
    return CapAtom(
        name,
        element,
        refs,
        icoor.d if distance is None else distance,
        180.0 - math.degrees(icoor.theta),
        dihedral,
        bond_to,
        order,
    )


_POLYMER_PROFILE_CACHE = WeakIdentityLRU()


def _alpha_profile(chemdb) -> PolymerProfile:
    """Return the cached alpha-amino-acid profile derived from ``chemdb``."""
    return _POLYMER_PROFILE_CACHE.get_or_create(
        chemdb, "alpha", lambda: _build_alpha_profile(chemdb)
    )


def _common_mainchain_and_connections(chemdb, residues):
    element = _atom_type_elements(chemdb)
    mainchain = _commonest(
        Counter(r.properties.polymer.mainchain_atoms for r in residues)
    )
    connections = _commonest(
        Counter(
            tuple(
                (c.name, c.atom, c.type) for c in r.connections if c.atom in mainchain
            )
            for r in residues
        )
    )
    by_name = {name: (atom, kind) for name, atom, kind in connections}
    down_atom, bond_type = by_name["down"]
    up_atom, _ = by_name["up"]
    return element, mainchain, down_atom, up_atom, bond_type


def _build_alpha_profile(chemdb) -> PolymerProfile:  # noqa: C901
    residues = _canonical_alpha_residues(chemdb)
    if not residues:
        raise ValueError("the chemical database defines no alpha amino acids")
    element, mainchain, down_atom, up_atom, bond_type = (
        _common_mainchain_and_connections(chemdb, residues)
    )

    types = {}
    hydrogen_types = {}
    off_mainchain = Counter()
    residue_graphs = []
    for residue in residues:
        atom_types = {a.name: a.atom_type for a in residue.atoms}
        for name, atom_type in atom_types.items():
            types.setdefault(name, Counter())[atom_type] += 1
        adjacency = _bond_adjacency(residue.bonds, as_set=True)
        for a, b, *_ in residue.bonds:
            for atom, other in ((a, b), (b, a)):
                if atom in mainchain and element.get(atom_types.get(other, "")) == "H":
                    hydrogen_types.setdefault(atom, Counter())[atom_types[other]] += 1
        residue_graphs.append((atom_types, adjacency))
        for atom in mainchain:
            for other in adjacency[atom]:
                if other not in mainchain and element.get(atom_types[other]) == "O":
                    off_mainchain[other] += 1
    carbonyl = _commonest(off_mainchain)

    # the mainchain atom a sidechain hangs off: the one whose non-mainchain
    #    heavy neighbour is not that oxygen
    roots = Counter()
    for atom_types, adjacency in residue_graphs:
        for atom in mainchain:
            for other in adjacency[atom]:
                if (
                    other not in mainchain
                    and other != carbonyl
                    and element.get(atom_types.get(other, "")) != "H"
                ):
                    roots[atom] += 1
    sidechain_root = _commonest(roots)

    # a nitrogen already substituted is typed differently from one carrying a
    #    hydrogen, which is what tells proline from the rest
    n_types = types[down_atom].most_common()
    amide_n = (n_types[0][0], n_types[-1][0])

    icoors = {
        name: {i.name: i for i in r.icoors}
        for name, r in ((r.name, r) for r in residues)
    }
    shared = {}
    for name in (down_atom, up_atom, carbonyl, "down", "up", *mainchain):
        seen = Counter(
            (i[name].d, round(i[name].theta, 6)) for i in icoors.values() if name in i
        )
        if seen:
            shared[name] = next(
                i[name]
                for i in icoors.values()
                if name in i
                and (i[name].d, round(i[name].theta, 6)) == _commonest(seen)
            )

    return PolymerProfile(
        name="alpha_aa",
        polymer_type="amino_acid",
        backbone_type="alpha_aa",
        reference_restype=residues[0].name,
        mainchain_atoms=tuple(mainchain),
        down=("down", down_atom),
        up=("up", up_atom),
        connection_bond_type=bond_type,
        caps=(
            # the residue before, standing in across the down connection
            _stub_from_icoor(
                "CY",
                "C",
                (up_atom, sidechain_root, down_atom),
                shared["down"],
                180.0,
                down_atom,
            ),
            _stub_from_icoor(
                "OY",
                "O",
                (sidechain_root, down_atom, "CY"),
                shared[carbonyl],
                0.0,
                "CY",
                "DOUBLE",
            ),
            _stub_from_icoor(
                "CAY",
                "C",
                (sidechain_root, down_atom, "CY"),
                shared["up"],
                180.0,
                "CY",
                distance=shared[sidechain_root].d,
            ),
            # and the residue after, across the up connection
            _stub_from_icoor(
                "NM",
                "N",
                (down_atom, sidechain_root, up_atom),
                shared["up"],
                180.0,
                up_atom,
            ),
            _stub_from_icoor(
                "CM",
                "C",
                (sidechain_root, up_atom, "NM"),
                shared["down"],
                180.0,
                "NM",
                distance=shared[sidechain_root].d,
            ),
        ),
        down_partner="CY",
        up_partner="NM",
        sidechain_root_atoms=(sidechain_root,),
        backbone_types=tuple(
            (name, _commonest(types[name]))
            for name in (*mainchain, carbonyl)
            if name != down_atom
        ),
        amide_n_types=amide_n,
        backbone_h_types=tuple(
            (name, _commonest(hydrogen_types[name])) for name in sorted(hydrogen_types)
        ),
        renamed_h_parents=(down_atom,),
        mainchain_torsions=_generic_mainchain_torsions(tuple(mainchain)),
        transplant_icoors=(*mainchain, "up", carbonyl, "down"),
    )


def _cap_polymer_profile(
    atom_array, connection_atom: str, chemdb, *, graph=None
) -> PolymerProfile:
    """Build a profile for a terminal cap bonded through ``connection_atom``."""
    alpha = _alpha_profile(chemdb)
    backbone_types = dict(alpha.backbone_types)
    hydrogen_types = dict(alpha.backbone_h_types)
    _down_name, alpha_n = alpha.down
    _up_name, alpha_c = alpha.up

    adj, double, element = graph if graph is not None else _heavy_adjacency(atom_array)
    attaches_by_nitrogen = element.get(connection_atom) == "N"

    # the carbonyl oxygen makes a poor frame reference, so prefer any other
    #    heavy neighbour; an amide cap has none at all and the stub is placed
    #    against synthetic references instead
    neighbours = sorted(adj.get(connection_atom, ()))
    neighbour = next(
        (n for n in neighbours if n not in double.get(connection_atom, ())),
        next(iter(neighbours), None),
    )
    frame = tuple(x for x in (neighbour, connection_atom) if x is not None)
    stubs = {c.name: c for c in alpha.caps}

    if attaches_by_nitrogen:
        # the residue before it stands in across the bond
        caps = tuple(
            attr.evolve(stubs[name], refs=refs, bond_to=bond_to)
            for name, refs, bond_to in (
                ("CY", frame, connection_atom),
                ("OY", (*frame, "CY"), "CY"),
                ("CAY", (*frame, "CY"), "CY"),
            )
        )
        types = ((connection_atom, alpha.amide_n_types[0]),)
        h_types = ((connection_atom, hydrogen_types.get(alpha_n)),)
    else:
        caps = tuple(
            attr.evolve(stubs[name], refs=refs, bond_to=bond_to)
            for name, refs, bond_to in (
                ("NM", frame, connection_atom),
                ("CM", (*frame, "NM"), "NM"),
            )
        )
        carbonyl = next(
            (
                o
                for o in sorted(double.get(connection_atom, ()))
                if element.get(o) == "O"
            ),
            None,
        )
        carbonyl_type = next(
            (
                t
                for name, t in alpha.backbone_types
                if name not in alpha.mainchain_atoms
            ),
            None,
        )
        types = tuple(
            [(connection_atom, backbone_types[alpha_c])]
            + ([(carbonyl, carbonyl_type)] if carbonyl else [])
        )
        h_types = ()

    return PolymerProfile(
        name="cap",
        polymer_type=alpha.polymer_type,
        backbone_type="nonstandard_aa",
        reference_restype=None,
        # a cap does not continue the chain, so the atom it bonds through is
        #    the whole of its mainchain
        mainchain_atoms=(connection_atom,),
        down=("down", connection_atom) if attaches_by_nitrogen else None,
        up=None if attaches_by_nitrogen else ("up", connection_atom),
        connection_bond_type=alpha.connection_bond_type,
        caps=caps,
        down_partner="CY" if attaches_by_nitrogen else None,
        up_partner=None if attaches_by_nitrogen else "NM",
        sidechain_root_atoms=(),
        backbone_types=types,
        amide_n_types=(
            (alpha.amide_n_types[0], alpha.amide_n_types[0])
            if attaches_by_nitrogen
            else None
        ),
        backbone_h_types=h_types,
        mainchain_torsions=(),
        transplant_icoors=(),
        renamed_h_parents=(connection_atom,) if attaches_by_nitrogen else (),
    )


def _place_atom(a, b, c, d, angle, dihedral):
    """Place a point at distance d from c, angle b-c-x, dihedral a-b-c-x."""
    ang = math.radians(angle)
    dih = math.radians(dihedral)
    bc = c - b
    bc = bc / numpy.linalg.norm(bc)
    n = numpy.cross(b - a, bc)
    n = n / numpy.linalg.norm(n)
    m = numpy.cross(n, bc)
    offset = numpy.array(
        [
            -d * math.cos(ang),
            d * math.sin(ang) * math.cos(dih),
            d * math.sin(ang) * math.sin(dih),
        ]
    )
    return c + offset[0] * bc + offset[1] * m + offset[2] * n


def _synthetic_reference(b, c=None):
    """Return a synthetic frame point off ``b`` (or off the ``b-c`` axis)."""
    if c is None:
        return b + numpy.array([1.0, 0.0, 0.0])
    axis = c - b
    axis = axis / numpy.linalg.norm(axis)
    trial = numpy.array([1.0, 0.0, 0.0])
    if abs(float(numpy.dot(trial, axis))) > 0.9:
        trial = numpy.array([0.0, 1.0, 0.0])
    perp = numpy.cross(axis, trial)
    return b + perp / numpy.linalg.norm(perp)


_PROLINE_LIKE_RING_SIZES = (4, 5, 6)
_HYDROGEN_ELEMENTS = ("H", "D")


def _heavy_adjacency(atom_array):
    """Heavy-atom adjacency, and the heavy neighbours reached by a double bond."""
    names = atom_array.atom_name.tolist()
    element = dict(zip(names, atom_array.element.tolist()))
    adj: dict = {}
    double: dict = {}
    for i, j, order in atom_array.bonds.as_array().tolist():
        a, b = names[i], names[j]
        if element.get(a) in _HYDROGEN_ELEMENTS or element.get(b) in _HYDROGEN_ELEMENTS:
            continue
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
        if order == struc.BondType.DOUBLE:
            double.setdefault(a, set()).add(b)
            double.setdefault(b, set()).add(a)
    return adj, double, element


def _has_acyl_double_bond(atom, double, element):
    """C=O and C=S occupy the same backbone site during polymer capping."""
    return any(element[n].strip().upper() in ("O", "S") for n in double.get(atom, ()))


def _can_cap_through(atom_array, atom: str, double, element) -> bool:
    """Whether a terminating residue's only bond can be a peptide bond: through a carbon
    only with its C=O/C=S (not 5T4J's PLP C4A aldimine); untyped bonds keep the cap."""
    if element.get(atom, "").strip().upper() != "C":
        return True
    index = numpy.flatnonzero(atom_array.atom_name == atom)
    if (
        len(index)
        and (atom_array.bonds.get_bonds(int(index[0]))[1] == struc.BondType.ANY).any()
    ):
        return True
    return _has_acyl_double_bond(atom, double, element)


def _smallest_ring_size(adj, start: str, end: str) -> Optional[int]:
    """Return the size of the smallest ring containing ``start``-``end``, or None."""
    ring = _smallest_ring_through(adj, start, end)
    return None if ring is None else len(ring)


def _ring_substituent_on_nitrogen(adj, element, n_atom: str, ca_atom: str):
    """Return ``(substituent, ring_size)`` for the heavy substituent on amide ``N``."""
    for substituent in sorted(adj.get(n_atom, ())):
        if substituent == ca_atom or element.get(substituent) == "H":
            continue
        return substituent, _smallest_ring_size(adj, n_atom, ca_atom)
    return None, None


def _nitrogen_is_unmodified(adj, element, n_atom: str, ca_atom: str) -> bool:
    """Whether every heavy substituent on the amide N closes a small ring."""
    substituent, ring = _ring_substituent_on_nitrogen(adj, element, n_atom, ca_atom)
    return substituent is None or ring in _PROLINE_LIKE_RING_SIZES


def _alpha_backbone_atoms(graph, connection_atoms):
    """Return ``(N, CA, C)`` of an unmodified alpha backbone, or None."""
    adj, double, element = graph

    for n_atom in sorted(a for a in adj if element.get(a) == "N"):
        for ca_atom in sorted(adj[n_atom]):
            if element.get(ca_atom) != "C":
                continue
            for c_atom in sorted(adj[ca_atom]):
                if c_atom == n_atom or element.get(c_atom) != "C":
                    continue
                # the up connection sits on a carbonyl carbon
                if not any(element.get(o) == "O" for o in double.get(c_atom, ())):
                    continue
                if connection_atoms and not set(connection_atoms) <= {n_atom, c_atom}:
                    continue
                if not _nitrogen_is_unmodified(adj, element, n_atom, ca_atom):
                    continue
                return (n_atom, ca_atom, c_atom)
    return None


def _nitrogen_has_hydrogen_capacity(atom_array, nitrogen: str) -> Optional[bool]:
    """Return True if ``nitrogen`` can carry H, False if saturated, or None if unsupported."""
    names = {i: str(n) for i, n in enumerate(atom_array.atom_name)}
    indices = {name: i for i, name in names.items()}
    elements = {
        str(n): str(e) for n, e in zip(atom_array.atom_name, atom_array.element)
    }
    index = indices.get(nitrogen)
    if index is None or atom_array.bonds is None:
        return None

    heavy_bonds = []
    for i, j, order in atom_array.bonds.as_array():
        i, j = int(i), int(j)
        if index not in (i, j):
            continue
        other = names[j if i == index else i]
        if elements.get(other) in _HYDROGEN_ELEMENTS:
            return True
        heavy_bonds.append((other, int(order)))

    contributions = {
        int(struc.BondType.SINGLE): 1.0,
        int(struc.BondType.DOUBLE): 2.0,
        int(struc.BondType.TRIPLE): 3.0,
        int(struc.BondType.AROMATIC): 1.5,
        int(struc.BondType.AROMATIC_SINGLE): 1.5,
        int(struc.BondType.AROMATIC_DOUBLE): 1.5,
    }
    if not heavy_bonds or any(order not in contributions for _, order in heavy_bonds):
        return None
    aromatic = (
        int(struc.BondType.AROMATIC),
        int(struc.BondType.AROMATIC_SINGLE),
        int(struc.BondType.AROMATIC_DOUBLE),
    )
    if any(order in aromatic for _, order in heavy_bonds):
        return False
    heavy_degree: dict = {}
    for first, second, _order in atom_array.bonds.as_array():
        for owner, neighbour in ((int(first), int(second)), (int(second), int(first))):
            if elements.get(names[neighbour]) not in _HYDROGEN_ELEMENTS:
                heavy_degree[names[owner]] = heavy_degree.get(names[owner], 0) + 1
    if any(
        order != int(struc.BondType.SINGLE)
        and elements.get(other) == "C"
        and heavy_degree.get(other, 0) <= 1
        for other, order in heavy_bonds
    ):
        return None
    if "charge" not in atom_array.get_annotation_categories():
        return None
    target_valence = {0: 3, 1: 4}.get(atom_array.charge[index])
    if target_valence is None:
        return None
    valence = sum(contributions[order] for _, order in heavy_bonds)
    return (
        True
        if valence < target_valence
        else False if valence == target_valence else None
    )


def _chain_end_candidates(atom_array, known: str, graph=None) -> Optional[list]:
    """Return candidate atoms for the opposite polymer connection, or None if unsupported."""
    adj, double, element = graph if graph is not None else _heavy_adjacency(atom_array)
    if element.get(known) == "N":
        candidates = [
            c
            for c in sorted(adj)
            if element.get(c) == "C"
            and any(element.get(o) == "O" for o in double.get(c, ()))
            and not any(element.get(n) == "N" for n in adj[c])
        ]
    else:
        states = {
            n: _nitrogen_has_hydrogen_capacity(atom_array, n)
            for n in sorted(element)
            if element.get(n) == "N" and n != known
        }
        if any(state is None for state in states.values()):
            return None
        candidates = [n for n, state in states.items() if state]
    return [c for c in candidates if c != known]


def _completed_connection_atoms(atom_array, connection_atoms):
    """Infer the missing polymer connection atom when only one end is bonded."""
    if not connection_atoms or len(connection_atoms) != 1:
        return connection_atoms
    known = next(iter(connection_atoms))
    graph = _heavy_adjacency(atom_array)
    return _select_connection_atoms(
        atom_array,
        graph,
        connection_atoms,
        known,
        _chain_end_candidates(atom_array, known, graph),
    )


def _select_connection_atoms(atom_array, graph, connection_atoms, known, candidates):
    if not candidates:
        return connection_atoms
    if len(candidates) == 1:
        return frozenset({known, candidates[0]})
    res_name = str(atom_array.res_name[0]) if len(atom_array) else ""
    conventional = [
        c
        for c in candidates
        if _alpha_backbone_atoms(graph, frozenset({known, c})) is not None
    ]
    if len(conventional) == 1:
        _warn_terminal_ambiguity(res_name, tuple(sorted(candidates)), conventional[0])
        return frozenset({known, conventional[0]})
    _warn_terminal_ambiguity(res_name, tuple(sorted(candidates)), None)
    return connection_atoms


@functools.cache
def _warn_terminal_ambiguity(res_name: str, candidates: tuple, chosen: Optional[str]):
    """Report, once per case, a terminal residue whose far end chemistry cannot pick."""
    logger.warning(
        "%s is seen only at a chain terminus and %s could each carry its other "
        "connection; %s. A copy of the residue in a chain would settle it.",
        res_name or "this residue",
        ", ".join(candidates),
        (
            f"it is read as the conventional backbone through {chosen}"
            if chosen is not None
            else "none of them is a conventional backbone, so it cannot be told apart"
        ),
    )


def _mainchain_path(graph, connection_atoms) -> Optional[Tuple[str, ...]]:
    """Shortest bonded heavy-atom path between the backbone's two ends."""
    if not connection_atoms or len(connection_atoms) != 2:
        return None
    adj, double, element = graph
    start, end = _orient_connections(sorted(connection_atoms), double, element)
    if start not in adj or end not in adj:
        return None
    return _shortest_path(adj, start, end)


def _orient_connections(ends, double, element):
    """Order the two connection atoms from down (amine) to up (carbonyl)."""
    first, second = ends
    nitrogens = [e for e in ends if element.get(e) == "N"]
    if len(nitrogens) == 1:
        return nitrogens[0], (second if nitrogens[0] == first else first)
    carbonyls = [
        e for e in ends if any(element.get(o) == "O" for o in double.get(e, ()))
    ]
    if len(carbonyls) == 1:
        return (second if carbonyls[0] == first else first), carbonyls[0]
    return first, second


def _generic_mainchain_torsions(path):
    """Return ``phi, theta.., psi, omega`` torsion tuples for an arbitrary mainchain."""
    if len(path) < 3:
        return ()
    out = [("phi", ("down:0", path[0], path[1], path[2]))]
    for i, start in enumerate(range(1, len(path) - 2), start=1):
        out.append((f"theta{i}", (path[start - 1], *path[start : start + 3])))
    out.append(("psi", (path[-3], path[-2], path[-1], "up:0")))
    out.append(("omega", (path[-2], path[-1], "up:0", "up:1")))
    return tuple(out)


def _generic_polymer_profile(path, element=None, chemdb=None) -> PolymerProfile:
    """Build a nonstandard polymer profile for a custom mainchain path."""
    first, last = path[0], path[-1]
    if element is not None and any(element.get(a) == "P" for a in path) and chemdb:
        if element.get(last) == "P" and element.get(first) != "P":
            path = tuple(reversed(path))
        return _generic_na_profile(path, chemdb)
    return PolymerProfile(
        name="nonstandard_aa",
        polymer_type="amino_acid",
        backbone_type="nonstandard_aa",
        reference_restype=None,
        mainchain_atoms=tuple(path),
        down=("down", first),
        up=("up", last),
        connection_bond_type="AROMATIC",
        caps=(
            CapAtom("CY", "C", (path[2], path[1], first), 1.335, 121.0, 180.0, first),
            CapAtom(
                "OY", "O", (path[1], first, "CY"), 1.231, 123.0, 0.0, "CY", "DOUBLE"
            ),
            CapAtom("CAY", "C", (path[1], first, "CY"), 1.508, 116.0, 180.0, "CY"),
            CapAtom("NM", "N", (path[-3], path[-2], last), 1.335, 116.2, 180.0, last),
            CapAtom("CM", "C", (path[-2], last, "NM"), 1.449, 121.7, 180.0, "NM"),
        ),
        down_partner="CY",
        up_partner="NM",
        sidechain_root_atoms=None,
        backbone_types=(),
        amide_n_types=None,
        backbone_h_types=(),
        mainchain_torsions=_generic_mainchain_torsions(path),
        transplant_icoors=(),
    )


_CANONICAL_ALPHA_BACKBONE = ("N", "CA", "C", "O")


def _backbone_graph(profile, reference):
    """Heavy bonds within the reference backbone, before polymer connections."""
    graph = nx.Graph()
    graph.add_nodes_from(profile.required_atoms())
    graph.add_nodes_from(name for name, _ in profile.backbone_types)
    for a, b, order, *_ in reference.bonds:
        if a in graph and b in graph:
            graph.add_edge(a, b, order=_order_name(order))
    return graph


def _canonical_backbone_renames(atom_array, profile, chemdb, connection_atoms=None):
    """Resolve declared backbone aliases before donating missing reference atoms."""
    if profile.backbone_type == "alpha_aa":
        return _canonical_alpha_renames(atom_array, connection_atoms)
    reference = next(
        (r for r in chemdb.residues if r.name == profile.reference_restype), None
    )
    if reference is None:
        return {}
    names = set(atom_array.atom_name)
    backbone = {name for name, _ in profile.backbone_types}
    renames = {}
    for alias in reference.atom_aliases:
        if alias.name not in backbone or alias.alt_name not in names:
            continue
        if alias.name in names or alias.name in renames.values():
            raise ValueError(
                f"{atom_array.res_name[0]}: multiple atoms map to backbone "
                f"atom {alias.name!r}, including {alias.alt_name!r}"
            )
        renames[alias.alt_name] = alias.name
    if profile.polymer_type == "nucleic_acid":
        adjacency, double, elements = _heavy_adjacency(atom_array)
        path, _ = _na_sugar_mainchain(adjacency, elements)
        if (
            path is not None
            and tuple(path[1:]) == profile.mainchain_atoms[1:]
            and elements.get(path[0]) == "P"
        ):
            phosphate = profile.mainchain_atoms[0]
            if path[0] != phosphate:
                if phosphate in names or phosphate in renames.values():
                    raise ValueError(
                        f"{atom_array.res_name[0]}: multiple atoms map to phosphate {phosphate}"
                    )
                renames[path[0]] = phosphate
            neighbors = set(_backbone_graph(profile, reference)[phosphate])
            # At a free terminus the extra oxygen must remain available
            # to leave during capping, even when a substituent has a new name.
            if len(adjacency[path[0]]) > len(neighbors):
                return renames
            source_oxygens = sorted(
                (
                    n
                    for n in adjacency[path[0]]
                    if elements.get(n) == "O"
                    and len(adjacency[n]) == 1
                    and n not in renames
                    and n not in backbone
                ),
                key=lambda n: (n not in double.get(path[0], ()), n),
            )
            target_oxygens = sorted(
                neighbors - set(profile.mainchain_atoms) - names - set(renames.values())
            )
            if len(source_oxygens) == len(target_oxygens):
                renames.update(zip(source_oxygens, target_oxygens))
    return renames


def _canonical_alpha_renames(atom_array, connection_atoms=None) -> dict:
    """``{actual name: canonical name}`` for an alpha backbone, or empty.

    The input names are kept as aliases, so a structure that spells them
    otherwise still resolves onto the renamed atoms.
    """
    if atom_array.bonds is None:
        return {}
    graph = _heavy_adjacency(atom_array)
    found = _alpha_backbone_atoms(graph, connection_atoms)
    if found is None:
        return {}
    _adj, double, element = graph
    n_atom, ca_atom, c_atom = found
    o_atom = next(
        (o for o in sorted(double.get(c_atom, ())) if element.get(o) == "O"), None
    )
    names = {str(n) for n in atom_array.atom_name}
    res_name = str(atom_array.res_name[0]) if len(atom_array) else "residue"

    renames = {}
    for actual, canonical in zip(
        (n_atom, ca_atom, c_atom, o_atom), _CANONICAL_ALPHA_BACKBONE
    ):
        if actual is None or actual == canonical:
            continue
        if canonical in names:
            raise ValueError(
                f"{res_name}: {canonical!r} is a reserved backbone name for "
                f"noncanonical residues; the backbone {canonical} here is "
                f"{actual!r}, so the atom already called {canonical!r} has to be "
                "renamed in the input"
            )
        renames[actual] = canonical
    return renames


# the name the wildcard row uses; a ring atom called this already matches
_CANONICAL_RING_ATOM = "CD"


def _ring_nitrogen_angle_atom(atom_array, connection_atoms=None) -> Optional[str]:
    """The ring atom on the amide N whose angle no wildcard row will match.

    Cartbonded reaches across the peptide bond by atom name, so the angle at a
    ring nitrogen is only scored when its ring atom is called CD. Naming it
    anything else drops the term; returning it here lets the residue carry its
    own copy of the row instead. None when the row already matches, or when
    there is no ring.
    """
    if atom_array.bonds is None:
        return None
    graph = _heavy_adjacency(atom_array)
    found = _alpha_backbone_atoms(graph, connection_atoms)
    if found is None:
        return None
    adj, _double, element = graph
    n_atom, ca_atom, _c_atom = found
    substituent, _ring = _ring_substituent_on_nitrogen(adj, element, n_atom, ca_atom)
    if substituent is None or substituent == _CANONICAL_RING_ATOM:
        return None
    return substituent


# Wildcard row groups: attribute, atom count, and whether the
#    row may be read from the partner's side. An improper names its centre at
#    atm3 and reversing the atoms would move it, so it is never flipped.
_WILDCARD_GROUPS = (
    ("length", "length_parameters", 2, True),
    ("angle", "angle_parameters", 3, True),
    ("torsion", "torsion_parameters", 4, True),
    ("improper", "improper_parameters", 4, False),
)


def _substituted_wildcard_rows(cartbonded_db, canonical, replacement, present):
    """Wildcard rows naming ``canonical`` on this residue, under its own name.

    ``canonical`` is one name or several standing in for a single atom.
    A row naming two of them describes a different residue and is omitted.

    The rows spanning a peptide bond are matched by name, so a residue that
    calls the atom something else is passed over. Copying them with the name it
    does use, values and all, puts the terms back without inventing any.
    """
    wildcard = cartbonded_db.residue_params.get("wildcard")
    if wildcard is None:
        return {}

    def flip(atoms):
        """The same term read from the other residue's side."""
        return tuple(
            atom[1:] if atom.startswith("+") else "+" + atom for atom in reversed(atoms)
        )

    names = (canonical,) if isinstance(canonical, str) else tuple(canonical)
    mapping = {name: replacement for name in names}

    def rename(atoms, may_flip):
        # a row naming the atom on the partner's side describes this residue
        #    when read the other way round, which is how the kernel matches it
        if may_flip and any(f"+{name}" in atoms for name in names):
            atoms = flip(atoms)
        matched = [name for name in names if name in atoms]
        if not matched:
            return None
        if len(matched) > 1:
            return None
        out = []
        for atom in atoms:
            if atom.startswith("+"):
                out.append(atom)
            elif atom in mapping:
                out.append(mapping[atom])
            elif atom not in present:
                return None
            else:
                out.append(atom)
        return tuple(out)

    rows: dict = {group: [] for group, _attr, _n, _flip in _WILDCARD_GROUPS}
    for group, attribute, n_atoms, may_flip in _WILDCARD_GROUPS:
        for params in getattr(wildcard, attribute):
            atoms = rename(
                tuple(getattr(params, "atm%d" % (i + 1)) for i in range(n_atoms)),
                may_flip,
            )
            if atoms:
                rows[group].append((atoms, params))
    return rows


def _noncanonical_junction_substitutions(residue_type, atom_type_index, source=None):
    """Map peptide junction frames onto their bonded, retained chemical atoms.

    Only carbonyl-carbon and amine-nitrogen junctions borrow peptide rows.
    A changed neighbor name also needs a mapping, even if C/N itself retains
    its canonical name. Other polymer chemistries require their own parameters.
    """
    # Use retained atoms, including generated H, but prefer source bond orders:
    # Rosetta labels some conjugated single bonds DOUBLE for parameter output.
    mainchain = tuple(residue_type.properties.polymer.mainchain_atoms or ())
    if not mainchain:
        return []
    elements = {
        atom.name: atom_type_index[atom.atom_type].element
        for atom in residue_type.atoms
    }
    conns = {c.name: c.atom for c in residue_type.connections}
    source_orders = (
        {
            frozenset((source.atom_name[a], source.atom_name[b])): struc.BondType(
                order
            ).name
            for a, b, order in source.bonds.as_array()
        }
        if source is not None
        else {}
    )
    neighbors = {name: {} for name in elements}
    for a, b, order, *_ in residue_type.bonds:
        order = source_orders.get(frozenset((a, b)), _order_name(order))
        neighbors[a][b] = order
        neighbors[b][a] = order

    def retain(mapping):
        if any(k != v for k, v in mapping.items()):
            subs.append(mapping)

    subs = []
    upper = conns.get("up")
    if upper == mainchain[-1] and elements.get(upper) == "C":
        bonded = neighbors[upper]
        oxygens = [
            atom
            for atom, order in bonded.items()
            if elements[atom] == "O" and order == "DOUBLE"
        ]
        carbons = sorted(
            atom
            for atom, order in bonded.items()
            if elements[atom] == "C" and order == "SINGLE"
        )
        before = mainchain[-2] if len(mainchain) > 1 else next(iter(carbons), None)
        if len(oxygens) == 1 and (before is None or before in carbons):
            mapping = {"C": upper, "O": oxygens[0]}
            if before is not None:
                mapping["CA"] = before
            retain(mapping)

    lower = conns.get("down")
    if lower == mainchain[0] and elements.get(lower) == "N":
        bonded = neighbors[lower]
        carbons = sorted(atom for atom in bonded if elements[atom] == "C")
        after = mainchain[1] if len(mainchain) > 1 else next(iter(carbons), None)
        if (after is None or after in carbons) and all(
            order == "SINGLE" for order in bonded.values()
        ):
            mapping = {"N": lower}
            if after is not None:
                mapping["CA"] = after
            # A cyclic amine cap has the same second N neighbor as proline.
            # Its own source name must not suppress that angle or improper.
            if len(mainchain) == 1 and len(carbons) == 2:
                other = next(atom for atom in carbons if atom != after)
                ring = any(
                    {a, b} == {lower, other} and in_ring
                    for a, b, _order, in_ring in residue_type.bonds
                )
                mapping["CD" if ring else "CN"] = other
            hydrogens = sorted(atom for atom in bonded if elements[atom] == "H")
            if hydrogens:
                mapping["H"] = "H" if "H" in hydrogens else hydrogens[0]
            retain(mapping)
            if len(mainchain) == 1:
                # A primary amide cap has two equivalent N-bound hydrogens.
                subs.extend({"H": h} for h in hydrogens if h != mapping.get("H"))
    return subs


def _profile_for_atom_array(
    atom_array, connection_atoms=None, chemdb=None
) -> Optional[PolymerProfile]:
    """The profile describing this residue's backbone, or None."""
    if chemdb is None:
        chemdb = default_patched_chemical_database()
    # Recognize the nucleotide before sugars (AAB's C1' hydroxyl) and peptide ends
    # (a terminal nucleotide's base amine is not its backbone).
    graph = _heavy_adjacency(atom_array)
    adj, double, element = graph
    path, ring = _na_sugar_mainchain(adj, element) if connection_atoms else (None, None)
    kind = _sugar_backbone_kind(adj, element, connection_atoms, path, ring)
    if kind is not None:
        return _na_profile_for_structure(
            adj, element, path, connection_atoms, _na_profile(chemdb, kind)
        )
    # a sugar has no backbone; its attachments carry its topology instead
    if _is_carbohydrate(adj, element, connection_atoms):
        return None
    if connection_atoms and len(connection_atoms) == 1:
        known = next(iter(connection_atoms))
        # nothing to continue the chain with: this residue terminates it
        candidates = _chain_end_candidates(atom_array, known, graph)
        if candidates == []:
            if not _can_cap_through(atom_array, known, double, element):
                return None
            return _cap_polymer_profile(atom_array, known, chemdb, graph=graph)
        connection_atoms = _select_connection_atoms(
            atom_array, graph, connection_atoms, known, candidates
        )
    if _alpha_backbone_atoms(graph, connection_atoms) is not None:
        return _alpha_profile(chemdb)
    path = _mainchain_path(graph, connection_atoms)
    if path is not None and len(path) >= 3:
        return _generic_polymer_profile(path, element, chemdb)
    return None


def _na_profile_for_structure(adjacency, elements, path, connection_atoms, profile):
    """Drop a polymer port the structure cannot use: the 5' one of a substituted phosphate
    or 5' oxygen, the 3' one of a 3'-deoxy sugar (DDG, DOC) or substituted 3' oxygen."""
    if profile is None:
        return profile
    if profile.up is not None and elements.get(path[-1]) != "O":
        # no 3' oxygen: the backbone ends at C3', so nothing may graft one on
        profile = _without_atom(_without_connection(profile, "up"), profile.up[1])
    elif profile.up is not None and adjacency[path[-1]] - {path[-2]}:
        # 1HQ1 B:178 CCC: a substituted 3' oxygen (2',3'-cyclic phosphate) has no port
        profile = _without_connection(profile, "up")
    if (
        profile.down is not None
        and elements.get(path[0]) == "O"
        and adjacency[path[0]] - {path[1]}
    ):
        # a 5'-O ether (1CX5 A:7 MMT's O5'-N) leaves no room to graft a phosphate on
        profile = _without_connection(profile, "down")
        for atom, _type in tuple(profile.backbone_types):
            if atom not in elements:
                profile = _without_atom(profile, atom)
        return profile
    if (
        profile.down is None
        or elements.get(path[0]) != "P"
        or path[0] in (connection_atoms or ())
    ):
        return profile
    substituted = any(
        elements.get(neighbor) == "O"
        and neighbor != path[1]
        and len(adjacency[neighbor]) > 1
        for neighbor in adjacency[path[0]]
    )
    return _without_connection(profile, "down") if substituted else profile


def _without_atom(profile, atom):
    """The profile with a backbone atom the residue lacks no longer described."""
    return attr.evolve(
        profile,
        mainchain_atoms=tuple(a for a in profile.mainchain_atoms if a != atom),
        backbone_types=tuple(t for t in profile.backbone_types if t[0] != atom),
        backbone_h_types=tuple(t for t in profile.backbone_h_types if t[0] != atom),
        transplant_icoors=tuple(a for a in profile.transplant_icoors if a != atom),
    )


def _without_connection(profile, which):
    """The profile with its down or up port, and what stands across it, removed."""
    connection = getattr(profile, which)
    blocked = {connection[1]}
    caps = []
    for cap in profile.caps:
        if cap.bond_to in blocked:
            blocked.add(cap.name)
        else:
            caps.append(cap)
    return attr.evolve(
        profile,
        **{which: None, f"{which}_partner": None},
        caps=tuple(caps),
        mainchain_torsions=tuple(
            (name, atoms)
            for name, atoms in profile.mainchain_torsions
            if not any(
                atom.startswith(connection[0] + ":") or atom in blocked
                for atom in atoms
            )
        ),
    )


def _na_sugar_mainchain(adjacency, element):
    """The nucleotide mainchain, found from the sugar ring alone.

    Returns (path, ring) with the path running 5' to 3' -- P-O5'-C5'-C4'-C3'-O3',
    or the same without the phosphate, which a residue seen only at a 5'
    terminus does not have, or without O3', which a 3'-deoxy sugar (DDG) lacks.
    Derived from the ring rather than from the connections, since a residue at
    a chain end has only one of those and the missing one is exactly what has
    to be worked out.
    """
    # a sugar with its 3' oxygen is preferred over one read without it
    rings = _five_rings(adjacency, element)
    for require_o3 in (True, False):
        for ring in rings:
            found = _sugar_path(adjacency, element, ring, require_o3)
            if found is not None:
                return found, tuple(ring)
    return None, None


def _sugar_path(adjacency, element, ring, require_o3):
    """P-O5'-C5'-C4'-C3'(-O3') on this ring, or None."""
    hetero = next(a for a in ring if element.get(a) != "C")
    for c3 in ring:
        if c3 == hetero:
            continue
        exocyclic_o = [
            n for n in sorted(adjacency[c3]) if n not in ring and element.get(n) == "O"
        ]
        if require_o3 != bool(exocyclic_o):
            continue
        for c4 in sorted(adjacency[c3] & ring):
            if c4 == hetero or hetero not in adjacency[c4]:
                continue
            for c5 in sorted(adjacency[c4] - ring):
                if element.get(c5) != "C":
                    continue
                for o5 in sorted(adjacency[c5]):
                    if element.get(o5) != "O" or o5 in ring:
                        continue
                    for o3 in exocyclic_o or [None]:
                        path = [o5, c5, c4, c3] + ([o3] if o3 is not None else [])
                        if len(set(path)) != len(path):
                            continue
                        phosphate = [
                            n for n in sorted(adjacency[o5]) if element.get(n) == "P"
                        ]
                        return tuple(phosphate[:1] + path)
    return None


def _hetero_carbon_rings(adjacency, element, sizes, *, oxygen_only: bool = False):
    """Yield ``(hetero, carbon_path)`` for rings of given sizes closed by one heteroatom."""
    for hetero in sorted(adjacency):
        elem = element.get(hetero)
        if oxygen_only:
            if elem != "O":
                continue
        elif elem in ("C", "H", None):
            continue
        neighbours = sorted(n for n in adjacency[hetero] if element.get(n) == "C")
        if len(neighbours) != 2:
            continue
        path = _shortest_path(
            {a: bs - {hetero} for a, bs in adjacency.items()},
            neighbours[0],
            neighbours[1],
        )
        if path is None or len(path) + 1 not in sizes:
            continue
        if all(element.get(a) == "C" for a in path):
            yield hetero, path


def _five_rings(adjacency, element):
    """Five-membered rings carrying exactly one non-carbon, in name order."""
    return [
        {hetero, *path}
        for hetero, path in _hetero_carbon_rings(adjacency, element, (5,))
    ]


_SUGAR_RING_SIZES = (5, 6)


def _sugar_ring(adjacency, element):
    """Return ``(ring_oxygen, carbon_path)`` for a 5- or 6-membered sugar ring."""
    return next(
        _hetero_carbon_rings(adjacency, element, _SUGAR_RING_SIZES, oxygen_only=True),
        None,
    )


def _is_carbohydrate(adjacency, element, connection_atoms) -> bool:
    """Return whether ``atom_array`` has a furanose/pyranose ring with an anomeric carbon."""
    ring = _sugar_ring(adjacency, element)
    if ring is None:
        return False
    ring_oxygen, carbons = ring
    ring_atoms = {ring_oxygen, *carbons}
    attached = frozenset(connection_atoms or ())
    return any(
        carbon in attached
        or any(
            element.get(other) == "O" and other not in ring_atoms
            for other in adjacency[carbon]
        )
        for carbon in adjacency[ring_oxygen]
        if carbon in ring_atoms
    )


def _na_backbone_kind(atom_array, connection_atoms) -> Optional[str]:
    """Return ``"dna"`` or ``"rna"`` if ``atom_array`` has a standard nucleotide backbone."""
    if not connection_atoms:
        return None
    adjacency, _double, element = _heavy_adjacency(atom_array)
    return _sugar_backbone_kind(
        adjacency, element, connection_atoms, *_na_sugar_mainchain(adjacency, element)
    )


def _sugar_backbone_kind(adjacency, element, connection_atoms, path, ring):
    if path is None or not set(connection_atoms) <= {path[0], path[-1]}:
        return None
    c4, c3 = [atom for atom in path if atom in ring][-2:]
    c2 = next(atom for atom in adjacency[c3] & set(ring) if atom != c4)
    exocyclic_oxygen = any(
        element.get(other_atom) == "O"
        for other_atom in adjacency[c2]
        if other_atom not in ring
    )
    return "rna" if exocyclic_oxygen else "dna"


def _resolve_cap_names(profile: PolymerProfile, existing):
    """Map each cap atom to a unique name not present in ``existing``."""
    taken = set(existing)
    resolved = {}
    for cap in profile.caps:
        name = cap.name
        suffix = 0
        while name in taken:
            suffix += 1
            name = f"{cap.name}{suffix}"
        resolved[cap.name] = name
        taken.add(name)
    return resolved


def _declared_if_tied(atom_array, anchor, leaving):
    """Tied leaving candidates narrowed to the one the component definition declares.

    6C8D A:1 LCC: O1P and OXT tie at P; the input-scoped template identifies
    OXT as leaving after its graph is matched against the linked copies.
    """
    template = getattr(atom_array, "_custom_ccd_registry", {}).get(
        str(atom_array.res_name[0])
    )
    if len(leaving) < 2 or template is None:
        return leaving
    groups = get_leaving_atom_groups(template).get(anchor, ())
    declared = [n for n in leaving if any(n in group for group in groups)]
    return declared if len(declared) == 1 else leaving


def _cap_residue(
    atom_array, profile: PolymerProfile, *, include_coordinates=True, rebuilt=()
):
    """Return (capped heavy-atom AtomArray, cap name mapping).

    Hydrogens are dropped: the pipeline derives a SMILES from heavy atoms and the
    bond table, then re-protonates. Source annotations survive for retained
    atoms; synthetic cap annotations start empty/zero except residue identity.
    With ``include_coordinates=False``, return all-NaN coordinates without
    constructing geometric frames, for topology-only parameter generation.
    """
    names = {str(n) for n in atom_array.atom_name}
    missing = sorted(profile.required_atoms() - names)
    if missing:
        raise ValueError(f"residue is missing backbone atom(s) {missing}")
    if atom_array.bonds is None or (
        atom_array.array_length() > 1 and atom_array.bonds.get_bond_count() == 0
    ):
        raise ValueError(
            "residue carries no bond table; read the structure with "
            "include_bonds=True so its chemistry can be derived"
        )
    cap_names = _resolve_cap_names(profile, names)

    keep = numpy.array([str(e) not in _HYDROGEN_ELEMENTS for e in atom_array.element])
    # A complete free terminus can carry a hydroxyl that polymerization
    # displaces. Replace that group when adding the connection's cap; retaining
    # it would overfill a carbonyl or phosphate. The backbone reference keeps
    # the nucleotide's retained phosphate oxygens distinct from its terminal OH.
    adj, double, elements = _heavy_adjacency(atom_array)
    displaced = set()
    retained_backbone = {name for name, _ in profile.backbone_types}
    for _connection, anchor in profile.connections:
        carbonyl = elements.get(anchor) == "C" and _has_acyl_double_bond(
            anchor, double, elements
        )
        if not carbonyl and elements.get(anchor) != "P":
            continue
        if (
            elements.get(anchor) == "P"
            and len(adj[anchor]) + len(double.get(anchor, ())) < 5
        ):
            continue
        leaving = [
            n
            for n in adj.get(anchor, ())
            if elements.get(n) == "O"
            and len(adj[n]) == 1
            and n not in double.get(anchor, ())
            and (carbonyl or n not in retained_backbone)
        ]
        leaving = _declared_if_tied(atom_array, anchor, leaving)
        if len(leaving) > 1:
            raise ValueError(
                f"Ambiguous leaving atoms at polymer connection {anchor}: {leaving}"
            )
        displaced.update(leaving)
    keep &= ~numpy.isin(atom_array.atom_name, list(displaced))
    kept_indices = numpy.nonzero(keep)[0]
    residue = atom_array[kept_indices]

    n_residue = residue.array_length()
    out = struc.AtomArray(n_residue + len(profile.caps))
    out.coord[:] = numpy.nan
    defaults = set(out.get_annotation_categories())
    for annotation in residue.get_annotation_categories():
        source = residue.get_annotation(annotation)
        if (
            annotation in defaults
            and out.get_annotation(annotation).dtype == source.dtype
        ):
            values = out.get_annotation(annotation)
        else:
            values = numpy.zeros(len(out), dtype=source.dtype)
            out.set_annotation(annotation, values)
        values[:n_residue] = source
    # Cap names can be longer than the input's atom-name column.
    width = max(len(n) for n in (*names, *cap_names.values()))
    if out.atom_name.dtype.kind != "U" or out.atom_name.dtype.itemsize < 4 * width:
        out.set_annotation("atom_name", out.atom_name.astype(f"U{width}"))
    if include_coordinates:
        pos = {str(n): c for n, c in zip(residue.atom_name, residue.coord)}
        for cap in profile.caps:
            frame = [pos[cap_names.get(r, r)] for r in cap.refs]
            while len(frame) < 3:
                frame = [_synthetic_reference(*frame[:2])] + frame
            a, b, c = frame
            pos[cap_names[cap.name]] = _place_atom(
                a, b, c, cap.d, cap.angle, cap.dihedral
            )
        out.coord[:n_residue] = residue.coord
    for offset, cap in enumerate(profile.caps):
        if include_coordinates:
            out.coord[n_residue + offset] = pos[cap_names[cap.name]]
        out.atom_name[n_residue + offset] = cap_names[cap.name]
        out.element[n_residue + offset] = cap.element
    for field in _RESIDUE_IDENTITY:
        if field in atom_array.get_annotation_categories():
            value = getattr(atom_array, field)[0]
            getattr(out, field)[n_residue:] = value

    remap = numpy.full(len(atom_array), -1, dtype=numpy.int64)
    remap[kept_indices] = numpy.arange(n_residue)
    source_bonds = atom_array.bonds.as_array()
    endpoints = remap[source_bonds[:, :2]]
    retained = (endpoints >= 0).all(axis=1)
    bonds = numpy.column_stack((endpoints[retained], source_bonds[retained, 2]))
    index = {str(n): i for i, n in enumerate(out.atom_name)}
    order = {"SINGLE": struc.BondType.SINGLE, "DOUBLE": struc.BondType.DOUBLE}
    cap_bonds = numpy.asarray(
        [
            (
                index[cap_names[cap.name]],
                index[cap_names.get(cap.bond_to, cap.bond_to)],
                order[cap.bond_order],
            )
            for cap in profile.caps
        ],
        dtype=numpy.int64,
    ).reshape(-1, 3)
    out.bonds = struc.BondList(len(out), numpy.concatenate((bonds, cap_bonds)))
    if include_coordinates and rebuilt:
        _orient_rebuilt_leaves(out, cap_bonds, rebuilt)
    return out, cap_names


def _orient_rebuilt_leaves(capped, cap_bonds, rebuilt):
    """Keep the fourth substituent opposite the cap at a tetrahedral junction.

    The free component and the linked residue can use different leaving atoms.
    Reflect only a rebuilt leaf across the two observed bonds. This preserves
    its length and both measured-frame angles without moving any input atom.
    """
    xyz = capped.coord
    for cap, center, _ in cap_bonds:
        neighbors, _ = capped.bonds.get_bonds(center)
        if len(neighbors) != 4 or capped.atom_name[center] in rebuilt:
            continue
        missing = [i for i in neighbors if capped.atom_name[i] in rebuilt]
        if len(missing) != 1 or len(capped.bonds.get_bonds(missing[0])[0]) != 1:
            continue
        leaf = missing[0]
        a, b = [i for i in neighbors if i not in (cap, leaf)]
        normal = numpy.cross(xyz[a] - xyz[center], xyz[b] - xyz[center])
        height = numpy.dot(xyz[leaf] - xyz[center], normal)
        if height * numpy.dot(xyz[cap] - xyz[center], normal) > 0:
            xyz[leaf] -= 2 * height * normal / numpy.dot(normal, normal)


# --------------------------------------------------------------------------- #
# nucleic acids
# --------------------------------------------------------------------------- #


def _na_profile(chemdb, kind: str) -> Optional[PolymerProfile]:
    """Return the cached DNA or RNA profile derived from ``chemdb``."""
    return _POLYMER_PROFILE_CACHE.get_or_create(
        chemdb, ("na", kind), lambda: _build_na_profile(chemdb, kind)
    )


def _canonical_na_residues(chemdb, kind):
    return [
        r
        for r in chemdb.residues
        if r.name == r.base_name
        and r.properties.polymer.backbone_type == kind
        and r.properties.polymer.mainchain_atoms
    ]


def _sugar_backbone(residue, mainchain, element):
    """Return ``(backbone_atoms, sugar_ring, glycosidic_bond)`` for one nucleotide."""
    adjacency = _bond_adjacency(residue.bonds, as_set=True)
    types = {a.name: a.atom_type for a in residue.atoms}
    if not set(mainchain) <= types.keys():
        return None

    ring = _smallest_ring_through(adjacency, mainchain[-2], mainchain[-3])
    if ring is None or len(ring) != 5:
        return None
    # the base hangs off the ring by a heavy atom outside it -- through carbon
    #    in a C-glycoside such as pseudouridine, so the element is not fixed
    substituents = [
        (atom, other)
        for atom in ring
        for other in sorted(adjacency[atom])
        if other not in ring
        and other not in mainchain
        and element.get(types.get(other, "")) not in ("H", None)
    ]
    # a sugar carries substituents of its own -- a 2' hydroxyl, or the methyl
    #    on it -- and they are told from the base by the base being cyclic
    cyclic = [
        bond for bond in substituents if _reaches_a_ring(adjacency, bond[1], bond[0])
    ]
    if len(cyclic) > 1:
        return None
    if not cyclic:
        # no base at all: an abasic site is all backbone
        backbone = {name for name in adjacency if name in types}
        return backbone, ring, None

    anchor, base_atom = cyclic[0]
    backbone, stack = set(), [mainchain[0]]
    while stack:
        name = stack.pop()
        if name in backbone:
            continue
        backbone.add(name)
        for other in adjacency[name]:
            if (name, other) == (anchor, base_atom):
                continue
            stack.append(other)
    return backbone, ring, (anchor, base_atom)


def _reaches_a_ring(adjacency, start, blocked):
    """Whether a ring lies on the far side of the ``blocked``-``start`` bond."""
    seen, stack, order = {blocked}, [start], []
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        order.append(name)
        stack.extend(sorted(adjacency[name]))
    edges = (
        sum(1 for a in order for b in adjacency[a] if b in seen and b != blocked) // 2
    )
    return edges >= len(order)


def _smallest_ring_through(adjacency, first, second):
    """The shortest cycle containing the bond ``first``-``second``."""
    queue = deque([[second, first]])
    seen = {(second, first)}
    while queue:
        path = queue.popleft()
        for other in sorted(adjacency[path[-1]]):
            if other == second and len(path) > 2:
                return path
            if other in path or (path[-1], other) in seen:
                continue
            seen.add((path[-1], other))
            queue.append([*path, other])
    return None


def _build_na_profile(chemdb, kind: str) -> Optional[PolymerProfile]:
    residues = _canonical_na_residues(chemdb, kind)
    if not residues:
        return None
    element, mainchain, down_atom, up_atom, bond_type = (
        _common_mainchain_and_connections(chemdb, residues)
    )

    # the backbone the canonical residues agree on, and the types they give it
    backbones, rings = [], []
    anchor_counts = Counter()
    types = {}
    hydrogen_types = {}
    for residue in residues:
        found = _sugar_backbone(residue, mainchain, element)
        if found is None:
            continue
        backbone, ring, bond = found
        backbones.append(backbone)
        if bond is not None:
            anchor_counts[bond[0]] += 1
        rings.append(tuple(ring))
        atom_types = {a.name: a.atom_type for a in residue.atoms}
        for name in backbone:
            if element.get(atom_types.get(name, "")) == "H":
                continue
            types.setdefault(name, Counter())[atom_types[name]] += 1
        for a, b, *_ in residue.bonds:
            for atom, other in ((a, b), (b, a)):
                if atom in backbone and element.get(atom_types.get(other, "")) == "H":
                    hydrogen_types.setdefault(atom, Counter())[atom_types[other]] += 1
    if not backbones:
        return None
    shared = set.intersection(*backbones)
    ring = _commonest(Counter(rings))
    anchors = (_commonest(anchor_counts),) if anchor_counts else tuple(sorted(ring))

    torsions = _na_backbone_torsions(residues, shared, mainchain, element)
    icoors = {r.name: {i.name: i for i in r.icoors} for r in residues}
    reference = residues[0]
    ref_icoors = icoors[reference.name]

    return PolymerProfile(
        name=kind,
        polymer_type=reference.properties.polymer.polymer_type,
        backbone_type=kind,
        reference_restype=reference.name,
        mainchain_atoms=tuple(mainchain),
        down=("down", down_atom),
        up=("up", up_atom),
        connection_bond_type=bond_type,
        caps=_na_caps(ref_icoors, mainchain, down_atom, up_atom),
        down_partner="OY",
        up_partner="PY",
        # the base is the only thing off the backbone, and it hangs off the sugar
        sidechain_root_atoms=anchors,
        backbone_types=tuple(
            (name, _commonest(counter)) for name, counter in sorted(types.items())
        ),
        amide_n_types=None,
        backbone_h_types=tuple(
            (name, _commonest(counter))
            for name, counter in sorted(hydrogen_types.items())
        ),
        mainchain_torsions=torsions,
        # A nucleotide's backbone closes a ring, and an icoor transplants only
        #    where both residues frame the atom the same way. Taking the
        #    reference's placement for part of a ring and measuring the rest
        #    off this residue's own conformer describes the ring twice over,
        #    and it closes on neither: the whole sugar is measured here.
        transplant_icoors=(),
        renamed_h_parents=(),
        glycosidic_torsion="chi1",
        icoor_root=_reference_icoor_root(reference, mainchain),
    )


def _na_caps(icoors, mainchain, down_atom, up_atom, reference=None):
    """Build 5' and 3' cap stubs for a nucleotide backbone."""
    phosphate, five_prime, c5, c4, c3 = mainchain[:5]
    ref_phosphate, ref_up = reference or (phosphate, up_atom)
    return (
        _stub_from_icoor(
            "OY", "O", (c5, five_prime, down_atom), icoors["down"], -64.0, down_atom
        ),
        _stub_from_icoor(
            "CY", "C", (five_prime, phosphate, "OY"), icoors[ref_up], 180.0, "OY"
        ),
        _stub_from_icoor("PY", "P", (c4, c3, up_atom), icoors["up"], 180.0, up_atom),
        _stub_from_icoor(
            "OY1", "O", (c3, up_atom, "PY"), icoors["OP1"], -130.0, "PY", "DOUBLE"
        ),
        _stub_from_icoor("OY2", "O", (c3, up_atom, "PY"), icoors["OP2"], 114.0, "PY"),
        _stub_from_icoor(
            "OY3", "O", (c3, up_atom, "PY"), icoors[ref_phosphate], 0.0, "PY"
        ),
    )


def _na_backbone_torsions(residues, backbone, mainchain, element):
    """Collect canonical heavy-atom torsions defined purely on backbone/connection atoms."""

    def spec(atom):
        return (
            atom.atom
            if atom.atom is not None
            else f"{atom.connection}:{atom.bond_sep_from_conn}"
        )

    out, seen = [], set()
    for residue in residues:
        types = {a.name: a.atom_type for a in residue.atoms}
        for torsion in residue.torsions:
            if torsion.name in seen:
                continue
            atoms = tuple(spec(a) for a in (torsion.a, torsion.b, torsion.c, torsion.d))
            if any(element.get(types.get(a, "")) == "H" for a in atoms) or not all(
                a in backbone or ":" in a for a in atoms
            ):
                continue
            seen.add(torsion.name)
            out.append((torsion.name, atoms))
    return tuple(out)


def _glycosidic_torsion_atoms(profile, adjacency, element):
    """Return the four atom names defining a nucleotide's glycosidic torsion, or None."""
    mainchain = profile.mainchain_atoms
    if len(mainchain) < 5:
        return None
    ring = _smallest_ring_through(adjacency, mainchain[3], mainchain[4])
    if ring is None or len(ring) != 5:
        return None
    hetero = [a for a in ring if element.get(a) not in ("C", None)]
    if len(hetero) != 1:
        return None

    attachment = [
        (atom, other)
        for atom in ring
        for other in sorted(adjacency[atom])
        if other not in ring
        and other not in mainchain
        and element.get(other) not in ("H", None)
        and _reaches_a_ring(adjacency, other, atom)
    ]
    if len(attachment) != 1:
        return None
    anchor, base_atom = attachment[0]

    def rings_through(atom):
        return sum(
            1
            for other in adjacency[atom]
            if other != base_atom and _reaches_a_ring(adjacency, other, atom)
        )

    outward = [
        n
        for n in sorted(adjacency[base_atom])
        if n != anchor and element.get(n) not in ("H", None)
    ]
    if not outward:
        return None
    last = max(outward, key=lambda n: (rings_through(n), [-ord(c) for c in n]))
    return (hetero[0], anchor, base_atom, last)


def _generic_na_profile(path, chemdb) -> PolymerProfile:
    """Build a nonstandard nucleic-acid profile capped on phosphate/3'-O ends."""
    reference = _na_profile(chemdb, "dna")
    icoors = (
        {}
        if reference is None
        else {
            i.name: i
            for r in chemdb.residues
            if r.name == reference.reference_restype
            for i in r.icoors
        }
    )
    return PolymerProfile(
        name="nonstandard_na",
        polymer_type="nucleic_acid",
        backbone_type="nonstandard_na",
        reference_restype=None,
        mainchain_atoms=tuple(path),
        down=("down", path[0]),
        up=("up", path[-1]),
        connection_bond_type="SINGLE",
        caps=_na_caps(
            icoors,
            (path[0], path[1], path[2], path[-3], path[-2]),
            path[0],
            path[-1],
            # the reference's icoors are keyed by its own atom names
            (
                None
                if reference is None
                else (reference.mainchain_atoms[0], reference.up[1])
            ),
        ),
        down_partner="OY",
        up_partner="PY",
        sidechain_root_atoms=None,
        backbone_types=(),
        amide_n_types=None,
        backbone_h_types=(),
        mainchain_torsions=_generic_mainchain_torsions(path),
        transplant_icoors=(),
        terminus_template_backbone="dna",
        # the 5' patch takes the phosphate away, so the tree cannot be rooted
        #    there; the canonical nucleotide roots at the oxygen after it for
        #    the same reason
        icoor_root=path[1] if len(path) > 1 else None,
    )


def _backbone_substitutions(atom_array, graph, optional):
    """Match occupied terminal sites without replacing required backbone atoms."""
    if not optional or atom_array.bonds is None:
        return {}
    observed, double, _ = _heavy_adjacency(atom_array)
    substitutions = {}
    # Keep the first canonical name when equivalent sites are missing.
    for leaf in sorted(optional, reverse=True):
        if graph.degree[leaf] != 1:
            continue
        (parent,) = graph[leaf]
        extra = observed.get(parent, set()) - graph.nodes - substitutions.keys()
        # A localized resonance site accepts either order. A terminal hydroxyl
        # cannot stand in for a missing carbonyl oxygen.
        order = graph[parent][leaf]["order"]
        for name in sorted(extra):
            is_double = name in double.get(parent, ())
            if order == "AROMATIC" or is_double == (order == "DOUBLE"):
                substitutions[name] = leaf
                break
    return substitutions


def _complete_backbone_from_reference(atom_array, profile, param_db):
    """Donate missing terminal backbone atoms from the profile's canonical reference."""
    if profile.reference_restype is None or not profile.backbone_types:
        return atom_array
    present = {str(n) for n in atom_array.atom_name}
    wanted = {name for name, _t in profile.backbone_types} - present
    if not wanted:
        return atom_array

    donor_type = next(
        (r for r in param_db.chemical.residues if r.name == profile.reference_restype),
        None,
    )
    if donor_type is None:
        return atom_array

    graph = _backbone_graph(profile, donor_type)
    substitutions = _backbone_substitutions(
        atom_array, graph, wanted - profile.required_atoms()
    )
    wanted.difference_update(substitutions.values())
    if not wanted:
        return atom_array

    # Keep source names on the residue. Match the donor only for fitting
    # and localizing bond orders (e.g. P=S already supplies the double bond).
    coords = full_ideal_coords(donor_type, dtype=numpy.float32)
    names = [substitutions.get(n, n) for n in atom_array.atom_name]
    observed = dict(zip(names, atom_array.coord))
    placed = _fit_missing_coordinates(graph, wanted, coords, observed)
    if placed is None:
        return atom_array

    added = struc.AtomArray(len(wanted))
    added.bonds = struc.BondList(len(added))
    elements = {a.name: a.element for a in param_db.chemical.atom_types}
    types = {a.name: a.atom_type for a in donor_type.atoms}
    for i, name in enumerate(sorted(wanted)):
        added.coord[i] = placed[name]
        added.atom_name[i] = name
        added.element[i] = elements.get(types.get(name), name[0])
    for field in _RESIDUE_IDENTITY:
        if field in atom_array.get_annotation_categories():
            source = atom_array.get_annotation(field)
            added.set_annotation(
                field, numpy.full(len(added), source[0], dtype=source.dtype)
            )

    combined = concatenate_atom_array_plus(
        [atom_array, added], on_annotation_mismatch_policy="drop"
    )
    index = {str(n): i for i, n in enumerate(combined.atom_name)}
    known_orders = (
        (names[i], names[j], struc.BondType(order).name)
        for i, j, order in combined.bonds.as_array()
        if graph.has_edge(names[i], names[j])
    )
    orders = _chemical_bond_orders(
        donor_type, param_db.chemical, known_orders=known_orders
    )
    for (a, b), order in orders.items():
        if a in index and b in index and (a in wanted or b in wanted):
            combined.bonds.add_bond(index[a], index[b], struc.BondType[order])
    return combined


def _reference_icoor_root(residue_type, mainchain):
    """Return the mainchain atom at which ``residue_type`` roots its icoor tree."""
    return next(
        (
            ic.name
            for ic in residue_type.icoors
            if ic.name == ic.parent and ic.name in mainchain
        ),
        None,
    )


def _base_skeleton(residue_type, mainchain, element_of):
    """Return an element-and-connectivity RDKit Mol of a nucleotide's base, or None."""
    parts = _sugar_backbone(residue_type, mainchain, element_of)
    if parts is None or parts[2] is None:
        return None
    backbone = parts[0]
    types = {a.name: a.atom_type for a in residue_type.atoms}
    names = sorted(
        n
        for n in types
        if n not in backbone and element_of.get(types[n], "") not in ("H", "")
    )
    if not names:
        return None
    index = {n: i for i, n in enumerate(names)}
    mol = Chem.RWMol()
    for n in names:
        mol.AddAtom(Chem.Atom(element_of[types[n]]))
    for a, b, *_ in residue_type.bonds:
        if a in index and b in index:
            mol.AddBond(index[a], index[b], Chem.BondType.SINGLE)
    return mol.GetMol()


def _base_similarity(query, reference):
    """Return the Jaccard MCS overlap between two base skeletons."""
    result = rdFMCS.FindMCS(
        [query, reference],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareAny,
        ringMatchesRingOnly=True,
    )
    shared = result.numAtoms
    return (
        shared / (query.GetNumAtoms() + reference.GetNumAtoms() - shared)
        if shared
        else 0.0
    )


def _na_base_reference(residue_type, profile, chemdb, minimum=0.5):
    """Select the canonical nucleotide whose base torsion tables best match ``residue_type``."""
    from tmol_core.scoring.na_torsion import BASE_FOR_NAME3, UNKNOWN_BASE_REFERENCE

    kind = profile.backbone_type
    fallback = UNKNOWN_BASE_REFERENCE[kind]
    element_of = _atom_type_elements(chemdb)
    query = _base_skeleton(residue_type, profile.mainchain_atoms, element_of)
    if query is None:
        return fallback

    references = sorted(
        (r.io_equiv_class, r)
        for r in chemdb.residues
        if r.name == r.base_name
        and r.properties.polymer.backbone_type == kind
        and r.io_equiv_class in BASE_FOR_NAME3
    )
    best, score = fallback, minimum
    for name, reference in references:
        skeleton = _base_skeleton(
            reference, reference.properties.polymer.mainchain_atoms, element_of
        )
        if skeleton is not None:
            similarity = _base_similarity(query, skeleton)
            if similarity > score:
                best, score = name, similarity
    return best
