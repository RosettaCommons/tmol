"""Declarative description of each polymer backbone the NCAA path supports.

A noncanonical polymer residue is prepared as a molecule: its polymer connections
are replaced by chemical stubs (caps), the ligand pipeline types and charges the
capped molecule, then the caps are stripped back to connections.
"""

from collections import Counter
import functools
import logging
import math
from types import MappingProxyType
from typing import Optional, Tuple

import attr
import biotite.structure as struc
import networkx as nx
import numpy as np
from atomworks.io.utils.atom_array_plus import concatenate_atom_array_plus
from atomworks.io.utils.link_chemistry import get_leaving_atom_groups
from rdkit import Chem
from rdkit.Chem import rdFMCS

from tmol_core.chemical.bond_orders import _chemical_bond_orders, _order_name
from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.ligand._graph_utils import (
    _HYDROGEN_ELEMENTS,
    _atom_type_elements,
    _bond_adjacency,
    _component,
    _residue_types,
    _shortest_path,
)
from tmol_core.ligand._input_repair import _fit_missing_coordinates
from tmol_core.weak_identity_cache import WeakIdentityLRU

logger = logging.getLogger(__name__)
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
_PROLINE_LIKE_RING_SIZES = (4, 5, 6)
_CANONICAL_ALPHA_BACKBONE = ("N", "CA", "C", "O")
_CANONICAL_RING_ATOM = "CD"
# Wildcard groups: (name, attr, n_atoms, may_flip); impropers are never flipped.
_WILDCARD_GROUPS = (
    ("length", "length_parameters", 2, True),
    ("angle", "angle_parameters", 3, True),
    ("torsion", "torsion_parameters", 4, True),
    ("improper", "improper_parameters", 4, False),
)
_NITROGEN_BOND_VALENCE = MappingProxyType(
    {
        struc.BondType.SINGLE: 1,
        struc.BondType.DOUBLE: 2,
        struc.BondType.TRIPLE: 3,
        struc.BondType.AROMATIC: 1.5,
        struc.BondType.AROMATIC_SINGLE: 1.5,
        struc.BondType.AROMATIC_DOUBLE: 1.5,
    }
)
_POLYMER_PROFILE_CACHE = WeakIdentityLRU()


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
            (c[0], p)
            for c, p in ((self.down, self.down_partner), (self.up, self.up_partner))
            if c is not None
        )

    def required_atoms(self):
        """Backbone atoms an input residue must carry to match this profile."""
        return frozenset(self.mainchain_atoms) | {a for _, a in self.connections}


def _base_residues(chemdb, kind):
    return (
        r
        for r in chemdb.residues
        if r.name == r.base_name and r.properties.polymer.backbone_type == kind
    )


def _reference_residue(chemdb, profile):
    if profile.reference_restype is None:
        return None
    return next(
        (r for r in chemdb.residues if r.name == profile.reference_restype), None
    )


def _mode(values):
    counts = Counter(values)
    return max(counts, key=counts.get, default=None)


def _stub_from_icoor(
    name, element, refs, icoor, dihedral=180.0, order="SINGLE", distance=None
):
    return CapAtom(
        name,
        element,
        refs,
        icoor.d if distance is None else distance,
        180.0 - math.degrees(icoor.theta),
        dihedral,
        refs[-1],
        order,
    )


def _alpha_profile(chemdb) -> PolymerProfile:
    return _POLYMER_PROFILE_CACHE.get_or_create(
        chemdb, "alpha", lambda: _build_alpha_profile(chemdb)
    )


def _common_mainchain_and_connections(chemdb, residues):
    el = _atom_type_elements(chemdb)
    mc = _mode(r.properties.polymer.mainchain_atoms for r in residues)
    by_name = {
        name: (atom, kind)
        for name, atom, kind in _mode(
            tuple((c.name, c.atom, c.type) for c in r.connections if c.atom in mc)
            for r in residues
        )
    }
    return el, mc, by_name["down"][0], by_name["up"][0], by_name["down"][1]


def _collect_backbone_hydrogens(samples, residue, backbone, atom_types, element):
    for bond in residue.bonds:
        a, b = bond[0], bond[1]
        if a in backbone and element.get(atom_types.get(b, "")) == "H":
            samples.setdefault(a, []).append(atom_types[b])
        if b in backbone and element.get(atom_types.get(a, "")) == "H":
            samples.setdefault(b, []).append(atom_types[a])


def _common_types(samples, names=None):
    return tuple(
        (n, _mode(samples[n])) for n in (sorted(samples) if names is None else names)
    )


def _backbone_fields(name, path, down, up, reference=None):
    return dict(
        name=name,
        backbone_type=name,
        reference_restype=reference,
        mainchain_atoms=tuple(path),
        down=("down", down),
        up=("up", up),
    )


def _build_alpha_profile(chemdb) -> PolymerProfile:  # noqa: C901
    residues = [
        r
        for r in _base_residues(chemdb, "alpha_aa")
        if r.properties.is_canonical and r.properties.polymer.is_polymer
    ]
    if not residues:
        raise ValueError("the chemical database defines no alpha amino acids")
    el, mc, dn, up, btype = _common_mainchain_and_connections(chemdb, residues)
    types, h_types, off_mc, branches = {}, {}, [], []
    for res in residues:
        at = _residue_types(res)
        for n, t in at.items():
            types.setdefault(n, []).append(t)
        adj = _bond_adjacency(res.bonds, as_set=True)
        _collect_backbone_hydrogens(h_types, res, mc, at, el)
        for a in mc:
            for o in adj[a]:
                if o in mc:
                    continue
                sym = el.get(at[o])
                if sym == "O":
                    off_mc.append(o)
                if sym != "H":
                    branches.append((a, o))
    co = _mode(off_mc)
    sc = _mode(a for a, o in branches if o != co)
    n_types = Counter(types[dn]).most_common()
    icoors = [{ic.name: ic for ic in r.icoors} for r in residues]
    sh = {}
    for n in (dn, up, co, "down", "up", *mc):
        ex = {}
        for tbl in icoors:
            if (ic := tbl.get(n)) is not None:
                ex.setdefault((ic.d, round(ic.theta, 6)), []).append(ic)
        if ex:
            sh[n] = max(ex.values(), key=len)[0]
    bef, aft = (sc, dn, "CY"), (sc, up, "NM")
    return PolymerProfile(
        **_backbone_fields("alpha_aa", mc, dn, up, residues[0].name),
        polymer_type="amino_acid",
        connection_bond_type=btype,
        caps=(
            _stub_from_icoor("CY", "C", (up, sc, dn), sh["down"]),
            _stub_from_icoor("OY", "O", bef, sh[co], 0.0, "DOUBLE"),
            _stub_from_icoor("CAY", "C", bef, sh["up"], distance=sh[sc].d),
            _stub_from_icoor("NM", "N", (dn, sc, up), sh["up"]),
            _stub_from_icoor("CM", "C", aft, sh["down"], distance=sh[sc].d),
        ),
        down_partner="CY",
        up_partner="NM",
        sidechain_root_atoms=(sc,),
        backbone_types=_common_types(types, (n for n in (*mc, co) if n != dn)),
        amide_n_types=(n_types[0][0], n_types[-1][0]),
        backbone_h_types=_common_types(h_types),
        renamed_h_parents=(dn,),
        mainchain_torsions=_generic_mainchain_torsions(tuple(mc)),
        transplant_icoors=(*mc, "up", co, "down"),
    )


def _cap_polymer_profile(
    atom_array, connection_atom: str, chemdb, *, graph=None
) -> PolymerProfile:
    """Build a profile for a terminal cap bonded through ``connection_atom``."""
    alpha = _alpha_profile(chemdb)
    (_, alpha_n), (_, alpha_c) = alpha.down, alpha.up
    adj, dbl, el = graph if graph is not None else _heavy_adjacency(atom_array)
    by_n = el.get(connection_atom) == "N"
    dbls = dbl.get(connection_atom, ())
    nb = min(sorted(adj.get(connection_atom, ())), key=dbls.__contains__, default=None)
    frame = (connection_atom,) if nb is None else (nb, connection_atom)
    stubs = {c.name: c for c in alpha.caps}
    partner, leaves = ("CY", ("OY", "CAY")) if by_n else ("NM", ("CM",))
    caps = (
        attr.evolve(stubs[partner], refs=frame, bond_to=connection_atom),
        *(
            attr.evolve(stubs[n], refs=(*frame, partner), bond_to=partner)
            for n in leaves
        ),
    )
    if by_n:
        types = ((connection_atom, alpha.amide_n_types[0]),)
        h_types = ((connection_atom, dict(alpha.backbone_h_types).get(alpha_n)),)
    else:
        types = ((connection_atom, dict(alpha.backbone_types)[alpha_c]),)
        if co := _first_oxygen(dbls, el):
            ext = next(
                (t for n, t in alpha.backbone_types if n not in alpha.mainchain_atoms),
                None,
            )
            types += ((co, ext),)
        h_types = ()
    return PolymerProfile(
        name="cap",
        polymer_type=alpha.polymer_type,
        backbone_type="nonstandard_aa",
        reference_restype=None,
        mainchain_atoms=(connection_atom,),
        down=("down", connection_atom) if by_n else None,
        up=None if by_n else ("up", connection_atom),
        connection_bond_type=alpha.connection_bond_type,
        caps=caps,
        down_partner="CY" if by_n else None,
        up_partner=None if by_n else "NM",
        sidechain_root_atoms=(),
        backbone_types=types,
        amide_n_types=(alpha.amide_n_types[0],) * 2 if by_n else None,
        backbone_h_types=h_types,
        mainchain_torsions=(),
        transplant_icoors=(),
        renamed_h_parents=(connection_atom,) if by_n else (),
    )


def _place_atom(a, b, c, d, angle, dihedral):
    """Place a point at distance d from c, angle b-c-x, dihedral a-b-c-x."""
    ang, dih = math.radians(angle), math.radians(dihedral)
    bc = (v := c - b) / np.linalg.norm(v)
    n = (v := np.cross(b - a, bc)) / np.linalg.norm(v)
    rad = d * math.sin(ang)
    x, y, z = np.array((-d * math.cos(ang), rad * math.cos(dih), rad * math.sin(dih)))
    return c + x * bc + y * np.cross(n, bc) + z * n


def _synthetic_reference(b, c=None):
    """Return a synthetic frame point off ``b`` (or off the ``b-c`` axis)."""
    trial = np.array([1.0, 0.0, 0.0])
    if c is None:
        return b + trial
    axis = (v := c - b) / np.linalg.norm(v)
    if abs(float(np.dot(trial, axis))) > 0.9:
        trial = np.array([0.0, 1.0, 0.0])
    perp = np.cross(axis, trial)
    return b + perp / np.linalg.norm(perp)


def _heavy_adjacency(atom_array):
    """Heavy-atom adjacency, and the heavy neighbours reached by a double bond."""
    names = atom_array.atom_name.tolist()
    el = dict(zip(names, atom_array.element.tolist()))
    adj, dbl, dbl_bt = {}, {}, struc.BondType.DOUBLE
    for i, j, order in atom_array.bonds.as_array().tolist():
        a, b = names[i], names[j]
        if el.get(a) in _HYDROGEN_ELEMENTS or el.get(b) in _HYDROGEN_ELEMENTS:
            continue
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
        if order == dbl_bt:
            dbl.setdefault(a, set()).add(b)
            dbl.setdefault(b, set()).add(a)
    return adj, dbl, el


def _first_oxygen(atoms, el):
    return next((o for o in sorted(atoms) if el.get(o) == "O"), None)


def _has_acyl_double_bond(atom, dbl, el):
    return any(el[n].strip().upper() in ("O", "S") for n in dbl.get(atom, ()))


def _ring_substituent_on_nitrogen(adj, el, n_atom: str, ca_atom: str):
    for sub in sorted(adj.get(n_atom, ())):
        if sub != ca_atom and el.get(sub) != "H":
            ring = _smallest_ring_through(adj, n_atom, ca_atom)
            return sub, None if ring is None else len(ring)
    return None, None


def _carbonyl(atom, dbl, el):
    return any(el.get(o) == "O" for o in dbl.get(atom, ()))


def _alpha_backbone_atoms(graph, connection_atoms):
    adj, dbl, el = graph
    conns = set(connection_atoms) if connection_atoms else None
    for n in sorted(a for a in adj if el.get(a) == "N"):
        for ca in sorted(adj[n]):
            if el.get(ca) != "C":
                continue
            for c in sorted(adj[ca]):
                if (
                    c == n
                    or el.get(c) != "C"
                    or not _carbonyl(c, dbl, el)
                    or (conns and not conns <= {n, c})
                ):
                    continue
                sub, ring = _ring_substituent_on_nitrogen(adj, el, n, ca)
                if sub is None or ring in _PROLINE_LIKE_RING_SIZES:
                    return (n, ca, c)
    return None


def _nitrogen_has_hydrogen_capacity(arr, idx, heavy_bonds, els, hdeg):
    """Check H capacity (False if saturated, None if unsupported)."""
    if idx is None:
        return None
    if any(els.get(o) in _HYDROGEN_ELEMENTS for o, _ in heavy_bonds):
        return True
    if not heavy_bonds or any(k not in _NITROGEN_BOND_VALENCE for _, k in heavy_bonds):
        return None
    if any(_NITROGEN_BOND_VALENCE[k] == 1.5 for _, k in heavy_bonds):
        return False
    if (
        any(
            k != struc.BondType.SINGLE and els.get(o) == "C" and hdeg.get(o, 0) <= 1
            for o, k in heavy_bonds
        )
        or "charge" not in arr.get_annotation_categories()
        or (target := {0: 3, 1: 4}.get(arr.charge[idx])) is None
    ):
        return None
    val = sum(_NITROGEN_BOND_VALENCE[k] for _, k in heavy_bonds)
    return None if val > target else val < target


def _chain_end_candidates(atom_array, known: str, graph=None) -> Optional[list]:
    """List opposite polymer connection candidates, or None if unsupported."""
    adj, dbl, el = graph if graph is not None else _heavy_adjacency(atom_array)
    if el.get(known) == "N":
        return [
            c
            for c in sorted(adj)
            if el.get(c) == "C"
            and _carbonyl(c, dbl, el)
            and not any(el.get(n) == "N" for n in adj[c])
        ]
    cands = [n for n in sorted(el) if el[n] == "N" and n != known]
    if not cands or atom_array.bonds is None:
        return None if cands else []
    # Count each bond once; keep last index on duplicate names, literal bond multiplicity.
    names = atom_array.atom_name.tolist()
    idxs = {name: i for i, name in enumerate(names)}
    bonds = {idxs.get(n): [] for n in cands}
    hdeg = Counter()
    for i, j, order in atom_array.bonds.as_array().tolist():
        if el.get(names[j]) not in _HYDROGEN_ELEMENTS:
            hdeg[names[i]] += 1
        if el.get(names[i]) not in _HYDROGEN_ELEMENTS:
            hdeg[names[j]] += 1
        if i in bonds:
            bonds[i].append((names[j], order))
        if j in bonds and j != i:
            bonds[j].append((names[i], order))
    states = {
        n: _nitrogen_has_hydrogen_capacity(
            atom_array, idxs.get(n), bonds[idxs.get(n)], el, hdeg
        )
        for n in cands
    }
    return None if None in states.values() else [n for n, ok in states.items() if ok]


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
    rname = str(atom_array.res_name[0]) if len(atom_array) else ""
    conv = [
        c
        for c in candidates
        if _alpha_backbone_atoms(graph, frozenset({known, c})) is not None
    ]
    chosen = conv[0] if len(conv) == 1 else None
    _warn_terminal_ambiguity(rname, tuple(sorted(candidates)), chosen)
    return connection_atoms if chosen is None else frozenset({known, chosen})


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
    adj, dbl, el = graph
    # Order connection atoms from down (amine) to up (carbonyl).
    start, end = sorted(
        sorted(connection_atoms),
        key=lambda a: (el.get(a) != "N", _carbonyl(a, dbl, el)),
    )
    return _shortest_path(adj, start, end) if start in adj and end in adj else None


def _generic_mainchain_torsions(path):
    """Return ``phi, theta.., psi, omega`` torsion tuples for an arbitrary mainchain."""
    if len(path) < 3:
        return ()
    atoms = ("down:0", *path, "up:0", "up:1")
    names = ("phi", *(f"theta{i}" for i in range(1, len(path) - 2)), "psi", "omega")
    return tuple((name, atoms[i : i + 4]) for i, name in enumerate(names))


def _nonstandard_profile(path, name, polymer_type, **junction):
    return PolymerProfile(
        **_backbone_fields(name, path, path[0], path[-1]),
        polymer_type=polymer_type,
        sidechain_root_atoms=None,
        backbone_types=(),
        amide_n_types=None,
        backbone_h_types=(),
        mainchain_torsions=_generic_mainchain_torsions(path),
        transplant_icoors=(),
        **junction,
    )


def _generic_polymer_profile(path, element=None, chemdb=None) -> PolymerProfile:
    """Build a nonstandard polymer profile for a custom mainchain path."""
    first, last = path[0], path[-1]
    if element is not None and any(element.get(a) == "P" for a in path) and chemdb:
        if element.get(last) == "P" and element.get(first) != "P":
            path = tuple(reversed(path))
        return _generic_na_profile(path, chemdb)
    return _nonstandard_profile(
        path,
        "nonstandard_aa",
        "amino_acid",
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
    )


def _backbone_graph(profile, reference):
    """Heavy bonds within the reference backbone, before polymer connections."""
    g = nx.Graph()
    g.add_nodes_from(profile.required_atoms())
    g.add_nodes_from(name for name, _ in profile.backbone_types)
    for bond in reference.bonds:
        a, b = bond[0], bond[1]
        if a in g and b in g:
            g.add_edge(a, b, order=_order_name(bond[2]))
    return g


def _terminal_oxygens(adj, el, anchor):
    return (n for n in adj.get(anchor, ()) if el.get(n) == "O" and len(adj[n]) == 1)


def _alpha_structure(atom_array, connection_atoms):
    if atom_array.bonds is None:
        return None, None
    g = _heavy_adjacency(atom_array)
    return g, _alpha_backbone_atoms(g, connection_atoms)


def _canonical_backbone_renames(atom_array, profile, chemdb, connection_atoms=None):
    """Resolve declared backbone aliases before donating missing reference atoms."""
    if profile.backbone_type == "alpha_aa":
        graph, found = _alpha_structure(atom_array, connection_atoms)
        if found is None:
            return {}
        o_atom = _first_oxygen(graph[1].get(found[2], ()), graph[2])
        names = {str(n) for n in atom_array.atom_name}
        rname = str(atom_array.res_name[0]) if len(atom_array) else "residue"
        renames = {}
        for actual, canon in zip((*found, o_atom), _CANONICAL_ALPHA_BACKBONE):
            if actual is None or actual == canon:
                continue
            if canon in names:
                raise ValueError(
                    f"{rname}: {canon!r} is a reserved backbone name for "
                    f"noncanonical residues; the backbone {canon} here is "
                    f"{actual!r}, so the atom already called {canon!r} has to be "
                    "renamed in the input"
                )
            renames[actual] = canon
        return renames
    ref = _reference_residue(chemdb, profile)
    if ref is None:
        return {}
    names = set(atom_array.atom_name)
    bb = {n for n, _ in profile.backbone_types}
    renames = {}
    for al in ref.atom_aliases:
        if al.name not in bb or al.alt_name not in names:
            continue
        if al.name in names or al.name in renames.values():
            raise ValueError(
                f"{atom_array.res_name[0]}: multiple atoms map to backbone "
                f"atom {al.name!r}, including {al.alt_name!r}"
            )
        renames[al.alt_name] = al.name
    if profile.polymer_type != "nucleic_acid":
        return renames
    adj, dbl, els = _heavy_adjacency(atom_array)
    path, _ = _na_sugar_mainchain(adj, els)
    chain = profile.mainchain_atoms
    if path is None or path[1:] != chain[1:] or els.get(path[0]) != "P":
        return renames
    actual, phos = path[0], chain[0]
    if actual != phos:
        if phos in names or phos in renames.values():
            raise ValueError(
                f"{atom_array.res_name[0]}: multiple atoms map to phosphate {phos}"
            )
        renames[actual] = phos
    nbs = set(_backbone_graph(profile, ref)[phos])
    # Keep extra terminal oxygens free to leave during capping.
    if len(adj[actual]) > len(nbs):
        return renames
    srcs = sorted(
        (
            n
            for n in _terminal_oxygens(adj, els, actual)
            if n not in renames and n not in bb
        ),
        key=lambda n: (n not in dbl.get(actual, ()), n),
    )
    tgts = sorted(nbs - set(chain) - names - set(renames.values()))
    if len(srcs) == len(tgts):
        renames.update(zip(srcs, tgts))
    return renames


def _ring_nitrogen_angle_atom(atom_array, connection_atoms=None) -> Optional[str]:
    """Return the ring atom needing a local copy of Cartbonded's CD wildcard."""
    graph, found = _alpha_structure(atom_array, connection_atoms)
    if found is None:
        return None
    sub, _ = _ring_substituent_on_nitrogen(graph[0], graph[2], *found[:2])
    return None if sub == _CANONICAL_RING_ATOM else sub


def _substituted_wildcard_rows(cartbonded_db, canonical, replacement, present):
    """Copy peptide wildcard rows matching exactly one alias of the local atom."""
    wc = cartbonded_db.residue_params.get("wildcard")
    if wc is None:
        return {}
    names = (canonical,) if isinstance(canonical, str) else tuple(canonical)

    def rename(atoms, may_flip):
        if may_flip and any(f"+{n}" in atoms for n in names):
            atoms = tuple(
                a[1:] if a.startswith("+") else "+" + a for a in reversed(atoms)
            )
        matched = [n for n in names if n in atoms]
        if len(matched) != 1:
            return None
        tgt = matched[0]
        if any(not a.startswith("+") and a != tgt and a not in present for a in atoms):
            return None
        return (
            atoms
            if tgt.startswith("+")
            else tuple(replacement if a == tgt else a for a in atoms)
        )

    rows = {}
    for group, attr_name, n_at, may_flip in _WILDCARD_GROUPS:
        fields = tuple(f"atm{i}" for i in range(1, n_at + 1))
        rows[group] = [
            (atoms, p)
            for p in getattr(wc, attr_name)
            if (atoms := rename(tuple(getattr(p, f) for f in fields), may_flip))
        ]
    return rows


def _noncanonical_junction_substitutions(residue_type, atom_type_index, source=None):
    """Map peptide junction frames onto their bonded, retained chemical atoms."""
    mc = tuple(residue_type.properties.polymer.mainchain_atoms or ())
    if not mc:
        return []
    els = {a.name: atom_type_index[a.atom_type].element for a in residue_type.atoms}
    conns = {c.name: c.atom for c in residue_type.connections}
    src_ord = {}
    if source is not None:
        names = source.atom_name
        for a, b, order in source.bonds.as_array():
            src_ord[frozenset((names[a], names[b]))] = struc.BondType(order).name
    nbs = {n: {} for n in els}
    for bond in residue_type.bonds:
        a, b = bond[0], bond[1]
        order = src_ord.get(frozenset((a, b)), _order_name(bond[2]))
        nbs[a][b] = nbs[b][a] = order
    subs, cap = [], len(mc) == 1
    for port, elem, end, adj_i in (("up", "C", -1, -2), ("down", "N", 0, 1)):
        anchor = conns.get(port)
        if anchor != mc[end] or els.get(anchor) != elem:
            continue
        bonded = nbs[anchor]
        m = {elem: anchor}
        if elem == "C":
            ox = [a for a, o in bonded.items() if els[a] == "O" and o == "DOUBLE"]
            if len(ox) != 1:
                continue
            m["O"] = ox[0]
        elif any(o != "SINGLE" for o in bonded.values()):
            continue
        cs = sorted(a for a, o in bonded.items() if els[a] == "C" and o == "SINGLE")
        ca = next(iter(cs), None) if cap else mc[adj_i]
        if ca is not None:
            if ca not in cs:
                continue
            m["CA"] = ca
        if elem == "N":
            if cap and len(cs) == 2:
                other = cs[1]
                ring = any(
                    {a, b} == {anchor, other} and in_r
                    for a, b, _, in_r in residue_type.bonds
                )
                m["CD" if ring else "CN"] = other
            hs = sorted(a for a in bonded if els[a] == "H")
            if hs:
                m["H"] = "H" if "H" in hs else hs[0]
        if any(k != v for k, v in m.items()):
            subs.append(m)
        if cap and elem == "N":
            subs.extend({"H": h} for h in hs if h != m.get("H"))
    return subs


def _profile_for_atom_array(
    atom_array, connection_atoms=None, chemdb=None
) -> Optional[PolymerProfile]:
    """The profile describing this residue's backbone, or None."""
    if chemdb is None:
        chemdb = default_patched_chemical_database()
    graph = _heavy_adjacency(atom_array)
    adj, dbl, el = graph
    path, kind = _nucleotide_backbone(adj, el, connection_atoms)
    if kind is not None:
        return _na_profile_for_structure(
            adj, el, path, connection_atoms, _na_profile(chemdb, kind)
        )
    if _is_carbohydrate(adj, el, connection_atoms):
        return None
    if connection_atoms and len(connection_atoms) == 1:
        known = next(iter(connection_atoms))
        cands = _chain_end_candidates(atom_array, known, graph)
        if cands == []:
            if el.get(known, "").strip().upper() == "C":
                idx = np.flatnonzero(atom_array.atom_name == known)
                has_any = (
                    len(idx)
                    and (
                        atom_array.bonds.get_bonds(int(idx[0]))[1] == struc.BondType.ANY
                    ).any()
                )
                if not has_any and not _has_acyl_double_bond(known, dbl, el):
                    return None
            return _cap_polymer_profile(atom_array, known, chemdb, graph=graph)
        connection_atoms = _select_connection_atoms(
            atom_array, graph, connection_atoms, known, cands
        )
    if _alpha_backbone_atoms(graph, connection_atoms) is not None:
        return _alpha_profile(chemdb)
    path = _mainchain_path(graph, connection_atoms)
    return (
        _generic_polymer_profile(path, el, chemdb)
        if path is not None and len(path) >= 3
        else None
    )


def _without_atoms(profile, dropped):
    return attr.evolve(
        profile,
        mainchain_atoms=tuple(a for a in profile.mainchain_atoms if a not in dropped),
        backbone_types=tuple(t for t in profile.backbone_types if t[0] not in dropped),
        backbone_h_types=tuple(
            t for t in profile.backbone_h_types if t[0] not in dropped
        ),
        transplant_icoors=tuple(
            a for a in profile.transplant_icoors if a not in dropped
        ),
    )


def _without_connection(profile, which):
    conn, atom = getattr(profile, which)
    blocked, prefix, caps = {atom}, conn + ":", []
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
            (n, atoms)
            for n, atoms in profile.mainchain_torsions
            if not any(a.startswith(prefix) or a in blocked for a in atoms)
        ),
    )


def _na_profile_for_structure(adj, els, path, connection_atoms, profile):
    """Drop unavailable ports on deoxy sugars and substituted nucleotide ends."""
    if profile is None:
        return profile
    if profile.up is not None:
        if els.get(path[-1]) != "O":
            profile = _without_atoms(
                _without_connection(profile, "up"), {profile.up[1]}
            )
        elif adj[path[-1]] - {path[-2]}:
            profile = _without_connection(profile, "up")
    if profile.down is None:
        return profile
    start = path[0]
    if els.get(start) == "O" and adj[start] - {path[1]}:
        profile = _without_connection(profile, "down")
        missing = {a for a, _ in profile.backbone_types if a not in els}
        return _without_atoms(profile, missing) if missing else profile
    if els.get(start) != "P" or start in (connection_atoms or ()):
        return profile
    sub = any(
        els.get(n) == "O" and n != path[1] and len(adj[n]) > 1 for n in adj[start]
    )
    return _without_connection(profile, "down") if sub else profile


def _na_sugar_mainchain(adj, el):
    """Infer (P)-O5'-C5'-C4'-C3'-(O3') from the ring, preferring intact O3'."""
    rings = [{h, *p} for h, p in _hetero_carbon_rings(adj, el, (5,))]
    for req_o3 in (True, False):
        for ring in rings:
            hetero = next(a for a in ring if el.get(a) != "C")
            for c3 in ring:
                if c3 == hetero:
                    continue
                exo_o = sorted(n for n in adj[c3] - ring if el.get(n) == "O")
                if req_o3 != bool(exo_o):
                    continue
                for c4 in sorted(adj[c3] & ring):
                    if c4 == hetero or hetero not in adj[c4]:
                        continue
                    for c5 in sorted(n for n in adj[c4] - ring if el.get(n) == "C"):
                        for o5 in sorted(n for n in adj[c5] - ring if el.get(n) == "O"):
                            for o3 in exo_o or [None]:
                                path = [o5, c5, c4, c3] + (
                                    [o3] if o3 is not None else []
                                )
                                if len(set(path)) != len(path):
                                    continue
                                ph = [n for n in sorted(adj[o5]) if el.get(n) == "P"]
                                return tuple(ph[:1] + path), tuple(ring)
    return None, None


def _hetero_carbon_rings(adj, el, sizes, *, oxygen_only: bool = False):
    """Yield ``(hetero, carbon_path)`` for single-heteroatom rings of given sizes."""
    for h in sorted(adj):
        elem = el.get(h)
        if (elem != "O") if oxygen_only else (elem in ("C", "H", None)):
            continue
        nbs = sorted(n for n in adj[h] if el.get(n) == "C")
        if len(nbs) != 2:
            continue
        path = _shortest_path({a: bs - {h} for a, bs in adj.items()}, *nbs)
        if (
            path is not None
            and len(path) + 1 in sizes
            and all(el.get(a) == "C" for a in path)
        ):
            yield h, path


def _is_carbohydrate(adj, el, connection_atoms) -> bool:
    """Check for a furanose or pyranose ring with an anomeric carbon."""
    ring = next(_hetero_carbon_rings(adj, el, (5, 6), oxygen_only=True), None)
    if ring is None:
        return False
    ring_o, carbons = ring
    ring_atoms, attached = {ring_o, *carbons}, frozenset(connection_atoms or ())
    return any(
        c in attached or any(el.get(o) == "O" and o not in ring_atoms for o in adj[c])
        for c in adj[ring_o]
        if c in ring_atoms
    )


def _na_backbone_kind(atom_array, connection_atoms) -> Optional[str]:
    """Return ``"dna"`` or ``"rna"`` for a standard nucleotide backbone."""
    if not connection_atoms:
        return None
    adj, _, el = _heavy_adjacency(atom_array)
    return _nucleotide_backbone(adj, el, connection_atoms)[1]


def _nucleotide_backbone(adj, el, connection_atoms):
    if not connection_atoms:
        return None, None
    path, ring = _na_sugar_mainchain(adj, el)
    if path is None or not set(connection_atoms) <= {path[0], path[-1]}:
        return None, None
    c4, c3 = [a for a in path if a in ring][-2:]
    c2 = next(a for a in adj[c3] & set(ring) if a != c4)
    has_o2 = any(el.get(o) == "O" for o in adj[c2] if o not in ring)
    return path, "rna" if has_o2 else "dna"


def _require_residue_bonds(atom_array) -> None:
    if atom_array.bonds is None or (
        atom_array.array_length() > 1 and atom_array.bonds.get_bond_count() == 0
    ):
        raise ValueError(
            "residue carries no bond table; read the structure with "
            "include_bonds=True so its chemistry can be derived"
        )


def _displaced_atoms(atom_array, profile):
    adj, dbl, els = _heavy_adjacency(atom_array)
    displaced, retained = set(), {n for n, _ in profile.backbone_types}
    tmpl = getattr(atom_array, "_custom_ccd_registry", {}).get(
        str(atom_array.res_name[0])
    )
    for _, anchor in profile.connections:
        sym, dbls = els.get(anchor), dbl.get(anchor, ())
        if sym == "P":
            if len(adj[anchor]) + len(dbls) < 5:
                continue
        elif sym != "C" or not _has_acyl_double_bond(anchor, dbl, els):
            continue
        leaving = [
            n
            for n in _terminal_oxygens(adj, els, anchor)
            if n not in dbls and (sym == "C" or n not in retained)
        ]
        if len(leaving) >= 2 and tmpl is not None:
            groups = get_leaving_atom_groups(tmpl).get(anchor, ())
            declared = [n for n in leaving if any(n in g for g in groups)]
            if len(declared) == 1:
                leaving = declared
        if len(leaving) > 1:
            raise ValueError(
                f"Ambiguous leaving atoms at polymer connection {anchor}: {leaving}"
            )
        displaced.update(leaving)
    return displaced


def _cap_residue(
    atom_array, profile: PolymerProfile, *, include_coordinates=True, rebuilt=()
):
    """Return the capped heavy atoms and cap name mapping."""
    names = {str(n) for n in atom_array.atom_name}
    if missing := sorted(profile.required_atoms() - names):
        raise ValueError(f"residue is missing backbone atom(s) {missing}")
    _require_residue_bonds(atom_array)
    cap_names = {}
    for cap in profile.caps:
        name, sfx = cap.name, 0
        while name in names:
            sfx += 1
            name = f"{cap.name}{sfx}"
        cap_names[cap.name] = name
        names.add(name)
    width = max(map(len, names))
    del names
    keep = np.array(
        [str(e) not in _HYDROGEN_ELEMENTS for e in atom_array.element]
    ) & ~np.isin(atom_array.atom_name, list(_displaced_atoms(atom_array, profile)))
    res = atom_array[np.nonzero(keep)[0]]
    n_res = res.array_length()
    out = struc.AtomArray(n_res + len(profile.caps))
    out.coord[:] = np.nan
    defaults = set(out.get_annotation_categories())
    for ann in res.get_annotation_categories():
        src = res.get_annotation(ann)
        if ann in defaults and out.get_annotation(ann).dtype == src.dtype:
            vals = out.get_annotation(ann)
        else:
            vals = np.zeros(len(out), dtype=src.dtype)
            out.set_annotation(ann, vals)
        vals[:n_res] = src
    if out.atom_name.dtype.kind != "U" or out.atom_name.dtype.itemsize < 4 * width:
        out.set_annotation("atom_name", out.atom_name.astype(f"U{width}"))
    if include_coordinates:
        pos = {str(n): c for n, c in zip(res.atom_name, res.coord)}
        out.coord[:n_res] = res.coord
    for i, cap in enumerate(profile.caps, n_res):
        name = cap_names[cap.name]
        if include_coordinates:
            frame = [pos[cap_names.get(r, r)] for r in cap.refs]
            while len(frame) < 3:
                frame.insert(0, _synthetic_reference(*frame))
            pos[name] = out.coord[i] = _place_atom(
                *frame, cap.d, cap.angle, cap.dihedral
            )
        out.atom_name[i], out.element[i] = name, cap.element
    cats = frozenset(atom_array.get_annotation_categories())
    for field in _RESIDUE_IDENTITY:
        if field in cats:
            getattr(out, field)[n_res:] = getattr(atom_array, field)[0]
    idx = {str(n): i for i, n in enumerate(out.atom_name)}
    ord_map = {"SINGLE": struc.BondType.SINGLE, "DOUBLE": struc.BondType.DOUBLE}
    cap_bonds = np.asarray(
        [
            (
                idx[cap_names[c.name]],
                idx[cap_names.get(c.bond_to, c.bond_to)],
                ord_map[c.bond_order],
            )
            for c in profile.caps
        ],
        dtype=np.int64,
    ).reshape(-1, 3)
    out.bonds = struc.BondList(
        len(out), np.concatenate((res.bonds.as_array(), cap_bonds))
    )
    if include_coordinates and rebuilt:
        # Keep the fourth substituent opposite the cap at a tetrahedral junction.
        xyz = out.coord
        for cap_i, ctr, _ in cap_bonds:
            nbs, _ = out.bonds.get_bonds(ctr)
            if len(nbs) != 4 or out.atom_name[ctr] in rebuilt:
                continue
            miss = [i for i in nbs if out.atom_name[i] in rebuilt]
            if len(miss) != 1 or len(out.bonds.get_bonds(miss[0])[0]) != 1:
                continue
            leaf = miss[0]
            a, b = [i for i in nbs if i not in (cap_i, leaf)]
            norm = np.cross(xyz[a] - xyz[ctr], xyz[b] - xyz[ctr])
            h = np.dot(xyz[leaf] - xyz[ctr], norm)
            if h * np.dot(xyz[cap_i] - xyz[ctr], norm) > 0:
                xyz[leaf] -= 2 * h * norm / np.dot(norm, norm)
    return out, cap_names


def _na_profile(chemdb, kind: str) -> Optional[PolymerProfile]:
    """Return the cached DNA or RNA profile derived from ``chemdb``."""
    return _POLYMER_PROFILE_CACHE.get_or_create(
        chemdb, ("na", kind), lambda: _build_na_profile(chemdb, kind)
    )


def _base_attachments(adj, ring, mainchain, element_of):
    return [
        (a, o)
        for a in ring
        for o in sorted(adj[a])
        if o not in ring
        and o not in mainchain
        and element_of(o) not in ("H", None)
        and _reaches_a_ring(adj, o, a)
    ]


def _sugar_backbone(residue, mainchain, element):
    """Return backbone atoms, sugar ring, glycosidic bond and residue atom types."""
    adj, types = _bond_adjacency(residue.bonds, as_set=True), _residue_types(residue)
    if not set(mainchain) <= types.keys():
        return None
    ring = _smallest_ring_through(adj, mainchain[-2], mainchain[-3])
    if ring is None or len(ring) != 5:
        return None
    cyc = _base_attachments(
        adj, ring, mainchain, lambda n: element.get(types.get(n, ""))
    )
    if len(cyc) > 1:
        return None
    if not cyc:
        return {n for n in adj if n in types}, ring, None, types
    anchor, base = cyc[0]
    adj[anchor].remove(base)
    return _component(adj, mainchain[0]), ring, cyc[0], types


def _reaches_a_ring(adj, start, blocked):
    """Whether a ring lies on the far side of the ``blocked``-``start`` bond."""
    comp = _component(adj, start, blocked)
    return sum(len(comp.intersection(adj[a])) for a in comp) // 2 >= len(comp)


def _smallest_ring_through(adj, first, second):
    """The shortest cycle containing the bond ``first``-``second``."""
    if first == second:
        return None
    path = _shortest_path({**adj, first: set(adj[first]) - {second}}, first, second)
    return [second, *path[:-1]] if path else None


def _build_na_profile(chemdb, kind: str) -> Optional[PolymerProfile]:
    residues = [
        r for r in _base_residues(chemdb, kind) if r.properties.polymer.mainchain_atoms
    ]
    if not residues:
        return None
    el, mc, dn, up, btype = _common_mainchain_and_connections(chemdb, residues)
    bbs, rings, anchors, types, h_types = [], [], [], {}, {}
    for res in residues:
        if (found := _sugar_backbone(res, mc, el)) is None:
            continue
        bb, ring, bond, at = found
        bbs.append(bb)
        if bond is not None:
            anchors.append(bond[0])
        rings.append(tuple(ring))
        for n in bb:
            if el.get(at.get(n, "")) != "H":
                types.setdefault(n, []).append(at[n])
        _collect_backbone_hydrogens(h_types, res, bb, at, el)
    if not bbs:
        return None
    shared = set.intersection(*bbs)
    anchors = (_mode(anchors),) if anchors else tuple(sorted(_mode(rings)))
    ref = residues[0]
    tors = {}
    for res in residues:
        at = _residue_types(res)
        for t in res.torsions:
            if t.name in tors:
                continue
            atoms = tuple(
                f"{a.connection}:{a.bond_sep_from_conn}" if a.atom is None else a.atom
                for a in (t.a, t.b, t.c, t.d)
            )
            if not any(el.get(at.get(a, "")) == "H" for a in atoms) and all(
                a in shared or ":" in a for a in atoms
            ):
                tors[t.name] = atoms
    return PolymerProfile(
        **_backbone_fields(kind, mc, dn, up, ref.name),
        polymer_type=ref.properties.polymer.polymer_type,
        connection_bond_type=btype,
        caps=_na_caps({i.name: i for i in ref.icoors}, mc, dn, up),
        down_partner="OY",
        up_partner="PY",
        sidechain_root_atoms=anchors,
        backbone_types=_common_types(types),
        amide_n_types=None,
        backbone_h_types=_common_types(h_types),
        mainchain_torsions=tuple(tors.items()),
        transplant_icoors=(),
        glycosidic_torsion="chi1",
        icoor_root=next(
            (i.name for i in ref.icoors if i.name == i.parent and i.name in mc), None
        ),
    )


def _na_caps(icoors, mainchain, down_atom, up_atom, reference=None):
    """Build 5' and 3' cap stubs for a nucleotide backbone."""
    phos, o5, c5, c4, c3 = mainchain[:5]
    ref_p, ref_up = reference or (phos, up_atom)
    pframe = (c3, up_atom, "PY")
    return (
        _stub_from_icoor("OY", "O", (c5, o5, down_atom), icoors["down"], -64.0),
        _stub_from_icoor("CY", "C", (o5, phos, "OY"), icoors[ref_up]),
        _stub_from_icoor("PY", "P", (c4, c3, up_atom), icoors["up"]),
        _stub_from_icoor("OY1", "O", pframe, icoors["OP1"], -130.0, "DOUBLE"),
        _stub_from_icoor("OY2", "O", pframe, icoors["OP2"], 114.0),
        _stub_from_icoor("OY3", "O", pframe, icoors[ref_p], 0.0),
    )


def _glycosidic_torsion_atoms(profile, adjacency, element):
    """Return the four glycosidic torsion atom names, or None."""
    mc = profile.mainchain_atoms
    if len(mc) < 5 or (ring := _smallest_ring_through(adjacency, mc[3], mc[4])) is None:
        return None
    if len(ring) != 5:
        return None
    het = [a for a in ring if element.get(a) not in ("C", None)]
    if (
        len(het) != 1
        or len(att := _base_attachments(adjacency, ring, mc, element.get)) != 1
    ):
        return None
    anchor, base = att[0]
    out = [
        n
        for n in sorted(adjacency[base])
        if n != anchor and element.get(n) not in ("H", None)
    ]
    if not out:
        return None
    last = max(
        out,
        key=lambda n: (
            sum(o != base and _reaches_a_ring(adjacency, o, n) for o in adjacency[n]),
            [-ord(c) for c in n],
        ),
    )
    return (het[0], anchor, base, last)


def _generic_na_profile(path, chemdb) -> PolymerProfile:
    """Build a nonstandard nucleic-acid profile capped on phosphate/3'-O ends."""
    ref = _na_profile(chemdb, "dna")
    icoors, ref_ends = {}, None
    if ref is not None:
        if (donor := _reference_residue(chemdb, ref)) is not None:
            icoors = {i.name: i for i in donor.icoors}
        ref_ends = ref.mainchain_atoms[0], ref.up[1]
    return _nonstandard_profile(
        path,
        "nonstandard_na",
        "nucleic_acid",
        connection_bond_type="SINGLE",
        caps=_na_caps(
            icoors,
            (path[0], path[1], path[2], path[-3], path[-2]),
            path[0],
            path[-1],
            ref_ends,
        ),
        down_partner="OY",
        up_partner="PY",
        terminus_template_backbone="dna",
        icoor_root=path[1] if len(path) > 1 else None,
    )


def _complete_backbone_from_reference(atom_array, profile, param_db):
    """Donate missing terminal backbone atoms from the profile's canonical reference."""
    if profile.reference_restype is None or not profile.backbone_types:
        return atom_array
    wanted = {n for n, _ in profile.backbone_types} - {
        str(n) for n in atom_array.atom_name
    }
    if not wanted or (donor := _reference_residue(param_db.chemical, profile)) is None:
        return atom_array
    g = _backbone_graph(profile, donor)
    optional = wanted - profile.required_atoms()
    subs = {}
    if optional and atom_array.bonds is not None:
        obs, dbl, _ = _heavy_adjacency(atom_array)
        for leaf in sorted(optional, reverse=True):
            if g.degree[leaf] != 1:
                continue
            (parent,) = g[leaf]
            order = g[parent][leaf]["order"]
            for n in sorted(obs.get(parent, set()) - g.nodes - subs.keys()):
                if order == "AROMATIC" or (n in dbl.get(parent, ())) == (
                    order == "DOUBLE"
                ):
                    subs[n] = leaf
                    break
    wanted.difference_update(subs.values())
    if not wanted:
        return atom_array
    names = [subs.get(n, n) for n in atom_array.atom_name]
    placed = _fit_missing_coordinates(
        g,
        wanted,
        full_ideal_coords(donor, dtype=np.float32),
        dict(zip(names, atom_array.coord)),
    )
    if placed is None:
        return atom_array
    added = struc.AtomArray(len(wanted))
    added.bonds = struc.BondList(len(added))
    els, types = _atom_type_elements(param_db.chemical), _residue_types(donor)
    for i, n in enumerate(sorted(wanted)):
        added.coord[i], added.atom_name[i] = placed[n], n
        added.element[i] = els.get(types.get(n), n[0])
    cats = frozenset(atom_array.get_annotation_categories())
    for field in _RESIDUE_IDENTITY:
        if field in cats:
            src = atom_array.get_annotation(field)
            added.set_annotation(field, np.full(len(added), src[0], dtype=src.dtype))
    combined = concatenate_atom_array_plus(
        [atom_array, added], on_annotation_mismatch_policy="drop"
    )
    idx = {str(n): i for i, n in enumerate(combined.atom_name)}
    known = (
        (names[i], names[j], struc.BondType(order).name)
        for i, j, order in combined.bonds.as_array()
        if g.has_edge(names[i], names[j])
    )
    for (a, b), order in _chemical_bond_orders(
        donor, param_db.chemical, known_orders=known
    ).items():
        if a in idx and b in idx and (a in wanted or b in wanted):
            combined.bonds.add_bond(idx[a], idx[b], struc.BondType[order])
    return combined


def _base_skeleton(residue_type, mainchain, element_of):
    parts = _sugar_backbone(residue_type, mainchain, element_of)
    if parts is None or parts[2] is None:
        return None
    bb, _, _, types = parts
    names = sorted(
        n
        for n in types
        if n not in bb and element_of.get(types[n], "") not in ("H", "")
    )
    if not names:
        return None
    idx, mol = {n: i for i, n in enumerate(names)}, Chem.RWMol()
    for n in names:
        mol.AddAtom(Chem.Atom(element_of[types[n]]))
    for bond in residue_type.bonds:
        if bond[0] in idx and bond[1] in idx:
            mol.AddBond(idx[bond[0]], idx[bond[1]], Chem.BondType.SINGLE)
    return mol.GetMol()


def _na_base_reference(residue_type, profile, chemdb, minimum=0.5):
    """Find the canonical base torsion tables closest to ``residue_type``."""
    from tmol_core.scoring.na_torsion import BASE_FOR_NAME3, UNKNOWN_BASE_REFERENCE

    kind = profile.backbone_type
    fallback = UNKNOWN_BASE_REFERENCE[kind]
    el_of = _atom_type_elements(chemdb)
    if (query := _base_skeleton(residue_type, profile.mainchain_atoms, el_of)) is None:
        return fallback
    best, score = fallback, minimum
    for name, ref in sorted(
        (r.io_equiv_class, r)
        for r in _base_residues(chemdb, kind)
        if r.io_equiv_class in BASE_FOR_NAME3
    ):
        skel = _base_skeleton(ref, ref.properties.polymer.mainchain_atoms, el_of)
        if skel is None:
            continue
        sh = rdFMCS.FindMCS(
            [query, skel],
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            ringMatchesRingOnly=True,
        ).numAtoms
        sim = sh / (query.GetNumAtoms() + skel.GetNumAtoms() - sh) if sh else 0.0
        if sim > score:
            best, score = name, sim
    return best
