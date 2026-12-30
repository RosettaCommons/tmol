"""Declarative polymer backbone profiles for capping and preparing noncanonical residues."""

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
from tmol_core.ligand import _graph_utils as _gu
from tmol_core.ligand._detect import _leaving_atom_mask, _lookup_custom_ccd_templates
from tmol_core.ligand._input_repair import _fit_missing_coordinates
from tmol_core.weak_identity_cache import WeakIdentityLRU

logger = logging.getLogger(__name__)
_H_ELEMS = _gu._HYDROGEN_ELEMENTS
_RESIDUE_IDENTITY = frozenset(
    "res_name chain_id res_id hetero ins_code sym_id transformation_id chain_iid".split()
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
_BT = struc.BondType
_ARO_BONDS = (_BT.AROMATIC, _BT.AROMATIC_SINGLE, _BT.AROMATIC_DOUBLE)
_NITROGEN_BOND_VALENCE = MappingProxyType(
    {_BT.SINGLE: 1, _BT.DOUBLE: 2, _BT.TRIPLE: 3, **dict.fromkeys(_ARO_BONDS, 1.5)}
)
_POLYMER_PROFILE_CACHE = WeakIdentityLRU()
_PROFILE_DEFAULTS = {
    **dict.fromkeys(
        "reference_restype down_partner up_partner sidechain_root_atoms amide_n_types".split()
    ),
    **dict.fromkeys("backbone_types backbone_h_types transplant_icoors".split(), ()),
}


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
    amide_n_types: Optional[Tuple[str, str]]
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
        return tuple(c for c in (self.down, self.up) if c is not None)

    @property
    def connection_partners(self):
        pairs = ((self.down, self.down_partner), (self.up, self.up_partner))
        return tuple((c[0], p) for c, p in pairs if c is not None)

    def required_atoms(self):
        return frozenset(self.mainchain_atoms) | {a for _, a in self.connections}


def _atom_index(atom_array):
    return {str(n): i for i, n in enumerate(atom_array.atom_name)}


def _base_residues(chemdb, kind):
    return (
        r
        for r in chemdb.residues
        if r.name == r.base_name and r.properties.polymer.backbone_type == kind
    )


def _reference_residue(chemdb, profile):
    if (ref := profile.reference_restype) is None:
        return None
    return next((r for r in chemdb.residues if r.name == ref), None)


def _mode(values):
    counts = Counter(values)
    return max(counts, key=counts.get, default=None)


def _stub(name, el, refs, ic, dihedral=180.0, order="SINGLE", d=None):
    ang, dist = 180.0 - math.degrees(ic.theta), ic.d if d is None else d
    return CapAtom(name, el, refs, dist, ang, dihedral, refs[-1], order)


def _alpha_profile(chemdb) -> PolymerProfile:
    return _POLYMER_PROFILE_CACHE.get_or_create(
        chemdb, "alpha", functools.partial(_build_alpha_profile, chemdb)
    )


def _common_mc_conns(chemdb, residues):
    el = _gu._atom_type_elements(chemdb)
    mc = _mode(r.properties.polymer.mainchain_atoms for r in residues)
    conns = _mode(
        tuple((c.name, c.atom, c.type) for c in r.connections if c.atom in mc)
        for r in residues
    )
    by = {n: (a, k) for n, a, k in conns}
    return el, mc, by["down"][0], by["up"][0], by["down"][1]


def _collect_bb_h(samples, residue, backbone, atom_types, element):
    for a, b, *_ in residue.bonds:
        for x, y in ((a, b), (b, a)):
            if x in backbone and element.get(atom_types.get(y, "")) == "H":
                samples.setdefault(x, []).append(atom_types[y])


def _common_types(samples, names=None):
    keys = sorted(samples) if names is None else names
    return tuple((n, _mode(samples[n])) for n in keys)


def _make_profile(
    name, ptype, path, btype, caps, *, backbone_type=None, partners=None, **kw
):
    path, tors = tuple(path), ()
    if len(path) >= 3:
        ats = ("down:0", *path, "up:0", "up:1")
        ns = ("phi", *(f"theta{i}" for i in range(1, len(path) - 2)), "psi", "omega")
        tors = tuple((n, ats[i : i + 4]) for i, n in enumerate(ns))
    base = dict(_PROFILE_DEFAULTS, name=name, polymer_type=ptype, mainchain_atoms=path)
    base.update(
        backbone_type=name if backbone_type is None else backbone_type, caps=caps
    )
    base.update(connection_bond_type=btype, down=("down", path[0]), up=("up", path[-1]))
    base["mainchain_torsions"] = tors
    if partners is not None:
        base["down_partner"], base["up_partner"] = partners
    return PolymerProfile(**{**base, **kw})


def _build_alpha_profile(chemdb) -> PolymerProfile:  # noqa: C901
    residues = [
        r
        for r in _base_residues(chemdb, "alpha_aa")
        if r.properties.is_canonical and r.properties.polymer.is_polymer
    ]
    if not residues:
        raise ValueError("the chemical database defines no alpha amino acids")
    el, mc, dn, up, btype = _common_mc_conns(chemdb, residues)
    types, h_types, off_mc, branches, sh_ex, mc_set = {}, {}, [], [], {}, set(mc)
    targets = frozenset((dn, up, "down", "up", *mc))
    for res in residues:
        at, adj = _gu._residue_types(res), _gu._bond_adjacency(res.bonds, as_set=True)
        for n, t in at.items():
            types.setdefault(n, []).append(t)
        _collect_bb_h(h_types, res, mc, at, el)
        res_o = set()
        for a in mc:
            for o in adj[a] - mc_set:
                if (sym := el.get(at[o])) != "H":
                    branches.append((a, o))
                    if sym == "O":
                        off_mc.append(o)
                        res_o.add(o)
        for ic in res.icoors:
            if (n := ic.name) in targets or n in res_o:
                key = (ic.d, round(ic.theta, 6))
                sh_ex.setdefault(n, {}).setdefault(key, []).append(ic)
    co = _mode(off_mc)
    sc = _mode(a for a, o in branches if o != co)
    n_types = Counter(types[dn]).most_common()
    sh = {n: max(sh_ex[n].values(), key=len)[0] for n in (*targets, co) if n in sh_ex}
    bef, aft = (sc, dn, "CY"), (sc, up, "NM")
    caps = (
        _stub("CY", "C", (up, sc, dn), sh["down"]),
        _stub("OY", "O", bef, sh[co], 0.0, "DOUBLE"),
        _stub("CAY", "C", bef, sh["up"], d=sh[sc].d),
        _stub("NM", "N", (dn, sc, up), sh["up"]),
        _stub("CM", "C", aft, sh["down"], d=sh[sc].d),
    )
    bb_t = _common_types(types, (n for n in (*mc, co) if n != dn))
    ti = (*mc, "up", co, "down")
    kw = dict(reference_restype=residues[0].name, down=("down", dn), up=("up", up))
    kw.update(partners=("CY", "NM"), sidechain_root_atoms=(sc,), backbone_types=bb_t)
    kw.update(amide_n_types=(n_types[0][0], n_types[-1][0]), renamed_h_parents=(dn,))
    kw.update(backbone_h_types=_common_types(h_types), transplant_icoors=ti)
    return _make_profile("alpha_aa", "amino_acid", mc, btype, caps, **kw)


def _cap_polymer_profile(
    atom_array, connection_atom: str, chemdb, *, graph=None
) -> PolymerProfile:
    """Build a profile for a terminal cap bonded through ``connection_atom``."""
    alpha, ca, ev = _alpha_profile(chemdb), connection_atom, attr.evolve
    adj, dbl, el = _heavy_adjacency(atom_array) if graph is None else graph
    by_n, dbls = el.get(ca) == "N", dbl.get(ca, ())
    nb = min(sorted(adj.get(ca, ())), key=dbls.__contains__, default=None)
    frame, stubs = ((ca,) if nb is None else (nb, ca)), {c.name: c for c in alpha.caps}
    partner, leaves = ("CY", ("OY", "CAY")) if by_n else ("NM", ("CM",))
    caps = (
        ev(stubs[partner], refs=frame, bond_to=ca),
        *(ev(stubs[n], refs=(*frame, partner), bond_to=partner) for n in leaves),
    )
    if by_n:
        an, bh = alpha.amide_n_types[0], dict(alpha.backbone_h_types).get(alpha.down[1])
        side = dict(
            down=("down", ca), up=None, down_partner="CY", amide_n_types=(an, an)
        )
        side.update(backbone_types=((ca, an),), renamed_h_parents=(ca,))
        side["backbone_h_types"] = ((ca, bh),)
    else:
        types = ((ca, dict(alpha.backbone_types)[alpha.up[1]]),)
        if co := next((o for o in sorted(dbls) if el.get(o) == "O"), None):
            mc_a = alpha.mainchain_atoms
            ext = next((t for n, t in alpha.backbone_types if n not in mc_a), None)
            types += ((co, ext),)
        side = dict(down=None, up=("up", ca), up_partner="NM", backbone_types=types)
    kw = dict(backbone_type="nonstandard_aa", sidechain_root_atoms=(), **side)
    pt, bt = alpha.polymer_type, alpha.connection_bond_type
    return _make_profile("cap", pt, (ca,), bt, caps, **kw)


def _place_atom(a, b, c, d, angle, dihedral):
    """Place a point at distance d from c, angle b-c-x, dihedral a-b-c-x."""
    ang, dih = math.radians(angle), math.radians(dihedral)
    bc = (v := c - b) / np.linalg.norm(v)
    n = (v := np.cross(b - a, bc)) / np.linalg.norm(v)
    rad = d * math.sin(ang)
    x, y, z = np.array((-d * math.cos(ang), rad * math.cos(dih), rad * math.sin(dih)))
    return c + x * bc + y * np.cross(n, bc) + z * n


def _synthetic_reference(b, c=None):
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
    adj, dbl = {}, {}
    for i, j, order in atom_array.bonds.as_array().tolist():
        a, b = names[i], names[j]
        if el.get(a) in _H_ELEMS or el.get(b) in _H_ELEMS:
            continue
        for x, y in ((a, b), (b, a)):
            adj.setdefault(x, set()).add(y)
            if order == _BT.DOUBLE:
                dbl.setdefault(x, set()).add(y)
    return adj, dbl, el


def _carbonyl(atom, dbl, el):
    return any(el.get(o) == "O" for o in dbl.get(atom, ()))


def _has_acyl_double_bond(atom, dbl, el):
    return any(el[n].strip().upper() in ("O", "S") for n in dbl.get(atom, ()))


def _ring_sub_on_n(adj, el, n_atom: str, ca_atom: str):
    for sub in sorted(adj.get(n_atom, ())):
        if sub != ca_atom and el.get(sub) != "H":
            ring = _smallest_ring_through(adj, n_atom, ca_atom)
            return sub, None if ring is None else len(ring)
    return None, None


def _alpha_backbone_atoms(graph, connection_atoms):
    adj, dbl, el = graph
    conns = set(connection_atoms) if connection_atoms else None
    for n in sorted(a for a in adj if el.get(a) == "N"):
        for ca in sorted(adj[n]):
            if el.get(ca) == "C":
                for c in sorted(adj[ca]):
                    if (
                        c != n
                        and el.get(c) == "C"
                        and _carbonyl(c, dbl, el)
                        and (not conns or conns <= {n, c})
                        and (
                            (sr := _ring_sub_on_n(adj, el, n, ca))[0] is None
                            or sr[1] in _PROLINE_LIKE_RING_SIZES
                        )
                    ):
                        return (n, ca, c)
    return None


def _chain_end_candidates(atom_array, known: str, graph=None) -> Optional[list]:
    """List opposite polymer connection candidates, or None if unsupported."""
    adj, dbl, el = _heavy_adjacency(atom_array) if graph is None else graph
    if el.get(known) == "N":
        cs = (c for c in sorted(adj) if el.get(c) == "C" and _carbonyl(c, dbl, el))
        return [c for c in cs if all(el.get(n) != "N" for n in adj[c])]
    cands = [n for n in sorted(el) if el[n] == "N" and n != known]
    if not cands or atom_array.bonds is None:
        return None if cands else []
    names, vmap = atom_array.atom_name.tolist(), _NITROGEN_BOND_VALENCE
    idxs = {name: i for i, name in enumerate(names)}
    bonds, hdeg = {idxs.get(n): [] for n in cands}, Counter()
    for i, j, order in atom_array.bonds.as_array().tolist():
        ni, nj = names[i], names[j]
        hdeg[ni] += el.get(nj) not in _H_ELEMS
        hdeg[nj] += el.get(ni) not in _H_ELEMS
        if i in bonds:
            bonds[i].append((nj, order))
        if j in bonds and j != i:
            bonds[j].append((ni, order))
    has_q = "charge" in atom_array.get_annotation_categories()
    charges, out = (atom_array.charge if has_q else None), []
    for n in cands:
        if (idx := idxs.get(n)) is None or not (bs := bonds[idx]):
            return None
        if any(el.get(o) in _H_ELEMS for o, _ in bs):
            out.append(n)
        elif any(k not in vmap for _, k in bs):
            return None
        elif not any(vmap[k] == 1.5 for _, k in bs):
            im = any(
                k != _BT.SINGLE and el.get(o) == "C" and hdeg[o] <= 1 for o, k in bs
            )
            tgt = None if im or charges is None else {0: 3, 1: 4}.get(charges[idx])
            if tgt is None or (val := sum(vmap[k] for _, k in bs)) > tgt:
                return None
            if val < tgt:
                out.append(n)
    return out


def _completed_connection_atoms(atom_array, connection_atoms):
    """Infer the missing polymer connection atom when only one end is bonded."""
    if not connection_atoms or len(connection_atoms) != 1:
        return connection_atoms
    known, graph = next(iter(connection_atoms)), _heavy_adjacency(atom_array)
    cands = _chain_end_candidates(atom_array, known, graph)
    return _select_connection_atoms(atom_array, graph, connection_atoms, known, cands)


def _select_connection_atoms(atom_array, graph, connection_atoms, known, candidates):
    if not candidates:
        return connection_atoms
    if len(candidates) == 1:
        return frozenset({known, candidates[0]})
    rname = str(atom_array.res_name[0]) if len(atom_array) else ""
    conv = [c for c in candidates if _alpha_backbone_atoms(graph, {known, c})]
    chosen = conv[0] if len(conv) == 1 else None
    _warn_terminal_ambiguity(rname, tuple(sorted(candidates)), chosen)
    return connection_atoms if chosen is None else frozenset({known, chosen})


@functools.cache
def _warn_terminal_ambiguity(res_name: str, candidates: tuple, chosen: Optional[str]):
    """Report, once per case, a terminal residue whose far end chemistry cannot pick."""
    if chosen is not None:
        detail = f"it is read as the conventional backbone through {chosen}"
    else:
        detail = "none of them is a conventional backbone, so it cannot be told apart"
    msg = (
        "%s is seen only at a chain terminus and %s could each carry its other "
        "connection; %s. A copy of the residue in a chain would settle it."
    )
    logger.warning(msg, res_name or "this residue", ", ".join(candidates), detail)


def _generic_polymer_profile(path, element=None, chemdb=None) -> PolymerProfile:
    """Build a nonstandard polymer profile for a custom mainchain path."""
    if element is not None and any(element.get(a) == "P" for a in path) and chemdb:
        if element.get(path[-1]) == "P" and element.get(path[0]) != "P":
            path = tuple(reversed(path))
        ref, icoors, ref_ends = _na_profile(chemdb, "dna"), {}, None
        if ref is not None:
            if (donor := _reference_residue(chemdb, ref)) is not None:
                icoors = {i.name: i for i in donor.icoors}
            ref_ends = ref.mainchain_atoms[0], ref.up[1]
        mc5 = (*path[:3], path[-3], path[-2])
        caps = _na_caps(icoors, mc5, path[0], path[-1], ref_ends)
        root = path[1] if len(path) > 1 else None
        kw = dict(
            partners=("OY", "PY"), terminus_template_backbone="dna", icoor_root=root
        )
        return _make_profile(
            "nonstandard_na", "nucleic_acid", path, "SINGLE", caps, **kw
        )
    p0, p1, p2, q2, q1, q0 = *path[:3], *path[-3:]
    caps = (
        CapAtom("CY", "C", (p2, p1, p0), 1.335, 121.0, 180.0, p0),
        CapAtom("OY", "O", (p1, p0, "CY"), 1.231, 123.0, 0.0, "CY", "DOUBLE"),
        CapAtom("CAY", "C", (p1, p0, "CY"), 1.508, 116.0, 180.0, "CY"),
        CapAtom("NM", "N", (q2, q1, q0), 1.335, 116.2, 180.0, q0),
        CapAtom("CM", "C", (q1, q0, "NM"), 1.449, 121.7, 180.0, "NM"),
    )
    kw = dict(partners=("CY", "NM"))
    return _make_profile("nonstandard_aa", "amino_acid", path, "AROMATIC", caps, **kw)


def _backbone_graph(profile, reference):
    """Heavy bonds within the reference backbone, before polymer connections."""
    g = nx.Graph()
    g.add_nodes_from(profile.required_atoms())
    g.add_nodes_from(name for name, _ in profile.backbone_types)
    for a, b, order, *_ in reference.bonds:
        if a in g and b in g:
            g.add_edge(a, b, order=_order_name(order))
    return g


def _terminal_oxygens(adj, el, anchor):
    return (n for n in adj.get(anchor, ()) if el.get(n) == "O" and len(adj[n]) == 1)


def _canonical_backbone_renames(atom_array, profile, chemdb, connection_atoms=None):
    """Resolve declared backbone aliases before donating missing reference atoms."""
    names, renames = {str(n) for n in atom_array.atom_name}, {}
    rname = str(atom_array.res_name[0]) if len(atom_array) else "residue"
    if profile.backbone_type == "alpha_aa":
        if atom_array.bonds is None:
            return renames
        g = _heavy_adjacency(atom_array)
        if (found := _alpha_backbone_atoms(g, connection_atoms)) is None:
            return renames
        c_dbl = sorted(g[1].get(found[2], ()))
        o_at = next((o for o in c_dbl if g[2].get(o) == "O"), None)
        for actual, canon in zip((*found, o_at), _CANONICAL_ALPHA_BACKBONE):
            if actual is None or actual == canon:
                continue
            if canon in names:
                msg = f"{rname}: {canon!r} is a reserved backbone name for noncanonical residues;"
                hint = f" the backbone {canon} here is {actual!r}, so the atom already called {canon!r} has to be renamed in the input"
                raise ValueError(msg + hint)
            renames[actual] = canon
        return renames
    if (ref := _reference_residue(chemdb, profile)) is None:
        return renames
    bb = {n for n, _ in profile.backbone_types}
    for al in ref.atom_aliases:
        if al.name in bb and al.alt_name in names:
            if al.name in names or al.name in renames.values():
                msg = f"{rname}: multiple atoms map to backbone atom {al.name!r}, including {al.alt_name!r}"
                raise ValueError(msg)
            renames[al.alt_name] = al.name
    if profile.polymer_type != "nucleic_acid":
        return renames
    adj, dbl, els = _heavy_adjacency(atom_array)
    path, chain = _na_sugar_mainchain(adj, els)[0], profile.mainchain_atoms
    if path is None or path[1:] != chain[1:] or els.get(path[0]) != "P":
        return renames
    actual, phos = path[0], chain[0]
    if actual != phos:
        if phos in names or phos in renames.values():
            raise ValueError(f"{rname}: multiple atoms map to phosphate {phos}")
        renames[actual] = phos
    nbs = set(_backbone_graph(profile, ref)[phos])
    if len(adj[actual]) <= len(nbs):
        dbls = dbl.get(actual, ())
        ox = (n for n in _terminal_oxygens(adj, els, actual) if n not in renames)
        srcs = sorted((n for n in ox if n not in bb), key=lambda n: (n not in dbls, n))
        tgts = sorted(nbs - set(chain) - names - set(renames.values()))
        if len(srcs) == len(tgts):
            renames.update(zip(srcs, tgts))
    return renames


def _ring_nitrogen_angle_atom(atom_array, connection_atoms=None) -> Optional[str]:
    """Return the ring atom needing a local copy of Cartbonded's CD wildcard."""
    if atom_array.bonds is None:
        return None
    g = _heavy_adjacency(atom_array)
    if (found := _alpha_backbone_atoms(g, connection_atoms)) is None:
        return None
    sub, _ = _ring_sub_on_n(g[0], g[2], *found[:2])
    return None if sub == _CANONICAL_RING_ATOM else sub


def _substituted_wildcard_rows(cartbonded_db, canonical, replacement, present):
    """Copy peptide wildcard rows matching exactly one alias of the local atom."""
    if (wc := cartbonded_db.residue_params.get("wildcard")) is None:
        return {}
    names = (canonical,) if isinstance(canonical, str) else tuple(canonical)

    def rename(p, n_at, may_flip):
        ats = tuple(getattr(p, f"atm{i}") for i in range(1, n_at + 1))
        if may_flip and any(f"+{n}" in ats for n in names):
            ats = tuple(a[1:] if a[0] == "+" else "+" + a for a in reversed(ats))
        if len(matched := [n for n in names if n in ats]) != 1:
            return None
        tgt = matched[0]
        if any(not a.startswith("+") and a != tgt and a not in present for a in ats):
            return None
        if tgt[0] == "+":
            return ats
        return tuple(replacement if a == tgt else a for a in ats)

    return {
        grp: [(ats, p) for p in getattr(wc, attr_n) if (ats := rename(p, n_at, flip))]
        for grp, attr_n, n_at, flip in _WILDCARD_GROUPS
    }


def _noncanonical_junction_substitutions(residue_type, atom_type_index, source=None):
    """Map peptide junction frames onto their bonded, retained chemical atoms."""
    if not (mc := tuple(residue_type.properties.polymer.mainchain_atoms or ())):
        return []
    els = {a.name: atom_type_index[a.atom_type].element for a in residue_type.atoms}
    conns = {c.name: c.atom for c in residue_type.connections}
    bonds, src_ord = residue_type.bonds, {}
    if source is not None:
        src_ord = {
            frozenset((source.atom_name[a], source.atom_name[b])): _BT(o).name
            for a, b, o in source.bonds.as_array()
        }
    nbs = {n: {} for n in els}
    for a, b, order, *_ in bonds:
        nbs[a][b] = nbs[b][a] = src_ord.get(frozenset((a, b)), _order_name(order))
    subs, cap = [], len(mc) == 1
    for port, elem, end, adj_i in (("up", "C", -1, -2), ("down", "N", 0, 1)):
        if (anchor := conns.get(port)) != mc[end] or els.get(anchor) != elem:
            continue
        bonded, m = nbs[anchor], {elem: anchor}
        if elem == "C":
            ox = [a for a, o in bonded.items() if els[a] == "O" and o == "DOUBLE"]
            if len(ox) != 1:
                continue
            m["O"] = ox[0]
        elif any(o != "SINGLE" for o in bonded.values()):
            continue
        cs = sorted(a for a, o in bonded.items() if els[a] == "C" and o == "SINGLE")
        if (ca := next(iter(cs), None) if cap else mc[adj_i]) is not None:
            if ca not in cs:
                continue
            m["CA"] = ca
        hs = ()
        if elem == "N":
            if cap and len(cs) == 2:
                ring = any({a, b} == {anchor, cs[1]} and r for a, b, _, r in bonds)
                m["CD" if ring else "CN"] = cs[1]
            if hs := sorted(a for a in bonded if els[a] == "H"):
                m["H"] = "H" if "H" in hs else hs[0]
        if any(k != v for k, v in m.items()):
            subs.append(m)
        if cap:
            subs.extend({"H": h} for h in hs if h != m.get("H"))
    return subs


def _profile_for_atom_array(
    atom_array, connection_atoms=None, chemdb=None
) -> Optional[PolymerProfile]:
    """The profile describing this residue's backbone, or None."""
    chemdb, ca = chemdb or default_patched_chemical_database(), connection_atoms
    adj, dbl, el = (graph := _heavy_adjacency(atom_array))
    path, kind = _nucleotide_backbone(adj, el, ca)
    if kind is not None:
        return _na_profile_for_structure(adj, el, path, ca, _na_profile(chemdb, kind))
    if _is_carbohydrate(adj, el, ca):
        return None
    if ca and len(ca) == 1:
        known = next(iter(ca))
        if (cands := _chain_end_candidates(atom_array, known, graph)) == []:
            if el.get(known, "").strip().upper() == "C":
                idx = np.flatnonzero(atom_array.atom_name == known)
                ords = atom_array.bonds.get_bonds(int(idx[0]))[1] if len(idx) else ()
                any_b = len(ords) and (ords == _BT.ANY).any()
                if not any_b and not _has_acyl_double_bond(known, dbl, el):
                    return None
            return _cap_polymer_profile(atom_array, known, chemdb, graph=graph)
        ca = _select_connection_atoms(atom_array, graph, ca, known, cands)
    if _alpha_backbone_atoms(graph, ca) is not None:
        return _alpha_profile(chemdb)
    if not ca or len(ca) != 2:
        return None
    s, e = sorted(sorted(ca), key=lambda a: (el.get(a) != "N", _carbonyl(a, dbl, el)))
    p = _gu._shortest_path(adj, s, e) if s in adj and e in adj else None
    return _generic_polymer_profile(p, el, chemdb) if p and len(p) >= 3 else None


def _trim_profile(profile, *, drop_conn=None, drop_atoms=()):
    kw = {}
    if drop_conn is not None:
        conn, atom = getattr(profile, drop_conn)
        blocked, prefix, caps = {atom}, conn + ":", []
        for cap in profile.caps:
            (blocked.add(cap.name) if cap.bond_to in blocked else caps.append(cap))
        kw[drop_conn] = kw[f"{drop_conn}_partner"] = None
        kw["caps"] = tuple(caps)
        kw["mainchain_torsions"] = tuple(
            (n, ats)
            for n, ats in profile.mainchain_torsions
            if not any(a.startswith(prefix) or a in blocked for a in ats)
        )
    if drop_atoms:
        for k in ("mainchain_atoms", "transplant_icoors"):
            kw[k] = tuple(a for a in getattr(profile, k) if a not in drop_atoms)
        for k in ("backbone_types", "backbone_h_types"):
            kw[k] = tuple(t for t in getattr(profile, k) if t[0] not in drop_atoms)
    return attr.evolve(profile, **kw) if kw else profile


def _na_profile_for_structure(adj, els, path, connection_atoms, profile):
    """Drop unavailable ports on deoxy sugars and substituted nucleotide ends."""
    if (p := profile) is None:
        return None
    if p.up is not None:
        no_o = els.get(path[-1]) != "O"
        if no_o or adj[path[-1]] - {path[-2]}:
            p = _trim_profile(p, drop_conn="up", drop_atoms={p.up[1]} if no_o else ())
    if p.down is None:
        return p
    s = path[0]
    if els.get(s) == "O" and adj[s] - {path[1]}:
        drop = {a for a, _ in p.backbone_types if a not in els}
        return _trim_profile(p, drop_conn="down", drop_atoms=drop)
    if els.get(s) == "P" and s not in (connection_atoms or ()):
        if any(els.get(n) == "O" and n != path[1] and len(adj[n]) > 1 for n in adj[s]):
            return _trim_profile(p, drop_conn="down")
    return p


def _na_sugar_mainchain(adj, el):
    """Infer (P)-O5'-C5'-C4'-C3'-(O3') from the ring, preferring intact O3'."""
    rings = [{h, *p} for h, p in _hetero_carbon_rings(adj, el, (5,))]
    for req_o3 in (True, False):
        for ring in rings:
            het = next(a for a in ring if el.get(a) != "C")
            for c3 in ring:
                if c3 == het:
                    continue
                exo_o = sorted(n for n in adj[c3] - ring if el.get(n) == "O")
                if req_o3 != bool(exo_o):
                    continue
                for c4 in sorted(adj[c3] & ring):
                    if c4 == het or het not in adj[c4]:
                        continue
                    for c5 in sorted(n for n in adj[c4] - ring if el.get(n) == "C"):
                        for o5 in sorted(n for n in adj[c5] - ring if el.get(n) == "O"):
                            for o3 in exo_o or [None]:
                                path = [o5, c5, c4, c3] + ([] if o3 is None else [o3])
                                if len(set(path)) == len(path):
                                    ph = [
                                        n for n in sorted(adj[o5]) if el.get(n) == "P"
                                    ]
                                    return tuple(ph[:1] + path), tuple(ring)
    return None, None


def _hetero_carbon_rings(adj, el, sizes, *, oxygen_only: bool = False):
    """Yield ``(hetero, carbon_path)`` for single-heteroatom rings of given sizes."""
    for h in sorted(adj):
        elem = el.get(h)
        if (elem != "O") if oxygen_only else (elem in ("C", "H", None)):
            continue
        if len(nbs := sorted(n for n in adj[h] if el.get(n) == "C")) != 2:
            continue
        masked = {**adj, **{a: adj[a] - {h} for a in adj[h]}}
        path = _gu._shortest_path(masked, *nbs)
        if path and len(path) + 1 in sizes and all(el.get(a) == "C" for a in path):
            yield h, path


def _is_carbohydrate(adj, el, connection_atoms) -> bool:
    ring = next(_hetero_carbon_rings(adj, el, (5, 6), oxygen_only=True), None)
    if ring is None:
        return False
    ring_o, carbons = ring
    r_at, att = {ring_o, *carbons}, frozenset(connection_atoms or ())
    return any(
        c in att or any(el.get(o) == "O" and o not in r_at for o in adj[c])
        for c in adj[ring_o]
        if c in r_at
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
    is_rna = any(el.get(o) == "O" for o in adj[c2] if o not in ring)
    return path, ("rna" if is_rna else "dna")


def _require_residue_bonds(atom_array) -> None:
    if atom_array.bonds is None or (
        atom_array.array_length() > 1 and atom_array.bonds.get_bond_count() == 0
    ):
        m = "residue carries no bond table; read the structure with include_bonds=True so its chemistry can be derived"
        raise ValueError(m)


def _displaced_atoms(atom_array, profile):
    adj, dbl, els = _heavy_adjacency(atom_array)
    displaced, retained = set(), {n for n, _ in profile.backbone_types}
    reg = getattr(atom_array, "_custom_ccd_registry", None)
    tmpl = _lookup_custom_ccd_templates(atom_array.res_name, reg)
    for _, anchor in profile.connections:
        sym, dbls = els.get(anchor), dbl.get(anchor, ())
        if sym == "P":
            if len(adj[anchor]) + len(dbls) < 5:
                continue
        elif sym != "C" or not _has_acyl_double_bond(anchor, dbl, els):
            continue
        ox = (n for n in _terminal_oxygens(adj, els, anchor) if n not in dbls)
        leaving = [n for n in ox if sym == "C" or n not in retained]
        if len(leaving) >= 2 and tmpl is not None:
            if "is_leaving_atom" in tmpl.get_annotation_categories():
                _leaving_atom_mask(tmpl)
            grps = get_leaving_atom_groups(tmpl).get(anchor, ())
            if len(dec := [n for n in leaving if any(n in g for g in grps)]) == 1:
                leaving = dec
        if len(leaving) > 1:
            msg = f"Ambiguous leaving atoms at polymer connection {anchor}: {leaving}"
            raise ValueError(msg)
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
        name = next(
            n
            for i in range(len(names) + 1)
            if (n := f"{cap.name}{i or ''}") not in names
        )
        cap_names[cap.name] = name
        names.add(name)
    width = max(map(len, names))
    del names
    keep = np.array([str(e) not in _H_ELEMS for e in atom_array.element])
    if disp := _displaced_atoms(atom_array, profile):
        keep &= ~np.isin(atom_array.atom_name, list(disp))
    res = atom_array[np.nonzero(keep)[0]]
    n_res = res.array_length()
    out = struc.AtomArray(n_res + len(profile.caps))
    out.coord[:] = np.nan
    for ann in res.get_annotation_categories():
        src = res.get_annotation(ann)
        vals = np.zeros(len(out), dtype=src.dtype)
        vals[:n_res] = src
        if ann in _RESIDUE_IDENTITY:
            vals[n_res:] = atom_array.get_annotation(ann)[0]
        out.set_annotation(ann, vals)
    if out.atom_name.dtype.kind != "U" or out.atom_name.dtype.itemsize < 4 * width:
        out.set_annotation("atom_name", out.atom_name.astype(f"U{width}"))
    if include_coordinates:
        pos = {str(n): c for n, c in zip(res.atom_name, res.coord)}
        out.coord[:n_res] = res.coord
    for i, cap in enumerate(profile.caps, n_res):
        out.atom_name[i], out.element[i] = (name := cap_names[cap.name]), cap.element
        if include_coordinates:
            frame = [pos[cap_names.get(r, r)] for r in cap.refs]
            while len(frame) < 3:
                frame.insert(0, _synthetic_reference(*frame))
            pos[name] = out.coord[i] = _place_atom(
                *frame, cap.d, cap.angle, cap.dihedral
            )
    idx, omap = _atom_index(out), {"SINGLE": _BT.SINGLE, "DOUBLE": _BT.DOUBLE}
    rows = [
        (
            idx[cap_names[c.name]],
            idx[cap_names.get(c.bond_to, c.bond_to)],
            omap[c.bond_order],
        )
        for c in profile.caps
    ]
    cap_bonds = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
    out.bonds = struc.BondList(
        len(out), np.concatenate((res.bonds.as_array(), cap_bonds))
    )
    # Keep the fourth substituent opposite the cap at a tetrahedral junction.
    xyz = out.coord
    for cap_i, ctr, _ in cap_bonds if include_coordinates and rebuilt else ():
        nbs = out.bonds.get_bonds(ctr)[0]
        if len(nbs) == 4 and out.atom_name[ctr] not in rebuilt:
            miss = [i for i in nbs if out.atom_name[i] in rebuilt]
            if len(miss) == 1 and len(out.bonds.get_bonds(leaf := miss[0])[0]) == 1:
                a, b = (i for i in nbs if i not in (cap_i, leaf))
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
    excl = set(ring) | set(mainchain)
    return [
        (a, o)
        for a in ring
        for o in sorted(adj[a])
        if o not in excl
        and element_of(o) not in ("H", None)
        and _reaches_a_ring(adj, o, a)
    ]


def _sugar_backbone(residue, mainchain, element):
    """Return backbone atoms, sugar ring, glycosidic bond and residue atom types."""
    adj = _gu._bond_adjacency(residue.bonds, as_set=True)
    types = _gu._residue_types(residue)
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
    return _gu._component(adj, mainchain[0]), ring, cyc[0], types


def _reaches_a_ring(adj, start, blocked):
    """Whether a ring lies on the far side of the ``blocked``-``start`` bond."""
    comp = _gu._component(adj, start, blocked)
    return sum(len(comp.intersection(adj[a])) for a in comp) // 2 >= len(comp)


def _smallest_ring_through(adj, first, second):
    """The shortest cycle containing the bond ``first``-``second``."""
    if first == second:
        return None
    path = _gu._shortest_path({**adj, first: set(adj[first]) - {second}}, first, second)
    return [second, *path[:-1]] if path else None


def _build_na_profile(chemdb, kind: str) -> Optional[PolymerProfile]:
    residues = [
        r for r in _base_residues(chemdb, kind) if r.properties.polymer.mainchain_atoms
    ]
    if not residues:
        return None
    el, mc, dn, up, btype = _common_mc_conns(chemdb, residues)
    bbs, rings, anchors, types, h_types = [], [], [], {}, {}
    for res in residues:
        if (found := _sugar_backbone(res, mc, el)) is None:
            continue
        bb, ring, bond, at = found
        bbs.append(bb)
        rings.append(tuple(ring))
        if bond is not None:
            anchors.append(bond[0])
        for n in bb:
            if el.get(at.get(n, "")) != "H":
                types.setdefault(n, []).append(at[n])
        _collect_bb_h(h_types, res, bb, at, el)
    if not bbs:
        return None
    shared, ref, tors = set.intersection(*bbs), residues[0], {}
    for res in residues:
        at = _gu._residue_types(res)
        for t in res.torsions:
            if t.name in tors:
                continue
            atoms = tuple(
                f"{a.connection}:{a.bond_sep_from_conn}" if a.atom is None else a.atom
                for a in (t.a, t.b, t.c, t.d)
            )
            if all(
                (":" in a or a in shared) and el.get(at.get(a, "")) != "H"
                for a in atoms
            ):
                tors[t.name] = atoms
    root = next(
        (i.name for i in ref.icoors if i.name == i.parent and i.name in mc), None
    )
    caps = _na_caps({i.name: i for i in ref.icoors}, mc, dn, up)
    sc_roots = (_mode(anchors),) if anchors else tuple(sorted(_mode(rings)))
    kw = dict(
        reference_restype=ref.name,
        down=("down", dn),
        up=("up", up),
        partners=("OY", "PY"),
    )
    kw.update(sidechain_root_atoms=sc_roots, backbone_types=_common_types(types))
    kw.update(
        backbone_h_types=_common_types(h_types), mainchain_torsions=tuple(tors.items())
    )
    kw.update(glycosidic_torsion="chi1", icoor_root=root)
    return _make_profile(
        kind, ref.properties.polymer.polymer_type, mc, btype, caps, **kw
    )


def _na_caps(icoors, mainchain, down_atom, up_atom, reference=None):
    """Build 5' and 3' cap stubs for a nucleotide backbone."""
    phos, o5, c5, c4, c3 = mainchain[:5]
    ref_p, ref_up = reference or (phos, up_atom)
    pframe = (c3, up_atom, "PY")
    return (
        _stub("OY", "O", (c5, o5, down_atom), icoors["down"], -64.0),
        _stub("CY", "C", (o5, phos, "OY"), icoors[ref_up]),
        _stub("PY", "P", (c4, c3, up_atom), icoors["up"]),
        _stub("OY1", "O", pframe, icoors["OP1"], -130.0, "DOUBLE"),
        _stub("OY2", "O", pframe, icoors["OP2"], 114.0),
        _stub("OY3", "O", pframe, icoors[ref_p], 0.0),
    )


def _glycosidic_torsion_atoms(profile, adjacency, element):
    """Return the four glycosidic torsion atom names, or None."""
    mc, adj, el = profile.mainchain_atoms, adjacency, element
    if (
        len(mc) < 5
        or (ring := _smallest_ring_through(adj, mc[3], mc[4])) is None
        or len(ring) != 5
    ):
        return None
    het = [a for a in ring if el.get(a) not in ("C", None)]
    if len(het) != 1:
        return None
    att = _base_attachments(adj, ring, mc, el.get)
    if len(att) != 1:
        return None
    anchor, base = att[0]
    out = [n for n in sorted(adj[base]) if n != anchor and el.get(n) not in ("H", None)]
    if not out:
        return None

    def _rank(n):
        deg = sum(o != base and _reaches_a_ring(adj, o, n) for o in adj[n])
        return deg, [-ord(c) for c in n]

    return (het[0], anchor, base, max(out, key=_rank))


def _complete_backbone_from_reference(atom_array, profile, param_db):
    """Donate missing terminal backbone atoms from the profile's canonical reference."""
    wanted = {n for n, _ in profile.backbone_types} - set(_atom_index(atom_array))
    if not wanted or (donor := _reference_residue(param_db.chemical, profile)) is None:
        return atom_array
    g, subs = _backbone_graph(profile, donor), {}
    if (optional := wanted - profile.required_atoms()) and atom_array.bonds is not None:
        obs, dbl, _ = _heavy_adjacency(atom_array)
        for leaf in sorted(optional, reverse=True):
            if g.degree[leaf] != 1:
                continue
            (parent,) = g[leaf]
            order, pdbl = g[parent][leaf]["order"], dbl.get(parent, ())
            for n in sorted(obs.get(parent, set()) - g.nodes - subs.keys()):
                if order == "AROMATIC" or (n in pdbl) == (order == "DOUBLE"):
                    subs[n] = leaf
                    break
    if not (wanted := wanted - set(subs.values())):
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
    els, types = _gu._atom_type_elements(param_db.chemical), _gu._residue_types(donor)
    for i, n in enumerate(sorted(wanted)):
        added.coord[i] = placed[n]
        added.atom_name[i], added.element[i] = n, els.get(types.get(n), n[0])
    for f in _RESIDUE_IDENTITY.intersection(atom_array.get_annotation_categories()):
        src = atom_array.get_annotation(f)
        added.set_annotation(f, np.full(len(added), src[0], dtype=src.dtype))
    combined = concatenate_atom_array_plus(
        [atom_array, added], on_annotation_mismatch_policy="drop"
    )
    idx = _atom_index(combined)
    known = (
        (names[i], names[j], _BT(o).name)
        for i, j, o in combined.bonds.as_array()
        if g.has_edge(names[i], names[j])
    )
    orders = _chemical_bond_orders(donor, param_db.chemical, known_orders=known)
    for (a, b), order in orders.items():
        if a in idx and b in idx and (a in wanted or b in wanted):
            combined.bonds.add_bond(idx[a], idx[b], _BT[order])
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
    for a, b, *_ in residue_type.bonds:
        if a in idx and b in idx:
            mol.AddBond(idx[a], idx[b], Chem.BondType.SINGLE)
    return mol.GetMol()


def _na_base_reference(residue_type, profile, chemdb, minimum=0.5):
    """Find the canonical base torsion tables closest to ``residue_type``."""
    from tmol_core.scoring.na_torsion import BASE_FOR_NAME3, UNKNOWN_BASE_REFERENCE

    kind, el_of = profile.backbone_type, _gu._atom_type_elements(chemdb)
    fallback = UNKNOWN_BASE_REFERENCE[kind]
    if (query := _base_skeleton(residue_type, profile.mainchain_atoms, el_of)) is None:
        return fallback

    def _build_refs():
        rs = (
            r
            for r in _base_residues(chemdb, kind)
            if r.io_equiv_class in BASE_FOR_NAME3
        )
        base_r = sorted(rs, key=lambda r: r.io_equiv_class)
        return tuple(
            (r.io_equiv_class, sk, sk.GetNumAtoms())
            for r in base_r
            if (sk := _base_skeleton(r, r.properties.polymer.mainchain_atoms, el_of))
        )

    refs = _POLYMER_PROFILE_CACHE.get_or_create(chemdb, ("na_bases", kind), _build_refs)
    best, score, q_n = fallback, minimum, query.GetNumAtoms()
    mcs_kw = dict(
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareAny,
        ringMatchesRingOnly=True,
    )
    for name, skel, s_n in refs:
        sh = rdFMCS.FindMCS([query, skel], **mcs_kw).numAtoms
        if sh and (sim := sh / (q_n + s_n - sh)) > score:
            best, score = name, sim
    return best
