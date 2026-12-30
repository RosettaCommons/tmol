"""Read supplied structure information before tmol validates parameter requirements."""

import io
from string import ascii_uppercase
from uuid import uuid4
import warnings

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from biotite.rust.structure.io.pdb import PDBFile as RawPDBFile, decode_hybrid36
import numpy as np
from rdkit import Chem

from atomworks.constants import (
    BOND_DISTANCE_THRESHOLD_CHNO,
    BOND_DISTANCE_THRESHOLD_CHNOPS,
    BOND_DISTANCE_THRESHOLD_OTHER,
    METAL_ELEMENTS,
)
from atomworks.io import load_pdb
from atomworks.io.config import ParseConfig
from atomworks.io.parser import parse, parse_atom_array, prepare_atom_array
from atomworks.io.tools.rdkit import BIOTITE_BOND_TYPE_TO_RDKIT, atom_array_to_rdkit
from atomworks.io.transforms.categories import category_to_dict
from atomworks.io.utils.bonds import get_struct_conn_bonds
from atomworks.io.utils.ccd import (
    build_ccd_entries_from_cif_block,
    custom_ccd_residues,
    get_polymerization_atoms,
)
from atomworks.io.utils.io_utils import get_structure, infer_pdb_file_type, read_any
from atomworks.io.utils.link_chemistry import infer_link_order

from tmol_core.io.alternates import (
    _one_residue_per_site,
    _pdb_lines_with_one_alternate,
)
from tmol_core.io.atom_array import INFERRED_POLYMER_BOND

_AUTHOR_FIELDS = {
    "atom_name": "auth_atom_id",
    "res_name": "auth_comp_id",
    "chain_id": "auth_asym_id",
    "res_id": "auth_seq_id",
    "ins_code": "pdbx_PDB_ins_code",
}
_FIELDS = [
    *_AUTHOR_FIELDS.values(),
    "entity_id",
    "pdbx_formal_charge",
    "partial_charge",
]
_RETAINED_ANNOTATIONS = frozenset(
    (
        INFERRED_POLYMER_BOND,
        *"chain_id res_id ins_code res_name hetero atom_name element charge entity_id "
        "pdbx_formal_charge partial_charge is_polymer chain_type chem_comp_type "
        "auth_asym_id occupancy b_factor chain_iid transformation_id".split(),
    )
)
_LINK_COLS = ((9, 10), (10, 14), (14, 15), (5, 8), (0, 4))
_CHNO, _CHNOPS = frozenset("CHNO"), frozenset("CHNOPS")


def _res_bounds(a):
    s = struc.get_residue_starts(a, add_exclusive_stop=True)
    return s, np.repeat(np.arange(len(s) - 1, dtype=np.int32), np.diff(s))


def _residue_positions(array):
    return _res_bounds(array)[1]


def _bond_pair(i, j):
    return frozenset((int(i), int(j)))


def _polymer_port_direction(res_a, atom_a, res_b, atom_b, ports):
    near, far = ports[res_a], ports[res_b]
    p = (atom_a, atom_b)
    return -1 if p == (near[1], far[0]) else (1 if p == (near[0], far[1]) else 0)


def _conect_pairs(lines, atom_ids, *, default=None):
    serial = {int(v): i for i, v in enumerate(atom_ids)}
    pairs = set()
    for ln in lines:
        if not ln.startswith("CONECT"):
            continue
        ats = [
            serial.get(decode_hybrid36(ln[k : k + 5]), default)
            for k in range(6, 31, 5)
            if ln[k : k + 5].strip()
        ]
        if ats and ats[0] is not None:
            pairs.update(frozenset((ats[0], j)) for j in ats[1:] if j is not None)
    return pairs


def _extract_link_partners(lines):
    out = []
    for ln in lines:
        if ln.startswith("LINK  "):
            p = ln.ljust(80)
            if {p[59:65].strip(), p[66:72].strip()} <= {"", "1555"}:
                out.append(
                    tuple(
                        tuple(p[k + a : k + b].strip() for a, b in _LINK_COLS)
                        for k in (12, 42)
                    )
                )
    return out


def _atom_identity_index(array, *, chain_attr="chain_id", indices=None):
    cols = (
        getattr(array, k).tolist()
        for k in (chain_attr, "res_id", "ins_code", "res_name", "atom_name")
    )
    idx = {}
    for pos, key in enumerate(zip(*cols, strict=True)):
        if (val := pos if indices is None else indices[pos]) is not None:
            idx.setdefault(tuple(str(k).strip() for k in key), val)
    return idx


def _pdb_declared_pairs(array, path, model, *, raw_file=None):
    """CONECT/LINK endpoints present in the selected conformer, without inference."""
    file = read_any(path) if raw_file is None else raw_file
    partners = _extract_link_partners(file.lines)
    aids = array.atom_id.tolist()
    pairs = _conect_pairs(file.lines, aids)
    if partners:
        serial = {int(v): i for i, v in enumerate(aids)}
        del aids
        au = RawPDBFile.get_structure(
            file, model=model, altloc="all", extra_fields=["atom_id"]
        )
        indices = [serial.get(aid) for aid in au.atom_id.tolist()]
        del serial
        idx = _atom_identity_index(au, indices=indices)
        for p0, p1 in partners:
            i, j = idx.get(p0), idx.get(p1)
            if i is not None and j is not None:
                pairs.add(frozenset((i, j)))
    return pairs


def _with_declared_pdb_bonds(array, declared):
    """Type declared links and restore polymer links across residue-number gaps."""
    if not declared:
        return array.bonds
    bonds = array.bonds if array.bonds is not None else struc.BondList(len(array))
    res = _residue_positions(array)

    def add(i, j):
        bonds.add_bond(
            i, j, infer_link_order(array, i, j, allow_missing_templates=True)
        )

    with custom_ccd_residues(getattr(array, "_custom_ccd_registry", {})):
        for i, j, kind in bonds.as_array():
            if (
                kind == struc.BondType.ANY
                and res[i] != res[j]
                and _bond_pair(i, j) in declared
            ):
                add(int(i), int(j))
    seen = {frozenset(p) for p in bonds.as_array()[:, :2]}
    for i, j in (sorted(p) for p in declared - seen):
        pa, pb = (get_polymerization_atoms(str(array.res_name[k])) for k in (i, j))
        if (array.atom_name[i], array.atom_name[j]) in ((pa[0], pb[1]), (pa[1], pb[0])):
            add(i, j)
    return bonds


def _mark_inferred_polymer_bonds(array, declared_pairs):
    if array.bonds is None:
        return
    res, b = _residue_positions(array), array.bonds.as_array()
    cross = (
        b[(res[b[:, 0]] != res[b[:, 1]]) & (b[:, 2] != struc.BondType.COORDINATION)]
        if len(b)
        else b
    )
    tags = np.full(len(array), "", dtype=object)
    if len(cross):
        deg = np.bincount(cross[:, :2].ravel(), minlength=len(array))
        rn, an = array.res_name.tolist(), array.atom_name.tolist()
        cid, rp = array.chain_id.tolist(), res.tolist()
        ports, ns = {n: get_polymerization_atoms(n) for n in set(rn)}, uuid4().hex
        for i, j, _ in cross.tolist():
            if (
                abs(rp[i] - rp[j]) == 1
                and cid[i] == cid[j]
                and deg[i] == deg[j] == 1
                and (not declared_pairs or frozenset((i, j)) not in declared_pairs)
                and _polymer_port_direction(rn[i], an[i], rn[j], an[j], ports)
            ):
                tags[i] = tags[j] = f"{ns}:{i}:{j}"
    array.set_annotation(INFERRED_POLYMER_BOND, tags)


def _polymer_from_backbone_bonds(array, *, declared_pairs=None):
    starts, res = _res_bounds(array)
    poly = ~array.hetero[starts[:-1]]
    anchors, links = np.flatnonzero(poly), []
    if array.bonds is not None and not poly.all():
        b = array.bonds.as_array()[:, :2]
        r0, r1 = res[b[:, 0]], res[b[:, 1]]
        cross = b[(r0 != r1) & ~(poly[r0] & poly[r1])]
        del b, r0, r1
        if len(cross):
            aa, rn, an = array.auth_asym_id, array.res_name, array.atom_name
            ports = {}
            for i, j in cross:
                if aa[i] != aa[j]:
                    continue
                r0_, r1_ = str(rn[i]), str(rn[j])
                for name in (r0_, r1_):
                    if name not in ports:
                        ports[name] = get_polymerization_atoms(name)
                if not (
                    d := _polymer_port_direction(
                        r0_, str(an[i]), r1_, str(an[j]), ports
                    )
                ):
                    continue
                ii, jj = int(i), int(j)
                if (
                    declared_pairs is not None
                    and _bond_pair(ii, jj) not in declared_pairs
                ):
                    array.bonds.remove_bond(ii, jj)
                    continue
                lo, hi = int(res[ii]), int(res[jj])
                poly[lo] = poly[hi] = True
                if declared_pairs is not None:
                    links.append((hi, lo) if d < 0 else (lo, hi))
    array.set_annotation("is_polymer", poly[res])
    return (
        _rejoin_declared_polymer_residues(array, starts, anchors, links)
        if declared_pairs is not None and links
        else array
    )


def _rejoin_declared_polymer_residues(array, starts, anchors, backbone_links):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_res, edges = len(starts) - 1, np.asarray(backbone_links)
    comp = connected_components(
        coo_matrix((np.ones(len(edges)), edges.T), (n_res, n_res)), False
    )[1]
    owners = {}
    for lbl in np.unique(comp[edges.ravel()]):
        ch = np.unique(array.chain_id[starts[anchors[comp[anchors] == lbl]]])
        if len(ch) == 1:
            owners[lbl] = ch[0]
    del edges
    movable = np.isin(comp, list(owners))
    movable[anchors] = False
    if not movable.any():
        return array
    prev, nxt = {}, {}
    for lo, hi in backbone_links:
        if nxt.get(lo, hi) != hi or prev.get(hi, lo) != lo:
            raise ValueError("Multiple partners for a declared polymer attachment")
        nxt[lo], prev[hi] = hi, lo
    placed, order = set(), []

    def walk(r, nbrs):
        path = []
        while (r := nbrs.get(r)) is not None and movable[r] and r not in placed:
            placed.add(r)
            path.append(r)
            array.chain_id[starts[r] : starts[r + 1]] = owners[comp[r]]
        return path

    for r in np.flatnonzero(~movable):
        order.extend((*reversed(walk(r, prev)), r, *walk(r, nxt)))
    assert len(order) == n_res
    del prev, nxt
    return array[np.concatenate([np.arange(starts[r], starts[r + 1]) for r in order])]


def _declared_cif_pairs(array, block, bond_types=("covale", "disulf", "metalc")):
    sc, alts = category_to_dict(block, "struct_conn"), set()
    if "label_alt_id" in array.get_annotation_categories():
        m = ~np.isin(array.label_alt_id, (".", "?", " ", ""))
        alts = set(
            zip(
                array.chain_id[m],
                array.res_id.astype(str)[m],
                array.res_name[m],
                array.atom_name[m],
                strict=True,
            )
        )
    for p in (1, 2):
        if (col := f"pdbx_ptnr{p}_label_alt_id") not in sc:
            continue
        rids = sc[f"ptnr{p}_label_seq_id"]
        rids = np.where(rids == ".", sc.get(f"ptnr{p}_auth_seq_id", rids), rids)
        cols = (
            sc[f"ptnr{p}_label_asym_id"],
            rids,
            sc[f"ptnr{p}_label_comp_id"],
            sc[f"ptnr{p}_label_atom_id"],
        )
        in_alt = np.array([a in alts for a in zip(*cols, strict=True)], bool)
        sc[col] = np.where(in_alt, sc[col], ".")
    if sc:
        sc["pdbx_value_order"] = np.full(len(sc["conn_type_id"]), "sing")
    b = get_struct_conn_bonds(
        array, sc, add_bond_types=bond_types, distance_policy="keep"
    )
    return b.as_array()[:, :2]


def _one_disulfide_per_sulfur(array):
    bonds = array.bonds.as_array()
    sulfur = (array.element == "S") | (array.element == "s") if len(bonds) else None
    if sulfur is None or not sulfur.any():
        return array.bonds
    i, j = bonds[:, 0], bonds[:, 1]
    if not len(ss := np.flatnonzero(sulfur[i] & sulfur[j])):
        return array.bonds
    s = struc.get_residue_starts(array)
    rows = ss[np.searchsorted(s, i[ss], "right") != np.searchsorted(s, j[ss], "right")]
    if len(rows) <= 1 or len(np.unique(bonds[rows, :2])) == 2 * len(rows):
        return array.bonds
    a, b = i[rows], j[rows]
    dist = np.linalg.norm(array.coord[a] - array.coord[b], axis=-1)
    bonded, dropped = set(), []
    for k in np.argsort(np.nan_to_num(np.abs(dist - 2.04), nan=np.inf), kind="stable"):
        pair = {int(a[k]), int(b[k])}
        if pair & bonded:
            dropped.append(k)
        else:
            bonded |= pair
    ch, rid = array.chain_id, array.res_id
    msg = ", ".join(
        f"{ch[a[k]]}:{rid[a[k]]}-{ch[b[k]]}:{rid[b[k]]} ({dist[k]:.2f} A)"
        for k in dropped
    )
    warnings.warn(
        f"Dropping disulfides that share a sulfur with one nearer 2.04 A: {msg}",
        stacklevel=2,
    )
    return struc.BondList(len(array), np.delete(bonds, rows[dropped], axis=0))


def _renumbered_decreasing_chains(array):
    rid, ic = array.res_id.copy(), array.ins_code.copy()
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    if len(starts) <= 1:
        return rid, ic, []
    rchains, rids = array.chain_id[starts[:-1]].tolist(), rid[starts[:-1]].tolist()
    last_id, dec = {}, {}
    for ch, r in zip(rchains, rids):
        if (prev := last_id.get(ch)) is not None and r < prev and ch not in dec:
            dec[ch] = 0
        last_id[ch] = r
    if not dec:
        return rid, ic, []
    sl = starts.tolist()
    for ch, b, e in zip(rchains, sl[:-1], sl[1:]):
        if ch in dec:
            dec[ch] += 1
            rid[b:e], ic[b:e] = dec[ch], ""
    return rid, ic, [str(c) for c in dec]


def _link_bonds(array, lines):
    partners = _extract_link_partners(lines)
    if not partners:
        return struc.BondList(len(array))
    idx = _atom_identity_index(array, chain_attr="auth_asym_id")
    elems, lb = [e.upper() for e in array.element.tolist()], []
    for p0, p1 in partners:
        if (i := idx.get(p0)) is None or (j := idx.get(p1)) is None:
            continue
        pair = {elems[i], elems[j]}
        lim = (
            BOND_DISTANCE_THRESHOLD_CHNO
            if pair <= _CHNO
            else (
                BOND_DISTANCE_THRESHOLD_CHNOPS
                if pair <= _CHNOPS
                else BOND_DISTANCE_THRESHOLD_OTHER
            )
        )
        if np.linalg.norm(array.coord[i] - array.coord[j]) <= lim:
            bt = (
                struc.BondType.COORDINATION
                if pair & METAL_ELEMENTS
                else struc.BondType.ANY
            )
            lb.append((i, j, bt))
    return struc.BondList(len(array), np.array(lb, dtype=np.int64).reshape(-1, 3))


def _stated_hetero_bonds(array, lines):
    res = _residue_positions(array)
    shared = array.hetero & np.isin(array.res_name, array.res_name[~array.hetero])
    bonds = array.bonds.as_array()
    inside = shared[bonds[:, 0]] & (res[bonds[:, 0]] == res[bonds[:, 1]])
    stated = _conect_pairs(lines, array.atom_id.tolist(), default=-1)
    if not inside.any():
        return array.bonds, stated
    kept = np.flatnonzero(inside)[
        [_bond_pair(i, j) in stated for i, j in bonds[inside, :2]]
    ]
    bonds[kept, 2] = struc.BondType.ANY
    inside[kept] = False
    return struc.BondList(len(array), bonds[~inside]), stated


def _extends_polymer(array, starts, anchor, residue, step):
    b, e = starts[anchor], starts[anchor + 1]
    port = get_polymerization_atoms(str(array.res_name[b]))[step < 0]
    at = array.coord[b:e][array.atom_name[b:e] == port]
    ats = array.coord[starts[residue] : starts[residue + 1]]
    return bool(
        (
            np.linalg.norm(ats[:, None] - at, axis=-1) <= BOND_DISTANCE_THRESHOLD_CHNO
        ).any()
    )


def _mark_stated_polymer_ports(array, declared_pairs):
    from tmol_core.chemical.default import (
        default_canonical_ordering,
        default_patched_chemical_database,
    )
    from tmol_core.io.input_termini import EXPLICIT_TERMINI, _with_stated_termini

    res = _residue_positions(array)
    b = array.bonds.as_array()
    inf = res[b[:, 0]] != res[b[:, 1]]
    del res
    if declared_pairs and inf.any():
        inf[np.flatnonzero(inf)] &= [
            _bond_pair(i, j) not in declared_pairs for i, j in b[inf, :2]
        ]
    co = default_canonical_ordering()
    cb = struc.BondList(len(array), b[~inf]) if inf.any() else array.bonds
    del b, inf
    marked = _with_stated_termini(
        array, default_patched_chemical_database(), co, bonds=cb
    )
    if EXPLICIT_TERMINI not in marked.get_annotation_categories():
        return array
    flags = marked.get_annotation(EXPLICIT_TERMINI)
    if not flags.any():
        return array
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    closed = set()
    for lo, hi in zip(starts[:-1], starts[1:]):
        if not flags[lo]:
            continue
        name = str(array.res_name[lo])
        req = co.restypes_required_mainchain_atoms.get(name)
        ok = np.isfinite(array.coord[lo:hi]).all(-1)
        if not req or not set(req) <= set(array.atom_name[lo:hi][ok]):
            continue
        up, dn = get_polymerization_atoms(name)
        for side, port in ((1, dn), (2, up)):
            if flags[lo] & side:
                closed.update(lo + np.flatnonzero(array.atom_name[lo:hi] == port))
    if closed:
        mask = np.isin(np.arange(len(array)), list(closed))
        array.set_annotation("_tmol_closed_polymer_port", mask)
    return array


def _read_pdb(path, model, *, raw_file=None):
    from tmol_core.ligand._mol2_names import _disambiguated_atom_names

    raw_file = read_any(path) if raw_file is None else raw_file
    lines = _pdb_lines_with_one_alternate(raw_file.lines, model)
    text = "\n".join(lines) + "\n"
    array, _ = load_pdb(io.StringIO(text), model=model)
    array = array[0] if array.coord.ndim == 3 else array
    au = RawPDBFile.get_structure(
        read_any(io.StringIO(text)),
        model=model,
        altloc="first",
        extra_fields=["atom_id"],
    )
    ch_of = dict(zip(au.atom_id.tolist(), au.chain_id.tolist()))
    array.set_annotation(
        "auth_asym_id", np.array([ch_of[i] for i in array.atom_id.tolist()])
    )
    array.bonds, declared = _stated_hetero_bonds(array, lines)
    links = _link_bonds(array, lines)
    array.bonds = array.bonds.merge(links)
    declared.update(_bond_pair(i, j) for i, j, _ in links.as_array())
    array = _polymer_from_backbone_bonds(
        _mark_stated_polymer_ports(array, declared), declared_pairs=declared
    )
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    author, non_het = array.auth_asym_id[starts[:-1]], ~array.hetero[starts[:-1]]
    for chain in np.unique(author[non_het]):
        recs = np.flatnonzero((author == chain) & non_het)
        joined = list(range(recs[0] + 1, recs[-1]))
        for anchor, step in ((recs[0], -1), (recs[-1], 1)):
            while (
                0 <= (nxt := anchor + step) < len(author)
                and author[nxt] == chain
                and _extends_polymer(array, starts, anchor, nxt, step)
            ):
                anchor = nxt
                joined.append(anchor)
        for r in joined:
            if author[r] == chain:
                array.chain_id[starts[r] : starts[r + 1]] = chain
    order = np.arange(len(array))
    for chain in np.unique(array.chain_id[array.hetero]):
        in_c = np.flatnonzero(array.chain_id == chain)
        if array.hetero[in_c].all():
            order[in_c] = in_c[np.argsort(array.res_id[in_c], kind="stable")]
    anames = array.atom_name.tolist()
    for b, e in zip(starts[:-1].tolist(), starts[1:].tolist()):
        if len(set(anames[b:e])) < e - b:
            array.atom_name[b:e] = _disambiguated_atom_names(anames[b:e])
    if (blank := array.auth_asym_id == "").any():
        ch = next(c for c in ascii_uppercase if c not in array.auth_asym_id)
        array.chain_id[blank] = array.auth_asym_id[blank] = ch
    return array[order]


def _heavy(array):
    return ~np.isin(np.char.upper(array.element.astype(str)), ("H", "D"))


def _atoms(array):
    return set(zip(array.atom_name.tolist(), np.char.upper(array.element.astype(str))))


def _bond_table(array, rows=slice(None)):
    n = array.atom_name.astype(str)
    return {frozenset((n[i], n[j])): int(t) for i, j, t in array.bonds.as_array()[rows]}


def _own_template(residue, entry):
    from tmol_core.io.assemble import _component_template

    tmpl = _component_template(residue)
    heavy, pairs, tb = _heavy(tmpl), _bond_table(entry), tmpl.bonds.as_array()
    to_h = ~(heavy[tb[:, 0]] & heavy[tb[:, 1]])
    fits = _atoms(tmpl[heavy]) <= _atoms(entry) and _compatible_bonds(
        _bond_table(tmpl, ~to_h), entry
    )
    ctype = str(entry.chem_comp_type[0]) if fits else "NON-POLYMER"
    tmpl.set_annotation("chem_comp_type", np.full(len(tmpl), ctype))
    if fits:
        idx = {n: i for i, n in enumerate(tmpl.atom_name.tolist())}
        stated = set(tb[to_h, :2].ravel().tolist()) - set(np.flatnonzero(heavy))
        known = [
            (idx[x], idx[y], t)
            for p, t in pairs.items()
            for x, y in (tuple(p),)
            if x in idx and y in idx and not {idx[x], idx[y]} & stated
        ]
        tb[to_h, 2] = struc.BondType.SINGLE
        rows = np.concatenate([tb[to_h], np.reshape(known, (-1, 3))])
        tmpl.bonds = struc.BondList(len(tmpl), rows.astype(np.uint32))
        chg = dict(zip(entry.atom_name.tolist(), entry.charge.tolist()))
        tmpl.charge[heavy] = [chg[n] for n in tmpl.atom_name[heavy]]
    return tmpl, fits


def _compatible_bonds(stated, entry):
    known = _bond_table(entry)
    if not stated.keys() <= known.keys():
        return False
    explicit = {p: k for p, k in stated.items() if k != struc.BondType.ANY}
    if all(k == known[p] for p, k in explicit.items()):
        return True
    try:
        ref = atom_array_to_rdkit(
            entry,
            sanitize=False,
            attempt_fixing_corrupted_molecules=False,
            annotations_to_keep=[],
        )
        Chem.SanitizeMol(ref)
        mol = Chem.Mol(ref)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        idx = {n: i for i, n in enumerate(entry.atom_name)}
        for (a, b), kind in explicit.items():
            mol.GetBondBetweenAtoms(idx[a], idx[b]).SetBondType(
                BIOTITE_BOND_TYPE_TO_RDKIT[kind][0]
            )
        Chem.SanitizeMol(mol)
        return all(
            b.GetBondType() == ref.GetBondWithIdx(b.GetIdx()).GetBondType()
            for b in mol.GetBonds()
        )
    except (ValueError, RuntimeError):
        return False


def _own_components(array, names=None):
    from tmol_core.io.cif import _component_dictionary_template

    bounds, res = _res_bounds(array)
    chosen = array.hetero if names is None else np.isin(array.res_name, list(names))
    b = array.bonds.as_array()
    within = res[b[:, 0]] == res[b[:, 1]]
    if names is not None:
        h = _heavy(array)
        within &= h[b[:, 0]] & h[b[:, 1]]
        del h
    templates = {}
    for name in np.unique(array.res_name[chosen]).tolist():
        entry = _component_dictionary_template(name)
        mine = chosen & (array.res_name == name)
        if entry is None or (
            _atoms(array[mine & _heavy(array)]) <= _atoms(entry)
            and _compatible_bonds(_bond_table(array, within & mine[b[:, 0]]), entry)
        ):
            continue
        r = max(np.unique(res[mine]), key=lambda r: bounds[r + 1] - bounds[r])
        tmpl, fits = _own_template(array[bounds[r] : bounds[r + 1]], entry)
        if names is None and name in array.res_name[~array.hetero]:
            if fits:
                continue
            from tmol_core.ligand._preparation import _unused_ligand_name

            name = _unused_ligand_name(set(array.res_name.tolist()))
            array.res_name[mine], tmpl.res_name[:] = name, name
        templates[name] = tmpl
    return array, templates


def _own_cif_components(block, model):
    if block is None or "chem_comp_bond" not in block:
        return {}
    bonded = set(block["chem_comp_bond"]["comp_id"].as_array(str))
    if "chem_comp_atom" in block:
        bonded -= set(block["chem_comp_atom"]["comp_id"].as_array(str))
    if not bonded:
        return {}
    atoms = pdbx.get_structure(
        block, model=model, altloc="first", include_bonds=True, extra_fields=["charge"]
    )
    return _own_components(atoms, bonded)[1]


def _parse_repairing_author_numbering(path, config, model, assembly_id):
    is_pdb = infer_pdb_file_type(path) == "pdb"
    raw_file = read_any(path) if is_pdb else None
    pdb_arr, tmpls = (
        _own_components(_read_pdb(path, model, raw_file=raw_file))
        if is_pdb
        else (None, {})
    )
    try:
        if is_pdb:
            with custom_ccd_residues(tmpls):
                return parse_atom_array(pdb_arr, config=config), tmpls, raw_file
        res = parse(path, config=config)
        if tmpls := _own_cif_components(res["cif_block"], model):
            with custom_ccd_residues(tmpls):
                res = parse(path, config=config)
        return res, tmpls, None
    except ValueError as err:
        if assembly_id is not None or "non-decreasing order" not in str(err):
            raise
        block = None
        if is_pdb:
            arr = pdb_arr
        else:
            f = read_any(path)
            block = getattr(f, "block", None)
            arr = get_structure(f, model=model, extra_fields=_FIELDS)
            tmpls = {
                **build_ccd_entries_from_cif_block(block, on_mismatch="ignore"),
                **_own_cif_components(block, model),
            }
        rid, ic, repaired = _renumbered_decreasing_chains(arr)
        if not repaired:
            raise
        warnings.warn(
            f"Renumbering chain(s) {', '.join(repaired)}: author numbering that "
            "decreases within a chain is not an ordering that can be relied on "
            "downstream.",
            stacklevel=2,
        )
        fixed = arr.copy()
        fixed.res_id, fixed.ins_code = rid, ic
        with custom_ccd_residues(tmpls):
            atoms = prepare_atom_array(fixed, config=config, cif_block=block)
        return {"asym_unit": atoms, "cif_block": block}, tmpls, raw_file


def _read_structure(path, *, model=1, assembly_id=None):
    """Read PDB/CIF atoms and available bonds, supplemented from the CCD."""
    if model is None or model < 1:
        raise ValueError("The structure reader requires a positive model number")
    config = ParseConfig(
        model=model,
        add_missing_atoms=False,
        extra_fields=_FIELDS,
        remove_ccds=[],
        remove_waters=False,
        fix_arginines=False,
        fix_ligands_at_symmetry_centers=False,
        add_bond_types_from_struct_conn=["covale", "disulf"],
        hydrogen_policy="keep",
        ccd_mirror_path=None,
        cif_ccd_on_mismatch="ignore",
        add_id_and_entity_annotations=False,
        keep_cif_block=True,
        return_atom_array_plus=True,
        build_assembly=None if assembly_id is None else [assembly_id],
        long_bond_policy="keep",
        struct_conn_distance_policy="keep",
    )
    res, tmpls, raw_file = _parse_repairing_author_numbering(
        path, config, model, assembly_id
    )
    arr = res["asym_unit"] if assembly_id is None else res["assemblies"][assembly_id]
    if "_tmol_closed_polymer_port" in arr.get_annotation_categories():
        b, r = arr.bonds.as_array(), _res_bounds(arr)[1]
        rm = (r[b[:, 0]] != r[b[:, 1]]) & arr._tmol_closed_polymer_port[b[:, :2]].any(1)
        arr.bonds = struc.BondList(arr.array_length(), b[~rm])
        del b, r, rm
        arr.del_annotation("_tmol_closed_polymer_port")
    arr._custom_ccd_registry = {**getattr(arr, "_custom_ccd_registry", {}), **tmpls}
    if arr.coord.ndim == 3:
        arr = arr[0]
    block = res.get("cif_block")
    if block is None and arr.bonds is not None:
        from tmol_core.io.cif import _component_dictionary_template

        obs: dict[str, set[str]] = {}
        for rn, an, el in zip(
            arr.res_name.tolist(), arr.atom_name.tolist(), arr.element.tolist()
        ):
            if el not in ("H", "D"):
                obs.setdefault(rn, set()).add(an)
        unknown = [
            n
            for n, ns in obs.items()
            if (t := _component_dictionary_template(n)) is None
            or not ns <= set(t.atom_name.tolist())
        ]
        if unknown:
            r, b = _res_bounds(arr)[1], arr.bonds.as_array()
            m = np.isin(arr.res_name, unknown)[b[:, 0]] & (r[b[:, 0]] == r[b[:, 1]])
            b[m, 2] = struc.BondType.ANY
            arr.bonds = struc.BondList(len(arr), b)
            del r, b, m
    if arr.bonds is not None:
        arr.bonds = _one_disulfide_per_sulfur(arr)
    if block is None:
        declared = _pdb_declared_pairs(arr, path, model, raw_file=raw_file)
        arr.bonds = _with_declared_pdb_bonds(arr, declared)
        arr = _polymer_from_backbone_bonds(arr)
    elif assembly_id is None and "struct_conn" in block:
        pairs = _declared_cif_pairs(arr, block, ("metalc",))
        cb = np.column_stack((pairs, np.full(len(pairs), struc.BondType.COORDINATION)))
        base = arr.bonds if arr.bonds is not None else struc.BondList(len(arr))
        arr.bonds = base.merge(struc.BondList(len(arr), cb))
    if assembly_id is None:
        if block is not None:
            declared = {_bond_pair(i, j) for i, j in _declared_cif_pairs(arr, block)}
        _mark_inferred_polymer_bonds(arr, declared)
    if assembly_id is not None:
        arr.set_annotation("chain_id", arr.chain_iid.copy())
    arr = _one_residue_per_site(arr)
    cats = arr.get_annotation_categories()
    for dst, src in _AUTHOR_FIELDS.items():
        if not (dst == "chain_id" and assembly_id is not None) and src in cats:
            arr.set_annotation(dst, arr.get_annotation(src).copy())
    arr.ins_code[np.isin(arr.ins_code, (".", "?"))] = ""
    for name in set(arr.get_annotation_categories()) - _RETAINED_ANNOTATIONS:
        arr.del_annotation(name)
    return arr, block
