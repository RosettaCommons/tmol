"""Preserve terminal chemistry stated by atoms, independently of gap geometry."""

from collections import Counter
from functools import partial as _partial

import biotite.structure as struc
import numpy as np
from atomworks.constants import METAL_ELEMENTS

from tmol_core.io.atom_array import EXPLICIT_TERMINI, INFERRED_POLYMER_BOND
from tmol_core.weak_identity_cache import WeakIdentityLRU

_TERMINAL_CHEMISTRY = WeakIdentityLRU()
_CONNECTION_HYDROGEN_CAPACITIES = WeakIdentityLRU()
_NONCOVALENT_NEIGHBORS = frozenset({*METAL_ELEMENTS, "H", "D"})
_H_SYMBOLS = frozenset({"H", "D", "h", "d"})
_METAL_SET = frozenset(METAL_ELEMENTS)


def _seq_same(a, b) -> bool:
    return a is b or (len(a) == len(b) and all(x is y for x, y in zip(a, b)))


def _is_h_element(elems):
    return (elems == "H") | (elems == "D") | (elems == "h") | (elems == "d")


def _polymer_connections(residues):
    return frozenset(
        (r.io_equiv_class, c.atom)
        for r in residues
        for c in r.connections
        if c.name in ("up", "down")
    )


def _snapshot_matches(residues, atom_types, snap_residues, snap_atom_types) -> bool:
    """True when ``residues`` and ``atom_types`` match the cached identity snapshots."""
    return _seq_same(residues, snap_residues) and _seq_same(atom_types, snap_atom_types)


def _parent_snap_ok(res_snap, at_snap, plen, parent, p_res, p_at):
    ok = _snapshot_matches(res_snap[:plen], at_snap[: len(p_at)], p_res, p_at)
    return ok and _snapshot_matches(parent.residues, parent.atom_types, p_res, p_at)


def _cached_db_state(cache, db, extra_owner, build, res_idx):
    owners = (db,) if extra_owner is None else (db, extra_owner)
    entry = cache.get_or_create_many(owners, (), build)
    ok = _snapshot_matches(
        db.residues, db.atom_types, entry[res_idx], entry[res_idx + 1]
    )
    return entry if ok else build()


def _parent_prefix(database):
    """Return ``(parent, prefix_len)`` when ``database`` safely appends to a live parent."""
    ref = getattr(database, "_parent_db", None)
    plen = getattr(database, "_prefix_len", None)
    if not ref or not plen or plen <= 0 or (parent := ref()) is None:
        return None, None
    if (
        len(parent.residues) != plen
        or len(database.residues) < plen
        or len(database.atom_types) < len(parent.atom_types)
        or not _snapshot_matches(
            database.residues[:plen],
            database.atom_types[: len(parent.atom_types)],
            parent.residues,
            parent.atom_types,
        )
        or (
            database.name3_aliases is not parent.name3_aliases
            and database.name3_aliases != parent.name3_aliases
        )
        or (
            getattr(database, "variants", None) is not getattr(parent, "variants", None)
            and getattr(database, "variants", None) != getattr(parent, "variants", None)
        )
    ):
        return None, None
    if len(database.atom_types) > len(parent.atom_types):
        if not {x.name for x in parent.atom_types}.isdisjoint(
            x.name for x in database.atom_types[len(parent.atom_types) :]
        ):
            return None, None
    if ref := database.residues[plen:]:
        if not {x.name for x in parent.residues}.isdisjoint(x.name for x in ref):
            return None, None
        if not {x.base_name for x in parent.residues}.isdisjoint(
            x.base_name for x in ref
        ):
            return None, None
    return parent, plen


def _min_cap_by_atom(capacity):
    out = {}
    for (_, atom), val in capacity.items():
        if atom not in out or val < out[atom]:
            out[atom] = val
    return out, np.array(sorted(out), dtype=str)


def _accumulate_hydrogen_capacities(
    residues, element, connections, capacity, allowed_classes=None
):
    for residue in residues:
        if (
            allowed_classes is not None
            and residue.io_equiv_class not in allowed_classes
        ):
            continue
        hs = {a.name for a in residue.atoms if element[a.atom_type] in ("H", "D")}
        counts = Counter(
            p for a, b, *_ in residue.bonds for p, h in ((a, b), (b, a)) if h in hs
        )
        for atom in residue.atoms:
            key = residue.io_equiv_class, atom.name
            if key in connections:
                prev, c = capacity.get(key), counts[atom.name]
                if prev is None or c > prev:
                    capacity[key] = c


def _connection_hydrogen_capacities_state(database):
    """Compute ``(capacity, connections, classes, res_snap, at_snap, min_cap)`` incrementally."""
    res_snap, at_snap = tuple(database.residues), tuple(database.atom_types)
    parent, plen = _parent_prefix(database)
    residues, connections, classes, capacity, allowed = res_snap, None, None, {}, None
    if parent is not None:
        pe = _CONNECTION_HYDROGEN_CAPACITIES.get_or_create(
            parent, (), _partial(_connection_hydrogen_capacities_state, parent)
        )
        if _parent_snap_ok(res_snap, at_snap, plen, parent, pe[3], pe[4]):
            p_cap, p_conn, p_cls = pe[:3]
            if not (tail := res_snap[plen:]):
                return p_cap, p_conn, p_cls, res_snap, at_snap, pe[5]
            brand_new = _polymer_connections(tail) - p_conn
            if not any(cls in p_cls for cls, _ in brand_new):
                connections = p_conn | brand_new
                allowed = {cls for cls, _ in connections}
                tail_cls = {r.io_equiv_class for r in tail}
                classes = p_cls | tail_cls
                if not brand_new and tail_cls.isdisjoint(allowed):
                    return p_cap, p_conn, classes, res_snap, at_snap, pe[5]
                residues, capacity = tail, dict(p_cap)
    element = {a.name: a.element.upper() for a in at_snap}
    if connections is None:
        connections = _polymer_connections(res_snap)
        classes = frozenset(r.io_equiv_class for r in res_snap)
    _accumulate_hydrogen_capacities(residues, element, connections, capacity, allowed)
    return capacity, connections, classes, res_snap, at_snap, _min_cap_by_atom(capacity)


def _connection_hydrogen_capacities(database):
    """Maximum H count on each polymer connection atom across all database forms."""
    return _connection_hydrogen_capacities_state(database)[0]


def _validate_connection_hydrogens(structure, database):
    """Reject stated terminal H that no available residue form can retain."""
    tpl = structure[0] if isinstance(structure, struc.AtomArrayStack) else structure
    if tpl.bonds is None or not (is_h := _is_h_element(tpl.element)).any():
        return
    fn = _partial(_connection_hydrogen_capacities_state, database)
    entry = _cached_db_state(_CONNECTION_HYDROGEN_CAPACITIES, database, None, fn, 3)
    capacities, (min_cap, conn_atoms) = entry[0], entry[5]
    bonds = tpl.bonds.as_array()
    bonds = bonds[bonds[:, 2] != struc.BondType.COORDINATION, :2]
    parents = np.r_[bonds[is_h[bonds[:, 1]], 0], bonds[is_h[bonds[:, 0]], 1]]
    if not len(parents):
        return
    counts = np.bincount(parents)
    nz, aliases = np.flatnonzero(counts), None
    for parent in nz[np.isin(tpl.atom_name[nz], conn_atoms)].tolist():
        atom, count = str(tpl.atom_name[parent]), int(counts[parent])
        if count <= min_cap[atom]:
            continue
        if aliases is None:
            aliases = {a.name3: a.read_as for a in database.name3_aliases}
        name = str(tpl.res_name[parent])
        maximum = capacities.get((aliases.get(name, name), atom))
        if maximum is not None and count > maximum:
            loc = f"{tpl.chain_id[parent]}:{tpl.res_id[parent]}{tpl.ins_code[parent]}"
            raise ValueError(
                f"Unsupported terminal hydrogen count at {loc}:{name}/{atom}: "
                f"supplied {count}, database forms support at most {maximum}; "
                "provide parameters for the declared terminal chemistry"
            )


def _set_put(mapping, copied, key, values, *, single: bool = False) -> bool:
    existing = mapping.get(key)
    if existing is None:
        mapping[key] = {values} if single else set(values)
    elif single and values in existing:
        return False
    else:
        if copied is not None and key not in copied:
            existing = set(existing)
            mapping[key] = existing
        existing.add(values) if single else existing.update(values)
    if copied is not None:
        copied.add(key)
    return True


def _build_component_lookups(end_atoms, elements):
    term, all_names, elems = {}, set(), {}
    for (comp, name), side in end_atoms.items():
        if side:
            term.setdefault(comp, set()).add(name)
            all_names.add(name)
    for (comp, name), el_set in elements.items():
        elems.setdefault(comp, {})[name] = el_set
    term = {c: frozenset(n) for c, n in term.items()}
    return term, np.array(sorted(all_names), dtype=str), elems


def _parent_term_state(database, co, res_snap, at_snap, is_default_co):
    if not is_default_co or (pair := _parent_prefix(database))[0] is None:
        return None, None, 0
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    parent, plen = pair
    pco = CanonicalOrdering.from_chemdb(parent)
    p_t, c_t = pco.termini_only_atoms, co.termini_only_atoms
    if (
        pco.down_termini_patches != co.down_termini_patches
        or pco.up_termini_patches != co.up_termini_patches
        or not all(c_t.get(k) == v for k, v in p_t.items())
    ):
        return None, None, 0
    fn = _partial(_terminal_chemistry_state, parent, pco, is_default_co=True)
    cand = _TERMINAL_CHEMISTRY.get_or_create_many((parent,), (), fn)
    if _parent_snap_ok(res_snap, at_snap, plen, parent, cand[7], cand[8]):
        return cand, pco, plen
    return None, None, 0


def _terminal_chemistry_state(database, co, *, is_default_co: bool):  # noqa: C901
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    if co is None:
        co, is_default_co = CanonicalOrdering.from_chemdb(database), True
    res_snap, at_snap = tuple(database.residues), tuple(database.atom_types)
    pe, pco, plen = _parent_term_state(database, co, res_snap, at_snap, is_default_co)
    if pe is not None:
        residues, p_t = res_snap[plen:], pco.termini_only_atoms
        t_items = [
            (k, v) for k, v in co.termini_only_atoms.items() if v and p_t.get(k) != v
        ]
        if not residues and not t_items:
            return (*pe[:7], res_snap, at_snap, pe[9])
        nbrs, ends, ports, elems, aliases, equiv = [
            dict(pe[i]) for i in (0, 1, 2, 4, 5, 6)
        ]
        cn, ce, ca = set(), set(), set()
    else:
        residues, t_items = res_snap, co.termini_only_atoms.items()
        nbrs, ends, ports, elems, aliases, equiv = ({} for _ in range(6))
        cn = ce = ca = None
    element, touched = {a.name: a.element for a in at_snap}, set()
    for residue in residues:
        comp = residue.io_equiv_class
        equiv[residue.base_name] = comp
        for atom in residue.atoms:
            k = (comp, atom.name)
            if _set_put(elems, ce, k, element[atom.atom_type], single=True):
                ends.setdefault(k, 0)
                touched.add(k)
        for alias in residue.atom_aliases:
            k = (comp, alias.name)
            if _set_put(aliases, ca, k, alias.alt_name, single=True):
                touched.add(k)
        for a, b, *_ in residue.bonds:
            for s, d in ((a, b), (b, a)):
                if _set_put(nbrs, cn, (comp, s), d, single=True):
                    touched.add((comp, s))
        for conn in residue.connections:
            if conn.name in ("down", "up"):
                ports[comp, 1 if conn.name == "down" else 2] = conn.atom
    dn_p, up_p = co.down_termini_patches, co.up_termini_patches
    for (base, patch), atoms in t_items:
        side, comp = int(patch in dn_p) + 2 * int(patch in up_p), equiv[base]
        for atom in atoms:
            k = (comp, atom)
            ends[k] = ends.get(k, 0) | side
            if pe is not None:
                touched.add(k)
    for k in touched if pe is not None else aliases:
        if not (alts := aliases.get(k)):
            continue
        comp, _ = k
        s_nbrs, s_elems, s_end = nbrs.get(k), elems[k], ends[k]
        for alt in alts:
            ak = (comp, alt)
            if s_nbrs is not None:
                _set_put(nbrs, cn, ak, s_nbrs)
            _set_put(elems, ce, ak, s_elems)
            ends[ak] = ends.get(ak, 0) | s_end
    res_al = pe[3] if pe else {a.name3: a.read_as for a in database.name3_aliases}
    lookups = _build_component_lookups(ends, elems)
    return nbrs, ends, ports, res_al, elems, aliases, equiv, res_snap, at_snap, lookups


def _resolve_co(database, co):
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    default_co = CanonicalOrdering.from_chemdb(database)
    is_default = co is None or co is default_co
    return (default_co if is_default else co), is_default


def _terminal_chemistry(database, co):
    eff, is_def = _resolve_co(database, co)
    return _terminal_chemistry_state(database, eff, is_default_co=is_def)[:5]


def _custom_bond_dict(template):
    return {
        name: {
            (str(e.atom_name[i]), str(e.atom_name[j])): int(k)
            for i, j, k in e.bonds.as_array()
        }
        for name, e in getattr(template, "_custom_ccd_registry", {}).items()
        if e.bonds is not None
    }


def _inferred_residue_bonds(template):
    """Use source component definitions before generated database hydrogen names."""
    if custom := _custom_bond_dict(template):
        return struc.connect_via_residue_names(template, False, custom_bond_dict=custom)
    return struc.BondList(len(template))


def _lookup_terminal_chemistry(database, co):
    co, is_def = _resolve_co(database, co)
    fn = _partial(_terminal_chemistry_state, database, co, is_default_co=is_def)
    entry = _cached_db_state(
        _TERMINAL_CHEMISTRY, database, None if is_def else co, fn, 7
    )
    return (*entry[:5], entry[9])


def _masked_adjacency(bond_arr, mask, *, with_type: bool = False):
    adj = {}
    if not len(bond_arr):
        return adj
    keep = mask[bond_arr[:, 0]] | mask[bond_arr[:, 1]]
    for a, b, bt in bond_arr[keep].tolist():
        if mask[a]:
            adj.setdefault(a, []).append((b, bt) if with_type else b)
        if mask[b]:
            adj.setdefault(b, []).append((a, bt) if with_type else a)
    return adj


def _res_of(bounds, idx):
    return (np.searchsorted(bounds, idx, side="right") - 1).tolist()


def _closed_links(tpl, adj, ports, atoms, begin, end, comp, stated, coord_t):
    """Only inferred polymer links can be superseded by a supplied terminus."""
    for side in (1, 2):
        parent = atoms.get(ports.get((comp, side)))
        if not (stated & side) or parent is None:
            continue
        for nb, kind in adj.get(parent, ()):
            if (
                not begin <= nb < end
                and kind != coord_t
                and str(tpl.element[nb]).upper() not in _NONCOVALENT_NEIGHBORS
            ):
                if INFERRED_POLYMER_BOND in tpl.get_annotation_categories():
                    tags = tpl.get_annotation(INFERRED_POLYMER_BOND)
                    if tags[parent] and tags[parent] == tags[nb]:
                        yield min(parent, nb), max(parent, nb)
                        continue
                p = f"{tpl.chain_id[parent]}:{tpl.res_id[parent]}:{comp}/{tpl.atom_name[parent]}"
                n = f"{tpl.chain_id[nb]}:{tpl.res_id[nb]}:{tpl.res_name[nb]}/{tpl.atom_name[nb]}"
                msg = (
                    f"Stated terminus conflicts with a covalent connection: {p} -- {n}"
                )
                raise ValueError(msg)


def _with_stated_termini(structure, database, co=None, *, bonds=None):  # noqa: C901
    """Fill missing hydrogen bonds and preserve stated terminal chemistry."""
    chem = _lookup_terminal_chemistry(database, co)
    parents, term_atoms, ports, res_aliases, _, (t_by_c, all_t, e_by_c) = chem
    tpl = structure[0] if isinstance(structure, struc.AtomArrayStack) else structure
    n_atoms = len(tpl)
    bounds = struc.get_residue_starts(tpl, add_exclusive_stop=True)
    source_bonds = tpl.bonds if bonds is None else bonds
    if source_bonds is None:
        source_bonds = _inferred_residue_bonds(tpl)
    bond_arr = source_bonds.as_array()
    bound = np.zeros(n_atoms, dtype=bool)
    if len(bond_arr):
        bound[bond_arr[:, :2]] = True
    unbound = np.flatnonzero(~bound)
    unbound_h = (
        unbound[_is_h_element(tpl.element[unbound])] if len(unbound) else unbound
    )
    term_hits = np.flatnonzero(np.isin(tpl.atom_name, all_t)) if len(all_t) else ()
    has_explicit = EXPLICIT_TERMINI in tpl.get_annotation_categories()
    if not len(term_hits) and not len(unbound_h) and not has_explicit:
        return structure
    term_res, ub_by_res = set(_res_of(bounds, term_hits)), {}
    for r_i, a_i in zip(_res_of(bounds, unbound_h), unbound_h.tolist()):
        ub_by_res.setdefault(r_i, []).append(a_i)
    aname, elem = tpl.atom_name.tolist(), tpl.element.tolist()
    rname, b_list = tpl.res_name[bounds[:-1]].tolist(), bounds.tolist()
    work, term_mask = [], np.zeros(n_atoms, dtype=bool)
    for r in sorted(term_res | ub_by_res.keys()):
        begin, end = b_list[r], b_list[r + 1]
        comp = res_aliases.get(rname[r], rname[r])
        tn = t_by_c.get(comp) if r in term_res else None
        has_term = bool(tn and any(aname[i] in tn for i in range(begin, end)))
        ub_list = ub_by_res.get(r)
        if has_term or ub_list:
            work.append((begin, end, comp, has_term, ub_list))
            if has_term:
                term_mask[begin:end] = True
    if not work and not has_explicit:
        return structure
    flags, added_bonds, inferred = np.zeros(n_atoms, dtype=np.uint8), [], {}
    closed_links = set()
    adj = (
        _masked_adjacency(bond_arr, term_mask, with_type=True)
        if term_mask.any()
        else {}
    )
    if len(unbound_h) and _custom_bond_dict(tpl):
        ub_mask = np.zeros(n_atoms, dtype=bool)
        ub_mask[unbound_h] = True
        inferred = _masked_adjacency(_inferred_residue_bonds(tpl).as_array(), ub_mask)
    coord_t, single_b = int(struc.BondType.COORDINATION), struc.BondType.SINGLE
    for begin, end, comp, has_term, ub_list in work:
        atoms = {aname[i]: i for i in range(begin, end)}
        c_elems = e_by_c.get(comp, {})
        ub_set = set(ub_list) if ub_list else ()
        if not has_term:
            it = (
                ub_list
                if len(atoms) == end - begin
                else [i for i in atoms.values() if i in ub_set]
            )
            for idx in it:
                name = aname[idx]
                if "H" not in c_elems.get(name, ()):
                    continue
                if idx in inferred:
                    nbrs = inferred[idx]
                    if len(nbrs) != 1:
                        continue
                    nb = nbrs[0]
                    pn = aname[nb]
                    if not (begin <= nb < end and atoms.get(pn) == nb):
                        continue
                else:
                    cands = parents.get((comp, name), ())
                    if (
                        len(cands) != 1
                        or (nb := atoms.get(pn := next(iter(cands)))) is None
                    ):
                        continue
                if elem[nb].upper() in c_elems.get(pn, ()):
                    added_bonds.append((idx, nb, single_b))
            continue
        local_ok = np.isfinite(tpl.coord[begin:end]).all(-1).tolist()
        valid_p = {i for n, i in atoms.items() if elem[i].upper() in c_elems.get(n, ())}
        stated = 0
        for name, idx in atoms.items():
            raw = elem[idx].upper()
            kind = "H" if raw == "D" else raw
            terminal = term_atoms.get((comp, name), 0)
            is_ub = idx in ub_set
            if (not terminal and not is_ub) or kind not in c_elems.get(name, ()):
                continue
            cands = parents.get((comp, name), ())
            expected = {atoms[n] for n in cands if n in atoms} & valid_p
            if is_ub:
                nbrs = inferred.get(idx, [])
                if not nbrs and len(cands) == 1:
                    nbrs = list(expected)
                if len(nbrs) == 1 and nbrs[0] in valid_p:
                    added_bonds.append((idx, nbrs[0], single_b))
            else:
                nbrs = [n for n, t in adj.get(idx, ()) if t != coord_t]
                nbrs = [n for n in nbrs if elem[n].upper() not in _METAL_SET]
            if kind != "H":
                nbrs = [n for n in nbrs if elem[n] not in _H_SYMBOLS]
            if local_ok[idx - begin] and set(nbrs) <= expected:
                stated |= terminal
        if has_term:
            flags[begin:end] = stated
            closed_links.update(
                _closed_links(tpl, adj, ports, atoms, begin, end, comp, stated, coord_t)
            )
    if not added_bonds and not flags.any() and not has_explicit:
        return structure
    result = structure.copy()
    if added_bonds:
        add_bl = struc.BondList(n_atoms, np.asarray(added_bonds))
        result.bonds = source_bonds.merge(add_bl)
    elif bonds is None and tpl.bonds is None:
        result.bonds = source_bonds
    if closed_links:
        tags = result.get_annotation(INFERRED_POLYMER_BOND)
        for i, j in closed_links:
            result.bonds.remove_bond(i, j)
            tags[i] = tags[j] = ""
    result.set_annotation(EXPLICIT_TERMINI, flags)
    return result
