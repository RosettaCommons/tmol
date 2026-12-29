"""Preserve terminal chemistry stated by atoms, independently of gap geometry."""

from collections import Counter

import biotite.structure as struc
import numpy as np
from atomworks.constants import METAL_ELEMENTS

from tmol_core.io.atom_array import EXPLICIT_TERMINI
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


def _parent_prefix(database):
    """Return ``(parent, prefix_len)`` when ``database`` safely appends to a live parent."""
    parent_ref = getattr(database, "_parent_db", None)
    prefix_len = getattr(database, "_prefix_len", None)
    if parent_ref is None or prefix_len is None or prefix_len <= 0:
        return None, None
    parent = parent_ref()
    if (
        parent is None
        or len(parent.residues) != prefix_len
        or len(database.residues) < prefix_len
        or len(database.atom_types) < len(parent.atom_types)
        or (
            database.name3_aliases is not parent.name3_aliases
            and database.name3_aliases != parent.name3_aliases
        )
        or (
            getattr(database, "variants", None) is not getattr(parent, "variants", None)
            and getattr(database, "variants", None) != getattr(parent, "variants", None)
        )
        or not all(
            a is b for a, b in zip(database.residues[:prefix_len], parent.residues)
        )
        or not all(
            a is b
            for a, b in zip(
                database.atom_types[: len(parent.atom_types)], parent.atom_types
            )
        )
    ):
        return None, None
    if len(database.atom_types) > len(parent.atom_types):
        parent_at_names = {a.name for a in parent.atom_types}
        if any(
            a.name in parent_at_names
            for a in database.atom_types[len(parent.atom_types) :]
        ):
            return None, None
    tail = database.residues[prefix_len:]
    if tail:
        parent_names = {r.name for r in parent.residues}
        parent_bases = {r.base_name for r in parent.residues}
        if any(r.name in parent_names or r.base_name in parent_bases for r in tail):
            return None, None
    return parent, prefix_len


def _min_cap_by_atom(capacity):
    out: dict[str, int] = {}
    for (_, atom), val in capacity.items():
        prev = out.get(atom)
        if prev is None or val < prev:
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
        hydrogens = {
            a.name for a in residue.atoms if element[a.atom_type] in ("H", "D")
        }
        counts = Counter(
            parent_atom
            for a, b, *_ in residue.bonds
            for parent_atom, hydrogen in ((a, b), (b, a))
            if hydrogen in hydrogens
        )
        for atom in residue.atoms:
            key = residue.io_equiv_class, atom.name
            if key in connections:
                prev = capacity.get(key)
                c = counts[atom.name]
                capacity[key] = c if prev is None or c > prev else prev


def _connection_hydrogen_capacities_state(database):
    """Compute ``(capacity, connections, classes, res_snap, at_snap, min_cap)`` incrementally."""
    res_snap, at_snap = tuple(database.residues), tuple(database.atom_types)
    parent, prefix_len = _parent_prefix(database)
    residues, connections, classes, capacity, allowed = res_snap, None, None, {}, None
    if parent is not None:
        p_cap, p_conn, p_cls, p_res, p_at, p_min = (
            _CONNECTION_HYDROGEN_CAPACITIES.get_or_create(
                parent, (), lambda: _connection_hydrogen_capacities_state(parent)
            )
        )
        if _snapshot_matches(
            res_snap[:prefix_len], at_snap[: len(p_at)], p_res, p_at
        ) and _snapshot_matches(parent.residues, parent.atom_types, p_res, p_at):
            tail = res_snap[prefix_len:]
            if not tail:
                return p_cap, p_conn, p_cls, res_snap, at_snap, p_min
            brand_new = _polymer_connections(tail) - p_conn
            if not any(cls in p_cls for cls, _ in brand_new):
                connections = p_conn | brand_new
                allowed = {cls for cls, _ in connections}
                tail_classes = {r.io_equiv_class for r in tail}
                classes = p_cls | tail_classes
                if not brand_new and tail_classes.isdisjoint(allowed):
                    return p_cap, p_conn, classes, res_snap, at_snap, p_min
                residues, capacity = tail, dict(p_cap)

    element = {a.name: a.element.upper() for a in at_snap}
    if connections is None:
        connections = _polymer_connections(res_snap)
        classes = frozenset(r.io_equiv_class for r in res_snap)
    _accumulate_hydrogen_capacities(
        residues,
        element,
        connections,
        capacity,
        allowed,
    )
    return (
        capacity,
        connections,
        classes,
        res_snap,
        at_snap,
        _min_cap_by_atom(capacity),
    )


def _connection_hydrogen_capacities(database):
    """Maximum H count on each polymer connection atom across all database forms."""
    return _connection_hydrogen_capacities_state(database)[0]


def _validate_connection_hydrogens(structure, database):
    """Reject stated terminal H that no available residue form can retain."""
    template = (
        structure[0] if isinstance(structure, struc.AtomArrayStack) else structure
    )
    if template.bonds is None:
        return
    is_h = _is_h_element(template.element)
    if not is_h.any():
        return
    entry = _CONNECTION_HYDROGEN_CAPACITIES.get_or_create(
        database, (), lambda: _connection_hydrogen_capacities_state(database)
    )
    if not _snapshot_matches(
        database.residues, database.atom_types, entry[3], entry[4]
    ):
        entry = _connection_hydrogen_capacities_state(database)
    capacities, (min_cap_by_atom, conn_atom_arr) = entry[0], entry[5]
    bonds = template.bonds.as_array()
    bonds = (
        bonds[bonds[:, 2] != struc.BondType.COORDINATION, :2] if len(bonds) else bonds
    )
    if not len(bonds):
        return
    parents = np.r_[bonds[is_h[bonds[:, 1]], 0], bonds[is_h[bonds[:, 0]], 1]]
    if not len(parents):
        return
    counts = np.bincount(parents)
    nz_parents = np.flatnonzero(counts)
    cand_parents = nz_parents[np.isin(template.atom_name[nz_parents], conn_atom_arr)]
    aliases = None
    for parent in cand_parents.tolist():
        atom = str(template.atom_name[parent])
        count = int(counts[parent])
        if count <= min_cap_by_atom[atom]:
            continue
        if aliases is None:
            aliases = {a.name3: a.read_as for a in database.name3_aliases}
        name = str(template.res_name[parent])
        maximum = capacities.get((aliases.get(name, name), atom))
        if maximum is not None and count > maximum:
            raise ValueError(
                "Unsupported terminal hydrogen count at "
                f"{template.chain_id[parent]}:{template.res_id[parent]}"
                f"{template.ins_code[parent]}:{name}/{atom}: supplied {count}, "
                f"database forms support at most {maximum}; provide parameters "
                "for the declared terminal chemistry"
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
    term_by_comp: dict[str, set[str]] = {}
    all_term_names: set[str] = set()
    for (comp, name), side in end_atoms.items():
        if side:
            term_by_comp.setdefault(comp, set()).add(name)
            all_term_names.add(name)
    elems_by_comp: dict[str, dict[str, set[str]]] = {}
    for (comp, name), el_set in elements.items():
        elems_by_comp.setdefault(comp, {})[name] = el_set
    return (
        {c: frozenset(n) for c, n in term_by_comp.items()},
        np.array(sorted(all_term_names), dtype=str),
        elems_by_comp,
    )


def _terminal_chemistry_state(database, co, *, is_default_co: bool):  # noqa: C901
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    if co is None:
        co, is_default_co = CanonicalOrdering.from_chemdb(database), True
    res_snap, at_snap = tuple(database.residues), tuple(database.atom_types)

    pe, parent_co, prefix_len = None, None, 0
    if is_default_co:
        parent, prefix_len = _parent_prefix(database)
        if parent is not None:
            parent_co = CanonicalOrdering.from_chemdb(parent)
            if (
                parent_co.down_termini_patches == co.down_termini_patches
                and parent_co.up_termini_patches == co.up_termini_patches
                and all(
                    co.termini_only_atoms.get(k) == v
                    for k, v in parent_co.termini_only_atoms.items()
                )
            ):
                cand = _TERMINAL_CHEMISTRY.get_or_create_many(
                    (parent,),
                    (),
                    lambda: _terminal_chemistry_state(
                        parent, parent_co, is_default_co=True
                    ),
                )
                if _snapshot_matches(
                    res_snap[:prefix_len], at_snap[: len(cand[8])], cand[7], cand[8]
                ) and _snapshot_matches(
                    parent.residues, parent.atom_types, cand[7], cand[8]
                ):
                    pe = cand

    if pe is not None:
        residues = res_snap[prefix_len:]
        termini_items = [
            (k, v)
            for k, v in co.termini_only_atoms.items()
            if v and parent_co.termini_only_atoms.get(k) != v
        ]
        if not residues and not termini_items:
            return (*pe[:7], res_snap, at_snap, pe[9])
        neighbors, end_atoms, ports, elements, aliases, equivalence = [
            dict(pe[i]) for i in (0, 1, 2, 4, 5, 6)
        ]
        cn, ce, ca = set(), set(), set()
    else:
        residues, termini_items = res_snap, None
        neighbors, end_atoms, ports, elements, aliases, equivalence = (
            {},
            {},
            {},
            {},
            {},
            {},
        )
        cn = ce = ca = None

    element, touched = {a.name: a.element for a in at_snap}, set()
    for residue in residues:
        comp = residue.io_equiv_class
        equivalence[residue.base_name] = comp
        for atom in residue.atoms:
            key = (comp, atom.name)
            if _set_put(elements, ce, key, element[atom.atom_type], single=True):
                end_atoms.setdefault(key, 0)
                touched.add(key)
        for alias in residue.atom_aliases:
            key = (comp, alias.name)
            if _set_put(aliases, ca, key, alias.alt_name, single=True):
                touched.add(key)
        for a, b, *_ in residue.bonds:
            for src, dst in ((a, b), (b, a)):
                key = (comp, src)
                if _set_put(neighbors, cn, key, dst, single=True):
                    touched.add(key)
        for conn in residue.connections:
            if conn.name in ("down", "up"):
                ports[comp, 1 if conn.name == "down" else 2] = conn.atom

    if termini_items is None:
        termini_items = co.termini_only_atoms.items()
    for (base, patch), atoms in termini_items:
        side = int(patch in co.down_termini_patches) + 2 * int(
            patch in co.up_termini_patches
        )
        comp = equivalence[base]
        for atom in atoms:
            key = (comp, atom)
            end_atoms[key] = end_atoms.get(key, 0) | side
            if pe is not None:
                touched.add(key)
    for key in touched if pe is not None else aliases:
        if not (alts := aliases.get(key)):
            continue
        comp, _ = key
        src_nbrs, src_elems, src_end = neighbors.get(key), elements[key], end_atoms[key]
        for alt in alts:
            ak = (comp, alt)
            if src_nbrs is not None:
                _set_put(neighbors, cn, ak, src_nbrs)
            _set_put(elements, ce, ak, src_elems)
            end_atoms[ak] = end_atoms.get(ak, 0) | src_end
    residue_aliases = (
        pe[3]
        if pe is not None
        else {a.name3: a.read_as for a in database.name3_aliases}
    )
    return (
        neighbors,
        end_atoms,
        ports,
        residue_aliases,
        elements,
        aliases,
        equivalence,
        res_snap,
        at_snap,
        _build_component_lookups(end_atoms, elements),
    )


def _resolve_co(database, co):
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    default_co = CanonicalOrdering.from_chemdb(database)
    is_default = co is None or co is default_co
    return (default_co if is_default else co), is_default


def _terminal_chemistry(database, co):
    effective_co, is_default = _resolve_co(database, co)
    return _terminal_chemistry_state(database, effective_co, is_default_co=is_default)[
        :5
    ]


def _custom_bond_dict(template):
    return {
        name: {
            (str(entry.atom_name[i]), str(entry.atom_name[j])): int(kind)
            for i, j, kind in entry.bonds.as_array()
        }
        for name, entry in getattr(template, "_custom_ccd_registry", {}).items()
        if entry.bonds is not None
    }


def _inferred_residue_bonds(template):
    """Use source component definitions before generated database hydrogen names."""
    custom = _custom_bond_dict(template)
    return (
        struc.connect_via_residue_names(
            template, inter_residue=False, custom_bond_dict=custom
        )
        if custom
        else struc.BondList(len(template))
    )


def _lookup_terminal_chemistry(database, co):
    effective_co, is_default_co = _resolve_co(database, co)
    owners = (database,) if is_default_co else (database, co)

    def _build():
        return _terminal_chemistry_state(
            database, effective_co, is_default_co=is_default_co
        )

    entry = _TERMINAL_CHEMISTRY.get_or_create_many(owners, (), _build)
    if not _snapshot_matches(
        database.residues, database.atom_types, entry[7], entry[8]
    ):
        entry = _build()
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


def _with_stated_termini(structure, database, co=None, *, bonds=None):  # noqa: C901
    """Fill missing hydrogen bonds and preserve stated terminal chemistry."""
    parents, terminal_atoms, ports, residue_aliases, _, lookups = (
        _lookup_terminal_chemistry(database, co)
    )
    terminal_by_comp, all_terminal_names, elems_by_comp = lookups
    template = (
        structure[0] if isinstance(structure, struc.AtomArrayStack) else structure
    )
    n_atoms = len(template)
    bounds = struc.get_residue_starts(template, add_exclusive_stop=True)
    source_bonds = template.bonds if bonds is None else bonds
    if source_bonds is None:
        source_bonds = _inferred_residue_bonds(template)
    bond_arr = source_bonds.as_array()
    bound = np.zeros(n_atoms, dtype=bool)
    if len(bond_arr):
        bound[bond_arr[:, :2]] = True

    unbound_idx = np.flatnonzero(~bound)
    unbound_h_idx = (
        unbound_idx[_is_h_element(template.element[unbound_idx])]
        if len(unbound_idx)
        else np.empty(0, dtype=np.intp)
    )
    term_hits = (
        np.flatnonzero(np.isin(template.atom_name, all_terminal_names))
        if len(all_terminal_names)
        else np.empty(0, dtype=np.intp)
    )
    has_explicit_cat = EXPLICIT_TERMINI in template.get_annotation_categories()
    if not len(term_hits) and not len(unbound_h_idx) and not has_explicit_cat:
        return structure

    term_res_set = set((np.searchsorted(bounds, term_hits, side="right") - 1).tolist())
    ub_by_res: dict[int, list[int]] = {}
    for r_idx, a_idx in zip(
        (np.searchsorted(bounds, unbound_h_idx, side="right") - 1).tolist(),
        unbound_h_idx.tolist(),
    ):
        ub_by_res.setdefault(r_idx, []).append(a_idx)

    aname_list = template.atom_name.tolist()
    elem_list = template.element.tolist()
    rname_list = template.res_name[bounds[:-1]].tolist()
    bounds_list = bounds.tolist()

    work, any_term = [], False
    for r in sorted(term_res_set | ub_by_res.keys()):
        begin, end = bounds_list[r], bounds_list[r + 1]
        component = residue_aliases.get(rname_list[r], rname_list[r])
        term_names = terminal_by_comp.get(component) if r in term_res_set else None
        has_term = bool(
            term_names and any(aname_list[i] in term_names for i in range(begin, end))
        )
        ub_list = ub_by_res.get(r)
        if has_term or ub_list:
            work.append((begin, end, component, has_term, ub_list))
            any_term |= has_term

    if not work and not has_explicit_cat:
        return structure

    flags, added_bonds = np.zeros(n_atoms, dtype=np.uint8), []
    adj: dict[int, list[tuple[int, int]]] = {}
    if any_term and len(bond_arr):
        term_mask = np.zeros(n_atoms, dtype=bool)
        for begin, end, _, has_term, _ in work:
            if has_term:
                term_mask[begin:end] = True
        adj = _masked_adjacency(bond_arr, term_mask, with_type=True)

    inferred_nbrs: dict[int, list[int]] = {}
    if len(unbound_h_idx) and _custom_bond_dict(template):
        ub_mask = np.zeros(n_atoms, dtype=bool)
        ub_mask[unbound_h_idx] = True
        inferred_nbrs = _masked_adjacency(
            _inferred_residue_bonds(template).as_array(), ub_mask
        )

    coord_arr = template.coord
    coord_type, single_bond = int(struc.BondType.COORDINATION), struc.BondType.SINGLE

    for begin, end, component, has_term, ub_list in work:
        atoms = {aname_list[i]: i for i in range(begin, end)}
        c_elems = elems_by_comp.get(component, {})
        ub_set = set(ub_list) if ub_list else ()
        if not has_term:
            iter_ub = (
                ub_list
                if len(atoms) == end - begin
                else [i for i in atoms.values() if i in ub_set]
            )
            for index in iter_ub:
                name = aname_list[index]
                if "H" not in c_elems.get(name, ()):
                    continue
                if index in inferred_nbrs:
                    nbrs = inferred_nbrs[index]
                    if len(nbrs) != 1:
                        continue
                    nb = nbrs[0]
                    pname = aname_list[nb]
                    if not (begin <= nb < end and atoms.get(pname) == nb):
                        continue
                else:
                    cands = parents.get((component, name), ())
                    if len(cands) != 1:
                        continue
                    pname = next(iter(cands))
                    if (nb := atoms.get(pname)) is None:
                        continue
                if elem_list[nb].upper() in c_elems.get(pname, ()):
                    added_bonds.append((index, nb, single_bond))
            continue

        local_resolved = np.isfinite(coord_arr[begin:end]).all(axis=-1).tolist()
        stated = 0
        valid_parents = {
            i for n, i in atoms.items() if elem_list[i].upper() in c_elems.get(n, ())
        }
        for name, index in atoms.items():
            raw_kind = elem_list[index].upper()
            kind = "H" if raw_kind == "D" else raw_kind
            terminal = terminal_atoms.get((component, name), 0)
            is_unbound = index in ub_set
            if (not terminal and not is_unbound) or kind not in c_elems.get(name, ()):
                continue
            candidates = parents.get((component, name), ())
            expected = {atoms[n] for n in candidates if n in atoms} & valid_parents
            if is_unbound:
                neighbors = inferred_nbrs.get(index, [])
                if not neighbors and len(candidates) == 1:
                    neighbors = list(expected)
                if len(neighbors) == 1 and neighbors[0] in valid_parents:
                    added_bonds.append((index, neighbors[0], single_bond))
            else:
                neighbors = [
                    nb
                    for nb, bt in adj.get(index, ())
                    if bt != coord_type and elem_list[nb].upper() not in _METAL_SET
                ]
            if kind != "H":
                neighbors = [n for n in neighbors if elem_list[n] not in _H_SYMBOLS]
            if local_resolved[index - begin] and set(neighbors) <= expected:
                stated |= terminal
        flags[begin:end] = stated
        for side in (1, 2):
            parent = atoms.get(ports.get((component, side)))
            if not (stated & side) or parent is None:
                continue
            for neighbor, kind in adj.get(parent, ()):
                if (
                    not begin <= neighbor < end
                    and kind != coord_type
                    and elem_list[neighbor].upper() not in _NONCOVALENT_NEIGHBORS
                ):
                    raise ValueError(
                        "Stated terminus conflicts with a covalent connection: "
                        f"{template.chain_id[parent]}:{template.res_id[parent]}:"
                        f"{component}/{aname_list[parent]} -- "
                        f"{template.chain_id[neighbor]}:{template.res_id[neighbor]}:"
                        f"{template.res_name[neighbor]}/{aname_list[neighbor]}"
                    )
    if not added_bonds and not flags.any() and not has_explicit_cat:
        return structure
    result = structure.copy()
    if added_bonds:
        result.bonds = source_bonds.merge(
            struc.BondList(n_atoms, np.asarray(added_bonds))
        )
    elif bonds is None and template.bonds is None:
        result.bonds = source_bonds
    result.set_annotation(EXPLICIT_TERMINI, flags)
    return result
