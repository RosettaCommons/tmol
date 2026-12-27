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


def _snapshot_matches(residues, atom_types, snap_residues, snap_atom_types) -> bool:
    """True when ``residues`` and ``atom_types`` match the cached identity snapshots."""
    return (
        residues is snap_residues
        or (
            len(residues) == len(snap_residues)
            and all(a is b for a, b in zip(residues, snap_residues))
        )
    ) and (
        atom_types is snap_atom_types
        or (
            len(atom_types) == len(snap_atom_types)
            and all(a is b for a, b in zip(atom_types, snap_atom_types))
        )
    )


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
    ):
        return None, None
    if not all(
        a is b for a, b in zip(database.residues[:prefix_len], parent.residues)
    ) or not all(
        a is b
        for a, b in zip(
            database.atom_types[: len(parent.atom_types)], parent.atom_types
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
        parent_base_names = {r.base_name for r in parent.residues}
        if any(
            r.name in parent_names or r.base_name in parent_base_names for r in tail
        ):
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
    res_snap = tuple(database.residues)
    at_snap = tuple(database.atom_types)
    parent, prefix_len = _parent_prefix(database)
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
            tail_conn = {
                (r.io_equiv_class, c.atom)
                for r in tail
                for c in r.connections
                if c.name in ("up", "down")
            }
            brand_new = tail_conn - p_conn
            if not any(cls in p_cls for cls, _ in brand_new):
                connections = p_conn | brand_new if brand_new else p_conn
                conn_classes = {cls for cls, _ in connections}
                tail_classes = {r.io_equiv_class for r in tail}
                if not brand_new and tail_classes.isdisjoint(conn_classes):
                    return (
                        p_cap,
                        p_conn,
                        p_cls | tail_classes,
                        res_snap,
                        at_snap,
                        p_min,
                    )
                element = {a.name: a.element.upper() for a in at_snap}
                capacity = dict(p_cap)
                _accumulate_hydrogen_capacities(
                    tail, element, connections, capacity, conn_classes
                )
                return (
                    capacity,
                    connections,
                    p_cls | tail_classes,
                    res_snap,
                    at_snap,
                    _min_cap_by_atom(capacity),
                )

    element = {a.name: a.element.upper() for a in at_snap}
    connections = frozenset(
        (r.io_equiv_class, c.atom)
        for r in res_snap
        for c in r.connections
        if c.name in ("up", "down")
    )
    classes = frozenset(r.io_equiv_class for r in res_snap)
    capacity = {}
    _accumulate_hydrogen_capacities(res_snap, element, connections, capacity)
    return capacity, connections, classes, res_snap, at_snap, _min_cap_by_atom(capacity)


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
    elems = template.element
    is_h = (elems == "H") | (elems == "D") | (elems == "h") | (elems == "d")
    if not is_h.any():
        return
    entry = _CONNECTION_HYDROGEN_CAPACITIES.get_or_create(
        database, (), lambda: _connection_hydrogen_capacities_state(database)
    )
    if not _snapshot_matches(
        database.residues, database.atom_types, entry[3], entry[4]
    ):
        entry = _connection_hydrogen_capacities_state(database)
    capacities = entry[0]
    min_cap_by_atom, conn_atom_arr = entry[5]
    bonds = template.bonds.as_array()
    if not len(bonds):
        return
    bonds = bonds[bonds[:, 2] != struc.BondType.COORDINATION, :2]
    if not len(bonds):
        return
    parents = np.r_[bonds[is_h[bonds[:, 1]], 0], bonds[is_h[bonds[:, 0]], 1]]
    if not len(parents):
        return
    counts = np.bincount(parents)
    nz_parents = np.flatnonzero(counts)
    cand_parents = nz_parents[np.isin(template.atom_name[nz_parents], conn_atom_arr)]
    if not len(cand_parents):
        return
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


def _cow_add(mapping, copied, key, value) -> bool:
    existing = mapping.get(key)
    if existing is None:
        mapping[key] = {value}
        copied.add(key)
        return True
    if value in existing:
        return False
    if key not in copied:
        existing = set(existing)
        mapping[key] = existing
        copied.add(key)
    existing.add(value)
    return True


def _cow_update(mapping, copied, key, values) -> None:
    existing = mapping.get(key)
    if existing is None:
        mapping[key] = set(values)
        copied.add(key)
        return
    if key not in copied:
        existing = set(existing)
        mapping[key] = existing
        copied.add(key)
    existing.update(values)


def _build_component_lookups(neighbors, end_atoms, elements):
    """Build per-component fast lookup tables for ``_with_stated_termini``."""
    term_by_comp: dict[str, set[str]] = {}
    all_term_names: set[str] = set()
    for (comp, name), side in end_atoms.items():
        if side:
            term_by_comp.setdefault(comp, set()).add(name)
            all_term_names.add(name)
    elems_by_comp: dict[str, dict[str, set[str]]] = {}
    single_h_parent: dict[str, dict[str, str]] = {}
    for (comp, name), el_set in elements.items():
        elems_by_comp.setdefault(comp, {})[name] = el_set
        if "H" in el_set:
            cands = neighbors.get((comp, name))
            if cands and len(cands) == 1:
                single_h_parent.setdefault(comp, {})[name] = next(iter(cands))
    return (
        {c: frozenset(n) for c, n in term_by_comp.items()},
        np.array(sorted(all_term_names), dtype=str),
        elems_by_comp,
        single_h_parent,
    )


def _ingest_residues(
    residues,
    element,
    neighbors,
    end_atoms,
    ports,
    elements,
    aliases,
    equivalence,
    copied_neighbors=None,
    copied_elements=None,
    copied_aliases=None,
):
    touched = set()
    cow = copied_neighbors is not None
    for residue in residues:
        component = residue.io_equiv_class
        equivalence[residue.base_name] = component
        for atom in residue.atoms:
            key = (component, atom.name)
            el = element[atom.atom_type]
            if cow:
                if _cow_add(elements, copied_elements, key, el):
                    end_atoms.setdefault(key, 0)
                    touched.add(key)
            else:
                elements.setdefault(key, set()).add(el)
                end_atoms.setdefault(key, 0)
        for alias in residue.atom_aliases:
            key = (component, alias.name)
            if cow:
                if _cow_add(aliases, copied_aliases, key, alias.alt_name):
                    touched.add(key)
            else:
                aliases.setdefault(key, set()).add(alias.alt_name)
        for a, b, *_ in residue.bonds:
            for src, dst in ((a, b), (b, a)):
                key = (component, src)
                if cow:
                    if _cow_add(neighbors, copied_neighbors, key, dst):
                        touched.add(key)
                else:
                    neighbors.setdefault(key, set()).add(dst)
        for connection in residue.connections:
            if connection.name in ("down", "up"):
                ports[component, 1 if connection.name == "down" else 2] = (
                    connection.atom
                )
    return touched


def _apply_termini_and_aliases(
    co,
    termini_items,
    keys,
    neighbors,
    end_atoms,
    elements,
    aliases,
    equivalence,
    cn=None,
    ce=None,
):
    for (base, patch), atoms in termini_items:
        side = int(patch in co.down_termini_patches) + 2 * int(
            patch in co.up_termini_patches
        )
        comp = equivalence[base]
        for atom in atoms:
            key = (comp, atom)
            end_atoms[key] = end_atoms.get(key, 0) | side
            if keys is not None:
                keys.add(key)
    for key in aliases if keys is None else keys:
        alts = aliases.get(key)
        if not alts:
            continue
        comp, _ = key
        src_nbrs, src_elems, src_end = neighbors.get(key), elements[key], end_atoms[key]
        for alt in alts:
            ak = (comp, alt)
            if cn is not None:
                if src_nbrs is not None:
                    _cow_update(neighbors, cn, ak, src_nbrs)
                _cow_update(elements, ce, ak, src_elems)
            else:
                if src_nbrs is not None:
                    neighbors.setdefault(ak, set()).update(src_nbrs)
                elements.setdefault(ak, set()).update(src_elems)
            end_atoms[ak] = end_atoms.get(ak, 0) | src_end


def _terminal_chemistry_state(database, co, *, is_default_co: bool):  # noqa: C901
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    if co is None:
        co = CanonicalOrdering.from_chemdb(database)
        is_default_co = True
    res_snap, at_snap = tuple(database.residues), tuple(database.atom_types)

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
                pe = _TERMINAL_CHEMISTRY.get_or_create_many(
                    (parent,),
                    (),
                    lambda: _terminal_chemistry_state(
                        parent, parent_co, is_default_co=True
                    ),
                )
                if _snapshot_matches(
                    res_snap[:prefix_len], at_snap[: len(pe[8])], pe[7], pe[8]
                ) and _snapshot_matches(
                    parent.residues, parent.atom_types, pe[7], pe[8]
                ):
                    tail = res_snap[prefix_len:]
                    new_termini = [
                        (k, v)
                        for k, v in co.termini_only_atoms.items()
                        if v and parent_co.termini_only_atoms.get(k) != v
                    ]
                    if not tail and not new_termini:
                        return (*pe[:7], res_snap, at_snap, pe[9])
                    element = {a.name: a.element for a in at_snap}
                    neighbors, end_atoms, ports = dict(pe[0]), dict(pe[1]), dict(pe[2])
                    elements, aliases, equivalence = (
                        dict(pe[4]),
                        dict(pe[5]),
                        dict(pe[6]),
                    )
                    cn, ce, ca = set(), set(), set()
                    touched = _ingest_residues(
                        tail,
                        element,
                        neighbors,
                        end_atoms,
                        ports,
                        elements,
                        aliases,
                        equivalence,
                        cn,
                        ce,
                        ca,
                    )
                    _apply_termini_and_aliases(
                        co,
                        new_termini,
                        touched,
                        neighbors,
                        end_atoms,
                        elements,
                        aliases,
                        equivalence,
                        cn,
                        ce,
                    )
                    return (
                        neighbors,
                        end_atoms,
                        ports,
                        pe[3],
                        elements,
                        aliases,
                        equivalence,
                        res_snap,
                        at_snap,
                        _build_component_lookups(neighbors, end_atoms, elements),
                    )

    element = {a.name: a.element for a in at_snap}
    neighbors, end_atoms, ports, elements, aliases, equivalence = (
        {},
        {},
        {},
        {},
        {},
        {},
    )
    _ingest_residues(
        res_snap, element, neighbors, end_atoms, ports, elements, aliases, equivalence
    )
    _apply_termini_and_aliases(
        co,
        co.termini_only_atoms.items(),
        None,
        neighbors,
        end_atoms,
        elements,
        aliases,
        equivalence,
    )
    residue_aliases = {alias.name3: alias.read_as for alias in database.name3_aliases}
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
        _build_component_lookups(neighbors, end_atoms, elements),
    )


def _terminal_chemistry(database, co):
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    default_co = CanonicalOrdering.from_chemdb(database)
    is_default = co is None or co is default_co
    effective_co = default_co if is_default else co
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
    if not custom:
        return struc.BondList(len(template))
    return struc.connect_via_residue_names(
        template, inter_residue=False, custom_bond_dict=custom
    )


def _lookup_terminal_chemistry(database, co):
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    default_co = CanonicalOrdering.from_chemdb(database)
    is_default_co = co is None or co is default_co
    effective_co = default_co if is_default_co else co
    owners = (database,) if is_default_co else (database, co)
    entry = _TERMINAL_CHEMISTRY.get_or_create_many(
        owners,
        (),
        lambda: _terminal_chemistry_state(
            database, effective_co, is_default_co=is_default_co
        ),
    )
    if not _snapshot_matches(
        database.residues, database.atom_types, entry[7], entry[8]
    ):
        entry = _terminal_chemistry_state(
            database, effective_co, is_default_co=is_default_co
        )
    return (*entry[:5], entry[9])


def _with_stated_termini(structure, database, co=None, *, bonds=None):  # noqa: C901
    """Fill missing hydrogen bonds and preserve stated terminal chemistry."""
    parents, terminal_atoms, ports, residue_aliases, elements, lookups = (
        _lookup_terminal_chemistry(database, co)
    )
    terminal_by_comp, all_terminal_names, elems_by_comp, single_h_parent = lookups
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
        bound[bond_arr[:, 0]] = True
        bound[bond_arr[:, 1]] = True

    unbound_idx = np.flatnonzero(~bound)
    unbound_h_idx = np.empty(0, dtype=np.intp)
    if len(unbound_idx):
        ub_elems = template.element[unbound_idx]
        ub_h = (
            (ub_elems == "H")
            | (ub_elems == "D")
            | (ub_elems == "h")
            | (ub_elems == "d")
        )
        if ub_h.any():
            unbound_h_idx = unbound_idx[ub_h]
    has_unbound_h = len(unbound_h_idx) > 0

    term_hits = (
        np.flatnonzero(np.isin(template.atom_name, all_terminal_names))
        if len(all_terminal_names)
        else np.empty(0, dtype=np.intp)
    )
    has_explicit_cat = EXPLICIT_TERMINI in template.get_annotation_categories()
    if not len(term_hits) and not has_unbound_h and not has_explicit_cat:
        return structure

    term_res_set = (
        set((np.searchsorted(bounds, term_hits, side="right") - 1).tolist())
        if len(term_hits)
        else set()
    )
    ub_by_res: dict[int, list[int]] = {}
    if has_unbound_h:
        ub_res = (np.searchsorted(bounds, unbound_h_idx, side="right") - 1).tolist()
        for r_idx, a_idx in zip(ub_res, unbound_h_idx.tolist()):
            ub_by_res.setdefault(r_idx, []).append(a_idx)

    aname_list = template.atom_name.tolist()
    elem_list = template.element.tolist()
    rname_list = template.res_name[bounds[:-1]].tolist()
    bounds_list = bounds.tolist()

    work = []
    any_term = False
    for r in sorted(term_res_set | ub_by_res.keys()):
        begin, end = bounds_list[r], bounds_list[r + 1]
        res_name = rname_list[r]
        component = residue_aliases.get(res_name, res_name)
        has_term = False
        if r in term_res_set:
            term_names = terminal_by_comp.get(component)
            if term_names:
                for i in range(begin, end):
                    if aname_list[i] in term_names:
                        has_term = True
                        break
        ub_list = ub_by_res.get(r)
        if has_term or ub_list:
            work.append((begin, end, component, has_term, ub_list))
            if has_term:
                any_term = True

    if not work and not has_explicit_cat:
        return structure

    flags = np.zeros(n_atoms, dtype=np.uint8)
    added_bonds = []
    adj: dict[int, list[tuple[int, int]]] = {}
    if any_term and len(bond_arr):
        term_mask = np.zeros(n_atoms, dtype=bool)
        for begin, end, _, has_term, _ in work:
            if has_term:
                term_mask[begin:end] = True
        keep = term_mask[bond_arr[:, 0]] | term_mask[bond_arr[:, 1]]
        for a, b, bt in bond_arr[keep].tolist():
            if term_mask[a]:
                adj.setdefault(a, []).append((b, bt))
            if term_mask[b]:
                adj.setdefault(b, []).append((a, bt))

    inferred_nbrs: dict[int, list[int]] = {}
    if has_unbound_h and _custom_bond_dict(template):
        unbound_h_set = set(unbound_h_idx.tolist())
        inf_arr = _inferred_residue_bonds(template).as_array()
        if len(inf_arr):
            ub_mask = np.zeros(n_atoms, dtype=bool)
            ub_mask[unbound_h_idx] = True
            hit = ub_mask[inf_arr[:, 0]] | ub_mask[inf_arr[:, 1]]
            for a, b, _ in inf_arr[hit].tolist():
                if a in unbound_h_set:
                    inferred_nbrs.setdefault(a, []).append(b)
                if b in unbound_h_set:
                    inferred_nbrs.setdefault(b, []).append(a)

    coord_arr = template.coord
    coord_type = int(struc.BondType.COORDINATION)
    single_bond = struc.BondType.SINGLE

    for begin, end, component, has_term, ub_list in work:
        atoms = {aname_list[i]: i for i in range(begin, end)}
        c_elems = elems_by_comp.get(component, {})
        if not has_term:
            c_h_par = single_h_parent.get(component)
            if len(atoms) < end - begin:
                ub_set = set(ub_list)
                iter_ub = [idx for idx in atoms.values() if idx in ub_set]
            else:
                iter_ub = ub_list
            for index in iter_ub:
                name = aname_list[index]
                if inferred_nbrs and index in inferred_nbrs:
                    if "H" not in c_elems.get(name, ()):
                        continue
                    nbrs = inferred_nbrs[index]
                    if len(nbrs) == 1:
                        nb = nbrs[0]
                        if (
                            begin <= nb < end
                            and atoms.get(aname_list[nb]) == nb
                            and elem_list[nb].upper() in c_elems.get(aname_list[nb], ())
                        ):
                            added_bonds.append((index, nb, single_bond))
                elif c_h_par is not None:
                    pname = c_h_par.get(name)
                    if pname is not None:
                        cand = atoms.get(pname)
                        if cand is not None and elem_list[cand].upper() in c_elems.get(
                            pname, ()
                        ):
                            added_bonds.append((index, cand, single_bond))
            continue

        ub_set = set(ub_list) if ub_list else ()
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
            if not terminal and not is_unbound:
                continue
            if kind not in c_elems.get(name, ()):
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
        if stated:
            for side in (1, 2):
                parent = atoms.get(ports.get((component, side)))
                if not stated & side or parent is None:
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
