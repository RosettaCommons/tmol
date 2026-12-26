"""Preserve terminal chemistry stated by atoms, independently of gap geometry."""

from collections import Counter

import biotite.structure as struc
import numpy as np
from atomworks.constants import METAL_ELEMENTS

from tmol_core.io.atom_array import EXPLICIT_TERMINI
from tmol_core.weak_identity_cache import WeakIdentityLRU

_TERMINAL_CHEMISTRY = WeakIdentityLRU()
_CONNECTION_HYDROGEN_CAPACITIES = WeakIdentityLRU()
_NONCOVALENT_NEIGHBORS = {*METAL_ELEMENTS, "H", "D"}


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
    # Guard against post-derivation in-place mutation of parent's residue/atom lists.
    if not all(a is b for a, b in zip(database.residues[:prefix_len], parent.residues)):
        return None, None
    if not all(
        a is b
        for a, b in zip(
            database.atom_types[: len(parent.atom_types)], parent.atom_types
        )
    ):
        return None, None
    # Guard against appended atom types shadowing parent atom types by name.
    if len(database.atom_types) > len(parent.atom_types):
        parent_at_names = {a.name for a in parent.atom_types}
        if any(
            a.name in parent_at_names
            for a in database.atom_types[len(parent.atom_types) :]
        ):
            return None, None
    # Guard against appended residues shadowing parent residue names or base_names.
    tail = database.residues[prefix_len:]
    if tail:
        parent_names = {r.name for r in parent.residues}
        parent_base_names = {r.base_name for r in parent.residues}
        if any(
            r.name in parent_names or r.base_name in parent_base_names for r in tail
        ):
            return None, None
    return parent, prefix_len


def _connection_hydrogen_capacities_state(database):
    """Compute ``(capacity, connections, classes, res_snap, at_snap)`` incrementally."""
    res_snap = tuple(database.residues)
    at_snap = tuple(database.atom_types)
    parent, prefix_len = _parent_prefix(database)
    if parent is not None:
        (
            parent_capacity,
            parent_connections,
            parent_classes,
            p_res_snap,
            p_at_snap,
        ) = _CONNECTION_HYDROGEN_CAPACITIES.get_or_create(
            parent, (), lambda: _connection_hydrogen_capacities_state(parent)
        )
        if _snapshot_matches(
            res_snap[:prefix_len], at_snap[: len(p_at_snap)], p_res_snap, p_at_snap
        ) and _snapshot_matches(
            parent.residues, parent.atom_types, p_res_snap, p_at_snap
        ):
            tail = res_snap[prefix_len:]
            if not tail:
                return (
                    parent_capacity,
                    parent_connections,
                    parent_classes,
                    res_snap,
                    at_snap,
                )
            tail_connections = {
                (r.io_equiv_class, c.atom)
                for r in tail
                for c in r.connections
                if c.name in ("up", "down")
            }
            brand_new = tail_connections - parent_connections
            # If a new connection atom is declared on an existing class, parent
            # forms of that class may already carry H on that atom; recompute fully.
            if not any(cls in parent_classes for cls, _ in brand_new):
                connections = (
                    parent_connections | brand_new if brand_new else parent_connections
                )
                parent_conn_classes = {cls for cls, _ in connections}
                tail_classes = {r.io_equiv_class for r in tail}
                if not brand_new and tail_classes.isdisjoint(parent_conn_classes):
                    return (
                        parent_capacity,
                        parent_connections,
                        parent_classes | tail_classes,
                        res_snap,
                        at_snap,
                    )
                element = {a.name: a.element.upper() for a in at_snap}
                capacity = dict(parent_capacity)
                _accumulate_hydrogen_capacities(
                    tail, element, connections, capacity, parent_conn_classes
                )
                return (
                    capacity,
                    connections,
                    parent_classes | tail_classes,
                    res_snap,
                    at_snap,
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
    return capacity, connections, classes, res_snap, at_snap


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
                capacity[key] = (
                    max(capacity[key], counts[atom.name])
                    if key in capacity
                    else counts[atom.name]
                )


def _connection_hydrogen_capacities(database):
    """Maximum H count on each polymer connection atom across all database forms."""
    return _connection_hydrogen_capacities_state(database)[0]


def _validate_connection_hydrogens(structure, database):
    """Reject stated terminal H that no available residue form can retain.

    An aldehyde hydrogen on the backbone carbon must not silently become OXT.
    Hydrogen names are irrelevant; supplied covalent bonds establish the parent.
    """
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
    aliases = {a.name3: a.read_as for a in database.name3_aliases}
    bonds = template.bonds.as_array()
    bonds = bonds[bonds[:, 2] != struc.BondType.COORDINATION, :2]
    parents = np.r_[bonds[is_h[bonds[:, 1]], 0], bonds[is_h[bonds[:, 0]], 1]]
    for parent, count in Counter(parents.tolist()).items():
        name = str(template.res_name[parent])
        atom = str(template.atom_name[parent])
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


def _apply_tail_aliases(
    touched,
    aliases,
    neighbors,
    elements,
    end_atoms,
    copied_neighbors,
    copied_elements,
):
    for key in touched:
        alternatives = aliases.get(key)
        if not alternatives:
            continue
        component, _ = key
        src_nbrs = neighbors.get(key)
        src_elems = elements[key]
        src_end = end_atoms[key]
        for alt in alternatives:
            alt_key = (component, alt)
            if src_nbrs is not None:
                _cow_update(neighbors, copied_neighbors, alt_key, src_nbrs)
            _cow_update(elements, copied_elements, alt_key, src_elems)
            end_atoms[alt_key] = end_atoms.get(alt_key, 0) | src_end


def _terminal_names_by_component(end_atoms):
    by_comp: dict[str, set[str]] = {}
    for (component, name), side in end_atoms.items():
        if side:
            by_comp.setdefault(component, set()).add(name)
    return {comp: frozenset(names) for comp, names in by_comp.items()}


def _terminal_chemistry_incremental(database, co, parent, parent_co, prefix_len):
    res_snap = tuple(database.residues)
    at_snap = tuple(database.atom_types)
    (
        p_neighbors,
        p_end_atoms,
        p_ports,
        p_residue_aliases,
        p_elements,
        p_aliases,
        p_equivalence,
        p_res_snap,
        p_at_snap,
        p_terminal_by_comp,
    ) = _TERMINAL_CHEMISTRY.get_or_create_many(
        (parent,),
        (),
        lambda: _terminal_chemistry_state(parent, parent_co, is_default_co=True),
    )
    if not (
        _snapshot_matches(
            res_snap[:prefix_len], at_snap[: len(p_at_snap)], p_res_snap, p_at_snap
        )
        and _snapshot_matches(parent.residues, parent.atom_types, p_res_snap, p_at_snap)
    ):
        return _terminal_chemistry_full(database, co)
    tail = res_snap[prefix_len:]
    new_termini = [
        (k, v)
        for k, v in co.termini_only_atoms.items()
        if v and parent_co.termini_only_atoms.get(k) != v
    ]
    if not tail and not new_termini:
        return (
            p_neighbors,
            p_end_atoms,
            p_ports,
            p_residue_aliases,
            p_elements,
            p_aliases,
            p_equivalence,
            res_snap,
            at_snap,
            p_terminal_by_comp,
        )
    element = {a.name: a.element for a in at_snap}
    neighbors, end_atoms, ports = dict(p_neighbors), dict(p_end_atoms), dict(p_ports)
    elements, aliases, equivalence = (
        dict(p_elements),
        dict(p_aliases),
        dict(p_equivalence),
    )
    copied_neighbors, copied_elements, copied_aliases = set(), set(), set()
    touched = set()

    for residue in tail:
        component = residue.io_equiv_class
        equivalence[residue.base_name] = component
        for atom in residue.atoms:
            key = (component, atom.name)
            if _cow_add(elements, copied_elements, key, element[atom.atom_type]):
                end_atoms.setdefault(key, 0)
                touched.add(key)
        for alias in residue.atom_aliases:
            key = (component, alias.name)
            if _cow_add(aliases, copied_aliases, key, alias.alt_name):
                touched.add(key)
        for a, b, *_ in residue.bonds:
            for src, dst in ((a, b), (b, a)):
                key = (component, src)
                if _cow_add(neighbors, copied_neighbors, key, dst):
                    touched.add(key)
        for connection in residue.connections:
            if connection.name in ("down", "up"):
                ports[component, 1 if connection.name == "down" else 2] = (
                    connection.atom
                )

    for (base, patch), atoms in new_termini:
        side = int(patch in co.down_termini_patches) + 2 * int(
            patch in co.up_termini_patches
        )
        comp = equivalence[base]
        for atom in atoms:
            key = (comp, atom)
            end_atoms[key] = end_atoms.get(key, 0) | side
            touched.add(key)

    _apply_tail_aliases(
        touched,
        aliases,
        neighbors,
        elements,
        end_atoms,
        copied_neighbors,
        copied_elements,
    )

    return (
        neighbors,
        end_atoms,
        ports,
        p_residue_aliases,
        elements,
        aliases,
        equivalence,
        res_snap,
        at_snap,
        _terminal_names_by_component(end_atoms),
    )


def _terminal_chemistry_full(database, co):
    res_snap = tuple(database.residues)
    at_snap = tuple(database.atom_types)
    element = {a.name: a.element for a in at_snap}
    neighbors, aliases, ports = {}, {}, {}
    elements = {}
    equivalence = {}
    for residue in res_snap:
        component = residue.io_equiv_class
        equivalence[residue.base_name] = component
        names = {a.name: element[a.atom_type] for a in residue.atoms}
        for name, kind in names.items():
            elements.setdefault((component, name), set()).add(kind)
        for alias in residue.atom_aliases:
            aliases.setdefault((component, alias.name), set()).add(alias.alt_name)
        for a, b, *_ in residue.bonds:
            neighbors.setdefault((component, a), set()).add(b)
            neighbors.setdefault((component, b), set()).add(a)
        for connection in residue.connections:
            if connection.name in ("down", "up"):
                ports[component, 1 if connection.name == "down" else 2] = (
                    connection.atom
                )
    end_atoms = {key: 0 for key in elements}
    for (base, patch), atoms in co.termini_only_atoms.items():
        side = int(patch in co.down_termini_patches) + 2 * int(
            patch in co.up_termini_patches
        )
        for atom in atoms:
            end_atoms[equivalence[base], atom] = (
                end_atoms.get((equivalence[base], atom), 0) | side
            )
    for (component, name), alternatives in aliases.items():
        for alias in alternatives:
            if (component, name) in neighbors:
                neighbors.setdefault((component, alias), set()).update(
                    neighbors[component, name]
                )
            elements.setdefault((component, alias), set()).update(
                elements[component, name]
            )
            end_atoms[component, alias] = (
                end_atoms.get((component, alias), 0) | end_atoms[component, name]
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
        _terminal_names_by_component(end_atoms),
    )


def _terminal_chemistry_state(database, co, *, is_default_co: bool):
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    if co is None:
        co = CanonicalOrdering.from_chemdb(database)
        is_default_co = True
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
                return _terminal_chemistry_incremental(
                    database, co, parent, parent_co, prefix_len
                )
    return _terminal_chemistry_full(database, co)


def _terminal_chemistry(database, co):
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    default_co = CanonicalOrdering.from_chemdb(database)
    is_default = co is None or co is default_co
    effective_co = default_co if is_default else co
    return _terminal_chemistry_state(database, effective_co, is_default_co=is_default)[
        :5
    ]


def _inferred_residue_bonds(template):
    """Use source component definitions before generated database hydrogen names."""
    custom = {
        name: {
            (str(entry.atom_name[i]), str(entry.atom_name[j])): int(kind)
            for i, j, kind in entry.bonds.as_array()
        }
        for name, entry in getattr(template, "_custom_ccd_registry", {}).items()
        if entry.bonds is not None
    }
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


def _with_stated_termini(structure, database, co=None):  # noqa: C901
    """Fill missing hydrogen bonds and preserve stated terminal chemistry.

    A terminal atom's element and bonded parent must match the database. Source
    component definitions and supplied bonds override generated hydrogen names.
    Terminal-only atoms state a closed polymer connection even at a short gap.
    An existing covalent bond through that connection is an input contradiction.
    Neither atom names nor coordinates change.
    """
    parents, terminal_atoms, ports, residue_aliases, elements, terminal_by_comp = (
        _lookup_terminal_chemistry(database, co)
    )
    template = (
        structure[0] if isinstance(structure, struc.AtomArrayStack) else structure
    )
    bounds = struc.get_residue_starts(template, add_exclusive_stop=True)
    bonds = template.bonds
    if bonds is None:
        bonds = _inferred_residue_bonds(template)
    all_bonds, all_bond_types = bonds.get_all_bonds()
    bound = (all_bonds >= 0).any(axis=1)
    flags = np.zeros(len(template), dtype=np.uint8)
    added_bonds = []
    elem_list = [e.upper() for e in template.element.tolist()]
    res_names = template.res_name.tolist()
    atom_names = template.atom_name.tolist()
    is_h_elem = np.fromiter(
        (e in ("H", "D") for e in elem_list), dtype=bool, count=len(elem_list)
    )
    unbound_h = ~bound & is_h_elem
    has_unbound_h = bool(unbound_h.any())
    inferred_bonds = (
        _inferred_residue_bonds(template).get_all_bonds()[0]
        if has_unbound_h
        else all_bonds
    )
    bound_list = bound.tolist() if has_unbound_h else None
    unbound_h_list = unbound_h.tolist() if has_unbound_h else None
    inferred_list = inferred_bonds.tolist() if has_unbound_h else None
    all_bonds_list = None
    all_types_list = None
    resolved = None
    metal_set = frozenset(METAL_ELEMENTS)
    noncovalent_set = frozenset(_NONCOVALENT_NEIGHBORS)
    coord_type = int(struc.BondType.COORDINATION)
    single_bond = struc.BondType.SINGLE

    for begin, end in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        res_name = res_names[begin]
        component = residue_aliases.get(res_name, res_name)
        term_names = terminal_by_comp.get(component)
        has_term = False
        has_res_unbound = False
        if term_names:
            for i in range(begin, end):
                if atom_names[i] in term_names:
                    has_term = True
                    break
                if has_unbound_h and unbound_h_list[i]:
                    has_res_unbound = True
        elif has_unbound_h:
            for i in range(begin, end):
                if unbound_h_list[i]:
                    has_res_unbound = True
                    break
        if not has_term and not has_res_unbound:
            continue

        # Fast path: residue has only non-terminal unbound hydrogens.
        if not has_term:
            atoms = {atom_names[i]: i for i in range(begin, end)}
            for name, index in atoms.items():
                if not unbound_h_list[index]:
                    continue
                if "H" not in elements.get((component, name), ()):
                    continue
                neighbors = [nb for nb in inferred_list[index] if nb >= 0]
                if not neighbors:
                    candidates = parents.get((component, name), ())
                    if len(candidates) == 1:
                        cand = atoms.get(next(iter(candidates)))
                        if cand is not None and elem_list[cand] in elements.get(
                            (component, atom_names[cand]), ()
                        ):
                            neighbors = [cand]
                if len(neighbors) == 1:
                    nb = neighbors[0]
                    if (
                        begin <= nb < end
                        and atoms.get(atom_names[nb]) == nb
                        and elem_list[nb]
                        in elements.get((component, atom_names[nb]), ())
                    ):
                        added_bonds.append((index, nb, single_bond))
            continue

        if resolved is None:
            resolved = np.isfinite(template.coord).all(axis=-1).tolist()
        if all_bonds_list is None:
            all_bonds_list = all_bonds.tolist()
            all_types_list = all_bond_types.tolist()
        atoms = {atom_names[i]: i for i in range(begin, end)}
        stated = 0
        valid_parents = {
            i
            for n, i in atoms.items()
            if elem_list[i] in elements.get((component, n), ())
        }
        for name, index in atoms.items():
            raw_kind = elem_list[index]
            kind = "H" if raw_kind == "D" else raw_kind
            terminal = terminal_atoms.get((component, name), 0)
            is_unbound = has_unbound_h and kind == "H" and not bound_list[index]
            if not terminal and not is_unbound:
                continue
            if kind not in elements.get((component, name), ()):
                continue
            candidates = parents.get((component, name), ())
            expected = {atoms[n] for n in candidates if n in atoms} & valid_parents
            if is_unbound:
                neighbors = [nb for nb in inferred_list[index] if nb >= 0]
                if not neighbors and len(candidates) == 1:
                    neighbors = list(expected)
                if len(neighbors) == 1 and neighbors[0] in valid_parents:
                    added_bonds.append((index, neighbors[0], single_bond))
            else:
                neighbors = [
                    nb
                    for nb, bt in zip(all_bonds_list[index], all_types_list[index])
                    if nb >= 0 and bt != coord_type and elem_list[nb] not in metal_set
                ]
            if kind != "H":
                neighbors = [n for n in neighbors if elem_list[n] not in ("H", "D")]
            if resolved[index] and set(neighbors) <= expected:
                stated |= terminal
        flags[begin:end] = stated
        if stated:
            for side in (1, 2):
                parent = atoms.get(ports.get((component, side)))
                if not stated & side or parent is None:
                    continue
                for neighbor, kind in zip(
                    all_bonds_list[parent], all_types_list[parent]
                ):
                    if neighbor < 0:
                        continue
                    if (
                        not begin <= neighbor < end
                        and kind != coord_type
                        and elem_list[neighbor] not in noncovalent_set
                    ):
                        raise ValueError(
                            "Stated terminus conflicts with a covalent connection: "
                            f"{template.chain_id[parent]}:{template.res_id[parent]}:"
                            f"{component}/{template.atom_name[parent]} -- "
                            f"{template.chain_id[neighbor]}:{template.res_id[neighbor]}:"
                            f"{template.res_name[neighbor]}/{template.atom_name[neighbor]}"
                        )
    if (
        not added_bonds
        and not flags.any()
        and EXPLICIT_TERMINI not in template.get_annotation_categories()
    ):
        return structure
    result = structure.copy()
    if added_bonds:
        result.bonds = bonds.merge(
            struc.BondList(len(template), np.asarray(added_bonds))
        )
    elif template.bonds is None:
        result.bonds = bonds
    result.set_annotation(EXPLICIT_TERMINI, flags)
    return result
