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


def _connection_hydrogen_capacities(database):
    """Maximum H count on each polymer connection atom across all database forms."""
    element = {a.name: a.element.upper() for a in database.atom_types}
    connections = {
        (r.io_equiv_class, c.atom)
        for r in database.residues
        for c in r.connections
        if c.name in ("up", "down")
    }
    capacity = {}
    for residue in database.residues:
        hydrogens = {
            a.name for a in residue.atoms if element[a.atom_type] in ("H", "D")
        }
        counts = Counter(
            parent
            for a, b, *_ in residue.bonds
            for parent, hydrogen in ((a, b), (b, a))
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
    return capacity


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
    capacities = _CONNECTION_HYDROGEN_CAPACITIES.get_or_create(
        database, (), lambda: _connection_hydrogen_capacities(database)
    )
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


def _terminal_chemistry(database, co):
    if co is None:
        from tmol_core.io.canonical_ordering import CanonicalOrdering

        co = CanonicalOrdering.from_chemdb(database)
    element = {a.name: a.element for a in database.atom_types}
    neighbors, aliases, ports = {}, {}, {}
    elements = {}
    equivalence = {}
    for residue in database.residues:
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
    return neighbors, end_atoms, ports, residue_aliases, elements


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


def _with_stated_termini(structure, database, co=None):
    """Fill missing hydrogen bonds and preserve stated terminal chemistry.

    A terminal atom's element and bonded parent must match the database. Source
    component definitions and supplied bonds override generated hydrogen names.
    Terminal-only atoms state a closed polymer connection even at a short gap.
    An existing covalent bond through that connection is an input contradiction.
    Neither atom names nor coordinates change.
    """
    owners = (database,) if co is None else (database, co)
    parents, terminal_atoms, ports, residue_aliases, elements = (
        _TERMINAL_CHEMISTRY.get_or_create_many(
            owners, (), lambda: _terminal_chemistry(database, co)
        )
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
    resolved = np.isfinite(template.coord).all(axis=-1).tolist()
    added_bonds = []
    elem_list = [str(e).upper() for e in template.element]
    res_names = template.res_name.tolist()
    atom_names = template.atom_name.tolist()
    is_h_elem = np.fromiter(
        (e in ("H", "D") for e in elem_list), dtype=bool, count=len(elem_list)
    )
    inferred_bonds = (
        _inferred_residue_bonds(template).get_all_bonds()[0]
        if np.any(~bound & is_h_elem)
        else all_bonds
    )
    bound_list = bound.tolist()
    metal_set = frozenset(METAL_ELEMENTS)
    noncovalent_set = frozenset(_NONCOVALENT_NEIGHBORS)
    coord_type = int(struc.BondType.COORDINATION)
    all_bonds_list = all_bonds.tolist()
    all_types_list = all_bond_types.tolist()
    inferred_list = (
        inferred_bonds.tolist() if inferred_bonds is not all_bonds else all_bonds_list
    )

    for begin, end in zip(bounds[:-1], bounds[1:]):
        res_name = res_names[begin]
        component = residue_aliases.get(res_name, res_name)
        atoms = {atom_names[i]: i for i in range(begin, end)}
        stated = 0
        valid_parents = {
            i
            for n, i in atoms.items()
            if elem_list[i] in elements.get((component, n), ())
        }
        for name, index in atoms.items():
            candidates = parents.get((component, name), ())
            raw_kind = elem_list[index]
            kind = "H" if raw_kind == "D" else raw_kind
            terminal = terminal_atoms.get((component, name), 0)
            if kind not in elements.get((component, name), ()) or (
                not terminal and not (kind == "H" and not bound_list[index])
            ):
                continue
            expected = {atoms[n] for n in candidates if n in atoms} & valid_parents
            if kind == "H" and not bound_list[index]:
                neighbors = [nb for nb in inferred_list[index] if nb >= 0]
                if not neighbors and len(candidates) == 1:
                    neighbors = list(expected)
                if len(neighbors) == 1 and neighbors[0] in valid_parents:
                    added_bonds.append((index, neighbors[0], struc.BondType.SINGLE))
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
        for side in (1, 2):
            parent = atoms.get(ports.get((component, side)))
            if not stated & side or parent is None:
                continue
            for neighbor, kind in zip(all_bonds_list[parent], all_types_list[parent]):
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
