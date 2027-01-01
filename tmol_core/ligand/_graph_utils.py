"""Shared bond-graph, internal-coordinate, and chemistry-table helpers."""

from __future__ import annotations

from collections import deque
from typing import Mapping, Sequence

import numpy as np
from rdkit import Chem

from tmol_core.chemical import Icoor
from tmol_core.chemical.icoor_tree import _icoor_geometry_from_coords

_HYDROGEN_ELEMENTS = ("H", "D")
_RDKIT_BOND_NAMES = {
    Chem.BondType.SINGLE: "SINGLE",
    Chem.BondType.DOUBLE: "DOUBLE",
    Chem.BondType.TRIPLE: "TRIPLE",
    Chem.BondType.AROMATIC: "AROMATIC",
}


def _residue_types(residue) -> dict[str, str]:
    """Map atom name to atom type for a residue type."""
    return {a.name: a.atom_type for a in residue.atoms}


def _component(adjacency, start, blocked=None) -> set:
    """Return the connected component containing ``start`` without crossing ``blocked``."""
    seen, stack = set(), [start]
    while stack:
        atom = stack.pop()
        if atom != blocked and atom not in seen:
            seen.add(atom)
            stack.extend(adjacency[atom])
    return seen


def _bond_adjacency(
    bonds: Sequence[tuple],
    atom_names: Sequence[str] | None = None,
    *,
    as_set: bool = False,
) -> dict:
    """Build an undirected adjacency map from residue bond tuples."""
    container = set if as_set else list
    add = set.add if as_set else list.append
    adj = {} if atom_names is None else {name: container() for name in atom_names}
    for bond in bonds:
        a, b = bond[0], bond[1]
        if atom_names is None:
            if a not in adj:
                adj[a] = container()
            if b not in adj:
                adj[b] = container()
        add(adj[a], b)
        add(adj[b], a)
    return adj


def _shortest_path(adj: Mapping[str, Sequence[str] | set[str]], start: str, end: str):
    """Return the shortest node path from ``start`` to ``end``, or None."""
    if start == end:
        return (start,)
    seen = {start}
    queue = deque([(start, (start,))])
    while queue:
        node, path = queue.popleft()
        for nbr in sorted(adj.get(node, ())):
            if nbr == end:
                return path + (nbr,)
            if nbr not in seen:
                seen.add(nbr)
                queue.append((nbr, path + (nbr,)))
    return None


def _icoors_from_coords(
    order: Sequence[str],
    parent: Mapping[str, str],
    grandparents: Mapping[str, tuple[str, str]],
    coords: Mapping[str, np.ndarray],
) -> list[Icoor]:
    """Build ``Icoor`` records for named atoms from 3D coordinates."""
    index = {name: i for i, name in enumerate(order)}
    positions = np.array([coords[name] for name in order])
    parent_idx = {i: index[parent[name]] for i, name in enumerate(order)}
    gp_idx = {
        i: (index[grandparents[name][0]], index[grandparents[name][1]])
        for i, name in enumerate(order)
    }
    geometry = _icoor_geometry_from_coords(
        positions, list(range(len(order))), parent_idx, gp_idx
    )
    return [
        Icoor(
            name=name,
            phi=phi,
            theta=theta,
            d=d,
            parent=parent[name],
            grand_parent=grandparents[name][0],
            great_grand_parent=grandparents[name][1],
        )
        for name, (d, theta, phi) in zip(order, geometry.tolist())
    ]


def _reserve_chi_name(taken: set[str]) -> str:
    """Reserve the first free chi across patches that may apply together."""
    number = 1
    while f"chi{number}" in taken:
        number += 1
    name = f"chi{number}"
    taken.add(name)
    return name


def _atom_type_elements(chemdb) -> dict[str, str]:
    """Map atom type name to element symbol for a chemical database."""
    return {at.name: at.element for at in chemdb.atom_types}


def _rdkit_bond_type_name(bond: Chem.Bond) -> str:
    """Map an RDKit bond to a TMol bond-order string."""
    bt = bond.GetBondType()
    if bt in _RDKIT_BOND_NAMES:
        return _RDKIT_BOND_NAMES[bt]
    return "AROMATIC" if bond.GetIsAromatic() else "SINGLE"
