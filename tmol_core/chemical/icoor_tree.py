"""Atom trees and Rosetta-convention internal coordinates for building residue types."""

import math
from collections import deque
from collections.abc import Iterable, Sequence

import numpy as np


def _vertex_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """The angle at vertex ``b``, in radians."""
    bx, by, bz = float(b[0]), float(b[1]), float(b[2])
    bax, bay, baz = float(a[0]) - bx, float(a[1]) - by, float(a[2]) - bz
    bcx, bcy, bcz = float(c[0]) - bx, float(c[1]) - by, float(c[2]) - bz
    dot = bax * bcx + bay * bcy + baz * bcz
    cx = bay * bcz - baz * bcy
    cy = baz * bcx - bax * bcz
    cz = bax * bcy - bay * bcx
    cross = math.sqrt(cx * cx + cy * cy + cz * cz)
    # Keep the right-angle placeholder for coincident atoms without biasing
    # linear bonds or losing bends whose cosine rounds to -1 in float32.
    return math.pi / 2 if dot == cross == 0.0 else math.atan2(cross, dot)


def _signed_dihedral_angle(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    d: Sequence[float],
) -> float:
    """The dihedral ``a-b-c-d`` in radians, signed opposite to IUPAC's."""
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    bx, by, bz = float(b[0]), float(b[1]), float(b[2])
    cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
    dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
    b1x, b1y, b1z = bx - ax, by - ay, bz - az
    b2x, b2y, b2z = cx - bx, cy - by, cz - bz
    b3x, b3y, b3z = dx - cx, dy - cy, dz - cz
    n1x = b1y * b2z - b1z * b2y
    n1y = b1z * b2x - b1x * b2z
    n1z = b1x * b2y - b1y * b2x
    n2x = b2y * b3z - b2z * b3y
    n2y = b2z * b3x - b2x * b3z
    n2z = b2x * b3y - b2y * b3x
    inv1 = 1.0 / (math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z) + 1e-12)
    inv2 = 1.0 / (math.sqrt(n2x * n2x + n2y * n2y + n2z * n2z) + 1e-12)
    invb = 1.0 / (math.sqrt(b2x * b2x + b2y * b2y + b2z * b2z) + 1e-12)
    n1x, n1y, n1z = n1x * inv1, n1y * inv1, n1z * inv1
    n2x, n2y, n2z = n2x * inv2, n2y * inv2, n2z * inv2
    u2x, u2y, u2z = b2x * invb, b2y * invb, b2z * invb
    m1x = n1y * u2z - n1z * u2y
    m1y = n1z * u2x - n1x * u2z
    m1z = n1x * u2y - n1y * u2x
    y = m1x * n2x + m1y * n2y + m1z * n2z
    x = n1x * n2x + n1y * n2y + n1z * n2z
    return 0.0 if x == 0.0 and y == 0.0 else math.atan2(y, x)


def _icoor_geometry_from_coords(
    coords: np.ndarray,
    order: list[int],
    parent: dict[int, int],
    grandparents: dict[int, tuple[int, int]],
) -> np.ndarray:
    """Measure ``(d, theta, phi)`` in tree order. The root is zero, the second
    atom has ``theta = pi``, and dihedrals start at the fourth atom."""
    xyz = np.asarray(coords, dtype=np.float64).tolist()
    rows = []
    for position, index in enumerate(order):
        atom = xyz[index]
        par = xyz[parent[index]]
        gp_i, ggp_i = grandparents[index]
        if position >= 1:
            dx = atom[0] - par[0]
            dy = atom[1] - par[1]
            dz = atom[2] - par[2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
        else:
            d = 0.0
        theta = (
            math.pi - _vertex_angle(atom, par, xyz[gp_i])
            if position >= 2
            else (math.pi if position else 0.0)
        )
        if position >= 3:
            dih = _signed_dihedral_angle(atom, par, xyz[gp_i], xyz[ggp_i])
            phi = 0.0 if dih == 0.0 else -dih
        else:
            phi = 0.0
        rows.append((d, theta, phi))
    return np.asarray(rows, dtype=np.float64).reshape(len(order), 3)


def _build_atom_tree(
    n_atoms: int,
    bonds: Iterable[tuple[int, int]],
    is_heavy: Sequence[bool],
    root: int,
    frame_excluded_indices: Iterable[int] = (),
) -> tuple[list[int], dict[int, int], dict[int, tuple[int, int]]]:
    """``(order, parent, grandparents)``: heavy atoms breadth-first from ``root``, then
    hydrogens; siblings stand in for missing ancestors, frame-excluded atoms go last.
    """
    adjacency: dict[int, list[int]] = {i: [] for i in range(n_atoms)}
    for i, j in bonds:
        adjacency[int(i)].append(int(j))
        adjacency[int(j)].append(int(i))

    visited = [False] * n_atoms
    parent: dict[int, int] = {root: root}
    order: list[int] = []
    queue: deque[int] = deque([root])
    visited[root] = True
    priority = (
        (lambda i: (i in frame_excluded_indices, i)) if frame_excluded_indices else None
    )
    while queue:
        current = queue.popleft()
        order.append(current)
        for neighbour in sorted(adjacency[current], key=priority):
            if visited[neighbour] or not is_heavy[neighbour]:
                continue
            visited[neighbour] = True
            parent[neighbour] = current
            queue.append(neighbour)
    for heavy_index in list(order):
        for neighbour in sorted(adjacency[heavy_index]):
            if not visited[neighbour]:
                visited[neighbour] = True
                parent[neighbour] = heavy_index
                order.append(neighbour)

    position = {index: i for i, index in enumerate(order)}

    def pick(of: int, exclude: set[int], heavy_only: bool, before: int) -> int | None:
        """The earliest-placed neighbour of ``of`` before ``before``."""
        candidates = [
            n
            for n in adjacency[of]
            if n not in exclude and position.get(n, len(order)) < before
        ]
        if heavy_only and any(is_heavy[n] for n in candidates):
            candidates = [n for n in candidates if is_heavy[n]]
        return min(candidates, key=lambda n: position.get(n, len(order)), default=None)

    grandparents: dict[int, tuple[int, int]] = {}
    for index in order:
        index_heavy = bool(is_heavy[index])
        par = parent[index]
        before = position[index]
        grandparent = parent.get(par, par)
        if grandparent == par and index != root:
            substitute = pick(par, {index, par}, index_heavy, before)
            if substitute is not None:
                grandparent = substitute
        great_grandparent = parent.get(grandparent, grandparent)
        if not index_heavy and index != root:
            sibling = pick(par, {index, grandparent}, True, before)
            if sibling is not None:
                great_grandparent = sibling
        if great_grandparent in (grandparent, par, index) and index != root:
            substitute = pick(par, {index, par, grandparent}, index_heavy, before)
            if substitute is None:
                substitute = pick(
                    grandparent, {par, grandparent, index}, index_heavy, before
                )
            if substitute is not None:
                great_grandparent = substitute
        grandparents[index] = (grandparent, great_grandparent)
    return order, parent, grandparents


def _find_root_atom(
    coords: np.ndarray,
    bonds: Iterable[tuple[int, int]],
    is_heavy: Sequence[bool],
    skip_indices: set[int] | None = None,
) -> int:
    """The heavy atom outside ``skip_indices`` nearest the centre with two heavy
    neighbours, else the first such heavy atom."""
    skip_indices = skip_indices or set()
    n_atoms = len(is_heavy)
    heavy_degree = [0] * n_atoms
    for i, j in bonds:
        i, j = int(i), int(j)
        heavy_degree[i] += bool(is_heavy[j])
        heavy_degree[j] += bool(is_heavy[i])
    distances_sq = np.sum((coords - coords.mean(axis=0)) ** 2, axis=1)
    candidates = [
        i
        for i in range(n_atoms)
        if i not in skip_indices and is_heavy[i] and heavy_degree[i] >= 2
    ]
    if candidates:
        return min(candidates, key=lambda i: distances_sq[i])
    for i in range(n_atoms):
        if i not in skip_indices and is_heavy[i]:
            return i
    raise ValueError("No valid root atom found (no heavy atoms)")
