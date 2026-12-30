"""Pick the canonical rotamer library a noncanonical residue samples from.

The reference supplies chi geometry only: scoring resolves its library from the
residue's own name. A candidate is adopted only when the residue has a rotatable
bond chain corresponding to the reference's chi.
"""

from collections import deque
import itertools
from typing import Mapping, Optional

import attr
import cattr
import numpy

from tmol_core.chemical.bond_orders import _bond_type_name
from tmol_core.chemical.restypes import RefinedResidueType
from tmol_core.weak_identity_cache import WeakIdentityLRU

FADE = 0.5
SUBSTITUTE_POLAR = 0.5
SUBSTITUTE_ELEMENT = 1.5
MAX_EXTRA_CHI = 2
MAX_COST = 1.0
PLANAR_ANGLE_SUM = 350.0


class ReferenceRefused(Exception):
    """A candidate reference cannot supply this residue's chi."""


def _planar_atoms(adjacency, coords) -> frozenset:
    planar = set()
    for atom, neighbours in adjacency.items():
        if len(neighbours) != 3 or atom not in coords:
            continue
        try:
            vectors = [coords[n] - coords[atom] for n in sorted(neighbours)]
        except KeyError:
            continue
        norms = [numpy.linalg.norm(v) for v in vectors]
        if min(norms) < 1e-6:
            continue
        total = sum(
            numpy.degrees(
                numpy.arccos(
                    numpy.clip(
                        numpy.dot(vectors[i], vectors[j]) / (norms[i] * norms[j]),
                        -1.0,
                        1.0,
                    )
                )
            )
            for i, j in ((0, 1), (0, 2), (1, 2))
        )
        if total > PLANAR_ANGLE_SUM:
            planar.add(atom)
    return frozenset(planar)


@attr.s(auto_attribs=True, frozen=True)
class SidechainGraph:
    """A residue's heavy-atom graph, with the backbone marked off."""

    name: str
    element: Mapping[str, str]
    donor: frozenset
    acceptor: frozenset
    adjacency: Mapping[str, frozenset]
    rigid: frozenset
    planar: frozenset
    mainchain: tuple
    backbone_type: str
    chirality: str
    coords: Optional[Mapping[str, numpy.ndarray]] = None

    @property
    def mainchain_set(self):
        return frozenset(self.mainchain)

    def sidechain_neighbours(self, atom):
        return frozenset(self.adjacency.get(atom, ())).difference(self.mainchain)

    def attachments(self):
        """Mainchain atoms carrying a sidechain, in sequence order."""
        return tuple(a for a in self.mainchain if self.sidechain_neighbours(a))

    def anchor(self, attachment):
        """The mainchain atom chi1 is measured from: the one toward N."""
        pos = self.mainchain.index(attachment)
        if pos > 0:
            return self.mainchain[pos - 1]
        return self.mainchain[1] if len(self.mainchain) > 1 else None

    def bridges_backbone(self):
        """Return whether any sidechain component touches more than one mainchain atom."""
        mainchain, seen = self.mainchain_set, set()
        for attachment in self.attachments():
            for start in self.sidechain_neighbours(attachment):
                if start in seen:
                    continue
                component, stack, touching = {start}, [start], {attachment}
                while stack:
                    for nbr in self.adjacency.get(stack.pop(), ()):
                        if nbr in mainchain:
                            touching.add(nbr)
                        elif nbr not in component:
                            component.add(nbr)
                            stack.append(nbr)
                seen |= component
                if len(touching) > 1:
                    return True
        return False


def _degenerate_turn(graph: SidechainGraph, previous: str, atom: str) -> bool:
    substituents = [n for n in graph.adjacency.get(atom, ()) if n != previous]
    return (
        len(substituents) >= 3
        and atom not in graph.planar
        and len({graph.element[n] for n in substituents}) == 1
        and all(
            not (graph.adjacency.get(n, frozenset()) - {atom}) for n in substituents
        )
    )


def _chi_paths(graph: SidechainGraph, n_chi: int) -> list:
    if n_chi < 1:
        return []
    mainchain, paths = graph.mainchain_set, []

    def extend(path):
        depth = len(path) - 1
        if depth == n_chi + 1:
            paths.append(tuple(path))
            return
        if depth == n_chi and _degenerate_turn(graph, path[-2], path[-1]):
            return
        for nbr in sorted(graph.adjacency.get(path[-1], ())):
            if nbr in path or (
                depth < n_chi
                and (nbr in mainchain or frozenset((path[-1], nbr)) in graph.rigid)
            ):
                continue
            extend(path + [nbr])

    for attachment in graph.attachments():
        if graph.anchor(attachment) is not None:
            extend([attachment])
    return paths


def _longest_chi(graph: SidechainGraph) -> int:
    mainchain, best = graph.mainchain_set, 0

    def walk(path, turns):
        nonlocal best
        if len(path) > 2:
            prev, atom = path[-3], path[-2]
            if frozenset((prev, atom)) not in graph.rigid and not _degenerate_turn(
                graph, prev, atom
            ):
                turns += 1
                best = max(best, turns)
            if path[-1] in mainchain:
                return
        for nbr in sorted(graph.adjacency.get(path[-1], ())):
            if nbr not in path:
                walk(path + [nbr], turns)

    for attachment in graph.attachments():
        for start in sorted(graph.sidechain_neighbours(attachment)):
            walk([attachment, start], 0)
    return best


@attr.s(auto_attribs=True, frozen=True)
class ReferenceProfile:
    """A canonical residue's rotamer library, as chi read off its own graph."""

    name: str
    graph: SidechainGraph
    path: tuple
    chi: tuple = ()

    @property
    def n_chi(self):
        return len(self.path) - 2


def _sidechain_edges(graph, roots):
    queue = deque(roots)
    seen = set(queue) | graph.mainchain_set
    while queue:
        node = queue.popleft()
        for nbr in sorted(graph.adjacency.get(node, ())):
            if nbr not in seen:
                seen.add(nbr)
                queue.append(nbr)
                yield nbr, node


def _distances(graph, path) -> dict:
    root = path[1] if len(path) > 1 else path[0]
    distance = {root: 0}
    for atom, parent in _sidechain_edges(graph, (root,)):
        distance[atom] = distance[parent] + 1
    return distance


def _parity(graph, atom, neighbours) -> Optional[float]:
    if graph.coords is None or atom in graph.planar or len(neighbours) < 3:
        return None
    try:
        origin = graph.coords[atom]
        a, b, c = (graph.coords[x] - origin for x in neighbours[:3])
    except KeyError:
        return None
    return float(numpy.dot(numpy.cross(a, b), c))


def _embed(graph, path, reference, horizon):
    forward = {reference.path[i]: path[i] for i in range(horizon + 1)}
    used, ref_graph = set(forward.values()), reference.graph

    def handed(ref_atom, atom):
        placed = [
            n for n in sorted(ref_graph.adjacency.get(ref_atom, ())) if n in forward
        ]
        mine = _parity(graph, atom, [forward[n] for n in placed])
        theirs = _parity(ref_graph, ref_atom, placed)
        return mine is None or theirs is None or mine * theirs > 0

    if any(not handed(reference.path[i], path[i]) for i in range(horizon + 1)):
        return None

    # Unmatched atoms may always be skipped; snapshot traversal before growing forward.
    for ref_atom, ref_from in list(_sidechain_edges(ref_graph, forward)):
        if (anchor := forward.get(ref_from)) is None:
            continue
        ref_nbrs = ref_graph.adjacency.get(ref_atom, ())
        for atom in sorted(n for n in graph.adjacency.get(anchor, ()) if n not in used):
            nbrs = graph.adjacency.get(atom, ())
            if not all(
                (img := forward.get(n)) is None or img in nbrs for n in ref_nbrs
            ):
                continue
            forward[ref_atom] = atom
            if handed(ref_atom, atom) and all(
                handed(r, forward[r]) for r in forward if r in ref_graph.adjacency
            ):
                used.add(atom)
                break
            del forward[ref_atom]
    return forward


def _path_cost(
    graph: SidechainGraph, path: tuple, reference: ReferenceProfile
) -> float:
    horizon, ref_graph = len(path) - 1, reference.graph
    for i in range(horizon):
        if (path[i] in graph.planar) != (reference.path[i] in ref_graph.planar):
            raise ReferenceRefused(
                f"{path[i]} and {reference.path[i]} differ in "
                "hybridization on the chi path"
            )
    if (mapping := _embed(graph, path, reference, horizon)) is None:
        raise ReferenceRefused("no correspondence of the right handedness")
    ours, theirs = _distances(graph, path), _distances(ref_graph, reference.path)
    polar, ref_polar = (
        graph.donor | graph.acceptor,
        ref_graph.donor | ref_graph.acceptor,
    )
    image = set(mapping.values())
    cost = sum(
        (FADE ** ours[atom])
        * (
            (SUBSTITUTE_POLAR if (atom in polar) != (ref_atom in ref_polar) else 0.0)
            + (
                SUBSTITUTE_ELEMENT
                if graph.element[atom] != ref_graph.element[ref_atom]
                else 0.0
            )
        )
        for ref_atom, atom in mapping.items()
        if atom in ours
    )
    cost += sum(FADE**d for r, d in theirs.items() if r not in mapping)
    cost += sum(FADE**d for a, d in ours.items() if a not in image)
    return cost


def _reference_cost(graph: SidechainGraph, reference: ReferenceProfile):
    if reference.n_chi == 0:
        raise ReferenceRefused("reference defines no chi")
    if graph.chirality != reference.graph.chirality:
        raise ReferenceRefused(
            f"chirality {graph.chirality} against {reference.graph.chirality}"
        )
    bridges = graph.bridges_backbone()
    if bridges != reference.graph.bridges_backbone():
        raise ReferenceRefused(
            "sidechain rejoins the backbone "
            + ("only here" if bridges else "only in the reference")
        )
    declared = _longest_chi(graph)
    if declared == 0:
        raise ReferenceRefused("no rotatable sidechain bond")
    if declared - reference.n_chi > MAX_EXTRA_CHI:
        raise ReferenceRefused(
            f"{declared - reference.n_chi} chi past the reference's last"
        )
    if declared < reference.n_chi:
        raise ReferenceRefused(
            f"{reference.n_chi - declared} chi short of the reference"
        )
    paths = _chi_paths(graph, reference.n_chi)
    if not paths:
        raise ReferenceRefused("no chi path corresponds")
    scored = []
    for path in paths:
        try:
            scored.append((_path_cost(graph, path, reference), path))
        except ReferenceRefused:
            continue
    if not scored:
        raise ReferenceRefused("every reading has the wrong handedness")
    return min(scored, key=lambda entry: (entry[0], entry[1]))


def _declared_chi_path_and_tuples(residue_type, described) -> tuple[tuple, tuple]:
    by_name = {t.name: t for t in residue_type.torsions}
    path, chi = [], []
    for index in itertools.count(1):
        torsion = by_name.get(f"chi{index}")
        if torsion is None:
            break
        atoms = (torsion.b.atom, torsion.c.atom, torsion.d.atom)
        if any(a is None for a in atoms) or described[atoms[2]].element.upper() == "H":
            break
        if not path:
            path = list(atoms)
        elif atoms[0] == path[-2] and atoms[1] == path[-1]:
            path.append(atoms[2])
        else:
            break
        chi.append((torsion.a.atom, *atoms))
    return tuple(path), tuple(chi)


def _atom_records(atoms, atom_type_index, owner: str) -> dict:
    records = {}
    for atom in atoms:
        if (record := atom_type_index.get(atom.atom_type)) is None:
            raise ValueError(
                f"{owner}: atom {atom.name} has atom type {atom.atom_type}, "
                "which the atom type index does not describe"
            )
        records[atom.name] = record
    return records


def _build_sidechain_graph(
    name: str,
    atoms,
    bonds,
    mainchain,
    backbone_type: str,
    chirality: str,
    atom_type_index,
    coords=None,
    *,
    strict_bonds: bool = True,
) -> SidechainGraph:
    described = _atom_records(atoms, atom_type_index, name)
    element = {n: r.element for n, r in described.items()}
    heavy = {n for n, symbol in element.items() if symbol.upper() != "H"}
    adjacency, rigid = {n: set() for n in element}, set()
    for bond in bonds:
        first, second = bond[0], bond[1]
        if not strict_bonds and (first not in adjacency or second not in adjacency):
            continue
        adjacency[first].add(second)
        adjacency[second].add(first)
        if _bond_type_name(bond) != "SINGLE" and first in heavy and second in heavy:
            rigid.add(frozenset((first, second)))
    return SidechainGraph(
        name=name,
        element=element,
        donor=frozenset(n for n, r in described.items() if r.is_donor),
        acceptor=frozenset(n for n, r in described.items() if r.is_acceptor),
        adjacency={
            k: frozenset(n for n in v if n in heavy)
            for k, v in adjacency.items()
            if k in heavy
        },
        rigid=frozenset(rigid),
        planar=_planar_atoms(adjacency, coords or {}),
        mainchain=tuple(mainchain),
        backbone_type=backbone_type,
        chirality=chirality,
        coords=coords,
    )


def _graph_from_residue_type(residue_type, atom_type_index, coords=None):
    polymer = residue_type.properties.polymer
    return _build_sidechain_graph(
        residue_type.name,
        residue_type.atoms,
        residue_type.bonds,
        polymer.mainchain_atoms,
        polymer.backbone_type,
        polymer.sidechain_chirality,
        atom_type_index,
        coords=coords,
    )


def _reference_profiles(chemical_database, library_names) -> list:
    atom_type_index = {a.name: a for a in chemical_database.atom_types}
    wanted = {name.upper() for name in library_names}
    profiles = []
    for residue in chemical_database.residues:
        if residue.name.upper() not in wanted:
            continue
        described = _atom_records(residue.atoms, atom_type_index, residue.name)
        path, chi = _declared_chi_path_and_tuples(residue, described)
        if len(path) < 3:
            continue
        refined = cattr.structure(cattr.unstructure(residue), RefinedResidueType)
        coords = {
            icoor.name: refined.ideal_coords[index]
            for index, icoor in enumerate(refined.icoors)
        }
        graph = _graph_from_residue_type(residue, atom_type_index, coords=coords)
        profiles.append(ReferenceProfile(residue.name, graph, path, chi))
    return profiles


_PROFILE_CACHE = WeakIdentityLRU()


def _cached_profiles(chemical_database, library_names) -> list:
    names = tuple(sorted(library_names))
    return _PROFILE_CACHE.get_or_create(
        chemical_database, names, lambda: _reference_profiles(chemical_database, names)
    )


def _anchor_atom(mainchain, attachment) -> Optional[str]:
    mainchain = tuple(mainchain)
    if attachment not in mainchain:
        return None
    index = mainchain.index(attachment)
    return mainchain[index - 1] if index > 0 else None


def _transferred_chi(reference: ReferenceProfile, path, anchor) -> Optional[tuple]:
    if len(path) != len(reference.path):
        return None
    mapping = dict(zip(reference.path, path))
    ref_anchor = _anchor_atom(reference.graph.mainchain, reference.path[0])
    if anchor is not None:
        mapping.setdefault(ref_anchor, anchor)
    if not all(atom in mapping for atoms in reference.chi for atom in atoms):
        return None
    return tuple(tuple(mapping[atom] for atom in atoms) for atoms in reference.chi)


def _reference_chi_for_graph(
    graph: SidechainGraph, references, *, max_cost: float = MAX_COST
):
    """Return ``(ref_name, transferred_chi)`` for the lowest-cost matching reference."""
    scored = []
    for candidate in references:
        try:
            cost, path = _reference_cost(graph, candidate)
        except ReferenceRefused:
            continue
        if cost <= max_cost:
            scored.append((cost, candidate.name, candidate, path))
    for _cost, name, candidate, path in sorted(scored, key=lambda e: (e[0], e[1])):
        chi = _transferred_chi(candidate, path, _anchor_atom(graph.mainchain, path[0]))
        if chi is not None:
            return name, chi
    return None, ()
