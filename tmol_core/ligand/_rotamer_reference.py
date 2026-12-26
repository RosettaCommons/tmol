"""Pick the canonical rotamer library a noncanonical residue samples from.

The reference supplies chi geometry only: nothing here reaches the scoring
term, which resolves its library from the residue's own name. A candidate is
adopted only when the residue has a chain of rotatable bonds corresponding to
the reference's chi, so the borrowed numbers name the torsions the library
measured -- including which atom each is measured to, which fixes the value.
"""

import itertools
from collections import deque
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
    """Return heavy atoms whose three bond angles sum past ``PLANAR_ANGLE_SUM``."""
    planar = set()
    for atom, neighbours in adjacency.items():
        if len(neighbours) != 3 or atom not in coords:
            continue
        neighbours = sorted(neighbours)
        try:
            vectors = [coords[n] - coords[atom] for n in neighbours]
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
        return frozenset(
            n for n in self.adjacency.get(atom, ()) if n not in self.mainchain_set
        )

    def attachments(self):
        """Mainchain atoms carrying a sidechain, in sequence order."""
        return tuple(a for a in self.mainchain if self.sidechain_neighbours(a))

    def anchor(self, attachment):
        """The mainchain atom chi1 is measured from: the one toward N."""
        position = self.mainchain.index(attachment)
        if position > 0:
            return self.mainchain[position - 1]
        return self.mainchain[1] if len(self.mainchain) > 1 else None

    def bridges_backbone(self):
        """Return whether any sidechain component touches more than one mainchain atom."""
        seen = set()
        for attachment in self.attachments():
            for start in self.sidechain_neighbours(attachment):
                if start in seen:
                    continue
                component, stack = {start}, [start]
                touching = {attachment}
                while stack:
                    node = stack.pop()
                    for nbr in self.adjacency.get(node, ()):
                        if nbr in self.mainchain_set:
                            touching.add(nbr)
                        elif nbr not in component:
                            component.add(nbr)
                            stack.append(nbr)
                seen |= component
                if len(touching) > 1:
                    return True
        return False


def _degenerate_turn(graph: "SidechainGraph", previous: str, atom: str) -> bool:
    """Return whether ``previous-atom`` turns three identical terminal substituents."""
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
    """Return every valid ``n_chi`` rotatable-bond path ``p0..pN+1`` on ``graph``."""
    if n_chi < 1:
        return []
    mainchain = graph.mainchain_set
    paths = []

    def extend(path):
        depth = len(path) - 1
        if depth == n_chi + 1:
            paths.append(tuple(path))
            return
        if depth == n_chi and _degenerate_turn(graph, path[-2], path[-1]):
            return
        for nbr in sorted(graph.adjacency.get(path[-1], ())):
            if nbr in path:
                continue
            if depth < n_chi and (
                nbr in mainchain or frozenset((path[-1], nbr)) in graph.rigid
            ):
                continue
            extend(path + [nbr])

    for attachment in graph.attachments():
        if graph.anchor(attachment) is not None:
            extend([attachment])
    return paths


def _longest_chi(graph: SidechainGraph) -> int:
    """Return the maximum number of rotatable sidechain chi along any single chain."""
    mainchain = graph.mainchain_set
    best = 0

    def walk(path):
        nonlocal best
        turns = sum(
            1
            for i in range(len(path) - 2)
            if frozenset((path[i], path[i + 1])) not in graph.rigid
            and not _degenerate_turn(graph, path[i], path[i + 1])
        )
        if turns > best:
            best = turns
        if len(path) > 2 and path[-1] in mainchain:
            return
        for nbr in sorted(graph.adjacency.get(path[-1], ())):
            if nbr not in path:
                walk(path + [nbr])

    for attachment in graph.attachments():
        for start in sorted(graph.sidechain_neighbours(attachment)):
            walk([attachment, start])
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


def _character(graph, atom) -> tuple:
    """Return ``(is_donor, is_acceptor, element)`` for ``atom``."""
    return (atom in graph.donor, atom in graph.acceptor, graph.element[atom])


def _distances(graph, path) -> dict:
    """Return shortest bond distances from the sidechain root to all sidechain atoms."""
    root = path[1] if len(path) > 1 else path[0]
    distance = {root: 0}
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for nbr in sorted(graph.adjacency.get(node, ())):
            if nbr in distance or nbr in graph.mainchain_set:
                continue
            distance[nbr] = distance[node] + 1
            queue.append(nbr)
    return distance


def _parity(graph, atom, neighbours) -> Optional[float]:
    """Return signed volume at ``atom`` in the frame of its first three neighbours."""
    if graph.coords is None or atom in graph.planar or len(neighbours) < 3:
        return None
    try:
        origin = graph.coords[atom]
        a, b, c = (graph.coords[x] - origin for x in neighbours[:3])
    except KeyError:
        return None
    return float(numpy.dot(numpy.cross(a, b), c))


def _embed(graph, path, reference, horizon):
    """Map ``reference``'s sidechain onto ``graph`` with matching handedness, or None."""
    forward = {reference.path[i]: path[i] for i in range(horizon + 1)}
    used = set(forward.values())
    ref_graph = reference.graph

    order = []
    seen = set(forward)
    queue = deque(forward)
    while queue:
        node = queue.popleft()
        for nbr in sorted(ref_graph.adjacency.get(node, ())):
            if nbr in seen or nbr in ref_graph.mainchain_set:
                continue
            seen.add(nbr)
            order.append((nbr, node))
            queue.append(nbr)

    def consistent(ref_atom, atom):
        nbrs = graph.adjacency.get(atom, ())
        return all(
            (image := forward.get(nbr)) is None or image in nbrs
            for nbr in ref_graph.adjacency.get(ref_atom, ())
        )

    def handed(ref_atom, atom):
        placed = [
            n for n in sorted(ref_graph.adjacency.get(ref_atom, ())) if n in forward
        ]
        mine = _parity(graph, atom, [forward[n] for n in placed])
        theirs = _parity(ref_graph, ref_atom, placed)
        return mine is None or theirs is None or mine * theirs > 0

    def extend(index):
        if index == len(order):
            return dict(forward)
        ref_atom, ref_from = order[index]
        anchor = forward.get(ref_from)
        candidates = (
            sorted(n for n in graph.adjacency.get(anchor, ()) if n not in used)
            if anchor is not None
            else []
        )
        for atom in candidates:
            if not consistent(ref_atom, atom):
                continue
            forward[ref_atom] = atom
            used.add(atom)
            if handed(ref_atom, atom) and all(
                handed(r, forward[r]) for r in forward if r in ref_graph.adjacency
            ):
                found = extend(index + 1)
                if found is not None:
                    del forward[ref_atom]
                    used.discard(atom)
                    return found
            del forward[ref_atom]
            used.discard(atom)
        return extend(index + 1)

    if any(not handed(reference.path[pos], path[pos]) for pos in range(horizon + 1)):
        return None
    return extend(0)


def _substitution_cost(graph, mine, reference, theirs) -> float:
    """Return substitution penalty between two corresponding atoms."""
    a = _character(graph, mine)
    b = _character(reference, theirs)
    return (SUBSTITUTE_POLAR if any(a[:2]) != any(b[:2]) else 0.0) + (
        SUBSTITUTE_ELEMENT if a[2] != b[2] else 0.0
    )


def _path_cost(
    graph: SidechainGraph, path: tuple, reference: ReferenceProfile
) -> float:
    """Score how well ``reference``'s sidechain matches ``graph`` along ``path``."""
    horizon = len(path) - 1
    for position in range(horizon):
        if (path[position] in graph.planar) != (
            reference.path[position] in reference.graph.planar
        ):
            raise ReferenceRefused(
                f"{path[position]} and {reference.path[position]} differ in "
                "hybridization on the chi path"
            )

    mapping = _embed(graph, path, reference, horizon)
    if mapping is None:
        raise ReferenceRefused("no correspondence of the right handedness")

    ours = _distances(graph, path)
    theirs = _distances(reference.graph, reference.path)
    image = set(mapping.values())

    cost = sum(
        (FADE ** ours[atom])
        * _substitution_cost(graph, atom, reference.graph, ref_atom)
        for ref_atom, atom in mapping.items()
        if atom in ours
    )
    cost += sum(FADE**d for ref_atom, d in theirs.items() if ref_atom not in mapping)
    cost += sum(FADE**d for atom, d in ours.items() if atom not in image)
    return cost


def _reference_cost(graph: SidechainGraph, reference: ReferenceProfile):
    """Return ``(cost, best_path)`` for ``reference``, or raise ``ReferenceRefused``."""
    if reference.n_chi == 0:
        raise ReferenceRefused("reference defines no chi")
    if graph.chirality != reference.graph.chirality:
        raise ReferenceRefused(
            f"chirality {graph.chirality} against {reference.graph.chirality}"
        )
    if graph.bridges_backbone() != reference.graph.bridges_backbone():
        raise ReferenceRefused(
            "sidechain rejoins the backbone "
            + ("only here" if graph.bridges_backbone() else "only in the reference")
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


def _declared_chi(residue_type, element) -> tuple:
    """Return declared non-proton chi atom tuples for ``residue_type``."""
    by_name = {t.name: t for t in residue_type.torsions}
    path = _declared_chi_path(residue_type, element)
    return tuple(
        (t.a.atom, t.b.atom, t.c.atom, t.d.atom)
        for index in range(1, len(path) - 1)
        for t in (by_name["chi%d" % index],)
    )


def _declared_chi_path(residue_type, element) -> tuple:
    """Return the linear heavy-atom chi path declared by ``residue_type``."""
    by_name = {t.name: t for t in residue_type.torsions}
    path = []
    for index in itertools.count(1):
        torsion = by_name.get("chi%d" % index)
        if torsion is None:
            break
        atoms = (torsion.b.atom, torsion.c.atom, torsion.d.atom)
        if any(a is None for a in atoms) or element[atoms[2]].upper() == "H":
            break
        if not path:
            path = list(atoms)
            continue
        if atoms[0] != path[-2] or atoms[1] != path[-1]:
            break
        path.append(atoms[2])
    return tuple(path)


def _element_map(atoms, atom_type_index, owner: str) -> dict:
    """Return ``{atom_name: element}`` from ``atom_type_index``, raising on unknown types."""
    elements = {}
    for atom in atoms:
        record = atom_type_index.get(atom.atom_type)
        if record is None:
            raise ValueError(
                f"{owner}: atom {atom.name} has atom type {atom.atom_type}, "
                "which the atom type index does not describe"
            )
        elements[atom.name] = record.element
    return elements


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
    """Construct a ``SidechainGraph`` from atoms, bonds, polymer metadata, and coords."""
    element = _element_map(atoms, atom_type_index, name)
    described = {a.name: atom_type_index[a.atom_type] for a in atoms}
    heavy = {n for n, symbol in element.items() if symbol.upper() != "H"}
    adjacency = {n: set() for n in element}
    rigid = set()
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
    """Build a ``SidechainGraph`` for ``residue_type``."""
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
    """Build ``ReferenceProfile`` entries for canonical residues owning a rotamer library."""
    atom_type_index = {a.name: a for a in chemical_database.atom_types}
    wanted = {name.upper() for name in library_names}
    profiles = []
    for residue in chemical_database.residues:
        if residue.name.upper() not in wanted:
            continue
        element = _element_map(residue.atoms, atom_type_index, residue.name)
        path = _declared_chi_path(residue, element)
        if len(path) < 3:
            continue
        refined = cattr.structure(cattr.unstructure(residue), RefinedResidueType)
        coords = {
            icoor.name: refined.ideal_coords[index]
            for index, icoor in enumerate(refined.icoors)
        }
        graph = _graph_from_residue_type(residue, atom_type_index, coords=coords)
        profiles.append(
            ReferenceProfile(residue.name, graph, path, _declared_chi(residue, element))
        )
    return profiles


_PROFILE_CACHE = WeakIdentityLRU()


def _cached_profiles(chemical_database, library_names) -> list:
    names = tuple(sorted(library_names))
    return _PROFILE_CACHE.get_or_create(
        chemical_database,
        names,
        lambda: _reference_profiles(chemical_database, names),
    )


def _anchor_atom(mainchain, attachment) -> Optional[str]:
    """Return the mainchain atom N-terminal to ``attachment``, or None."""
    mainchain = tuple(mainchain)
    if attachment not in mainchain:
        return None
    index = mainchain.index(attachment)
    return mainchain[index - 1] if index > 0 else None


def _transferred_chi(reference: ReferenceProfile, path, anchor) -> Optional[tuple]:
    """Transfer ``reference.chi`` onto ``path`` using ``anchor`` for chi1's first atom."""
    if len(path) != len(reference.path):
        return None
    position = {atom: index for index, atom in enumerate(reference.path)}
    reference_anchor = _anchor_atom(reference.graph.mainchain, reference.path[0])
    out = []
    for atoms in reference.chi:
        mapped = []
        for atom in atoms:
            if atom in position:
                mapped.append(path[position[atom]])
            elif atom == reference_anchor and anchor is not None:
                mapped.append(anchor)
            else:
                return None
        out.append(tuple(mapped))
    return tuple(out)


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
    scored.sort(key=lambda entry: (entry[0], entry[1]))
    for _cost, name, candidate, path in scored:
        chi = _transferred_chi(candidate, path, _anchor_atom(graph.mainchain, path[0]))
        if chi is not None:
            return name, chi
    return None, ()
