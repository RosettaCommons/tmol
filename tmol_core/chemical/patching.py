from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Tuple
import weakref

import attr
import networkx as nx

from tmol_core.chemical import (
    AtomType,
    ChemicalDatabase,
    Element,
    GEOMETRY_SITE_COUNT,
    Icoor,
    Name3Alias,
    RawResidueType,
    VariantType,
)
from tmol_core.extern.pysmiles import read_smiles

# Marks an atom a patch created, as against one it modified.
CREATED = "+"
# Marks an atom a patch only bonded to or took a neighbor from, leaving the
# atom itself (its type, its placement) as it was.
ANCHORED = "~"


def _is_ref(name: str) -> bool:
    return bool(name) and name[0] == "<" and name[-1] == ">"


@dataclass(slots=True)
class _CompactResGraph:
    nodes: tuple
    elements: dict
    adj: dict
    adj_list: dict
    by_element: dict
    wildcard_nodes: tuple
    edges: tuple
    _nx_graph: nx.Graph | None = None

    def to_nx(self) -> nx.Graph:
        if self._nx_graph is None:
            mol = nx.Graph()
            for n in self.nodes:
                elem = self.elements[n]
                mol.add_node(n) if elem is None else mol.add_node(n, element=elem)
            mol.add_edges_from(self.edges)
            self._nx_graph = mol
        return self._nx_graph


@dataclass(frozen=True, slots=True)
class _CompactPattern:
    nodes: tuple
    check_order: tuple
    node_order: MappingProxyType
    names: MappingProxyType
    elements: MappingProxyType
    placeholders: MappingProxyType
    adj: MappingProxyType
    edges: tuple
    search_order: tuple
    back_neighbors: tuple
    ordered_phs: tuple
    ph_to_search: MappingProxyType
    check_specs: tuple

    def to_nx(self) -> nx.Graph:
        mol = nx.Graph()
        for n in self.nodes:
            elem = self.elements[n]
            if elem is None:
                mol.add_node(n, name=self.names[n])
            else:
                mol.add_node(n, name=self.names[n], element=elem)
        mol.add_edges_from(self.edges)
        return mol


def _elem_filter_rank(elem) -> int:
    if elem is None:
        return 4
    if elem.startswith("{"):
        return 0
    if elem in ("C", "H"):
        return 3
    return 2 if elem in ("N", "O") else 1


def _compile_nx_resgraph(resgraph) -> _CompactResGraph:
    nodes = tuple(resgraph.nodes())
    elements, adj, adj_list, by_element, wildcards = {}, {}, {}, {}, []
    for n, data in resgraph.nodes(data=True):
        elem = data.get("element")
        elements[n] = elem
        if elem is None:
            wildcards.append(n)
        else:
            by_element.setdefault(elem, []).append(n)
        nbrs = tuple(resgraph.neighbors(n))
        adj_list[n] = nbrs
        adj[n] = frozenset(nbrs)
    return _CompactResGraph(
        nodes,
        elements,
        adj,
        adj_list,
        {k: tuple(v) for k, v in by_element.items()},
        tuple(wildcards),
        tuple(resgraph.edges()),
    )


def _compile_nx_pattern(patchgraph) -> _CompactPattern:
    nodes = tuple(patchgraph.nodes())
    names, elements, placeholders, adj = {}, {}, {}, {}
    for n, data in patchgraph.nodes(data=True):
        names[n] = data["name"]
        elements[n] = data.get("element")
        placeholders[n] = "<" + data["name"] + ">"
        adj[n] = tuple(patchgraph.neighbors(n))
    check_order = tuple(sorted(nodes, key=lambda n: _elem_filter_rank(elements[n])))
    # Precompute a connected search order starting from the most selective node.
    remaining = list(nodes)
    search_order: list = []
    placed_idx: dict = {}
    back_neighbors: list[tuple[int, ...]] = []
    while remaining:
        connected = (
            [v for v in remaining if any(nb in placed_idx for nb in adj[v])]
            if placed_idx
            else []
        )
        best = min(
            connected or remaining,
            key=lambda v: (
                _elem_filter_rank(elements[v]),
                -sum(1 for nb in adj[v] if nb in placed_idx),
                -len(adj[v]),
            ),
        )
        remaining.remove(best)
        placed_idx[best] = len(search_order)
        search_order.append(best)
        back_neighbors.append(
            tuple(placed_idx[nb] for nb in adj[best] if nb in placed_idx and nb != best)
        )
    ordered_phs = tuple(placeholders[v] for v in search_order)
    check_specs = tuple(
        (placed_idx[v], elements[v], len(adj[v]), v in adj[v]) for v in check_order
    )
    return _CompactPattern(
        nodes=nodes,
        check_order=check_order,
        node_order=MappingProxyType({n: i for i, n in enumerate(nodes)}),
        names=MappingProxyType(names),
        elements=MappingProxyType(elements),
        placeholders=MappingProxyType(placeholders),
        adj=MappingProxyType(adj),
        edges=tuple(patchgraph.edges()),
        search_order=tuple(search_order),
        back_neighbors=tuple(back_neighbors),
        ordered_phs=ordered_phs,
        ph_to_search=MappingProxyType({ph: i for i, ph in enumerate(ordered_phs)}),
        check_specs=check_specs,
    )


@lru_cache(maxsize=256)
def _compiled_pattern(pattern: str) -> _CompactPattern:
    return _compile_nx_pattern(
        read_smiles(pattern, explicit_hydrogen=True, do_fill_valence=False)
    )


class RestypeGraphBuilder:
    def __init__(self, atomtypedict):
        self.atomtypedict = atomtypedict

    def from_raw_res(self, r):
        return self._compact_from_raw_res(r).to_nx()

    def _compact_from_raw_res(self, r) -> _CompactResGraph:
        atomtypedict = self.atomtypedict
        nodes: list = []
        elements: dict = {}
        adj_sets: dict = {}
        adj_lists: dict = {}
        by_element: dict = {}
        edges: list = []

        def ensure_node(name, elem=None):
            if name not in adj_sets:
                nodes.append(name)
                adj_sets[name] = set()
                adj_lists[name] = []
                elements[name] = elem
                if elem is not None:
                    by_element.setdefault(elem, []).append(name)
            elif elem is not None and elements[name] != elem:
                old = elements[name]
                if old in by_element:
                    by_element[old].remove(name)
                elements[name] = elem
                by_element.setdefault(elem, []).append(name)

        def add_edge(u, v):
            ensure_node(u)
            ensure_node(v)
            if v not in adj_sets[u]:
                adj_sets[u].add(v)
                adj_lists[u].append(v)
            if u not in adj_sets[v]:
                adj_sets[v].add(u)
                adj_lists[v].append(u)
            edges.append((u, v))

        for x in r.atoms:
            ensure_node(x.name, atomtypedict[x.atom_type])
        for bond in r.bonds:
            add_edge(bond[0], bond[1])
        for x in r.connections:
            ensure_node(x.name, "{" + x.name + "}")
            add_edge(x.name, x.atom)

        return _CompactResGraph(
            tuple(nodes),
            elements,
            adj_sets,
            {k: tuple(v) for k, v in adj_lists.items()},
            {k: tuple(v) for k, v in by_element.items()},
            tuple(n for n in nodes if elements[n] is None),
            tuple(edges),
        )


def _remove_atoms(res, atoms: set[str]):
    if not atoms:
        return res
    res.atoms = tuple(x for x in res.atoms if x.name not in atoms)
    res.bonds = tuple(b for b in res.bonds if b[0] not in atoms and b[1] not in atoms)
    res.io_bond_orders = tuple(
        b for b in res.io_bond_orders if b[0] not in atoms and b[1] not in atoms
    )
    res.torsions = tuple(
        x
        for x in res.torsions
        if x.a.atom not in atoms
        and x.b.atom not in atoms
        and x.c.atom not in atoms
        and x.d.atom not in atoms
        and x.a.connection not in atoms
        and x.b.connection not in atoms
        and x.c.connection not in atoms
        and x.d.connection not in atoms
    )
    res.connections = tuple(x for x in res.connections if x.name not in atoms)
    remaining = {x.name for x in res.torsions}
    res.chi_samples = tuple(x for x in res.chi_samples if x.chi_dihedral in remaining)

    # atom_downstream_of_conn indexes every mainchain atom, so a patch that drops
    # one (e.g. the DNA 5' terminus dropping P) must drop it here too.
    mainchain = res.properties.polymer.mainchain_atoms
    if mainchain is not None and any(x in atoms for x in mainchain):
        res.properties = attr.evolve(
            res.properties,
            polymer=attr.evolve(
                res.properties.polymer,
                mainchain_atoms=tuple(x for x in mainchain if x not in atoms),
            ),
        )
    return res


_EMPTY_ICOOR = Icoor(
    name=None,
    phi=None,
    theta=None,
    d=None,
    parent=None,
    grand_parent=None,
    great_grand_parent=None,
)


def _update_icoor(res, patch, atoms_remove, namemap):
    by_name = {x.name: x for x in res}
    replacements = {}
    for target in patch:
        src = by_name[namemap[target.source]] if target.source else _EMPTY_ICOOR
        p = src.parent if target.parent is None else target.parent
        gp = src.grand_parent if target.grand_parent is None else target.grand_parent
        ggp = (
            src.great_grand_parent
            if target.great_grand_parent is None
            else target.great_grand_parent
        )
        name = namemap.get(target.name, target.name)
        replacements[name] = Icoor(
            name=name,
            phi=src.phi if target.phi is None else target.phi,
            theta=src.theta if target.theta is None else target.theta,
            d=src.d if target.d is None else target.d,
            parent=namemap.get(p, p),
            grand_parent=namemap.get(gp, gp),
            great_grand_parent=namemap.get(ggp, ggp),
        )

    removed = {namemap[i] for i in atoms_remove}
    merged = [replacements.pop(x.name, x) for x in res if x.name not in removed]
    merged.extend(replacements.values())
    return tuple(_icoors_in_dependency_order(merged))


def _icoors_in_dependency_order(icoors):
    """Stable topological sort so each icoor follows the ones that frame it."""
    pending = list(icoors)
    defined = {icoor.name for icoor in pending}
    emitted, ordered = set(), []
    while pending:
        deferred = []
        for icoor in pending:
            name = icoor.name
            p = icoor.parent
            if p == name or (
                (p not in defined or p in emitted)
                and (
                    icoor.grand_parent not in defined
                    or icoor.grand_parent in emitted
                    or icoor.grand_parent == name
                )
                and (
                    icoor.great_grand_parent not in defined
                    or icoor.great_grand_parent in emitted
                    or icoor.great_grand_parent == name
                )
            ):
                ordered.append(icoor)
                emitted.add(name)
            else:
                deferred.append(icoor)
        if len(deferred) == len(pending):
            ordered.extend(deferred)
            break
        pending = deferred
    return ordered


def _assert_no_orphaned_icoors(icoors, removed, res_name):
    """Every surviving atom must still be framed on atoms that survive."""
    if not removed:
        return
    orphaned = sorted(
        f"{i.name} on {ref}"
        for i in icoors
        for ref in (i.parent, i.grand_parent, i.great_grand_parent)
        if ref in removed
    )
    if orphaned:
        raise ValueError(
            f"{res_name}: patch leaves atoms framed on ones it removes "
            f"({', '.join(orphaned[:4])}). The residue's icoor tree is rooted "
            "where the patch can take the root away."
        )


def _get_modified_atoms(patch):
    added = [i.name for i in patch.add_atoms]
    modded = [i.name for i in patch.modify_atoms]
    deleted = list(patch.remove_atoms)
    for i in patch.add_connections:
        modded.append(i.atom)
        added.append(i.name)
    modded_set = set(modded)
    for i, j, *_ in patch.add_bonds:
        for end in (i, j):
            if _is_ref(end) and end not in modded_set:
                modded.append(end)
                modded_set.add(end)
    for i in patch.icoors:
        if _is_ref(i.name) and i.name not in modded_set:
            modded.append(i.name)
            modded_set.add(i.name)
    return added, modded, deleted


def _validate_raw_residue(res):
    allatoms = {i.name for i in res.atoms}
    allconns = {i.name for i in res.connections}
    _validate_raw_residue_atoms(res, allatoms)
    _validate_raw_residue_bonds(res, allatoms)
    _validate_raw_residue_torsions(res, allatoms, allconns)
    _validate_raw_residue_connections(res, allatoms)
    _validate_raw_residue_icoors(res, allatoms, allconns)
    if res.metal_sites:
        _validate_raw_residue_metal_sites(res, allatoms)


def _validate_raw_residue_metal_sites(res, allatoms):
    """Every metal site names atoms this residue has, and no site is oversubscribed."""
    virtual = set(res.properties.virtual)
    connections = {c.name: c for c in res.connections}
    for site in res.metal_sites:
        named = (site.metal_atom, *site.internal_satisfiers, *site.site_virts)
        missing = [name for name in named if name not in allatoms]
        if missing:
            raise RuntimeError(
                f"Bad raw residue: {res.name}\n"
                f"Error: metal site on {site.metal_atom} names atoms the residue "
                f"does not have: {', '.join(missing)}"
            )
        not_virtual = [name for name in site.site_virts if name not in virtual]
        if not_virtual:
            raise RuntimeError(
                f"Bad raw residue: {res.name}\n"
                f"Error: metal site on {site.metal_atom} marks free sites with "
                f"atoms that are not virtual: {', '.join(not_virtual)}"
            )
        for name in site.site_connections:
            conn = connections.get(name)
            if conn is None or conn.atom != site.metal_atom or conn.kinematic:
                raise RuntimeError(
                    f"Bad raw residue: {res.name}\n"
                    f"Error: metal site connection {name} must be a non-kinematic "
                    f"connection on {site.metal_atom}"
                )
        n_total = GEOMETRY_SITE_COUNT[site.geometry]
        if n_total is None:
            continue
        if len(site.internal_satisfiers) + len(site.site_virts) > n_total:
            raise RuntimeError(
                f"Bad raw residue: {res.name}\n"
                f"Error: metal site on {site.metal_atom} is {site.geometry} with "
                f"{n_total} sites, but names {len(site.internal_satisfiers)} "
                f"internal satisfier(s) and {len(site.site_virts)} free-site "
                f"virtual(s)"
            )
        if len(site.site_connections) != len(site.site_virts):
            raise RuntimeError(
                f"Bad raw residue: {res.name}\n"
                f"Error: metal site on {site.metal_atom} has "
                f"{len(site.site_virts)} free-site virtual(s) but "
                f"{len(site.site_connections)} site connection(s)"
            )


def _validate_raw_residue_atoms(res, allatoms):
    if len(allatoms) != len(res.atoms):
        counts = Counter(at.name for at in res.atoms)
        lines = "\n".join(
            f'    "{name}" appears {cnt} times'
            for name, cnt in counts.items()
            if cnt > 1
        )
        raise RuntimeError(
            f"Bad raw residue: {res.name}\n"
            "Error: duplicated_atom_name; atoms may appear only once\n"
            f"Offending atoms:\n{lines}"
        )


def _validate_raw_residue_bonds(res, allatoms):
    bad = [
        (end, i, j) for i, j, *_ in res.bonds for end in (i, j) if end not in allatoms
    ]
    if bad:
        lines = "\n".join(
            f'    Undeclared atom "{x[0]}" in bond ("{x[1]}", "{x[2]}")' for x in bad
        )
        raise RuntimeError(
            f"Bad raw residue: {res.name}\n"
            "Error: illegal_bond; must be between declared atoms\n"
            f"Offending atoms:\n{lines}"
        )


def _validate_raw_residue_torsions(res, allatoms, allconns):
    bad = []
    for t in res.torsions:
        for a in (t.a, t.b, t.c, t.d):
            if a.atom is None:
                if a.connection is None or a.connection not in allconns:
                    bad.append(("connection", a, t))
            elif a.atom not in allatoms:
                bad.append(("atom", a, t))
    if bad:
        ua = lambda x: x.atom if x.atom is not None else x.connection  # noqa: E731
        lines = "\n".join(
            f'    atom "{ua(a)}" of ({ua(t.a)}, {ua(t.b)}, {ua(t.c)}, {ua(t.d)}) '
            f"is not a declared {kind}"
            for kind, a, t in bad
        )
        raise RuntimeError(
            f"Bad raw residue: {res.name}\n"
            "Error: illegal_torsion; Torsion atoms must be either "
            "previously-declared connections or previously-declared atoms\n"
            f'Offending atom{"s" if len(bad) > 1 else ""}:\n{lines}'
        )


def _validate_raw_residue_connections(res, allatoms):
    bad = [c for c in res.connections if c.atom not in allatoms]
    if bad:
        lines = "\n".join(
            f'    connection "{c.name}" with undeclared atom "{c.atom}"' for c in bad
        )
        raise RuntimeError(
            f"Bad raw residue: {res.name}\n"
            "Error: illegal_connection; connection atom must be previously declared\n"
            f'Offending connection{"s" if len(bad) > 1 else ""}:\n{lines}'
        )


def _validate_raw_residue_icoors(res, allatoms, allconns):
    known = allatoms | allconns
    bad = []
    for ic in res.icoors:
        if ic.name not in known:
            bad.append((ic, "name", ic.name))
        if ic.parent not in known:
            bad.append((ic, "parent", ic.parent))
        if ic.grand_parent not in known:
            bad.append((ic, "grand_parent", ic.grand_parent))
        if ic.great_grand_parent not in known:
            bad.append((ic, "great_grand_parent", ic.great_grand_parent))
    if bad:
        lines = "\n".join(
            f'    icoor for {ic.name}: {field} atom "{val}" undeclared'
            for ic, field, val in bad
        )
        raise RuntimeError(
            f"Bad raw residue: {res.name}\n"
            "Error: illegal_icoor; must reference previoulsy-declared atoms or connections only.\n"
            f'Offending icoor{"s" if len(bad) > 1 else ""}\n{lines}'
        )


_REQUIRED_PATCH_ATTRS = (
    "name",
    "display_name",
    "pattern",
    "remove_atoms",
    "add_atoms",
    "add_atom_aliases",
    "modify_atoms",
    "add_connections",
    "add_bonds",
    "icoors",
)


def _validate_patch(patch):
    """Validate a given patch object or raise a RuntimeError."""
    missing = [a for a in _REQUIRED_PATCH_ATTRS if getattr(patch, a) is None]
    if missing:
        plural = "s: " if len(missing) > 1 else ": "
        raise RuntimeError(
            f"Bad patch: {patch.name}\nError: Undefined field{plural}{', '.join(missing)}"
        )

    if not patch.pattern:
        base_names = patch.applies_to.base_names
        if not base_names or len(base_names) != 1:
            raise RuntimeError(
                f"Bad patch: {patch.name}\n"
                "Error: a patch with no pattern names atoms outright, so it must "
                "be scoped with applies_to.base_names to exactly one residue type."
            )

    for attr_name, err_name, getter in (
        ("remove_atoms", "remove_nonreference_atom", lambda x: x),
        ("modify_atoms", "modify_nonreference_atom", lambda x: x.name),
    ):
        bad = [getter(x) for x in getattr(patch, attr_name) if not _is_ref(getter(x))]
        if bad:
            raise RuntimeError(
                f"Bad patch: {patch.name}\n"
                f'Error: {err_name}; atoms listed with "{attr_name}" '
                'must begin with "<" and end with ">".\n'
                f"Offending atoms: {','.join(bad)}"
            )

    added_atoms = {i.name for i in patch.add_atoms}
    added_all = added_atoms | {i.name for i in patch.add_connections}

    bad_aliases = [a for a in patch.add_atom_aliases if a.name not in added_atoms]
    if bad_aliases:
        items = ", ".join(f'"{x.name}" --> "{x.alt_name}"' for x in bad_aliases)
        raise RuntimeError(
            f"Bad patch {patch.name}\n"
            "Error: illegal_add_alias. Added atom alias must refer to newly added atoms. "
            f"Bad add_atom_aliases from: {items}"
        )

    bad_bonds = [
        (i, j) for i, j, *_ in patch.add_bonds if not _is_ref(i) and i not in added_all
    ]
    if bad_bonds:
        items = ", ".join(f'("{i}" "{j}")' for i, j in bad_bonds)
        raise RuntimeError(
            f"Bad patch {patch.name}\n"
            "Error: illegal bond; first atom in each bond must be either atom reference "
            '(start with "<" and end with ">") or an added atom.\n'
            f"Offending bonds: {items}"
        )

    bad_icoors = []
    for ic in patch.icoors:
        if not _is_ref(ic.name) and ic.name not in added_all:
            bad_icoors.append(("name", ic, ic.name))
        for field, val in (
            ("source", ic.source),
            ("parent", ic.parent),
            ("grand_parent", ic.grand_parent),
            ("great_grand_parent", ic.great_grand_parent),
        ):
            if val is None:
                if field != "source" and ic.source is None:
                    bad_icoors.append((field, ic, val))
            elif not _is_ref(val) and val not in added_all:
                bad_icoors.append((field, ic, val))
    if bad_icoors:
        lines = "\n".join(
            f'    Icoor for {ic.name} with atom reference "{field}" of "{val}"'
            for field, ic, val in bad_icoors
        )
        added_str = ", ".join(f'"{x}"' for x in sorted(added_all))
        raise RuntimeError(
            f"Bad patch {patch.name}\n"
            "Error: illegal_icoor; icoor atoms must be for either atom reference "
            '(start with "<" and end with ">") or an added atom / connection,\n'
            'and ancestor atoms may only be omitted (i.e. "None") if the "source" atom is provided\n'
            f"Offending icoors:\n{lines}\n"
            f"Where the added atom / connection list is: {added_str}"
        )


def _consumed_placeholders(variant) -> set[str]:
    """Return all atom/connection names that the patch resolves through namemap."""
    consumed: set[str] = set(variant.remove_atoms)
    consumed.update(a.name for a in variant.modify_atoms)
    consumed.update(c.atom for c in variant.add_connections)
    for b in variant.add_bonds:
        consumed.update((b[0], b[1]))
    for ic in variant.icoors:
        consumed.update(
            f
            for f in (
                ic.name,
                ic.source,
                ic.parent,
                ic.grand_parent,
                ic.great_grand_parent,
            )
            if f is not None
        )
    for t in variant.add_torsions:
        for ref in (t.a, t.b, t.c, t.d):
            if ref.atom is not None:
                consumed.add(ref.atom)
            if ref.connection is not None:
                consumed.add(ref.connection)
    return consumed


@dataclass(frozen=True, slots=True)
class _PreparedVariant:
    variant: VariantType
    pattern: _CompactPattern | None
    nx_pattern: nx.Graph | None
    added: tuple[str, ...]
    modded: tuple[str, ...]
    deleted: tuple[str, ...]
    consumed: frozenset[str]
    modded_idx: tuple[int, ...]
    extra_consumed_idx: tuple[int, ...]
    connection_only: bool
    nonkinematic_only: bool
    add_conn_names: frozenset[str]
    add_atom_names: frozenset[str]


def _prepare_variant(variant: VariantType) -> _PreparedVariant:
    added, modded, deleted = _get_modified_atoms(variant)
    modded_tpl = tuple(modded)
    consumed = frozenset(_consumed_placeholders(variant))
    pattern = _compiled_pattern(variant.pattern) if variant.pattern else None
    if pattern is not None and pattern.nodes:
        ph_to_search = pattern.ph_to_search
        modded_idx = tuple(ph_to_search[x] for x in modded_tpl)
        modded_set = set(modded_tpl)
        extra_consumed_idx = tuple(
            ph_to_search[x]
            for x in sorted(consumed)
            if x in ph_to_search and x not in modded_set
        )
    else:
        modded_idx = extra_consumed_idx = ()
    conn_only = bool(variant.add_connections) and not (
        variant.add_atoms
        or variant.remove_atoms
        or variant.modify_atoms
        or variant.add_bonds
        or variant.icoors
    )
    return _PreparedVariant(
        variant=variant,
        pattern=pattern,
        nx_pattern=(
            pattern.to_nx() if (pattern is not None and extra_consumed_idx) else None
        ),
        added=tuple(added),
        modded=modded_tpl,
        deleted=tuple(deleted),
        consumed=consumed,
        modded_idx=modded_idx,
        extra_consumed_idx=extra_consumed_idx,
        connection_only=conn_only,
        nonkinematic_only=conn_only
        and all(not c.kinematic for c in variant.add_connections),
        add_conn_names=frozenset(c.name for c in variant.add_connections),
        add_atom_names=frozenset(a.name for a in variant.add_atoms),
    )


def _atoms_match(x, y):
    return "element" not in y or "element" not in x or x["element"] == y["element"]


class _PrunedGraphMatcher(nx.algorithms.isomorphism.GraphMatcher):
    """NetworkX VF2 matcher pruned to node pairs participating in valid bindings.

    Preserves the installed NetworkX version's exact GMState and candidate
    iteration order because pruned pairs never lead to a valid monomorphism.
    """

    def __init__(self, G1, G2, node_match, valid_u_for_v):
        self._valid_u_for_v = valid_u_for_v
        super().__init__(G1, G2, node_match=node_match)

    def candidate_pairs_iter(self):
        valid = self._valid_u_for_v
        for u, v in super().candidate_pairs_iter():
            if u in valid[v]:
                yield u, v


def _nx_pattern_namemaps(
    resgraph,
    patchgraph,
    modded_tuple: tuple[str, ...],
    valid_u_for_v: dict,
    expected_count: int | None = None,
    nx_pg: nx.Graph | None = None,
) -> list[dict]:
    nx_rg = resgraph if isinstance(resgraph, nx.Graph) else resgraph.to_nx()
    if nx_pg is None:
        nx_pg = patchgraph if isinstance(patchgraph, nx.Graph) else patchgraph.to_nx()
    gm = _PrunedGraphMatcher(nx_rg, nx_pg, _atoms_match, valid_u_for_v)
    pg_nodes = nx_pg.nodes
    seen_mod: set = set()
    namemaps: list[dict] = []
    for match in gm.subgraph_monomorphisms_iter():
        namemap = {"<" + pg_nodes[y]["name"] + ">": x for x, y in match.items()}
        mod_key = tuple(namemap[x] for x in modded_tuple)
        if mod_key not in seen_mod:
            seen_mod.add(mod_key)
            namemaps.append(namemap)
            if expected_count is not None and len(seen_mod) == expected_count:
                break
    return namemaps


def _pattern_namemaps(  # noqa: C901
    variant, resgraph, patchgraph, res=None, *, _prepared=None
):
    """Each distinct way the patch's pattern binds to the residue."""
    if _prepared is None:
        added, modded, deleted = _get_modified_atoms(variant)
        modded_tuple = tuple(modded)
        consumed_set = _consumed_placeholders(variant)
    else:
        added = _prepared.added
        modded_tuple = _prepared.modded
        deleted = _prepared.deleted
        consumed_set = _prepared.consumed

    if patchgraph is None:
        namemap = {"<" + str(atom.name) + ">": atom.name for atom in res.atoms}
        for c in res.connections:
            namemap["<" + str(c.name) + ">"] = c.name
        if any(
            name not in namemap
            for name in (*modded_tuple, *deleted)
            if name not in added
        ):
            return []
        return [namemap]

    rg = (
        resgraph
        if isinstance(resgraph, _CompactResGraph)
        else _compile_nx_resgraph(resgraph)
    )
    pg = (
        patchgraph
        if isinstance(patchgraph, _CompactPattern)
        else _compile_nx_pattern(patchgraph)
    )

    p_nodes = pg.nodes
    n_pat = len(p_nodes)
    if n_pat == 0:
        return [{}]

    r_adj = rg.adj
    r_adj_list = rg.adj_list
    ordered_cands: list = [None] * n_pat
    ordered_cands_set: list = [None] * n_pat
    for s_idx, elem, p_deg, has_self in pg.check_specs:
        if elem is None:
            pool = rg.nodes
        else:
            pool = rg.by_element.get(elem, ())
            if rg.wildcard_nodes:
                pool = (*pool, *rg.wildcard_nodes)
        feasible = [
            u
            for u in pool
            if len(r_adj[u]) >= p_deg and (not has_self or u in r_adj[u])
        ]
        if not feasible:
            return []
        ordered_cands[s_idx] = feasible
        ordered_cands_set[s_idx] = set(feasible)

    order = pg.search_order
    back_neighbors = pg.back_neighbors
    ordered_phs = pg.ordered_phs
    if _prepared is not None and _prepared.pattern is pg:
        modded_idx = _prepared.modded_idx
        extra_consumed_idx = _prepared.extra_consumed_idx
    else:
        ph_to_search = pg.ph_to_search
        modded_idx = tuple(ph_to_search[x] for x in modded_tuple)
        modded_set = set(modded_tuple)
        extra_consumed_idx = tuple(
            ph_to_search[x]
            for x in sorted(consumed_set)
            if x in ph_to_search and x not in modded_set
        )

    seen_mod: dict | set = {} if extra_consumed_idx else set()
    namemaps: list[dict] = []
    valid_u_for_v = {v: set() for v in p_nodes} if extra_consumed_idx else None
    ambiguous = False
    mapped = [None] * n_pat
    used: set = set()

    def _search(depth: int) -> None:
        nonlocal ambiguous
        if depth == n_pat:
            mod_key = tuple(mapped[i] for i in modded_idx)
            if extra_consumed_idx:
                for i in range(n_pat):
                    valid_u_for_v[order[i]].add(mapped[i])
                extra_vals = tuple(mapped[i] for i in extra_consumed_idx)
                prev = seen_mod.get(mod_key)
                if prev is None:
                    seen_mod[mod_key] = extra_vals
                    namemaps.append({ordered_phs[i]: mapped[i] for i in range(n_pat)})
                elif prev != extra_vals:
                    ambiguous = True
            elif mod_key not in seen_mod:
                seen_mod.add(mod_key)
                namemaps.append({ordered_phs[i]: mapped[i] for i in range(n_pat)})
            return

        backs = back_neighbors[depth]
        if backs:
            cset = ordered_cands_set[depth]
            if len(backs) == 1:
                for u in r_adj_list[mapped[backs[0]]]:
                    if u in cset and u not in used:
                        mapped[depth] = u
                        used.add(u)
                        _search(depth + 1)
                        used.remove(u)
            else:
                b0 = backs[0]
                rest = backs[1:]
                for u in r_adj_list[mapped[b0]]:
                    if (
                        u in cset
                        and u not in used
                        and all(u in r_adj[mapped[bi]] for bi in rest)
                    ):
                        mapped[depth] = u
                        used.add(u)
                        _search(depth + 1)
                        used.remove(u)
        else:
            for u in ordered_cands[depth]:
                if u not in used:
                    mapped[depth] = u
                    used.add(u)
                    _search(depth + 1)
                    used.remove(u)

    _search(0)
    if ambiguous:
        return _nx_pattern_namemaps(
            rg,
            pg,
            modded_tuple,
            valid_u_for_v,
            expected_count=len(seen_mod),
            nx_pg=_prepared.nx_pattern if _prepared is not None else None,
        )
    return namemaps


def _patch_preserves_torsion_support(res, variant, namemap, deleted):
    """True if every kept or added torsion still has all its atoms and connections."""
    gone = set(deleted)
    atoms = ({a.name for a in res.atoms} - gone) | {a.name for a in variant.add_atoms}
    connections = ({c.name for c in res.connections} - gone) | {
        c.name for c in variant.add_connections
    }
    for torsion in variant.add_torsions:
        for ref in (torsion.a, torsion.b, torsion.c, torsion.d):
            if ref.atom is not None and namemap.get(ref.atom, ref.atom) not in atoms:
                return False
            if (
                ref.connection is not None
                and namemap.get(ref.connection, ref.connection) not in connections
            ):
                return False
    for torsion in res.torsions:
        refs = (torsion.a, torsion.b, torsion.c, torsion.d)
        if any(ref.connection in connections for ref in refs) and any(
            ref.atom is not None and ref.atom not in atoms for ref in refs
        ):
            return False
    return True


def _do_patch(  # noqa: C901
    res, variant, resgraph, patchgraph, marked, *, _prepared=None
):
    if _prepared is None:
        _prepared = _prepare_variant(variant)
    if _prepared.add_conn_names and any(
        c.name in _prepared.add_conn_names for c in res.connections
    ):
        return [], []
    if _prepared.add_atom_names and any(
        a.alt_name in _prepared.add_atom_names for a in res.atom_aliases
    ):
        return [], []

    added, modded_tpl, deleted_tpl = (
        _prepared.added,
        _prepared.modded,
        _prepared.deleted,
    )
    assert len(modded_tpl) + len(deleted_tpl) > 0, (
        "Patch " + variant.name + " does not modify any atoms!"
    )

    namemaps = _pattern_namemaps(
        variant, resgraph, patchgraph, res, _prepared=_prepared
    )
    assert len(namemaps) <= 1, (
        f"Patch {variant.name} applies to residue {res.name} multiple times, "
        f"matching the atom sets "
        f"{[[m[x] for x in modded_tpl] for m in namemaps]}. Narrow the pattern, or "
        f"scope the patch with applies_to."
    )

    newreses, newmarked = [], []
    for namemap in namemaps:
        newmark = list(marked)
        modded = [namemap[x] for x in modded_tpl]
        deleted = [namemap[x] for x in deleted_tpl]
        gone = set(deleted)

        if gone:
            for i, j, *_ in res.bonds:
                if i in gone and j not in gone:
                    modded.append(j)
                if j in gone and i not in gone:
                    modded.append(i)

        connection_only = _prepared.connection_only
        nonkinematic_only = _prepared.nonkinematic_only
        blocking = {
            x.lstrip(CREATED + ANCHORED)
            for x in newmark
            if not (
                nonkinematic_only
                or (x.startswith((CREATED, ANCHORED)) and connection_only)
            )
        }
        if set(modded) & blocking:
            continue
        if gone and any(c.atom in gone and c.name not in gone for c in res.connections):
            continue
        if not _patch_preserves_torsion_support(res, variant, namemap, deleted):
            continue

        newres = attr.evolve(res, name=res.name + ":" + variant.display_name)

        removed = {namemap[a] for a in variant.remove_atoms if a in namemap}
        if removed:
            rg = (
                resgraph
                if isinstance(resgraph, _CompactResGraph)
                else _compile_nx_resgraph(resgraph)
            )
            stranded = sorted(
                name
                for name, elem in rg.elements.items()
                if elem in ("H", "D")
                and name not in removed
                and rg.adj[name]
                and rg.adj[name] <= removed
            )
            if stranded:
                namemap = {**namemap, **{name: name for name in stranded}}
                remove_atoms = (*variant.remove_atoms, *stranded)
            else:
                remove_atoms = variant.remove_atoms
        else:
            remove_atoms = ()

        removed_names = {namemap[atom] for atom in remove_atoms}
        rebonded = (
            {
                other
                for a, b, *_ in res.bonds
                for endpoint, other in ((a, b), (b, a))
                if endpoint in removed_names and other not in removed_names
            }
            if removed_names
            else set()
        )
        newres = _remove_atoms(newres, removed_names)

        explicit_charge = set()
        if variant.modify_atoms:
            mod_by_name = {}
            for atom in variant.modify_atoms:
                evolved = attr.evolve(atom, name=namemap[atom.name])
                if evolved.formal_charge is not None:
                    explicit_charge.add(evolved.name)
                mod_by_name[evolved.name] = evolved
            newres.atoms = tuple(mod_by_name.get(x.name, x) for x in newres.atoms)

        if variant.add_atoms:
            for atom in variant.add_atoms:
                if atom.formal_charge is not None:
                    explicit_charge.add(atom.name)
            newres.atoms = (*newres.atoms, *variant.add_atoms)

        if variant.add_atom_aliases:
            claimed = {a.name for a in newres.atoms} | {
                a.alt_name for a in res.atom_aliases
            }
            newres.atom_aliases += tuple(
                a for a in variant.add_atom_aliases if a.alt_name not in claimed
            )

        if variant.add_connections:
            newconns = []
            for c in variant.add_connections:
                if c.atom in namemap:
                    c = attr.evolve(c, atom=namemap[c.atom])
                if c.kinematic:
                    rebonded.add(c.atom)
                newconns.append(c)
            newres.connections = (*newres.connections, *newconns)

        if variant.add_bonds:
            newbonds = []
            for bond in variant.add_bonds:
                i = namemap.get(bond[0], bond[0])
                j = namemap.get(bond[1], bond[1])
                rebonded.update((i, j))
                newbonds.append((i, j, bond[2], bond[3] if len(bond) > 3 else False))
            newres.bonds = (*newres.bonds, *newbonds)

        rebonded -= explicit_charge
        if rebonded and any(
            a.name in rebonded and a.formal_charge is not None for a in newres.atoms
        ):
            newres.atoms = tuple(
                (
                    attr.evolve(a, formal_charge=None)
                    if a.name in rebonded and a.formal_charge is not None
                    else a
                )
                for a in newres.atoms
            )

        newres.icoors = _update_icoor(
            newres.icoors, variant.icoors, remove_atoms, namemap
        )
        _assert_no_orphaned_icoors(
            newres.icoors,
            removed_names - _prepared.add_atom_names,
            newres.name,
        )

        if variant.add_torsions:
            newres.torsions = (
                *newres.torsions,
                *(
                    attr.evolve(
                        t,
                        a=attr.evolve(t.a, atom=namemap.get(t.a.atom, t.a.atom)),
                        b=attr.evolve(t.b, atom=namemap.get(t.b.atom, t.b.atom)),
                        c=attr.evolve(t.c, atom=namemap.get(t.c.atom, t.c.atom)),
                        d=attr.evolve(t.d, atom=namemap.get(t.d.atom, t.d.atom)),
                    )
                    for t in variant.add_torsions
                ),
            )
        if variant.add_chi_samples:
            newres.chi_samples = (*newres.chi_samples, *variant.add_chi_samples)

        changed = {
            namemap.get(x, x)
            for x in (
                *(i.name for i in variant.icoors),
                *(c.atom for c in variant.add_connections),
            )
        }
        newmark.extend(x if x in changed else ANCHORED + x for x in modded)
        newmark.extend(CREATED + a for a in added)
        if gone:
            newmark = [x for x in newmark if x.lstrip(CREATED + ANCHORED) not in gone]

        newreses.append(newres)
        newmarked.append(newmark)

    return newreses, newmarked


def _donor_patch_order(variant):
    if variant.add_connections:
        first = variant.add_connections[0]
        if not first.kinematic and first.name.startswith("metal_"):
            return first.name
    return ""


def _patch_residue(res, variants, graph_builder, *, _prepared_map=None):
    """Return res plus every variant form of it."""
    applicable = [v for v in variants if v.applies_to.matches(res)]
    applicable.sort(key=_donor_patch_order)
    if _prepared_map is not None:
        prepared = [_prepared_map[id(v)] for v in applicable]
    else:
        prepared = [_prepare_variant(v) for v in applicable]

    resvariants = [res]
    frontier = [(res, (), [])]
    seen_tags = {()}
    while frontier:
        next_frontier = []
        for res_i, name_i, mark_i in frontier:
            resgraph = None
            for pv in prepared:
                variant = pv.variant
                newtag = tuple(sorted((*name_i, variant.name)))
                if newtag in seen_tags:
                    continue
                if resgraph is None:
                    resgraph = graph_builder._compact_from_raw_res(res_i)
                patched_reses, mark_i_new = _do_patch(
                    res_i, variant, resgraph, pv.pattern, mark_i, _prepared=pv
                )
                if patched_reses:
                    seen_tags.add(newtag)
                    resvariants.extend(patched_reses)
                    for patched_res, new_mark in zip(patched_reses, mark_i_new):
                        next_frontier.append((patched_res, newtag, new_mark))

            if resgraph is None:
                atomtypedict = graph_builder.atomtypedict
                for atom in res_i.atoms:
                    atomtypedict[atom.atom_type]

        frontier = next_frontier
    return resvariants


@attr.s(auto_attribs=True)
class PatchedChemicalDatabase:
    """Chemical database containing residue types after variant application."""

    _tmol_host_only = True

    element_types: Tuple[Element, ...]
    atom_types: Tuple[AtomType, ...]
    residues: Tuple[RawResidueType, ...]
    variants: Tuple[VariantType, ...]
    name3_aliases: Tuple[Name3Alias, ...] = attr.ib(default=(), kw_only=True)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_parent_db", None)
        state.pop("_prefix_len", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._parent_db = None
        self._prefix_len = 0

    @classmethod
    def from_chem_db(cls, chemdb: ChemicalDatabase) -> "PatchedChemicalDatabase":
        graph = RestypeGraphBuilder({x.name: x.element for x in chemdb.atom_types})
        for variant in chemdb.variants:
            _validate_patch(variant)
        prepared_map = {id(v): _prepare_variant(v) for v in chemdb.variants}

        patched_residues = []
        for res in chemdb.residues:
            _validate_raw_residue(res)
            forms = _patch_residue(
                res, chemdb.variants, graph, _prepared_map=prepared_map
            )
            for form in forms[1:]:
                _validate_raw_residue(form)
            patched_residues.extend(forms)

        return cls(
            element_types=chemdb.element_types,
            atom_types=chemdb.atom_types,
            residues=patched_residues,
            variants=chemdb.variants,
            name3_aliases=chemdb.name3_aliases,
        )

    def _merge_variants(self, variants, atom_types=None):
        atom_types = self.atom_types if atom_types is None else tuple(atom_types)
        known = {v.name for v in self.variants}
        extra = tuple(v for v in (variants or ()) if v.name not in known)
        all_variants = (*self.variants, *extra)
        graph = RestypeGraphBuilder({x.name: x.element for x in atom_types})
        return atom_types, extra, all_variants, graph

    def _extended(self, added, *, atom_types, variants) -> "PatchedChemicalDatabase":
        result = attr.evolve(
            self,
            atom_types=atom_types,
            residues=(*self.residues, *added),
            variants=variants,
        )
        result._parent_db = weakref.ref(self)
        result._prefix_len = len(self.residues)
        return result

    def with_variants_applied(
        self, variants: Iterable[VariantType]
    ) -> "PatchedChemicalDatabase":
        """Return a copy with new patches applied to the residues already held."""
        atom_types, extra, all_variants, graph = self._merge_variants(variants)
        if not extra:
            return self
        prepared_map = {id(v): _prepare_variant(v) for v in all_variants}
        present = {res.name for res in self.residues}
        added = []
        for res in self.residues:
            if ":" in res.name or not any(v.applies_to.matches(res) for v in extra):
                continue
            for form in _patch_residue(
                res, all_variants, graph, _prepared_map=prepared_map
            ):
                if form.name not in present:
                    added.append(form)
                    present.add(form.name)
        return self._extended(added, atom_types=atom_types, variants=all_variants)

    def with_added_residues(
        self,
        residues: Iterable[RawResidueType],
        atom_types: Iterable[AtomType] | None = None,
        variants: Iterable[VariantType] | None = None,
    ) -> "PatchedChemicalDatabase":
        """Return a copy with residues patched and appended."""
        atom_types, _, all_variants, graph = self._merge_variants(variants, atom_types)
        prepared_map = {id(v): _prepare_variant(v) for v in all_variants}
        added = [
            form
            for res in residues
            for form in _patch_residue(
                res, all_variants, graph, _prepared_map=prepared_map
            )
        ]
        return self._extended(added, atom_types=atom_types, variants=all_variants)
