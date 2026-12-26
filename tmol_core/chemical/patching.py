from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

from typing import Tuple
import weakref

from tmol_core.chemical import (
    Element,
    AtomType,
    RawResidueType,
    VariantType,
    ChemicalDatabase,
    Icoor,
    Name3Alias,
)

from tmol_core.extern.pysmiles import read_smiles

import attr

import networkx as nx


class _CompactResGraph:
    __slots__ = (
        "nodes",
        "elements",
        "adj",
        "adj_list",
        "by_element",
        "wildcard_nodes",
        "edges",
        "_nx_graph",
    )

    def __init__(
        self,
        nodes,
        elements,
        adj,
        adj_list,
        by_element,
        wildcard_nodes,
        edges,
    ):
        self.nodes = nodes
        self.elements = elements
        self.adj = adj
        self.adj_list = adj_list
        self.by_element = by_element
        self.wildcard_nodes = wildcard_nodes
        self.edges = edges
        self._nx_graph = None

    def to_nx(self) -> nx.Graph:
        if self._nx_graph is None:
            mol = nx.Graph()
            elements = self.elements
            for n in self.nodes:
                elem = elements[n]
                if elem is None:
                    mol.add_node(n)
                else:
                    mol.add_node(n, element=elem)
            for u, v in self.edges:
                mol.add_edge(u, v)
            self._nx_graph = mol
        return self._nx_graph


@dataclass(frozen=True, slots=True)
class _CompactPattern:
    nodes: tuple
    check_order: tuple
    names: MappingProxyType
    elements: MappingProxyType
    placeholders: MappingProxyType
    adj: MappingProxyType
    edges: tuple

    def to_nx(self) -> nx.Graph:
        mol = nx.Graph()
        names = self.names
        elements = self.elements
        for n in self.nodes:
            elem = elements[n]
            if elem is None:
                mol.add_node(n, name=names[n])
            else:
                mol.add_node(n, name=names[n], element=elem)
        for u, v in self.edges:
            mol.add_edge(u, v)
        return mol


def _elem_filter_rank(elem) -> int:
    if elem is None:
        return 4
    if elem.startswith("{"):
        return 0
    if elem in ("C", "H"):
        return 3
    if elem in ("N", "O"):
        return 2
    return 1


def _atoms_match(x, y):
    return "element" not in y or "element" not in x or x["element"] == y["element"]


def _compile_nx_resgraph(resgraph) -> _CompactResGraph:
    nodes = tuple(resgraph.nodes())
    elements = {}
    adj = {}
    adj_list = {}
    by_element: dict = {}
    wildcard_nodes = []
    for n, data in resgraph.nodes(data=True):
        elem = data.get("element")
        elements[n] = elem
        if elem is None:
            wildcard_nodes.append(n)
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
        tuple(wildcard_nodes),
        tuple(resgraph.edges()),
    )


def _compile_nx_pattern(patchgraph) -> _CompactPattern:
    nodes = tuple(patchgraph.nodes())
    names = {}
    elements = {}
    placeholders = {}
    adj = {}
    for n, data in patchgraph.nodes(data=True):
        names[n] = data["name"]
        elements[n] = data.get("element")
        placeholders[n] = "<" + data["name"] + ">"
        adj[n] = tuple(patchgraph.neighbors(n))
    check_order = tuple(sorted(nodes, key=lambda n: _elem_filter_rank(elements[n])))
    return _CompactPattern(
        nodes=nodes,
        check_order=check_order,
        names=MappingProxyType(names),
        elements=MappingProxyType(elements),
        placeholders=MappingProxyType(placeholders),
        adj=MappingProxyType(adj),
        edges=tuple(patchgraph.edges()),
    )


@lru_cache(maxsize=256)
def _compiled_pattern(pattern: str) -> _CompactPattern:
    return _compile_nx_pattern(
        read_smiles(pattern, explicit_hydrogen=True, do_fill_valence=False)
    )


# build a graph from a restype
class RestypeGraphBuilder:
    def __init__(self, atomtypedict):
        self.atomtypedict = atomtypedict

    def from_raw_res(self, r):
        mol = nx.Graph()
        for x in r.atoms:
            mol.add_node(x.name, element=self.atomtypedict[x.atom_type])
        for x in r.bonds:
            mol.add_edge(x[0], x[1])
        for x in r.connections:
            mol.add_node(x.name, element="{" + x.name + "}")
            mol.add_edge(x.name, x.atom)
        return mol

    def _compact_from_raw_res(self, r) -> _CompactResGraph:
        atomtypedict = self.atomtypedict
        nodes = []
        elements = {}
        adj_sets: dict = {}
        adj_lists: dict = {}
        by_element: dict = {}
        edges = []

        for x in r.atoms:
            name = x.name
            elem = atomtypedict[x.atom_type]
            if name not in adj_sets:
                nodes.append(name)
                adj_sets[name] = set()
                adj_lists[name] = []
                by_element.setdefault(elem, []).append(name)
            elif elements.get(name) != elem:
                old = elements.get(name)
                if old in by_element:
                    by_element[old].remove(name)
                by_element.setdefault(elem, []).append(name)
            elements[name] = elem

        for x in r.bonds:
            u, v = x[0], x[1]
            if u not in adj_sets:
                nodes.append(u)
                adj_sets[u] = set()
                adj_lists[u] = []
                elements[u] = None
            if v not in adj_sets:
                nodes.append(v)
                adj_sets[v] = set()
                adj_lists[v] = []
                elements[v] = None
            su = adj_sets[u]
            if v not in su:
                su.add(v)
                adj_lists[u].append(v)
            sv = adj_sets[v]
            if u not in sv:
                sv.add(u)
                adj_lists[v].append(u)
            edges.append((u, v))

        for x in r.connections:
            name = x.name
            elem = "{" + name + "}"
            if name not in adj_sets:
                nodes.append(name)
                adj_sets[name] = set()
                adj_lists[name] = []
                by_element.setdefault(elem, []).append(name)
            elif elements.get(name) != elem:
                old = elements.get(name)
                if old in by_element:
                    by_element[old].remove(name)
                by_element.setdefault(elem, []).append(name)
            elements[name] = elem
            v = x.atom
            if v not in adj_sets:
                nodes.append(v)
                adj_sets[v] = set()
                adj_lists[v] = []
                elements[v] = None
            su = adj_sets[name]
            if v not in su:
                su.add(v)
                adj_lists[name].append(v)
            sv = adj_sets[v]
            if name not in sv:
                sv.add(name)
                adj_lists[v].append(name)
            edges.append((name, v))

        wildcard_nodes = tuple(n for n in nodes if elements[n] is None)
        return _CompactResGraph(
            tuple(nodes),
            elements,
            adj_sets,
            {k: tuple(v) for k, v in adj_lists.items()},
            {k: tuple(v) for k, v in by_element.items()},
            wildcard_nodes,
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
    # a chi sample names a torsion; one whose torsion has just gone with the
    #    atom would name nothing
    remaining = {x.name for x in res.torsions}
    res.chi_samples = tuple(x for x in res.chi_samples if x.chi_dihedral in remaining)

    # atom_downstream_of_conn indexes every mainchain atom, so a patch that drops
    # one (e.g. the DNA 5' terminus dropping P) must drop it here too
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


# remove all atom references from a raw restype
# delete atoms, bonds, torsions, connections, and mainchain entries involving atom
def _remove_atom(res, atom):
    return _remove_atoms(res, {atom})


def _modify_atom(res, atom):
    res.atoms = tuple(x if x.name != atom.name else atom for x in res.atoms)
    return res


# update icoors corresponding to a patch definition
def _update_icoor(res, patch, atoms_remove, namemap):
    new_icoor = []
    for target_i in patch:
        if target_i.source:
            source_name_i = namemap[target_i.source]
            source_idx = [i for i, x in enumerate(res) if x.name == source_name_i]
            source_i = res[source_idx[0]]
        else:
            source_i = Icoor(
                name=None,
                phi=None,
                theta=None,
                d=None,
                parent=None,
                grand_parent=None,
                great_grand_parent=None,
            )

        # a field the patch omits is inherited from its source; only an
        #    absent field is omitted, since 0.0 is a legitimate angle
        def inherited(field):
            value = getattr(target_i, field)
            return getattr(source_i, field) if value is None else value

        def mapped(field):
            name = inherited(field)
            return namemap[name] if name in namemap else name

        icoor_i = Icoor(
            name=namemap.get(target_i.name, target_i.name),
            phi=inherited("phi"),
            theta=inherited("theta"),
            d=inherited("d"),
            parent=mapped("parent"),
            grand_parent=mapped("grand_parent"),
            great_grand_parent=mapped("great_grand_parent"),
        )

        new_icoor.append(icoor_i)

    # create final icoor list, ordered so every icoor follows the ones that
    # frame it -- build_coords_from_icoors reads parents in order. Neither
    # position alone is right: a redefined icoor left where it sat can precede
    # the atoms the patch added for it to hang on, and appended it can follow
    # atoms that hang on it. Sort, keeping the given order among independents.
    removed = {namemap[i] for i in atoms_remove}
    replacements = {i.name: i for i in new_icoor}
    merged = [replacements.pop(x.name, x) for x in res if x.name not in removed]
    merged.extend(replacements.values())
    return tuple(_icoors_in_dependency_order(merged))


def _icoors_in_dependency_order(icoors):
    """Order icoors so each follows the ones it is framed on.

    A stable topological sort: an icoor is emitted once its parent, grandparent
    and great-grandparent have been, and ties keep the incoming order. A frame
    atom no icoor defines -- a connection name -- imposes no constraint.

    The root is exempt from its whole frame, not just from naming itself. A
    residue's root names the next two atoms as its grandparent and
    great-grandparent -- SER's is ``N: N, CA, C`` -- and those name it back, so
    honouring the root's frame makes a three-cycle that stalls the sort on its
    first pass and returns the input untouched. That is inertness dressed as
    conservatism: the caller would silently keep whatever order it had.
    """
    pending = list(icoors)
    defined = {icoor.name for icoor in pending}
    emitted, ordered = set(), []
    while pending:
        deferred = []
        for icoor in pending:
            name = icoor.name
            p = icoor.parent
            if p == name:
                # the root: it is built from nothing, so nothing constrains it
                ordered.append(icoor)
                emitted.add(name)
            elif (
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
            # A cycle among the frames. Leave the remainder as given rather than
            # invent an order; assert_no_orphaned_icoors owns that report.
            ordered.extend(deferred)
            break
        pending = deferred
    return ordered


def _assert_no_orphaned_icoors(icoors, removed, res_name):
    """Every surviving atom must still be framed on atoms that survive.

    A patch removes atoms without looking at what was placed against them, so
    one that takes away an atom another is built from leaves a residue that
    cannot be built at all. Which atom a residue roots its tree at is what
    makes a patch safe -- a nucleotide roots at its 5' oxygen so that losing
    the phosphate before it orphans nothing -- and that is a property of the
    residue and the patch, not something to repair here.
    """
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


# get a list of atoms modified by a patch
def _get_modified_atoms(patch):
    added, modded, deleted = [], [], []

    for i in patch.remove_atoms:
        deleted.append(i)

    for i in patch.add_atoms:
        added.append(i.name)
    for i in patch.modify_atoms:
        modded.append(i.name)
    for i in patch.add_connections:
        modded.append(i.atom)
        added.append(i.name)

    # modded finds all atoms whose CONNECTIVITY or COORDINATES have changed
    for i, j, *_ in patch.add_bonds:
        if i[0] == "<" and i[-1] == ">" and i not in modded:
            modded.append(i)
        if j[0] == "<" and j[-1] == ">" and j not in modded:
            modded.append(j)

    for i in patch.icoors:
        if i.name[0] == "<" and i.name[-1] == ">" and i.name not in modded:
            modded.append(i.name)

    return added, modded, deleted


# validate raw residues
def _validate_raw_residue(res):
    allatoms = set([i.name for i in res.atoms])
    allconns = set([i.name for i in res.connections])

    _validate_raw_residue_atoms(res, allatoms)
    _validate_raw_residue_bonds(res, allatoms)
    _validate_raw_residue_torsions(res, allatoms, allconns)
    _validate_raw_residue_connections(res, allatoms)
    _validate_raw_residue_icoors(res, allatoms, allconns)
    _validate_raw_residue_metal_sites(res, allatoms)


def _validate_raw_residue_metal_sites(res, allatoms):
    """Every metal site names atoms this residue has, and no site is oversubscribed;
    a patch deleting an atom a site names fails here.
    """
    from tmol_core.chemical import GEOMETRY_SITE_COUNT

    for site in res.metal_sites:
        named = (site.metal_atom, *site.internal_satisfiers, *site.site_virts)
        missing = [name for name in named if name not in allatoms]
        if missing:
            raise RuntimeError(
                f"Bad raw residue: {res.name}\n"
                f"Error: metal site on {site.metal_atom} names atoms the residue "
                f"does not have: {', '.join(missing)}"
            )

        virtual = set(res.properties.virtual)
        not_virtual = [name for name in site.site_virts if name not in virtual]
        if not_virtual:
            raise RuntimeError(
                f"Bad raw residue: {res.name}\n"
                f"Error: metal site on {site.metal_atom} marks free sites with "
                f"atoms that are not virtual: {', '.join(not_virtual)}"
            )

        connections = {c.name: c for c in res.connections}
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
            # untemplated: occupancy comes from the structure, so there is no
            # vertex budget to exceed
            continue
        n_named = len(site.internal_satisfiers) + len(site.site_virts)
        if n_named > n_total:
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
    # No duplicate atom names
    if len(allatoms) != len(res.atoms):
        duplicated = {}
        for i, at in enumerate(res.atoms):
            if at.name in duplicated:
                continue
            for j, at2 in enumerate(res.atoms[(i + 1) :]):
                if at.name == at2.name:
                    duplicated[at.name] = duplicated.get(at.name, 0) + 1

        err_msg = "".join(
            [
                f"Bad raw residue: {res.name}\n",
                "Error: duplicated_atom_name; atoms may appear only once\n",
                "Offending atoms:\n",
                "\n".join(
                    [f'    "{x}" appears {duplicated[x] + 1} times' for x in duplicated]
                ),
            ]
        )
        raise RuntimeError(err_msg)


def _validate_raw_residue_bonds(res, allatoms):
    # illegal bonds
    bad_bonds = []
    for i, j, *_ in res.bonds:
        if i not in allatoms:
            bad_bonds.append((i, i, j))
        if j not in allatoms:
            bad_bonds.append((j, i, j))
    if len(bad_bonds) > 0:
        err_msg = "".join(
            [
                f"Bad raw residue: {res.name}\n",
                "Error: illegal_bond; must be between declared atoms\n"
                "Offending atoms:\n",
                "\n".join(
                    [
                        f'    Undeclared atom "{x[0]}" in bond ("{x[1]}", "{x[2]}")'
                        for x in bad_bonds
                    ]
                ),
            ]
        )
        raise RuntimeError(err_msg)


def _validate_raw_residue_torsions(res, allatoms, allconns):
    bad_torsions = []
    for i in res.torsions:
        for a_i in (i.a, i.b, i.c, i.d):
            if a_i.atom is None:
                if a_i.connection is None or a_i.connection not in allconns:
                    bad_torsions.append(("connection", a_i, i))
            else:
                if a_i.atom not in allatoms:
                    bad_torsions.append(("atom", a_i, i))
    if len(bad_torsions) > 0:

        def str_ua(x):
            return x.atom if x.atom is not None else x.connection

        err_msg = "".join(
            [
                f"Bad raw residue: {res.name}\n",
                "Error: illegal_torsion; Torsion atoms must be either ",
                "previously-declared connections or previously-declared atoms\n",
                f'Offending atom{"s" if len(bad_torsions) > 1 else ""}:\n',
                "\n".join(
                    [
                        f'    atom "{str_ua(x[1])}" of'
                        f" ({str_ua(x[2].a)}, {str_ua(x[2].b)},"
                        f" {str_ua(x[2].c)}, {str_ua(x[2].d)})"
                        f" is not a declared {x[0]}"
                        for x in bad_torsions
                    ]
                ),
            ]
        )
        raise RuntimeError(err_msg)


def _validate_raw_residue_connections(res, allatoms):
    bad_conns = []
    for i in res.connections:
        if i.atom not in allatoms:
            bad_conns.append(i)
    if len(bad_conns) > 0:
        err_msg = "".join(
            [
                f"Bad raw residue: {res.name}\n",
                "Error: illegal_connection; connection atom must be previously declared\n",
                f'Offending connection{"s" if len(bad_conns) > 1 else ""}:\n',
                "\n".join(
                    [
                        f'    connection "{x.name}" with undeclared atom "{x.atom}"'
                        for x in bad_conns
                    ]
                ),
            ]
        )
        raise RuntimeError(err_msg)


def _validate_raw_residue_icoors(res, allatoms, allconns):
    bad_icoors = []
    for i in res.icoors:
        if i.name not in allatoms and i.name not in allconns:
            bad_icoors.append((i, "name"))
        for anc in ("parent", "grand_parent", "great_grand_parent"):
            a_i = getattr(i, anc)
            if a_i not in allatoms and a_i not in allconns:
                bad_icoors.append((i, anc))
    if len(bad_icoors) > 0:
        err_msg = "".join(
            [
                f"Bad raw residue: {res.name}\n",
                "Error: illegal_icoor; must reference previoulsy-declared atoms or connections only.\n",
                f'Offending icoor{"s" if len(bad_icoors) > 1 else ""}\n',
                "\n".join(
                    [
                        f'    icoor for {x[0].name}: {x[1]} atom "{getattr(x[0], x[1])}" undeclared'
                        for x in bad_icoors
                    ]
                ),
            ]
        )
        raise RuntimeError(err_msg)


def _validate_patch(patch):
    """Validate a given patch object or raise a RuntimeException"""
    addedatoms = set([i.name for i in patch.add_atoms])
    added_ats_and_conns = addedatoms.union(set([i.name for i in patch.add_connections]))

    _validate_patch_fields(patch)
    _validate_patch_scope(patch)
    _validate_patch_atom_references(
        patch, "remove_atoms", "remove_nonreference_atom", lambda x: x
    )
    _validate_patch_atom_references(
        patch, "modify_atoms", "modify_nonreference_atom", lambda x: x.name
    )
    _validate_patch_atom_aliases(patch, addedatoms)
    _validate_patch_bonds(patch, added_ats_and_conns)
    _validate_patch_icoors(patch, added_ats_and_conns)


def _validate_patch_scope(patch):
    """A patch naming atoms outright must name the one residue type it means."""
    if patch.pattern:
        return
    base_names = patch.applies_to.base_names
    if not base_names or len(base_names) != 1:
        raise RuntimeError(
            f"Bad patch: {patch.name}\n"
            "Error: a patch with no pattern names atoms outright, so it must "
            "be scoped with applies_to.base_names to exactly one residue type."
        )


def _validate_patch_fields(patch):
    # make sure all fields are defined
    missing = []
    required_attrs = [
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
    ]
    for attribute in required_attrs:
        if getattr(patch, attribute) is None:
            missing.append(attribute)
    if len(missing) > 0:
        err_msg = "".join(
            [
                f"Bad patch: {patch.name}\n",
                "Error: Undefined field",
                ("s: " if len(missing) > 1 else ": "),
                ", ".join(missing),
            ]
        )
        raise RuntimeError(err_msg)


def _validate_patch_atom_references(
    patch, atom_list_attribute_name, error_name, get_atom_name
):
    bad_atom_inds = []
    atom_list = getattr(patch, atom_list_attribute_name)
    for i in range(len(atom_list)):
        if (
            get_atom_name(atom_list[i])[0] != "<"
            or get_atom_name(atom_list[i])[-1] != ">"
        ):
            bad_atom_inds.append(i)
    if len(bad_atom_inds) > 0:
        err_msg = "".join(
            [
                f"Bad patch: {patch.name}\n",
                f"Error: {error_name}; ",
                f'atoms listed with "{atom_list_attribute_name}" must begin with "<" and end with ">".\n',
                "Offending atoms: ",
                ",".join([get_atom_name(atom_list[i]) for i in bad_atom_inds]),
            ]
        )
        raise RuntimeError(err_msg)


def _validate_patch_atom_aliases(patch, addedatoms):
    # make sure that aliases are for new atoms
    bad_aliases = []
    for i in patch.add_atom_aliases:
        if i.name not in addedatoms:
            bad_aliases.append(i)

    if len(bad_aliases) > 0:
        err_msg = "".join(
            [
                f"Bad patch {patch.name}\n",
                "Error: illegal_add_alias. "
                "Added atom alias must refer to newly added atoms. "
                "Bad add_atom_aliases from: ",
                ", ".join([f'"{x.name}" --> "{x.alt_name}"' for x in bad_aliases]),
            ]
        )
        raise RuntimeError(err_msg)


def _validate_patch_bonds(patch, added_ats_and_conns):
    # make sure all bonds are references or added atoms
    bad_bonds = []
    for i, j, *_ in patch.add_bonds:
        if (i[0] != "<" or i[-1] != ">") and (i not in added_ats_and_conns):
            bad_bonds.append((i, j))
    if len(bad_bonds) > 0:
        err_msg = "".join(
            [
                f"Bad patch {patch.name}\n",
                "Error: illegal bond; "
                "first atom in each bond must be either atom reference ",
                '(start with "<" and end with ">") or an added atom.\n',
                "Offending bonds: ",
                ", ".join([f'("{x[0]}" "{x[1]}")' for x in bad_bonds]),
            ]
        )
        raise RuntimeError(err_msg)


def _validate_patch_icoors(patch, added_ats_and_conns):
    # make sure all icoors are references or added atoms
    bad_icoors = []
    for i in patch.icoors:
        if (i.name[0] != "<" or i.name[-1] != ">") and (
            i.name not in added_ats_and_conns
        ):
            bad_icoors.append(("name", i))
        for anc in ("source", "parent", "grand_parent", "great_grand_parent"):
            a_i = getattr(i, anc)
            if a_i is None:
                # ok for source to be None, ok for p, gp, ggp to be None if source is given
                if anc != "source" and getattr(i, "source") is None:
                    bad_icoors.append((anc, i))
                continue
            if (a_i[0] != "<" or a_i[-1] != ">") and (a_i not in added_ats_and_conns):
                bad_icoors.append((anc, i))
    if len(bad_icoors) > 0:
        added_ats_and_conns_list = sorted(added_ats_and_conns)
        err_msg = "".join(
            [
                f"Bad patch {patch.name}\n",
                "Error: illegal_icoor; ",
                "icoor atoms must be for either atom reference ",
                '(start with "<" and end with ">") or an added atom / connection,\n'
                'and ancestor atoms may only be omitted (i.e. "None") if the "source" atom is provided\n'
                "Offending icoors:\n",
                "\n".join(
                    [
                        f'    Icoor for {x[1].name} with atom reference "{x[0]}" of "{getattr(x[1], x[0])}"'
                        for x in bad_icoors
                    ]
                ),
                "\nWhere the added atom / connection list is: ",
                ", ".join([f'"{x}"' for x in added_ats_and_conns_list]),
            ]
        )
        raise RuntimeError(err_msg)


def _consumed_placeholders(variant) -> set[str]:
    """Return all atom/connection names that the patch resolves through namemap."""
    consumed: set[str] = set(variant.remove_atoms)
    for atom in variant.modify_atoms:
        consumed.add(atom.name)
    for conn in variant.add_connections:
        consumed.add(conn.atom)
    for bond in variant.add_bonds:
        consumed.add(bond[0])
        consumed.add(bond[1])
    for ic in variant.icoors:
        for field in (
            ic.name,
            ic.source,
            ic.parent,
            ic.grand_parent,
            ic.great_grand_parent,
        ):
            if field is not None:
                consumed.add(field)
    for torsion in variant.add_torsions:
        for ref in (torsion.a, torsion.b, torsion.c, torsion.d):
            if ref.atom is not None:
                consumed.add(ref.atom)
            if ref.connection is not None:
                consumed.add(ref.connection)
    return consumed


def _nx_pattern_namemaps(resgraph, patchgraph, modded_tuple, expected_count=None):
    nx_rg = resgraph if isinstance(resgraph, nx.Graph) else resgraph.to_nx()
    nx_pg = patchgraph if isinstance(patchgraph, nx.Graph) else patchgraph.to_nx()
    gm = nx.algorithms.isomorphism.GraphMatcher(nx_rg, nx_pg, node_match=_atoms_match)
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


def _pattern_namemaps(variant, resgraph, patchgraph, res=None):  # noqa: C901
    """Each distinct way the patch's pattern binds to the residue.

    A namemap sends every pattern placeholder to the name it matched, which is
    an atom's or, at a connection, the connection's. Two bindings that modify
    the same atoms are one binding found twice.

    A patch with no pattern names the residue's atoms outright: ``<OG>`` is the
    atom called OG. Generated patches are written that way, since a pattern
    cannot tell one hydroxyl of a sugar from another.
    """
    if patchgraph is None:
        # the residue's own atoms, hydrogens included; resgraph carries only
        #    the heavy ones a SMILES pattern can match
        names = [atom.name for atom in res.atoms] + [c.name for c in res.connections]
        namemap = {"<" + str(name) + ">": name for name in names}
        added, modded, deleted = _get_modified_atoms(variant)
        # a pattern stops matching once its atoms are gone; so does this
        if any(
            name not in namemap for name in (*modded, *deleted) if name not in added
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
    p_adj = pg.adj
    p_elems = pg.elements
    p_placeholders = pg.placeholders

    # Compute feasible residue candidates per pattern node (element + degree + self-loop).
    # Check rare/connection elements first so non-matching patterns exit on node 0.
    cands: dict = {}
    cands_set: dict = {}
    for v in pg.check_order:
        p_nbrs = p_adj[v]
        p_deg = len(p_nbrs)
        has_self = v in p_nbrs
        elem = p_elems[v]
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
        cands[v] = feasible
        cands_set[v] = set(feasible)

    # Choose a connected search order starting from the most constrained pattern node.
    remaining = list(p_nodes)
    order = []
    placed_idx: dict = {}
    back_neighbors: list[tuple[int, ...]] = []
    while remaining:
        if placed_idx:
            connected = [
                v for v in remaining if any(nb in placed_idx for nb in p_adj[v])
            ]
        else:
            connected = []
        pool = connected if connected else remaining
        best = min(
            pool,
            key=lambda v: (
                len(cands[v]),
                -sum(1 for nb in p_adj[v] if nb in placed_idx),
                -len(p_adj[v]),
            ),
        )
        remaining.remove(best)
        placed_idx[best] = len(order)
        order.append(best)
        back_neighbors.append(
            tuple(
                placed_idx[nb] for nb in p_adj[best] if nb in placed_idx and nb != best
            )
        )

    ordered_cands = [cands[v] for v in order]
    ordered_cands_set = [cands_set[v] for v in order]

    _added, modded, _deleted = _get_modified_atoms(variant)
    modded_tuple = tuple(modded)
    ph_to_search = {p_placeholders[v]: i for i, v in enumerate(order)}
    modded_idx = tuple(ph_to_search[x] for x in modded_tuple)
    modded_set = set(modded_tuple)
    extra_consumed_idx = tuple(
        ph_to_search[x]
        for x in sorted(_consumed_placeholders(variant))
        if x in ph_to_search and x not in modded_set
    )
    ordered_phs = tuple(p_placeholders[v] for v in order)

    # Stream monomorphisms and deduplicate on the fly so highly symmetric graphs
    # (e.g. neopentane) never materialize all embeddings in memory. If a patch
    # consumes placeholders omitted from mod_key (deletions, icoors, torsions,
    # connections, bonds) and encounters competing embeddings that disagree on
    # any of them for the same mod_key, delegate to streaming NetworkX
    # GraphMatcher (stopping once all distinct mod_keys are found) so the
    # representative matches the installed NetworkX version identically.
    seen_mod: dict | set = {} if extra_consumed_idx else set()
    namemaps: list[dict] = []
    ambiguous = False
    mapped = [None] * n_pat
    used: set = set()

    def _search(depth: int) -> None:
        nonlocal ambiguous
        if depth == n_pat:
            mod_key = tuple(mapped[i] for i in modded_idx)
            if extra_consumed_idx:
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
                other_adj = tuple(r_adj[mapped[b]] for b in backs[1:])
                for u in r_adj_list[mapped[b0]]:
                    if (
                        u in cset
                        and u not in used
                        and all(u in adj_s for adj_s in other_adj)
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
            resgraph, patchgraph, modded_tuple, expected_count=len(seen_mod)
        )
    return namemaps


def _patch_preserves_torsion_support(res, variant, namemap, deleted):
    """A combination must retain the references of its connected torsions."""
    atoms = ({a.name for a in res.atoms} - set(deleted)) | {
        a.name for a in variant.add_atoms
    }
    connections = ({c.name for c in res.connections} - set(deleted)) | {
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


# marks an atom a patch created, as against one it modified
CREATED = "+"
# marks an atom a patch only bonded to or took a neighbor from, leaving the
#    atom itself (its type, its placement) as it was
ANCHORED = "~"


def _only_adds_connections(variant):
    return bool(variant.add_connections) and not (
        variant.add_atoms
        or variant.remove_atoms
        or variant.modify_atoms
        or variant.add_bonds
        or variant.icoors
    )


# apply a patch to a rawresidue
#    res, resgraph - base residue, graph
#    variant, patchgraph - patch variant, patch graph
#    marked - atoms modified in the base residue
# returns:
#    newreses - list of new residues produced by the patch (currently only support for 1)
#    newmarked - updated list of modified atoms in new residue
def _do_patch(res, variant, resgraph, patchgraph, marked):  # noqa: C901
    added, modded, deleted = _get_modified_atoms(variant)
    # Connection-only patches may follow a retyping patch, but must not apply
    # twice or replace a connection already supplied by another patch.
    if {c.name for c in variant.add_connections} & {c.name for c in res.connections}:
        return [], []
    # Source atom names are resolved across all variants of one name3.
    # A patch cannot reclaim an alias as a different physical atom (e.g.
    # an internal nucleotide mapping OP3 to OP2 and a terminal OP3).
    if {a.name for a in variant.add_atoms} & {a.alt_name for a in res.atom_aliases}:
        return [], []
    assert len(modded) + len(deleted) > 0, (
        "Patch " + variant.name + " does not modify any atoms!"
    )

    namemaps = _pattern_namemaps(variant, resgraph, patchgraph, res)

    # fd: this could be supported in the future, with a few issues to work out
    #    -if the patch adds atoms, we need to figure out how to ensure unique names
    #    -need a patch naming scheme if a patch applied twice
    assert len(namemaps) <= 1, (
        f"Patch {variant.name} applies to residue {res.name} multiple times, "
        f"matching the atom sets "
        f"{[[m[x] for x in modded] for m in namemaps]}. Narrow the pattern, or "
        f"scope the patch with applies_to."
    )

    # apply patches
    newreses, newmarked = [], []
    for namemap in namemaps:
        newmark = list(marked)
        modded = [namemaps[0][x] for x in modded]
        deleted = [namemaps[0][x] for x in deleted]

        # -1. Add atoms bonded to deleted atoms to modded set
        #     needs to be done after name map
        for i, j, *_ in res.bonds:
            if i in deleted and j not in deleted:
                modded.append(j)
            if j in deleted and i not in deleted:
                modded.append(i)

        # A non-kinematic connection does not overwrite an earlier atom retyping
        # (e.g. the neutral NH2 terminus). It may attach after that patch too.
        connection_only = _only_adds_connections(variant)
        nonkinematic_only = connection_only and all(
            not connection.kinematic for connection in variant.add_connections
        )
        # 0. check if we've already modified any of these atoms; a patch only adding
        #    connections may attach to an atom another created (1YJO) or anchored (2G8F)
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

        # a patch cannot delete an atom a connection it keeps sits on (7EOH: the
        #    phosphate oxygens its Mg ions bond)
        gone = set(deleted)
        if any(c.atom in gone and c.name not in gone for c in res.connections):
            continue

        if not _patch_preserves_torsion_support(res, variant, namemap, deleted):
            continue

        newres = attr.evolve(res, name=res.name + ":" + variant.display_name)

        # hydrogens on removed atoms go with them; a prepared residue can carry
        #    some where canonical ones do not (7KW4 A:2 XY7's HOP1/HOP2)
        removed = {namemap[a] for a in variant.remove_atoms if a in namemap}
        if isinstance(resgraph, _CompactResGraph):
            stranded = sorted(
                name
                for name, element in resgraph.elements.items()
                if element in ("H", "D")
                and name not in removed
                and resgraph.adj[name]
                and resgraph.adj[name] <= removed
            )
        else:
            stranded = sorted(
                name
                for name, element in resgraph.nodes(data="element")
                if element in ("H", "D")
                and name not in removed
                and resgraph[name]
                and set(resgraph[name]) <= removed
            )
        namemap = {**namemap, **{name: name for name in stranded}}
        remove_atoms = (*variant.remove_atoms, *stranded)

        # 1. remove atoms
        removed_names = {namemap[atom] for atom in remove_atoms}
        rebonded = {
            other
            for a, b, *_ in res.bonds
            for endpoint, other in ((a, b), (b, a))
            if endpoint in removed_names and other not in removed_names
        }
        newres = _remove_atoms(newres, removed_names)

        explicit_charge = set()
        for atom in variant.modify_atoms:
            atom = attr.evolve(atom, name=namemap[atom.name])
            if atom.formal_charge is not None:
                explicit_charge.add(atom.name)
            newres = _modify_atom(newres, atom)

        # 2. add atoms
        for atom in variant.add_atoms:
            if atom.formal_charge is not None:
                explicit_charge.add(atom.name)
        newres.atoms = (*newres.atoms, *variant.add_atoms)

        # A patch cannot repurpose a real atom name or an existing alias.
        if variant.add_atom_aliases:
            claimed = {a.name for a in newres.atoms}
            claimed.update(a.alt_name for a in res.atom_aliases)
            newres.atom_aliases += tuple(
                a for a in variant.add_atom_aliases if a.alt_name not in claimed
            )

        # 3. add connections
        newconnections = []
        for i in variant.add_connections:
            if i.atom in namemap:
                i = attr.evolve(i, atom=namemap[i.atom])
            if i.kinematic:
                rebonded.add(i.atom)
            newconnections.append(i)
        newres.connections = (*newres.connections, *newconnections)

        # 4. add bonds
        newbonds = []
        for bond in variant.add_bonds:
            i, j, btype = bond[0], bond[1], bond[2]
            is_ring = bond[3] if len(bond) > 3 else False
            if i in namemap:
                i = namemap[i]
            if j in namemap:
                j = namemap[j]
            rebonded.update((i, j))
            newbonds.append((i, j, btype, is_ring))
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

        # 5. update icoors
        newres.icoors = _update_icoor(
            newres.icoors, variant.icoors, remove_atoms, namemap
        )
        _assert_no_orphaned_icoors(
            newres.icoors,
            # an atom the patch removes and adds again under the same name --
            #    a carboxy terminus does that with its carbonyl oxygen -- has
            #    not gone anywhere
            {namemap[i] for i in remove_atoms if i in namemap}
            - {a.name for a in variant.add_atoms},
            newres.name,
        )

        # 5b. add torsions and the chi samples that name them
        newtorsions = []
        for torsion in variant.add_torsions:
            ats = {
                x: attr.evolve(a, atom=namemap.get(a.atom, a.atom))
                for x, a in (
                    ("a", torsion.a),
                    ("b", torsion.b),
                    ("c", torsion.c),
                    ("d", torsion.d),
                )
            }
            newtorsions.append(attr.evolve(torsion, **ats))
        newres.torsions = (*newres.torsions, *newtorsions)
        newres.chi_samples = (*newres.chi_samples, *variant.add_chi_samples)

        # 6. update modified atoms
        # a) directly modified/added; an atom whose placement or connections the
        #    patch changed, as against one it only anchored or retyped: a retyped
        #    atom may still take a connection (2G8F's 3' O3' hydroxyl binds Mg)
        changed = {
            namemap.get(x, x)
            for x in (
                *(i.name for i in variant.icoors),
                *(c.atom for c in variant.add_connections),
            )
        }
        newmark.extend(x if x in changed else ANCHORED + x for x in modded)
        newmark.extend(CREATED + a for a in added)

        # b) removed atoms
        newmark = [x for x in newmark if x.lstrip(CREATED + ANCHORED) not in deleted]

        newreses.append(newres)
        newmarked.append(newmark)

    return newreses, newmarked


def _donor_patch_order(variant):
    # Metal donors arrive on demand, possibly from earlier poses. Apply them
    # in atom order after the ordinary patches, whose relative order matters.
    if variant.add_connections:
        first = variant.add_connections[0]
        if not first.kinematic and first.name.startswith("metal_"):
            return first.name
    return ""


def _patch_residue(res, variants, graph_builder):
    """Return res plus every variant form of it."""
    # resolve against the unpatched residue
    #   BY DESIGN ... a patch can never be made conditional on another
    #   patch having been applied
    applicable = [v for v in variants if v.applies_to.matches(res)]
    applicable.sort(key=_donor_patch_order)

    resvariants = [res]
    frontier = [(res, (), [])]
    seen_tags = {()}
    while frontier:
        next_frontier = []
        for res_i, name_i, mark_i in frontier:
            resgraph = None
            for variant in applicable:
                newtag = tuple(sorted((*name_i, variant.name)))
                if newtag in seen_tags:
                    continue  # we already made this variant

                if resgraph is None:
                    resgraph = graph_builder._compact_from_raw_res(res_i)
                patchgraph = (
                    _compiled_pattern(variant.pattern) if variant.pattern else None
                )
                patched_reses, mark_i_new = _do_patch(
                    res_i, variant, resgraph, patchgraph, mark_i
                )

                if len(patched_reses) > 0:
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


# takes a ChemicalDatabase containing Tuple[RawResidueType] and Tuple[VariantType]
# applies all patches to all residues types
# returns PatchedChemicalDatabase containing only Tuple[RawResidueType]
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
        G = RestypeGraphBuilder({x.name: x.element for x in chemdb.atom_types})

        for variant in chemdb.variants:
            _validate_patch(variant)

        for res in chemdb.residues:
            _validate_raw_residue(res)

        patched_residues = []
        for res in chemdb.residues:
            patched_residues.extend(_patch_residue(res, chemdb.variants, G))

        for res in patched_residues:
            _validate_raw_residue(res)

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

    def with_variants_applied(
        self, variants: Iterable[VariantType]
    ) -> "PatchedChemicalDatabase":
        """Return a copy with new patches applied to the residues already held.

        ``with_added_residues`` patches only what it adds, which is right for a
        patch a new residue brings with it. A conjugation patch instead acts on
        a residue the database already has -- serine gains a connection at OG
        -- so its forms are built here and appended alongside the base.
        """
        _, extra, all_variants, graph = self._merge_variants(variants)
        if not extra:
            return self
        present = {res.name for res in self.residues}
        added = []
        for res in self.residues:
            if ":" in res.name or not any(v.applies_to.matches(res) for v in extra):
                continue
            for form in _patch_residue(res, all_variants, graph):
                if form.name not in present:
                    added.append(form)
                    present.add(form.name)
        result = attr.evolve(
            self, residues=(*self.residues, *added), variants=all_variants
        )
        result._parent_db = weakref.ref(self)
        result._prefix_len = len(self.residues)
        return result

    def with_added_residues(
        self,
        residues: Iterable[RawResidueType],
        atom_types: Iterable[AtomType] | None = None,
        variants: Iterable[VariantType] | None = None,
    ) -> "PatchedChemicalDatabase":
        """Return a copy with residues patched and appended.

        ``variants`` are extra patches the residues bring with them, scoped to
        their own base types; they are kept on the database so a later addition
        is patched against the same set.
        """
        atom_types, _, all_variants, graph = self._merge_variants(variants, atom_types)
        added = [
            form
            for res in residues
            for form in _patch_residue(res, all_variants, graph)
        ]
        result = attr.evolve(
            self,
            atom_types=atom_types,
            residues=(*self.residues, *added),
            variants=all_variants,
        )
        result._parent_db = weakref.ref(self)
        result._prefix_len = len(self.residues)
        return result
