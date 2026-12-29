"""Replace molecular caps with polymer connections and rebuild the atom tree."""

import attr
from collections import deque

import numpy

from tmol_core.chemical import (
    ChemicalProperties,
    Connection,
    PolymerProperties,
    ProtonationProperties,
    RawResidueType,
    Torsion,
    UnresolvedAtom,
)
from tmol_core.chemical.bond_orders import _bond_type_name
from tmol_core.ligand._graph_utils import _bond_adjacency, _icoors_from_coords
from tmol_core.ligand._polymer_profile import PolymerProfile, _glycosidic_torsion_atoms

RAMA_FALLBACK = "ALA"
_adjacency = _bond_adjacency


def _turnable_bonds(bonds, adj, hydrogens) -> frozenset:
    """Return non-ring heavy single bonds with heavy degree > 1 on both ends."""

    def heavy_degree(name):
        return sum(1 for n in adj.get(name, ()) if n not in hydrogens)

    return frozenset(
        frozenset((bond[0], bond[1]))
        for bond in bonds
        if bond[0] not in hydrogens
        and bond[1] not in hydrogens
        and _bond_type_name(bond) == "SINGLE"
        and not (len(bond) > 3 and bond[3])
        and heavy_degree(bond[0]) > 1
        and heavy_degree(bond[1]) > 1
    )


def _tree_edges(adj, start, seen, allowed):
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nbr in adj.get(node, ()):
            if nbr not in seen and allowed(node, nbr):
                yield node, nbr
                seen.add(nbr)
                queue.append(nbr)


def _backbone_atoms(profile):
    return set(profile.mainchain_atoms) | {n for n, _ in profile.backbone_types}


def _sidechain_roots(profile, bonds, adj, kept, hydrogens):
    mainchain = _backbone_atoms(profile)
    declared = profile.sidechain_root_atoms is not None
    roots = profile.sidechain_root_atoms if declared else profile.mainchain_atoms
    turnable = None if declared else _turnable_bonds(bonds, adj, hydrogens)
    return [
        n
        for root in roots
        for n in sorted(adj.get(root, ()))
        if n in kept
        and n not in hydrogens
        and n not in mainchain
        and (
            declared
            or frozenset((root, n)) in turnable
            or any(
                frozenset(e) in turnable
                for e in _tree_edges(adj, n, {root, n}, lambda _, x: x not in mainchain)
            )
        )
    ]


def _backbone_hydrogen_names(profile, adj, hydrogens, taken):
    renames = {}
    for parent in profile.renamed_h_parents:
        if not (attached := sorted(n for n in adj.get(parent, ()) if n in hydrogens)):
            continue
        suffix = parent[1:]
        start = 2 if parent[0] == "C" and len(attached) == 2 else 1
        names = (
            [f"H{suffix}"]
            if len(attached) == 1
            else [f"H{suffix}{start + i}" for i in range(len(attached))]
        )
        if clash := sorted(set(names) & (taken - set(attached))):
            raise ValueError(f"backbone hydrogen name(s) {clash} already in use")
        renames.update(zip(attached, names))
    return renames


def _backbone_atom_types(profile, adj, hydrogens, current):
    types = dict(profile.backbone_types)
    if profile.down is not None and profile.amide_n_types is not None:
        n_atom, (with_h, sub) = profile.down[1], profile.amide_n_types
        types[n_atom] = (
            with_h if any(x in hydrogens for x in adj.get(n_atom, ())) else sub
        )
    for parent, h_type in profile.backbone_h_types:
        for nbr in adj.get(parent, ()):
            if nbr in hydrogens:
                types[nbr] = h_type
    return {name: t for name, t in types.items() if name in current}


def _sidechain_traversal(profile, adj, roots, kept, hydrogens):
    eligible = kept - hydrogens - set(profile.mainchain_atoms)

    def children(node, seen):
        return [n for n in sorted(adj.get(node, ())) if n in eligible and n not in seen]

    def depth(node, seen):
        seen = seen | {node}
        return 1 + max((depth(c, seen) for c in children(node, seen)), default=0)

    index = {}

    def walk(node):
        index[node] = len(index)
        for child in sorted(
            children(node, index), key=lambda n: (-depth(n, {node}), n)
        ):
            if child not in index:
                walk(child)

    for root in roots:
        if root not in index:
            walk(root)
    return index


def _earlier_neighbors(adj, atom, position, limit):
    return [n for n in adj.get(atom, ()) if position.get(n, limit) < limit]


def _chi_torsions(
    profile, restype, adj, kept, hydrogens, roots, rename, elements, borrowed=()
):
    mainchain = set(profile.mainchain_atoms) | {n for n, _ in profile.connections}
    backbone = _backbone_atoms(profile)
    index = _sidechain_traversal(profile, adj, roots, kept, hydrogens)
    candidates = []
    for torsion in restype.torsions:
        raw = (torsion.a.atom, torsion.b.atom, torsion.c.atom, torsion.d.atom)
        if None in raw or any(rename(x) not in kept for x in raw):
            continue
        atoms = [rename(a) for a in raw]
        b, c = atoms[1], atoms[2]
        if (
            {b, c} <= mainchain
            or (b in mainchain and c not in roots)
            or (c in mainchain and b not in roots)
            or (
                {b, c} <= backbone
                and any(
                    n == c
                    for _, n in _tree_edges(
                        adj,
                        b,
                        {b} - {c},
                        lambda a, n: n in backbone and (a, n) != (b, c),
                    )
                )
            )
        ):
            continue
        if index.get(b, -1) > index.get(c, -1):
            atoms, b, c = atoms[::-1], c, b
        if (atoms[3] in hydrogens and elements.get(c) not in ("O", "S")) or (
            outer := index.get(c, -1)
        ) < 0:
            continue
        candidates.append((outer, atoms, torsion.name))

    if profile.polymer_type == "amino_acid":

        def prev_in_chain(x):
            return max(
                _earlier_neighbors(adj, x, index, index.get(x, -1)),
                key=index.__getitem__,
                default=None,
            )

        for atom in sorted(index, key=index.__getitem__, reverse=True):
            onto = sorted(n for n in adj.get(atom, ()) if n in backbone and n in kept)
            if atom in hydrogens or atom not in kept or not onto:
                continue
            c = prev_in_chain(atom)
            b = prev_in_chain(c) if c is not None else None
            if b is not None and len({b, c, atom, onto[0]}) == 4:
                if all({c, atom} != set(a[1:3]) for _, a, _ in candidates):
                    candidates.append(
                        (index[atom], [b, c, atom, onto[0]], "ring_closure")
                    )
                break

    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    lent = {frozenset(atoms[1:3]) for atoms in borrowed}
    ordered = [(list(atoms), None) for atoms in borrowed] + [
        (a, name) for _, a, name in candidates if frozenset(a[1:3]) not in lent
    ]
    torsions, renumbered, proton = [], {}, set()
    for n, (atoms, old_name) in enumerate(ordered, start=1):
        name = f"chi{n}"
        if old_name is not None:
            renumbered[old_name] = name
        torsions.append(Torsion(name, *(UnresolvedAtom(atom=a) for a in atoms)))
        if atoms[3] in hydrogens:
            proton.add(name)
    return torsions, renumbered, proton


def _glycosidic_torsion(profile, adj, elements, kept, chi, renumbered, proton):
    if (name := profile.glycosidic_torsion) is None:
        return (), chi, renumbered, proton
    real = {a for a in kept if elements.get(a) != "H"}
    heavy = {a: real.intersection(ns) for a, ns in adj.items() if a in real}
    atoms = _glycosidic_torsion_atoms(profile, heavy, elements)
    if atoms is None or any(a not in kept for a in atoms):
        return (), chi, renumbered, proton
    bond = {atoms[1], atoms[2]}
    kept_chi = [t for t in chi if {t.b.atom, t.c.atom} != bond]
    renamed = {t.name: f"chi{i}" for i, t in enumerate(kept_chi, start=2)}
    return (
        (Torsion(name, *(UnresolvedAtom(atom=a) for a in atoms)),),
        [attr.evolve(t, name=renamed[t.name]) for t in kept_chi],
        {old: renamed[new] for old, new in renumbered.items() if new in renamed},
        {renamed[n] for n in proton if n in renamed},
    )


def _icoor_mainchain(profile, present):
    """Root at the profile atom so terminal patches cannot orphan the tree."""
    mainchain = [a for a in profile.mainchain_atoms if a in present]
    root = profile.icoor_root
    if root is None or root not in mainchain or not (start := mainchain.index(root)):
        return mainchain
    return mainchain[start:] + mainchain[start - 1 :: -1]


def _icoor_order(profile, roots, adj, kept, hydrogens):
    """Traversal order: mainchain, up, O, sidechain, its H, CA-H, down, N-H."""
    down_name, down_atom = profile.down or (None, None)
    up_name, _ = profile.up or (None, None)
    mainchain = _icoor_mainchain(profile, kept)
    placed = set(mainchain) | set(roots)
    order = [*mainchain, *([up_name] if up_name else ())]
    for add_starts, starts in ((False, mainchain), (True, roots)):
        if add_starts:
            order.extend(starts)
        queue = deque(starts)
        while queue:
            for nbr in sorted(adj.get(queue.popleft(), ())):
                if nbr in kept and nbr not in placed and nbr not in hydrogens:
                    placed.add(nbr)
                    order.append(nbr)
                    queue.append(nbr)
        del queue
    del placed

    def h_on(names):
        return dict.fromkeys(
            n
            for a in names
            for n in sorted(adj.get(a, ()))
            if n in hydrogens and n in kept
        )

    order.extend(
        h_on(
            a
            for i in range(len(mainchain), len(order))
            if (a := order[i]) in kept and a not in hydrogens and a not in mainchain
        )
    )
    order.extend(h_on(a for a in mainchain if a != down_atom))
    if down_name:
        order.extend((down_name, *h_on((down_atom,))))
    if missing := kept - set(order):
        raise ValueError(f"atoms left out of the icoor order: {sorted(missing)}")
    return order


def _parents(profile, adj, order, hydrogens=frozenset()):
    """(parent, grand_parent, great_grand_parent) for each entry in order."""
    mainchain = _icoor_mainchain(profile, set(order))
    pos = {name: i for i, name in enumerate(order)}
    parent = {**dict(profile.connections), mainchain[0]: mainchain[0]}
    for name in order:
        if name not in parent:
            parent[name] = min(
                _earlier_neighbors(adj, name, pos, pos[name]), key=pos.__getitem__
            )

    def sibling(name, par, exclude, heavy_only=False):
        return min(
            (
                n
                for n in _earlier_neighbors(adj, par, pos, pos[name])
                if n not in exclude and (not heavy_only or n not in hydrogens)
            ),
            key=pos.__getitem__,
            default=None,
        )

    result = {}
    for name in order:
        par = parent[name]
        if name == mainchain[0]:
            gp = mainchain[1] if len(mainchain) > 1 else par
            result[name] = (par, gp, mainchain[2] if len(mainchain) > 2 else gp)
            continue
        gp = parent.get(par, par)
        if gp in (par, name):
            gp = sibling(name, par, {name, par}) or gp
        ggp = parent.get(gp, gp)
        if name in hydrogens:
            ggp = sibling(name, par, {name, gp}, heavy_only=True) or ggp
        if ggp in (name, par, gp):
            ggp = (
                sibling(name, par, {name, par, gp})
                or sibling(name, gp, {name, par, gp})
                or ggp
            )
        result[name] = (par, gp, ggp)
    return result


def _computed_icoors(order, frames, coords):
    """Build internal coordinates from the generated conformer."""
    return _icoors_from_coords(
        order,
        {n: frames[n][0] for n in order},
        {n: frames[n][1:] for n in order},
        coords,
    )


def _sidechain_chirality(profile, coords, roots, adj, elements):
    if profile.polymer_type != "amino_acid":
        return "NA"
    mainchain = tuple(profile.mainchain_atoms)
    carries = [
        i for i, a in enumerate(mainchain) if roots and roots[0] in adj.get(a, ())
    ]
    if (
        len(roots) != 1
        or len(mainchain) < 3
        or len(carries) != 1
        or not 0 < (index := carries[0]) < len(mainchain) - 1
    ):
        return "achiral"
    stereocenter, amine = mainchain[index], mainchain[index - 1]
    carboxyls = [
        nbr
        for nbr in adj.get(stereocenter, ())
        if elements.get(nbr) == "C"
        and any(
            elements.get(o) == "O"
            and sum(elements.get(x) not in (None, "H") for x in adj.get(o, ())) == 1
            for o in adj.get(nbr, ())
        )
    ]
    if len(carboxyls) != 1:
        forward, tip = mainchain[index + 1], roots[0]
    else:
        forward = carboxyls[0]
        rest = [
            n
            for n in adj.get(stereocenter, ())
            if n not in (amine, forward) and elements.get(n) not in (None, "H")
        ]
        if len(rest) != 1:
            return "achiral"
        tip = rest[0]
    center = coords[stereocenter]
    return (
        "l"
        if numpy.dot(
            numpy.cross(coords[amine] - center, coords[forward] - center),
            coords[tip] - center,
        )
        > 0
        else "d"
    )


def _to_polymer_residue_type(
    restype: RawResidueType,
    coords: dict,
    profile: PolymerProfile,
    reference: RawResidueType,
    elements: dict,
    cap_names: dict,
    rotamer_references=(),
    atom_type_index=None,
) -> tuple[RawResidueType, dict]:
    """Replace caps with polymer connections and return the type and atom renames."""
    hydrogens = {n for n, e in elements.items() if e == "H"}
    raw_adj = _adjacency(restype.bonds)
    caps = set(cap_names.values())
    dropped = caps | {n for cap in caps for n in raw_adj.get(cap, ()) if n in hydrogens}
    kept = {a.name for a in restype.atoms if a.name not in dropped}
    hydrogens -= dropped
    renames = _backbone_hydrogen_names(profile, raw_adj, hydrogens, kept)

    def rename(name: str) -> str:
        return renames.get(name, name)

    coords = {
        **{rename(k): v for k, v in coords.items() if k not in dropped},
        **{name: coords[cap_names[cap]] for name, cap in profile.connection_partners},
    }
    kept = {rename(n) for n in kept}
    hydrogens = {rename(n) for n in hydrogens}

    def retained_bonds(records):
        return tuple(
            (rename(a), rename(b), *fields)
            for a, b, *fields in records
            if a not in dropped and b not in dropped
        )

    bonds = retained_bonds(restype.bonds)
    adj = _adjacency(bonds)
    retyped = _backbone_atom_types(profile, adj, hydrogens, kept)
    atoms = tuple(
        type(a)(
            name=(name := rename(a.name)),
            atom_type=retyped.get(name, a.atom_type),
            formal_charge=None if name in retyped else a.formal_charge,
        )
        for a in restype.atoms
        if a.name not in dropped
    )
    connections = tuple(
        Connection(name=name, atom=atom, type=profile.connection_bond_type)
        for name, atom in profile.connections
    )
    for conn_name, conn_atom in profile.connections:
        adj.setdefault(conn_atom, []).append(conn_name)
        adj[conn_name] = [conn_atom]

    roots = _sidechain_roots(profile, restype.bonds, adj, kept, hydrogens)
    chirality = _sidechain_chirality(profile, coords, roots, adj, elements)
    dunbrack_reference, borrowed = None, ()
    if (
        rotamer_references
        and atom_type_index is not None
        and profile.polymer_type == "amino_acid"
        and not any(atom_type_index.get(a.atom_type) is None for a in atoms)
    ):
        from tmol_core.ligand._rotamer_reference import (
            _build_sidechain_graph,
            _reference_chi_for_graph,
        )

        dunbrack_reference, borrowed = _reference_chi_for_graph(
            _build_sidechain_graph(
                restype.name,
                atoms,
                bonds,
                profile.mainchain_atoms,
                profile.backbone_type,
                chirality,
                atom_type_index,
                coords=coords,
                strict_bonds=False,
            ),
            rotamer_references,
        )
    order = _icoor_order(profile, roots, adj, kept, hydrogens)
    icoors = _computed_icoors(order, _parents(profile, adj, order, hydrogens), coords)
    ref_icoors = {ic.name: ic for ic in reference.icoors} if reference else {}
    icoors = tuple(
        (
            d
            if ic.name in profile.transplant_icoors
            and (d := ref_icoors.get(ic.name)) is not None
            and (frame := (d.parent, d.grand_parent, d.great_grand_parent))
            == (ic.parent, ic.grand_parent, ic.great_grand_parent)
            and kept.issuperset(frame)
            else ic
        )
        for ic in icoors
    )
    chi, renumbered, proton = _chi_torsions(
        profile, restype, adj, kept, hydrogens, roots, rename, elements, borrowed
    )
    glycosidic, chi, renumbered, proton = _glycosidic_torsion(
        profile, adj, elements, kept, chi, renumbered, proton
    )
    mainchain_torsions = tuple(
        Torsion(
            name,
            *(
                (
                    UnresolvedAtom(
                        connection=s.split(":")[0],
                        bond_sep_from_conn=int(s.split(":")[1]),
                    )
                    if ":" in s
                    else UnresolvedAtom(atom=s)
                )
                for s in specs
            ),
        )
        for name, specs in profile.mainchain_torsions
        if all(":" in s or s in kept for s in specs)
    )
    chi_samples = tuple(
        type(s)(
            renumbered[s.chi_dihedral],
            s.samples,
            s.expansions,
            renumbered[s.chi_dihedral] in proton,
        )
        for s in restype.chi_samples
        if s.chi_dihedral in renumbered
    )
    mc = profile.mainchain_atoms
    jump_atom = (
        (glycosidic[0].b.atom if glycosidic else mc[len(mc) // 2])
        if profile.polymer_type == "nucleic_acid"
        else mc[1 if len(mc) > 1 else 0]
    )
    polymer = RawResidueType(
        restype.name,
        restype.base_name,
        restype.name3,
        restype.io_equiv_class,
        atoms,
        restype.atom_aliases,
        bonds,
        connections,
        mainchain_torsions + glycosidic + tuple(chi),
        icoors,
        ChemicalProperties(
            False,
            PolymerProperties(
                True,
                profile.polymer_type,
                profile.backbone_type,
                tuple(mc),
                chirality,
                (),
            ),
            (),
            (),
            ProtonationProperties((), "neutral", pH=7),
            (),
        ),
        chi_samples,
        jump_atom,
        hydrogens_regenerated=restype.hydrogens_regenerated,
        dunbrack_reference=dunbrack_reference,
        rama_reference=(
            (dunbrack_reference or RAMA_FALLBACK)
            if profile.backbone_type == "alpha_aa"
            else None
        ),
        io_bond_orders=retained_bonds(restype.io_bond_orders),
    )
    return polymer, renames


def _add_capped_junction_parameters(
    params, capped_params, profile, kept, renamed, references, elements
):
    """Keep generated cap bond/angle ideals where no peptide-role fallback exists."""
    if profile.name != "nonstandard_aa":
        return params
    extra = {"length_parameters": [], "angle_parameters": []}
    for connection, role, partner_role in (("down", "N", "C"), ("up", "C", "N")):
        if (endpoint := getattr(profile, connection)) is None:
            continue
        atom = renamed.get(endpoint[1], endpoint[1])
        if references.get(atom, atom) == role:
            continue
        stub = getattr(profile, connection + "_partner")
        cross = {
            stub: "+" + partner_role,
            **{
                cap.name: "+CA" if cap.element == "C" else "+O"
                for cap in profile.caps
                if cap.bond_to == stub and cap.element in ("C", "O")
            },
        }
        for b in capped_params.length_parameters:
            nbr = b.atm2 if b.atm1 == stub else b.atm1 if b.atm2 == stub else None
            if elements.get(nbr) == "H":
                cross[nbr] = "+H"
        for field, keys in (
            ("length_parameters", ("atm1", "atm2")),
            ("angle_parameters", ("atm1", "atm2", "atm3")),
        ):
            for param in getattr(capped_params, field):
                names = [getattr(param, k) for k in keys]
                mapped = [cross.get(n, renamed.get(n, n)) for n in names]
                if (
                    any(n in cross for n in names)
                    and any(n in kept for n in mapped)
                    and all(n in kept or n in cross.values() for n in mapped)
                ):
                    extra[field].append(attr.evolve(param, **dict(zip(keys, mapped))))
    updates = {f: getattr(params, f) + tuple(rows) for f, rows in extra.items() if rows}
    return attr.evolve(params, **updates) if updates else params
