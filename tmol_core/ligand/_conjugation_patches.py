"""Patches giving a residue a connection where a covalent bond attaches.

A glycan's link to its protein, or a ligand's to a sidechain, is a bond the
residue types know nothing about: serine declares no connection at OG, and a
sugar declares none at its hydroxyls. Each attachment site becomes a patch that
removes displaced atoms and adds a connection, so a residue linked at several
sites is the combination of its patches. A site with available valence can also
attach without losing hydrogen.

Patches name atoms outright rather than matching a pattern: a pattern cannot
tell one hydroxyl of a sugar from another. They are therefore scoped to the one
residue type they were generated for.
"""

import attr
import biotite.structure as struc
import networkx
import numpy as np
from atomworks.io.utils.link_chemistry import get_leaving_atom_groups

from tmol_core.chemical.icoor_tree import _signed_dihedral_angle, _vertex_angle
from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.ligand._graph_utils import (
    _atom_type_elements,
    _bond_adjacency,
    _reserve_chi_name,
)
from tmol_core.ligand._input_repair import _get_absent_substitution_leaving_groups
from tmol_core.chemical.constants import CONJUGATION_PREFIX as CONNECTION_PREFIX
from tmol_core.chemical import (
    Atom,
    ChiSamples,
    Connection,
    Icoor,
    IcoorVariant,
    Torsion,
    UnresolvedAtom,
    VariantScope,
    VariantType,
)

# Generic staggered attachment grid; this is not a fitted distribution for
# every glycosidic, amide or other conjugated bond.
LINKAGE_SAMPLES = (60.0, -60.0, 180.0)


def _connection_name(atom: str) -> str:
    """The name a conjugation connection takes at an atom."""
    return CONNECTION_PREFIX + atom


def _element_for_atom(residue_type, chemdb):
    element = _atom_type_elements(chemdb)
    return {atom.name: element.get(atom.atom_type) for atom in residue_type.atoms}


def _hydrogen_lookup(residue_type, chemdb):
    element = _element_for_atom(residue_type, chemdb)
    neighbors = _bond_adjacency(residue_type.bonds)

    def bonded(atom):
        return sorted(n for n in neighbors.get(atom, ()) if element.get(n) == "H")

    return bonded


def _hydrogens_on(residue_type, atom: str, chemdb):
    """The hydrogens bonded to ``atom``, by name."""
    return _hydrogen_lookup(residue_type, chemdb)(atom)


def _references(ic):
    return ic.parent, ic.grand_parent, ic.great_grand_parent


def _leaves_excluding(residue_type, removed):
    """Atoms nothing still present is built from."""
    referenced = {
        ref
        for icoor in residue_type.icoors
        if icoor.name not in removed
        for ref in _references(icoor)
    }
    return {a.name for a in residue_type.atoms if a.name not in removed} - referenced


def _peel_hydrogens(residue_type, candidates, n_leaving):
    """Remove leaves first so surviving hydrogens retain their coordinate frames."""
    if not candidates:
        return None
    removed = []
    for _ in range(max(min(n_leaving, len(candidates)), 0)):
        remaining = [h for h in candidates if h not in removed]
        if not remaining:
            break
        leaves = _leaves_excluding(residue_type, set(removed))
        removed.append(next((h for h in remaining if h in leaves), remaining[0]))
    return tuple(removed)


def _declared_heavy_leaving_groups(atom_array, chemdb):
    """Absent heavy leaving groups at connected sites, by (residue name, atom): a
    database type's are its lone heavy atoms (2RM9 isopeptide), others' templated."""
    if atom_array.bonds is None:
        return {}
    types = {rt.name: rt for rt in chemdb.residues if rt.name == rt.base_name}
    element = _atom_type_elements(chemdb)
    in_db = {rt.name for rt in chemdb.residues}
    templates = {
        name: template
        for name, template in getattr(atom_array, "_custom_ccd_registry", {}).items()
        if name not in in_db
    }
    starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    bonds = atom_array.bonds.as_array()[:, :2]
    residues = np.searchsorted(starts, bonds, side="right") - 1
    endpoints = np.unique(bonds[residues[:, 0] != residues[:, 1]])
    groups, present, result = {}, {}, {}
    # only names and coordinates are read per residue; slicing the full array
    #    would copy its bond list at every site
    names_coords = struc.AtomArray(len(atom_array))
    names_coords.atom_name, names_coords.coord = atom_array.atom_name, atom_array.coord
    for index in endpoints:
        name, atom = str(atom_array.res_name[index]), str(atom_array.atom_name[index])
        restype = types.get(name)
        if restype is not None and atom not in {a.name for a in restype.atoms}:
            continue
        if restype is None and name not in templates:
            continue
        ri = int(np.searchsorted(starts, index, side="right") - 1)
        if ri not in present:
            present[ri] = set(atom_array.atom_name[starts[ri] : starts[ri + 1]])
        if restype is not None:
            removed = _database_leaving_atoms(restype, atom, element, present[ri])
        else:
            if name not in groups:
                template = templates[name]
                heavy = set(template.atom_name[~np.isin(template.element, ("H", "D"))])
                groups[name] = heavy, {
                    site: tuple(frozenset(group) & heavy for group in leaving)
                    for site, leaving in get_leaving_atom_groups(template).items()
                }
            heavy, sites = groups[name]
            removed = frozenset(
                missing
                for group in sites.get(atom, ())
                if group.isdisjoint(present[ri])
                for missing in group
            )
            absent = _get_absent_substitution_leaving_groups(
                templates[name], names_coords[starts[ri] : starts[ri + 1]], {atom}
            )
            removed |= frozenset(absent.get(atom, ())) & heavy
        key = (name, atom)
        if result.setdefault(key, removed) != removed:
            raise ValueError(f"Incompatible declared leaving groups at {key}")
    return result


def _database_leaving_atoms(restype, atom, element, present):
    """Heavy atoms bonded only to ``atom`` in ``restype`` that are not ``present``."""
    heavy = {a.name for a in restype.atoms if element[a.atom_type] != "H"}
    neighbors = _bond_adjacency(restype.bonds, as_set=True)
    return frozenset(
        n
        for n in neighbors.get(atom, set()) & heavy
        if n not in present and neighbors[n] & heavy == {atom}
    )


def _displaced_atoms(residue_type, atom, chemdb, n_hydrogens, heavy_leaving=()):
    bonded = _hydrogen_lookup(residue_type, chemdb)
    present = bonded(atom)
    n_leaving = 1 if n_hydrogens is None else len(present) - n_hydrogens
    if n_leaving < 0:
        raise ValueError(f"Attachment adds hydrogens at {residue_type.name}.{atom}")
    removed = list(_peel_hydrogens(residue_type, present, n_leaving) or ())
    heavy = set(heavy_leaving)
    if heavy:
        heavy.intersection_update(a.name for a in residue_type.atoms)
    for name in sorted(heavy):
        removed.append(name)
        removed.extend(bonded(name))
    return tuple(dict.fromkeys(removed))


def _icoor_for(residue_type, name):
    return next((ic for ic in residue_type.icoors if ic.name == name), None)


def _noncollinear(xyz, center, a, b):
    return np.linalg.norm(np.cross(xyz[a] - xyz[center], xyz[b] - xyz[center])) > 1e-6


def _open_valence_frame(residue_type, atom, chemdb, distance, geometry=None):
    """Build a connection frame from prepared geometry when no hydrogen leaves."""
    element = _element_for_atom(residue_type, chemdb)
    adj = _bond_adjacency(residue_type.bonds, as_set=True)
    neighbors = sorted(
        adj.get(atom, ()),
        key=lambda name: (element[name] == "H", name),
    )
    if len(neighbors) == 1 and geometry is not None:
        parent, target_angle, target_length = geometry
        gp = neighbors[0]
        xyz = full_ideal_coords(residue_type)
        plane_refs = sorted(
            n for n in adj.get(gp, ()) if n != atom and element[n] != "H"
        )
        ggp = next((n for n in plane_refs if _noncollinear(xyz, gp, atom, n)), None)
        if gp == parent and ggp is not None:
            return Icoor(
                name=_connection_name(atom),
                parent=atom,
                grand_parent=gp,
                great_grand_parent=ggp,
                phi=0.0,
                theta=np.pi - target_angle,
                d=float(distance if distance is not None else target_length),
            )
    if len(neighbors) not in (2, 3):
        raise ValueError(
            f"No unambiguous open attachment frame at {residue_type.name}.{atom}"
        )
    xyz = full_ideal_coords(residue_type)
    vectors = np.stack([xyz[n] - xyz[atom] for n in neighbors])
    lengths = np.linalg.norm(vectors, axis=-1)
    if not np.isfinite(lengths).all() or (lengths < 1e-8).any():
        raise ValueError(f"Degenerate attachment frame at {residue_type.name}.{atom}")
    unit = vectors / lengths[:, None]
    direction = -unit.sum(axis=0)
    norm = np.linalg.norm(direction)
    if (
        norm < 1e-6
        or np.linalg.norm(np.cross(unit[0], unit[1])) < 1e-6
        or (len(neighbors) == 3 and abs(np.linalg.det(unit)) < 1e-4)
    ):
        raise ValueError(
            f"No unoccupied attachment direction at {residue_type.name}.{atom}"
        )
    gp, ggp = neighbors[:2]
    remote = xyz[atom] + direction / norm
    return Icoor(
        name=_connection_name(atom),
        parent=atom,
        grand_parent=gp,
        great_grand_parent=ggp,
        phi=-_signed_dihedral_angle(remote, xyz[atom], xyz[gp], xyz[ggp]),
        theta=np.pi - _vertex_angle(remote, xyz[atom], xyz[gp]),
        d=float(distance if distance is not None else lengths.mean()),
    )


def _linkage_torsion(name, frame, atom, chi_name, across_connection=False):
    """A bonded attachment torsion, with a connection-spanning axis if needed.

    A ring bond cannot turn independently to reposition its attachment. At
    such sites, sample the new bond instead. The group packer owns this chi.
    """
    # At an anomeric/ring carbon the departing H's axis is a ring bond.
    # Move the attached group about the new bond, preserving the ring.
    local = (frame.grand_parent, atom)
    if not across_connection:
        local = (frame.great_grand_parent, *local)
    path = [UnresolvedAtom(atom=n) for n in local]
    path.extend(
        UnresolvedAtom(connection=name, bond_sep_from_conn=i)
        for i in range(4 - len(local))
    )
    return (
        Torsion(chi_name, *path),
        ChiSamples(chi_name, LINKAGE_SAMPLES, (), is_proton=False),
    )


def _retained_atom_frames(residue_type, gone, chemdb):
    """Reframe retained atoms whose icoors reference a departing atom."""
    element = _element_for_atom(residue_type, chemdb)
    adj = _bond_adjacency(residue_type.bonds, as_set=True)
    xyz = None
    replacements = []
    positions = {ic.name: i for i, ic in enumerate(residue_type.icoors)}
    for index, ic in enumerate(residue_type.icoors):
        if (
            ic.name in gone
            or ic.parent in gone
            or index < 3
            or gone.isdisjoint(_references(ic))
        ):
            continue
        if xyz is None:
            xyz = full_ideal_coords(residue_type)
        parent = ic.parent
        neighbors = adj.get(parent, set()) - gone - {ic.name}
        heavy = sorted(
            (
                n
                for n, position in positions.items()
                if position < index
                and n not in gone
                and n != parent
                and element.get(n) not in (None, "H")
            ),
            key=lambda n: (n != ic.grand_parent, n not in neighbors, positions[n]),
        )
        pair = next(
            (
                (a, b)
                for a in heavy
                for b in heavy
                if a != b and _noncollinear(xyz, parent, a, b)
            ),
            None,
        )
        if pair is None:
            # Keep the existing patch rules and orphan-frame error when no
            # surviving frame can be established, rather than invent geometry.
            continue
        grandparent, greatgrandparent = pair
        replacements.append(
            IcoorVariant(
                name=f"<{ic.name}>",
                source=f"<{ic.name}>",
                parent=f"<{parent}>",
                grand_parent=f"<{grandparent}>",
                great_grand_parent=f"<{greatgrandparent}>",
                d=float(np.linalg.norm(xyz[ic.name] - xyz[parent])),
                theta=float(
                    np.pi - _vertex_angle(xyz[ic.name], xyz[parent], xyz[grandparent])
                ),
                phi=-_signed_dihedral_angle(
                    xyz[ic.name], xyz[parent], xyz[grandparent], xyz[greatgrandparent]
                ),
            )
        )
    return tuple(replacements)


def _frame_variant(frame, name, reference):
    return IcoorVariant(
        name=name,
        phi=frame.phi,
        theta=frame.theta,
        d=frame.d,
        parent=reference(frame.parent),
        grand_parent=reference(frame.grand_parent),
        great_grand_parent=reference(frame.great_grand_parent),
    )


def _conjugation_patch(residue_type, atom: str, chemdb, *args, **kwargs):
    patch, _ = _patch_and_displaced_atoms(residue_type, atom, chemdb, *args, **kwargs)
    return patch


def _patch_and_displaced_atoms(
    residue_type,
    atom: str,
    chemdb,
    distance=None,
    chi_name=None,
    n_hydrogens=None,
    bond_type="SINGLE",
    heavy_leaving=(),
    open_geometry=None,
):
    """Add an attachment, removing displaced H and declared heavy leaving groups.

    The connection inherits a departing atom's internal coordinates, which
    already point along the bond; only the length differs, and the caller
    supplies it where the input measured one.

    ``n_hydrogens`` is how many the site keeps once bonded, as the conjugated
    molecule itself reports it. Without it one hydrogen goes, which is right
    wherever the bond does not change what the site is; acylating an amine
    does change it, and leaving the spare hydrogen behind puts an atom where
    the partner already is.
    """
    leaving_all = _displaced_atoms(
        residue_type, atom, chemdb, n_hydrogens, heavy_leaving
    )
    if not leaving_all and n_hydrogens is None:
        return None, leaving_all
    # Inherit a departing atom's frame whose references remain after removal.
    # Hydrogens may themselves be framed on other departing hydrogens.
    gone = set(leaving_all)

    if leaving_all:
        for leaving in reversed(leaving_all):
            frame = _icoor_for(residue_type, leaving)
            if frame is not None and gone.isdisjoint(_references(frame)):
                break
        else:
            leaving = leaving_all[-1]
            frame = _icoor_for(residue_type, leaving)
    else:
        leaving = None
        frame = _open_valence_frame(residue_type, atom, chemdb, distance, open_geometry)
    if frame is None:
        return None, leaving_all

    name = _connection_name(atom)
    # a hydroxyl that loses its proton to a bond is an ether; the database
    #    says what each type becomes, or says nothing and it is left alone
    conjugated = {t.name: t.conjugated_type for t in chemdb.atom_types}
    current = next(a.atom_type for a in residue_type.atoms if a.name == atom)
    becomes = conjugated.get(current)
    modify_atoms = (Atom(name=f"<{atom}>", atom_type=becomes),) if becomes else ()
    # Inherit a departing atom's frame, or supply an open-valence frame.
    if leaving is None:
        icoors = (_frame_variant(frame, name, "<{}>".format),)
    else:
        icoors = (IcoorVariant(name=name, source=f"<{leaving}>", d=distance),)
        # The connection lies on the departing atom's ray. With that ray's
        # origin as grandparent, replacing the dihedral reference preserves geometry.
        icoors += tuple(
            IcoorVariant(
                name=f"<{ic.name}>",
                source=f"<{ic.name}>",
                great_grand_parent=name,
            )
            for ic in residue_type.icoors
            if ic.name not in gone
            and ic.grand_parent == atom
            and ic.great_grand_parent == leaving
            and ic.parent not in gone
        )

    retained_frames = _retained_atom_frames(residue_type, gone, chemdb)
    reframed_names = {ic.name for ic in retained_frames}
    icoors = (
        tuple(ic for ic in icoors if ic.name not in reframed_names) + retained_frames
    )

    torsions, chi_samples = (), ()
    if chi_name is not None and frame.grand_parent and frame.great_grand_parent:
        graph = networkx.Graph(
            (a, b, {"order": order}) for a, b, order, *_ in residue_type.bonds
        )
        graph.remove_nodes_from(gone)
        element = _element_for_atom(residue_type, chemdb)
        neighbors = sorted(n for n in graph[atom] if element[n] != "H")
        if neighbors:
            b = frame.grand_parent if frame.grand_parent in neighbors else neighbors[0]
            references = sorted(
                (n for n in graph[b] if n != atom),
                key=lambda n: (element[n] == "H", n),
            )
            bridges = {frozenset(edge) for edge in networkx.bridges(graph)}
            across = (
                graph[b][atom]["order"] != "SINGLE"
                or frozenset((b, atom)) not in bridges
                or not references
            )
            # An icoor may refer to another hydrogen on the same centre.
            # Torsion samples need a bonded four-atom path instead.
            a = (
                frame.great_grand_parent
                if frame.great_grand_parent in references
                else references[0] if references else b
            )
            torsion_frame = attr.evolve(frame, grand_parent=b, great_grand_parent=a)
            # Multiple attachment bonds are not freely rotatable. A chi on
            # the local single bond remains valid when its frame is available.
            if not across or bond_type == "SINGLE":
                torsion, sample = _linkage_torsion(
                    name, torsion_frame, atom, chi_name, across_connection=across
                )
                torsions, chi_samples = (torsion,), (sample,)

    patch = VariantType(
        name=f"{CONNECTION_PREFIX}{residue_type.base_name}_{atom}",
        display_name=name,
        pattern="",
        remove_atoms=tuple(f"<{name}>" for name in leaving_all),
        add_atoms=(),
        add_atom_aliases=(),
        modify_atoms=modify_atoms,
        add_connections=(Connection(name=name, atom=f"<{atom}>", type=bond_type),),
        add_bonds=(),
        icoors=icoors,
        add_torsions=torsions,
        add_chi_samples=chi_samples,
        applies_to=VariantScope(base_names=(residue_type.base_name,)),
    )
    return patch, leaving_all


def _conjugation_patches(prep, atoms, chemdb, lengths, site_data):
    """One patch per attachment site, using the supplied bonded hydrogen count.

    Each site's torsion gets a chi number past every one the residue already
    uses, and past the other sites': two patches can apply at once, and a
    number claimed twice would name one torsion twice.
    """
    residue_type = prep.residue_type
    base_charges = prep.partial_charges or {}
    taken = {torsion.name for torsion in residue_type.torsions}
    patches, charges = [], {}
    for atom in sorted(atoms):
        # Distances use the generated variant name, chemistry its source class.
        patch, displaced = _patch_and_displaced_atoms(
            residue_type,
            atom,
            chemdb,
            lengths.get((residue_type.name, atom)),
            _reserve_chi_name(taken),
            **site_data(residue_type.io_equiv_class, atom),
        )
        if patch is not None:
            patches.append(patch)
        if delta := _attachment_charge(atom, displaced, base_charges):
            charges[f"{residue_type.name}:{_connection_name(atom)}"] = delta
    return tuple(patches), charges


def _combined_terminal_conjugation_patch(
    residue_type, terminal_type, conjugation, chemdb
):
    """Compose a terminal form and N attachment as one base-relative patch.

    The ordinary terminus and conjugation patches both modify the attachment
    nitrogen, so the patch engine intentionally refuses to apply them in
    sequence. Build the chemically desired target with a fresh modification
    history, then emit only its difference from the unpatched residue. This
    leaves unrelated attachment icoors untouched and able to compose normally.
    """
    from tmol_core.chemical.patching import RestypeGraphBuilder, _do_patch

    builder = RestypeGraphBuilder(_atom_type_elements(chemdb))
    # The terminal molecule already supplied the correct physical amine type.
    # Conjugation removes one proton but must not turn that free amine into Nbb.
    terminal_conjugation = attr.evolve(conjugation, modify_atoms=())
    targets, _marked = _do_patch(
        terminal_type,
        terminal_conjugation,
        builder.from_raw_res(terminal_type),
        None,
        [],
    )
    if len(targets) != 1:
        return None
    target = targets[0]
    old_atoms = {atom.name: atom for atom in residue_type.atoms}
    new_atoms = {atom.name: atom for atom in target.atoms}
    old_connections = {conn.name for conn in residue_type.connections}
    new_connections = {conn.name for conn in target.connections}
    retained = old_atoms.keys() & new_atoms.keys()

    def retained_bonds(residue):
        return {bond for bond in residue.bonds if set(bond[:2]) <= retained}

    if retained_bonds(residue_type) != retained_bonds(target):
        raise ValueError(
            f"Terminal conjugation changes retained bonds in {residue_type.name}"
        )

    added = new_atoms.keys() - old_atoms.keys()

    def reference(name):
        return f"<{name}>" if name in old_atoms or name in old_connections else name

    def additions(new, old):
        return tuple(item for item in new if item not in old)

    old_icoors = {icoor.name: icoor for icoor in residue_type.icoors}
    icoors = tuple(
        _frame_variant(icoor, reference(icoor.name), reference)
        for icoor in target.icoors
        if icoor != old_icoors.get(icoor.name)
    )
    return VariantType(
        name=f"{CONNECTION_PREFIX}terminal_{residue_type.base_name}_{conjugation.display_name}",
        display_name=f"{conjugation.display_name}:nterm",
        pattern="",
        remove_atoms=tuple(
            reference(name)
            for name in (
                *sorted(old_atoms.keys() - new_atoms.keys()),
                *sorted(old_connections - new_connections),
            )
        ),
        add_atoms=tuple(atom for atom in target.atoms if atom.name in added),
        add_atom_aliases=tuple(
            alias
            for alias in target.atom_aliases
            if alias.name in added and alias not in residue_type.atom_aliases
        ),
        modify_atoms=tuple(
            attr.evolve(atom, name=reference(atom.name))
            for atom in target.atoms
            if atom.name in retained and atom != old_atoms[atom.name]
        ),
        add_connections=tuple(
            attr.evolve(conn, atom=reference(conn.atom))
            for conn in target.connections
            if conn.name not in old_connections
        ),
        add_bonds=tuple(
            (reference(first), reference(second), *rest)
            for first, second, *rest in target.bonds
            if first in added or second in added
        ),
        icoors=icoors,
        add_torsions=additions(target.torsions, residue_type.torsions),
        add_chi_samples=additions(target.chi_samples, residue_type.chi_samples),
        applies_to=VariantScope(base_names=(residue_type.base_name,)),
    )


def _attachment_charge(atom, leaving, base_charges):
    """Transfer departing atoms' charges to the attachment without rounding."""
    if not leaving or any(name not in base_charges for name in (atom, *leaving)):
        return {}
    return {atom: base_charges[atom] + sum(base_charges[n] for n in leaving)}


def _charges_for_database_residue(param_db, res_name):
    """The unpatched partial charges of a residue already in the database."""
    return {
        entry.atom: entry.charge
        for entry in param_db.scoring.elec.atom_charge_parameters
        if entry.res == res_name
    }
