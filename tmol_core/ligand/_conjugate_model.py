"""Complete, capped chemical models for non-polymer connections in an input."""

from dataclasses import dataclass

import attr
import biotite.structure as struc
import networkx as nx
import numpy as np
from atomworks.io.utils.atom_array_plus import concatenate_atom_array_plus
from atomworks.io.utils.link_chemistry import get_leaving_atom_groups
from rdkit import Chem

from tmol_core.io.connections import is_polymer_link as _is_polymer_link
from tmol_core.ligand._conjugation_patches import _connection_name
from tmol_core.ligand._polymer_profile import _cap_residue, _profile_for_atom_array
from tmol_core.ligand._rdkit_mol import (
    _ccd_template_to_rdkit,
    _rdkit_mol_from_ligand_atom_array,
    _transfer_tetrahedral_stereochemistry,
)


@dataclass(frozen=True)
class CappedConjugateModel:
    atom_array: struc.AtomArray
    # Coordinate-free chemistry retaining stereochemistry from resolved atoms.
    molecule: Chem.Mol
    # Original input indices; synthetic cap atoms have index -1.
    source_atom_indices: np.ndarray
    source_residue_indices: np.ndarray
    # Original input atom indices and declared Biotite bond order.
    connections: tuple[tuple[int, int, int], ...]
    connection_names: tuple[tuple[str, str], ...]


def _elem(atom_array, index: int) -> str:
    return str(atom_array.element[index]).strip().upper()


def _residue_indices(atom_array):
    starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    return starts, np.repeat(np.arange(len(starts) - 1), np.diff(starts))


def _polymer_connection(residue, atom):
    if not residue.properties.polymer.is_polymer:
        return None
    return next(
        (
            c.name
            for c in residue.connections
            if c.name in ("up", "down") and c.atom == atom
        ),
        None,
    )


def _attachment_connection_name(
    atom_array, index, partner, residue, partner_residue=None
):
    """A polymer ``down`` N takes only an incoming (thio)carbonyl (1MRO GL3); a port of a
    known partner only its complementary port (7AG5, 3W93, 1I72); else a conjugation."""
    atom = str(atom_array.atom_name[index])
    declared = _polymer_connection(residue, atom)
    if declared is None:
        return _connection_name(atom)
    if partner_residue is not None and not _is_polymer_link(
        declared,
        _polymer_connection(partner_residue, str(atom_array.atom_name[partner])),
    ):
        return _connection_name(atom)
    if declared != "down" or _elem(atom_array, index) != "N":
        return declared
    if _elem(atom_array, partner) == "C":
        neighbors, orders = atom_array.bonds.get_bonds(partner)
        if any(
            nb != index
            and _elem(atom_array, nb) in ("O", "S")
            and int(order) == int(struc.BondType.DOUBLE)
            for nb, order in zip(neighbors, orders)
        ):
            return declared
    return _connection_name(atom)


def _conjugate_residue_definitions(chemical_database):
    """Residue definitions a cross-residue bond can be keyed on, by input name."""
    defs = {r.name: r for r in chemical_database.residues if r.name == r.base_name}
    for residue in list(defs.values()):
        defs.setdefault(residue.io_equiv_class, residue)
    for alias in chemical_database.name3_aliases:
        if alias.read_as in defs:
            defs.setdefault(alias.name3, defs[alias.read_as])
    return defs


def _unprepared_conjugate_partners(atom_array, chemical_database):
    """Residue names at a cross-residue bond that no definition describes."""
    if atom_array.bonds is None:
        return frozenset()
    indices = _residue_indices(atom_array)[1]
    bonds = atom_array.bonds.as_array()
    cross = bonds[indices[bonds[:, 0]] != indices[bonds[:, 1]]]
    del indices, bonds
    if not len(cross):
        return frozenset()
    names = [str(n) for n in np.unique(atom_array.res_name[cross[:, :2]])]
    del cross
    defs = _conjugate_residue_definitions(chemical_database)
    return frozenset(n for n in names if n not in defs)


def _without_cross_bonds_to(atom_array, residue_names):
    """A copy with every cross-residue bond reaching ``residue_names`` removed."""
    trimmed = atom_array.copy()
    bonds = trimmed.bonds.as_array()
    _, indices = _residue_indices(trimmed)
    unwanted = np.isin(np.asarray(trimmed.res_name), list(residue_names))
    cut = (unwanted[bonds[:, 0]] | unwanted[bonds[:, 1]]) & (
        indices[bonds[:, 0]] != indices[bonds[:, 1]]
    )
    trimmed.bonds = struc.BondList(len(trimmed), bonds[~cut])
    return trimmed


def _iter_capped_conjugate_models(atom_array, chemical_database):
    """Yield owned capped models using a database in which input residues are prepared."""
    if atom_array.bonds is None:
        raise ValueError("Conjugate models require explicit input bonds")
    starts, indices = _residue_indices(atom_array)
    defs = _conjugate_residue_definitions(chemical_database)
    residue_defs = {}

    def definition(ri):
        if ri not in residue_defs:
            name = str(atom_array.res_name[starts[ri]])
            if name not in defs:
                raise ValueError(
                    f"Unprepared residue {ri} ({name}) in a conjugate model"
                )
            residue_defs[ri] = defs[name]
        return residue_defs[ri]

    def port(index, partner):
        ri = int(indices[index])
        return ri, _attachment_connection_name(
            atom_array,
            index,
            partner,
            definition(ri),
            defs.get(str(atom_array.res_name[partner])),
        )

    def label(index, partner):
        ri, name = port(index, partner)
        return f"residue {ri} {atom_array.res_name[index]}.{atom_array.atom_name[index]} ({name})"

    links_by_res, occupied, polymer_attached = {}, {}, set()
    graph = nx.Graph()
    bonds = atom_array.bonds.as_array()
    for first, second, order in bonds[indices[bonds[:, 0]] != indices[bonds[:, 1]]]:
        first, second = int(first), int(second)
        p1, p2 = port(first, second), port(second, first)
        for ep, partner, ep_port in ((first, second, p1), (second, first, p2)):
            prev = occupied.setdefault(ep_port, partner)
            if prev != partner:
                raise ValueError(
                    f"{label(ep, partner)} has multiple declared partners: "
                    f"{label(prev, ep)} and {label(partner, ep)}. "
                    "Each connection accepts one partner; resolve the input bond graph."
                )
        (ri, ci), (rj, cj) = p1, p2
        if _is_polymer_link(ci, cj):
            polymer_attached.add((ri, str(atom_array.atom_name[first])))
            polymer_attached.add((rj, str(atom_array.atom_name[second])))
            continue
        if any(str(atom_array.element[i]) in ("H", "D") for i in (first, second)):
            raise ValueError(
                "Cross-residue hydrogen bonds are not covalent heavy-atom attachments"
            )
        links_by_res.setdefault(ri, []).append((first, second, int(order), ci, cj))
        graph.add_edge(ri, rj)

    references = {}
    for members in nx.connected_components(graph):
        group_links, conn_names = [], []
        for ri in sorted(members):
            for first, second, order, ci, cj in links_by_res.get(ri, ()):
                group_links.append((first, second, order))
                conn_names.append((ci, cj))
        yield _capped_group(
            atom_array,
            starts,
            members,
            residue_defs,
            chemical_database,
            tuple(group_links),
            tuple(conn_names),
            references,
            polymer_attached,
        )


def _capped_group(
    atom_array,
    starts,
    members,
    residue_defs,
    chemical_database,
    group_links,
    connection_names,
    references,
    polymer_attached,
):
    arrays, source_atoms, source_residues = [], [], []
    for ri in sorted(members):
        start, stop = starts[ri : ri + 2]
        source = atom_array[start:stop]
        names = list(map(str, source.atom_name))
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate atom names in residue instance {ri}")
        source_by_name = {name: int(start + i) for i, name in enumerate(names)}
        rtype = residue_defs[ri]
        if rtype.properties.polymer.is_polymer:
            conns = frozenset(
                c.atom for c in rtype.connections if c.name in ("up", "down")
            )
            profile = _profile_for_atom_array(source, conns, chemical_database)
            if profile is None:
                raise ValueError(
                    f"No cap profile for polymer residue {ri} ({rtype.name})"
                )
            occupied = {
                str(atom_array.atom_name[i])
                for a, b, _ in group_links
                for i in (a, b)
                if start <= i < stop
            }
            caps = []
            for cap in profile.caps:
                if (
                    cap.bond_to in occupied
                    and (ri, cap.bond_to) not in polymer_attached
                ):
                    occupied.add(cap.name)
                else:
                    caps.append(cap)
            prepared, caps = _cap_residue(
                source,
                attr.evolve(profile, caps=tuple(caps)),
                include_coordinates=False,
            )
            cap_names = set(caps.values())
        else:
            prepared = source[~np.isin(source.element, ("H", "D"))]
            prepared.coord[:] = np.nan
            cap_names = set()
        arrays.append(prepared)
        source_atoms.extend(
            -1 if name in cap_names else source_by_name[str(name)]
            for name in prepared.atom_name
        )
        source_residues.extend([ri] * len(prepared))

    combined = concatenate_atom_array_plus(arrays, on_annotation_mismatch_policy="drop")
    remap = {old: new for new, old in enumerate(source_atoms) if old >= 0}
    if any(a not in remap or b not in remap for a, b, _ in group_links):
        raise ValueError("Capping removed an atom involved in an attachment")
    conns = np.asarray([(remap[a], remap[b], o) for a, b, o in group_links], np.int64)
    combined.bonds = struc.BondList(
        len(combined), np.concatenate((combined.bonds.as_array(), conns))
    )
    source_atoms = np.asarray(source_atoms, dtype=np.int64)
    retained = source_atoms >= 0
    combined.coord[retained] = atom_array.coord[source_atoms[retained]]
    molecule = _rdkit_mol_from_ligand_atom_array(combined)
    _restore_template_stereochemistry(
        molecule, atom_array, source_atoms, starts, members, references
    )
    molecule.RemoveAllConformers()
    combined.coord[:] = np.nan
    return CappedConjugateModel(
        combined,
        molecule,
        source_atoms,
        np.asarray(source_residues, dtype=np.int64),
        group_links,
        connection_names,
    )


def _restore_template_stereochemistry(
    molecule, source, source_atoms, starts, members, references
):
    """Use authored templates and declared leaving groups for unresolved centers."""
    templates = getattr(source, "_custom_ccd_registry", {})
    if not templates or np.isfinite(molecule.GetConformer().GetPositions()).all():
        return
    if molecule.GetNumAtoms() != len(source_atoms):
        raise ValueError("Template stereo requires retained conjugate atom indices")
    unspecified = Chem.ChiralType.CHI_UNSPECIFIED
    for ri in sorted(members):
        start, stop = starts[ri : ri + 2]
        name = str(source.res_name[start])
        template = templates.get(name)
        if template is None:
            continue
        if name not in references:
            ref = _ccd_template_to_rdkit(template)
            references[name] = (
                ref,
                {a.GetProp("atom_name"): a.GetIdx() for a in ref.GetAtoms()},
                get_leaving_atom_groups(template),
            )
        ref, ref_names, leaving = references[name]
        retained = np.flatnonzero((source_atoms >= start) & (source_atoms < stop))
        actual = {str(source.atom_name[source_atoms[i]]): int(i) for i in retained}
        if not actual.keys() <= ref_names.keys():
            continue
        mapping = {ref_names[aname]: index for aname, index in actual.items()}
        for atom in ref.GetAtoms():
            center = mapping.get(atom.GetIdx())
            if center is None or atom.GetChiralTag() == unspecified:
                continue
            target = molecule.GetAtomWithIdx(center)
            if target.GetChiralTag() != unspecified:
                continue
            neighbors = {
                n.GetIdx(): mapping.get(n.GetIdx()) for n in atom.GetNeighbors()
            }
            missing = [i for i, mapped in neighbors.items() if mapped is None]
            if len(missing) > 1:
                continue
            if len(missing) == 1:
                m_name = ref.GetAtomWithIdx(missing[0]).GetProp("atom_name")
                if not any(
                    m_name in grp and actual.keys().isdisjoint(grp)
                    for grp in leaving.get(atom.GetProp("atom_name"), ())
                ):
                    continue
                repls = [
                    n.GetIdx()
                    for n in target.GetNeighbors()
                    if n.GetIdx() not in neighbors.values()
                ]
                if (
                    len(repls) != 1
                    or source_atoms[repls[0]] < 0
                    or start <= source_atoms[repls[0]] < stop
                ):
                    continue
                neighbors[missing[0]] = repls[0]
            _transfer_tetrahedral_stereochemistry(
                molecule,
                ref,
                {atom.GetIdx(): center, **neighbors},
                replaced_atoms=missing,
            )


def _capped_conjugate_models(atom_array, chemical_database):
    """Collect :func:`_iter_capped_conjugate_models` into an owned tuple."""
    return tuple(_iter_capped_conjugate_models(atom_array, chemical_database))
