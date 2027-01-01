"""Supplement legacy component names only when their chemical identity is known."""

import biotite.structure as struc
import networkx as nx
import numpy as np

_HYDROGENS = frozenset(("H", "D"))


def _heavy_graph(atoms, shared_names):
    graph = nx.Graph()
    leaving = getattr(atoms, "is_leaving_atom", None)
    stereo = getattr(atoms, "stereo", None)
    elems, names = atoms.element, atoms.atom_name
    charges = None
    for i, (name, elem) in enumerate(zip(names, elems)):
        if elem not in _HYDROGENS:
            if charges is None:
                charges = atoms.charge
            neighbors, _ = atoms.bonds.get_bonds(i)
            graph.add_node(
                i,
                identity=(str(elem), str(name) if name in shared_names else None),
                charge=int(charges[i]),
                leaving=None if leaving is None else leaving[i],
                hydrogens=tuple(sorted(e for e in elems[neighbors] if e in _HYDROGENS)),
                stereo="N" if stereo is None else stereo[i],
            )
    if not graph:
        return graph
    for i, j, order in atoms.bonds.as_array():
        if i in graph and j in graph:
            graph.add_edge(i, j, order=int(order))
    return graph


def _unique_component_mapping(template, reference, residues, connections):
    from atomworks.io.utils.link_chemistry import get_leaving_atom_groups

    tmpl_names, ref_names = template.atom_name, reference.atom_name
    shared = set(tmpl_names) & set(ref_names)
    source, target = _heavy_graph(template, shared), _heavy_graph(reference, shared)
    if source.order() != target.order() or source.size() != target.size():
        return None
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        source,
        target,
        node_match=lambda a, b: (
            a["identity"] == b["identity"]
            and a["charge"] == b["charge"]
            and a["hydrogens"] == b["hydrogens"]
            and (a["leaving"] is None or a["leaving"] == b["leaving"])
            and (a["stereo"] not in ("R", "S") or a["stereo"] == b["stereo"])
        ),
        edge_match=lambda a, b: a == b,
    )
    heavy = set(ref_names[list(target)])
    leaving = {
        (anchor, name)
        for anchor, groups in get_leaving_atom_groups(reference).items()
        for group in groups
        for name in group
        if anchor in heavy and name in heavy
    }
    retained = {
        (anchor, name)
        for residue, linked in zip(residues, connections)
        for anchor in linked
        for name in residue.atom_name
    }
    chosen = None
    for count, mapping in enumerate(matcher.isomorphisms_iter()):
        if count == 128:
            return None
        names = {str(ref_names[j]): str(tmpl_names[i]) for i, j in mapping.items()}
        if any((names[a], names[n]) in retained for a, n in leaving):
            continue
        if chosen is not None:
            return None
        chosen = mapping
    return chosen


def _supplement_mixed_name_templates(array, block=None):
    from atomworks.io.utils.ccd import atom_array_from_bundled_ccd_code
    from tmol_core.io.cif import _connection_atoms_by_residue

    bounds = struc.get_residue_starts(array, add_exclusive_stop=True)
    linked = _connection_atoms_by_residue(array, bounds)
    for code, template in array._custom_ccd_registry.items():
        has_flags = "is_leaving_atom" in template.get_annotation_categories()
        if has_flags and np.isfinite(template.coord).all():
            continue
        try:
            reference = atom_array_from_bundled_ccd_code(code)
        except (ValueError, KeyError):
            continue
        if template.bonds is None or reference.bonds is None:
            continue
        heavy = (template.element != "H") & (template.element != "D")
        if set(template.atom_name[heavy]) <= set(reference.atom_name):
            continue
        copies = [
            i for i, start in enumerate(bounds[:-1]) if array.res_name[start] == code
        ]
        mapping = _unique_component_mapping(
            _with_authored_stereo(template, block, code),
            reference,
            [array[bounds[i] : bounds[i + 1]] for i in copies],
            [linked.get(i, ()) for i in copies],
        )
        if mapping is None:
            continue
        t_elem, r_elem = template.element, reference.element
        for i, j in list(mapping.items()):
            src_h = [
                k for k in template.bonds.get_bonds(i)[0] if t_elem[k] in _HYDROGENS
            ]
            ref_h = [
                k for k in reference.bonds.get_bonds(j)[0] if r_elem[k] in _HYDROGENS
            ]
            if len(src_h) == len(ref_h) == 1 and t_elem[src_h[0]] == r_elem[ref_h[0]]:
                mapping[src_h[0]] = ref_h[0]
        ideal = _aligned_reference_coords(template, reference, mapping)
        if ideal is None:
            continue
        supplemented = template.copy()
        if not has_flags:
            supplemented.set_annotation(
                "is_leaving_atom", np.zeros(len(template), dtype=bool)
            )
        for i, j in mapping.items():
            if not np.isfinite(supplemented.coord[i]).all():
                supplemented.coord[i] = ideal[j]
            if not has_flags:
                supplemented.is_leaving_atom[i] = reference.is_leaving_atom[j]
        array._custom_ccd_registry[code] = supplemented


def _with_authored_stereo(template, block, code):
    if (
        "stereo" in template.get_annotation_categories()
        or block is None
        or "chem_comp_atom" not in block
        or "pdbx_stereo_config" not in block["chem_comp_atom"]
    ):
        return template
    atoms = block["chem_comp_atom"]
    selected = atoms["comp_id"].as_array(str) == code
    stereo = dict(
        zip(
            atoms["atom_id"].as_array(str)[selected],
            atoms["pdbx_stereo_config"].as_array(str)[selected],
        )
    )
    candidate = template.copy()
    candidate.set_annotation(
        "stereo", np.array([stereo.get(n, "N") for n in template.atom_name])
    )
    return candidate


def _aligned_reference_coords(template, reference, mapping):
    anchors = [i for i in mapping if np.isfinite(template.coord[i]).all()]
    if not anchors:
        return reference.coord
    if len(anchors) < 3:
        return None
    observed = template.coord[anchors]
    if np.linalg.matrix_rank(observed - observed.mean(axis=0)) < 2:
        return None
    try:
        transform = struc.superimpose(
            observed, reference.coord[[mapping[i] for i in anchors]]
        )
    except ValueError:
        return None
    return transform.apply(reference.coord)
