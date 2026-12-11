"""Supplement legacy component names only when their chemical identity is known."""

from itertools import islice

import biotite.structure as struc
import networkx as nx
import numpy as np


def _heavy_graph(atoms, shared_names):
    graph = nx.Graph()
    for i, (name, element) in enumerate(zip(atoms.atom_name, atoms.element)):
        if element not in ("H", "D"):
            neighbors, _ = atoms.bonds.get_bonds(i)
            graph.add_node(
                i,
                identity=(str(element), str(name) if name in shared_names else None),
                charge=int(atoms.charge[i]),
                leaving=(
                    bool(atoms.is_leaving_atom[i])
                    if "is_leaving_atom" in atoms.get_annotation_categories()
                    else None
                ),
                hydrogens=tuple(
                    sorted(e for e in atoms.element[neighbors] if e in ("H", "D"))
                ),
                stereo=(
                    str(atoms.stereo[i])
                    if "stereo" in atoms.get_annotation_categories()
                    else "N"
                ),
            )
    for i, j, order in atoms.bonds.as_array():
        if i in graph and j in graph:
            graph.add_edge(i, j, order=int(order))
    return graph


def _unique_component_mapping(template, reference, residues, connections):
    """Match the complete heavy graph, fixed names and observed leaving groups.

    Aliases alone are insufficient: the modern LCC CCD aliases OP3 to O1P,
    although deposited internal LCC residues retain O1P and displace OXT.
    A linked copy can distinguish those symmetric oxygens. With no such
    evidence, ambiguous mappings must remain unresolved.
    """
    from atomworks.io.utils.link_chemistry import get_leaving_atom_groups

    shared = set(template.atom_name) & set(reference.atom_name)
    source = _heavy_graph(template, shared)
    target = _heavy_graph(reference, shared)
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        source,
        target,
        node_match=lambda a, b: all(
            a[k] == b[k] for k in ("identity", "charge", "hydrogens")
        )
        and (a["leaving"] is None or a["leaving"] == b["leaving"])
        and (a["stereo"] not in ("R", "S") or a["stereo"] == b["stereo"]),
        edge_match=lambda a, b: a == b,
    )
    groups = get_leaving_atom_groups(reference)
    heavy = set(reference.atom_name[list(target)])
    chosen = None
    # Bound work on highly symmetric components; reaching the bound is not
    # evidence that the mapping is unique.
    for count, mapping in enumerate(islice(matcher.isomorphisms_iter(), 129)):
        if count == 128:
            return None
        names = {
            str(reference.atom_name[j]): str(template.atom_name[i])
            for i, j in mapping.items()
        }
        compatible = True
        for anchor, leaving_groups in groups.items():
            if anchor not in names:
                continue
            for group in leaving_groups:
                leaving = {names[n] for n in group if n in heavy}
                if not leaving:
                    continue
                for residue, linked in zip(residues, connections):
                    if names[anchor] in linked and not leaving.isdisjoint(
                        residue.atom_name
                    ):
                        compatible = False
        if compatible:
            if chosen is not None:
                return None
            chosen = mapping
    return chosen


def _supplement_mixed_name_templates(array, block=None):
    """Fill missing template geometry and leaving flags without renaming input.

    AtomWorks 3.1.2 supplements one CCD naming convention per component.
    For a mixed convention, require an identical complete heavy-atom graph
    and a unique mapping supported by shared names and actual chain links.
    Authored geometry and flags win; unrelated or ambiguous components stay
    untouched. Only the input-scoped registry is updated.
    """
    from atomworks.io.utils.ccd import atom_array_from_bundled_ccd_code
    from tmol.io._cif import _connection_atoms_by_residue

    bounds = struc.get_residue_starts(array, add_exclusive_stop=True)
    linked = _connection_atoms_by_residue(array, bounds)
    for code, template in list(array._custom_ccd_registry.items()):
        has_flags = "is_leaving_atom" in template.get_annotation_categories()
        if has_flags and np.isfinite(template.coord).all():
            continue
        try:
            reference = atom_array_from_bundled_ccd_code(code)
        except (ValueError, KeyError):
            continue
        if template.bonds is None or reference.bonds is None:
            continue
        heavy = ~np.isin(template.element, ["H", "D"])
        if set(template.atom_name[heavy]) <= set(reference.atom_name):
            continue
        copies = [
            i for i, start in enumerate(bounds[:-1]) if array.res_name[start] == code
        ]
        candidate = _with_authored_stereo(template, block, code)
        mapping = _unique_component_mapping(
            candidate,
            reference,
            [array[bounds[i] : bounds[i + 1]] for i in copies],
            [(linked[i] if i in linked else set()) for i in copies],
        )
        if mapping is None:
            continue
        # Hydrogen names often changed too. Transfer only unambiguous matches
        # attached to a mapped heavy atom, never arbitrary symmetric hydrogens.
        for i, j in list(mapping.items()):
            src_neighbors, _ = template.bonds.get_bonds(i)
            ref_neighbors, _ = reference.bonds.get_bonds(j)
            src_h = [k for k in src_neighbors if template.element[k] == "H"]
            ref_h = [k for k in ref_neighbors if reference.element[k] == "H"]
            if len(src_h) == len(ref_h) == 1:
                mapping[src_h[0]] = ref_h[0]
        supplemented = template.copy()
        ideal = _aligned_reference_coords(template, reference, mapping)
        if ideal is None:
            continue
        flags = (
            template.is_leaving_atom.copy()
            if has_flags
            else np.zeros(len(template), dtype=bool)
        )
        for i, j in mapping.items():
            if not np.isfinite(supplemented.coord[i]).all():
                supplemented.coord[i] = ideal[j]
            if not has_flags:
                flags[i] = reference.is_leaving_atom[j]
        supplemented.set_annotation("is_leaving_atom", flags)
        array._custom_ccd_registry[code] = supplemented


def _with_authored_stereo(template, block, code):
    # AtomWorks does not currently carry authored tetrahedral stereo into
    # these templates. An explicit stereoisomer must not borrow CCD geometry.
    if block is None or "chem_comp_atom" not in block:
        return template
    atoms = block["chem_comp_atom"]
    if "pdbx_stereo_config" not in atoms:
        return template
    selected = atoms["comp_id"].as_array(str) == code
    stereo = dict(
        zip(
            atoms["atom_id"].as_array(str)[selected],
            atoms["pdbx_stereo_config"].as_array(str)[selected],
        )
    )
    candidate = template.copy()
    candidate.set_annotation(
        "stereo",
        np.array([(stereo[n] if n in stereo else "N") for n in template.atom_name]),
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
