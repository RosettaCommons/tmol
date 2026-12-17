"""CIF inputs and user-defined cuts shared by fragment tests."""

from collections import deque

import numpy as np

from tests.data import load_cif_structure
from tests.scientific.ligand.interface import LIGAND_RES_NAME, PLI_DATA_DIR
from tmol_core.backend import get_backend
from tmol_core.ligand import FRAGMENT_ID_ANNOTATION, load_params_file
from tmol_core.runtime import backend_name_for_object


def load_fixture(target="ace"):
    structure = load_cif_structure(
        PLI_DATA_DIR / f"{target}.tmol.nomin.cif.zst", include_bonds=True
    )
    params_path = PLI_DATA_DIR / f"{target}.xtal-lig.mmff94.tmol"
    preparation = load_params_file(params_path)[0]
    return structure, params_path, preparation


def _components_without_bonds(restype, removed):
    adjacency = {atom.name: set() for atom in restype.atoms}
    for bond in restype.bonds:
        edge = frozenset(bond[:2])
        if edge in removed:
            continue
        a, b = bond[:2]
        adjacency[a].add(b)
        adjacency[b].add(a)
    components = []
    unseen = set(adjacency)
    while unseen:
        queue = deque([next(iter(unseen))])
        component = set()
        while queue:
            atom = queue.popleft()
            if atom in component:
                continue
            component.add(atom)
            queue.extend(adjacency[atom] - component)
        unseen -= component
        components.append(component)
    return components


def annotate_at_bridge(structure, preparation):
    """Cut the first bridge with observed atoms and three heavy atoms per side."""
    restype = preparation.residue_type
    observed = set(structure.atom_name[structure.res_name == LIGAND_RES_NAME])
    heavy = {a.name for a in restype.atoms if not a.atom_type.upper().startswith("H")}
    for bond in restype.bonds:
        parts = _components_without_bonds(restype, {frozenset(bond[:2])})
        if len(parts) == 2 and all(p & observed and len(p & heavy) >= 3 for p in parts):
            return _annotate(structure, parts)
    raise AssertionError("fixture ligand has no suitable bridge cut")


def annotate_at_cuts(structure, preparation, cuts):
    restype = preparation.residue_type
    atom_order = {atom.name: i for i, atom in enumerate(restype.atoms)}
    parts = _components_without_bonds(restype, set(map(frozenset, cuts)))
    parts.sort(key=lambda part: min(atom_order[name] for name in part))
    return _annotate(structure, parts)


def _annotate(structure, parts):
    result = structure.copy()
    labels = {name: i for i, part in enumerate(parts, 1) for name in part}
    fragment_ids = np.zeros(len(result), dtype=np.int32)
    for index in np.flatnonzero(result.res_name == LIGAND_RES_NAME):
        fragment_ids[index] = labels[result.atom_name[index]]
    result.set_annotation(FRAGMENT_ID_ANNOTATION, fragment_ids)
    return result


def build_complex(structure, params_path, device):
    api = get_backend(backend_name_for_object(device))
    pose, context = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        ligand_params_files=[str(params_path)],
        optimize_hydrogens=False,
        param_db=api.ParameterDatabase.get_default(),
        return_context=True,
    )
    return pose, context, pose.split_block_mapping


def build_fragmented(device):
    """Split the ACE fixture at its first suitable bridge."""
    structure, params_path, preparation = load_fixture()
    return build_complex(
        annotate_at_bridge(structure, preparation), params_path, device
    )
