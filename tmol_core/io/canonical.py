"""Canonical residue candidates and atom identity from common chemistry."""

from types import SimpleNamespace

import attr
import numpy as np

from tmol_core.chemical import (
    N_VARIANT_INDICES,
    _site_connections,
    _special_case_variant_index,
)

CONTEXT_PREFIX = "context_"


@attr.s(auto_attribs=True, frozen=True)
class CanonicalSelection:
    max_n_candidates_for_var_combo: int
    co_equiv_class_is_polymeric: np.ndarray
    co_polymer_connection_atoms: np.ndarray
    var_combo_is_real_candidate: np.ndarray
    var_combo_candidate_bt_index: np.ndarray
    bt_canonical_atom_is_absent: np.ndarray
    bt_non_term_patch_added_canonical_atom_is_present: np.ndarray
    bt_is_non_default_terminus: np.ndarray
    bt_ind_to_canonical_io_equiv_class_ind: np.ndarray
    bt_canonical_atom_ind_map: np.ndarray


def _assign_var_inds_for_bt(co, bt):
    is_poly = bt.properties.polymer.is_polymer
    down = is_poly and bt.down_connection_ind < 0
    up = is_poly and bt.up_connection_ind < 0
    non_default = False
    for var in bt.name.split(":")[1:]:
        if var in co.down_termini_patches:
            down = True
            non_default |= (
                var != co.restypes_default_termini_mapping[bt.io_equiv_class][0]
            )
        if var in co.up_termini_patches:
            up = True
            non_default |= (
                var != co.restypes_default_termini_mapping[bt.io_equiv_class][1]
            )
    return (1, 0, 2, 3)[down + 2 * up], _special_case_variant_index(bt), non_default


def _note_atoms_present_and_absent_from_variants(co, block_types):
    shape = (len(block_types), co.max_n_canonical_atoms)
    absent, non_term = np.ones(shape, dtype=bool), np.zeros(shape, dtype=bool)
    atom_map = co.restypes_atom_index_mapping
    term_added = co.termini_patch_added_atoms
    for i, bt in enumerate(block_types):
        eq_map = atom_map[bt.io_equiv_class]
        n3_map = eq_map if bt.name3 == bt.io_equiv_class else atom_map[bt.name3]
        added = (
            {
                a
                for v in bt.name.split(":")[1:]
                for a in (term_added.get((bt.base_name, v)) or ())
            }
            if ":" in bt.name
            else ()
        )
        for at in bt.atoms:
            name = at.name
            if n3_map is not eq_map:
                absent[i, n3_map[name]] = False
            can = eq_map[name]
            absent[i, can] = False
            if name not in added:
                non_term[i, can] = True
    return absent, non_term


def _create_bt_to_canonical_atom_mapping(co, pbt):
    block_types = pbt.active_block_types
    bt_to_can = np.asarray(
        [co.restype_index(bt.io_equiv_class) for bt in block_types], dtype=np.int64
    )
    if np.any(bt_to_can < 0):
        missing = next(
            bt.io_equiv_class for bt, i in zip(block_types, bt_to_can) if i < 0
        )
        raise ValueError(f"{missing!r} is not in list")
    bt_atom = np.full((len(block_types), pbt.max_n_atoms), -1, dtype=np.int64)
    atom_map = co.restypes_atom_index_mapping
    for i, bt in enumerate(block_types):
        m = atom_map[bt.io_equiv_class]
        for j, at in enumerate(bt.atoms):
            bt_atom[i, j] = m[at.name.strip()]
    return bt_to_can, bt_atom


def declared_metal_connections(co, block_types, type_indices, connections, pose, metal):
    """Yield occupied sites in the declaration order used for canonical I/O."""
    block = block_types[type_indices[pose, metal]]
    for site, name in enumerate(_site_connections(block)):
        partner, conn = connections[pose, metal, block.connection_to_cidx[name]]
        if partner >= 0:
            other = block_types[type_indices[pose, partner]]
            atom = other.connections[conn].atom
            idx = co.restypes_atom_index_mapping[other.io_equiv_class][atom]
            yield pose, metal, site, int(partner), int(idx)


def prepare_conjugations(block_types):
    """Annotate per block type its attachment multiset, base name, and reverse map."""
    atoms_for_bt, base_for_bt, by_base_and_atoms, contextual = [], [], {}, {}
    for i, bt in enumerate(block_types):
        cidx = bt.connection_to_cidx
        structural = {
            bt.down_connection_ind,
            bt.up_connection_ind,
            cidx.get("dslf", -1),
            *(cidx[n] for n in _site_connections(bt)),
        }
        conjs = [c for ind, c in enumerate(bt.connections) if ind not in structural]
        atoms = tuple(sorted((c.name.startswith("metal"), c.atom) for c in conjs))
        atoms_for_bt.append(atoms)
        tags = {c.name for c in conjs}
        if "conj_N" in tags:
            tags.add("nterm")
        parts = bt.name.split(":")
        base = ":".join(p for p in parts if p not in tags)
        base_for_bt.append(base)
        if bt.conjugation_context:
            src = ":".join(p for p in parts if not p.startswith(CONTEXT_PREFIX))
            contextual.setdefault(src, {})[bt.conjugation_context] = i
        else:
            by_base_and_atoms[(base, atoms)] = i
    return SimpleNamespace(
        conjugation_atoms_for_bt=atoms_for_bt,
        conjugation_base_for_bt=base_for_bt,
        conjugated_bt_for_base_and_atoms=by_base_and_atoms,
        contextual_conjugates=contextual,
    )


def prepare_canonical_selection(
    co, active_block_types, max_n_atoms, *, conjugations=None
):
    """Build candidate tables without assuming proteins or default variants."""
    block_types = tuple(active_block_types)
    if conjugations is None:
        conjugations = prepare_conjugations(block_types)
    classes, atoms = _create_bt_to_canonical_atom_mapping(
        co, SimpleNamespace(active_block_types=block_types, max_n_atoms=max_n_atoms)
    )
    n_cls = co.n_restype_io_equiv_classes
    non_default = np.zeros(len(block_types), dtype=bool)
    is_poly = np.zeros((n_cls,), dtype=bool)
    grouped: dict[tuple[int, int, int], list[int]] = {}
    conj_atoms = conjugations.conjugation_atoms_for_bt
    for idx, (bt, cls) in enumerate(zip(block_types, classes.tolist())):
        if bt.properties.polymer.is_polymer:
            is_poly[cls] = True
        if conj_atoms[idx] and not bt.is_ligand_fragment:
            continue
        term, var, non_default[idx] = _assign_var_inds_for_bt(co, bt)
        grouped.setdefault((cls, term, var), []).append(idx)

    maximum = max((len(g) for g in grouped.values()), default=1)
    shape = (n_cls, 4, N_VARIANT_INDICES, maximum)
    indices, valid = np.full(shape, -1, dtype=np.int64), np.zeros(shape, dtype=bool)
    for (ci, ti, vi), bt_inds in grouped.items():
        k = len(bt_inds)
        indices[ci, ti, vi, :k], valid[ci, ti, vi, :k] = bt_inds, True
    absent, present = _note_atoms_present_and_absent_from_variants(co, block_types)
    pc = co.polymer_conn_inds
    return CanonicalSelection(
        max_n_candidates_for_var_combo=maximum,
        co_equiv_class_is_polymeric=is_poly,
        co_polymer_connection_atoms=np.asarray(
            list(zip(pc.down_atom_for_co_restype, pc.up_atom_for_co_restype)),
            dtype=np.int64,
        ),
        var_combo_is_real_candidate=valid,
        var_combo_candidate_bt_index=indices,
        bt_canonical_atom_is_absent=absent,
        bt_non_term_patch_added_canonical_atom_is_present=present,
        bt_is_non_default_terminus=non_default,
        bt_ind_to_canonical_io_equiv_class_ind=classes,
        bt_canonical_atom_ind_map=atoms,
    )


def candidate_score_thresholds(max_n_canonical_atoms):
    """Mature acceptance scores: one extraneous atom warns, two reject."""
    warning = 2 * (max_n_canonical_atoms + 1)
    return warning, 2 * warning
