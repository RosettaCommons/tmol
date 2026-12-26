"""Canonical residue candidates and atom identity from common chemistry."""

from types import SimpleNamespace
import attr
import numpy
from tmol_core.chemical import (
    N_VARIANT_INDICES,
    _site_connections,
    _special_case_variant_index,
)

CONTEXT_PREFIX = "context_"


@attr.s(auto_attribs=True, frozen=True)
class CanonicalSelection:
    max_n_candidates_for_var_combo: int
    co_equiv_class_is_polymeric: numpy.ndarray
    co_polymer_connection_atoms: numpy.ndarray
    var_combo_is_real_candidate: numpy.ndarray
    var_combo_candidate_bt_index: numpy.ndarray
    bt_canonical_atom_is_absent: numpy.ndarray
    bt_non_term_patch_added_canonical_atom_is_present: numpy.ndarray
    bt_is_non_default_terminus: numpy.ndarray
    bt_ind_to_canonical_io_equiv_class_ind: numpy.ndarray
    bt_canonical_atom_ind_map: numpy.ndarray


def _assign_var_inds_for_bt(co, bt):
    bt_vars = bt.name.split(":")
    is_polymer = bt.properties.polymer.is_polymer
    bt_is_down_term = is_polymer and bt.down_connection_ind < 0
    bt_is_up_term = is_polymer and bt.up_connection_ind < 0
    bt_is_non_default_term = False
    for var_name in bt_vars[1:]:
        if var_name in co.down_termini_patches:
            bt_is_down_term = True
            if var_name != co.restypes_default_termini_mapping[bt.io_equiv_class][0]:
                bt_is_non_default_term = True
        if var_name in co.up_termini_patches:
            bt_is_up_term = True
            if var_name != co.restypes_default_termini_mapping[bt.io_equiv_class][1]:
                bt_is_non_default_term = True
    term_ind = (
        3
        if (bt_is_down_term and bt_is_up_term)
        else (0 if bt_is_down_term else (2 if bt_is_up_term else 1))
    )
    return term_ind, _special_case_variant_index(bt), bt_is_non_default_term


def _note_atoms_present_and_absent_from_variants(co, block_types):
    n_types = len(block_types)
    bt_canonical_atom_is_absent = numpy.ones(
        (n_types, co.max_n_canonical_atoms), dtype=bool
    )
    bt_non_term_patch_added_canonical_atom_is_present = numpy.zeros(
        (n_types, co.max_n_canonical_atoms), dtype=bool
    )
    atom_index_mapping = co.restypes_atom_index_mapping
    term_added = co.termini_patch_added_atoms
    for i, bt in enumerate(block_types):
        equiv = bt.io_equiv_class
        eq_map = atom_index_mapping[equiv]
        n3_map = eq_map if bt.name3 == equiv else atom_index_mapping[bt.name3]
        if ":" in bt.name:
            added = set()
            base_name = bt.base_name
            for variant in bt.name.split(":")[1:]:
                extra = term_added.get((base_name, variant))
                if extra:
                    added.update(extra)
        else:
            added = None
        for at in bt.atoms:
            at_name = at.name
            if n3_map is not eq_map:
                bt_canonical_atom_is_absent[i, n3_map[at_name]] = False
            can_ind = eq_map[at_name]
            bt_canonical_atom_is_absent[i, can_ind] = False
            if not added or at_name not in added:
                bt_non_term_patch_added_canonical_atom_is_present[i, can_ind] = True
    return (
        bt_canonical_atom_is_absent,
        bt_non_term_patch_added_canonical_atom_is_present,
    )


def _create_bt_to_canonical_atom_mapping(co, pbt):
    block_types = pbt.active_block_types
    bt_ind_to_canonical_ind = numpy.asarray(
        [co.restype_index(bt.io_equiv_class) for bt in block_types],
        dtype=numpy.int64,
    )
    if numpy.any(bt_ind_to_canonical_ind < 0):
        missing = next(
            bt.io_equiv_class
            for bt, idx in zip(block_types, bt_ind_to_canonical_ind)
            if idx < 0
        )
        raise ValueError(f"{missing!r} is not in list")
    bt_canonical_atom_ind = numpy.full(
        (len(block_types), pbt.max_n_atoms), -1, dtype=numpy.int64
    )
    atom_index_mapping = co.restypes_atom_index_mapping
    for i, bt in enumerate(block_types):
        atom_map = atom_index_mapping[bt.io_equiv_class]
        for j, at in enumerate(bt.atoms):
            bt_canonical_atom_ind[i, j] = atom_map[at.name.strip()]
    return bt_ind_to_canonical_ind, bt_canonical_atom_ind


def declared_metal_connections(co, block_types, type_indices, connections, pose, metal):
    """Yield occupied sites in the declaration order used for canonical I/O."""
    block = block_types[type_indices[pose, metal]]
    for site, name in enumerate(_site_connections(block)):
        partner, conn = connections[pose, metal, block.connection_to_cidx[name]]
        if partner >= 0:
            other = block_types[type_indices[pose, partner]]
            atom = other.connections[conn].atom
            index = co.restypes_atom_index_mapping[other.io_equiv_class][atom]
            yield pose, metal, site, int(partner), int(index)


def prepare_conjugations(block_types):
    """Annotate per block type its attachments (connections but up, down, disulfide and
    metal sites) as (is_metal, atom), its name without them, and the reverse lookup."""

    atoms_for_bt, base_for_bt = [], []
    by_base_and_atoms = {}
    contextual = {}
    for i, bt in enumerate(block_types):
        structural = {
            bt.down_connection_ind,
            bt.up_connection_ind,
            bt.connection_to_cidx.get("dslf", -1),
        }
        structural |= {bt.connection_to_cidx[name] for name in _site_connections(bt)}
        conjugations = [
            conn for ind, conn in enumerate(bt.connections) if ind not in structural
        ]
        # a multiset: an atom bridging two metals carries two connections;
        #   a donor's metal connections are named metal<k>_<atom>
        atoms = tuple(
            sorted((conn.name.startswith("metal"), conn.atom) for conn in conjugations)
        )
        atoms_for_bt.append(atoms)
        # the variant tags to drop are the connections' own names
        tags = {conn.name for conn in conjugations}
        combined = {"nterm"} if "conj_N" in tags else set()
        base = ":".join(
            part for part in bt.name.split(":") if part not in tags | combined
        )
        base_for_bt.append(base)
        if bt.conjugation_context:
            source = ":".join(
                p for p in bt.name.split(":") if not p.startswith(CONTEXT_PREFIX)
            )
            contextual.setdefault(source, {})[bt.conjugation_context] = i
            continue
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
    """Build candidate tables without assuming proteins or default variants.

    Candidate order is the input palette order and remains the tie breaker.
    Conjugated forms are selected by declared bonds, except final ligand
    fragments, whose cut connections already describe their input chemistry.
    """
    block_types = tuple(active_block_types)
    if conjugations is None:
        conjugations = prepare_conjugations(block_types)
    classes, atoms = _create_bt_to_canonical_atom_mapping(
        co, SimpleNamespace(active_block_types=block_types, max_n_atoms=max_n_atoms)
    )
    class_list = classes.tolist()
    non_default = numpy.zeros(len(block_types), dtype=bool)
    is_polymeric = numpy.zeros((co.n_restype_io_equiv_classes,), dtype=bool)
    grouped: dict[tuple[int, int, int], list[int]] = {}
    conj_atoms = conjugations.conjugation_atoms_for_bt
    for index, (bt, class_ind) in enumerate(zip(block_types, class_list)):
        if bt.properties.polymer.is_polymer:
            is_polymeric[class_ind] = True
        if conj_atoms[index] and not bt.is_ligand_fragment:
            continue
        terminus, variant, non_default[index] = _assign_var_inds_for_bt(co, bt)
        grouped.setdefault((class_ind, terminus, variant), []).append(index)
    maximum = max((len(group) for group in grouped.values()), default=1)
    shape = (co.n_restype_io_equiv_classes, 4, N_VARIANT_INDICES, maximum)
    indices = numpy.full(shape, -1, dtype=numpy.int64)
    valid = numpy.zeros(shape, dtype=bool)
    for (ci, ti, vi), bt_inds in grouped.items():
        k = len(bt_inds)
        indices[ci, ti, vi, :k] = bt_inds
        valid[ci, ti, vi, :k] = True
    absent, present = _note_atoms_present_and_absent_from_variants(co, block_types)
    return CanonicalSelection(
        max_n_candidates_for_var_combo=maximum,
        co_equiv_class_is_polymeric=is_polymeric,
        co_polymer_connection_atoms=numpy.asarray(
            list(
                zip(
                    co.polymer_conn_inds.down_atom_for_co_restype,
                    co.polymer_conn_inds.up_atom_for_co_restype,
                )
            ),
            dtype=numpy.int64,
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
