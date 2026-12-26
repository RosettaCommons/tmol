"""Shared structure chemistry and parameter context preparation."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import logging
import warnings

import numpy
import biotite.structure
from tmol_core.chemical import _metal_table
from tmol_core.io.canonical_ordering import CanonicalOrdering
from tmol_core.io.atom_array import (
    METAL_ORIGIN,
    template_array as _template_array,
    is_metal as _is_metal,
    metal_coordination_bond_mask as _metal_coordination_bond_mask,
)
from tmol_core.weak_identity_cache import WeakIdentityLRU

logger = logging.getLogger(__name__)
RESIDUE_ANNOTATIONS = ("hetero", "is_polymer", "chain_type")
UNKNOWN_RESIDUE_POLICIES = ("drop", "raise")
_SOLVENT_RESIDUE_NAMES = frozenset({"HOH", "WAT", "DOD"})
_ION_FOR_ELEMENT: dict[tuple[str, int], str] | None = None
_ION_ELEMENTS_UPPER: frozenset[str] | None = None


def _ion_lookup():
    global _ION_FOR_ELEMENT, _ION_ELEMENTS_UPPER
    if _ION_FOR_ELEMENT is None:
        ion_for_element: dict[tuple[str, int], str] = {}
        elems: set[str] = set()
        for ion in _metal_table()["ions"]:
            element = ion["element"].upper()
            elems.add(element)
            ion_for_element.setdefault((element, 0), ion["name3"])
            ion_for_element[element, ion["oxidation_state"]] = ion["name3"]
        _ION_FOR_ELEMENT = ion_for_element
        _ION_ELEMENTS_UPPER = frozenset(elems)
    return _ION_FOR_ELEMENT, _ION_ELEMENTS_UPPER


def _supported_residues(template, co, starts, unknown_residues):
    """Return one mask per topology and report omitted residues once per input."""
    if unknown_residues not in UNKNOWN_RESIDUE_POLICIES:
        raise ValueError(
            f"unknown_residues must be one of {UNKNOWN_RESIDUE_POLICIES}, "
            f"got {unknown_residues!r}"
        )

    supported = numpy.zeros(len(starts), dtype=bool)
    unknown_by_name: dict[str, list[str]] = {}
    res_names = template.res_name[starts].tolist()
    restype_index = co.restype_index
    solvent = _SOLVENT_RESIDUE_NAMES
    for i, name in enumerate(res_names):
        if name in solvent:
            continue
        if restype_index(name) >= 0:
            supported[i] = True
            continue
        start = starts[i]
        insertion = template.ins_code[start].strip()
        label = f"{template.chain_id[start]}:{template.res_id[start]}{insertion}"
        unknown_by_name.setdefault(name, []).append(label)
    if not unknown_by_name:
        return supported
    summary = ", ".join(
        f"{name} ({', '.join(labels)})" for name, labels in unknown_by_name.items()
    )
    if unknown_residues == "raise":
        raise ValueError(
            "Unrecognized residues not in CanonicalOrdering: "
            f"{summary}. Pass prepare_ligands=True, supply residue parameters "
            "(ligand_params_files/param_db/canonical_ordering), or pass "
            "unknown_residues='drop' to omit them."
        )
    for name, labels in unknown_by_name.items():
        logger.warning("Unrecognized 3lc %s (omitted %s)", name, ", ".join(labels))
    warnings.warn(
        "Omitting unrecognized residues not in CanonicalOrdering: "
        f"{summary}. Pass prepare_ligands=True, supply residue parameters, or pass "
        "unknown_residues='raise' to reject unrecognized residues.",
        UserWarning,
        stacklevel=4,
    )
    if not supported.any():
        raise ValueError(
            "No supported residues remain after omitting unrecognized residues: "
            f"{summary}."
        )
    return supported


def _without_metal_coordination_bonds(structure):
    if structure.bonds is None:
        return structure, {}
    bonds, coordination = _metal_coordination_bond_mask(structure)
    if not coordination.any():
        return structure, {}
    template = _template_array(structure)
    is_metal = _is_metal(template)
    bound = {}
    for i in bonds[coordination, :2].ravel():
        if not is_metal[i]:
            bound.setdefault(str(template.res_name[i]), set()).add(
                str(template.atom_name[i])
            )
    structure = structure.copy()
    structure.bonds = biotite.structure.BondList(
        template.array_length(), bonds[~coordination]
    )
    return structure, {name: frozenset(atoms) for name, atoms in bound.items()}


def _metal_atom_names(chemdb=None, co=None):
    if chemdb is not None:
        return {
            r.io_equiv_class: r.metal_sites[0].metal_atom
            for r in chemdb.residues
            if r.metal_sites
        }
    out = {}
    for ion in _metal_table()["ions"]:
        names = co.restypes_ordered_atom_names.get(ion["name3"])
        if names:
            virtual = co.restypes_virtual_atoms.get(ion["name3"], frozenset())
            out[ion["name3"]] = next(n for n in names if n and n not in virtual)
    return out


def _chelated_metals(template, metal_atom):
    if template.array_length() == 0:
        return {}
    ion_for_element, ion_elements = _ion_lookup()
    elements = [e.upper() for e in template.element.tolist()]
    if set(elements).isdisjoint(ion_elements):
        return {}
    charge = (
        template.charge.tolist()
        if "charge" in template.get_annotation_categories()
        else None
    )
    starts = biotite.structure.get_residue_starts(template, add_exclusive_stop=True)
    bonds, coords, moved = template.bonds, template.coord, {}
    for start, stop in zip(starts[:-1].tolist(), starts[1:].tolist()):
        if stop - start < 2:
            continue
        metals = [i for i in range(start, stop) if elements[i] in ion_elements]
        if not metals:
            continue
        rest = set(range(start, stop)) - set(metals)
        if not any(elements[i] == "C" for i in rest):
            continue
        partners = [set(bonds.get_bonds(i)[0].tolist()) & rest for i in metals]
        if not all(partners) or not all(
            elements[j] in ("N", "O", "S") for p in partners for j in p
        ):
            continue
        seen, stack = set(), [min(rest)]
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                stack.extend(j for j in bonds.get_bonds(i)[0].tolist() if j in rest)
        if seen != rest:
            continue
        for i in metals:
            name3 = ion_for_element.get(
                (elements[i], 0 if charge is None else int(charge[i]))
            )
            if name3 in metal_atom and numpy.isfinite(coords[i]).all():
                moved[i] = (name3, metal_atom[name3])
    return moved


def _residue_annotations(structure):
    cats = structure.get_annotation_categories()
    names = [n for n in RESIDUE_ANNOTATIONS if n in cats]
    if not names:
        return None
    starts = biotite.structure.get_residue_starts(structure)
    values = [
        v.astype(object) if v.dtype.kind in "US" else v
        for v in (structure.get_annotation(n)[starts] for n in names)
    ]
    return numpy.rec.fromarrays(values, names=names).view(numpy.ndarray)


def _metal_origins(structure):
    if METAL_ORIGIN not in structure.get_annotation_categories():
        return None
    vals = structure.get_annotation(METAL_ORIGIN)[
        biotite.structure.get_residue_starts(structure)
    ]
    out = numpy.empty(len(vals), dtype=object)
    found = False
    for r, value in enumerate(vals):
        if value:
            res_id, ins, name, atom = str(value).split("\t")
            out[r] = (int(res_id), ins, name, atom)
            found = True
        else:
            out[r] = None
    return out if found else None


def _with_peptide_tautomers(structure):
    template = _template_array(structure)
    if template.bonds is None or template.array_length() == 0:
        return structure
    bonds = template.bonds.as_array()
    double = (
        bonds[bonds[:, 2] == biotite.structure.BondType.DOUBLE] if len(bonds) else ()
    )
    if not len(double):
        return structure
    starts = biotite.structure.get_residue_starts(template)
    inter = double[
        numpy.searchsorted(starts, double[:, 0], side="right")
        != numpy.searchsorted(starts, double[:, 1], side="right")
    ]
    if not len(inter):
        return structure
    elements = [e.upper() for e in template.element.tolist()]
    charge = (
        template.charge
        if "charge" in template.get_annotation_categories()
        else numpy.zeros(template.array_length(), dtype=int)
    )
    orders, dropped = {}, set()
    for a, b, _ in inter:
        c, n = (a, b) if elements[a] == "C" else (b, a)
        if elements[c] != "C" or elements[n] != "N":
            continue
        for x, order in zip(*template.bonds.get_bonds(c)):
            if (
                elements[x] in ("O", "S")
                and order == biotite.structure.BondType.SINGLE
                and charge[x] == 0
            ):
                partners = template.bonds.get_bonds(x)[0]
                hs = [h for h in partners if elements[h] in ("H", "D")]
                if len(partners) - len(hs) == 1:
                    orders[frozenset((c, n))] = biotite.structure.BondType.SINGLE
                    orders[frozenset((c, x))] = biotite.structure.BondType.DOUBLE
                    dropped.update(hs)
                    break
    if not orders:
        return structure
    for row in bonds:
        order = orders.get(frozenset((int(row[0]), int(row[1]))))
        if order is not None:
            row[2] = order
    structure = structure.copy()
    structure.bonds = biotite.structure.BondList(template.array_length(), bonds)
    keep = numpy.ones(template.array_length(), dtype=bool)
    keep[list(dropped)] = False
    return structure[..., keep]


def _with_input_chemistry_normalized(structure, metal_atom):
    from tmol_core.io.methyl_branches import annotate_methyl_source_equivalence

    return _with_chelated_metals_split(
        _with_peptide_tautomers(annotate_methyl_source_equivalence(structure)),
        metal_atom,
    )


def _with_chelated_metals_split(structure, metal_atom):
    template = _template_array(structure)
    if template.bonds is None:
        return structure
    moved = _chelated_metals(template, metal_atom)
    if not moved:
        return structure
    starts = biotite.structure.get_residue_starts(template, add_exclusive_stop=True)
    structure = structure.copy()
    template = _template_array(structure)
    bonds = template.bonds.as_array()
    moved_list = list(moved)
    touches = numpy.isin(bonds[:, 0], moved_list) | numpy.isin(bonds[:, 1], moved_list)
    bonds[touches, 2] = biotite.structure.BondType.COORDINATION
    structure.bonds = biotite.structure.BondList(template.array_length(), bonds)

    next_id = {
        c: int(structure.res_id[structure.chain_id == c].max()) + 1
        for c in numpy.unique(structure.chain_id)
    }
    origin = numpy.full(template.array_length(), "", dtype=object)
    if METAL_ORIGIN in structure.get_annotation_categories():
        origin[:] = structure.get_annotation(METAL_ORIGIN)
    for i, (name3, atom_name) in sorted(moved.items()):
        origin[i] = (
            f"{structure.res_id[i]}\t{structure.ins_code[i]}\t"
            f"{structure.res_name[i]}\t{structure.atom_name[i]}"
        )
        chain = structure.chain_id[i]
        structure.res_name[i], structure.atom_name[i] = name3, atom_name
        structure.res_id[i] = next_id[chain]
        next_id[chain] += 1
        structure.hetero[i] = True
    structure.set_annotation(METAL_ORIGIN, origin.astype(str))
    # each ion follows the component it came from, so residues stay contiguous
    order, components = [], set()
    for start, stop in zip(starts[:-1], starts[1:]):
        kept = [i for i in range(start, stop) if i not in moved]
        split = [i for i in range(start, stop) if i in moved]
        order.extend(kept)
        order.extend(split)
        if kept and split:
            components.add(str(template.res_name[kept[0]]))
    registry = getattr(structure, "_custom_ccd_registry", None)
    structure = structure[..., order]
    if registry:
        structure._custom_ccd_registry = _without_chelated_metals(
            registry, components, _ion_elements(metal_atom)
        )
    return structure


def _ion_elements(metal_atom):
    return {
        ion["element"].upper()
        for ion in _metal_table()["ions"]
        if ion["name3"] in metal_atom
    }


def _without_chelated_metals(registry, components, elements):
    out = dict(registry)
    for name in components:
        template = registry.get(name)
        if template is None:
            continue
        is_metal = numpy.isin(
            numpy.char.upper(template.element.astype(str)), list(elements)
        )
        if not is_metal.any():
            continue
        template = template.copy()
        if "stereo" in template.get_annotation_categories():
            for i in numpy.flatnonzero(is_metal):
                for j in template.bonds.get_bonds(i)[0]:
                    template.stereo[j] = "N"
        out[name] = template[~is_metal]
    return out


def _validate_filtered_covalent_partners(
    array, co, atom_res, valid_res, res_names, cut_partners=frozenset()
):
    if array.bonds is None:
        return
    removed = ~valid_res & ~numpy.isin(
        res_names, list(_SOLVENT_RESIDUE_NAMES.union(cut_partners))
    )
    if not numpy.any(removed):
        return
    bonds = array.bonds.as_array()
    if not len(bonds):
        return
    ends = atom_res[bonds[:, :2]]
    crosses = (removed[ends[:, 0]] & valid_res[ends[:, 1]]) | (
        removed[ends[:, 1]] & valid_res[ends[:, 0]]
    )
    type_indices = {name: i for i, name in enumerate(co.restype_io_equiv_classes)}
    connections = co.polymer_conn_inds
    for first, second, order in bonds[crosses]:
        if order == biotite.structure.BondType.COORDINATION:
            continue
        first_res, second_res = atom_res[[first, second]]
        # Orient the candidate in input residue order, preserving insertion codes.
        if first_res > second_res:
            first, second = second, first
            first_res, second_res = second_res, first_res
        first_name, second_name = array.res_name[[first, second]]
        first_type = type_indices.get(first_name)
        second_type = type_indices.get(second_name)

        def fills(index, res_type, res_name, role):
            if res_type is None:
                return True
            atom = co.restypes_atom_index_mapping[res_name].get(
                array.atom_name[index], -1
            )
            return atom >= 0 and atom == role[res_type]

        up = connections.up_atom_for_co_restype
        down = connections.down_atom_for_co_restype
        if (
            second_res == first_res + 1
            and array.chain_id[first] == array.chain_id[second]
            and (
                (
                    fills(first, first_type, first_name, up)
                    and fills(second, second_type, second_name, down)
                )
                or (
                    fills(first, first_type, first_name, down)
                    and fills(second, second_type, second_name, up)
                    and (array.res_id[first], array.ins_code[first])
                    > (array.res_id[second], array.ins_code[second])
                )
            )
        ):
            continue

        def label(index):
            return (
                f"{array.res_name[index]} {array.chain_id[index]}:"
                f"{array.res_id[index]}{array.ins_code[index]}"
                f"/{array.atom_name[index]}"
            )

        raise ValueError(
            "Cannot discard an incomplete or unsupported residue while retaining "
            "its covalent partner: declared bond "
            f"{label(first)} -- {label(second)} would be lost. "
            "Supply the required backbone coordinates/chemical definition, or "
            "explicitly select a complete covalent component before construction."
        )


def _filter_supported_atoms_and_connectivity(  # noqa: C901
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    co: CanonicalOrdering,
    *,
    filter_missing_mainchain: bool = True,
    cut_partners: frozenset[str] = frozenset(),
    unknown_residues: str = "drop",
):
    template = _template_array(biotite_structure)
    starts_with_stop = biotite.structure.get_residue_starts(
        template, add_exclusive_stop=True
    )
    biotite_residue_starts = starts_with_stop[:-1]
    valid_res = _supported_residues(
        template, co, biotite_residue_starts, unknown_residues
    )

    n_missing_mainchain = 0
    if filter_missing_mainchain:
        atom_names = template.atom_name.tolist()
        res_names = template.res_name.tolist()
        all_resolved = (
            numpy.isfinite(biotite_structure.coord)
            .all(
                axis=(
                    (0, 2)
                    if isinstance(biotite_structure, biotite.structure.AtomArrayStack)
                    else 1
                )
            )
            .tolist()
        )
        starts_list = starts_with_stop.tolist()
        required_map = co.restypes_required_mainchain_atoms
        atom_index_map = co.restypes_atom_index_mapping
        for i in range(len(valid_res)):
            if not valid_res[i]:
                continue
            start, end = starts_list[i], starts_list[i + 1]
            res_name3 = res_names[start]
            required = required_map.get(res_name3)
            if not required:
                continue
            mapping = atom_index_map[res_name3]
            present = {
                mapping[atom_names[j]]
                for j in range(start, end)
                if all_resolved[j] and atom_names[j] in mapping
            }
            missing = {name for name in required if mapping[name] not in present}
            if missing:
                logger.warning(
                    "Residue %s %s %d is missing mainchain atoms %s; skipping",
                    template.chain_id[start],
                    res_name3,
                    template.res_id[start],
                    sorted(missing),
                )
                valid_res[i] = False
                n_missing_mainchain += 1
    if n_missing_mainchain and not valid_res.any():
        # 1A1D: a CA-only trace leaves no residue with its mainchain
        raise ValueError(
            f"No residue remains: {n_missing_mainchain} polymer residues lack "
            "mainchain atoms (a CA-only or P-only trace model?) and were dropped. "
            "A PoseStack needs resolved backbones; rebuild them first or pass "
            "complete coordinates."
        )
    atom_res = numpy.repeat(
        numpy.arange(len(biotite_residue_starts), dtype=numpy.intp),
        numpy.diff(starts_with_stop),
    )
    _validate_filtered_covalent_partners(
        template,
        co,
        atom_res,
        valid_res,
        template.res_name[biotite_residue_starts],
        cut_partners,
    )
    valid_atoms = valid_res[atom_res]

    # A kept residue whose neighbor was dropped has an unknown connection on
    # that side; the ends of the kept set are termini, so they are marked after
    # filtering
    lower = numpy.roll(valid_res, 1)[valid_res]
    upper = numpy.roll(valid_res, -1)[valid_res]
    if lower.size:
        lower[0] = True
        upper[-1] = True
    not_connected = numpy.invert(numpy.column_stack((lower, upper)))

    return biotite_structure[..., valid_atoms], not_connected


def _extract_residue_metadata(
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    not_connected,
):
    starts = biotite.structure.get_residue_starts(biotite_structure)
    # Residue labels are not chain identities; Biotite's get_chain_starts splits
    # whenever res_id decreases. Retain explicit entity/symmetry IDs.
    cats = biotite_structure.get_annotation_categories()
    keys = [k for k in ("chain_id", "entity_id", "sym_id") if k in cats]
    boundaries = numpy.zeros(max(0, len(starts) - 1), dtype=bool)
    for key in keys:
        vals = biotite_structure.get_annotation(key)[starts]
        boundaries |= vals[1:] != vals[:-1]
    chain_id_for_res = numpy.cumsum(numpy.r_[0, boundaries])[: len(starts)]

    if len(chain_id_for_res) > 1:
        diff = chain_id_for_res[1:] != chain_id_for_res[:-1]
        not_connected[1:, 0] &= ~diff
        not_connected[:-1, 1] &= ~diff

    return (
        chain_id_for_res,
        biotite_structure.chain_id[starts],
        biotite_structure.ins_code[starts],
        biotite_structure.res_id[starts],
        biotite_structure.res_name[starts],
    )


def _normalize_input_identifiers(biotite_structure, name3_aliases):
    """Resolve residue aliases and AtomWorks assembly instances without mutation.

    An aliased residue is read as the one it names, so nothing downstream --
    atom mapping, restype lookup, nonstandard-residue detection -- ever sees
    the input name. Atom names follow through the target's atom aliases.
    """
    chains = (
        biotite_structure.chain_iid
        if "chain_iid" in biotite_structure.get_annotation_categories()
        else biotite_structure.chain_id
    )
    names = biotite_structure.res_name
    rename_residues = bool(name3_aliases) and any(
        name in name3_aliases for name in numpy.unique(names)
    )
    if not rename_residues and (
        chains is biotite_structure.chain_id
        or numpy.array_equal(chains, biotite_structure.chain_id)
    ):
        return biotite_structure
    renamed = biotite_structure.copy()
    renamed.chain_id = chains.copy()
    if rename_residues:
        renamed.res_name = numpy.array([name3_aliases.get(n, n) for n in names])
    return renamed


def with_supplied_terminal_chemistry(structure, chemical_database, co):
    """Annotate complete supplied termini without generating or protonating atoms.

    The reference structure's finite atoms and bonds define this fixed state;
    an external coordinate tensor never enters the decision. Existing explicit
    protonation variants remain authoritative. Ensemble models must agree.
    """
    from .input_termini import (
        EXPLICIT_TERMINI,
        _validate_connection_hydrogens,
        _with_stated_termini,
    )
    from .protonation_input import (
        PROTONATION_VARIANT,
        _database_forms,
        _map_stack_chemistry,
        _residues_lacking_hydrogens,
        _stated_terminal_variants,
    )

    if isinstance(structure, biotite.structure.AtomArrayStack):
        return _map_stack_chemistry(
            structure,
            lambda model: with_supplied_terminal_chemistry(
                model, chemical_database, co
            ),
            "Supplied terminal chemistry differs between models of this stack",
        )
    structure = _with_stated_termini(structure, chemical_database, co)
    _validate_connection_hydrogens(structure, chemical_database)
    if PROTONATION_VARIANT in structure.get_annotation_categories():
        return structure
    if EXPLICIT_TERMINI not in structure.get_annotation_categories() or not numpy.any(
        structure.get_annotation(EXPLICIT_TERMINI) & 1
    ):
        return structure
    forms = _database_forms(chemical_database)
    starts, lacking = _residues_lacking_hydrogens(
        structure, co.restype_io_equiv_classes, forms
    )
    variant = _stated_terminal_variants(structure, starts, lacking, forms)
    if (variant >= 0).any():
        structure = structure.copy()
        structure.set_annotation(PROTONATION_VARIANT, variant)
    return structure


def detected_metal_bonds_from_biotite(biotite_structure, co, chemdb):
    """Detect metal coordination bonds using the shared host canonical plan."""
    from types import SimpleNamespace
    from tmol_core.io.canonical_atom_array import prepare_canonical_atom_array

    template = _template_array(biotite_structure)
    known = numpy.isin(
        template.res_name, [*co.restype_io_equiv_classes, *co.name3_aliases]
    )
    plan = prepare_canonical_atom_array(
        biotite_structure if known.all() else template[known],
        co,
        chemical_database=chemdb,
    )
    fields = plan.fields
    host = SimpleNamespace(
        res_types=fields["res_types"],
        coords=fields["coords"],
        metal_sites=fields.get("metal_sites"),
        metal_coordination=fields.get("metal_coordination"),
        disulfides=fields.get("disulfides"),
        chain_labels=fields["chain_labels"],
        res_labels=fields["res_labels"],
        residue_insertion_codes=fields["residue_insertion_codes"],
    )
    return detected_metal_bonds_for_canonical(biotite_structure, co, chemdb, host)


def _can_skip_pass2_termini(structure, base_chemdb, new_chemdb, new_co) -> bool:
    """True when residues appended to ``base_chemdb`` cannot change Pass-1 termini checks."""
    if new_chemdb is base_chemdb and new_co is None:
        return True
    from tmol_core.io.input_termini import _parent_prefix

    cur = new_chemdb
    while cur is not base_chemdb:
        parent, _ = _parent_prefix(cur)
        if parent is None:
            return False
        cv, pv = getattr(cur, "variants", None), getattr(parent, "variants", None)
        if cv is not pv and cv != pv:
            return False
        cur = parent
    tail = new_chemdb.residues[len(base_chemdb.residues) :]
    base_names = {r.base_name for r in base_chemdb.residues}
    if any(
        r.base_name in base_names
        or any(c.name in ("up", "down") for c in r.connections)
        for r in tail
    ):
        return False
    base_co = CanonicalOrdering.from_chemdb(base_chemdb)
    eff_co = new_co if new_co is not None else CanonicalOrdering.from_chemdb(new_chemdb)
    if (
        eff_co.up_termini_patches != base_co.up_termini_patches
        or eff_co.down_termini_patches != base_co.down_termini_patches
        or {k: v for k, v in eff_co.termini_only_atoms.items() if v}
        != {k: v for k, v in base_co.termini_only_atoms.items() if v}
    ):
        return False
    if not tail:
        return True
    tail_classes = {r.io_equiv_class for r in tail}
    if not tail_classes.isdisjoint(base_co.restype_io_equiv_classes):
        return False
    template = _template_array(structure)
    elems = template.element
    is_h = (elems == "H") | (elems == "D") | (elems == "h") | (elems == "d")
    if is_h.any():
        tail_res = tail_classes | {
            a.name3 for a in new_chemdb.name3_aliases if a.read_as in tail_classes
        }
        in_tail_h = is_h & numpy.isin(template.res_name, list(tail_res))
        if in_tail_h.any():
            if template.bonds is None:
                return False
            bonds = template.bonds.as_array()
            bound = numpy.zeros(template.array_length(), dtype=bool)
            if len(bonds):
                bound[bonds[:, :2]] = True
            if numpy.any(in_tail_h & ~bound):
                return False
    return True


_BACKBONE_CONNECTIONS = WeakIdentityLRU()


def _backbone_connections(chemdb) -> dict[str, tuple[str | None, str | None]]:
    def _build():
        backbone: dict[str, tuple[str | None, str | None]] = {}
        for residue in chemdb.residues:
            conns = {
                c.name: c.atom for c in residue.connections if c.name in ("up", "down")
            }
            cls = residue.io_equiv_class
            prev = backbone.get(cls, (None, None))
            backbone[cls] = (prev[0] or conns.get("up"), prev[1] or conns.get("down"))
        return backbone, tuple(chemdb.residues)

    backbone, snap = _BACKBONE_CONNECTIONS.get_or_create(chemdb, (), _build)
    if len(chemdb.residues) != len(snap) or any(
        a is not b for a, b in zip(chemdb.residues, snap)
    ):
        backbone = _build()[0]
    return backbone


def _with_input_hydrogens(
    biotite_structure,
    ph,
    co,
    chemdb,
    find_metal_coordination,
    *,
    skip_termini: bool = False,
):
    """The input with AtomWorks' protonation of residues lacking hydrogens (only
    ``co``'s if given), seeing detected metal bonds and ``chemdb`` backbone links."""
    from tmol_core.chemical.default import default_canonical_ordering
    from .input_termini import (
        EXPLICIT_TERMINI,
        _validate_connection_hydrogens,
        _with_stated_termini,
    )
    from .protonation_input import (
        PROTONATION_VARIANT,
        _database_forms,
        _residues_lacking_hydrogens,
        _with_atomworks_hydrogens,
    )

    if not skip_termini:
        biotite_structure = _with_stated_termini(biotite_structure, chemdb, co)
        _validate_connection_hydrogens(biotite_structure, chemdb)
    template = _template_array(biotite_structure)
    categories = template.get_annotation_categories()
    if PROTONATION_VARIANT in categories:
        return biotite_structure
    aliases = {a.name3: a.read_as for a in chemdb.name3_aliases}
    names = None
    if co is not None:
        # Custom residue parameters already define their hydrogen chemistry.
        # A same-named CCD entry may describe an entirely different ligand.
        names = set(co.restype_io_equiv_classes) & set(
            default_canonical_ordering().restype_io_equiv_classes
        )
        names |= {alias for alias, name in aliases.items() if name in names}
    forms = _database_forms(chemdb)
    lacking_info = None
    if EXPLICIT_TERMINI not in categories:
        lacking_info = _residues_lacking_hydrogens(biotite_structure, names, forms)
        if not lacking_info[1].any():
            return biotite_structure
    metal_atom = _metal_atom_names(chemdb=chemdb)
    ident_norm = _normalize_input_identifiers(biotite_structure, aliases)
    split = _with_input_chemistry_normalized(ident_norm, metal_atom)
    if ident_norm is not biotite_structure or split is not ident_norm:
        # Only re-scan lacking hydrogens if chemistry/splits actually changed structure
        if (
            ident_norm is not biotite_structure
            or split.array_length() != ident_norm.array_length()
            or not numpy.array_equal(split.res_name, ident_norm.res_name)
        ):
            lacking_info = None
    biotite_structure = split
    coordination = None
    res_name = _template_array(biotite_structure).res_name
    if find_metal_coordination and numpy.isin(res_name, list(metal_atom)).any():
        coordination = detected_metal_bonds_from_biotite(
            biotite_structure, co or default_canonical_ordering(), chemdb
        )

    return _with_atomworks_hydrogens(
        biotite_structure,
        ph=ph,
        residue_names=names,
        coordination=coordination,
        backbone=_backbone_connections(chemdb),
        forms=forms,
        _lacking_info=lacking_info,
    )


def pose_build_result(pose, details, *, context, return_missing):
    """Both builders compute the missing-atom mask even for a pose-only call."""
    if context is not None:
        return pose, context
    if return_missing or len(details) > 1:
        return pose, details
    return pose


_PRE_PROTONATED_INPUT: ContextVar[tuple[object, object, float] | None] = ContextVar(
    "tmol_pre_protonated_input", default=None
)


def prepare_pose_input(
    structure,
    context,
    *,
    build_context,
    default_database,
    atom37_coords,
    find_metal_coordination,
    param_db,
    prepare_ligands,
    ligand_ph,
    **options,
):
    """Use the same protonation states for ligand typing and pose construction."""
    pre_protonated = False
    base_chemdb = None
    if context is not None:
        if param_db is not None or options.get("ligand_params_files"):
            raise ValueError(
                "Pass either context= or param_db=/ligand_params_files, not both; the context "
                "already carries its parameter database."
            )
        if prepare_ligands:
            raise ValueError(
                "context= already contains prepared ligands; do not also pass prepare_ligands=True."
            )
        _check_multimodel_stereo(
            structure, context.parameter_database, default_database()
        )
    else:
        token = None
        if prepare_ligands and atom37_coords is None:
            # Keep residue-specific hydrogen assignments. Once a ligand has been
            # registered, the second pass defers to its prepared chemistry.
            base_chemdb = (param_db or default_database()).chemical
            structure = _with_input_hydrogens(
                structure,
                ligand_ph,
                None,
                base_chemdb,
                find_metal_coordination,
            )
            pre_protonated = True
            token = _PRE_PROTONATED_INPUT.set(
                (structure, base_chemdb, float(ligand_ph))
            )
        try:
            context = build_context(
                structure,
                param_db=param_db,
                prepare_ligands=prepare_ligands,
                ligand_ph=ligand_ph,
                **options,
            )
        finally:
            if token is not None:
                _PRE_PROTONATED_INPUT.reset(token)
    if atom37_coords is None and not (
        pre_protonated and context.parameter_database.chemical is base_chemdb
    ):
        skip_termini = pre_protonated and _can_skip_pass2_termini(
            structure,
            base_chemdb,
            context.parameter_database.chemical,
            context.canonical_ordering,
        )
        structure = _with_input_hydrogens(
            structure,
            ligand_ph,
            context.canonical_ordering,
            context.parameter_database.chemical,
            find_metal_coordination,
            skip_termini=skip_termini,
        )
    return structure, context


@dataclass(frozen=True)
class ContextPreparation:
    structure: object
    parameter_database: object
    canonical_ordering: object
    fragment_definitions: object
    cut_covalent_partners: object
    use_default_context: bool


def _check_multimodel_stereo(structure, db, default_db) -> None:
    if not (
        isinstance(structure, biotite.structure.AtomArrayStack)
        and len(structure) > 1
        and db is not default_db
    ):
        return
    default_bases = {r.base_name for r in default_db.chemical.residues}
    default_names = {
        n
        for r in default_db.chemical.residues
        for n in (r.base_name, r.io_equiv_class, r.name3)
        if n
    }
    nonstandard = {
        n
        for r in db.chemical.residues
        if r.base_name not in default_bases
        for n in (r.base_name, r.io_equiv_class, r.name3)
        if n and n not in default_names
    }
    _validate_multimodel_ligand_stereochemistry(
        structure, nonstandard, chemical=db.chemical
    )


def _residue_with_covalent_neighbors(
    model, start: int, end: int, internal_bonds, ext_indices, cross_bonds
):
    """Build an AtomArray for one residue plus covalently bonded external atoms."""
    reindexed = internal_bonds.astype(int, copy=True) if len(internal_bonds) else None
    if reindexed is not None:
        reindexed[:, :2] -= int(start)
    if not ext_indices:
        sub = model[start:end]
        if reindexed is not None and (
            sub.bonds is None or len(sub.bonds.as_array()) != len(reindexed)
        ):
            sub = sub.copy()
            sub.bonds = biotite.structure.BondList(len(sub), reindexed)
        return sub, 0
    sub = model[
        numpy.concatenate(
            [numpy.arange(start, end, dtype=int), numpy.asarray(ext_indices, dtype=int)]
        )
    ]
    ext_pos = {ext_idx: (end - start) + r for r, ext_idx in enumerate(ext_indices)}
    any_b, single_b = int(biotite.structure.BondType.ANY), int(
        biotite.structure.BondType.SINGLE
    )
    rows = [reindexed] if reindexed is not None else []
    if cross_bonds:
        rows.append(
            numpy.asarray(
                [
                    (i - start, ext_pos[e], single_b if bt == any_b else bt)
                    for i, e, bt in cross_bonds
                ],
                dtype=int,
            )
        )
    sub.bonds = biotite.structure.BondList(
        len(sub), numpy.vstack(rows) if rows else numpy.empty((0, 3), dtype=int)
    )
    return sub, len(ext_indices)


def _ligand_stereochemistry_signature(residue, res_name: str, n_external: int = 0):
    """Observed tetrahedral chiral centers and double-bond stereo for one residue."""
    from rdkit import Chem
    from tmol_core.ligand._rdkit_mol import (
        _assign_stereochemistry_from_3d,
        _rdkit_mol_from_ligand_atom_array,
    )

    mol = _rdkit_mol_from_ligand_atom_array(
        residue, res_name=res_name, keep_hydrogens=False
    )
    n_internal = mol.GetNumAtoms() - n_external
    if n_external:
        for rank in range(n_external):
            mol.GetAtomWithIdx(n_internal + rank).SetIsotope(200 + rank)
        _assign_stereochemistry_from_3d(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return (
        tuple(
            (a.GetIdx(), int(a.GetChiralTag()))
            for a in mol.GetAtoms()
            if a.GetIdx() < n_internal
            and a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        ),
        tuple(
            (b.GetIdx(), int(b.GetStereo()), tuple(b.GetStereoAtoms()))
            for b in mol.GetBonds()
            if b.GetStereo() != Chem.BondStereo.STEREONONE
        ),
    )


def _chemical_internal_bonds(template, start: int, end: int, res_name: str, chemical):
    """Synthesize global-indexed intra-residue bonds from chemical definitions."""
    empty = numpy.empty((0, 3), dtype=int)
    if chemical is None:
        return empty
    from tmol_core.chemical.bond_orders import _bond_type_name

    atom_to_idx = {
        str(n).strip(): start + off
        for off, n in enumerate(template.atom_name[start:end])
    }
    candidates = [
        r for r in chemical.residues if r.name == res_name or r.base_name == res_name
    ]
    if not candidates:
        return empty
    best = max(
        candidates,
        key=lambda r: (r.name == res_name, sum(a.name in atom_to_idx for a in r.atoms)),
    )
    bt_enum = biotite.structure.BondType
    single = int(bt_enum.SINGLE)
    rows = [
        (ia, ib, int(getattr(bt_enum, _bond_type_name(bond), single)))
        for bond in best.bonds
        if (ia := atom_to_idx.get(bond[0])) is not None
        and (ib := atom_to_idx.get(bond[1])) is not None
        and ia != ib
    ]
    return numpy.asarray(rows, dtype=int) if rows else empty


def _validate_multimodel_ligand_stereochemistry(
    structure, prepared_names, *, chemical=None
) -> None:
    """Require all models in an AtomArrayStack to agree on prepared ligand stereo."""
    if not prepared_names or len(structure) <= 1:
        return
    from atomworks.constants import METAL_ELEMENTS

    template = structure[0]
    empty = numpy.empty((0, 3), dtype=int)
    all_bonds = template.bonds.as_array() if template.bonds is not None else empty
    if not len(all_bonds) and chemical is None:
        return
    elements = template.element
    starts = biotite.structure.get_residue_starts(template, add_exclusive_stop=True)
    for start, end in zip(starts[:-1], starts[1:]):
        res_name = str(template.res_name[start])
        if res_name not in prepared_names:
            continue
        if len(all_bonds):
            a_in = (all_bonds[:, 0] >= start) & (all_bonds[:, 0] < end)
            b_in = (all_bonds[:, 1] >= start) & (all_bonds[:, 1] < end)
            internal_bonds, cross_mask = all_bonds[a_in & b_in], a_in ^ b_in
        else:
            internal_bonds, cross_mask = empty, ()
        if chemical is not None:
            chem_bonds = _chemical_internal_bonds(
                template, int(start), int(end), res_name, chemical
            )
            if len(chem_bonds):
                seen = {
                    (min(int(a), int(b)), max(int(a), int(b)))
                    for a, b, _ in internal_bonds
                }
                extra = [
                    r
                    for r in chem_bonds
                    if (min(int(r[0]), int(r[1])), max(int(r[0]), int(r[1])))
                    not in seen
                ]
                if extra:
                    ex = numpy.asarray(extra, dtype=int)
                    internal_bonds = (
                        numpy.vstack([internal_bonds, ex])
                        if len(internal_bonds)
                        else ex
                    )
        cross_bonds, ext_set = [], set()
        for a, b, btype in all_bonds[cross_mask] if numpy.any(cross_mask) else ():
            ia, ie = (int(a), int(b)) if start <= a < end else (int(b), int(a))
            elem = str(elements[ie]).upper()
            if elem not in ("H", "D") and elem not in METAL_ELEMENTS:
                ext_set.add(ie)
                cross_bonds.append((ia, ie, int(btype)))
        if not len(internal_bonds) and not cross_bonds:
            continue
        ext_indices = sorted(ext_set)
        ref_res, n_ext = _residue_with_covalent_neighbors(
            template, start, end, internal_bonds, ext_indices, cross_bonds
        )
        ref_sig = _ligand_stereochemistry_signature(ref_res, res_name, n_ext)
        for model_idx in range(1, len(structure)):
            model_res, _ = _residue_with_covalent_neighbors(
                structure[model_idx],
                start,
                end,
                internal_bonds,
                ext_indices,
                cross_bonds,
            )
            if _ligand_stereochemistry_signature(model_res, res_name, n_ext) != ref_sig:
                raise ValueError(
                    "Multi-model AtomArrayStack has inconsistent ligand "
                    f"stereochemistry for {template.chain_id[start]}:"
                    f"{template.res_id[start]}{template.ins_code[start]}:{res_name} "
                    f"between model 0 and model {model_idx}"
                )


def prepare_structure_context(
    structure,
    *,
    parameter_database,
    default_database,
    prepare_ligands,
    ligand_ph,
    strict_atom_types,
    strict_ligands,
    ligand_params_files,
    ligand_params_output=None,
    chem_comp_types,
    ligand_seed,
    ligand_hydrogens,
    ligand_preparer,
):
    """Prepare chemistry once, retaining the caller's database and strict policy.

    The frontend supplies only default context and execution services. Supplied
    parameter files, normalization order, metal bond handling, fragment/cut
    metadata and ligand options are shared with the mature constructor.
    """
    from tmol_core.io.missing_atoms import validate_ligand_hydrogens

    validate_ligand_hydrogens(ligand_hydrogens)
    db = parameter_database
    if ligand_params_files and not prepare_ligands:
        from tmol_core.ligand import inject_params_files

        db = inject_params_files(
            db or default_database(),
            ligand_params_files,
            strict_atom_types=strict_atom_types,
        )
    chemical = (db or default_database()).chemical
    pre = _PRE_PROTONATED_INPUT.get()
    already_protonated = (
        pre is not None
        and pre[0] is structure
        and pre[1] is chemical
        and pre[2] == float(ligand_ph)
    )
    structure = _normalize_input_identifiers(
        structure, {alias.name3: alias.read_as for alias in chemical.name3_aliases}
    )
    normalized_same = already_protonated and structure is pre[0]
    default_db = default_database()
    if not prepare_ligands:
        structure = _with_chelated_metals_split(
            structure, _metal_atom_names(chemdb=chemical)
        )
        out_db = db or default_db
        _check_multimodel_stereo(structure, out_db, default_db)
        return ContextPreparation(structure, out_db, None, (), frozenset(), db is None)
    structure = _with_input_chemistry_normalized(
        structure, _metal_atom_names(chemdb=chemical)
    )
    if not (normalized_same and structure is pre[0]):
        structure = _with_input_hydrogens(structure, ligand_ph, None, chemical, True)
    structure, coordinating_atoms = _without_metal_coordination_bonds(structure)
    using_default = db is None
    db, ordering, fragments, cut_partners = ligand_preparer(
        _template_array(structure),
        param_db=db or default_db,
        ph=ligand_ph,
        strict_atom_types=strict_atom_types,
        params_files=ligand_params_files,
        params_output=ligand_params_output,
        strict_ligands=strict_ligands,
        return_fragment_definitions=True,
        return_cut_partners=True,
        chem_comp_types=chem_comp_types,
        seed=ligand_seed,
        coordinating_atoms=coordinating_atoms,
        input_hydrogen_names=ligand_hydrogens != "rebuild",
    )
    _check_multimodel_stereo(structure, db, default_db)
    return ContextPreparation(
        structure,
        db,
        ordering,
        fragments,
        cut_partners,
        using_default and db is default_db and not fragments,
    )


def detected_metal_bonds_for_canonical(structure, co, chemdb, cf):
    """Map shared metal/disulfide decisions back to original input atom indices."""
    from tmol_core.io.disulfides import prepare_disulfide_search, resolve_disulfides
    from tmol_core.io.metal_detection import declared_metal_sites, find_metal_geometries

    template = _template_array(structure)
    if not (cf.res_types >= 0).all():
        return None
    declared, required = declared_metal_sites(cf.metal_sites, cf.metal_coordination)
    plan = prepare_disulfide_search(
        co.cys_inds.cys_co_aa_inds,
        cf.res_types,
        cf.disulfides,
        True,
        co.cys_inds.sg_atoms_for_co_cys if co.cys_inds.sg_atom_for_co_cys < 0 else None,
    )
    _, disulfide_variants = resolve_disulfides(
        plan,
        cf.coords if plan.search else None,
        co.cys_inds.sg_atom_for_co_cys,
    )
    _, assignments = find_metal_geometries(
        co,
        chemdb,
        cf.res_types,
        cf.coords,
        excluded_donor_residues=disulfide_variants != 0,
        declared_sites=declared,
        find_additional=True,
        required_donors=required,
    )
    ins = template.ins_code
    index = {
        key: i
        for i, key in enumerate(
            zip(template.chain_id, template.res_id, ins, template.atom_name)
        )
    }
    metallic = numpy.isin(
        numpy.char.upper(template.element.astype(str)),
        [e.upper() for e in _ion_elements(_metal_atom_names(chemdb=chemdb))],
    )

    def atom_of(pose, res, atom):
        name = co.restypes_ordered_atom_names[
            co.restype_io_equiv_classes[int(cf.res_types[pose, res])]
        ][atom]
        return index.get(
            (
                cf.chain_labels[pose, res],
                int(cf.res_labels[pose, res]),
                str(cf.residue_insertion_codes[pose, res] or ""),
                name,
            )
        )

    pairs = []
    for (pose, metal), got in assignments:
        if pose != 0:
            continue
        chain, res_id = cf.chain_labels[0, metal], int(cf.res_labels[0, metal])
        metals = numpy.flatnonzero(
            metallic & (template.chain_id == chain) & (template.res_id == res_id)
        )
        for res, atom in got.donor_atoms:
            donor = atom_of(0, res, atom)
            if donor is None or not len(metals):
                continue
            dist = numpy.linalg.norm(
                template.coord[metals] - template.coord[donor], axis=-1
            )
            pairs.append((int(metals[numpy.argmin(dist)]), donor))
    return numpy.array(pairs, dtype=numpy.int64).reshape(-1, 2)
