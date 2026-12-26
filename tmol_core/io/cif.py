"""Read mmCIF/PDBx structures with declared component chemistry and unresolved atoms."""

import logging

import biotite.structure as struc
import numpy as np

from tmol_core.io.atom_array import FORMAL_CHARGE_SPECIFIED as _FORMAL_CHARGE_SPECIFIED

logger = logging.getLogger(__name__)

_MISSING_CIF_VALUE = ("", ".", "?")
_SOURCE_FORMAL_CHARGE = "tmol_source_formal_charge"
_CHARGE_VALENCE = {"C": 4, "N": 3, "O": 2, "F": 1, "CL": 1, "BR": 1, "I": 1}
_BOND_ORDER_RANGE = (
    np.array([1, 1, 2, 3, 4, 1, 1, 3, 0, 1]),
    np.array([3, 1, 2, 3, 4, 2, 2, 3, 0, 2]),
)
_TEMPLATE_ANNOTATIONS = frozenset(
    "chain_id res_id ins_code res_name hetero atom_name element charge is_leaving_atom".split()
)


def _component_chemistry_from_cif(cif_path) -> dict:
    """Return authored component chemistry templates ``{comp_id: AtomArray}`` from a CIF."""
    from atomworks.io.utils.ccd import build_ccd_entries_from_cif_block
    from atomworks.io.utils.io_utils import read_any

    entries: dict[str, struc.AtomArray] = {}
    for block in read_any(cif_path).values():
        entries.update(
            _completion_templates(
                build_ccd_entries_from_cif_block(block, on_mismatch="ignore")
            )
        )
    return entries


def _completion_templates(entries):
    from tmol_core.chemical.restypes import _get_element_from_atom_name

    for array in entries.values():
        for name in set(array.get_annotation_categories()) - _TEMPLATE_ANNOTATIONS:
            array.del_annotation(name)
        array.coord[:] = np.nan
        array.chain_id[:] = "A"
        array.res_id[:] = 1
        array.hetero[:] = True
        array.element = np.array(
            [
                str(e) or _get_element_from_atom_name(str(n))
                for n, e in zip(array.atom_name, array.element)
            ],
            dtype="U4",
        )
    return entries


def _component_dictionary_template(res_name: str):
    from atomworks.io.utils.ccd import atom_array_from_ccd_code

    try:
        component = atom_array_from_ccd_code(
            res_name, ccd_mirror_path=None, coords=None
        )
    except (ValueError, AttributeError):
        return None
    return component if component.bonds is not None else None


def _atom_array_from_pdbx(
    cif_path,
    *,
    model: int = 1,
    assembly_id: str | None = None,
):
    """Read PDB/CIF/bcif into an AtomArray with declared unresolved heavy atoms at NaN."""
    from tmol_core.io.atomworks_reader import _read_structure
    from tmol_core.io.ccd_compat import _supplement_mixed_name_templates
    from atomworks.io.utils.ccd import (
        add_annotations_from_ccd,
        custom_ccd_residues,
        get_available_ccd_codes,
    )
    from atomworks.io.utils.link_chemistry import resolve_leaving_atoms

    if assembly_id is not None and (
        not isinstance(assembly_id, str) or not assembly_id
    ):
        raise ValueError("assembly_id must be a nonempty string or None")
    array, block = _read_structure(cif_path, model=model, assembly_id=assembly_id)
    _supplement_mixed_name_templates(array, block)
    array = _with_polymer_entity_flag(array, block)
    array = _with_component_type_annotation(array, block)
    templates = _completion_templates(
        {name: entry.copy() for name, entry in array._custom_ccd_registry.items()}
    )
    authored_charges = _component_formal_charges(block)
    available_ccds = get_available_ccd_codes("")
    authoritative_charges = set(authored_charges)
    for template in templates.values():
        keys = [
            (str(r).strip().upper(), str(a).strip())
            for r, a in zip(template.res_name, template.atom_name)
        ]
        charge_specified = np.array(
            [
                key in authored_charges or str(r) in available_ccds
                for key, r in zip(keys, template.res_name)
            ],
            dtype=bool,
        )
        template.set_annotation(_FORMAL_CHARGE_SPECIFIED, charge_specified)
        authoritative_charges.update(keys[i] for i in np.flatnonzero(charge_specified))

    with custom_ccd_residues(array._custom_ccd_registry):
        stated = (
            np.where(array.charge != 0, array.charge.astype(str), "?")
            if block is None
            else np.full(len(array), "?")
        )
        specified = getattr(array, "pdbx_formal_charge", stated)
        charge_specified = ~np.isin(specified, _MISSING_CIF_VALUE)
        for index in np.flatnonzero(charge_specified):
            array.charge[index] = int(specified[index])
        if hasattr(array, "pdbx_formal_charge"):
            array.set_annotation(
                _SOURCE_FORMAL_CHARGE, np.asarray(specified, dtype=str).copy()
            )
        missing = ~charge_specified & np.isin(
            array.res_name, list(array._custom_ccd_registry)
        )
        if missing.any():
            array.charge[missing] = add_annotations_from_ccd(
                array[missing],
                annotations=["charge"],
                overwrite=True,
                ccd_mirror_path=None,
            ).charge
            for index in np.flatnonzero(missing):
                key = (
                    str(array.res_name[index]).strip().upper(),
                    str(array.atom_name[index]).strip(),
                )
                if key in authored_charges:
                    array.charge[index] = authored_charges[key]
                    charge_specified[index] = True
                elif key in authoritative_charges:
                    charge_specified[index] = True
        array.set_annotation(_FORMAL_CHARGE_SPECIFIED, charge_specified)
        if hasattr(array, "pdbx_formal_charge"):
            array.del_annotation("pdbx_formal_charge")
        array = _with_unresolved_atoms(array, templates)
        product, _ = resolve_leaving_atoms(
            array, preserve_atom_mask=np.zeros(len(array), dtype=bool)
        )
        return _without_misstated_charges(product, templates)


def _without_misstated_charges(array, templates):
    """Zero formal charges on non-metal-bonded C/N/O/halogens that contradict their bonds."""
    from atomworks.constants import METAL_ELEMENTS

    element = np.char.upper(array.element.astype(str))
    valence = np.array([_CHARGE_VALENCE.get(e, 0) for e in element])
    charge = array.charge.astype(int)
    if array.bonds is None or not ((valence > 0) & (charge != 0)).any():
        return array
    bonds = array.bonds.as_array()
    fewest, most = (
        np.bincount(bonds[:, 0], table[bonds[:, 2]], len(array))
        + np.bincount(bonds[:, 1], table[bonds[:, 2]], len(array))
        for table in _BOND_ORDER_RANGE
    )
    metal = np.isin(element, sorted(METAL_ELEMENTS))
    by_metal = np.zeros(len(array), dtype=bool)
    by_metal[bonds[metal[bonds[:, 1]], 0]] = True
    by_metal[bonds[metal[bonds[:, 0]], 1]] = True
    room = np.where(element == "C", valence - np.abs(charge), valence + charge)
    unstated = (valence > 0) & (
        ((np.abs(charge) > 1) & (fewest <= valence))
        | ((element == "O") & (charge == 1) & (most < room))
    )
    for index in np.flatnonzero(unstated):
        name = str(array.res_name[index])
        template = templates.get(name) or _component_dictionary_template(name)
        unstated[index] = template is None or charge[index] not in (
            template.charge[template.atom_name == array.atom_name[index]]
        )
    misstated = (valence > 0) & (fewest > 0) & ~by_metal
    misstated &= ((room < valence) & (fewest > room)) | unstated
    named = np.char.add(
        np.char.add(np.char.add(array.res_name.astype(str), "/"), array.atom_name),
        np.char.add("/", charge.astype(str)),
    )
    misstated &= ~np.isin(named, named[~misstated & (charge != 0)])
    if misstated.any():
        logger.warning(
            "Ignored the charges of %s, which their bonded atoms cannot carry",
            ", ".join(
                f"{array.chain_id[i]}:{array.res_id[i]}:{array.res_name[i]}/"
                f"{array.atom_name[i]} {charge[i]:+d}"
                for i in np.flatnonzero(misstated)
            ),
        )
        array.charge[misstated] = 0
        specified = array.get_annotation(_FORMAL_CHARGE_SPECIFIED).copy()
        specified[misstated] = False
        array.set_annotation(_FORMAL_CHARGE_SPECIFIED, specified)
    return array


def _component_formal_charges(block) -> dict[tuple[str, str], int]:
    if (
        block is None
        or "chem_comp_atom" not in block
        or "charge" not in block["chem_comp_atom"]
    ):
        return {}
    atoms = block["chem_comp_atom"]
    return {
        (str(comp).strip().upper(), str(atom).strip()): int(charge)
        for comp, atom, charge in zip(
            atoms["comp_id"].as_array(str),
            atoms["atom_id"].as_array(str),
            atoms["charge"].as_array(str),
        )
        if str(charge).strip() not in _MISSING_CIF_VALUE
    }


def _with_component_type_annotation(array, block):
    if block is None or "chem_comp" not in block:
        return array
    category = block["chem_comp"]
    if "id" not in category or "type" not in category:
        return array
    declared = {
        str(name).strip().upper(): str(kind).strip().upper()
        for name, kind in zip(
            category["id"].as_array(str), category["type"].as_array(str)
        )
        if str(kind).strip() not in _MISSING_CIF_VALUE
    }
    previous = getattr(array, "chem_comp_type", np.full(array.array_length(), ""))
    array.set_annotation(
        "chem_comp_type",
        np.array(
            [
                declared.get(str(name).upper(), str(old))
                for name, old in zip(array.res_name, previous)
            ]
        ),
    )
    return array


def _with_polymer_entity_flag(atom_array, block):
    categories = atom_array.get_annotation_categories()
    if block is None:
        if "is_polymer" in categories:
            atom_array.set_annotation(
                "tmol_polymer_entity", atom_array.is_polymer.copy()
            )
        return atom_array
    if "entity_id" not in categories or "entity" not in block:
        return atom_array
    entity = block["entity"]
    if "id" not in entity or "type" not in entity:
        return atom_array
    polymer = {
        str(i).strip()
        for i, t in zip(
            entity["id"].as_array(str), np.char.lower(entity["type"].as_array(str))
        )
        if str(t).strip() == "polymer"
    }
    ids = np.char.strip(atom_array.get_annotation("entity_id").astype(str))
    atom_array.set_annotation("tmol_polymer_entity", np.isin(ids, sorted(polymer)))
    return atom_array


def _with_unresolved_atoms(atom_array, declared: dict):
    """Append declared unresolved heavy atoms at NaN coordinates."""
    boundaries = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    starts = boundaries[:-1]
    connections = _connection_atoms_by_residue(atom_array, boundaries)
    templates, chemistry, warned, additions, resolved = (
        dict(declared),
        {},
        set(),
        {},
        {},
    )
    atom_names, elements = atom_array.atom_name, atom_array.element
    finite = np.isfinite(atom_array.coord).all(axis=-1)
    for ri, (start, stop) in enumerate(zip(starts, boundaries[1:])):
        res_name = str(atom_array.res_name[start]).strip()
        if res_name not in templates:
            templates[res_name] = _component_dictionary_template(res_name)
        template = templates.get(res_name)
        if template is None:
            continue
        linked = frozenset(connections.get(ri, ()))
        key = (
            res_name,
            tuple(atom_names[start:stop].tolist()),
            tuple(elements[start:stop].tolist()),
            finite[start:stop].tobytes(),
            linked,
        )
        if key not in resolved:
            resolved[key] = _unresolved_heavy_atoms(
                res_name, atom_array[start:stop], template, linked, chemistry, warned
            )
        if resolved[key]:
            additions[int(start)] = (resolved[key], template)
    return _inserted(atom_array, starts, additions) if additions else atom_array


def _unresolved_heavy_atoms(
    res_name: str, residue, template, linked: frozenset, chemistry: dict, warned: set
) -> list[str] | None:
    from atomworks.io.utils.link_chemistry import get_leaving_atom_groups
    from tmol_core.ligand._input_repair import _get_absent_substitution_leaving_groups
    from tmol_core.ligand._polymer_profile import _completed_connection_atoms

    present = {str(n) for n in residue.atom_name}
    if res_name not in chemistry:
        chemistry[res_name] = (
            frozenset(
                str(n)
                for n, e in zip(template.atom_name, template.element)
                if e not in ("H", "D")
            ),
            get_leaving_atom_groups(template),
        )
    heavy, leaving = chemistry[res_name]
    observed_heavy = {
        str(n)
        for n, e in zip(residue.atom_name, residue.element)
        if e not in ("H", "D")
    }
    if not observed_heavy or not observed_heavy <= heavy:
        if res_name not in warned:
            warned.add(res_name)
            logger.warning(
                "%s: the chemistry available for it does not account for the "
                "atoms the file resolved, so it is taken as resolved",
                res_name,
            )
        return None
    ends = _completed_connection_atoms(template, linked)
    missing = set(heavy - present)
    for end in ends or ():
        for group in leaving.get(end, ()):
            if present.isdisjoint(group):
                missing.difference_update(group)
    for group in _get_absent_substitution_leaving_groups(
        template, residue, set(ends or ())
    ).values():
        missing.difference_update(group)
    return sorted(missing)


def _connection_atoms_by_residue(atom_array, boundaries=None) -> dict:
    if atom_array.bonds is None:
        return {}
    if boundaries is None:
        boundaries = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    n_residues = len(boundaries) - 1
    residue_index = np.repeat(
        np.arange(n_residues, dtype=np.min_scalar_type(n_residues)),
        np.diff(boundaries),
    )
    bonds = atom_array.bonds.as_array()[:, :2]
    cross = bonds[residue_index[bonds[:, 0]] != residue_index[bonds[:, 1]]]
    linked = {}
    for atom in cross.flat:
        linked.setdefault(int(residue_index[atom]), set()).add(
            str(atom_array.atom_name[atom]).strip()
        )
    return linked


def _inserted(atom_array, starts, additions: dict):
    from atomworks.io.utils.atom_array_plus import concatenate_atom_array_plus

    boundaries = list(starts) + [atom_array.array_length()]
    pieces, added_at, total = [], {}, 0
    remap = np.empty(atom_array.array_length(), dtype=np.uint32)
    for begin, end in zip(boundaries, boundaries[1:]):
        pieces.append(atom_array[begin:end])
        remap[begin:end] = np.arange(total, total + end - begin, dtype=np.uint32)
        total += end - begin
        entry = additions.get(int(begin))
        if entry is None:
            continue
        missing, template = entry
        pieces.append(_placeholder_atoms(atom_array, begin, missing, template))
        for name in missing:
            added_at[(int(begin), name)] = total
            total += 1

    combined = concatenate_atom_array_plus(pieces)
    bond_tables = []
    if atom_array.bonds is not None:
        original_bonds = atom_array.bonds.as_array()
        original_bonds[:, :2] = remap[original_bonds[:, :2]]
        bond_tables.append(original_bonds)

    ends = dict(zip(boundaries[:-1], boundaries[1:]))
    added_bonds = []
    for begin, (missing, template) in additions.items():
        missing_set = set(missing)
        position = {
            str(atom_array.atom_name[old]): remap[old]
            for old in range(begin, ends[begin])
        }
        position.update({name: added_at[(begin, name)] for name in missing_set})
        for i, j, order in template.bonds.as_array():
            a, b = str(template.atom_name[i]), str(template.atom_name[j])
            if (
                (a in missing_set or b in missing_set)
                and a in position
                and b in position
            ):
                added_bonds.append((position[a], position[b], int(order)))

    bond_tables.append(np.asarray(added_bonds, dtype=np.uint32).reshape(-1, 3))
    combined.bonds = struc.BondList(
        combined.array_length(), np.concatenate(bond_tables)
    )
    return combined


def _placeholder_atoms(atom_array, begin, missing, template):
    positions = {str(n): i for i, n in enumerate(template.atom_name)}
    indices = [positions[n] for n in missing]
    extra = struc.AtomArray(len(missing))
    extra.coord = np.full((len(missing), 3), np.nan, dtype=np.float32)
    for field in atom_array.get_annotation_categories():
        source = atom_array.get_annotation(field)
        if field == "atom_name":
            value = np.array(missing, dtype=str)
        elif field in ("element", "charge", _FORMAL_CHARGE_SPECIFIED):
            values = getattr(
                template, field, np.zeros(len(template), dtype=source.dtype)
            )
            value = values[indices].astype(source.dtype)
        elif field == _SOURCE_FORMAL_CHARGE:
            value = np.full(len(missing), "?", dtype=source.dtype)
        else:
            value = np.array([source[begin]] * len(missing), dtype=source.dtype)
        extra.set_annotation(field, value)
    return extra
