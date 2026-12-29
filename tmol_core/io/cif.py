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


def _charge_key(res, atom) -> tuple[str, str]:
    return str(res).strip().upper(), str(atom).strip()


def _cif_columns(block, category: str, *cols: str):
    if block is None or category not in block:
        return None
    cat = block[category]
    return [cat[c].as_array(str) for c in cols] if all(c in cat for c in cols) else None


def _heavy_names(array) -> frozenset[str]:
    return frozenset(
        str(n) for n, e in zip(array.atom_name, array.element) if e not in ("H", "D")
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
        array.coord[:], array.chain_id[:], array.res_id[:], array.hetero[:] = (
            np.nan,
            "A",
            1,
            True,
        )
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
        comp = atom_array_from_ccd_code(res_name, ccd_mirror_path=None, coords=None)
    except (ValueError, AttributeError):
        return None
    return comp if comp.bonds is not None else None


def _atom_array_from_pdbx(cif_path, *, model: int = 1, assembly_id: str | None = None):
    """Read PDB/CIF/bcif into an AtomArray with declared unresolved heavy atoms at NaN."""
    from atomworks.io.utils.ccd import (
        add_annotations_from_ccd,
        custom_ccd_residues,
        get_available_ccd_codes,
    )
    from atomworks.io.utils.link_chemistry import resolve_leaving_atoms
    from tmol_core.io.atomworks_reader import _read_structure
    from tmol_core.io.ccd_compat import _supplement_mixed_name_templates

    if assembly_id is not None and (
        not isinstance(assembly_id, str) or not assembly_id
    ):
        raise ValueError("assembly_id must be a nonempty string or None")
    array, block = _read_structure(cif_path, model=model, assembly_id=assembly_id)
    _supplement_mixed_name_templates(array, block)
    array = _with_component_type_annotation(
        _with_polymer_entity_flag(array, block), block
    )
    templates = _completion_templates(
        {k: v.copy() for k, v in array._custom_ccd_registry.items()}
    )
    authored = _component_formal_charges(block)
    avail = get_available_ccd_codes("")
    auth_charges = set(authored)
    for tmpl in templates.values():
        keys = [_charge_key(r, a) for r, a in zip(tmpl.res_name, tmpl.atom_name)]
        spec = np.array(
            [k in authored or str(r) in avail for k, r in zip(keys, tmpl.res_name)],
            dtype=bool,
        )
        tmpl.set_annotation(_FORMAL_CHARGE_SPECIFIED, spec)
        auth_charges.update(keys[i] for i in np.flatnonzero(spec))

    with custom_ccd_residues(array._custom_ccd_registry):
        stated = (
            np.where(array.charge != 0, array.charge.astype(str), "?")
            if block is None
            else np.full(len(array), "?")
        )
        specified = getattr(array, "pdbx_formal_charge", stated)
        cspec = ~np.isin(specified, _MISSING_CIF_VALUE)
        for idx in np.flatnonzero(cspec):
            array.charge[idx] = int(specified[idx])
        if hasattr(array, "pdbx_formal_charge"):
            array.set_annotation(
                _SOURCE_FORMAL_CHARGE, np.asarray(specified, dtype=str).copy()
            )
        missing = ~cspec & np.isin(array.res_name, list(array._custom_ccd_registry))
        if missing.any():
            array.charge[missing] = add_annotations_from_ccd(
                array[missing],
                annotations=["charge"],
                overwrite=True,
                ccd_mirror_path=None,
            ).charge
            for idx in np.flatnonzero(missing):
                key = _charge_key(array.res_name[idx], array.atom_name[idx])
                if key in authored:
                    array.charge[idx], cspec[idx] = authored[key], True
                elif key in auth_charges:
                    cspec[idx] = True
        array.set_annotation(_FORMAL_CHARGE_SPECIFIED, cspec)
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

    elem = np.char.upper(array.element.astype(str))
    val = np.array([_CHARGE_VALENCE.get(e, 0) for e in elem])
    chg = array.charge.astype(int)
    if array.bonds is None or not ((val > 0) & (chg != 0)).any():
        return array
    bonds, n = array.bonds.as_array(), len(array)
    fewest, most = (
        np.bincount(bonds[:, 0], t[bonds[:, 2]], n)
        + np.bincount(bonds[:, 1], t[bonds[:, 2]], n)
        for t in _BOND_ORDER_RANGE
    )
    metal, by_metal = np.isin(elem, sorted(METAL_ELEMENTS)), np.zeros(n, dtype=bool)
    by_metal[bonds[metal[bonds[:, 1]], 0]] = True
    by_metal[bonds[metal[bonds[:, 0]], 1]] = True
    room = np.where(elem == "C", val - np.abs(chg), val + chg)
    unstated = (val > 0) & (
        ((np.abs(chg) > 1) & (fewest <= val))
        | ((elem == "O") & (chg == 1) & (most < room))
    )
    for idx in np.flatnonzero(unstated):
        nm = str(array.res_name[idx])
        tmpl = templates.get(nm) or _component_dictionary_template(nm)
        unstated[idx] = (
            tmpl is None
            or chg[idx] not in tmpl.charge[tmpl.atom_name == array.atom_name[idx]]
        )
    bad = (
        (val > 0)
        & (fewest > 0)
        & ~by_metal
        & (((room < val) & (fewest > room)) | unstated)
    )
    named = np.array(
        [
            f"{r}/{a}/{c}"
            for r, a, c in zip(array.res_name.astype(str), array.atom_name, chg)
        ],
        dtype=str,
    )
    bad &= ~np.isin(named, named[~bad & (chg != 0)])
    if bad.any():
        items = ", ".join(
            f"{array.chain_id[i]}:{array.res_id[i]}:{array.res_name[i]}/{array.atom_name[i]} {chg[i]:+d}"
            for i in np.flatnonzero(bad)
        )
        logger.warning(
            "Ignored the charges of %s, which their bonded atoms cannot carry", items
        )
        array.charge[bad] = 0
        spec = array.get_annotation(_FORMAL_CHARGE_SPECIFIED).copy()
        spec[bad] = False
        array.set_annotation(_FORMAL_CHARGE_SPECIFIED, spec)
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
        _charge_key(c, a): int(q)
        for c, a, q in zip(
            atoms["comp_id"].as_array(str),
            atoms["atom_id"].as_array(str),
            atoms["charge"].as_array(str),
        )
        if str(q).strip() not in _MISSING_CIF_VALUE
    }


def _with_component_type_annotation(array, block):
    cols = _cif_columns(block, "chem_comp", "id", "type")
    if cols is None:
        return array
    decl = {
        str(n).strip().upper(): str(k).strip().upper()
        for n, k in zip(*cols)
        if str(k).strip() not in _MISSING_CIF_VALUE
    }
    prev = getattr(array, "chem_comp_type", np.full(array.array_length(), ""))
    array.set_annotation(
        "chem_comp_type",
        np.array(
            [decl.get(str(n).upper(), str(o)) for n, o in zip(array.res_name, prev)]
        ),
    )
    return array


def _with_polymer_entity_flag(atom_array, block):
    cats = atom_array.get_annotation_categories()
    if block is None:
        if "is_polymer" in cats:
            atom_array.set_annotation(
                "tmol_polymer_entity", atom_array.is_polymer.copy()
            )
        return atom_array
    cols = _cif_columns(block, "entity", "id", "type") if "entity_id" in cats else None
    if cols is None:
        return atom_array
    poly = sorted(
        {str(i).strip() for i, t in zip(*cols) if str(t).strip().lower() == "polymer"}
    )
    atom_array.set_annotation(
        "tmol_polymer_entity",
        np.isin(
            np.char.strip(atom_array.get_annotation("entity_id").astype(str)), poly
        ),
    )
    return atom_array


def _with_unresolved_atoms(atom_array, declared: dict):
    """Append declared unresolved heavy atoms at NaN coordinates."""
    bounds = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    starts, conns = bounds[:-1], _connection_atoms_by_residue(atom_array, bounds)
    templates, chem, warned, additions, resolved = dict(declared), {}, set(), {}, {}
    anames, elems = atom_array.atom_name, atom_array.element
    finite = np.isfinite(atom_array.coord).all(axis=-1)
    for ri, (s, e) in enumerate(zip(starts, bounds[1:])):
        rn = str(atom_array.res_name[s]).strip()
        if rn not in templates:
            templates[rn] = _component_dictionary_template(rn)
        tmpl = templates[rn]
        if tmpl is None:
            continue
        linked = frozenset(conns.get(ri, ()))
        key = (
            rn,
            tuple(anames[s:e].tolist()),
            tuple(elems[s:e].tolist()),
            finite[s:e].tobytes(),
            linked,
        )
        if key not in resolved:
            resolved[key] = _unresolved_heavy_atoms(
                rn, atom_array[s:e], tmpl, linked, chem, warned
            )
        if resolved[key]:
            additions[int(s)] = (resolved[key], tmpl)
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
            _heavy_names(template),
            get_leaving_atom_groups(template),
        )
    heavy, leaving = chemistry[res_name]
    obs = _heavy_names(residue)
    if not obs or not obs <= heavy:
        if res_name not in warned:
            warned.add(res_name)
            logger.warning(
                "%s: the chemistry available for it does not account for the "
                "atoms the file resolved, so it is taken as resolved",
                res_name,
            )
        return None
    ends = _completed_connection_atoms(template, linked) or ()
    missing = set(heavy - present)
    for group in (
        *(g for end in ends for g in leaving.get(end, ()) if present.isdisjoint(g)),
        *_get_absent_substitution_leaving_groups(template, residue, set(ends)).values(),
    ):
        missing.difference_update(group)
    return sorted(missing)


def _connection_atoms_by_residue(atom_array, boundaries=None) -> dict:
    if atom_array.bonds is None:
        return {}
    if boundaries is None:
        boundaries = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    n_res = len(boundaries) - 1
    res_idx = np.repeat(
        np.arange(n_res, dtype=np.min_scalar_type(n_res)), np.diff(boundaries)
    )
    bonds = atom_array.bonds.as_array()[:, :2]
    linked: dict[int, set[str]] = {}
    for atom in bonds[res_idx[bonds[:, 0]] != res_idx[bonds[:, 1]]].flat:
        linked.setdefault(int(res_idx[atom]), set()).add(
            str(atom_array.atom_name[atom]).strip()
        )
    return linked


def _inserted(atom_array, starts, additions: dict):
    from atomworks.io.utils.atom_array_plus import concatenate_atom_array_plus

    bounds = [*starts, atom_array.array_length()]
    pieces, added_at, total = [], {}, 0
    remap = np.empty(atom_array.array_length(), dtype=np.uint32)
    for begin, end in zip(bounds, bounds[1:]):
        pieces.append(atom_array[begin:end])
        remap[begin:end] = np.arange(total, total + end - begin, dtype=np.uint32)
        total += end - begin
        if (entry := additions.get(int(begin))) is None:
            continue
        missing, tmpl = entry
        pos = {str(n): i for i, n in enumerate(tmpl.atom_name)}
        inds, n_m = [pos[n] for n in missing], len(missing)
        del pos
        extra = struc.AtomArray(n_m)
        extra.coord = np.full((n_m, 3), np.nan, dtype=np.float32)
        for field in atom_array.get_annotation_categories():
            src = atom_array.get_annotation(field)
            if field == "atom_name":
                val = np.array(missing, dtype=str)
            elif field in ("element", "charge", _FORMAL_CHARGE_SPECIFIED):
                val = getattr(tmpl, field, np.zeros(len(tmpl), dtype=src.dtype))[
                    inds
                ].astype(src.dtype)
            elif field == _SOURCE_FORMAL_CHARGE:
                val = np.full(n_m, "?", dtype=src.dtype)
            else:
                val = np.array([src[begin]] * n_m, dtype=src.dtype)
            extra.set_annotation(field, val)
        pieces.append(extra)
        del inds, extra
        src = val = None
        for name in missing:
            added_at[(int(begin), name)] = total
            total += 1
    combined = concatenate_atom_array_plus(pieces)
    del pieces
    tables = []
    if atom_array.bonds is not None:
        orig = atom_array.bonds.as_array()
        orig[:, :2] = remap[orig[:, :2]]
        tables.append(orig)
    ends, added_bonds = dict(zip(bounds[:-1], bounds[1:])), []
    for begin, (missing, tmpl) in additions.items():
        mset = set(missing)
        pos = {
            str(atom_array.atom_name[i]): remap[i] for i in range(begin, ends[begin])
        }
        for n in mset:
            pos[n] = added_at[(begin, n)]
        for i, j, order in tmpl.bonds.as_array():
            a, b = str(tmpl.atom_name[i]), str(tmpl.atom_name[j])
            if (a in mset or b in mset) and a in pos and b in pos:
                added_bonds.append((pos[a], pos[b], int(order)))
        del pos
    tables.append(np.asarray(added_bonds, dtype=np.uint32).reshape(-1, 3))
    combined.bonds = struc.BondList(combined.array_length(), np.concatenate(tables))
    return combined
