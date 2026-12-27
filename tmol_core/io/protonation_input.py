"""Protonation of structure inputs: AtomWorks decides it, tmol builds the hydrogens."""

from collections import Counter, OrderedDict
from threading import RLock
from typing import Collection, Mapping

import biotite.structure as struc
import numpy
from atomworks.constants import ELEMENT_NAME_TO_ATOMIC_NUMBER, METAL_ELEMENTS
from atomworks.experimental.protonation import assign_hydrogens, place_hydrogens
from atomworks.experimental.protonation.geometry import names_from_parent
from atomworks.io.utils.atom_array_plus import concatenate_any
from atomworks.io.utils.ccd import (
    add_annotations_from_ccd,
    atom_array_from_ccd_code,
    custom_ccd_residues,
    get_custom_ccd_entries,
)
from rdkit import Chem
from scipy.spatial import cKDTree

from tmol_core.chemical import (
    DEPROTONATED_VAR_IND,
    HIS_UNRESOLVED_VAR_IND,
    NEUTRAL_TERMINUS_VAR_BASE,
    _l_base_name,
    _special_case_variant_index,
)
from tmol_core.io.atom_array import (
    EXPLICIT_TERMINI,
    FORMAL_CHARGE_SPECIFIED as _FORMAL_CHARGE_SPECIFIED,
    PROTONATION_VARIANT,
)
from tmol_core.weak_identity_cache import WeakIdentityLRU

_HYDROGEN = ("H", "D")
_HYDROGEN_SET = frozenset(_HYDROGEN)
_WATER = ("HOH", "DOD", "WAT")
_WATER_SET = frozenset(_WATER)
_CARRIES_HYDROGEN_VARIANTS = tuple(
    {v for e in ("C", "N", "O", "S", "P", "B", "SE") for v in (e, e.lower(), e.title())}
)
_METAL_ELEMENTS_UPPER = frozenset(e.upper() for e in METAL_ELEMENTS)
_OTHER_ELEMENTS_UPPER = _HYDROGEN_SET | _METAL_ELEMENTS_UPPER


def _is_hydrogen_elem(elements: numpy.ndarray) -> numpy.ndarray:
    return (elements == "H") | (elements == "D") | (elements == "h") | (elements == "d")


def _residue_of_from_starts(starts: numpy.ndarray) -> numpy.ndarray:
    return numpy.repeat(
        numpy.arange(len(starts) - 1, dtype=numpy.intp), numpy.diff(starts)
    )


# (heavy atoms whose hydrogen counts tell a class's forms apart,
#    {their counts: res_type_variant}, {other heavy atoms: the count all forms give},
#    the amine a neutral amino terminus leaves two hydrogens on, or None)
Forms = tuple[tuple[str, ...], dict[tuple[int, ...], int], dict[str, int], str | None]
_FORMS = WeakIdentityLRU()
# AtomWorks' (hydrogen count, charge) of each heavy atom, by residue context
_STATES: OrderedDict[str, dict[str, tuple[int, int]]] = OrderedDict()
_STATE_LOCK = RLock()
_STATE_CAPACITY = 8192


def _hydrogen_names_by_parent(
    parents: list[tuple[str, str, int]], taken: set[str]
) -> list[list[str]]:
    out = []
    for name, element, count in parents:
        out.append(names_from_parent(name, element.upper(), count, taken))
        taken.update(out[-1])
    return out


def _database_forms(chemdb) -> dict[str, Forms]:
    from tmol_core.io.input_termini import _snapshot_matches

    forms, res_snap, at_snap = _FORMS.get_or_create(
        chemdb, (), lambda: _database_forms_impl(chemdb)
    )
    if not _snapshot_matches(chemdb.residues, chemdb.atom_types, res_snap, at_snap):
        return _database_forms_impl(chemdb)[0]
    return forms


def _database_forms_impl(chemdb) -> tuple[dict[str, Forms], tuple, tuple]:
    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.io.input_termini import _parent_prefix, _snapshot_matches

    res_snap, at_snap = tuple(chemdb.residues), tuple(chemdb.atom_types)
    known = set(
        CanonicalOrdering.from_chemdb(
            default_patched_chemical_database()
        ).restype_io_equiv_classes
    )
    parent, prefix_len = _parent_prefix(chemdb)
    if parent is not None and all(
        res.io_equiv_class not in known for res in res_snap[prefix_len:]
    ):
        parent_forms, p_res_snap, p_at_snap = _FORMS.get_or_create(
            parent, (), lambda: _database_forms_impl(parent)
        )
        if _snapshot_matches(
            res_snap[:prefix_len], at_snap[: len(p_at_snap)], p_res_snap, p_at_snap
        ) and _snapshot_matches(
            parent.residues, parent.atom_types, p_res_snap, p_at_snap
        ):
            return parent_forms, res_snap, at_snap
    element = {t.name: t.element.upper() for t in at_snap}
    counts, linked, amine = {}, {}, {}
    for res in res_snap:
        variant = _special_case_variant_index(res)
        if (
            res.io_equiv_class not in known
            or variant == HIS_UNRESOLVED_VAR_IND
            or variant > DEPROTONATED_VAR_IND
            or _l_base_name(res) == "CYD"
        ):
            continue
        on = {a.name: 0 for a in res.atoms if element[a.atom_type] not in _HYDROGEN}
        for a, b, *_ in res.bonds:
            for heavy, h in ((a, b), (b, a)):
                if heavy in on and h not in on:
                    on[heavy] += 1
        counts.setdefault(res.io_equiv_class, {}).setdefault(variant, on)
        linked.setdefault(res.io_equiv_class, set()).update(
            c.atom for c in res.connections
        )
        down = {c.name: c.atom for c in res.connections}.get("down")
        if variant == 0 and res.properties.polymer.backbone_type == "alpha_aa":
            amine.setdefault(res.io_equiv_class, down if on.get(down) == 1 else None)
    out = {}
    for name, by_variant in counts.items():
        atoms = tuple(
            sorted(
                a
                for a in set().union(*by_variant.values())
                if len({on.get(a) for on in by_variant.values()}) > 1
            )
        )
        table = {}
        for variant, on in sorted(by_variant.items()):
            table.setdefault(tuple(on.get(a, -1) for a in atoms), variant)
        fixed = {
            a: n
            for a, n in next(iter(by_variant.values())).items()
            if a not in atoms and a not in linked[name]
        }
        out[name] = (atoms, table, fixed, amine.get(name))
    return out, res_snap, at_snap


def _residues_lacking_hydrogens(
    structure: struc.AtomArray | struc.AtomArrayStack,
    residue_names: Collection[str] | None = None,
    forms: Mapping[str, Forms] | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    template = (
        structure[0] if isinstance(structure, struc.AtomArrayStack) else structure
    )
    starts = struc.get_residue_starts(template, add_exclusive_stop=True)
    if len(template) == 0:
        return starts, numpy.zeros(0, dtype=bool)
    elems = template.element
    is_h_elem = _is_hydrogen_elem(elems)
    first = starts[:-1]
    has_carrier = numpy.logical_or.reduceat(
        numpy.isin(elems, _CARRIES_HYDROGEN_VARIANTS), first
    )
    any_h = bool(is_h_elem.any())
    if any_h:
        resolved = numpy.isfinite(template.coord).all(axis=-1)
        is_h_resolved = is_h_elem & resolved
        has_h = numpy.logical_or.reduceat(is_h_resolved, first)
    else:
        has_h = numpy.zeros(len(first), dtype=bool)
    names_list = template.res_name[first].tolist()
    not_water = numpy.fromiter(
        (n not in _WATER_SET for n in names_list), dtype=bool, count=len(names_list)
    )
    lacking = ~has_h & has_carrier & not_water
    if forms and any_h:
        check_res = [
            r
            for r, (hh, nm) in enumerate(zip(has_h.tolist(), names_list))
            if hh and nm in forms
        ]
        if check_res:
            count_list = _hydrogens_by_parent(template, is_h=is_h_resolved).tolist()
            resolved_list = resolved.tolist()
            atom_names_list = template.atom_name.tolist()
            starts_list = starts.tolist()
            for r in check_res:
                fixed = forms[names_list[r]][2]
                if not fixed:
                    continue
                for i in range(starts_list[r], starts_list[r + 1]):
                    exp = fixed.get(atom_names_list[i], -1)
                    if exp >= 0 and resolved_list[i] and count_list[i] != exp:
                        lacking[r] = True
                        break
    if residue_names is not None:
        allowed = (
            residue_names
            if isinstance(residue_names, (set, frozenset))
            else set(residue_names)
        )
        lacking &= numpy.fromiter(
            (n in allowed for n in names_list), dtype=bool, count=len(names_list)
        )
    return starts, lacking


def _hydrogens_by_parent(
    template: struc.AtomArray, *, is_h: numpy.ndarray | None = None
) -> numpy.ndarray:
    if is_h is None:
        is_h_elem = _is_hydrogen_elem(template.element)
        if not is_h_elem.any():
            return numpy.zeros(len(template), dtype=numpy.int64)
        is_h = is_h_elem & numpy.isfinite(template.coord).all(-1)
    elif not is_h.any():
        return numpy.zeros(len(template), dtype=numpy.int64)
    bonds = template.bonds
    if bonds is None:
        bonds = struc.connect_via_residue_names(template)
    bond_arr = bonds.as_array()
    if len(bond_arr) == 0:
        return numpy.zeros(len(template), dtype=numpy.int64)
    a, b = bond_arr[:, :2].T.astype(numpy.int64)
    parent = numpy.r_[a[is_h[b] & ~is_h[a]], b[is_h[a] & ~is_h[b]]]
    return numpy.bincount(parent, minlength=len(template))


def _stated_terminal_variants(template, starts, lacking, forms):
    variant = numpy.full(len(template), -1, dtype=numpy.int8)
    if EXPLICIT_TERMINI in template.get_annotation_categories():
        stated = template.get_annotation(EXPLICIT_TERMINI)[starts[:-1]]
        candidates = numpy.flatnonzero(~lacking & ((stated & 1) != 0))
        if len(candidates):
            count = _hydrogens_by_parent(template)
            for r in candidates:
                begin, end = starts[r : r + 2]
                name = template.res_name[begin]
                if name in (forms or {}):
                    state = {
                        str(template.atom_name[i]): (int(count[i]), 0)
                        for i in range(begin, end)
                    }
                    chosen = _variant(forms[name], state, terminal=True)
                    if chosen >= NEUTRAL_TERMINUS_VAR_BASE:
                        variant[begin:end] = chosen
    return variant


def _map_stack_chemistry(structure, transform, mismatch_message):
    models = list(structure)
    registry = getattr(structure, "_custom_ccd_registry", None)
    if registry is not None:
        for model in models:
            model._custom_ccd_registry = registry
    marked = [transform(model) for model in models]
    if all(result is model for result, model in zip(marked, models)):
        return structure
    if any(
        not model.equal_annotations(marked[0]) or model.bonds != marked[0].bonds
        for model in marked[1:]
    ):
        raise ValueError(mismatch_message)
    result = struc.stack(marked)
    if registry is not None:
        result._custom_ccd_registry = registry
    return result


def _declared_radical(residue):
    numbers = [ELEMENT_NAME_TO_ATOMIC_NUMBER.get(e.upper()) for e in residue.element]
    if not all(numbers):
        return False
    charge = getattr(residue, "charge", numpy.zeros(len(residue)))
    if (sum(numbers) - charge.sum()) % 2 == 0:
        return False
    try:
        ref = atom_array_from_ccd_code(residue.res_name[0], ccd_mirror_path=None)
    except (KeyError, ValueError):
        return False
    if len(ref) != len(residue) or numpy.isin(ref.element, _HYDROGEN).any():
        return False
    order = numpy.argsort(residue.atom_name)
    ref = ref[numpy.argsort(ref.atom_name)]
    return (
        numpy.array_equal(residue.atom_name[order], ref.atom_name)
        and numpy.array_equal(residue.element[order], ref.element)
        and numpy.array_equal(charge[order], ref.charge)
        and residue[order].bonds == ref.bonds
    )


def _varying_and_amine_masks(structure, res_name, lacking, forms):
    n_atoms = len(structure)
    varying = numpy.zeros(n_atoms, dtype=bool)
    amine = numpy.zeros(n_atoms, dtype=bool)
    lacking_forms = set(res_name[lacking].tolist()) & set(forms)
    if lacking_forms:
        anames, rnames = structure.atom_name, structure.res_name
        by_amine: dict[str, list[str]] = {}
        for name in lacking_forms:
            v_atoms, _, _, am = forms[name]
            if v_atoms:
                varying |= (rnames == name) & numpy.isin(anames, v_atoms)
            if am is not None:
                by_amine.setdefault(am, []).append(name)
        for am, group in by_amine.items():
            amine |= (anames == am) & numpy.isin(rnames, group)
    return varying, amine


def _resolve_protonation_states(
    structure,
    starts,
    residue_of,
    bonds,
    extra,
    is_h,
    res_name,
    placing,
    asked,
    keys,
    ph,
    declared,
    cacheable,
):
    with _STATE_LOCK:
        states = {key: _STATES[key] for key in keys if cacheable and key in _STATES}
        for key in states:
            _STATES.move_to_end(key)
    new = {
        key: r for r, key in zip(reversed(asked), reversed(keys)) if key not in states
    }
    call = placing.copy()
    call[list(new.values())] = True
    placed = None
    if call.any():
        n_atoms = len(structure)
        pairs = residue_of[numpy.r_[bonds[:, :2], extra[:, :2]]]
        selected = call.copy()
        for a, b in (pairs.T, pairs.T[::-1]):
            selected[b[call[a]]] = True
        selected &= ~numpy.isin(res_name, _WATER)
        placed = _placed_hydrogens(
            structure, selected[residue_of] & ~is_h, ph, extra, declared
        )
        parent, _, charge, _, free = placed
        count = numpy.bincount(parent, minlength=n_atoms)
        count[free] = -1
        count[~numpy.isfinite(structure.coord).all(axis=-1)] = -1
        state_charge = numpy.zeros(n_atoms, dtype=numpy.int64)
        state_charge[charge[0]] = charge[1]
        for key, r in new.items():
            states[key] = {
                str(structure.atom_name[i]): (int(count[i]), int(state_charge[i]))
                for i in range(starts[r], starts[r + 1])
            }
        if cacheable:
            with _STATE_LOCK:
                for key in new:
                    _STATES[key] = states[key]
                    _STATES.move_to_end(key)
                while len(_STATES) > _STATE_CAPACITY:
                    _STATES.popitem(last=False)
    return states, placed


def _with_atomworks_hydrogens(
    structure: struc.AtomArray | struc.AtomArrayStack,
    *,
    ph: float = 7.4,
    residue_names: Collection[str] | None = None,
    coordination: numpy.ndarray | None = None,
    backbone: Mapping[str, tuple[str | None, str | None]] | None = None,
    forms: Mapping[str, Forms] | None = None,
    hydrogens: numpy.ndarray | None = None,
    _lacking_info: tuple[numpy.ndarray, numpy.ndarray] | None = None,
) -> struc.AtomArray | struc.AtomArrayStack:
    if isinstance(structure, struc.AtomArrayStack):
        return _map_stack_chemistry(
            structure,
            lambda model: _with_atomworks_hydrogens(
                model,
                ph=ph,
                residue_names=residue_names,
                coordination=coordination,
                backbone=backbone,
                forms=forms,
                hydrogens=hydrogens,
            ),
            "AtomWorks protonates the models of this stack differently",
        )

    starts, lacking = (
        _residues_lacking_hydrogens(structure, residue_names, forms)
        if _lacking_info is None
        else _lacking_info
    )
    variant = _stated_terminal_variants(structure, starts, lacking, forms)
    if not lacking.any():
        if (variant >= 0).any():
            structure = structure.copy()
            structure.set_annotation(PROTONATION_VARIANT, variant)
        return structure
    bonds_given = structure.bonds is not None
    if not bonds_given:
        structure = structure.copy()
        structure.bonds = struc.connect_via_residue_names(structure)
    n_atoms = len(structure)
    residue_of = _residue_of_from_starts(starts)
    res_name = structure.res_name[starts[:-1]]
    is_h = _is_hydrogen_elem(structure.element)
    bonds = structure.bonds.as_array().astype(numpy.int64)
    single = int(struc.BondType.SINGLE)
    coordination = numpy.zeros((0, 2)) if coordination is None else coordination
    disulfides = _disulfides(structure)
    extra = numpy.concatenate(
        [
            numpy.c_[
                coordination,
                numpy.full(len(coordination), int(struc.BondType.COORDINATION)),
            ],
            _polymer_gap_links(
                structure, starts, backbone or {}, residue_of=residue_of
            ),
            numpy.c_[disulfides, numpy.full(len(disulfides), single)],
        ]
    ).astype(numpy.int64)

    if is_h.any():
        declared = numpy.where(lacking[residue_of], _hydrogens_by_parent(structure), 0)
        declared[declared == 0] = -1
    else:
        declared = numpy.full(n_atoms, -1, dtype=numpy.int64)
    if hydrogens is not None:
        declared = numpy.where(hydrogens >= 0, hydrogens, declared)
    every = numpy.r_[bonds, extra]
    forms = forms or {}
    placing = lacking & ~numpy.isin(res_name, list(forms))
    varying, amine = _varying_and_amine_masks(structure, res_name, lacking, forms)
    bonded = _bonded_out(structure, residue_of, every)
    replaced = numpy.logical_or.reduceat(varying & bonded, starts[:-1])
    terminal = numpy.logical_or.reduceat(amine & ~bonded, starts[:-1])
    asked = [
        r
        for r in numpy.flatnonzero(lacking & ~placing & ~replaced)
        if forms[res_name[r]][0] or terminal[r]
    ]
    keys = _contexts(structure, starts, residue_of, every, asked, ph, declared)
    registry = (
        getattr(structure, "_custom_ccd_registry", None) or get_custom_ccd_entries()
    )
    isolated = placing & ~numpy.logical_or.reduceat(bonded, starts[:-1])
    for r in numpy.flatnonzero(isolated & (numpy.diff(starts) > 1)):
        if res_name[r].upper() not in registry and _declared_radical(
            structure[starts[r] : starts[r + 1]]
        ):
            placing[r] = False

    states, placed = _resolve_protonation_states(
        structure,
        starts,
        residue_of,
        bonds,
        extra,
        is_h,
        res_name,
        placing,
        asked,
        keys,
        ph,
        declared,
        not registry,
    )

    for r, key in zip(asked, keys):
        variant[starts[r] : starts[r + 1]] = _variant(
            forms[res_name[r]], states[key], terminal[r]
        )
    if not placing.any():
        marked = structure.copy()
        marked.set_annotation(PROTONATION_VARIANT, variant)
        if not bonds_given:
            marked.bonds = None
        return marked

    parent, names, charge, placed_coords, _ = placed
    keep_h = placing[residue_of[parent]]
    parent, names = parent[keep_h], names[keep_h]
    names = _names_by_parent(structure, parent, names, residue_of)
    coords = placed_coords[keep_h]

    categories = structure.get_annotation_categories()
    charges = (
        structure.charge.copy()
        if "charge" in categories
        else numpy.zeros(n_atoms, dtype=numpy.int8)
    )
    updated = placing[residue_of[charge[0]]]
    charges[charge[0][updated]] = charge[1][updated]

    registry = getattr(structure, "_custom_ccd_registry", None)
    kept = ~(is_h & placing[residue_of])
    base = structure.copy()
    base.set_annotation("charge", charges.astype(numpy.int8))
    base.set_annotation(PROTONATION_VARIANT, variant)
    if "charge" not in categories and _FORMAL_CHARGE_SPECIFIED not in categories:
        base.set_annotation(_FORMAL_CHARGE_SPECIFIED, placing[residue_of])
    base.bonds = None
    hydrogens = base[parent]
    hydrogens.coord = coords
    hydrogens.bonds = struc.BondList(len(parent))
    base.bonds = struc.BondList(n_atoms)
    hydrogens.atom_name = names
    hydrogens.element[:] = "H"
    hydrogens.charge[:] = 0
    merged = concatenate_any([base, hydrogens])
    total = n_atoms + len(parent)
    h_bonds = numpy.c_[
        parent, n_atoms + numpy.arange(len(parent)), [single] * len(parent)
    ]
    merged.bonds = struc.BondList(total, numpy.r_[bonds, h_bonds].astype(numpy.uint32))
    residue_key = numpy.r_[residue_of, residue_of[parent]]
    is_new = numpy.r_[numpy.zeros(n_atoms), numpy.ones(len(parent))]
    keep = numpy.r_[kept, numpy.ones(len(parent), dtype=bool)]
    order = numpy.lexsort((numpy.arange(total), is_new, residue_key))
    merged = merged[order[keep[order]]]
    if registry is not None:
        merged._custom_ccd_registry = registry
    if not bonds_given:
        merged.bonds = None
    return merged


def _disulfides(template) -> numpy.ndarray:
    sg = numpy.flatnonzero(
        ((template.res_name == "CYS") | (template.res_name == "DCY"))
        & (template.atom_name == "SG")
        & numpy.isfinite(template.coord).all(axis=-1)
    )
    if len(sg) < 2:
        return numpy.zeros((0, 2), dtype=numpy.int64)
    is_sg = numpy.zeros(len(template), dtype=bool)
    is_sg[sg] = True
    bonds = template.bonds.as_array()[:, :2]
    bonds = bonds[is_sg[bonds[:, 0]] | is_sg[bonds[:, 1]]]
    paired = numpy.zeros(len(sg), dtype=bool)
    if len(bonds):
        elems = template.element
        to_s = (elems[bonds[:, ::-1]] == "S") | (elems[bonds[:, ::-1]] == "s")
        paired = numpy.isin(sg, bonds[to_s])
    coord = template.coord[sg]
    close = cKDTree(coord).query_pairs(2.5, output_type="ndarray")
    if not len(close):
        return numpy.zeros((0, 2), dtype=numpy.int64)
    d = numpy.linalg.norm(coord[close[:, 0]] - coord[close[:, 1]], axis=-1)
    pairs = []
    for i, j in close[numpy.lexsort((d, close[:, 0]))]:
        if not paired[i] and not paired[j]:
            paired[[i, j]] = True
            pairs.append((sg[i], sg[j]))
    return numpy.array(pairs, dtype=numpy.int64).reshape(-1, 2)


def _contexts(template, starts, residue_of, bonds, residues, ph, declared) -> list[str]:
    mine = numpy.zeros(len(starts) - 1, dtype=bool)
    mine[residues] = True
    name = template.atom_name.tolist()
    element = template.element.tolist()
    charge = (
        template.charge.tolist()
        if "charge" in template.get_annotation_categories()
        else [0] * len(name)
    )
    tokens = {}
    resolved = numpy.isfinite(template.coord).all(-1)
    for i in numpy.flatnonzero(mine[residue_of] & resolved).tolist():
        tokens.setdefault(residue_of[i], []).append(
            f"{name[i]}{charge[i]}h{declared[i]}"
        )
    across = bonds[residue_of[bonds[:, 0]] != residue_of[bonds[:, 1]]]
    for i, j, k in numpy.r_[across, across[:, [1, 0, 2]]].tolist():
        if mine[residue_of[i]]:
            token = f"{name[i]}>{element[j]}{charge[j]}:{k}"
            if element[j].upper() in _METAL_ELEMENTS_UPPER:
                length = numpy.linalg.norm(template.coord[i] - template.coord[j])
                token += f"@{float(length)!r}"
            tokens.setdefault(residue_of[i], []).append(token)
    return [
        f"{ph}|{template.res_name[starts[r]]}|{'|'.join(sorted(tokens.get(r, ())))}"
        for r in residues
    ]


def _variant(
    forms: Forms, state: Mapping[str, tuple[int, int]], terminal: bool = False
) -> int:
    got = tuple(state.get(a, (-1, 0))[0] for a in forms[0])
    variant = -1 if any(n < 0 for n in got) else forms[1].get(got, -1)
    if variant >= 0 and terminal and state.get(forms[3], (0, 0))[0] == 2:
        variant += NEUTRAL_TERMINUS_VAR_BASE
    return variant


def _bonded_out(template, residue_of, bonds) -> numpy.ndarray:
    out = numpy.zeros(len(template), dtype=bool)
    if not len(bonds):
        return out
    covalent = bonds[bonds[:, 2] != int(struc.BondType.COORDINATION)]
    if not len(covalent):
        return out
    a, b = covalent[:, 0], covalent[:, 1]
    across_res = residue_of[a] != residue_of[b]
    if not across_res.any():
        return out
    a, b = a[across_res], b[across_res]
    elems = template.element
    ea, eb = elems[a].tolist(), elems[b].tolist()
    other = _OTHER_ELEMENTS_UPPER
    keep = numpy.fromiter(
        (x.upper() not in other and y.upper() not in other for x, y in zip(ea, eb)),
        dtype=bool,
        count=len(ea),
    )
    if keep.any():
        out[a[keep]] = True
        out[b[keep]] = True
    return out


def _names_by_parent(template, parent, names, residue_of):
    names = names.astype(object)
    heavy = ~numpy.isin(numpy.char.upper(template.element.astype(str)), _HYDROGEN)
    for residue in numpy.unique(residue_of[parent]):
        mine = numpy.flatnonzero(residue_of[parent] == residue)
        taken = set(template.atom_name[heavy & (residue_of == residue)].tolist())
        counts = Counter(parent[mine].tolist())
        given = _hydrogen_names_by_parent(
            [
                (str(template.atom_name[p]), str(template.element[p]), n)
                for p, n in counts.items()
            ],
            taken,
        )
        for p, new in zip(counts, given):
            names[mine[parent[mine] == p]] = new
    return names.astype(str)


_CONVENTIONAL_BACKBONES = (("CA", "C", "N"), ("C4'", "O3'", "P"))


def _polymer_gap_links(
    template: struc.AtomArray,
    starts: numpy.ndarray,
    backbone: Mapping[str, tuple[str | None, str | None]],
    residue_of: numpy.ndarray | None = None,
):
    n_res = len(starts) - 1
    if n_res < 2:
        return numpy.zeros((0, 3), dtype=numpy.int64)
    if residue_of is None:
        residue_of = _residue_of_from_starts(starts)
    names = template.atom_name
    res_name = template.res_name[starts[:-1]]
    same_chain = numpy.ones(n_res - 1, dtype=bool)
    categories = template.get_annotation_categories()
    for key in ("chain_id", "entity_id", "sym_id"):
        if key in categories:
            values = template.get_annotation(key)[starts[:-1]]
            same_chain &= values[1:] == values[:-1]
    bonds = template.bonds.as_array()[:, :2].astype(numpy.int64)
    linked = numpy.zeros(len(template), dtype=bool)
    across = residue_of[bonds[:, 0]] != residue_of[bonds[:, 1]]
    linked[bonds[across].ravel()] = True

    upper = numpy.full(n_res, "", dtype=object)
    lower = numpy.full(n_res, "", dtype=object)
    for marker, up, down in _CONVENTIONAL_BACKBONES[::-1]:
        has = numpy.zeros(n_res, dtype=bool)
        has[residue_of[names == marker]] = True
        upper[has], lower[has] = up, down
    for name in set(res_name.tolist()) & set(backbone):
        up, down = backbone[name]
        mask = res_name == name
        upper[mask], lower[mask] = up or "", down or ""

    def atom_by_residue(wanted):
        out = numpy.full(n_res, -1, dtype=numpy.int64)
        uniq = {w for w in wanted.tolist() if w}
        if not uniq:
            return out
        if len(uniq) == 1:
            target = next(iter(uniq))
            found = numpy.flatnonzero(
                (names == target) & (wanted == target)[residue_of]
            )
        else:
            found = numpy.flatnonzero(names == wanted.astype(str)[residue_of])
        out[residue_of[found[::-1]]] = found[::-1]
        return out

    u, d = atom_by_residue(upper)[:-1], atom_by_residue(lower)[1:]
    gap = same_chain & (u >= 0) & (d >= 0) & ~linked[u] & ~linked[d]
    if EXPLICIT_TERMINI in categories:
        stated = template.get_annotation(EXPLICIT_TERMINI)[starts[:-1]]
        gap &= ((stated[:-1] & 2) == 0) & ((stated[1:] & 1) == 0)
    if "is_polymer" in categories:
        polymer = template.is_polymer[starts[:-1]].astype(bool)
        gap &= polymer[:-1] & polymer[1:]
    return numpy.column_stack(
        [u[gap], d[gap], numpy.full(int(gap.sum()), int(struc.BondType.SINGLE))]
    ).astype(numpy.int64)


def _with_chelates_covalent(
    sub: struc.AtomArray,
) -> tuple[struc.AtomArray, numpy.ndarray]:
    from tmol_core.io.atom_array import METAL_ORIGIN

    none = numpy.zeros((0, 2), dtype=numpy.int64)
    if METAL_ORIGIN not in sub.get_annotation_categories():
        return sub, none
    origin = sub.get_annotation(METAL_ORIGIN).astype(str)
    if not numpy.char.str_len(origin).any():
        return sub, none
    residue = numpy.char.add(
        numpy.char.add(
            numpy.char.add(sub.res_id.astype(str), "\t"), sub.ins_code.astype(str)
        ),
        numpy.char.add("\t", sub.res_name.astype(str)),
    )
    home = numpy.array(["\t".join(o.split("\t")[:3]) for o in origin])
    bonds = sub.bonds.as_array()
    a, b = bonds[:, 0].astype(int), bonds[:, 1].astype(int)
    chelate = (sub.chain_id[a] == sub.chain_id[b]) & (
        ((numpy.char.str_len(origin[a]) > 0) & (home[a] == residue[b]))
        | ((numpy.char.str_len(origin[b]) > 0) & (home[b] == residue[a]))
    )
    if not chelate.any():
        return sub, none
    bonds[chelate, 2] = struc.BondType.SINGLE
    sub = sub.copy()
    sub.bonds = struc.BondList(len(sub), bonds)
    return sub, bonds[chelate, :2].astype(numpy.int64)


_BOND_ORDER = {
    struc.BondType.SINGLE: 1,
    struc.BondType.DOUBLE: 2,
    struc.BondType.TRIPLE: 3,
    struc.BondType.AROMATIC_SINGLE: 1,
    struc.BondType.AROMATIC_DOUBLE: 2,
    struc.BondType.AROMATIC_TRIPLE: 3,
}


def _charges_without_chelates(
    state: struc.AtomArray, hydrogens: numpy.ndarray, chelates: numpy.ndarray
):
    charge = state.charge.copy()
    if not len(chelates):
        return charge
    table = Chem.GetPeriodicTable()
    bonds = state.bonds.as_array()
    chelate = numpy.isin(
        numpy.minimum(bonds[:, 0], bonds[:, 1]) * len(state)
        + numpy.maximum(bonds[:, 0], bonds[:, 1]),
        chelates.min(axis=1) * len(state) + chelates.max(axis=1),
    )
    for donor in numpy.unique(chelates):
        rows = bonds[((bonds[:, 0] == donor) | (bonds[:, 1] == donor)) & ~chelate]
        if not (len(rows) or hydrogens[donor]) or not all(
            int(t) in _BOND_ORDER for t in rows[:, 2]
        ):
            continue
        element = str(state.element[donor]).capitalize()
        try:
            valence = table.GetDefaultValence(element)
        except RuntimeError:
            continue
        if valence <= 0 or element in ("C", "H"):
            continue
        short = (
            valence - hydrogens[donor] - sum(_BOND_ORDER[int(t)] for t in rows[:, 2])
        )
        if short > 0 and charge[donor] == 0:
            charge[donor] = -short
    return charge


def _phosphorane_hydrogen_positions(state: struc.AtomArray):
    parents, coords = [], []
    for parent in numpy.flatnonzero(
        (state.element == "P") & (state.nhyd == 1) & ~state.skip_hydrogen_placement
    ):
        neighbors, bond_types = state.bonds.get_bonds(int(parent))
        if len(neighbors) != 4 or not numpy.all(bond_types == struc.BondType.SINGLE):
            continue
        if numpy.isin(state.element[neighbors], (*_HYDROGEN, *METAL_ELEMENTS)).any():
            continue
        vectors = state.coord[neighbors].astype(numpy.float64) - state.coord[parent]
        lengths = numpy.linalg.norm(vectors, axis=1)
        if not numpy.isfinite(vectors).all() or numpy.any(lengths < 1e-8):
            raise ValueError(
                f"Phosphorus {parent} needs four distinct observed bond directions"
            )
        direction = -(vectors / lengths[:, None]).sum(axis=0)
        length = numpy.linalg.norm(direction)
        if length < 1e-8:
            raise ValueError(
                f"Phosphorus {parent} has ambiguous trigonal-bipyramidal H direction"
            )
        parents.append(parent)
        coords.append(state.coord[parent] + 1.42 * (direction / length))
    return numpy.asarray(parents, dtype=numpy.int64), numpy.asarray(coords).reshape(
        -1, 3
    )


def _placed_hydrogens(
    model: struc.AtomArray,
    heavy_mask: numpy.ndarray,
    ph: float,
    extra_bonds: numpy.ndarray,
    declared: numpy.ndarray | None = None,
):
    source, sub, chelates, registry = _protonation_input(model, heavy_mask, extra_bonds)
    with custom_ccd_residues(registry):
        atom_array = assign_hydrogens(
            sub, ph=ph, hydrogens=None if declared is None else declared[source]
        )
        phosphorus, p_h_coords = _phosphorane_hydrogen_positions(atom_array)
        placement_state = atom_array
        if len(phosphorus):
            placement_state = atom_array.copy()
            placement_state.skip_hydrogen_placement[phosphorus] = True
        protonated = place_hydrogens(placement_state)
    bonds = protonated.bonds.as_array()[:, :2]
    is_new = protonated.atom_id[bonds] >= len(atom_array)
    hydrogen = bonds[is_new]
    parent = protonated.atom_id[bonds[is_new[:, ::-1]]]
    order = numpy.lexsort((protonated.atom_id[hydrogen], parent))
    hydrogen, parent = hydrogen[order], parent[order]
    names = protonated.atom_name[hydrogen].astype(str)
    coords = protonated.coord[hydrogen]
    parent = numpy.concatenate([parent, phosphorus])
    if len(phosphorus):
        p_names = _hydrogen_names_by_parent(
            [(str(atom_array.atom_name[p]), "P", 1) for p in phosphorus],
            set(atom_array.atom_name.tolist()),
        )
        names = numpy.concatenate([names, numpy.asarray(p_names).ravel()])
        coords = numpy.concatenate([coords, p_h_coords])
    order = numpy.argsort(parent, kind="stable")
    parent, names, coords = parent[order], names[order], coords[order]
    hydrogens = numpy.bincount(parent, minlength=len(atom_array))
    return (
        source[parent],
        names,
        (source, _charges_without_chelates(atom_array, hydrogens, chelates)),
        coords,
        source[atom_array.tautomer_free.astype(bool)],
    )


def _protonation_input(model, heavy_mask, extra_bonds):
    from tmol_core.io.atom_array import (
        with_metal_coordination_typed as _with_metal_coordination_typed,
    )

    source = numpy.flatnonzero(heavy_mask)
    sub = model[source]
    position = numpy.full(len(model), -1)
    position[source] = numpy.arange(len(source))
    for a, b, bond_type in extra_bonds:
        if position[a] >= 0 and position[b] >= 0:
            sub.bonds.add_bond(position[a], position[b], struc.BondType(bond_type))
    sub, chelates = _with_chelates_covalent(_with_metal_coordination_typed(sub))
    categories = sub.get_annotation_categories()
    if "charge" not in categories:
        sub.set_annotation("charge", numpy.zeros(len(sub), dtype=numpy.int8))
    if "pn_unit_iid" not in categories:
        sub.set_annotation("pn_unit_iid", sub.chain_id.astype(str))
    if "pn_unit_id" not in categories:
        sub.set_annotation("pn_unit_id", sub.pn_unit_iid.copy())
    registry = getattr(model, "_custom_ccd_registry", None) or {}
    with custom_ccd_residues(registry):
        sub = add_annotations_from_ccd(
            sub,
            annotations=["nhyd"],
            overwrite=True,
            hydrogen_policy="remove",
            ccd_mirror_path=None,
        )
        sub.set_annotation("atom_id", numpy.arange(len(sub)))
    return source, sub, chelates, registry
