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
_WATER = ("HOH", "DOD", "WAT")
_WATER_SET = frozenset(_WATER)
_CARRIERS = tuple(
    {v for e in ("C", "N", "O", "S", "P", "B", "SE") for v in (e, e.lower(), e.title())}
)
_METAL_UPPER = frozenset(e.upper() for e in METAL_ELEMENTS)
_OTHER_UPPER = frozenset(_HYDROGEN) | _METAL_UPPER

# (varying heavy atoms, {counts: variant}, {fixed heavy atom: count}, neutral N-term amine or None)
Forms = tuple[tuple[str, ...], dict[tuple[int, ...], int], dict[str, int], str | None]
_FORMS = WeakIdentityLRU()
_STATES: OrderedDict[str, dict[str, tuple[int, int]]] = OrderedDict()
_STATE_LOCK = RLock()
_STATE_CAPACITY = 8192
_BACKBONES = (("CA", "C", "N"), ("C4'", "O3'", "P"))
_BOND_ORDER = {
    getattr(struc.BondType, f"{p}{n}"): o
    for o, n in enumerate(("SINGLE", "DOUBLE", "TRIPLE"), 1)
    for p in ("", "AROMATIC_")
}


def _is_h(el: numpy.ndarray) -> numpy.ndarray:
    return (el == "H") | (el == "D") | (el == "h") | (el == "d")


def _res_of(starts: numpy.ndarray) -> numpy.ndarray:
    return numpy.repeat(
        numpy.arange(len(starts) - 1, dtype=numpy.intp), numpy.diff(starts)
    )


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

    forms, rs, ats = _FORMS.get_or_create(
        chemdb, (), lambda: _database_forms_impl(chemdb)
    )
    if not _snapshot_matches(chemdb.residues, chemdb.atom_types, rs, ats):
        return _database_forms_impl(chemdb)[0]
    return forms


def _database_forms_impl(chemdb) -> tuple[dict[str, Forms], tuple, tuple]:
    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.io.input_termini import _parent_prefix, _snapshot_matches

    rs, ats = tuple(chemdb.residues), tuple(chemdb.atom_types)
    known = set(
        CanonicalOrdering.from_chemdb(
            default_patched_chemical_database()
        ).restype_io_equiv_classes
    )
    parent, plen = _parent_prefix(chemdb)
    if parent is not None and all(r.io_equiv_class not in known for r in rs[plen:]):
        pf, pr, pa = _FORMS.get_or_create(
            parent, (), lambda: _database_forms_impl(parent)
        )
        if _snapshot_matches(rs[:plen], ats[: len(pa)], pr, pa) and _snapshot_matches(
            parent.residues, parent.atom_types, pr, pa
        ):
            return pf, rs, ats
    elem = {t.name: t.element.upper() for t in ats}
    counts, linked, amine = {}, {}, {}
    for res in rs:
        var, cls = _special_case_variant_index(res), res.io_equiv_class
        if (
            cls not in known
            or var == HIS_UNRESOLVED_VAR_IND
            or var > DEPROTONATED_VAR_IND
            or _l_base_name(res) == "CYD"
        ):
            continue
        on = {a.name: 0 for a in res.atoms if elem[a.atom_type] not in _HYDROGEN}
        for a, b, *_ in res.bonds:
            for heavy, h in ((a, b), (b, a)):
                if heavy in on and h not in on:
                    on[heavy] += 1
        counts.setdefault(cls, {}).setdefault(var, on)
        linked.setdefault(cls, set()).update(c.atom for c in res.connections)
        down = {c.name: c.atom for c in res.connections}.get("down")
        if var == 0 and res.properties.polymer.backbone_type == "alpha_aa":
            amine.setdefault(cls, down if on.get(down) == 1 else None)
    out = {}
    for name, by_var in counts.items():
        vals = by_var.values()
        atoms = tuple(
            sorted(a for a in set().union(*vals) if len({on.get(a) for on in vals}) > 1)
        )
        table = {}
        for var, on in sorted(by_var.items()):
            table.setdefault(tuple(on.get(a, -1) for a in atoms), var)
        fixed = {
            a: n
            for a, n in next(iter(vals)).items()
            if a not in atoms and a not in linked[name]
        }
        out[name] = (atoms, table, fixed, amine.get(name))
    return out, rs, ats


def _residues_lacking_hydrogens(
    structure: struc.AtomArray | struc.AtomArrayStack,
    residue_names: Collection[str] | None = None,
    forms: Mapping[str, Forms] | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    tmpl = structure[0] if isinstance(structure, struc.AtomArrayStack) else structure
    starts = struc.get_residue_starts(tmpl, add_exclusive_stop=True)
    if len(tmpl) == 0:
        return starts, numpy.zeros(0, dtype=bool)
    elems, first = tmpl.element, starts[:-1]
    is_h = _is_h(elems)
    has_carrier = numpy.logical_or.reduceat(numpy.isin(elems, _CARRIERS), first)
    any_h = bool(is_h.any())
    if any_h:
        resolved = numpy.isfinite(tmpl.coord).all(axis=-1)
        is_h_res = is_h & resolved
        has_h = numpy.logical_or.reduceat(is_h_res, first)
    else:
        has_h = numpy.zeros(len(first), dtype=bool)
    names = tmpl.res_name[first].tolist()
    lacking = (
        ~has_h
        & has_carrier
        & numpy.fromiter(
            (n not in _WATER_SET for n in names), dtype=bool, count=len(names)
        )
    )
    if forms and any_h:
        check = [
            r
            for r, (hh, nm) in enumerate(zip(has_h.tolist(), names))
            if hh and nm in forms
        ]
        if check:
            cnts = _hydrogens_by_parent(tmpl, is_h=is_h_res).tolist()
            res_l, anames, sl = (
                resolved.tolist(),
                tmpl.atom_name.tolist(),
                starts.tolist(),
            )
            for r in check:
                fixed = forms[names[r]][2]
                if fixed and any(
                    (exp := fixed.get(anames[i], -1)) >= 0
                    and res_l[i]
                    and cnts[i] != exp
                    for i in range(sl[r], sl[r + 1])
                ):
                    lacking[r] = True
    if residue_names is not None:
        allowed = (
            residue_names
            if isinstance(residue_names, (set, frozenset))
            else set(residue_names)
        )
        lacking &= numpy.fromiter(
            (n in allowed for n in names), dtype=bool, count=len(names)
        )
    return starts, lacking


def _hydrogens_by_parent(
    template: struc.AtomArray, *, is_h: numpy.ndarray | None = None
) -> numpy.ndarray:
    if is_h is None:
        is_h = _is_h(template.element)
        if not is_h.any():
            return numpy.zeros(len(template), dtype=numpy.int64)
        is_h &= numpy.isfinite(template.coord).all(-1)
    elif not is_h.any():
        return numpy.zeros(len(template), dtype=numpy.int64)
    bonds = template.bonds
    if bonds is None:
        bonds = struc.connect_via_residue_names(template)
    arr = bonds.as_array()
    if not len(arr):
        return numpy.zeros(len(template), dtype=numpy.int64)
    a, b = arr[:, :2].T.astype(numpy.int64)
    return numpy.bincount(
        numpy.r_[a[is_h[b] & ~is_h[a]], b[is_h[a] & ~is_h[b]]], minlength=len(template)
    )


def _stated_terminal_variants(template, starts, lacking, forms):
    variant = numpy.full(len(template), -1, dtype=numpy.int8)
    if EXPLICIT_TERMINI in template.get_annotation_categories():
        stated = template.get_annotation(EXPLICIT_TERMINI)[starts[:-1]]
        cands = numpy.flatnonzero(~lacking & ((stated & 1) != 0))
        if len(cands):
            cnt = _hydrogens_by_parent(template)
            for r in cands:
                b, e = starts[r : r + 2]
                name = template.res_name[b]
                if name in (forms or {}):
                    st = {
                        str(template.atom_name[i]): (int(cnt[i]), 0)
                        for i in range(b, e)
                    }
                    chosen = _variant(forms[name], st, terminal=True)
                    if chosen >= NEUTRAL_TERMINUS_VAR_BASE:
                        variant[b:e] = chosen
    return variant


def _with_terminal_variants(structure, variant):
    if (variant >= 0).any():
        structure = structure.copy()
        structure.set_annotation(PROTONATION_VARIANT, variant)
    return structure


def _map_stack_chemistry(structure, transform, mismatch_message):
    models, reg = list(structure), getattr(structure, "_custom_ccd_registry", None)
    if reg is not None:
        for m in models:
            m._custom_ccd_registry = reg
    marked = [transform(m) for m in models]
    if all(r is m for r, m in zip(marked, models)):
        return structure
    if any(
        not m.equal_annotations(marked[0]) or m.bonds != marked[0].bonds
        for m in marked[1:]
    ):
        raise ValueError(mismatch_message)
    res = struc.stack(marked)
    if reg is not None:
        res._custom_ccd_registry = reg
    return res


def _declared_radical(residue):
    nums = [ELEMENT_NAME_TO_ATOMIC_NUMBER.get(e.upper()) for e in residue.element]
    if not all(nums):
        return False
    charge = getattr(residue, "charge", numpy.zeros(len(residue)))
    if (sum(nums) - charge.sum()) % 2 == 0:
        return False
    try:
        ref = atom_array_from_ccd_code(residue.res_name[0], ccd_mirror_path=None)
    except (KeyError, ValueError):
        return False
    if len(ref) != len(residue) or numpy.isin(ref.element, _HYDROGEN).any():
        return False
    o = numpy.argsort(residue.atom_name)
    ref = ref[numpy.argsort(ref.atom_name)]
    return (
        numpy.array_equal(residue.atom_name[o], ref.atom_name)
        and numpy.array_equal(residue.element[o], ref.element)
        and numpy.array_equal(charge[o], ref.charge)
        and residue[o].bonds == ref.bonds
    )


def _resolve_states(structure, layout, binfo, asked, keys, placing, ph, cacheable):
    starts, res_of, res_name, is_h = layout
    every, extra, declared = binfo
    with _STATE_LOCK:
        states = {k: _STATES[k] for k in keys if cacheable and k in _STATES}
        for k in states:
            _STATES.move_to_end(k)
    new = {k: r for r, k in zip(reversed(asked), reversed(keys)) if k not in states}
    call = placing.copy()
    call[list(new.values())] = True
    if not call.any():
        return states, None
    pairs = res_of[every[:, :2]]
    sel = call.copy()
    for a, b in (pairs.T, pairs.T[::-1]):
        sel[b[call[a]]] = True
    del pairs
    sel &= ~numpy.isin(res_name, _WATER)
    placed = _placed_hydrogens(structure, sel[res_of] & ~is_h, ph, extra, declared)
    parent, _, chg, _, free = placed
    cnt = numpy.bincount(parent, minlength=len(structure))
    cnt[free] = -1
    cnt[~numpy.isfinite(structure.coord).all(axis=-1)] = -1
    st_chg = numpy.zeros(len(structure), dtype=numpy.int64)
    st_chg[chg[0]] = chg[1]
    for k, r in new.items():
        states[k] = {
            str(structure.atom_name[i]): (int(cnt[i]), int(st_chg[i]))
            for i in range(starts[r], starts[r + 1])
        }
    if cacheable:
        with _STATE_LOCK:
            for k in new:
                _STATES[k] = states[k]
                _STATES.move_to_end(k)
            while len(_STATES) > _STATE_CAPACITY:
                _STATES.popitem(last=False)
    return states, placed


def _merge_placed_hydrogens(
    structure, placed, placing, res_of, is_h, bonds, variant, meta
):
    cats, own_reg, bonds_given = meta
    n_atoms, single = len(structure), int(struc.BondType.SINGLE)
    parent, names, chg, p_coords, _ = placed
    keep_h = placing[res_of[parent]]
    parent = parent[keep_h]
    names = _names_by_parent(structure, parent, names[keep_h], res_of)
    coords = p_coords[keep_h]
    charges = (
        structure.charge.copy()
        if "charge" in cats
        else numpy.zeros(n_atoms, dtype=numpy.int8)
    )
    upd = placing[res_of[chg[0]]]
    charges[chg[0][upd]] = chg[1][upd]
    base = structure.copy()
    base.set_annotation("charge", charges.astype(numpy.int8))
    base.set_annotation(PROTONATION_VARIANT, variant)
    if "charge" not in cats and _FORMAL_CHARGE_SPECIFIED not in cats:
        base.set_annotation(_FORMAL_CHARGE_SPECIFIED, placing[res_of])
    base.bonds = None
    h_arr = base[parent]
    h_arr.coord, h_arr.atom_name, h_arr.element[:], h_arr.charge[:] = (
        coords,
        names,
        "H",
        0,
    )
    h_arr.bonds, base.bonds = struc.BondList(len(parent)), struc.BondList(n_atoms)
    merged, total = concatenate_any([base, h_arr]), n_atoms + len(parent)
    h_bonds = numpy.c_[
        parent,
        n_atoms + numpy.arange(len(parent)),
        numpy.full(len(parent), single, dtype=numpy.int64),
    ]
    merged.bonds = struc.BondList(total, numpy.r_[bonds, h_bonds].astype(numpy.uint32))
    keep = numpy.r_[~(is_h & placing[res_of]), numpy.ones(len(parent), dtype=bool)]
    order = numpy.lexsort(
        (
            numpy.arange(total),
            numpy.r_[numpy.zeros(n_atoms), numpy.ones(len(parent))],
            numpy.r_[res_of, res_of[parent]],
        )
    )
    merged = merged[order[keep[order]]]
    if own_reg is not None:
        merged._custom_ccd_registry = own_reg
    if not bonds_given:
        merged.bonds = None
    return merged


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
            lambda m: _with_atomworks_hydrogens(
                m,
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
        return _with_terminal_variants(structure, variant)
    bonds_given = structure.bonds is not None
    if not bonds_given:
        structure = structure.copy()
        structure.bonds = struc.connect_via_residue_names(structure)
    own_reg = getattr(structure, "_custom_ccd_registry", None)
    n_atoms, cats = len(structure), structure.get_annotation_categories()
    res_of, res_name, is_h = (
        _res_of(starts),
        structure.res_name[starts[:-1]],
        _is_h(structure.element),
    )
    bonds = structure.bonds.as_array().astype(numpy.int64)
    coord = numpy.zeros((0, 2)) if coordination is None else coordination
    ss = _disulfides(structure)
    extra = numpy.concatenate(
        [
            numpy.c_[coord, numpy.full(len(coord), int(struc.BondType.COORDINATION))],
            _polymer_gap_links(structure, starts, backbone or {}, residue_of=res_of),
            numpy.c_[ss, numpy.full(len(ss), int(struc.BondType.SINGLE))],
        ]
    ).astype(numpy.int64)
    if is_h.any():
        declared = numpy.where(lacking[res_of], _hydrogens_by_parent(structure), 0)
        declared[declared == 0] = -1
    else:
        declared = numpy.full(n_atoms, -1, dtype=numpy.int64)
    if hydrogens is not None:
        declared = numpy.where(hydrogens >= 0, hydrogens, declared)
    every, forms = numpy.r_[bonds, extra], forms or {}
    placing = lacking & ~numpy.isin(res_name, list(forms))
    varying, amine = numpy.zeros(n_atoms, dtype=bool), numpy.zeros(n_atoms, dtype=bool)
    for name in set(res_name[lacking].tolist()) & set(forms):
        va, _, _, am = forms[name]
        if va:
            varying |= (structure.res_name == name) & numpy.isin(
                structure.atom_name, va
            )
        if am is not None:
            amine |= (structure.res_name == name) & (structure.atom_name == am)
    bonded = _bonded_out(structure, res_of, every)
    replaced = numpy.logical_or.reduceat(varying & bonded, starts[:-1])
    terminal = numpy.logical_or.reduceat(amine & ~bonded, starts[:-1])
    del varying, amine
    asked = [
        r
        for r in numpy.flatnonzero(lacking & ~placing & ~replaced)
        if forms[res_name[r]][0] or terminal[r]
    ]
    keys = _contexts(structure, starts, res_of, every, asked, ph, declared)
    reg = own_reg or get_custom_ccd_entries()
    iso = placing & ~numpy.logical_or.reduceat(bonded, starts[:-1])
    for r in numpy.flatnonzero(iso & (numpy.diff(starts) > 1)):
        if res_name[r].upper() not in reg and _declared_radical(
            structure[starts[r] : starts[r + 1]]
        ):
            placing[r] = False
    layout = (starts, res_of, res_name, is_h)
    states, placed = _resolve_states(
        structure, layout, (every, extra, declared), asked, keys, placing, ph, not reg
    )
    for r, k in zip(asked, keys):
        variant[starts[r] : starts[r + 1]] = _variant(
            forms[res_name[r]], states[k], terminal[r]
        )
    if not placing.any():
        marked = structure.copy()
        marked.set_annotation(PROTONATION_VARIANT, variant)
        if not bonds_given:
            marked.bonds = None
        return marked
    return _merge_placed_hydrogens(
        structure,
        placed,
        placing,
        res_of,
        is_h,
        bonds,
        variant,
        (cats, own_reg, bonds_given),
    )


def _disulfides(template) -> numpy.ndarray:
    sg = numpy.flatnonzero(
        ((template.res_name == "CYS") | (template.res_name == "DCY"))
        & (template.atom_name == "SG")
        & numpy.isfinite(template.coord).all(axis=-1)
    )
    empty = numpy.zeros((0, 2), dtype=numpy.int64)
    if len(sg) < 2:
        return empty
    is_sg = numpy.zeros(len(template), dtype=bool)
    is_sg[sg] = True
    bonds = template.bonds.as_array()[:, :2]
    bonds = bonds[is_sg[bonds[:, 0]] | is_sg[bonds[:, 1]]]
    del is_sg
    paired = numpy.zeros(len(sg), dtype=bool)
    if len(bonds):
        opp = template.element[bonds[:, ::-1]]
        paired = numpy.isin(sg, bonds[(opp == "S") | (opp == "s")])
        del opp
    del bonds
    coord = template.coord[sg]
    close = cKDTree(coord).query_pairs(2.5, output_type="ndarray")
    if not len(close):
        return empty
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
    name, element = template.atom_name.tolist(), template.element.tolist()
    charge = (
        template.charge.tolist()
        if "charge" in template.get_annotation_categories()
        else [0] * len(name)
    )
    tokens: dict[int, list[str]] = {}
    resolved = numpy.isfinite(template.coord).all(-1)
    resolved &= mine[residue_of]
    for i in numpy.flatnonzero(resolved).tolist():
        tokens.setdefault(residue_of[i], []).append(
            f"{name[i]}{charge[i]}h{declared[i]}"
        )
    del resolved
    across = bonds[residue_of[bonds[:, 0]] != residue_of[bonds[:, 1]]]
    for i, j, k in numpy.r_[across, across[:, [1, 0, 2]]].tolist():
        if mine[residue_of[i]]:
            tok = f"{name[i]}>{element[j]}{charge[j]}:{k}"
            if element[j].upper() in _METAL_UPPER:
                tok += f"@{float(numpy.linalg.norm(template.coord[i] - template.coord[j]))!r}"
            tokens.setdefault(residue_of[i], []).append(tok)
    return [
        f"{ph}|{template.res_name[starts[r]]}|{'|'.join(sorted(tokens.get(r, ())))}"
        for r in residues
    ]


def _variant(
    forms: Forms, state: Mapping[str, tuple[int, int]], terminal: bool = False
) -> int:
    got = tuple(state.get(a, (-1, 0))[0] for a in forms[0])
    var = -1 if any(n < 0 for n in got) else forms[1].get(got, -1)
    if var >= 0 and terminal and state.get(forms[3], (0, 0))[0] == 2:
        var += NEUTRAL_TERMINUS_VAR_BASE
    return var


def _bonded_out(template, residue_of, bonds) -> numpy.ndarray:
    out = numpy.zeros(len(template), dtype=bool)
    cov = (
        bonds[bonds[:, 2] != int(struc.BondType.COORDINATION)] if len(bonds) else bonds
    )
    if not len(cov):
        return out
    a, b = cov[:, 0], cov[:, 1]
    across = residue_of[a] != residue_of[b]
    if not across.any():
        return out
    a = a[across]
    b = b[across]
    del across
    el = template.element
    other = _OTHER_UPPER
    keep = numpy.fromiter(
        (
            x.upper() not in other and y.upper() not in other
            for x, y in zip(el[a].tolist(), el[b].tolist())
        ),
        dtype=bool,
        count=len(a),
    )
    if keep.any():
        out[a[keep]] = out[b[keep]] = True
    return out


def _names_by_parent(template, parent, names, residue_of):
    names, heavy = names.astype(object), ~_is_h(template.element)
    for res in numpy.unique(residue_of[parent]):
        mine = numpy.flatnonzero(residue_of[parent] == res)
        taken = set(template.atom_name[heavy & (residue_of == res)].tolist())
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


def _polymer_gap_links(
    template: struc.AtomArray,
    starts: numpy.ndarray,
    backbone: Mapping[str, tuple[str | None, str | None]],
    residue_of: numpy.ndarray | None = None,
):
    n_res = len(starts) - 1
    if n_res < 2:
        return numpy.zeros((0, 3), dtype=numpy.int64)
    res_of = _res_of(starts) if residue_of is None else residue_of
    names, first, cats = (
        template.atom_name,
        starts[:-1],
        template.get_annotation_categories(),
    )
    res_name, same = template.res_name[first], numpy.ones(n_res - 1, dtype=bool)
    for key in ("chain_id", "entity_id", "sym_id"):
        if key in cats:
            vals = template.get_annotation(key)[first]
            same &= vals[1:] == vals[:-1]
    bonds = template.bonds.as_array()[:, :2].astype(numpy.int64)
    linked = numpy.zeros(len(template), dtype=bool)
    linked[bonds[res_of[bonds[:, 0]] != res_of[bonds[:, 1]]].ravel()] = True
    upper, lower = [numpy.full(n_res, "", dtype=object) for _ in range(2)]
    for marker, up, down in _BACKBONES[::-1]:
        has = numpy.zeros(n_res, dtype=bool)
        has[res_of[names == marker]] = True
        upper[has], lower[has] = up, down
    for name in set(res_name.tolist()) & set(backbone):
        up, down = backbone[name]
        m = res_name == name
        upper[m], lower[m] = up or "", down or ""

    def find_atom(wanted):
        out = numpy.full(n_res, -1, dtype=numpy.int64)
        uniq = {w for w in wanted.tolist() if w}
        if not uniq:
            return out
        t = next(iter(uniq))
        found = numpy.flatnonzero(
            (names == t) & (wanted == t)[res_of]
            if len(uniq) == 1
            else names == wanted.astype(str)[res_of]
        )
        out[res_of[found[::-1]]] = found[::-1]
        return out

    u, d = find_atom(upper)[:-1], find_atom(lower)[1:]
    gap = same & (u >= 0) & (d >= 0) & ~linked[u] & ~linked[d]
    if EXPLICIT_TERMINI in cats:
        st = template.get_annotation(EXPLICIT_TERMINI)[first]
        gap &= ((st[:-1] & 2) == 0) & ((st[1:] & 1) == 0)
    if "is_polymer" in cats:
        poly = template.is_polymer[first].astype(bool)
        gap &= poly[:-1] & poly[1:]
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
    has_o = numpy.char.str_len(origin) > 0
    if not has_o.any():
        return sub, none
    res = numpy.array(
        [
            f"{r}\t{ic}\t{rn}"
            for r, ic, rn in zip(sub.res_id, sub.ins_code, sub.res_name)
        ]
    )
    home = numpy.array(["\t".join(o.split("\t")[:3]) for o in origin])
    bonds = sub.bonds.as_array()
    a, b = bonds[:, 0].astype(int), bonds[:, 1].astype(int)
    chelate = (sub.chain_id[a] == sub.chain_id[b]) & (
        (has_o[a] & (home[a] == res[b])) | (has_o[b] & (home[b] == res[a]))
    )
    if not chelate.any():
        return sub, none
    bonds[chelate, 2] = struc.BondType.SINGLE
    sub = sub.copy()
    sub.bonds = struc.BondList(len(sub), bonds)
    return sub, bonds[chelate, :2].astype(numpy.int64)


def _charges_without_chelates(
    state: struc.AtomArray, hydrogens: numpy.ndarray, chelates: numpy.ndarray
):
    charge = state.charge.copy()
    if not len(chelates):
        return charge
    table, bonds, n = Chem.GetPeriodicTable(), state.bonds.as_array(), len(state)
    chelate = numpy.isin(
        numpy.minimum(bonds[:, 0], bonds[:, 1]) * n
        + numpy.maximum(bonds[:, 0], bonds[:, 1]),
        chelates.min(axis=1) * n + chelates.max(axis=1),
    )
    for donor in numpy.unique(chelates):
        rows = bonds[((bonds[:, 0] == donor) | (bonds[:, 1] == donor)) & ~chelate]
        if not (len(rows) or hydrogens[donor]) or not all(
            int(t) in _BOND_ORDER for t in rows[:, 2]
        ):
            continue
        elem = str(state.element[donor]).capitalize()
        try:
            val = table.GetDefaultValence(elem)
        except RuntimeError:
            continue
        if val <= 0 or elem in ("C", "H"):
            continue
        short = val - hydrogens[donor] - sum(_BOND_ORDER[int(t)] for t in rows[:, 2])
        if short > 0 and charge[donor] == 0:
            charge[donor] = -short
    return charge


def _phosphorane_hydrogen_positions(state: struc.AtomArray):
    parents, coords = [], []
    for p in numpy.flatnonzero(
        (state.element == "P") & (state.nhyd == 1) & ~state.skip_hydrogen_placement
    ):
        nbrs, btypes = state.bonds.get_bonds(int(p))
        if (
            len(nbrs) != 4
            or not numpy.all(btypes == struc.BondType.SINGLE)
            or numpy.isin(state.element[nbrs], (*_HYDROGEN, *METAL_ELEMENTS)).any()
        ):
            continue
        vecs = state.coord[nbrs].astype(numpy.float64) - state.coord[p]
        lens = numpy.linalg.norm(vecs, axis=1)
        if not numpy.isfinite(vecs).all() or numpy.any(lens < 1e-8):
            raise ValueError(
                f"Phosphorus {p} needs four distinct observed bond directions"
            )
        direction = -(vecs / lens[:, None]).sum(axis=0)
        length = numpy.linalg.norm(direction)
        if length < 1e-8:
            raise ValueError(
                f"Phosphorus {p} has ambiguous trigonal-bipyramidal H direction"
            )
        parents.append(p)
        coords.append(state.coord[p] + 1.42 * (direction / length))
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
    from tmol_core.io.atom_array import with_metal_coordination_typed

    source = numpy.flatnonzero(heavy_mask)
    sub = model[source]
    pos = numpy.full(len(model), -1)
    pos[source] = numpy.arange(len(source))
    for a, b, bt in extra_bonds:
        if pos[a] >= 0 and pos[b] >= 0:
            sub.bonds.add_bond(pos[a], pos[b], struc.BondType(bt))
    del pos
    sub, chelates = _with_chelates_covalent(with_metal_coordination_typed(sub))
    cats = sub.get_annotation_categories()
    if "charge" not in cats:
        sub.set_annotation("charge", numpy.zeros(len(sub), dtype=numpy.int8))
    if "pn_unit_iid" not in cats:
        sub.set_annotation("pn_unit_iid", sub.chain_id.astype(str))
    if "pn_unit_id" not in cats:
        sub.set_annotation("pn_unit_id", sub.pn_unit_iid.copy())
    del cats
    reg = getattr(model, "_custom_ccd_registry", None) or {}
    with custom_ccd_residues(reg):
        sub = add_annotations_from_ccd(
            sub,
            annotations=["nhyd"],
            overwrite=True,
            hydrogen_policy="remove",
            ccd_mirror_path=None,
        )
        sub.set_annotation("atom_id", numpy.arange(len(sub)))
    with custom_ccd_residues(reg):
        arr = assign_hydrogens(
            sub, ph=ph, hydrogens=None if declared is None else declared[source]
        )
        del sub
        phos, p_coords = _phosphorane_hydrogen_positions(arr)
        state = arr.copy() if len(phos) else arr
        if len(phos):
            state.skip_hydrogen_placement[phos] = True
        prot = place_hydrogens(state)
    bonds = prot.bonds.as_array()[:, :2]
    is_new = prot.atom_id[bonds] >= len(arr)
    h = bonds[is_new]
    parent = prot.atom_id[bonds[is_new[:, ::-1]]]
    o = numpy.lexsort((prot.atom_id[h], parent))
    h = h[o]
    parent = parent[o]
    names = prot.atom_name[h].astype(str)
    coords = prot.coord[h]
    parent = numpy.concatenate([parent, phos])
    if len(phos):
        p_names = _hydrogen_names_by_parent(
            [(str(arr.atom_name[p]), "P", 1) for p in phos], set(arr.atom_name.tolist())
        )
        names = numpy.concatenate([names, numpy.asarray(p_names).ravel()])
        coords = numpy.concatenate([coords, p_coords])
    o = numpy.argsort(parent, kind="stable")
    parent = parent[o]
    names = names[o]
    coords = coords[o]
    return (
        source[parent],
        names,
        (
            source,
            _charges_without_chelates(
                arr, numpy.bincount(parent, minlength=len(arr)), chelates
            ),
        ),
        coords,
        source[arr.tautomer_free.astype(bool)],
    )
