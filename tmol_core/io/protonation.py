"""Shared host selection of protonation variants."""

from __future__ import annotations

import logging
import operator
from typing import Any, NamedTuple

import attr
import numpy as np

from tmol_core.chemical import (
    DEPROTONATED_VAR_IND,
    NEUTRAL_TERMINUS,
    NEUTRAL_TERMINUS_VAR_BASE,
    _special_case_variant_index,
)
from tmol_core.weak_identity_cache import WeakIdentityLRU

_Arr = np.ndarray
logger = logging.getLogger(__name__)
_VARIANT_ATOMS_CACHE = WeakIdentityLRU()
_KEEP, _WARN = object(), object()
_RESIDUE_SNAP = operator.attrgetter(
    *(
        "name base_name io_equiv_class properties.protonation.protonation_state "
        "properties.polymer.sidechain_chirality metal_sites atoms bonds connections"
    ).split()
)


class _DeprotPlan(NamedTuple):
    titr: tuple[int, ...]
    expects: tuple[int, ...]
    titr_parents: tuple[int, ...]
    shared_h: tuple[int, ...]


class _ClassPlan(NamedTuple):
    h_idx: tuple[int, ...]
    deprot: _DeprotPlan | None
    max_req: int


def _map_sets(mapping: dict, ctor: Any, keys: Any = None) -> dict:
    src = mapping if keys is None else keys
    return {c: {v: ctor(s) for v, s in mapping[c].items()} for c in src if c in mapping}


def _present_classes(rt: np.ndarray) -> tuple[list[int], bool]:
    if not rt.size:
        return [], False
    if rt.dtype.kind in "iu":
        lo, hi = int(rt.min()), int(rt.max())
        if hi < 0:
            return [], False
        if lo == hi:
            return [lo], True
        if hi < 256:
            vals = (rt.ravel() if lo >= 0 else rt[rt >= 0]).astype(np.intp, copy=False)
            return np.flatnonzero(np.bincount(vals)).tolist(), False
    return sorted({int(c) for c in np.unique(rt[rt >= 0]).tolist()}), False


def _build_all_variant_atoms(canonical_ordering: Any, chemical_db: Any) -> tuple:
    classes = canonical_ordering.restype_io_equiv_classes
    class_index = {cls: i for i, cls in enumerate(classes)}
    amap = canonical_ordering.restypes_atom_index_mapping
    atom_types = tuple(chemical_db.atom_types)
    elem_of = {at.name: at.element for at in atom_types}
    donor_types = frozenset(at.name for at in atom_types if at.is_metal_donor)
    deprot_metals = frozenset(
        (at.element.upper(), at.oxidation_state)
        for at in atom_types
        if at.is_metal and at.deprotonates_donors
    )
    parent, linked, hydrogens, donors = {}, {}, {}, {}
    residues = tuple(chemical_db.residues)
    res_snap = tuple(map(_RESIDUE_SNAP, residues))
    for res in residues:
        if (cls_idx := class_index.get(res.io_equiv_class)) is None:
            continue
        var_idx, index = _special_case_variant_index(res), amap[res.io_equiv_class]
        linked.setdefault(cls_idx, set()).update(
            index[c.atom] for c in res.connections if c.atom in index
        )
        element, res_h, res_d = {}, [], []
        for atom in res.atoms:
            if atom.name in index and atom.atom_type in elem_of:
                idx, el = index[atom.name], elem_of[atom.atom_type]
                element[atom.name] = el
                if var_idx <= DEPROTONATED_VAR_IND and el == "H":
                    res_h.append(idx)
                if atom.atom_type in donor_types:
                    res_d.append(idx)
        for bag, atoms in ((hydrogens, res_h), (donors, res_d)):
            if atoms:
                bag.setdefault(cls_idx, {}).setdefault(var_idx, set()).update(atoms)
        p_map = parent.setdefault(cls_idx, {})
        for a, b, *_ in res.bonds:
            ea, eb = element.get(a), element.get(b)
            if ea == "H" and eb is not None and eb != "H":
                p_map[index[a]] = index[b]
            elif eb == "H" and ea is not None and ea != "H":
                p_map[index[b]] = index[a]

    all_h, all_d = _map_sets(hydrogens, frozenset), _map_sets(donors, frozenset)
    all_l = {c: frozenset(s) for c, s in linked.items()}
    plans = {}
    for cls, forms in all_h.items():
        if not (h_union := set().union(*forms.values())):
            continue
        h_idx = tuple(sorted(int(x) for x in h_union))
        deprot, max_req = None, h_idx[-1]
        if DEPROTONATED_VAR_IND in forms:
            titr = h_union - forms[DEPROTONATED_VAR_IND]
            expects = tuple(
                v for v, h in forms.items() if v != DEPROTONATED_VAR_IND and h & titr
            )
            if titr and expects:
                p_cls, l_cls = parent.get(cls, {}), all_l.get(cls, ())
                titr_p = tuple(sorted({int(p_cls[h]) for h in titr if h in p_cls}))
                max_req = max(max_req, titr_p[-1]) if titr_p else max_req
                common = frozenset.intersection(*forms.values())
                shared = tuple(
                    sorted(int(h) for h in common if p_cls.get(h) not in l_cls)
                )
                deprot = _DeprotPlan(
                    tuple(sorted(int(h) for h in titr)), expects, titr_p, shared
                )
        plans[cls] = _ClassPlan(h_idx, deprot, max_req)

    map_snap = {c: dict(amap[c]) for c in classes if c in amap}
    cacheable = all(type(x) is tuple for s in res_snap for x in s[5:])
    meta = (res_snap, atom_types, tuple(classes), map_snap, cacheable)
    return (all_h, all_d, parent, all_l, plans, deprot_metals, meta)


def _variant_atoms_entry(co: Any, chem_db: Any, present_cls: list[int]) -> tuple:
    entry = _VARIANT_ATOMS_CACHE.get_or_create_many(
        (co, chem_db), (), lambda: _build_all_variant_atoms(co, chem_db)
    )
    res_snap, at_snap, cls_snap, map_snap, cacheable = entry[6]
    classes, amap = co.restype_io_equiv_classes, co.restypes_atom_index_mapping
    residues = chem_db.residues
    valid = (
        cacheable
        and (chem_db.atom_types is at_snap or tuple(chem_db.atom_types) == at_snap)
        and (classes is cls_snap or tuple(classes) == cls_snap)
        and len(residues) == len(res_snap)
        and all(map(operator.eq, map(_RESIDUE_SNAP, residues), res_snap))
        and all(amap.get(classes[c]) == map_snap.get(classes[c]) for c in present_cls)
    )
    return entry if valid else _build_all_variant_atoms(co, chem_db)


def variant_atoms(canonical_ordering, chemical_db, res_types):
    """Per present class and variant: hydrogen and metal-donor canonical atoms."""
    present, _ = _present_classes(np.asarray(res_types))
    all_h, all_d, all_p, all_l = _variant_atoms_entry(
        canonical_ordering, chemical_db, present
    )[:4]
    return (
        _map_sets(all_h, set, present),
        _map_sets(all_d, set, present),
        {c: dict(all_p.get(c, {})) for c in present},
        {c: set(all_l[c]) for c in present if c in all_l},
    )


def neutral_terminus_patches(canonical_ordering, chemical_db, res_types, variants):
    """The neutral amino terminus, for each base type of a class a residue asks it of."""
    asked = np.unique(
        res_types[(res_types >= 0) & (variants >= NEUTRAL_TERMINUS_VAR_BASE)]
    ).tolist()
    if not asked:
        return ()
    classes = {canonical_ordering.restype_io_equiv_classes[c] for c in asked}
    patch = next(v for v in chemical_db.variants if v.display_name == NEUTRAL_TERMINUS)
    return tuple(
        attr.evolve(
            patch,
            name=f"{patch.name}_{res.name}",
            applies_to=attr.evolve(patch.applies_to, base_names=(res.name,)),
        )
        for res in chemical_db.residues
        if res.name == res.base_name and res.io_equiv_class in classes
    )


def _covalent_blocked(extra_bonds: Any, rt: _Arr, plans: dict) -> _Arr | None:
    if extra_bonds is None or not (bonds := np.asarray(extra_bonds)).size:
        return None
    n_poses, n_res = rt.shape
    mask = None
    for pose, r1, a1, r2, a2 in bonds.tolist():
        p, r1_i, a1_i, r2_i, a2_i = int(pose), int(r1), int(a1), int(r2), int(a2)
        if not 0 <= p < n_poses:
            continue
        for res, atom in ((r1_i, a1_i), (r2_i, a2_i)):
            if 0 <= res < n_res and (plan := plans.get(rt[p, res])):
                if plan.deprot is not None and atom in plan.deprot.titr_parents:
                    mask = np.zeros(rt.shape, bool) if mask is None else mask
                    mask[p, res] = True
    return mask


def _donor_has_h(rt: _Arr, pres: _Arr, plans: dict, pose: int, res: int) -> bool:
    cls = rt[pose, res]
    if (plan := plans.get(cls)) is None:
        return False
    pi = 0 if pres.shape[0] == 1 else pose
    ri = 0 if pres.shape[1] == 1 else res
    return any(bool(pres[pi, ri, atom]) for atom in plan.h_idx)


def _apply_deprot(
    out: _Arr, pres: _Arr, move: _Arr, plan: _ClassPlan, cov: _Arr | None, tmp: _Arr
) -> None:
    assert plan.deprot is not None
    titr, expects, titr_p, shared_h = plan.deprot
    np.equal(out, expects[0], out=tmp)
    for var in expects[1:]:
        tmp |= out == var
    move &= tmp
    if move.shape != out.shape:
        out[move] = DEPROTONATED_VAR_IND
        return
    for atom in titr:
        if not move.any():
            return
        move &= np.logical_not(pres[:, :, atom], out=tmp)
    if not move.any():
        return
    if shared_h:
        for atom in shared_h:
            move &= pres[:, :, atom]
    else:
        move &= pres[:, :, list(plan.h_idx)].any(axis=-1)
    for atom in titr_p:
        move &= pres[:, :, atom]
    if titr_p and cov is not None and move.any():
        move &= np.logical_not(cov, out=tmp)
    if move.any():
        out[move] = DEPROTONATED_VAR_IND


def _apply_metal_donor_variants(
    out: _Arr, rt: _Arr, pres: _Arr, classes: Any, entry: tuple, metal_assignments: Any
) -> _Arr:
    hydrogens, donates, _, _, plans, deprot_metals = entry[:6]
    required: dict[tuple, list] = {}
    for (pose, _), got in metal_assignments:
        strip = (got.element.upper(), got.oxidation_state) in deprot_metals
        for res, atom in got.donor_atoms:
            if not _donor_has_h(rt, pres, plans, pose, res):
                if (item := required.get((pose, res))) is None:
                    required[(pose, res)] = [{atom}, strip]
                else:
                    item[0].add(atom)
                    item[1] = item[1] or strip
    cache: dict[tuple, Any] = {}
    warn = "%s %d coordinates through atoms no form open to its metal can donate"
    for (pose, res), (atoms, strip) in required.items():
        cls, cur = int(rt[pose, res]), int(out[pose, res])
        key = (cls, cur, strip, frozenset(atoms))
        if (choice := cache.get(key)) is None:
            cd = donates.get(cls, {})
            if cur in cd and atoms <= cd[cur]:
                choice = _KEEP
            else:
                opts = sorted(v for v, can in cd.items() if atoms <= can)
                ch = hydrogens.get(cls, {})
                if not strip and cur in ch:
                    opts = [v for v in opts if len(ch.get(v, ())) >= len(ch[cur])]
                choice = opts[0] if opts else _WARN
            cache[key] = choice
        if choice is _WARN:
            logger.warning(warn, classes[cls], res)
        elif choice is not _KEEP:
            out[pose, res] = choice
    return out


def select_protonation_variants_host(
    canonical_ordering,
    chemical_db,
    res_types,
    variants,
    atom_is_present,
    metal_assignments=(),
    extra_bonds=None,
):
    """Framework-neutral host protonation & metal-donor variant selection."""
    rt = np.asarray(res_types)
    out = np.asarray(variants, dtype=np.int32).copy()
    present = np.asarray(atom_is_present, dtype=bool)
    present_cls, homogeneous = _present_classes(rt)
    entry = _variant_atoms_entry(canonical_ordering, chemical_db, present_cls)
    plans = entry[4]
    cov_blocked = _covalent_blocked(extra_bonds, rt, plans)
    n_atoms = -1
    if planned := [plans[c] for c in present_cls if c in plans]:
        n_atoms = present.shape[2] if present.ndim >= 3 else -1
        max_h = max(p.h_idx[-1] for p in planned)
        if present.ndim < 3 or max_h >= n_atoms:
            _ = present[:, :, [max_h]]
        if (
            present.ndim != 3
            or np.broadcast_shapes(rt.shape, present.shape[:2]) != rt.shape
        ):
            raise ValueError(f"atom_is_present {present.shape} vs {rt.shape}")
    move = tmp = None
    for cls in present_cls:
        if (plan := plans.get(cls)) is None or plan.deprot is None:
            continue
        if move is None:
            bshape = np.broadcast_shapes(rt.shape, out.shape)
            move, tmp = np.empty(bshape, bool), np.empty(bshape, bool)
        if plan.max_req >= n_atoms and plan.deprot.titr_parents:
            _ = present[:, :, [plan.max_req]]
        move.fill(True) if homogeneous else np.equal(rt, cls, out=move)
        _apply_deprot(out, present, move, plan, cov_blocked, tmp)

    if not metal_assignments:
        return out
    cls_names = canonical_ordering.restype_io_equiv_classes
    return _apply_metal_donor_variants(
        out, rt, present, cls_names, entry, metal_assignments
    )
