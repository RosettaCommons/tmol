"""Shared host selection of protonation variants."""

import logging
import attr
import numpy
from tmol_core.chemical import (
    DEPROTONATED_VAR_IND,
    NEUTRAL_TERMINUS,
    NEUTRAL_TERMINUS_VAR_BASE,
    _special_case_variant_index,
)
from tmol_core.weak_identity_cache import WeakIdentityLRU

logger = logging.getLogger(__name__)
_VARIANT_ATOMS_CACHE = WeakIdentityLRU()


def _build_all_variant_atoms(canonical_ordering, chemical_db):
    classes = canonical_ordering.restype_io_equiv_classes
    wanted = {cls: idx for idx, cls in enumerate(classes)}
    atom_index_map = canonical_ordering.restypes_atom_index_mapping
    at_snap = tuple(chemical_db.atom_types)
    elem_of = {at.name: at.element for at in at_snap}
    donor_types = frozenset(at.name for at in at_snap if at.is_metal_donor)
    hydrogens: dict[int, dict[int, frozenset[int]]] = {}
    donates: dict[int, dict[int, frozenset[int]]] = {}
    parent: dict[int, dict[int, int]] = {}
    linked: dict[int, set[int]] = {}
    h_mut: dict[int, dict[int, set[int]]] = {}
    d_mut: dict[int, dict[int, set[int]]] = {}
    res_snap = tuple(
        (
            r,
            r.name,
            r.base_name,
            r.io_equiv_class,
            r.properties.protonation.protonation_state,
            r.properties.polymer.sidechain_chirality,
            r.metal_sites,
            r.atoms,
            r.bonds,
            r.connections,
        )
        for r in chemical_db.residues
    )
    for res, _, _, cls_name, *_ in res_snap:
        c = wanted.get(cls_name)
        if c is None:
            continue
        v = _special_case_variant_index(res)
        index = atom_index_map[cls_name]
        l_set = linked.setdefault(c, set())
        for x in res.connections:
            idx = index.get(x.atom)
            if idx is not None:
                l_set.add(idx)
        element: dict[str, str] = {}
        h_set = None
        d_set = None
        collect_h = v <= DEPROTONATED_VAR_IND
        for a in res.atoms:
            aname = a.name
            idx = index.get(aname)
            if idx is None:
                continue
            atype = a.atom_type
            el = elem_of.get(atype)
            if el is None:
                continue
            element[aname] = el
            if collect_h and el == "H":
                if h_set is None:
                    h_set = h_mut.setdefault(c, {}).setdefault(v, set())
                h_set.add(idx)
            if atype in donor_types:
                if d_set is None:
                    d_set = d_mut.setdefault(c, {}).setdefault(v, set())
                d_set.add(idx)
        p_map = parent.setdefault(c, {})
        for bond in res.bonds:
            a, b = bond[0], bond[1]
            ea, eb = element.get(a), element.get(b)
            if ea == "H":
                if eb is not None and eb != "H":
                    p_map[index[a]] = index[b]
            elif eb == "H" and ea is not None:
                p_map[index[b]] = index[a]
    hydrogens = {
        c: {v: frozenset(s) for v, s in forms.items()} for c, forms in h_mut.items()
    }
    donates = {
        c: {v: frozenset(s) for v, s in forms.items()} for c, forms in d_mut.items()
    }
    map_snap = {
        cls: dict(atom_index_map[cls]) for cls in classes if cls in atom_index_map
    }
    cacheable = all(
        type(s[6]) is tuple
        and type(s[7]) is tuple
        and type(s[8]) is tuple
        and type(s[9]) is tuple
        for s in res_snap
    )
    return (
        hydrogens,
        donates,
        parent,
        {c: frozenset(s) for c, s in linked.items()},
        res_snap,
        at_snap,
        tuple(classes),
        map_snap,
        cacheable,
    )


def _variant_atoms_entry(canonical_ordering, chemical_db, present):
    entry = _VARIANT_ATOMS_CACHE.get_or_create_many(
        (canonical_ordering, chemical_db),
        (),
        lambda: _build_all_variant_atoms(canonical_ordering, chemical_db),
    )
    res_snap, at_snap, cls_snap, map_snap, cacheable = entry[4:9]
    classes = canonical_ordering.restype_io_equiv_classes
    atom_index_map = canonical_ordering.restypes_atom_index_mapping
    residues = chemical_db.residues
    valid = (
        cacheable
        and tuple(classes) == cls_snap
        and (
            chemical_db.atom_types is at_snap
            or tuple(chemical_db.atom_types) == at_snap
        )
        and len(residues) == len(res_snap)
        and all(
            r is r0
            and r.name == name0
            and r.base_name == base0
            and r.io_equiv_class == cls0
            and r.properties.protonation.protonation_state == pstate0
            and r.properties.polymer.sidechain_chirality == chir0
            and r.metal_sites is sites0
            and r.atoms is atoms0
            and r.bonds is bonds0
            and r.connections is conns0
            for r, (
                r0,
                name0,
                base0,
                cls0,
                pstate0,
                chir0,
                sites0,
                atoms0,
                bonds0,
                conns0,
            ) in zip(residues, res_snap)
        )
        and all(
            atom_index_map.get(classes[c]) == map_snap.get(classes[c]) for c in present
        )
    )
    if not valid:
        entry = _build_all_variant_atoms(canonical_ordering, chemical_db)
    return entry


def variant_atoms(canonical_ordering, chemical_db, res_types):
    """Per present class and variant: hydrogen and metal-donor canonical atoms.

    Also each hydrogen's heavy parent and the connection atoms, per class.
    """
    present = {int(c) for c in numpy.unique(res_types[res_types >= 0]).tolist()}
    all_h, all_d, all_p, all_l = _variant_atoms_entry(
        canonical_ordering, chemical_db, present
    )[:4]
    hydrogens = {
        c: {v: set(s) for v, s in all_h[c].items()} for c in present if c in all_h
    }
    donates = {
        c: {v: set(s) for v, s in all_d[c].items()} for c in present if c in all_d
    }
    parent = {c: dict(all_p.get(c, {})) for c in present}
    linked = {c: set(all_l[c]) for c in present if c in all_l}
    return hydrogens, donates, parent, linked


def neutral_terminus_patches(canonical_ordering, chemical_db, res_types, variants):
    """The neutral amino terminus, for each base type of a class a residue asks it of.

    The database's patch applies to no type, so its forms exist only where needed.
    """
    asked = numpy.unique(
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


def select_protonation_variants_host(
    canonical_ordering,
    chemical_db,
    res_types,
    variants,
    atom_is_present,
    metal_assignments=(),
    extra_bonds=None,
):
    """Framework-neutral host protonation & metal-donor variant selection.

    Returns an int32 NumPy array matching ``variants.shape``. Mirrors TMol 1.1.0
    including ``AtomType.deprotonates_donors`` gating for metal-bound donors.
    """
    rt = numpy.asarray(res_types)
    out = numpy.asarray(variants, dtype=numpy.int32).copy()
    present = numpy.asarray(atom_is_present, dtype=bool)
    classes = canonical_ordering.restype_io_equiv_classes
    present_cls = {int(c) for c in numpy.unique(rt[rt >= 0]).tolist()}
    all_h, all_d, all_p, all_l = _variant_atoms_entry(
        canonical_ordering, chemical_db, present_cls
    )[:4]

    covalent = set()
    if extra_bonds is not None:
        bonds_np = numpy.asarray(extra_bonds)
        if bonds_np.size > 0:
            for p, r1, a1, r2, a2 in bonds_np.tolist():
                covalent.add((int(p), int(r1), int(a1)))
                covalent.add((int(p), int(r2), int(a2)))

    has_h = numpy.zeros(rt.shape, dtype=bool)
    for cls in present_cls:
        forms = all_h.get(cls)
        if not forms:
            continue
        all_h_idx = sorted(set().union(*forms.values()))
        if not all_h_idx:
            continue
        in_cls = rt == cls
        if not in_cls.any():
            continue
        cls_has_h = present[:, :, all_h_idx].any(axis=-1)
        has_h |= in_cls & cls_has_h
        if DEPROTONATED_VAR_IND not in forms:
            continue
        titr = sorted(
            set().union(*(h for v, h in forms.items() if v != DEPROTONATED_VAR_IND))
            - forms[DEPROTONATED_VAR_IND]
        )
        titr_set = set(titr)
        expects = [
            v for v, h in forms.items() if v != DEPROTONATED_VAR_IND and (h & titr_set)
        ]
        if not titr or not expects:
            continue
        p_cls = all_p.get(cls, {})
        l_cls = all_l.get(cls, ())
        titr_parents = sorted({p_cls[h] for h in titr if h in p_cls})
        common = frozenset.intersection(*forms.values())
        shared_h = sorted(h for h in common if p_cls.get(h) not in l_cls)
        protected = numpy.zeros(rt.shape, dtype=bool)
        if covalent and titr_parents:
            parent_set = set(titr_parents)
            for p, r, a in covalent:
                if a in parent_set and 0 <= p < rt.shape[0] and 0 <= r < rt.shape[1]:
                    protected[p, r] = True
        parent_present = (
            present[:, :, titr_parents].all(axis=-1)
            if titr_parents
            else numpy.ones(rt.shape, dtype=bool)
        )
        shared_present = (
            present[:, :, shared_h].all(axis=-1)
            if shared_h
            else numpy.ones(rt.shape, dtype=bool)
        )
        move = (
            in_cls
            & numpy.isin(out, expects)
            & cls_has_h
            & ~present[:, :, titr].any(axis=-1)
            & parent_present
            & shared_present
            & ~protected
        )
        out[move] = DEPROTONATED_VAR_IND

    if not metal_assignments:
        return out
    return _apply_metal_donor_variants(
        out, rt, has_h, classes, chemical_db, all_d, all_h, metal_assignments
    )


def _apply_metal_donor_variants(
    out, rt, has_h, classes, chemical_db, donates, hydrogens, metal_assignments
):
    deprotonating = {
        (t.element.upper(), t.oxidation_state)
        for t in chemical_db.atom_types
        if t.is_metal and t.deprotonates_donors
    }
    required = {}
    strips = {}
    for (pose, _), got in metal_assignments:
        metal = (got.element.upper(), got.oxidation_state)
        for res, atom in got.donor_atoms:
            if not bool(has_h[pose, res]):
                required.setdefault((pose, res), set()).add(atom)
                strips[(pose, res)] = (
                    strips.get((pose, res), False) or metal in deprotonating
                )
    for (pose, res), atoms in required.items():
        cls = int(rt[pose, res])
        current = int(out[pose, res])
        class_donors = donates.get(cls, {})
        class_hydrogens = hydrogens.get(cls, {})
        if current in class_donors and atoms <= class_donors[current]:
            continue
        options = sorted(v for v, can in class_donors.items() if atoms <= can)
        if not strips[(pose, res)] and current in class_hydrogens:
            n_current = len(class_hydrogens[current])
            options = [
                v for v in options if len(class_hydrogens.get(v, ())) >= n_current
            ]
        if not options:
            logger.warning(
                "%s %d coordinates through atoms no form open to its metal can donate",
                classes[cls],
                res,
            )
            continue
        out[pose, res] = options[0]
    return out
