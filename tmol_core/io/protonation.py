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


def _res_snapshot(r):
    return (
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


def _map_variant_sets(mapping, ctor, keys=None):
    return {
        c: {v: ctor(s) for v, s in mapping[c].items()}
        for c in (mapping if keys is None else keys)
        if c in mapping
    }


def _build_all_variant_atoms(canonical_ordering, chemical_db):
    classes = canonical_ordering.restype_io_equiv_classes
    wanted = {cls: idx for idx, cls in enumerate(classes)}
    atom_index_map = canonical_ordering.restypes_atom_index_mapping
    at_snap = tuple(chemical_db.atom_types)
    elem_of = {at.name: at.element for at in at_snap}
    donor_types = frozenset(at.name for at in at_snap if at.is_metal_donor)
    parent: dict[int, dict[int, int]] = {}
    linked: dict[int, set[int]] = {}
    h_mut: dict[int, dict[int, set[int]]] = {}
    d_mut: dict[int, dict[int, set[int]]] = {}
    res_snap = tuple(_res_snapshot(r) for r in chemical_db.residues)
    for res, _, _, cls_name, *_ in res_snap:
        if (c := wanted.get(cls_name)) is None:
            continue
        v = _special_case_variant_index(res)
        index = atom_index_map[cls_name]
        c_linked = linked.setdefault(c, set())
        for x in res.connections:
            idx = index.get(x.atom)
            if idx is not None:
                c_linked.add(idx)
        element: dict[str, str] = {}
        collect_h = v <= DEPROTONATED_VAR_IND
        h_set = d_set = None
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
            if ea == "H" and eb is not None and eb != "H":
                p_map[index[a]] = index[b]
            elif eb == "H" and ea is not None and ea != "H":
                p_map[index[b]] = index[a]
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
        _map_variant_sets(h_mut, frozenset),
        _map_variant_sets(d_mut, frozenset),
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
            r is sr
            and r.name == sname
            and r.base_name == sbname
            and r.io_equiv_class == sio
            and r.properties.protonation.protonation_state == sprot
            and r.properties.polymer.sidechain_chirality == schir
            and r.metal_sites is smet
            and r.atoms is sat
            and r.bonds is sbnd
            and r.connections is scon
            for r, (
                sr,
                sname,
                sbname,
                sio,
                sprot,
                schir,
                smet,
                sat,
                sbnd,
                scon,
            ) in zip(residues, res_snap)
        )
        and all(
            atom_index_map.get(classes[c]) == map_snap.get(classes[c]) for c in present
        )
    )
    return entry if valid else _build_all_variant_atoms(canonical_ordering, chemical_db)


def variant_atoms(canonical_ordering, chemical_db, res_types):
    """Per present class and variant: hydrogen and metal-donor canonical atoms."""
    present = {int(c) for c in numpy.unique(res_types[res_types >= 0]).tolist()}
    all_h, all_d, all_p, all_l = _variant_atoms_entry(
        canonical_ordering, chemical_db, present
    )[:4]
    return (
        _map_variant_sets(all_h, set, present),
        _map_variant_sets(all_d, set, present),
        {c: dict(all_p.get(c, {})) for c in present},
        {c: set(all_l[c]) for c in present if c in all_l},
    )


def neutral_terminus_patches(canonical_ordering, chemical_db, res_types, variants):
    """The neutral amino terminus, for each base type of a class a residue asks it of."""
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
    """Framework-neutral host protonation & metal-donor variant selection."""
    rt = numpy.asarray(res_types)
    out = numpy.asarray(variants, dtype=numpy.int32).copy()
    present = numpy.asarray(atom_is_present, dtype=bool)
    classes = canonical_ordering.restype_io_equiv_classes
    present_cls = {int(c) for c in numpy.unique(rt[rt >= 0]).tolist()}
    all_h, all_d, all_p, all_l = _variant_atoms_entry(
        canonical_ordering, chemical_db, present_cls
    )[:4]

    covalent = set()
    if extra_bonds is not None and (bonds_np := numpy.asarray(extra_bonds)).size > 0:
        for p, r1, a1, r2, a2 in bonds_np.tolist():
            p_i = int(p)
            covalent.add((p_i, int(r1), int(a1)))
            covalent.add((p_i, int(r2), int(a2)))

    has_h = numpy.zeros(rt.shape, dtype=bool)
    for cls in present_cls:
        forms = all_h.get(cls)
        if not forms or not (all_h_idx := sorted(set().union(*forms.values()))):
            continue
        in_cls = rt == cls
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
        p_cls, l_cls = all_p.get(cls, {}), all_l.get(cls, ())
        titr_parents = sorted({p_cls[h] for h in titr if h in p_cls})
        shared_h = sorted(
            h
            for h in frozenset.intersection(*forms.values())
            if p_cls.get(h) not in l_cls
        )
        move = (
            in_cls
            & numpy.isin(out, expects)
            & cls_has_h
            & ~present[:, :, titr].any(axis=-1)
        )
        if titr_parents:
            move &= present[:, :, titr_parents].all(axis=-1)
            if covalent:
                parent_set = set(titr_parents)
                cov = numpy.zeros(rt.shape, dtype=bool)
                for p, r, a in covalent:
                    if (
                        a in parent_set
                        and 0 <= p < rt.shape[0]
                        and 0 <= r < rt.shape[1]
                    ):
                        cov[p, r] = True
                move &= ~cov
        if shared_h:
            move &= present[:, :, shared_h].all(axis=-1)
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
    required: dict[tuple[int, int], set[int]] = {}
    strips: dict[tuple[int, int], bool] = {}
    for (pose, _), got in metal_assignments:
        can_strip = (got.element.upper(), got.oxidation_state) in deprotonating
        for res, atom in got.donor_atoms:
            if not bool(has_h[pose, res]):
                required.setdefault((pose, res), set()).add(atom)
                strips[(pose, res)] = strips.get((pose, res), False) or can_strip
    for (pose, res), atoms in required.items():
        cls, current = int(rt[pose, res]), int(out[pose, res])
        class_donors = donates.get(cls, {})
        if current in class_donors and atoms <= class_donors[current]:
            continue
        options = sorted(v for v, can in class_donors.items() if atoms <= can)
        class_h = hydrogens.get(cls, {})
        if not strips[(pose, res)] and current in class_h:
            n_cur = len(class_h[current])
            options = [v for v in options if len(class_h.get(v, ())) >= n_cur]
        if not options:
            logger.warning(
                "%s %d coordinates through atoms no form open to its metal can donate",
                classes[cls],
                res,
            )
            continue
        out[pose, res] = options[0]
    return out
