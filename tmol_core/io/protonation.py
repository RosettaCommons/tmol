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

logger = logging.getLogger(__name__)


def variant_atoms(canonical_ordering, chemical_db, res_types):
    """Per present class and variant: hydrogen and metal-donor canonical atoms.

    Also each hydrogen's heavy parent and the connection atoms, per class.
    """
    classes = canonical_ordering.restype_io_equiv_classes
    present = {int(c) for c in numpy.unique(res_types[res_types >= 0]).tolist()}
    wanted = {classes[c]: c for c in present}
    atom_index_map = canonical_ordering.restypes_atom_index_mapping
    atom_types = {at.name: at for at in chemical_db.atom_types}
    elem_of = {name: at.element for name, at in atom_types.items()}
    donor_types = frozenset(
        name for name, at in atom_types.items() if at.is_metal_donor
    )
    hydrogens: dict[int, dict[int, set[int]]] = {}
    donates: dict[int, dict[int, set[int]]] = {}
    parent: dict[int, dict[int, int]] = {c: {} for c in present}
    linked: dict[int, set[int]] = {}
    for res in chemical_db.residues:
        c = wanted.get(res.io_equiv_class)
        if c is None:
            continue
        v = _special_case_variant_index(res)
        index = atom_index_map[res.io_equiv_class]
        l_set = linked.get(c)
        if l_set is None:
            l_set = linked[c] = set()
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
                    h_set = hydrogens.setdefault(c, {}).setdefault(v, set())
                h_set.add(idx)
            if atype in donor_types:
                if d_set is None:
                    d_set = donates.setdefault(c, {}).setdefault(v, set())
                d_set.add(idx)
        p_map = parent[c]
        for bond in res.bonds:
            a, b = bond[0], bond[1]
            ea = element.get(a)
            eb = element.get(b)
            if ea == "H":
                if eb is not None and eb != "H":
                    p_map[index[a]] = index[b]
            elif eb == "H" and ea is not None:
                p_map[index[b]] = index[a]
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
    hydrogens, donates, parent, linked = variant_atoms(
        canonical_ordering, chemical_db, rt
    )

    covalent = set()
    if extra_bonds is not None:
        bonds_np = numpy.asarray(extra_bonds)
        if bonds_np.size > 0:
            for p, r1, a1, r2, a2 in bonds_np.tolist():
                covalent.add((int(p), int(r1), int(a1)))
                covalent.add((int(p), int(r2), int(a2)))

    has_h = numpy.zeros(rt.shape, dtype=bool)
    for cls, forms in hydrogens.items():
        all_h = sorted(set().union(*forms.values()))
        if not all_h:
            continue
        in_cls = rt == cls
        if not in_cls.any():
            continue
        cls_has_h = present[:, :, all_h].any(axis=-1)
        has_h |= in_cls & cls_has_h
        if DEPROTONATED_VAR_IND not in forms:
            continue
        titr = sorted(
            set().union(*(h for v, h in forms.items() if v != DEPROTONATED_VAR_IND))
            - forms[DEPROTONATED_VAR_IND]
        )
        expects = [
            v for v, h in forms.items() if v != DEPROTONATED_VAR_IND and (h & set(titr))
        ]
        if not titr or not expects:
            continue
        titr_parents = sorted({parent[cls][h] for h in titr if h in parent[cls]})
        common = set.intersection(*map(set, forms.values()))
        shared_h = sorted(
            h for h in common if parent[cls].get(h) not in linked.get(cls, ())
        )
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
        out, rt, has_h, classes, chemical_db, donates, hydrogens, metal_assignments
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
