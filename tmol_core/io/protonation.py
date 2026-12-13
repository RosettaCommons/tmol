"""Protonation evidence and donor-form metadata for the shared native selector."""

import logging
from dataclasses import dataclass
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
    atom_type = {at.name: at for at in chemical_db.atom_types}
    hydrogens = {}
    donates = {}
    parent = {c: {} for c in present}
    linked = {}
    for res in chemical_db.residues:
        c = wanted.get(res.io_equiv_class)
        if c is None:
            continue
        v = _special_case_variant_index(res)
        index = canonical_ordering.restypes_atom_index_mapping[res.io_equiv_class]
        linked.setdefault(c, set()).update(
            index[x.atom] for x in res.connections if x.atom in index
        )
        element = {}
        for a in res.atoms:
            at = atom_type.get(a.atom_type)
            if a.name not in index or at is None:
                continue
            element[a.name] = at.element
            if at.element == "H" and v <= DEPROTONATED_VAR_IND:
                hydrogens.setdefault(c, {}).setdefault(v, set()).add(index[a.name])
            if at.is_metal_donor:
                donates.setdefault(c, {}).setdefault(v, set()).add(index[a.name])
        for a, b, *_ in res.bonds:
            for h, heavy in ((a, b), (b, a)):
                if element.get(h) == "H" and element.get(heavy, "H") != "H":
                    parent.setdefault(c, {})[index[h]] = index[heavy]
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


@dataclass(eq=False)
class ProtonationPlan:
    hydrogen: numpy.ndarray
    titratable: numpy.ndarray
    parents: numpy.ndarray
    shared: numpy.ndarray
    expecting: numpy.ndarray
    donates: numpy.ndarray

    @property
    def arrays(self):
        return (
            self.hydrogen,
            self.titratable,
            self.parents,
            self.shared,
            self.expecting,
            self.donates,
        )


_LAST_PLAN = None


def prepare_protonation_plan(canonical_ordering, chemical_db, residue_types):
    """Pack exact hydrogen evidence/variant rules; key caches by actual databases."""
    global _LAST_PLAN
    types = numpy.asarray(residue_types)
    present = tuple(numpy.unique(types[types >= 0]).tolist())
    if _LAST_PLAN is not None:
        co, db, classes, plan = _LAST_PLAN
        if co is canonical_ordering and db is chemical_db and classes == present:
            return plan
    hydrogens, donates, parent, linked = variant_atoms(
        canonical_ordering, chemical_db, types
    )
    ntypes = len(canonical_ordering.restype_io_equiv_classes)
    natoms = canonical_ordering.max_n_canonical_atoms
    nvariants = (
        max(
            (v for forms in donates.values() for v in forms),
            default=DEPROTONATED_VAR_IND,
        )
        + 1
    )
    hydrogen, titratable, parents, shared = (
        numpy.zeros((ntypes, natoms), bool) for _ in range(4)
    )
    expecting = numpy.zeros((ntypes, nvariants), bool)
    donors = numpy.zeros((ntypes, nvariants, natoms), bool)
    for cls, forms in donates.items():
        for variant, atoms in forms.items():
            donors[cls, variant, list(atoms)] = True
    for cls, forms in hydrogens.items():
        all_h = set().union(*forms.values())
        hydrogen[cls, list(all_h)] = True
        if DEPROTONATED_VAR_IND not in forms:
            continue
        titr = (
            set().union(*(h for v, h in forms.items() if v != DEPROTONATED_VAR_IND))
            - forms[DEPROTONATED_VAR_IND]
        )
        expects = [
            v for v, h in forms.items() if v != DEPROTONATED_VAR_IND and h & titr
        ]
        if not titr or not expects:
            continue
        # A hydrogen-bearing form need not have any donor atoms.
        if max(expects) >= nvariants:
            size = max(expects) + 1
            expecting = numpy.pad(expecting, ((0, 0), (0, size - nvariants)))
            donors = numpy.pad(donors, ((0, 0), (0, size - nvariants), (0, 0)))
            nvariants = size
        expecting[cls, expects] = True
        titratable[cls, list(titr)] = True
        parents[cls, list({parent[cls][h] for h in titr if h in parent[cls]})] = True
        common = set.intersection(*map(set, forms.values()))
        shared[
            cls, [h for h in common if parent[cls].get(h) not in linked.get(cls, ())]
        ] = True
    plan = ProtonationPlan(hydrogen, titratable, parents, shared, expecting, donors)
    _LAST_PLAN = canonical_ordering, chemical_db, present, plan
    return plan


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


def required_donor_rows(assignments):
    """Pose, residue and canonical atom for every assigned donor."""
    return numpy.asarray(
        [(p, r, a) for (p, _), got in assignments for r, a in got.donor_atoms],
        dtype=numpy.int64,
    ).reshape(-1, 3)


def protonation_is_identity(plan, residue_types, variants, present, required_rows):
    """Prove the native selector leaves variants unchanged, or require execution.

    This is conservative: incomplete hydrogen evidence and protected covalent
    parents may also yield identity, but still run the native decision policy.
    Required donors always run it, preserving unresolved-donor diagnostics.
    Inputs are host arrays already prepared for structure construction.
    """
    if len(required_rows):
        return False
    if not plan.expecting.any():
        return True
    types = numpy.asarray(residue_types)
    variants = numpy.asarray(variants)
    active = (types >= 0) & (types < plan.expecting.shape[0])
    active &= (variants >= 0) & (variants < plan.expecting.shape[1])
    t, v = types[active], variants[active]
    expecting = plan.expecting[t, v]
    if not expecting.any():
        return True
    t = t[expecting]
    evidence = numpy.asarray(present)[active][expecting]
    supplied_h = (evidence & plan.hydrogen[t]).any(axis=-1)
    supplied_titratable = (evidence & plan.titratable[t]).any(axis=-1)
    return not numpy.any(supplied_h & ~supplied_titratable)
