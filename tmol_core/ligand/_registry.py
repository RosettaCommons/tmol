"""Register prepared ligand residues and scoring parameters."""

import hashlib
import logging
import math
import pickle
import sys
from dataclasses import dataclass, replace
from itertools import chain, combinations
from typing import Optional

from attr import evolve
import numpy as np

from tmol_core.chemical import AtomType, RawResidueType, _l_base_name
from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.chemical.patching import PatchedChemicalDatabase
from tmol_core.database.cartbonded import (
    AngleGroup,
    CartRes,
    ConnectionCartRes,
    ImproperGroup,
    LengthGroup,
)
from tmol_core.database.context import ParameterDatabase
from tmol_core.io.canonical_ordering import CanonicalOrdering, PolymerConnectionIndices
from tmol_core.ligand import _metal_deprotonation as _metal_dep
from tmol_core.ligand._chemistry_tables import _get_hbond_properties
from tmol_core.ligand._metal_deprotonation import _metal_deprotonation_charges
from tmol_core.weak_identity_cache import WeakIdentityLRU

_INJECT_ADDITIONS_CACHE = WeakIdentityLRU(capacity=32)
_TERMINUS_REF_CACHE = WeakIdentityLRU(capacity=16)
_PRIVATE_CO_CACHE = WeakIdentityLRU(capacity=32)
_INJECT_UNCHANGED = object()
_CHARGE_DEFAULTS = {
    n: getattr(_metal_dep, n)
    for n in "mmff94_charges _eem_partial_charges _deprotonated_charges _metal_deprotonation_charges".split()
}
_DEFAULT_METAL_DEPROTONATION_CHARGES = _metal_deprotonation_charges

logger = logging.getLogger(__name__)
GENERATED_LENGTH_K, GENERATED_ANGLE_K = 300.0, 80.0
GENERATED_PLANAR_IMPROPER_K, GENERATED_CHIRAL_IMPROPER_K = 20.0, 40.0
_PLANAR_BOND_ORDERS = frozenset(("DOUBLE", "AROMATIC"))
_PLANAR_SIN_TOL = math.sin(math.radians(15.0))
_CHIRAL_SIN_TOL = math.sin(math.radians(20.0))


def _improper_dihedral(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray
) -> float | None:
    """Dihedral of (p0, p1, p2, p3) matching cartbonded potentials.hh."""
    f = p0 - p1
    g = p1 - p2
    h = p3 - p2
    a = np.cross(f, g)
    b = np.cross(h, g)
    gn = float(np.linalg.norm(g))
    if gn < 1e-8 or float(np.dot(a, a)) < 1e-12 or float(np.dot(b, b)) < 1e-12:
        return None
    return math.atan2(float(-np.dot(g / gn, np.cross(a, b))), float(np.dot(a, b)))


def _build_cartbonded_params(
    residue_type: RawResidueType,
    coords: dict[str, np.ndarray] | None = None,
    *,
    covalent_radii: dict[str, float] | None = None,
    chiral_atoms: dict[str, tuple[str, str, str]] | None = None,
) -> CartRes:
    """Measure the full bond graph, including closures, from supplied or ideal coords."""
    xyz = full_ideal_coords(residue_type) if coords is None else coords

    def _invalid(msg):
        raise ValueError(
            f"{residue_type.name}: implausible reference {msg}. "
            "Check the bond table and supply a trusted reference conformer. "
            'For MOL2 inputs, geometry="optimize" relaxes the reference '
            "independently of charge selection."
        )

    nbs, lengths, angles, planar_centers = {}, [], [], set()
    for bond in residue_type.bonds:
        a, b = bond[0], bond[1]
        b_order = str(bond[2]).upper() if len(bond) > 2 else "SINGLE"
        if b_order in _PLANAR_BOND_ORDERS:
            planar_centers.add(a)
            planar_centers.add(b)
        if b in nbs.get(a, ()):
            continue
        d = float(np.linalg.norm(xyz[a] - xyz[b]))
        ok = (
            0 < d < math.inf
            if covalent_radii is None
            else 0.5 * (s := covalent_radii[a] + covalent_radii[b]) <= d <= 1.5 * s
        )
        if not ok:
            _invalid(f"bond {a}-{b} ({d:.3f} Å)")
        lengths.append(LengthGroup(a, b, d, GENERATED_LENGTH_K))
        nbs.setdefault(a, {})[b] = nbs.setdefault(b, {})[a] = d
    impropers = []
    for ctr, adj in nbs.items():
        for (a, la), (b, lb) in combinations(adj.items(), 2):
            dot = float(np.dot(xyz[a] - xyz[ctr], xyz[b] - xyz[ctr]))
            ang = math.acos(max(-1.0, min(1.0, dot / (la * lb))))
            if ang == 0 or (covalent_radii is not None and ang < math.radians(40)):
                _invalid(f"angle {a}-{ctr}-{b} ({math.degrees(ang):.1f}°)")
            angles.append(AngleGroup(a, ctr, b, ang, GENERATED_ANGLE_K))
        planar = len(adj) == 3 and ctr in planar_centers
        if planar:
            a, b, c = sorted(adj)
        elif chiral_atoms and len(adj) == 4 and (nbrs := chiral_atoms.get(ctr)):
            a, b, c = nbrs
            if not all(n in adj for n in nbrs):
                continue
        else:
            continue
        # Native lookup also matches proper paths in either direction.
        # Swap the endpoints first to preserve the dihedral's magnitude.
        if a in nbs[b]:
            if c not in nbs[b]:
                a, c = c, a
            elif c not in nbs[a]:
                b, c = c, b
        multiplicity = 1 + int(a in nbs[b])
        theta = _improper_dihedral(xyz[a], xyz[b], xyz[ctr], xyz[c])
        if theta is None:
            continue
        if planar and abs(math.sin(theta)) < _PLANAR_SIN_TOL:
            impropers.append(
                ImproperGroup(
                    a,
                    b,
                    ctr,
                    c,
                    k2=GENERATED_PLANAR_IMPROPER_K / multiplicity,
                    phi2=math.pi,
                )
            )
        elif not planar and abs(math.sin(theta)) > _CHIRAL_SIN_TOL:
            impropers.append(
                ImproperGroup(
                    a,
                    b,
                    ctr,
                    c,
                    k1=GENERATED_CHIRAL_IMPROPER_K / multiplicity,
                    phi1=theta + math.pi,
                )
            )
    return CartRes(tuple(lengths), tuple(angles), (), tuple(impropers), ())


def _collect_new_atom_types(
    chem_db: PatchedChemicalDatabase,
    residue_type: RawResidueType,
    atom_type_elements: Optional[dict[str, str]] = None,
    *,
    strict_atom_types: bool = False,
) -> list[AtomType]:
    """Resolve missing residue atom types and their hydrogen-bond properties."""
    src = ((residue_type.atoms, f"residue {residue_type.name}"),)
    return _new_atom_types(chem_db, src, atom_type_elements, strict_atom_types)


def _new_atom_types(chem_db, atom_sources, atom_type_elements=None, strict=False):
    existing = {at.name for at in chem_db.atom_types}
    needed: dict[str, str] = {}
    for atoms, src in atom_sources:
        for a in atoms:
            if a.atom_type not in existing:
                needed.setdefault(a.atom_type, src)
    if not needed:
        return []
    hb, els, out = _get_hbond_properties(), atom_type_elements or {}, []
    for name, src in needed.items():
        props = hb.get(name, {})
        if (el := els.get(name)) is None:
            if strict:
                raise ValueError(
                    f"Unknown element mapping for atom type '{name}' while registering {src}"
                )
            el = "H" if props.get("is_polarh") or name.startswith("H") else "C"
        out.append(AtomType(name=name, element=el, **props))
    return out


@dataclass(frozen=True)
class LigandPreparation:
    """One residue prepared from a molecule or loaded from a .tmol file."""

    residue_type: RawResidueType
    partial_charges: dict[str, float]
    cartbonded_params: CartRes
    atom_type_elements: Optional[dict[str, str]] = None
    adds_patches: tuple = ()
    variant_partial_charges: Optional[dict[str, dict[str, float]]] = None
    connection_params: tuple[ConnectionCartRes, ...] = ()
    additional_cartbonded_params: Optional[dict[str, CartRes]] = None
    baseline_sha256: Optional[str] = None


def _applied_patch(chemdb, base, variant):
    """Break display-name ties by the largest matching set of added atoms."""
    present = {a.name for a in variant.atoms}
    suffixes = set(variant.name[len(base.name) + 1 :].split(":"))
    cands = (
        p
        for p in chemdb.variants
        if p.display_name in suffixes
        and p.applies_to.matches(base)
        and {a.name for a in p.add_atoms} <= present
    )
    return max(cands, key=lambda p: len({a.name for a in p.add_atoms}), default=None)


def _terminus_reference_table(param_db, chemdb):
    by_name, charges, refs = {r.name: r for r in chemdb.residues}, {}, {}
    for e in param_db.scoring.elec.atom_charge_parameters:
        charges.setdefault(str(e.res), {})[str(e.atom)] = e.charge
    for name, rt in by_name.items():
        base, _, sfx = name.partition(":")
        if sfx and base in by_name and name in charges:
            if (p := _applied_patch(chemdb, by_name[base], rt)) is not None:
                refs.setdefault((sfx, p.name), name)
    return by_name, charges, refs


def _unique_preparations(preparations):
    """One complete definition per name; shared metadata stays on its sources."""
    flds = ("residue_type", "partial_charges", "cartbonded_params", "baseline_sha256")
    unique = {}
    for p in preparations:
        name = p.residue_type.name
        if (prev := unique.get(name)) is None:
            unique[name] = p
        elif any(getattr(prev, f) != getattr(p, f) for f in flds):
            raise ValueError(f"Conflicting residue preparations: {name}")
    return list(unique.values())


def _merge_named_parameters(pairs, kind):
    merged = {}
    for name, val in pairs:
        if name in merged and merged[name] != val:
            raise ValueError(f"Conflicting {kind}: {name}")
        merged[name] = val
    return merged


def _merge_partial_charges(mappings):
    rows = ((r, a, q) for m in mappings for r, qs in m.items() for a, q in qs.items())
    return _charges_from_rows(rows)


def _charges_from_rows(rows):
    """Stream named charges into one map, rejecting conflicting duplicates."""
    merged = {}
    for res, a, q in rows:
        qs = merged.setdefault(res, {})
        if a in qs and qs[a] != q:
            raise ValueError(f"Conflicting partial charges: {(res, a)}")
        qs[a] = q
    return merged


def _validate_atom_type_elements(mapping):
    bad = not isinstance(mapping, dict) or any(
        not (isinstance(k, str) and k and isinstance(v, str) and v)
        for k, v in mapping.items()
    )
    if bad:
        raise ValueError(
            "atom_type_elements must map nonempty type names to element strings"
        )
    return mapping


def _batch_atom_type_elements(preparations, chemical=None):
    pairs = (
        kv
        for p in preparations
        if p.atom_type_elements is not None
        for kv in _validate_atom_type_elements(p.atom_type_elements).items()
    )
    els = _merge_named_parameters(pairs, "atom type elements")
    if els and chemical is not None:
        for at in chemical.atom_types:
            if (n := at.name) in els and els[n] != at.element:
                raise ValueError(f"Atom type element disagrees with database: {n}")
    return els


def _additional_cartbonded_params(preparations):
    """Collect shared records, rejecting contradictory definitions in one bundle."""
    own = {
        p.residue_type.name: p.cartbonded_params
        for p in preparations
        if p.baseline_sha256 is None
    }
    extra = {}
    for p in preparations:
        for name, params in (p.additional_cartbonded_params or {}).items():
            prev = extra.get(name, own.get(name))
            if prev is not None and prev != params:
                raise ValueError(f"Conflicting bonded parameters: {name}")
            extra[name] = params
    return extra


def _inject_ligand_preparations(
    param_db: ParameterDatabase,
    preparations: list[LigandPreparation],
    *,
    strict_atom_types: bool = False,
) -> ParameterDatabase:
    """Register a batch without modifying the input database."""
    repls = [p for p in preparations if p.baseline_sha256 is not None]
    if not repls:
        return _inject_additions(param_db, preparations, strict_atom_types)

    from tmol_core.ligand._parameter_replacements import (
        _install_replacements,
        _validate_replacements,
    )

    _validate_replacements(param_db, repls, allow_missing=True)
    _merge_partial_charges(p.variant_partial_charges or {} for p in preparations)
    _additional_cartbonded_params(preparations)
    prot = {p.residue_type.name for p in repls} & {
        r.name for r in param_db.chemical.residues
    }

    def drop(m):
        return {n: v for n, v in (m or {}).items() if n not in prot} or None

    adds = [
        replace(
            p,
            variant_partial_charges=drop(p.variant_partial_charges),
            additional_cartbonded_params=drop(p.additional_cartbonded_params),
            connection_params=(),
        )
        for p in preparations
    ]
    ext = _inject_additions(param_db, adds, strict_atom_types)
    srcs = ((p.residue_type.atoms, f"residue {p.residue_type.name}") for p in repls)
    els = _batch_atom_type_elements(preparations, ext.chemical)
    atypes = _new_atom_types(ext.chemical, srcs, els, strict_atom_types)
    conns = tuple(dict.fromkeys(r for p in preparations for r in p.connection_params))
    return _install_replacements(ext, repls, conns, atom_types=atypes or None)


def _inject_additions_uncached(param_db, preparations, strict_atom_types):
    from tmol_core.database.context import _inject_residue_params

    unique = _unique_preparations(p for p in preparations if p.baseline_sha256 is None)
    els = _batch_atom_type_elements(preparations, param_db.chemical)
    existing = {r.name for r in param_db.chemical.residues}
    new_preps = [p for p in unique if p.residue_type.name not in existing]
    known, variants = None, []
    for v in chain.from_iterable(p.adds_patches for p in preparations):
        if known is None:
            known = {kv.name: kv for kv in param_db.chemical.variants}
        if v.name not in known:
            known[v.name] = v
            variants.append(v)
        elif v != known[v.name]:
            raise ValueError(f"Conflicting patch definition: {v.name}")
    extra_q = {}
    if shared := _merge_partial_charges(
        p.variant_partial_charges or {} for p in preparations
    ):
        from tmol_core.ligand._parameter_replacements import _atom_charge_index

        old_q = _atom_charge_index(param_db)
        extra_q = {
            n: ch
            for n, m in shared.items()
            if (ch := {a: q for a, q in m.items() if old_q.get((n, a)) != q})
        }
    cart, conns = param_db.scoring.cartbonded, ()
    if any(p.connection_params for p in preparations):
        seen_c = set(cart.connection_params)
        conns = tuple(
            dict.fromkeys(
                r for p in preparations for r in p.connection_params if r not in seen_c
            )
        )
    add_cart = {
        n: params
        for n, params in _additional_cartbonded_params(preparations).items()
        if cart.residue_params.get(n) != params
    }
    if not any((new_preps, variants, extra_q, conns, add_cart)):
        return param_db
    srcs = chain(
        ((p.residue_type.atoms, f"residue {p.residue_type.name}") for p in new_preps),
        ((chain(v.add_atoms, v.modify_atoms), f"patch {v.name}") for v in variants),
    )
    new_at = _new_atom_types(param_db.chemical, srcs, els, strict_atom_types)
    res = [p.residue_type for p in new_preps]
    for r in res:
        logger.info(
            "Registering ligand %s (%d atoms, %d bonds)",
            r.name,
            len(r.atoms),
            len(r.bonds),
        )
    all_at = (*param_db.chemical.atom_types, *new_at)
    charges = _charges_with_termini(param_db, new_preps, all_at) if new_preps else {}
    for n, delta in extra_q.items():
        charges[n] = {**charges.get(n, {}), **delta}
    cmap = {**{p.residue_type.name: p.cartbonded_params for p in new_preps}, **add_cart}
    return _inject_residue_params(
        param_db, res, new_at or None, charges, cmap, variants or None, conns
    )


def _inject_additions(param_db, preparations, strict_atom_types):
    if not preparations:
        return param_db
    preparations, digest = tuple(preparations), None
    mod = "tmol_core.ligand._rdkit_backend"
    be = sys.modules.get(mod)
    be_attrs = (
        "mmff94_charges _mmff94_partial_charges _partial_charges _eem_partial_charges"
    ).split()
    patched_be = be is not None and any(
        getattr(fn := getattr(be, a, None), "__module__", None) != mod
        or getattr(fn, "__qualname__", None) != a
        for a in be_attrs
    )
    patched = (
        _metal_deprotonation_charges is not _DEFAULT_METAL_DEPROTONATION_CHARGES
        or any(getattr(_metal_dep, k) is not v for k, v in _CHARGE_DEFAULTS.items())
        or patched_be
    )
    if not patched:
        try:
            blob = pickle.dumps(preparations, protocol=pickle.HIGHEST_PROTOCOL)
            digest = hashlib.sha256(blob).digest()
        except Exception:
            pass
    if digest is None:
        return _inject_additions_uncached(param_db, preparations, strict_atom_types)

    def build():
        b = _inject_additions_uncached(param_db, preparations, strict_atom_types)
        return _INJECT_UNCHANGED if b is param_db else b

    key = (digest, bool(strict_atom_types))
    res = _INJECT_ADDITIONS_CACHE.get_or_create(param_db, key, build)
    return param_db if res is _INJECT_UNCHANGED else res


def _charges_with_termini(param_db, preps, atom_types) -> dict:
    """Each preparation's charges, plus the deltas its variants need."""
    chem = param_db.chemical
    extra_v = [v for p in preps for v in p.adds_patches]
    all_v = (*chem.variants, *extra_v)
    matchable = [
        p.residue_type
        for p in preps
        if any(v.applies_to.matches(p.residue_type) for v in all_v)
    ]
    forms_by_base: dict[str, list] = {}
    if matchable:
        patched = chem.with_added_residues(
            matchable, atom_types=atom_types, variants=extra_v or None
        )
        new_forms = patched.residues[len(chem.residues) :]
        for rt in new_forms:
            base, sep, sfx = rt.name.partition(":")
            if sep and sfx:
                forms_by_base.setdefault(base, []).append((sfx, rt))
        tbl = (
            _TERMINUS_REF_CACHE.get_or_create(
                param_db, (), lambda: _terminus_reference_table(param_db, chem)
            )
            if patched.variants == chem.variants
            else None
        )
        ok_tbl = tbl is not None and not any(r.name in tbl[1] for r in new_forms)
        by_name, ref_tbl, refs = (
            tbl if ok_tbl else _terminus_reference_table(param_db, patched)
        )

    def removed_atom(base, var):
        kept = {c.name for c in var.connections}
        return next((c.atom for c in base.connections if c.name not in kept), None)

    charges = {}
    for prep in preps:
        r, partial = prep.residue_type, prep.partial_charges
        charges[r.name] = partial
        for sfx, rt in forms_by_base.get(r.name, ()):
            p = _applied_patch(patched, r, rt)
            if p is None or (ref := refs.get((sfx, p.name))) is None:
                continue
            ref_q = ref_tbl[ref]
            delta = {
                a.name: ref_q[a.name]
                for a in (*p.add_atoms, *p.modify_atoms)
                if a.name in ref_q
            }
            aname = removed_atom(r, rt)
            ref_a = removed_atom(by_name[ref.partition(":")[0]], by_name[ref])
            if aname is not None and ref_a in ref_q:
                delta[aname] = ref_q[ref_a]
            if delta:
                charges[rt.name] = delta
        charges.update(_metal_deprotonation_charges(r, atom_types, partial))
        charges.update(prep.variant_partial_charges or {})
    return charges


_NESTED_ORDERING_TABLES = tuple(
    "restypes_ordered_atom_names restypes_atom_elements restypes_atom_index_mapping".split()
)
_FLAT_ORDERING_TABLES = tuple(
    (
        "restypes_mainchain_atoms restypes_required_mainchain_atoms "
        "restypes_default_termini_mapping termini_patch_added_atoms termini_only_atoms "
        "termini_only_atoms_by_class restypes_virtual_atoms"
    ).split()
)
_ORDERING_TABLES = (*_NESTED_ORDERING_TABLES, *_FLAT_ORDERING_TABLES)
_COPY_FIELDS = (
    *_FLAT_ORDERING_TABLES,
    "restype_io_equiv_classes",
    "down_termini_patches",
    "up_termini_patches",
    "name3_aliases",
)
_SPECIAL_BASES = ("CYS", "CYD", "HIS", "HIS_D", "HIS_POS")


def _private_canonical_ordering(chemdb) -> CanonicalOrdering:
    return _PRIVATE_CO_CACHE.get_or_create(
        chemdb,
        (),
        lambda: _extend_canonical_ordering(chemdb)
        or CanonicalOrdering._build_from_chemdb(chemdb),
    )


def _extend_canonical_ordering(chemdb) -> CanonicalOrdering | None:
    """Extend a parent CanonicalOrdering when only new residue classes were appended."""
    ref = getattr(chemdb, "_parent_db", None)
    parent = ref() if ref is not None else None
    prefix = getattr(chemdb, "_prefix_len", 0)
    if (
        parent is None
        or not 0 < prefix <= len(chemdb.residues)
        or prefix != len(parent.residues)
        or chemdb.variants != parent.variants
        or chemdb.name3_aliases != parent.name3_aliases
    ):
        return None
    pt, ct = parent.atom_types, chemdb.atom_types
    if ct is not pt:
        n = len(pt)
        dup = len(ct) > n and not {a.name for a in pt}.isdisjoint(
            a.name for a in ct[n:]
        )
        if len(ct) < n or tuple(ct[:n]) != tuple(pt) or dup:
            return None
    added, p_co = chemdb.residues[prefix:], _private_canonical_ordering(parent)
    if not added:
        return p_co
    disp = next(iter(p_co.termini_patch_added_atoms), (None, None))[1]
    if any(
        rt.name3 != rt.io_equiv_class
        or rt.name3 in p_co.restypes_ordered_atom_names
        or rt.io_equiv_class in p_co.restypes_mainchain_atoms
        or (rt.base_name, disp) in p_co.termini_patch_added_atoms
        or _l_base_name(rt) in _SPECIAL_BASES
        for rt in added
    ):
        return None
    delta = CanonicalOrdering._build_from_chemdb(evolve(chemdb, residues=added))
    classes = [*p_co.restype_io_equiv_classes, *delta.restype_io_equiv_classes]
    pp, dp = p_co.polymer_conn_inds, delta.polymer_conn_inds
    aliases = {a.name3: a.read_as for a in chemdb.name3_aliases if a.read_as in classes}
    pci = PolymerConnectionIndices(
        pp.down_atom_for_co_restype + dp.down_atom_for_co_restype,
        pp.up_atom_for_co_restype + dp.up_atom_for_co_restype,
    )
    return evolve(
        p_co,
        **{k: getattr(p_co, k) | getattr(delta, k) for k in _ORDERING_TABLES},
        max_n_canonical_atoms=max(
            p_co.max_n_canonical_atoms, delta.max_n_canonical_atoms
        ),
        restype_io_equiv_classes=classes,
        name3_aliases=aliases,
        polymer_conn_inds=pci,
    )


def _rebuild_canonical_ordering(param_db: ParameterDatabase) -> CanonicalOrdering:
    """Build a new CanonicalOrdering from a (possibly extended) ParameterDatabase."""
    co = _private_canonical_ordering(param_db.chemical)
    nested = {
        k: {n: v.copy() for n, v in getattr(co, k).items()}
        for k in _NESTED_ORDERING_TABLES
    }
    return evolve(co, **{k: getattr(co, k).copy() for k in _COPY_FIELDS}, **nested)
