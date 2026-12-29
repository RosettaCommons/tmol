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

from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.chemical.patching import PatchedChemicalDatabase
from tmol_core.database.context import ParameterDatabase
from tmol_core.chemical import AtomType, RawResidueType, _l_base_name
from tmol_core.database.cartbonded import (
    AngleGroup,
    CartRes,
    ConnectionCartRes,
    LengthGroup,
)
from tmol_core.io.canonical_ordering import (
    CanonicalOrdering,
    PolymerConnectionIndices,
)
from tmol_core.ligand import _metal_deprotonation as _metal_dep
from tmol_core.ligand._chemistry_tables import _get_hbond_properties
from tmol_core.ligand._metal_deprotonation import _metal_deprotonation_charges
from tmol_core.weak_identity_cache import WeakIdentityLRU

_INJECT_ADDITIONS_CACHE = WeakIdentityLRU(capacity=32)
_TERMINUS_REF_CACHE = WeakIdentityLRU(capacity=16)
_PRIVATE_CO_CACHE = WeakIdentityLRU(capacity=32)
_INJECT_UNCHANGED = object()
_CHARGE_DEFAULTS = {
    name: getattr(_metal_dep, name)
    for name in (
        "mmff94_charges",
        "_eem_partial_charges",
        "_deprotonated_charges",
        "_metal_deprotonation_charges",
    )
}
_DEFAULT_METAL_DEPROTONATION_CHARGES = _metal_deprotonation_charges

logger = logging.getLogger(__name__)

GENERATED_LENGTH_K = 300.0
GENERATED_ANGLE_K = 80.0


def _build_cartbonded_params(
    residue_type: RawResidueType,
    coords: dict[str, np.ndarray] | None = None,
    *,
    covalent_radii: dict[str, float] | None = None,
) -> CartRes:
    """Measure the full bond graph, including closures, from supplied or ideal coords."""
    xyz = full_ideal_coords(residue_type) if coords is None else coords

    def _invalid(measurement):
        raise ValueError(
            f"{residue_type.name}: implausible reference {measurement}. "
            "Check the bond table and supply a trusted reference conformer. "
            'For MOL2 inputs, geometry="optimize" relaxes the reference '
            "independently of charge selection."
        )

    neighbors: dict[str, dict[str, float]] = {}
    lengths = []
    for a, b, *_ in residue_type.bonds:
        if b in neighbors.get(a, ()):
            continue
        distance = float(np.linalg.norm(xyz[a] - xyz[b]))
        valid = (
            0 < distance < math.inf
            if covalent_radii is None
            else 0.5 * (s := covalent_radii[a] + covalent_radii[b])
            <= distance
            <= 1.5 * s
        )
        if not valid:
            _invalid(f"bond {a}-{b} ({distance:.3f} Å)")
        lengths.append(LengthGroup(atm1=a, atm2=b, x0=distance, K=GENERATED_LENGTH_K))
        neighbors.setdefault(a, {})[b] = neighbors.setdefault(b, {})[a] = distance

    angles = []
    for center, adjacent in neighbors.items():
        for (a, left), (b, right) in combinations(adjacent.items(), 2):
            dot = float(np.dot(xyz[a] - xyz[center], xyz[b] - xyz[center]))
            angle = math.acos(max(-1.0, min(1.0, dot / (left * right))))
            if angle == 0 or (covalent_radii is not None and angle < math.radians(40)):
                _invalid(f"angle {a}-{center}-{b} ({math.degrees(angle):.1f}°)")
            angles.append(
                AngleGroup(atm1=a, atm2=center, atm3=b, x0=angle, K=GENERATED_ANGLE_K)
            )

    return CartRes(tuple(lengths), tuple(angles), (), (), ())


def _collect_new_atom_types(
    chem_db: PatchedChemicalDatabase,
    residue_type: RawResidueType,
    atom_type_elements: Optional[dict[str, str]] = None,
    *,
    strict_atom_types: bool = False,
) -> list[AtomType]:
    """Resolve missing residue atom types and their hydrogen-bond properties."""
    return _collect_new_atom_types_from_sources(
        chem_db,
        ((residue_type.atoms, f"residue {residue_type.name}"),),
        atom_type_elements,
        strict_atom_types=strict_atom_types,
    )


def _collect_new_atom_types_from_sources(
    chem_db, atom_sources, atom_type_elements=None, *, strict_atom_types=False
):
    """Collect types once across sources, including atoms introduced by patches."""
    existing = {at.name for at in chem_db.atom_types}
    needed: dict[str, str] = {}
    for atoms, source in atom_sources:
        for atom in atoms:
            if atom.atom_type not in existing:
                needed.setdefault(atom.atom_type, source)
    if not needed:
        return []
    hbond_properties = _get_hbond_properties()
    elements = atom_type_elements or {}
    result = []
    for name, source in needed.items():
        props = hbond_properties.get(name, {})
        if (element := elements.get(name)) is None:
            if strict_atom_types:
                raise ValueError(
                    f"Unknown element mapping for atom type '{name}' while "
                    f"registering {source}"
                )
            element = "H" if props.get("is_polarh") or name.startswith("H") else "C"
        result.append(AtomType(name=name, element=element, **props))
    return result


@dataclass(frozen=True)
class LigandPreparation:
    """One residue prepared from a molecule or loaded from a .tmol file.

    Both paths use `_inject_ligand_preparations` for database registration.
    The first preparation carries shared patches and bundle metadata.
    """

    residue_type: RawResidueType
    partial_charges: dict[str, float]
    cartbonded_params: CartRes
    # Legacy files may omit this map. Strict injection rejects unknown types.
    atom_type_elements: Optional[dict[str, str]] = None
    adds_patches: tuple = ()
    # {variant residue name: {atom: charge}} for those patches
    variant_partial_charges: Optional[dict[str, dict[str, float]]] = None
    connection_params: tuple[ConnectionCartRes, ...] = ()
    # Complete CartRes replacements for other exact residue/variant names.
    additional_cartbonded_params: Optional[dict[str, CartRes]] = None
    # Explicit exact-name replacement, guarded by the original residue,
    # effective charges, and bonded-record digest. Ordinary additions omit it.
    baseline_sha256: Optional[str] = None


def _applied_patch(chemdb, base, variant):
    """Break display-name ties by the largest matching set of added atoms."""
    present = {a.name for a in variant.atoms}
    suffixes = set(variant.name[len(base.name) + 1 :].split(":"))
    best, size = None, -1
    for patch in chemdb.variants:
        if patch.display_name in suffixes and patch.applies_to.matches(base):
            names = {a.name for a in patch.add_atoms}
            if names <= present and len(names) > size:
                best, size = patch, len(names)
    return best


def _terminus_reference_table(param_db, chemdb):
    by_name, charges, references = {r.name: r for r in chemdb.residues}, {}, {}
    for entry in param_db.scoring.elec.atom_charge_parameters:
        charges.setdefault(str(entry.res), {})[str(entry.atom)] = entry.charge
    for name, restype in by_name.items():
        base_name, _, suffix = name.partition(":")
        if (
            suffix
            and base_name in by_name
            and name in charges
            and (patch := _applied_patch(chemdb, by_name[base_name], restype))
            is not None
        ):
            references.setdefault((suffix, patch.name), name)
    return by_name, charges, references


def _unique_preparations(preparations):
    """One complete definition per name; shared metadata stays on its sources."""
    unique = {}
    fields = ("residue_type", "partial_charges", "cartbonded_params", "baseline_sha256")
    for prep in preparations:
        name = prep.residue_type.name
        if (prev := unique.get(name)) is None:
            unique[name] = prep
        elif any(getattr(prev, f) != getattr(prep, f) for f in fields):
            raise ValueError(f"Conflicting residue preparations: {name}")
    return list(unique.values())


def _merge_named_parameters(pairs, kind):
    merged = {}
    for name, value in pairs:
        if name in merged and merged[name] != value:
            raise ValueError(f"Conflicting {kind}: {name}")
        merged[name] = value
    return merged


def _merge_partial_charges(mappings):
    return _charges_from_rows(
        (res, atom, charge)
        for m in mappings
        for res, charges in m.items()
        for atom, charge in charges.items()
    )


def _charges_from_rows(rows):
    """Stream named charges into one map, rejecting conflicting duplicates."""
    merged = {}
    for res, atom, charge in rows:
        charges = merged.setdefault(res, {})
        if atom in charges and charges[atom] != charge:
            raise ValueError(f"Conflicting partial charges: {(res, atom)}")
        charges[atom] = charge
    return merged


def _validate_atom_type_elements(mapping):
    if not isinstance(mapping, dict) or any(
        not isinstance(k, str) or not k or not isinstance(v, str) or not v
        for k, v in mapping.items()
    ):
        raise ValueError(
            "atom_type_elements must map nonempty type names to element strings"
        )
    return mapping


def _batch_atom_type_elements(preparations, chemical=None):
    elements = _merge_named_parameters(
        (
            item
            for p in preparations
            if p.atom_type_elements is not None
            for item in _validate_atom_type_elements(p.atom_type_elements).items()
        ),
        "atom type elements",
    )
    if elements and chemical is not None:
        for at in chemical.atom_types:
            if (name := at.name) in elements and elements[name] != at.element:
                raise ValueError(f"Atom type element disagrees with database: {name}")
    return elements


def _additional_cartbonded_params(preparations):
    """Collect shared records, rejecting contradictory definitions in one bundle."""
    own = {
        p.residue_type.name: p.cartbonded_params
        for p in preparations
        if p.baseline_sha256 is None
    }
    extra = {}
    for prep in preparations:
        for name, params in (prep.additional_cartbonded_params or {}).items():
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
    """Register a batch without modifying the input database.

    Existing bases still contribute patches, charges and connections. A baseline
    digest guards exact replacements. Identical bundles reuse the database.
    Strict mode requires explicit element mappings for unknown atom types.
    """
    replacements = [p for p in preparations if p.baseline_sha256 is not None]
    if not replacements:
        return _inject_additions(param_db, preparations, strict_atom_types)

    from tmol_core.ligand._parameter_replacements import (
        _install_replacements,
        _validate_replacements,
    )

    # Check existing targets before any bundle metadata can reset their charges.
    _validate_replacements(param_db, replacements, allow_missing=True)
    # Conflicting source metadata is invalid even when an installed target
    # makes that metadata unnecessary for this particular database.
    _merge_partial_charges(p.variant_partial_charges or {} for p in preparations)
    _additional_cartbonded_params(preparations)
    protected = {p.residue_type.name for p in replacements} & {
        r.name for r in param_db.chemical.residues
    }

    def drop(mapping):
        return {n: v for n, v in (mapping or {}).items() if n not in protected} or None

    additions = [
        replace(
            p,
            variant_partial_charges=drop(p.variant_partial_charges),
            additional_cartbonded_params=drop(p.additional_cartbonded_params),
            connection_params=(),
        )
        for p in preparations
    ]
    extended = _inject_additions(param_db, additions, strict_atom_types)
    atom_types = _collect_new_atom_types_from_sources(
        extended.chemical,
        (
            (p.residue_type.atoms, f"residue {p.residue_type.name}")
            for p in replacements
        ),
        _batch_atom_type_elements(preparations, extended.chemical),
        strict_atom_types=strict_atom_types,
    )
    return _install_replacements(
        extended,
        replacements,
        tuple(dict.fromkeys(row for p in preparations for row in p.connection_params)),
        atom_types=atom_types or None,
    )


def _charge_models_patched() -> bool:
    if _metal_deprotonation_charges is not _DEFAULT_METAL_DEPROTONATION_CHARGES or any(
        getattr(_metal_dep, k) is not v for k, v in _CHARGE_DEFAULTS.items()
    ):
        return True
    module = "tmol_core.ligand._rdkit_backend"
    if (backend := sys.modules.get(module)) is None:
        return False
    return any(
        getattr(fn := getattr(backend, a, None), "__module__", None) != module
        or getattr(fn, "__qualname__", None) != a
        for a in (
            "mmff94_charges",
            "_mmff94_partial_charges",
            "_partial_charges",
            "_eem_partial_charges",
        )
    )


def _inject_additions_uncached(param_db, preparations, strict_atom_types):
    from tmol_core.database.context import _inject_residue_params

    unique = _unique_preparations(p for p in preparations if p.baseline_sha256 is None)
    elements = _batch_atom_type_elements(preparations, param_db.chemical)
    existing_names = {r.name for r in param_db.chemical.residues}
    new_preps = [p for p in unique if p.residue_type.name not in existing_names]
    known, variants = None, []
    for variant in chain.from_iterable(p.adds_patches for p in preparations):
        if known is None:
            known = {v.name: v for v in param_db.chemical.variants}
        if variant.name not in known:
            known[variant.name] = variant
            variants.append(variant)
        elif variant != known[variant.name]:
            raise ValueError(f"Conflicting patch definition: {variant.name}")
    extra_charges = {}
    if shared := _merge_partial_charges(
        p.variant_partial_charges or {} for p in preparations
    ):
        from tmol_core.ligand._parameter_replacements import _atom_charge_index

        old_charges = _atom_charge_index(param_db)
        extra_charges = {
            name: ch
            for name, map_ in shared.items()
            if (
                ch := {a: q for a, q in map_.items() if old_charges.get((name, a)) != q}
            )
        }
    cart = param_db.scoring.cartbonded
    if any(p.connection_params for p in preparations):
        existing_conns = set(cart.connection_params)
        connections = tuple(
            dict.fromkeys(
                row
                for p in preparations
                for row in p.connection_params
                if row not in existing_conns
            )
        )
        del existing_conns
    else:
        connections = ()
    additional_cart = {
        name: params
        for name, params in _additional_cartbonded_params(preparations).items()
        if cart.residue_params.get(name) != params
    }
    if not any((new_preps, variants, extra_charges, connections, additional_cart)):
        return param_db
    new_atom_types = _collect_new_atom_types_from_sources(
        param_db.chemical,
        chain(
            (
                (p.residue_type.atoms, f"residue {p.residue_type.name}")
                for p in new_preps
            ),
            ((chain(v.add_atoms, v.modify_atoms), f"patch {v.name}") for v in variants),
        ),
        elements,
        strict_atom_types=strict_atom_types,
    )
    residues = [p.residue_type for p in new_preps]
    for r in residues:
        logger.info(
            "Registering ligand %s (%d atoms, %d bonds)",
            r.name,
            len(r.atoms),
            len(r.bonds),
        )
    charges = (
        _charges_with_termini(
            param_db, new_preps, (*param_db.chemical.atom_types, *new_atom_types)
        )
        if new_preps
        else {}
    )
    for name, delta in extra_charges.items():
        charges[name] = {**charges.get(name, {}), **delta}
    return _inject_residue_params(
        param_db,
        residue_types=residues,
        atom_types=new_atom_types or None,
        variants=variants or None,
        partial_charges=charges,
        cartbonded_params={
            **{p.residue_type.name: p.cartbonded_params for p in new_preps},
            **additional_cart,
        },
        connection_params=connections,
    )


def _inject_additions(param_db, preparations, strict_atom_types):
    if not preparations:
        return param_db
    preparations = tuple(preparations)
    digest = None
    if not _charge_models_patched():
        try:
            digest = hashlib.sha256(
                pickle.dumps(preparations, protocol=pickle.HIGHEST_PROTOCOL)
            ).digest()
        except Exception:
            pass
    if digest is None:
        return _inject_additions_uncached(param_db, preparations, strict_atom_types)
    result = _INJECT_ADDITIONS_CACHE.get_or_create(
        param_db,
        (digest, bool(strict_atom_types)),
        lambda: (
            _INJECT_UNCHANGED
            if (
                b := _inject_additions_uncached(
                    param_db, preparations, strict_atom_types
                )
            )
            is param_db
            else b
        ),
    )
    return param_db if result is _INJECT_UNCHANGED else result


def _charges_with_termini(param_db, preps, atom_types) -> dict:
    """Each preparation's charges, plus the deltas its variants need."""
    extra_variants = [v for p in preps for v in p.adds_patches]
    all_variants = (*param_db.chemical.variants, *extra_variants)
    matchable = [
        p.residue_type
        for p in preps
        if any(v.applies_to.matches(p.residue_type) for v in all_variants)
    ]
    if matchable:
        patched = param_db.chemical.with_added_residues(
            matchable, atom_types=atom_types, variants=extra_variants or None
        )
        new_forms = patched.residues[len(param_db.chemical.residues) :]
        table = (
            _TERMINUS_REF_CACHE.get_or_create(
                param_db,
                (),
                lambda: _terminus_reference_table(param_db, param_db.chemical),
            )
            if patched.variants == param_db.chemical.variants
            else None
        )
        by_name, ref_table, references = (
            table
            if table is not None and not any(r.name in table[1] for r in new_forms)
            else _terminus_reference_table(param_db, patched)
        )
    matchable_names = {r.name for r in matchable}

    def removed_atom(base, var):
        kept = {c.name for c in var.connections}
        return next((c.atom for c in base.connections if c.name not in kept), None)

    charges = {}
    for prep in preps:
        r, partial = prep.residue_type, prep.partial_charges
        charges[r.name] = partial
        if r.name in matchable_names:
            prefix = f"{r.name}:"
            for restype in new_forms:
                name = restype.name
                if (
                    not name.startswith(prefix)
                    or len(name) == len(prefix)
                    or (patch := _applied_patch(patched, r, restype)) is None
                    or (ref := references.get((name[len(prefix) :], patch.name)))
                    is None
                ):
                    continue
                ref_charges = ref_table[ref]
                delta = {
                    a.name: ref_charges[a.name]
                    for a in (*patch.add_atoms, *patch.modify_atoms)
                    if a.name in ref_charges
                }
                atom_name = removed_atom(r, restype)
                ref_atom = removed_atom(by_name[ref.partition(":")[0]], by_name[ref])
                if atom_name is not None and ref_atom in ref_charges:
                    delta[atom_name] = ref_charges[ref_atom]
                if delta:
                    charges[name] = delta
        charges.update(_metal_deprotonation_charges(r, atom_types, partial))
        charges.update(prep.variant_partial_charges or {})
    return charges


_NESTED_ORDERING_TABLES = (
    "restypes_ordered_atom_names restypes_atom_elements restypes_atom_index_mapping"
).split()
_FLAT_ORDERING_TABLES = (
    "restypes_mainchain_atoms restypes_required_mainchain_atoms "
    "restypes_default_termini_mapping termini_patch_added_atoms termini_only_atoms "
    "termini_only_atoms_by_class restypes_virtual_atoms"
).split()
_ORDERING_TABLES = (*_NESTED_ORDERING_TABLES, *_FLAT_ORDERING_TABLES)
_COPY_FIELDS = (
    *_FLAT_ORDERING_TABLES,
    "restype_io_equiv_classes",
    "down_termini_patches",
    "up_termini_patches",
    "name3_aliases",
)


def _private_canonical_ordering(chemdb) -> CanonicalOrdering:
    return _PRIVATE_CO_CACHE.get_or_create(
        chemdb,
        (),
        lambda: _extend_canonical_ordering(chemdb)
        or CanonicalOrdering._build_from_chemdb(chemdb),
    )


def _extend_canonical_ordering(chemdb) -> CanonicalOrdering | None:
    """Extend a parent CanonicalOrdering when only new residue classes were appended."""
    parent = ref() if (ref := getattr(chemdb, "_parent_db", None)) is not None else None
    prefix_len = getattr(chemdb, "_prefix_len", 0)
    if (
        parent is None
        or not 0 < prefix_len <= len(chemdb.residues)
        or prefix_len != len(parent.residues)
        or chemdb.variants != parent.variants
        or chemdb.name3_aliases != parent.name3_aliases
    ):
        return None
    p_types, c_types = parent.atom_types, chemdb.atom_types
    if c_types is not p_types:
        n = len(p_types)
        if (
            len(c_types) < n
            or tuple(c_types[:n]) != tuple(p_types)
            or (
                len(c_types) > n
                and not {a.name for a in p_types}.isdisjoint(
                    a.name for a in c_types[n:]
                )
            )
        ):
            return None
    added, parent_co = chemdb.residues[prefix_len:], _private_canonical_ordering(parent)
    if not added:
        return parent_co
    display = next(iter(parent_co.termini_patch_added_atoms), (None, None))[1]
    if any(
        rt.name3 != rt.io_equiv_class
        or rt.name3 in parent_co.restypes_ordered_atom_names
        or rt.io_equiv_class in parent_co.restypes_mainchain_atoms
        or (rt.base_name, display) in parent_co.termini_patch_added_atoms
        or _l_base_name(rt) in ("CYS", "CYD", "HIS", "HIS_D", "HIS_POS")
        for rt in added
    ):
        return None
    delta = CanonicalOrdering._build_from_chemdb(evolve(chemdb, residues=added))
    classes = [*parent_co.restype_io_equiv_classes, *delta.restype_io_equiv_classes]
    p_ports, d_ports = parent_co.polymer_conn_inds, delta.polymer_conn_inds
    return evolve(
        parent_co,
        **{k: getattr(parent_co, k) | getattr(delta, k) for k in _ORDERING_TABLES},
        max_n_canonical_atoms=max(
            parent_co.max_n_canonical_atoms, delta.max_n_canonical_atoms
        ),
        restype_io_equiv_classes=classes,
        name3_aliases={
            a.name3: a.read_as for a in chemdb.name3_aliases if a.read_as in classes
        },
        polymer_conn_inds=PolymerConnectionIndices(
            p_ports.down_atom_for_co_restype + d_ports.down_atom_for_co_restype,
            p_ports.up_atom_for_co_restype + d_ports.up_atom_for_co_restype,
        ),
    )


def _rebuild_canonical_ordering(
    param_db: ParameterDatabase,
) -> CanonicalOrdering:
    """Build a new CanonicalOrdering from a (possibly extended) ParameterDatabase."""
    co = _private_canonical_ordering(param_db.chemical)
    return evolve(
        co,
        **{k: getattr(co, k).copy() for k in _COPY_FIELDS},
        **{
            k: {name: value.copy() for name, value in getattr(co, k).items()}
            for k in _NESTED_ORDERING_TABLES
        },
    )
