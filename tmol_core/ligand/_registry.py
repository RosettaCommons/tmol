"""Registration of dynamically created ligand residue types.

Extends tmol's ParameterDatabase with new residue types and their
scoring parameters built by the ligand preparation pipeline.
"""

import hashlib
import logging
import math
import pickle
import sys
from dataclasses import dataclass, replace
from itertools import chain, combinations
from typing import Optional

import numpy as np

from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.chemical.patching import PatchedChemicalDatabase
from tmol_core.database.context import ParameterDatabase
from tmol_core.chemical import (
    AtomType,
    RawResidueType,
    _l_base_name,
)
from tmol_core.database.cartbonded import (
    AngleGroup,
    CartRes,
    ConnectionCartRes,
    LengthGroup,
)
from tmol_core.io.canonical_ordering import (
    CanonicalOrdering,
    PolymerConnectionIndices,
    ordered_set,
)
from tmol_core.ligand import _metal_deprotonation as _metal_dep
from tmol_core.ligand._chemistry_tables import _get_hbond_properties
from tmol_core.ligand._metal_deprotonation import _metal_deprotonation_charges
from tmol_core.weak_identity_cache import WeakIdentityLRU

_INJECT_ADDITIONS_CACHE = WeakIdentityLRU(capacity=32)
_TERMINUS_REF_CACHE = WeakIdentityLRU(capacity=16)
_PRIVATE_CO_CACHE = WeakIdentityLRU(capacity=32)
_INJECT_UNCHANGED = object()
_DEFAULT_MMFF94_CHARGES = _metal_dep.mmff94_charges
_DEFAULT_EEM_PARTIAL_CHARGES = _metal_dep._eem_partial_charges
_DEFAULT_DEPROTONATED_CHARGES = _metal_dep._deprotonated_charges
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
    """Derive equilibrium lengths and angles from a ligand reference.

    Without a supplied conformer, reconstruct it from internal coordinates.
    In both cases measure the full bond graph, including ring closures.
    Covalent radii enable checks on bonds and angles in prepared ligands.
    Generic bonded scoring handles planarity, so both torsion tables stay empty.
    """
    xyz = full_ideal_coords(residue_type) if coords is None else coords

    def _invalid_reference(measurement):
        raise ValueError(
            f"{residue_type.name}: implausible reference {measurement}. "
            "Check the bond table and supply a trusted reference conformer. "
            'For MOL2 inputs, geometry="optimize" relaxes the reference '
            "independently of charge selection."
        )

    # Keep bond order for reproducible parameter files. Each length is also
    # the norm of one arm of every angle around either endpoint.
    neighbors: dict[str, dict[str, float]] = {}
    lengths = []
    for a, b, *_ in residue_type.bonds:
        if b in neighbors.get(a, ()):
            continue
        distance = float(np.linalg.norm(xyz[a] - xyz[b]))
        if covalent_radii is None:
            valid = 0 < distance < math.inf
        else:
            # A broad envelope allows multiple bonds and strained rings.
            scale = covalent_radii[a] + covalent_radii[b]
            valid = 0.5 * scale <= distance <= 1.5 * scale
        if not valid:
            _invalid_reference(f"bond {a}-{b} ({distance:.3f} Å)")
        lengths.append(LengthGroup(atm1=a, atm2=b, x0=distance, K=GENERATED_LENGTH_K))
        neighbors.setdefault(a, {})[b] = distance
        neighbors.setdefault(b, {})[a] = distance

    angles = []
    for center, adjacent in neighbors.items():
        for (a, left), (b, right) in combinations(adjacent.items(), 2):
            dot = float(np.dot(xyz[a] - xyz[center], xyz[b] - xyz[center]))
            angle = math.acos(max(-1.0, min(1.0, dot / (left * right))))
            # Allow three-membered rings and genuinely linear centers.
            if angle == 0 or (covalent_radii is not None and angle < math.radians(40)):
                _invalid_reference(
                    f"angle {a}-{center}-{b} ({math.degrees(angle):.1f}°)"
                )
            angles.append(
                AngleGroup(atm1=a, atm2=center, atm3=b, x0=angle, K=GENERATED_ANGLE_K)
            )

    return CartRes(
        length_parameters=tuple(lengths),
        angle_parameters=tuple(angles),
        torsion_parameters=(),
        improper_parameters=(),
        hxltorsion_parameters=(),
    )


def _collect_new_atom_types(
    chem_db: PatchedChemicalDatabase,
    residue_type: RawResidueType,
    atom_type_elements: Optional[dict[str, str]] = None,
    *,
    strict_atom_types: bool = False,
) -> list[AtomType]:
    """Identify atom types used by the residue that aren't in the database.

    Sets hbond properties (is_donor, is_acceptor, acceptor_hybridization)
    from the HBOND_PROPERTIES lookup in atom_typing.py.
    """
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
    hbond_properties = _get_hbond_properties()

    for atoms, source in atom_sources:
        for atom in atoms:
            if atom.atom_type not in existing:
                needed.setdefault(atom.atom_type, source)

    result = []
    atom_type_elements = atom_type_elements or {}
    for name in needed:
        props = hbond_properties.get(name, {})
        element = atom_type_elements.get(name)
        if element is None:
            if strict_atom_types:
                raise ValueError(
                    f"Unknown element mapping for atom type '{name}' while "
                    f"registering {needed[name]}"
                )
            # Heuristic: treat polar-H atom types and any name starting
            # with 'H' as hydrogen, everything else as carbon. The
            # Legacy params files may omit element declarations. Version-5
            # .tmol files preserve explicit maps and avoid this fallback.
            element = "H" if props.get("is_polarh") or name.startswith("H") else "C"
        result.append(
            AtomType(
                name=name,
                element=element,
                is_donor=props.get("is_donor", False),
                is_acceptor=props.get("is_acceptor", False),
                is_hydroxyl=props.get("is_hydroxyl", False),
                is_polarh=props.get("is_polarh", False),
                acceptor_hybridization=props.get("acceptor_hybridization"),
            )
        )
    return result


@dataclass(frozen=True)
class LigandPreparation:
    """The unified abstraction both ligand-pipeline paths converge on.

    A ``LigandPreparation`` is everything tmol needs to inject one ligand
    into a ``ParameterDatabase``: the residue type definition, partial
    charges, cartbonded parameters, and (optionally) the element mapping
    for any new atom-type names introduced.

    Both pipeline entry points produce this same struct:

    * **AtomArray / SMILES path** — :func:`tmol_core.ligand.prepare_single_ligand`
      types the (already protonated, already charged) SMILES-derived molecule,
      builds the residue, and extracts cartbonded params, returning one
      ``LigandPreparation`` per ligand.
    * **Params-file path** — :func:`tmol_core.ligand.load_params_file`
      parses a ``.tmol`` YAML and returns ``list[LigandPreparation]``
      describing the residues defined in that file.

    Either list is then handed to :func:`_inject_ligand_preparations`,
    the single chokepoint that extends the ``ParameterDatabase``. Tests
    can equally roundtrip ``AtomArray → LigandPreparation → .tmol →
    LigandPreparation`` and expect bit-equivalent injection.
    """

    residue_type: RawResidueType
    partial_charges: dict[str, float]
    cartbonded_params: CartRes
    # Optional element mapping for new atom types this ligand introduces.
    # Populated by the AtomArray path (where atom_type element is known
    # from the RDKit Mol) and preserved by .tmol version 5. Legacy files may
    # omit it, in which case strict injection rejects unknown types.
    atom_type_elements: Optional[dict[str, str]] = None
    # Patches for this residue and any existing residues it attaches to.
    # Shared bundle metadata is carried once, on its first preparation.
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
    """The variant type that produced ``variant`` from ``base``.

    Several patches can share a display name -- an amine's and a substituted
    amine's -- so the suffix does not say which one ran. Each is identified by
    the atoms it declares, and the one that ran is the most specific whose
    atoms are all present.
    """
    present = {a.name for a in variant.atoms}
    absent = {a.name for a in base.atoms} - present
    suffixes = set(variant.name[len(base.name) + 1 :].split(":"))
    best = None
    for patch in chemdb.variants:
        if patch.display_name not in suffixes or not patch.applies_to.matches(base):
            continue
        names = {a.name for a in patch.add_atoms}
        if not names <= present:
            continue
        if any(a.name in present for a in patch.modify_atoms if a.name in absent):
            continue
        if best is None or len(names) > len({a.name for a in best.add_atoms}):
            best = patch
    return best


def _patched_connection(base, variant, patch):
    """The connection the patch acts on, as (base atom, variant atom).

    A terminus patch replaces one polymer connection with the atoms that cap
    it, so the connection it removed is the one the base has and the variant
    does not. Its atom is where the charge redistribution is centred, and it
    is named by the residue rather than by the patch, so a reference's has to
    be found the same way rather than assumed to share the name.
    """
    kept = {c.name for c in variant.connections}
    for connection in base.connections:
        if connection.name not in kept:
            return connection.name, connection.atom
    return None, None


def _terminus_reference_table(param_db, chemdb):
    """Build (by_name, charges, references) for existing residues in ``chemdb``."""
    by_name = {r.name: r for r in chemdb.residues}
    charges: dict = {}
    for entry in param_db.scoring.elec.atom_charge_parameters:
        charges.setdefault(str(entry.res), {})[str(entry.atom)] = entry.charge

    references: dict = {}
    for name, restype in by_name.items():
        base_name, _, suffix = name.partition(":")
        if not suffix or base_name not in by_name or name not in charges:
            continue
        patch = _applied_patch(chemdb, by_name[base_name], restype)
        if patch is not None:
            references.setdefault((suffix, patch.name), name)
    return by_name, charges, references


def _terminus_reference_table_for(param_db, patched_chemdb, new_forms=None):
    """Return cached base terminus references unless ``patched_chemdb`` adds references."""
    if patched_chemdb.variants != param_db.chemical.variants:
        return _terminus_reference_table(param_db, patched_chemdb)
    if new_forms is None:
        base_res = param_db.chemical.residues
        if (
            len(patched_chemdb.residues) < len(base_res)
            or patched_chemdb.residues[: len(base_res)] != base_res
        ):
            return _terminus_reference_table(param_db, patched_chemdb)
        new_forms = patched_chemdb.residues[len(base_res) :]
    table = _TERMINUS_REF_CACHE.get_or_create(
        param_db,
        (),
        lambda: _terminus_reference_table(param_db, param_db.chemical),
    )
    _, charges, _ = table
    if any(r.name in charges for r in new_forms):
        return _terminus_reference_table(param_db, patched_chemdb)
    return table


def _terminus_charge_entries(
    param_db, patched_chemdb, residue_type, *, _table=None, _candidates=None
) -> dict:
    """``{variant name: {atom: charge}}`` for every variant a residue takes."""
    if _table is None:
        by_name, charges, references = _terminus_reference_table_for(
            param_db, patched_chemdb
        )
    else:
        by_name, charges, references = _table

    entries: dict = {}
    prefix = f"{residue_type.name}:"
    candidates = patched_chemdb.residues if _candidates is None else _candidates
    for restype in candidates:
        name = restype.name
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if not suffix:
            continue
        patch = _applied_patch(patched_chemdb, residue_type, restype)
        if patch is None:
            continue
        reference = references.get((suffix, patch.name))
        if reference is None:
            continue
        reference_charges = charges[reference]

        delta = {
            atom.name: reference_charges[atom.name]
            for atom in (*patch.add_atoms, *patch.modify_atoms)
            if atom.name in reference_charges
        }
        _connection, atom_name = _patched_connection(residue_type, restype, patch)
        _, reference_atom = _patched_connection(
            by_name[reference.partition(":")[0]], by_name[reference], patch
        )
        if atom_name is not None and reference_atom in reference_charges:
            delta[atom_name] = reference_charges[reference_atom]
        if delta:
            entries[name] = delta
    return entries


def _unique_preparations(preparations):
    """One complete definition per name; shared metadata stays on its sources."""
    unique = {}
    fields = ("residue_type", "partial_charges", "cartbonded_params", "baseline_sha256")
    for prep in preparations:
        name = prep.residue_type.name
        previous = unique.get(name)
        if previous is None:
            unique[name] = prep
        elif any(getattr(previous, f) != getattr(prep, f) for f in fields):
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
        for mapping in mappings
        for res, charges in mapping.items()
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
            for item in _validate_atom_type_elements(
                {} if p.atom_type_elements is None else p.atom_type_elements
            ).items()
        ),
        "atom type elements",
    )
    if chemical is not None:
        for atom_type in chemical.atom_types:
            if (
                atom_type.name in elements
                and elements[atom_type.name] != atom_type.element
            ):
                raise ValueError(
                    f"Atom type element disagrees with database: {atom_type.name}"
                )
    return elements


def _additional_cartbonded_params(preparations):
    """Collect shared records, rejecting contradictory definitions in one bundle."""
    # For guarded replacements, shared records describe the original baseline;
    # their complete target records are installed only after the digest check.
    own = {
        p.residue_type.name: p.cartbonded_params
        for p in preparations
        if p.baseline_sha256 is None
    }
    extra = {}
    for prep in preparations:
        for name, params in (prep.additional_cartbonded_params or {}).items():
            previous = extra.get(name, own.get(name))
            if previous is not None and previous != params:
                raise ValueError(f"Conflicting bonded parameters: {name}")
            extra[name] = params
    return extra


def _inject_ligand_preparations(
    param_db: ParameterDatabase,
    preparations: list[LigandPreparation],
    *,
    strict_atom_types: bool = False,
) -> ParameterDatabase:
    """Inject a batch of ``LigandPreparation`` records into a database.

    The single chokepoint both pipeline paths use — given a list of
    prepared ligands (regardless of whether they came from a
    ``.tmol`` file or an AtomArray), this function aggregates their
    residue types, atom types, charges, and cartbonded params and
    evolves the input ``ParameterDatabase`` via
    :func:`tmol.database._inject_residue_params`.

    Base definitions whose name already exists in ``param_db`` are skipped.
    Their additional patches, variant charges and connection records are still
    installed; repeating an identical bundle returns the original database.
    A preparation with ``baseline_sha256`` instead replaces an exact residue
    after checking its original parameters (or an already installed result).

    Args:
        param_db: Base database (not modified).
        preparations: One ``LigandPreparation`` per ligand to register.
        strict_atom_types: If True, raise when an atom type's element
            cannot be resolved from any preparation's
            ``atom_type_elements`` — otherwise fall back to a name-based
            heuristic and emit a warning.

    Returns:
        A new frozen ``ParameterDatabase`` extended with all provided
        preparations.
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
    existing_names = {r.name for r in param_db.chemical.residues}
    protected = {p.residue_type.name for p in replacements} & existing_names
    additions = [
        replace(
            p,
            variant_partial_charges={
                n: q
                for n, q in (p.variant_partial_charges or {}).items()
                if n not in protected
            }
            or None,
            additional_cartbonded_params={
                n: c
                for n, c in (p.additional_cartbonded_params or {}).items()
                if n not in protected
            }
            or None,
            connection_params=(),
        )
        for p in preparations
    ]
    extended = _inject_additions(param_db, additions, strict_atom_types)
    elements = _batch_atom_type_elements(preparations, extended.chemical)
    atom_types = _collect_new_atom_types_from_sources(
        extended.chemical,
        (
            (p.residue_type.atoms, f"residue {p.residue_type.name}")
            for p in replacements
        ),
        elements,
        strict_atom_types=strict_atom_types,
    )
    return _install_replacements(
        extended,
        replacements,
        tuple(dict.fromkeys(r for p in preparations for r in p.connection_params)),
        atom_types=atom_types or None,
    )


def _preparations_digest(preparations: tuple[LigandPreparation, ...]) -> bytes | None:
    try:
        return hashlib.sha256(
            pickle.dumps(preparations, protocol=pickle.HIGHEST_PROTOCOL)
        ).digest()
    except Exception:
        return None


def _charge_models_patched() -> bool:
    if (
        _metal_dep.mmff94_charges is not _DEFAULT_MMFF94_CHARGES
        or _metal_dep._eem_partial_charges is not _DEFAULT_EEM_PARTIAL_CHARGES
        or _metal_dep._deprotonated_charges is not _DEFAULT_DEPROTONATED_CHARGES
        or _metal_dep._metal_deprotonation_charges
        is not _DEFAULT_METAL_DEPROTONATION_CHARGES
        or _metal_deprotonation_charges is not _DEFAULT_METAL_DEPROTONATION_CHARGES
    ):
        return True
    rdkit_backend = sys.modules.get("tmol_core.ligand._rdkit_backend")
    if rdkit_backend is not None:
        for attr in (
            "mmff94_charges",
            "_mmff94_partial_charges",
            "_partial_charges",
            "_eem_partial_charges",
        ):
            fn = getattr(rdkit_backend, attr, None)
            if (
                getattr(fn, "__module__", None) != "tmol_core.ligand._rdkit_backend"
                or getattr(fn, "__qualname__", None) != attr
            ):
                return True
    return False


def _inject_additions(param_db, preparations, strict_atom_types):
    if not preparations:
        return param_db
    preparations = tuple(preparations)
    if _charge_models_patched():
        return _inject_additions_uncached(param_db, preparations, strict_atom_types)
    digest = _preparations_digest(preparations)
    if digest is None:
        return _inject_additions_uncached(param_db, preparations, strict_atom_types)
    result = _INJECT_ADDITIONS_CACHE.get_or_create(
        param_db,
        (digest, bool(strict_atom_types)),
        lambda: (
            _INJECT_UNCHANGED
            if (
                built := _inject_additions_uncached(
                    param_db, preparations, strict_atom_types
                )
            )
            is param_db
            else built
        ),
    )
    return param_db if result is _INJECT_UNCHANGED else result


def _inject_additions_uncached(param_db, preparations, strict_atom_types):
    from tmol_core.database.context import _inject_residue_params

    if not preparations:
        return param_db

    unique = _unique_preparations(p for p in preparations if p.baseline_sha256 is None)
    elements = _batch_atom_type_elements(preparations, param_db.chemical)
    existing_names = {r.name for r in param_db.chemical.residues}
    new_preps = [p for p in unique if p.residue_type.name not in existing_names]
    known_variants = {v.name: v for v in param_db.chemical.variants}
    variants = []
    for prep in preparations:
        for variant in prep.adds_patches:
            if variant.name in known_variants:
                if variant != known_variants[variant.name]:
                    raise ValueError(f"Conflicting patch definition: {variant.name}")
            else:
                known_variants[variant.name] = variant
                variants.append(variant)
    shared_charges = _merge_partial_charges(
        p.variant_partial_charges or {} for p in preparations
    )
    if shared_charges:
        old_charges = {
            (p.res, p.atom): p.charge
            for p in param_db.scoring.elec.atom_charge_parameters
        }
        extra_charges = {
            name: changed
            for name, charges in shared_charges.items()
            if (
                changed := {
                    a: q for a, q in charges.items() if old_charges.get((name, a)) != q
                }
            )
        }
    else:
        extra_charges = {}
    if any(p.connection_params for p in preparations):
        known_connections = set(param_db.scoring.cartbonded.connection_params)
        connections = tuple(
            dict.fromkeys(
                record
                for prep in preparations
                for record in prep.connection_params
                if record not in known_connections
            )
        )
    else:
        connections = ()
    additional_cart = {
        name: params
        for name, params in _additional_cartbonded_params(preparations).items()
        if param_db.scoring.cartbonded.residue_params.get(name) != params
    }
    if (
        not new_preps
        and not variants
        and not extra_charges
        and not connections
        and not additional_cart
    ):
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

    for prep in new_preps:
        logger.info(
            "Registering ligand %s (%d atoms, %d bonds)",
            prep.residue_type.name,
            len(prep.residue_type.atoms),
            len(prep.residue_type.bonds),
        )

    charges = (
        _charges_with_termini(
            param_db, new_preps, (*param_db.chemical.atom_types, *new_atom_types)
        )
        if new_preps
        else {}
    )
    for name, delta in extra_charges.items():
        # The initial maps may be owned by reusable frozen preparations.
        charges[name] = {**charges.get(name, {}), **delta}
    return _inject_residue_params(
        param_db,
        residue_types=[p.residue_type for p in new_preps],
        atom_types=new_atom_types or None,
        variants=variants or None,
        partial_charges=charges,
        cartbonded_params={
            **{p.residue_type.name: p.cartbonded_params for p in new_preps},
            **additional_cart,
        },
        connection_params=connections,
    )


def _charges_with_termini(param_db, preps, atom_types) -> dict:
    """Each preparation's charges, plus the deltas its variants need."""
    extra_variants = [v for p in preps for v in p.adds_patches]
    all_variants = (*param_db.chemical.variants, *extra_variants)
    matchable = [
        p
        for p in preps
        if any(v.applies_to.matches(p.residue_type) for v in all_variants)
    ]
    patched = None
    table = None
    new_forms: tuple = ()
    if matchable:
        patched = param_db.chemical.with_added_residues(
            [p.residue_type for p in matchable],
            atom_types=atom_types,
            variants=extra_variants or None,
        )
        new_forms = patched.residues[len(param_db.chemical.residues) :]
        table = _terminus_reference_table_for(param_db, patched, new_forms=new_forms)
    matchable_names = {p.residue_type.name for p in matchable}
    charges = {}
    for prep in preps:
        charges[prep.residue_type.name] = prep.partial_charges
        if patched is not None and prep.residue_type.name in matchable_names:
            charges.update(
                _terminus_charge_entries(
                    param_db,
                    patched,
                    prep.residue_type,
                    _table=table,
                    _candidates=new_forms,
                )
            )
        charges.update(
            _metal_deprotonation_charges(
                prep.residue_type, atom_types, prep.partial_charges
            )
        )
        charges.update(prep.variant_partial_charges or {})
    return charges


def _collect_added_atom_maps(added, elements, parent_co):
    """Gather atom ordering, elements, aliases, mainchain, and termini info for ``added``."""
    all_atom_names: dict[str, ordered_set] = {}
    atom_elements: dict[str, dict[str, str]] = {}
    alt_names: dict[str, dict[str, str]] = {}
    mainchain = dict(parent_co.restypes_mainchain_atoms)
    required_mc = dict(parent_co.restypes_required_mainchain_atoms)
    suffixes_by_equiv: dict[str, set[str]] = {}
    virtual_atoms = dict(parent_co.restypes_virtual_atoms)
    new_virtual: dict[str, set[str]] = {}

    for rt in added:
        equiv = rt.io_equiv_class
        name3 = rt.name3
        aset = all_atom_names.setdefault(name3, ordered_set())
        emap = atom_elements.setdefault(name3, {})
        for at in rt.atoms:
            aset.add(at.name)
            elem = elements[at.atom_type]
            prev = emap.setdefault(at.name, elem)
            if prev != elem:
                raise ValueError(f"Conflicting elements for {name3} atom {at.name}")
        amap = alt_names.setdefault(name3, {})
        for alias in rt.atom_aliases:
            if alias.alt_name in amap:
                assert amap[alias.alt_name] == alias.name
            else:
                amap[alias.alt_name] = alias.name
        mc_raw = rt.properties.polymer.mainchain_atoms
        mc = tuple(mc_raw) if mc_raw else None
        if equiv not in mainchain:
            mainchain[equiv] = mc
            required_mc[equiv] = mc
        elif mc is None or required_mc[equiv] is None:
            required_mc[equiv] = None
        else:
            required_mc[equiv] = tuple(a for a in required_mc[equiv] if a in mc)
        _, _, tail = rt.name.partition(":")
        if tail:
            suffixes_by_equiv.setdefault(equiv, set()).update(tail.split(":"))
        if rt.properties.virtual:
            new_virtual.setdefault(equiv, set()).update(rt.properties.virtual)

    for equiv, names in new_virtual.items():
        virtual_atoms[equiv] = frozenset(names)

    return (
        all_atom_names,
        atom_elements,
        alt_names,
        mainchain,
        required_mc,
        suffixes_by_equiv,
        virtual_atoms,
    )


def _extend_termini_atom_tables(chemdb, added, parent_co):
    """Extend termini patch atom tables for newly appended residue base types."""
    terminal_patches: dict[str, list] = {}
    for patch in chemdb.variants:
        if "<{down}>" in patch.remove_atoms or "<{up}>" in patch.remove_atoms:
            terminal_patches.setdefault(patch.display_name, []).append(patch)

    last_by_base = {rt.base_name: rt for rt in added}
    first_by_base = {}
    equiv_for_base = {}
    for rt in added:
        first_by_base.setdefault(rt.base_name, rt)
        equiv_for_base.setdefault(rt.base_name, rt.io_equiv_class)

    patch_added = dict(parent_co.termini_patch_added_atoms)
    termini_only = dict(parent_co.termini_only_atoms)
    only_by_class = dict(parent_co.termini_only_atoms_by_class)
    new_only_by_class: dict[str, set[str]] = {}
    for base, rt in last_by_base.items():
        base_atoms = {a.name for a in first_by_base[base].atoms}
        equiv = equiv_for_base[base]
        for display, patches in terminal_patches.items():
            added_names = tuple(
                sorted(
                    {
                        atom.name
                        for patch in patches
                        if patch.applies_to.matches(rt)
                        for atom in patch.add_atoms
                    }
                )
            )
            patch_added[(base, display)] = added_names
            only_names = tuple(sorted(set(added_names) - base_atoms))
            termini_only[(base, display)] = only_names
            new_only_by_class.setdefault(equiv, set()).update(only_names)
    for equiv, names in new_only_by_class.items():
        only_by_class[equiv] = tuple(sorted(names))
    return patch_added, termini_only, only_by_class


def _extend_polymer_connection_indices(
    added, new_equivs, atom_index_mapping, parent_co
):
    """Append polymer down/up connection atom indices for ``new_equivs``."""
    down_add = [-1] * len(new_equivs)
    up_add = [-1] * len(new_equivs)
    new_equiv_to_ind = {name: i for i, name in enumerate(new_equivs)}
    for rt in added:
        equiv = rt.io_equiv_class
        equiv_ind = new_equiv_to_ind[equiv]
        atom_inds = atom_index_mapping[equiv]
        for conn in rt.connections:
            target = (
                down_add
                if conn.name == "down"
                else up_add if conn.name == "up" else None
            )
            if target is None or conn.atom not in atom_inds:
                continue
            atom_ind = atom_inds[conn.atom]
            if target[equiv_ind] not in (-1, atom_ind):
                raise ValueError(
                    f"equivalence class {equiv} disagrees on where its "
                    f"{conn.name} connection attaches"
                )
            target[equiv_ind] = atom_ind

    return PolymerConnectionIndices(
        down_atom_for_co_restype=(
            *parent_co.polymer_conn_inds.down_atom_for_co_restype,
            *down_add,
        ),
        up_atom_for_co_restype=(
            *parent_co.polymer_conn_inds.up_atom_for_co_restype,
            *up_add,
        ),
    )


def _atom_types_prefix_unchanged(parent_types, child_types) -> bool:
    """Return whether ``child_types`` preserves every parent atom type unchanged."""
    if child_types is parent_types:
        return True
    n = len(parent_types)
    if len(child_types) < n or tuple(child_types[:n]) != tuple(parent_types):
        return False
    if len(child_types) == n:
        return True
    parent_names = {at.name for at in parent_types}
    return all(at.name not in parent_names for at in child_types[n:])


def _clone_canonical_ordering(co: CanonicalOrdering) -> CanonicalOrdering:
    """Return an isolated copy of ``co`` with fresh mutable containers."""
    return CanonicalOrdering(
        max_n_canonical_atoms=co.max_n_canonical_atoms,
        restype_io_equiv_classes=list(co.restype_io_equiv_classes),
        restypes_ordered_atom_names={
            k: list(v) for k, v in co.restypes_ordered_atom_names.items()
        },
        restypes_atom_elements={
            k: dict(v) for k, v in co.restypes_atom_elements.items()
        },
        restypes_atom_index_mapping={
            k: dict(v) for k, v in co.restypes_atom_index_mapping.items()
        },
        restypes_mainchain_atoms=dict(co.restypes_mainchain_atoms),
        restypes_required_mainchain_atoms=dict(co.restypes_required_mainchain_atoms),
        restypes_default_termini_mapping=dict(co.restypes_default_termini_mapping),
        down_termini_patches=set(co.down_termini_patches),
        up_termini_patches=set(co.up_termini_patches),
        termini_patch_added_atoms=dict(co.termini_patch_added_atoms),
        termini_only_atoms=dict(co.termini_only_atoms),
        termini_only_atoms_by_class=dict(co.termini_only_atoms_by_class),
        restypes_virtual_atoms=dict(co.restypes_virtual_atoms),
        name3_aliases=dict(co.name3_aliases),
        cys_inds=co.cys_inds,
        his_inds=co.his_inds,
        polymer_conn_inds=co.polymer_conn_inds,
    )


def _private_canonical_ordering(chemdb) -> CanonicalOrdering:
    """Return a private, unexposed CanonicalOrdering snapshot for ``chemdb``."""
    return _PRIVATE_CO_CACHE.get_or_create(
        chemdb,
        (),
        lambda: (
            extended
            if (extended := _extend_canonical_ordering(chemdb)) is not None
            else CanonicalOrdering._build_from_chemdb(chemdb)
        ),
    )


def _extend_canonical_ordering(chemdb) -> CanonicalOrdering | None:
    """Extend a parent CanonicalOrdering when only new residue classes were appended."""
    parent_ref = getattr(chemdb, "_parent_db", None)
    parent = parent_ref() if parent_ref is not None else None
    prefix_len = getattr(chemdb, "_prefix_len", 0)
    if (
        parent is None
        or prefix_len <= 0
        or prefix_len != len(parent.residues)
        or prefix_len > len(chemdb.residues)
        or chemdb.variants != parent.variants
        or chemdb.name3_aliases != parent.name3_aliases
        or not _atom_types_prefix_unchanged(parent.atom_types, chemdb.atom_types)
    ):
        return None
    added = chemdb.residues[prefix_len:]

    parent_co = _private_canonical_ordering(parent)
    if not added:
        return parent_co

    existing_equivs = set(parent_co.restype_io_equiv_classes) | set(
        parent_co.restypes_ordered_atom_names
    )
    existing_bases = {k[0] for k in parent_co.termini_patch_added_atoms}
    if any(
        rt.io_equiv_class in existing_equivs
        or rt.name3 != rt.io_equiv_class
        or rt.base_name in existing_bases
        or _l_base_name(rt) in ("CYS", "CYD", "HIS", "HIS_D", "HIS_POS")
        for rt in added
    ):
        return None

    elements = {at.name: at.element for at in chemdb.atom_types}
    new_equivs = ordered_set(rt.io_equiv_class for rt in added).ordered_vals
    (
        all_atom_names,
        atom_elements,
        alt_names,
        mainchain,
        required_mc,
        suffixes_by_equiv,
        virtual_atoms,
    ) = _collect_added_atom_maps(added, elements, parent_co)

    ordered_atom_names = dict(parent_co.restypes_ordered_atom_names)
    atom_index_mapping = dict(parent_co.restypes_atom_index_mapping)
    merged_elements = dict(parent_co.restypes_atom_elements)
    max_atoms = parent_co.max_n_canonical_atoms
    for name3, aset in all_atom_names.items():
        names = aset.ordered_vals
        ordered_atom_names[name3] = names
        max_atoms = max(max_atoms, len(names))
        idx_map = {at: i for i, at in enumerate(names)}
        for alt_name, canonical in alt_names[name3].items():
            idx_map[alt_name] = idx_map[canonical]
        atom_index_mapping[name3] = idx_map
        merged_elements[name3] = atom_elements[name3]

    default_termini = dict(parent_co.restypes_default_termini_mapping)
    for equiv, present in suffixes_by_equiv.items():
        nterm = next(
            (v for v in CanonicalOrdering.NTERM_VARIANTS if v in present), None
        )
        cterm = next(
            (v for v in CanonicalOrdering.CTERM_VARIANTS if v in present), None
        )
        if nterm is not None or cterm is not None:
            default_termini[equiv] = (nterm, cterm)

    patch_added, termini_only, only_by_class = _extend_termini_atom_tables(
        chemdb, added, parent_co
    )
    all_equivs = {*parent_co.restype_io_equiv_classes, *new_equivs}
    name3_aliases = {
        alias.name3: alias.read_as
        for alias in chemdb.name3_aliases
        if alias.read_as in all_equivs
    }
    polymer_conn_inds = _extend_polymer_connection_indices(
        added, new_equivs, atom_index_mapping, parent_co
    )

    return CanonicalOrdering(
        max_n_canonical_atoms=max_atoms,
        restype_io_equiv_classes=[*parent_co.restype_io_equiv_classes, *new_equivs],
        restypes_ordered_atom_names=ordered_atom_names,
        restypes_atom_elements=merged_elements,
        restypes_atom_index_mapping=atom_index_mapping,
        restypes_mainchain_atoms=mainchain,
        restypes_required_mainchain_atoms=required_mc,
        restypes_default_termini_mapping=default_termini,
        down_termini_patches=parent_co.down_termini_patches,
        up_termini_patches=parent_co.up_termini_patches,
        termini_patch_added_atoms=patch_added,
        termini_only_atoms=termini_only,
        termini_only_atoms_by_class=only_by_class,
        restypes_virtual_atoms=virtual_atoms,
        name3_aliases=name3_aliases,
        cys_inds=parent_co.cys_inds,
        his_inds=parent_co.his_inds,
        polymer_conn_inds=polymer_conn_inds,
    )


def _rebuild_canonical_ordering(
    param_db: ParameterDatabase,
) -> CanonicalOrdering:
    """Build a new CanonicalOrdering from a (possibly extended) ParameterDatabase."""
    return _clone_canonical_ordering(_private_canonical_ordering(param_db.chemical))
