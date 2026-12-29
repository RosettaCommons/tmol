"""Ligand preparation implementation for tmol.

Concrete preparation pipeline; ``tmol_core.ligand.__init__`` re-exports the public API.
"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
import hashlib
import itertools
import logging
import sys
import threading
from typing import Optional

import attr
import biotite.structure as struc
import numpy as np
from atomworks.constants import METAL_ELEMENTS
from rdkit import Chem

from tmol_core.chemical import AtomAlias
from tmol_core.chemical.constants import CONJUGATION_PREFIX
from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.database.context import ParameterDatabase
from tmol_core.io.canonical_ordering import CanonicalOrdering
from tmol_core.io.protonation_input import (
    PROTONATION_VARIANT,
    _bonded_out,
    _database_forms,
    _hydrogen_names_by_parent,
    _hydrogens_by_parent,
    _with_atomworks_hydrogens,
)
from tmol_core.ligand import (
    _atom_typing,
    _conformer_generation,
    _conjugation_patches as conjugation,
    _detect,
    _generated_geometry,
    _numpy_conformer,
    _polymer_profile as polymer,
    _rdkit_backend,
    _registry,
    _residue_builder,
)
from tmol_core.ligand._atom_typing import AtomTypeAssignment, _assign_tmol_atom_types
from tmol_core.ligand._detect import (
    NonStandardResidueInfo,
    _FORMAL_CHARGE_SPECIFIED_ANNOTATION,
    _detect_nonstandard_residues,
    _ff_minimization_fingerprint,
    _is_polymer_linking_component_type,
    _with_resolved_coordinates,
    nonstandard_residue_info_from_smiles_via_mol2,
)
from tmol_core.ligand._graph_utils import _HYDROGEN_ELEMENTS, _atom_type_elements
from tmol_core.ligand._input_repair import _deprotonate_overprotonated_oxyacids
from tmol_core.ligand._mol3d import _authoritative_charges_by_index
from tmol_core.ligand._prep_cache import _cache_path, _load, _store
from tmol_core.ligand._rdkit_mol import _ligand_atom_array_to_rdkit_mol
from tmol_core.ligand._registry import (
    LigandPreparation,
    _build_cartbonded_params,
    _collect_new_atom_types,
    _inject_ligand_preparations,
    _rebuild_canonical_ordering,
)
from tmol_core.ligand._residue_builder import _build_residue_type
from tmol_core.ligand._rotamer_reference import _cached_profiles
from tmol_core.ligand._structure_to_smiles import ligand_smiles_from_atom_array
from tmol_core.ligand.execution import ConformerExecution, current_conformer_execution

logger = logging.getLogger(__name__)
_SKIP_HINT = (
    ". Pass strict_ligands=False to skip it with a warning, "
    "or supply prebuilt params via ligand_params_files."
)
_LIGAND_PREP_CACHE_MAXSIZE = 128
_LIGAND_PREP_CACHE: OrderedDict[tuple, LigandPreparation] = OrderedDict()
_LIGAND_PREP_CACHE_LOCK = threading.RLock()
_LAST_SEEDED_COORD_GEN = 0
_BOND_ORDERS = {
    struc.BondType.SINGLE: Chem.BondType.SINGLE,
    struc.BondType.DOUBLE: Chem.BondType.DOUBLE,
    struc.BondType.TRIPLE: Chem.BondType.TRIPLE,
    struc.BondType.AROMATIC_SINGLE: Chem.BondType.SINGLE,
    struc.BondType.AROMATIC_DOUBLE: Chem.BondType.DOUBLE,
    struc.BondType.AROMATIC: Chem.BondType.AROMATIC,
}


class LigandPreparationError(RuntimeError):
    """A detected ligand could not be prepared, registered, or retained.

    Raised by :func:`prepare_ligands` (and the ``prepare_ligands=True`` IO
    paths) when ``strict_ligands=True`` and a non-standard residue is skipped
    or fails preparation, instead of silently dropping it. Pass
    ``strict_ligands=False`` to downgrade these failures to warnings.
    """


def _require_param_db(param_db: Optional[ParameterDatabase]) -> ParameterDatabase:
    if param_db is None:
        raise ValueError(
            "shared ligand preparation requires an explicit parameter database"
        )
    return param_db


def _leaving_atom_names(atom_array, res_name: str) -> frozenset[str]:
    tmpl = getattr(atom_array, "_custom_ccd_registry", {}).get(res_name)
    if tmpl is not None and "is_leaving_atom" in tmpl.get_annotation_categories():
        return frozenset(str(n) for n in tmpl.atom_name[tmpl.is_leaving_atom])
    return frozenset()


def _db_residue_preparation(
    param_db: ParameterDatabase,
    residue_type,
    *,
    build_missing_cartbonded: bool = False,
    with_baseline_sha256: bool = False,
) -> LigandPreparation:
    cart = param_db.scoring.cartbonded.residue_params
    bonded = cart.get(residue_type.name)
    if bonded is None and with_baseline_sha256:
        bonded = cart.get(residue_type.base_name)
    if bonded is None and build_missing_cartbonded:
        bonded = _build_cartbonded_params(residue_type)
    if with_baseline_sha256:
        from tmol_core.ligand import _parameter_replacements as baseline

        charges = baseline._baseline_charges(
            baseline._atom_charge_index(param_db), residue_type
        )
        sha = baseline._local_identity(residue_type, charges, bonded)
    else:
        charges = conjugation._charges_for_database_residue(param_db, residue_type.name)
        sha = None
    return LigandPreparation(
        residue_type=residue_type,
        partial_charges=charges,
        cartbonded_params=bonded,
        baseline_sha256=sha,
    )


def _without_unprepared_partners(atom_array, chemistry, strict_ligands):
    """Remove covalent bonds to unprepared residues and return their names."""
    from tmol_core.ligand._conjugate_model import (
        _unprepared_conjugate_partners,
        _without_cross_bonds_to,
    )

    if atom_array.bonds is None or not (
        unprepared := _unprepared_conjugate_partners(atom_array, chemistry)
    ):
        return atom_array, frozenset()
    listed = ", ".join(sorted(unprepared))
    if strict_ligands:
        raise LigandPreparationError(
            f"{listed}: covalently bonded but not prepared, so the connection "
            "cannot be parameterized. Pass strict_ligands=False to cut the bond "
            "and skip it with a warning, or supply prebuilt params via "
            "ligand_params_files"
        )
    logger.warning(
        "Cutting covalent bonds to unprepared residue(s) %s; their connections "
        "are not parameterized",
        listed,
    )
    return _without_cross_bonds_to(atom_array, unprepared), frozenset(unprepared)


def _prepare_conjugate_params(atom_array, param_db, ph, strict_ligands=True):
    from tmol_core.ligand._conjugate_context import _contextual_conjugate_types
    from tmol_core.ligand._local_conjugate_params import (
        ConjugateContextConflict,
        _generate_conjugate_parameters,
        _install_conjugate_parameters,
    )

    if atom_array.bonds is None:
        return param_db, (), ()
    atom_array, _ = _without_unprepared_partners(
        atom_array, param_db.chemical, strict_ligands
    )
    models = None
    while True:
        try:
            result = _generate_conjugate_parameters(
                atom_array,
                param_db,
                ph=ph,
                existing=param_db.scoring.cartbonded.connection_params,
                _models=models,
            )
            break
        except ConjugateContextConflict as err:
            ext, models = _contextual_conjugate_types(
                atom_array, param_db, err.residue_name
            )
            if ext is param_db:
                raise
            param_db = ext
    if not result.connections:
        return param_db, (), ()
    param_db = _install_conjugate_parameters(param_db, result)
    repls = tuple(
        LigandPreparation(
            residue_type=row.residue_type,
            partial_charges=row.partial_charges,
            cartbonded_params=row.cartbonded_params,
            baseline_sha256=(
                None if row.residue_type.conjugation_context else row.baseline_sha256
            ),
        )
        for row in result.residues
    )
    return param_db, result.connections, repls


def _assert_fragment_names_available(param_db, fragment_preparations) -> None:
    existing = {r.name: r for r in param_db.chemical.residues}
    for prep in fragment_preparations:
        if (prev := existing.get(prep.residue_type.name)) is None:
            continue
        stored = _db_residue_preparation(param_db, prev)
        if (
            prev != prep.residue_type
            or stored.partial_charges != prep.partial_charges
            or stored.cartbonded_params != prep.cartbonded_params
        ):
            raise LigandPreparationError(
                f"{prep.residue_type.name}: generated fragment name already "
                "exists with different chemistry"
            )


def _residue_ranges(atom_array):
    return itertools.pairwise(
        struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    )


def _assert_prepared_names_cover(atom_array, param_db) -> None:
    """Raise if a prepared residue type lacks heavy atoms present in the input."""
    prepared = {r.io_equiv_class for r in param_db.chemical.residues} - {
        r.io_equiv_class for r in default_patched_chemical_database().residues
    }
    if prepared.isdisjoint(np.char.strip(atom_array.res_name.astype(str))):
        return
    known = _rebuild_canonical_ordering(param_db).restypes_atom_index_mapping
    heavy = ~np.isin(np.char.upper(atom_array.element.astype(str)), _HYDROGEN_ELEMENTS)
    uncovered: dict[str, set[str]] = {}
    for a, b in _residue_ranges(atom_array):
        name = str(atom_array.res_name[a]).strip()
        if name in prepared and (
            miss := set(map(str, atom_array.atom_name[a:b][heavy[a:b]]))
            - set(known[name])
        ):
            uncovered.setdefault(name, set()).update(miss)
    if uncovered:
        listing = "; ".join(f"{n}: {sorted(a)}" for n, a in sorted(uncovered.items()))
        raise LigandPreparationError(
            "The parameter database already prepared residue types that lack heavy "
            f"atoms this input has ({listing}); a prepared name is not prepared "
            "again. Build this structure's context from a database that does not "
            "define them."
        )


def _hydrogens_by_heavy_atom(mol, atom_types, *, parent_names=None):
    grouped = {}
    for at in atom_types:
        if at.element != "H":
            continue
        heavy = [
            n.GetIdx()
            for n in mol.GetAtomWithIdx(at.index).GetNeighbors()
            if n.GetAtomicNum() != 1
        ]
        if parent_names is not None and len(heavy) != 1:
            return None
        if heavy:
            p = heavy[0] if parent_names is None else parent_names[heavy[0]]
            grouped.setdefault(p, []).append(at.index)
    return grouped


def _rename_atoms(atom_types, renamed):
    return [
        at._replace(atom_name=renamed.get(at.index, at.atom_name)) for at in atom_types
    ]


def _name_hydrogens_from_source(
    mol: Chem.Mol, atom_types: list[AtomTypeAssignment], source: NonStandardResidueInfo
) -> Optional[list[AtomTypeAssignment]]:
    arr = source.atom_array
    is_h = np.isin(arr.element.astype(str), _HYDROGEN_ELEMENTS)
    if not is_h.any() or arr.bonds is None:
        return None
    src_names: dict[str, list[tuple[int, str]]] = {}
    for a, b, _ in arr.bonds.as_array():
        if is_h[a] != is_h[b]:
            h, p = (a, b) if is_h[a] else (b, a)
            src_names.setdefault(str(arr.atom_name[p]), []).append(
                (int(h), str(arr.atom_name[h]))
            )
    if sum(len(v) for v in src_names.values()) != int(is_h.sum()):
        return None
    prep = _hydrogens_by_heavy_atom(
        mol, atom_types, parent_names={at.index: at.atom_name for at in atom_types}
    )
    if prep is None or {k: len(v) for k, v in prep.items()} != {
        k: len(v) for k, v in src_names.items()
    }:
        return None
    return _rename_atoms(
        atom_types,
        {
            idx: name
            for p, idxs in prep.items()
            for idx, (_, name) in zip(sorted(idxs), sorted(src_names[p]))
        },
    )


def _validate_geometry(geometry):
    if geometry not in ("optimize", "keep"):
        raise ValueError(
            f'MOL2 geometry must be "optimize" or "keep", got {geometry!r}'
        )


def prepare_single_ligand(
    ligand_info: NonStandardResidueInfo,
    name_source: Optional[NonStandardResidueInfo] = None,
    *,
    geometry: str = "optimize",
    assign_ring_chis: bool = False,
    generate_heavy_chi_samples: bool = False,
    input_hydrogen_names: bool = True,
) -> LigandPreparation:
    """Build parameters from explicit hydrogens and authoritative partial charges.

    Route raw CIF/atom-array inputs through :func:`prepare_ligands` or
    :func:`prepare_ligand_from_cif`; charges are not recomputed here and follow
    source indices through renaming. Raises ``ValueError`` if ``protonate`` is
    true or ``partial_charges`` are missing.
    """
    _validate_geometry(geometry)
    if ligand_info.protonate or not ligand_info.partial_charges:
        raise ValueError(
            f"{ligand_info.res_name}: prepare_single_ligand requires a ligand that "
            "already carries explicit hydrogens and authoritative partial charges "
            "(protonate=False). Route raw CIF/atom-array ligands through the "
            "unified SMILES path (prepare_ligands / prepare_ligand_from_cif), which "
            "derives a SMILES and generates its partial charges. Charges are not "
            "recomputed here."
        )
    source = name_source if name_source is not None else ligand_info
    ref = (source if geometry == "keep" else ligand_info).atom_array
    if (invalid := ~np.isfinite(ref.coord).all(axis=1)).any():
        raise ValueError(
            f"{ligand_info.res_name}: nonfinite reference coordinates for "
            f"{', '.join(ref.atom_name[invalid])}"
        )
    prot = _ligand_atom_array_to_rdkit_mol(ligand_info, keep_hydrogens=True)
    _atom_typing._sanitize_tolerant(prot)
    if geometry == "optimize":
        if getattr(
            ligand_info, "_ff_minimized_fingerprint", None
        ) != _ff_minimization_fingerprint(ligand_info.atom_array):
            relaxed = Chem.Mol(prot)
            _rdkit_backend._forcefield_minimize(
                relaxed, steps=_rdkit_backend.MINIMIZE_STEPS
            )
            pos = relaxed.GetConformer().GetPositions()
            del relaxed
            if not np.isfinite(pos).all():
                raise ValueError(
                    f"{ligand_info.res_name}: nonfinite optimized coordinates"
                )
            prot.GetConformer().SetPositions(pos)
        for applied in _generated_geometry._correct_generated_geometry(prot):
            logger.info("%s: %s", ligand_info.res_name, applied)

    kek = Chem.Mol(prot)
    try:
        Chem.Kekulize(kek, clearAromaticFlags=True)
    except Exception:
        logger.debug("kekulization failed; keeping aromatic orders", exc_info=True)
    named = {"SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"}
    chem_orders = {
        frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())): (
            o if (o := str(b.GetBondType())) in named else "SINGLE"
        )
        for b in kek.GetBonds()
    }
    del kek
    atom_types, typing_state = _assign_tmol_atom_types(prot, return_state=True)
    charge_by_idx = _authoritative_charges_by_index(
        ligand_info.atom_names,
        ligand_info.partial_charges,
        prot,
        ligand_name=ligand_info.res_name,
    )
    if order := ligand_info.source_atom_order:
        heavy_idx = [a.GetIdx() for a in prot.GetAtoms() if a.GetAtomicNum() != 1]
        if len(heavy_idx) != len(order):
            logger.warning(
                "Atom-order map size %d != pipeline heavy count %d for %s; "
                "keeping pipeline names",
                len(order),
                len(heavy_idx),
                source.res_name,
            )
        else:
            snames = source.atom_names
            atom_types = _rename_atoms(
                atom_types,
                {
                    p_i: snames[c_i]
                    for p_i, c_i in zip(heavy_idx, order)
                    if 0 <= c_i < len(snames)
                },
            )
    from_src = (
        _name_hydrogens_from_source(prot, atom_types, name_source)
        if name_source is not None and input_hydrogen_names
        else None
    )
    if from_src is not None:
        atom_types = from_src
    else:
        n_by_i = {at.index: at.atom_name for at in atom_types}
        h_of = _hydrogens_by_heavy_atom(prot, atom_types)
        parents = sorted(h_of)
        given = _hydrogen_names_by_parent(
            [
                (n_by_i[p], prot.GetAtomWithIdx(p).GetSymbol(), len(h_of[p]))
                for p in parents
            ],
            {at.atom_name for at in atom_types if at.element != "H"},
        )
        atom_types = _rename_atoms(
            atom_types,
            {
                h: n
                for p, ns in zip(parents, given)
                for h, n in zip(sorted(h_of[p]), ns)
            },
        )
    if geometry == "keep" and source is not ligand_info:
        _generated_geometry._restore_input_geometry(
            prot, atom_types, source.atom_array, keep_hydrogens=from_src is not None
        )
    restype = _build_residue_type(
        prot,
        ligand_info.res_name,
        atom_types,
        typing_state=typing_state,
        assign_ring_chis=assign_ring_chis,
        generate_heavy_chi_samples=generate_heavy_chi_samples,
        protonation=ligand_info.protonation,
        original_single_bonds=ligand_info.original_single_bonds,
        frame_excluded_atoms=_leaving_atom_names(source.atom_array, source.res_name),
    )
    i_by_n = {at.atom_name: at.index for at in atom_types}
    overrides = tuple(
        (bond[0], bond[1], ch)
        for bond in restype.bonds
        if (ch := chem_orders.get(frozenset((i_by_n[bond[0]], i_by_n[bond[1]]))))
        is not None
        and ch != str(bond[2]).upper()
    )
    restype = attr.evolve(restype, io_bond_orders=overrides)
    pos, tbl = prot.GetConformer().GetPositions(), Chem.GetPeriodicTable()
    rt_names = {a.name for a in restype.atoms}
    at_els: dict[str, str] = {}
    charges, coords, radii = {}, {}, {}
    for at in atom_types:
        if (prev := at_els.setdefault(at.atom_type, at.element)) != at.element:
            raise RuntimeError(
                f"{ligand_info.res_name}: inconsistent element assignment "
                f"for atom type {at.atom_type} ({prev} vs {at.element})"
            )
        if at.atom_name in rt_names:
            charges[at.atom_name] = charge_by_idx[at.index]
            coords[at.atom_name] = pos[at.index]
            radii[at.atom_name] = tbl.GetRcovalent(at.element)
    if miss := sorted(rt_names - charges.keys()):
        raise RuntimeError(
            f"{ligand_info.res_name}: missing partial charges for atoms: {miss}"
        )
    return LigandPreparation(
        residue_type=restype,
        partial_charges=charges,
        cartbonded_params=_build_cartbonded_params(
            restype, coords=coords, covalent_radii=radii
        ),
        atom_type_elements=at_els,
    )


def _prepare_polymer_residue(
    atom_array,
    canonical_ordering,
    param_db: Optional[ParameterDatabase] = None,
    *,
    ph: float = 7.4,
    profile=None,
    connection_atoms=None,
    seed: int | None = None,
    conformer_execution=None,
) -> LigandPreparation:
    """Cap a polymer residue, type it as a ligand, then restore connections."""
    from tmol_core.ligand import (
        _polymer_builder as builder,
        _terminus_patches as termini,
    )

    param_db = _require_param_db(param_db)
    chemdb = param_db.chemical
    polymer._require_residue_bonds(atom_array)
    if profile is None:
        profile = polymer._profile_for_atom_array(atom_array, connection_atoms, chemdb)
    if profile is None:
        if connection_atoms and len(connection_atoms) == 1:
            known = next(iter(connection_atoms))
            raise LigandPreparationError(
                f"{atom_array.res_name[0]}: bonded to a neighbour only at "
                f"{known}, and its chemistry does not say where the "
                "backbone's other end is. Prepare it "
                "once with prepare_polymer_residue(..., connection_atoms="
                f'("{known}", <other end>)), save it with write_params_file, '
                "and pass that file as params_files"
            )
        raise LigandPreparationError(
            f"{atom_array.res_name[0]}: declared a polymer residue but its atoms "
            "match no supported backbone"
        )
    res_name = str(atom_array.res_name[0])
    observed = atom_array.atom_name[np.isfinite(atom_array.coord).all(axis=1)]
    if (res := _with_resolved_coordinates(atom_array, res_name)) is not None:
        atom_array = res
    bb_names = polymer._canonical_backbone_renames(
        atom_array, profile, chemdb, connection_atoms
    )
    aliases = ()
    if bb_names:
        atom_array = atom_array.copy()
        for i, n in enumerate(atom_array.atom_name):
            atom_array.atom_name[i] = bb_names.get(str(n), n)
        aliases = tuple(
            AtomAlias(name=c, alt_name=a) for a, c in sorted(bb_names.items())
        )
    atom_array = polymer._complete_backbone_from_reference(
        atom_array, profile, param_db
    )
    if (res := _with_resolved_coordinates(atom_array, res_name)) is None:
        unres = sorted(
            map(str, atom_array.atom_name[np.isnan(atom_array.coord).any(axis=-1)])
        )
        raise LigandPreparationError(
            f"{atom_array.res_name[0]}: {', '.join(unres)} are declared "
            "but unresolved, and no component definition can place them. "
            "Preparing the residue without them would define a different "
            "molecule, and placing them arbitrarily would assert a "
            "stereochemistry nothing observed. Supply a structure that "
            "resolves them, or prebuilt params via params_files"
        )
    atom_array = res
    observed = {bb_names.get(n, n) for n in observed}
    capped, cap_names = polymer._cap_residue(
        atom_array, profile, rebuilt=set(atom_array.atom_name) - observed
    )
    if not (detected := _detect_nonstandard_residues(capped, canonical_ordering)):
        raise LigandPreparationError(
            f"{atom_array.res_name[0]}: capped residue was not detected as "
            "non-standard; is its name already in the database?"
        )
    is_aa = profile.polymer_type == "amino_acid"
    prep = _prepare_ligand_via_smiles(
        detected[0],
        ph=ph,
        seed=seed,
        assign_ring_chis=is_aa,
        generate_heavy_chi_samples=is_aa,
        conformer_execution=conformer_execution,
    )
    ref = polymer._reference_residue(chemdb, profile)
    ct = prep.residue_type
    by_type = {**_atom_type_elements(chemdb), **(prep.atom_type_elements or {})}
    els = {a.name: by_type.get(a.atom_type, "") for a in ct.atoms}
    lib_names = {m.residue_name for m in param_db.scoring.dun.dun_lookup}

    def new_types(r):
        return _collect_new_atom_types(
            chemdb, r, atom_type_elements=prep.atom_type_elements
        )

    at_idx = {a.name: a for a in (*chemdb.atom_types, *new_types(ct))}
    rt, renamed = builder._to_polymer_residue_type(
        ct,
        _ideal_coords_by_name(ct),
        profile,
        ref,
        els,
        cap_names,
        rotamer_references=_cached_profiles(chemdb, lib_names),
        atom_type_index=at_idx,
    )
    if aliases:
        rt = attr.evolve(rt, atom_aliases=rt.atom_aliases + aliases)
    if profile.backbone_type in ("dna", "rna"):
        rt = attr.evolve(
            rt, na_base_reference=polymer._na_base_reference(rt, profile, chemdb)
        )
    kept = {a.name for a in rt.atoms}
    charges = {
        renamed.get(n, n): q
        for n, q in prep.partial_charges.items()
        if renamed.get(n, n) in kept
    }
    cart = _build_cartbonded_params(rt)
    ring_atom = (
        polymer._ring_nitrogen_angle_atom(atom_array, connection_atoms)
        if profile.name != "cap"
        else None
    )
    refs = {
        act: canon
        for m in polymer._noncanonical_junction_substitutions(rt, at_idx, atom_array)
        for canon, act in m.items()
        if act != canon
    }
    if refs:
        rt = attr.evolve(
            rt,
            atoms=tuple(
                attr.evolve(a, cartbonded_reference=refs.get(a.name)) for a in rt.atoms
            ),
        )
    cart = builder._add_capped_junction_parameters(
        cart, prep.cartbonded_params, profile, kept, renamed, refs, els
    )
    if ring_atom is not None and ring_atom in kept:
        rows = polymer._substituted_wildcard_rows(
            param_db.scoring.cartbonded,
            (polymer._CANONICAL_RING_ATOM,),
            ring_atom,
            kept,
        )
        cart = attr.evolve(
            cart,
            **{
                field: getattr(cart, field)
                + tuple(
                    attr.evolve(p, **{f"atm{i}": n for i, n in enumerate(atoms, 1)})
                    for atoms, p in rows[group]
                )
                for group, field, _, _ in polymer._WILDCARD_GROUPS
            },
        )
    patches, var_charges = (), None
    if profile.backbone_type in ("nonstandard_aa", "nonstandard_na") and (
        gen := termini._terminus_patches(chemdb, rt, profile, atom_array, ph, charges)
    ):
        patched = chemdb.with_added_residues(
            [rt],
            atom_types=(*chemdb.atom_types, *new_types(rt)),
            variants=[p for p, _, _ in gen],
        )
        patches, var_charges = termini._patches_with_charges(patched, rt, gen)
    return LigandPreparation(
        residue_type=rt,
        partial_charges=charges,
        cartbonded_params=cart,
        atom_type_elements=prep.atom_type_elements,
        adds_patches=patches,
        variant_partial_charges=var_charges or None,
    )


def _ideal_coords_by_name(residue_type) -> dict:
    """Retain the single precision used for polymer geometry."""
    return full_ideal_coords(residue_type, dtype=np.float32)


def _missing_cif_heavy_atom_names(
    prep: LigandPreparation, cif_heavy_names: set[str]
) -> set[str]:
    """Return authored heavy-atom names absent from the prepared residue."""
    if not cif_heavy_names:
        return set()
    els = prep.atom_type_elements or {}
    return cif_heavy_names - {
        a.name
        for a in prep.residue_type.atoms
        if (els.get(a.atom_type) or "").upper() != "H"
    }


def _cacheable_seed(seed: object) -> bool:
    return (
        isinstance(seed, (int, np.integer))
        and not isinstance(seed, bool)
        and int(seed) >= 0
    )


def _ligand_prep_cache_allowed() -> bool:
    global _LAST_SEEDED_COORD_GEN
    if any(
        getattr(m, orig.__name__, None) is not orig for m, orig in _CACHE_GUARDED_ATTRS
    ):
        return False
    gen = _rdkit_backend._SEEDED_COORDINATES_GENERATION
    if gen != _LAST_SEEDED_COORD_GEN:
        with _LIGAND_PREP_CACHE_LOCK:
            if gen != _LAST_SEEDED_COORD_GEN:
                _LIGAND_PREP_CACHE.clear()
                _LAST_SEEDED_COORD_GEN = gen
    return True


def _standard_execution(execution):
    ex = current_conformer_execution() if execution is None else execution
    return ex is None or ex is _numpy_conformer


def _prepare_ligand_via_smiles(
    ligand_info: NonStandardResidueInfo,
    *,
    ph: float,
    protonate: bool = True,
    seed: int | None = None,
    assign_ring_chis: bool = False,
    generate_heavy_chi_samples: bool = False,
    input_hydrogen_names: bool = True,
    geometry: str = "optimize",
    conformer_execution=None,
) -> LigandPreparation:
    """Prepare one ligand through the CIF -> SMILES -> mol2 -> params pipeline."""
    arr = ligand_info.atom_array[np.argsort(ligand_info.atom_array.atom_name)]
    ligand_info = attr.evolve(ligand_info, **_array_fields(arr, copy_coords=False))
    smiles = ligand_smiles_from_atom_array(
        arr,
        res_name=ligand_info.res_name,
        with_atom_map=True,
        keep_hydrogens=not protonate and not ligand_info.covalently_linked,
    )
    cache_key = path = cached = None
    if _cacheable_seed(seed) and _ligand_prep_cache_allowed():
        ex = (
            current_conformer_execution()
            if conformer_execution is None
            else conformer_execution
        )
        ckey = (
            (arr.coord.dtype.str, arr.coord.shape, arr.coord.tobytes())
            if geometry == "keep"
            else None
        )
        bbytes = None if arr.bonds is None else arr.bonds.as_array().tobytes()
        leaving = tuple(sorted(_leaving_atom_names(arr, ligand_info.res_name)))
        cache_key = (
            smiles,
            ligand_info.res_name,
            ligand_info.atom_names,
            ligand_info.elements,
            float(ph),
            bool(protonate),
            int(seed),
            geometry,
            ckey,
            bbytes,
            leaving,
            bool(assign_ring_chis),
            bool(generate_heavy_chi_samples),
            bool(input_hydrogen_names),
            ex,
        )
        with _LIGAND_PREP_CACHE_LOCK:
            if (cached := _LIGAND_PREP_CACHE.get(cache_key)) is not None:
                _LIGAND_PREP_CACHE.move_to_end(cache_key)
                return cached
        if not _LAST_SEEDED_COORD_GEN and _standard_execution(ex):
            path = _cache_path(cache_key[:-1])
            cached = _load(path)
    try:
        prep = (
            cached
            if cached is not None
            else _prepare_smiles(
                smiles,
                ligand_info.res_name,
                ph,
                protonate,
                seed,
                conformer_execution,
                name_source=ligand_info,
                geometry=geometry,
                assign_ring_chis=assign_ring_chis,
                generate_heavy_chi_samples=generate_heavy_chi_samples,
                input_hydrogen_names=input_hydrogen_names,
            )
        )
    except Exception as err:
        raise ValueError(
            f"{ligand_info.res_name}: failed to prepare ligand via SMILES "
            f"{smiles!r}: {err}"
        ) from err
    cif_heavy = {
        n
        for n, e in zip(ligand_info.atom_names, ligand_info.elements)
        if str(e).strip().upper() not in _HYDROGEN_ELEMENTS
    }
    if miss := sorted(_missing_cif_heavy_atom_names(prep, cif_heavy)):
        raise ValueError(
            f"{ligand_info.res_name}: generated chemistry does not cover authored "
            f"source heavy-atom names: {', '.join(miss)}"
        )
    if cache_key is not None and _ligand_prep_cache_allowed():
        if cached is None and not _LAST_SEEDED_COORD_GEN:
            _store(path, prep)
        with _LIGAND_PREP_CACHE_LOCK:
            _LIGAND_PREP_CACHE[cache_key] = prep
            _LIGAND_PREP_CACHE.move_to_end(cache_key)
            while len(_LIGAND_PREP_CACHE) > _LIGAND_PREP_CACHE_MAXSIZE:
                _LIGAND_PREP_CACHE.popitem(last=False)
    return prep


def _polymer_connection_atoms(res_name, lig, canonical_ordering, chemdb):
    """Return ``{atom: "down" | "up"}`` for polymer backbone attachments."""
    classes = canonical_ordering.restype_io_equiv_classes
    if res_name in classes:
        ci, eq = canonical_ordering.polymer_conn_inds, classes.index(res_name)
        names = canonical_ordering.restypes_ordered_atom_names[res_name]
        return {
            names[idx]: name
            for name, idx in (
                ("down", ci.down_atom_for_co_restype[eq]),
                ("up", ci.up_atom_for_co_restype[eq]),
            )
            if idx >= 0
        }
    if lig is None:
        return {}
    arr, conns = lig.atom_array, lig.connection_atom_names
    prof = polymer._profile_for_atom_array(arr, conns, chemdb)
    if prof is None and len(conns or ()) > 2:
        els = dict(zip(arr.atom_name, arr.element))
        pairs = {
            frozenset((n, c))
            for n in conns
            if els[n] == "N"
            for c in (polymer._chain_end_candidates(arr, n) or ())
            if c in conns
        }
        profs = [
            p
            for pair in pairs
            if (p := polymer._profile_for_atom_array(arr, pair, chemdb)) is not None
        ]
        shortest = min((len(p.mainchain_atoms) for p in profs), default=None)
        if len(best := [p for p in profs if len(p.mainchain_atoms) == shortest]) == 1:
            prof = best[0]
    return {} if prof is None else {a: n for n, a in prof.connections}


def _conjugation_atoms(lig, polymer_ports, any_instance=False):
    """Return attachment atom names outside ordinary up-to-down polymer links."""
    from tmol_core.ligand._conjugate_model import _is_polymer_link

    own, check = polymer_ports.get(lig.res_name, {}), (all if any_instance else any)
    return frozenset(
        a
        for a, ps in (lig.connection_partners or {}).items()
        if not check(
            _is_polymer_link(own.get(a), polymer_ports[n].get(o)) for n, o in ps
        )
    )


def _retain_polymer_connected_ports(ports, ligands):
    """Keep one-port cap profiles only when reachable from a polymer chain."""
    nbs = {n: set() for n in ports}
    members = {
        n
        for n, atoms in ports.items()
        if atoms
        and (
            n not in ligands
            or ligands[n].in_polymer_entity
            or _is_polymer_linking_component_type(ligands[n].component_type)
            or len(atoms) > 1
        )
    }
    for n, lig in ligands.items():
        for a, ps in (lig.connection_partners or {}).items():
            for partner, oa in ps:
                if a in ports[n] and oa in ports[partner]:
                    nbs[n].add(partner)
                    nbs[partner].add(n)
    pending = list(members)
    while pending:
        for p in nbs[pending.pop()] - members:
            members.add(p)
            pending.append(p)
    return {n: atoms if n in members else {} for n, atoms in ports.items()}


def _attachment_site(array, index):
    return str(array.res_name[index]).strip(), str(array.atom_name[index]).strip()


def _cross_pairs(bonds, starts):
    pairs = bonds[:, :2]
    res = np.searchsorted(starts, pairs, side="right")
    return pairs[res[:, 0] != res[:, 1]]


def _bond_lengths_by_site(atom_array):
    """Finite, positive measurements of declared cross-residue bonds."""
    if atom_array.bonds is None or not len(bonds := atom_array.bonds.as_array()):
        return {}
    starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    lengths = {}
    for s in range(0, len(bonds), 4096):
        pairs = _cross_pairs(bonds[s : s + 4096], starts)
        pts = atom_array.coord[pairs]
        ok = np.isfinite(pts).all(axis=(1, 2))
        pairs, pts = pairs[ok], pts[ok]
        for (a, b), dist in zip(pairs, np.linalg.norm(pts[:, 0] - pts[:, 1], axis=1)):
            if np.isfinite(dist) and dist > 0:
                lengths[_attachment_site(atom_array, a)] = float(dist)
                lengths[_attachment_site(atom_array, b)] = float(dist)
    return lengths


def _add_patches(prep, patches, charges):
    return replace(
        prep,
        adds_patches=(*prep.adds_patches, *patches),
        variant_partial_charges={**(prep.variant_partial_charges or {}), **charges},
    )


def _canonical_conjugation_sites(atom_array, chemical_database):
    """Undeclared attachment sites on existing types, including canonical pairs."""
    from tmol_core.ligand._conjugate_model import _attachment_connection_name

    if atom_array.bonds is None:
        return {}
    defs, prep_sites, dslf = {}, set(), set()
    for rt in chemical_database.residues:
        is_base = rt.name == rt.base_name
        if is_base:
            defs[rt.name] = rt
        for c in rt.connections:
            if c.name.startswith(CONJUGATION_PREFIX):
                prep_sites.add((rt.io_equiv_class, c.atom))
            elif is_base and c.name == "dslf":
                dslf.add((rt.io_equiv_class, c.atom))
    for rt in tuple(defs.values()):
        defs.setdefault(rt.io_equiv_class, rt)
    starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    sites = {}
    for pair in _cross_pairs(atom_array.bonds.as_array(), starts):
        if all(
            (str(atom_array.res_name[i]), str(atom_array.atom_name[i])) in dslf
            for i in pair
        ):
            continue
        for i, p in (pair, pair[::-1]):
            i, p = int(i), int(p)
            name, atom = str(atom_array.res_name[i]), str(atom_array.atom_name[i])
            if (res := defs.get(name)) is None:
                continue
            conn = _attachment_connection_name(
                atom_array, i, p, res, defs.get(str(atom_array.res_name[p]))
            )
            if conn not in ("up", "down") and (name, atom) not in prep_sites:
                sites.setdefault(name, set()).add(atom)
    return sites


def _conjugation_chemistry(atom_array, chemical_database, ph):
    """Attachment states and missing frames from the chemistry used for scoring."""
    from rdkit.Chem import AllChem
    from tmol_core.ligand._conjugate_model import _iter_capped_conjugate_models
    from tmol_core.ligand._connection_params import _model_identity, _protonated_model

    if atom_array.bonds is None:
        return {}, {}, {}
    counts, btypes, open_geom, seen, sites = {}, {}, {}, set(), {}
    free = {
        rt.io_equiv_class: rt
        for rt in chemical_database.residues
        if rt.name == rt.base_name
    }
    for model in _iter_capped_conjugate_models(atom_array, chemical_database):
        if (ident := _model_identity(model)) in seen:
            continue
        seen.add(ident)
        props = None
        mol, mapping = _protonated_model(model, ph)
        loc_by_mol = {v: k for k, v in mapping.items()}
        loc_by_src = {
            int(s): i for i, s in enumerate(model.source_atom_indices) if s >= 0
        }
        for first, second, _ in model.connections:
            a, b = mapping[loc_by_src[first]], mapping[loc_by_src[second]]
            order = str(mol.GetBondBetweenAtoms(a, b).GetBondType())
            for src, ptr, ctr, rem in ((first, second, a, b), (second, first, b, a)):
                key = _attachment_site(atom_array, src)
                atom = mol.GetAtomWithIdx(ctr)
                cnt = sum(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())
                site = (
                    f"{atom_array.chain_id[src]}:{atom_array.res_id[src]}"
                    f"{atom_array.ins_code[src]} {key[1]} bonded to "
                    f"{atom_array.res_name[ptr]} {atom_array.atom_name[ptr]}"
                )
                prev, prev_o, prev_s = (
                    counts.setdefault(key, cnt),
                    btypes.setdefault(key, order),
                    sites.setdefault(key, site),
                )
                if (prev, prev_o) != (cnt, order):
                    raise ValueError(
                        f"Incompatible conjugate chemistry for {key}: "
                        f"{prev_s} keeps {prev} H with a {prev_o} attachment, "
                        f"{site} keeps {cnt} H with a {order} attachment; "
                        "distinct chemistry needs distinct residue identities"
                    )
                if atom.GetAtomicNum() == 8 and atom.GetDegree() == 2 and cnt == 0:
                    rt = free.get(key[0])
                    if rt is None or sum(key[1] in b[:2] for b in rt.bonds) != 1:
                        continue
                    if props is None:
                        props = AllChem.MMFFGetMoleculeProperties(
                            mol, mmffVariant="MMFF94"
                        )
                        if props is None:
                            raise ValueError(
                                "MMFF94 does not cover this capped conjugate"
                            )
                    loc = next(
                        n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() != rem
                    )
                    ang = props.GetMMFFAngleBendParams(mol, loc, ctr, rem)
                    bnd = props.GetMMFFBondStretchParams(mol, ctr, rem)
                    if ang is not None and bnd is not None and 0 < ang[2] < 180:
                        val = (
                            str(model.atom_array.atom_name[loc_by_mol[loc]]),
                            np.deg2rad(ang[2]),
                            bnd[2],
                        )
                        if open_geom.setdefault(key, val) != val:
                            raise ValueError(
                                f"Incompatible attachment geometry for {key}"
                            )
    return counts, btypes, open_geom


def _canonical_conjugation_parameters(param_db, sites, lengths, site_data):
    """Patches and charges for the database residues a component attaches to."""
    from tmol_core.ligand._parameter_replacements import _baseline_charges

    chemdb = param_db.chemical
    variants, charges, q_idx, q_by_res = [], {}, {}, {}
    for e in param_db.scoring.elec.atom_charge_parameters:
        q_idx[(e.res, e.atom)] = e.charge
        q_by_res.setdefault(e.res, {})[e.atom] = e.charge
    bonded = param_db.scoring.cartbonded.residue_params
    nterm_by_base, bases = {}, {}
    for rt in chemdb.residues:
        if rt.name.split(":")[1:] == ["nterm"]:
            nterm_by_base[rt.base_name] = rt
        if rt.name == rt.base_name and rt.name in bonded:
            bases.setdefault(rt.io_equiv_class, []).append(rt)
    for res_name, partners in sorted(sites.items()):
        if not (rts := bases.get(res_name)):
            logger.warning(
                "No base residue type for conjugation site %s; its attachments "
                "are not parameterized",
                res_name,
            )
            continue
        for rt in rts:
            base = q_by_res.get(rt.name, {})
            conns = {c.atom: c.name for c in rt.connections}
            term = nterm_by_base.get(rt.base_name)
            for atom in sorted(partners):
                site = site_data(res_name, atom)
                cnt = site["n_hydrogens"]
                is_term_n = (
                    term is not None
                    and conns.get(atom) == "down"
                    and cnt is not None
                    and cnt > len(conjugation._hydrogens_on(rt, atom, chemdb))
                )
                try:
                    patch, disp = conjugation._patch_and_displaced_atoms(
                        term if is_term_n else rt,
                        atom,
                        chemdb,
                        lengths.get((res_name, atom)),
                        **site,
                    )
                except ValueError as err:
                    logger.info("No attachment patch for %s.%s: %s", rt.name, atom, err)
                    continue
                if patch is not None and is_term_n:
                    patch = conjugation._combined_terminal_conjugation_patch(
                        rt, term, patch, chemdb
                    )
                if patch is None:
                    continue
                src_q = _baseline_charges(q_idx, term) if is_term_n else base
                if delta := conjugation._attachment_charge(atom, disp, src_q):
                    charges[f"{rt.name}:{patch.display_name}"] = delta
                elif is_term_n:
                    raise StopIteration
                variants.append(patch)
    return tuple(variants), charges


def _backbone_connections(lig, conjugations):
    names = lig.connection_atom_names
    return None if names is None else names - (conjugations or frozenset())


def _routes_to_polymer_path(
    lig: NonStandardResidueInfo, chemdb=None, conjugations=None
) -> bool:
    """Return whether ``lig`` should be prepared via the polymer residue path."""
    if not lig.covalently_linked or (
        conjugations is not None
        and conjugations >= (lig.connection_atom_names or set())
    ):
        return False
    if lig.in_polymer_entity or _is_polymer_linking_component_type(lig.component_type):
        return True
    return (
        polymer._profile_for_atom_array(
            lig.atom_array, _backbone_connections(lig, conjugations), chemdb
        )
        is not None
    )


def _ligand_unsupported_reason(
    lig: NonStandardResidueInfo, supported_elements: set[str], is_polymer: bool = False
) -> str | None:
    if lig.chemistry_problem:
        return lig.chemistry_problem
    els = {e.strip() for e in lig.elements}
    if metals := sorted({e.capitalize() for e in els if e.upper() in METAL_ELEMENTS}):
        return (
            f"{lig.res_name}: ligands containing metal atoms ({metals}) "
            "are not supported"
        )
    if bad := sorted({e.capitalize() for e in els if e} - supported_elements):
        return (
            f"{lig.res_name}: ligands containing unsupported element(s) "
            f"({', '.join(bad)}) are not supported; tmol has no atom types for them"
        )
    return None


def _array_fields(array, *, copy_coords=True):
    return dict(
        atom_array=array,
        atom_names=tuple(map(str, array.atom_name)),
        elements=tuple(map(str, array.element)),
        coords=array.coord.copy() if copy_coords else array.coord,
    )


def _covalently_bonded_copy(lig, atom_array) -> bool:
    sub = lig.atom_array
    if not lig.connection_atom_names or atom_array.bonds is None or not len(sub):
        return False
    own = (
        (atom_array.chain_id == sub.chain_id[0])
        & (atom_array.res_id == sub.res_id[0])
        & (atom_array.ins_code == sub.ins_code[0])
        & (atom_array.res_name == sub.res_name[0])
    )
    a, b, kind = atom_array.bonds.as_array().T.astype(np.int64)
    across = own[a] != own[b]
    far = np.where(own[a[across]], b[across], a[across])
    el = np.char.upper(atom_array.element[far].astype(str))
    return bool(
        np.any(
            ~np.isin(el, sorted(METAL_ELEMENTS))
            & (kind[across] != int(struc.BondType.COORDINATION))
        )
    )


def _open_valence(array: struc.AtomArray, bonded_out=frozenset()) -> np.ndarray:
    """The heavy atoms of ``array`` with fewer hydrogens than their charge asks."""
    closed = np.zeros(array.array_length(), dtype=bool)
    cats = array.get_annotation_categories()
    if array.bonds is None or "charge" not in cats:
        return closed
    els = np.char.upper(array.element.astype(str))
    is_h = np.isin(els, _HYDROGEN_ELEMENTS)
    carrier = np.isin(els, ("C", "N", "O", "S", "P", "B", "SE"))
    if _FORMAL_CHARGE_SPECIFIED_ANNOTATION in cats:
        carrier &= array.get_annotation(_FORMAL_CHARGE_SPECIFIED_ANNOTATION).astype(
            bool
        )
    carrier &= ~np.isin(array.atom_name, list(bonded_out))
    mol = Chem.RWMol()
    for el, formal in zip(array.element, array.charge):
        atom = Chem.Atom(str(el).capitalize())
        atom.SetFormalCharge(int(formal))
        mol.AddAtom(atom)
    for a, b, kind in array.bonds.as_array():
        if kind == struc.BondType.COORDINATION:
            continue
        if (order := _BOND_ORDERS.get(struc.BondType(kind))) is None:
            return closed
        a, b = int(a), int(b)
        mol.AddBond(a, b, order)
        if order == Chem.BondType.AROMATIC:
            mol.GetBondBetweenAtoms(a, b).SetIsAromatic(True)
            mol.GetAtomWithIdx(a).SetIsAromatic(True)
            mol.GetAtomWithIdx(b).SetIsAromatic(True)
    for atom in mol.GetAtoms():
        atom.SetNoImplicit(bool(is_h[atom.GetIdx()]) or not carrier[atom.GetIdx()])
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Chem.KekulizeException:
        return closed
    mol.UpdatePropertyCache(strict=False)
    return np.array([a.GetNumImplicitHs() > 0 for a in mol.GetAtoms()])


def _placeholder_coords(array: struc.AtomArray) -> np.ndarray:
    """Unresolved atoms 1.4 A from a placed neighbour, away from its placed atoms."""
    coord = array.coord.copy()
    placed = np.isfinite(coord).all(axis=-1)
    if placed.all() or not placed.any() or array.bonds is None:
        return coord
    adj = array.bonds.get_all_bonds()[0]
    while not placed.all():
        progressed = False
        for i in np.flatnonzero(~placed):
            if (p := next((x for x in adj[i] if x >= 0 and placed[x]), None)) is None:
                continue
            nbs = adj[p][adj[p] >= 0]
            others = [x for x in nbs if placed[x]]
            away = coord[p] - (coord[others].mean(axis=0) if others else coord[p] - 1.0)
            if (norm := np.linalg.norm(away)) < 1e-3:
                away, norm = np.array([1.0, 0.0, 0.0]), 1.0
            d = away / norm + np.array([0.3, -0.2, 0.25]) * (len(nbs) - len(others) - 1)
            coord[i] = coord[p] + 1.4 * d / np.linalg.norm(d)
            placed[i] = progressed = True
        if not progressed:
            break
    return coord


def _as_free_molecule(lig, ph, bonded_out=frozenset(), *, bonded_copy=False):
    """``lig`` with the hydrogens AtomWorks gives it as a free molecule at ``ph``."""
    arr, open_sites = lig.atom_array, None
    if not bonded_copy and np.isfinite(arr.coord).all():
        open_sites = _open_valence(arr, bonded_out)
        if not open_sites.any():
            return lig
    is_h = np.isin(arr.element, _HYDROGEN_ELEMENTS)
    heavy = arr[~is_h]
    unres = ~np.isfinite(heavy.coord).all(axis=-1)
    decl = None
    if is_h.any() and arr.bonds is not None:
        if open_sites is None:
            open_sites = _open_valence(arr, bonded_out)
        reopen = (
            unres
            | np.isin(heavy.atom_name, list(lig.connection_atom_names or ()))
            | open_sites[~is_h]
        )
        a, b = heavy.bonds.as_array()[:, :2].T.astype(np.int64)
        reopen[np.r_[a[unres[b]], b[unres[a]]]] = True
        decl = np.where(reopen, -1, _hydrogens_by_parent(arr)[~is_h])
    stand_in = heavy.copy()
    stand_in.coord = _placeholder_coords(heavy)
    prot = _with_atomworks_hydrogens(stand_in, ph=ph, hydrogens=decl)
    prot.res_name[:] = heavy.res_name[0]
    if (names := {str(n) for n in heavy.atom_name[unres]}) and prot.bonds is not None:
        ph_mask = np.isin(prot.element, _HYDROGEN_ELEMENTS)
        lost = np.isin(prot.atom_name, list(names)) & ~ph_mask
        for h in np.flatnonzero(ph_mask):
            if lost[prot.bonds.get_bonds(int(h))[0]].any():
                lost[h] = True
        prot.coord[lost] = np.nan
    return attr.evolve(lig, **_array_fields(prot))


def _hydrogen_state(array: struc.AtomArray, reopened) -> dict:
    heavy = ~np.isin(np.char.upper(array.element.astype(str)), _HYDROGEN_ELEMENTS)
    ok = np.isfinite(array.coord).all(axis=-1)
    kept = heavy & ok & ~np.isin(array.atom_name, list(reopened))
    cnt, ps = _hydrogens_by_parent(array), array.bonds.get_all_bonds()[0]
    kept &= ~((ps >= 0) & ~ok[ps]).any(axis=-1)
    return {
        str(array.atom_name[i]): (
            int(cnt[i]),
            frozenset(str(array.atom_name[j]) for j in ps[i] if j >= 0 and heavy[j]),
        )
        for i in np.flatnonzero(kept)
    }


def _state_variants(lig, base, atom_array, options):
    copies = [
        (a, b)
        for a, b in _residue_ranges(atom_array)
        if str(atom_array.res_name[a]) == lig.res_name
    ]
    if len(copies) <= 1:
        return []
    out_of = _bonded_out(
        atom_array,
        struc.get_all_residue_positions(atom_array),
        atom_array.bonds.as_array(),
    )
    linked = frozenset(
        atom_array.atom_name[out_of & (atom_array.res_name == lig.res_name)]
    ) | (lig.connection_atom_names or frozenset())
    states, variants = [_hydrogen_state(lig.atom_array, linked)], []
    for a, b in copies:
        cp = atom_array[a:b]
        st, kinds = _hydrogen_state(cp, linked), cp.bonds.as_array()[:, 2]
        if (
            any(
                all(
                    k[n] == got for n, got in st.items() if n in k and k[n][1] == got[1]
                )
                for k in states
            )
            or out_of[a:b].any()
            or not len(kinds)
            or (kinds == struc.BondType.ANY).any()
        ):
            continue
        info = attr.evolve(lig, **_array_fields(cp.copy()))
        try:
            prep = _prepare_ligand_via_smiles(
                _as_free_molecule(info, options["ph"]), **options
            )
        except Exception as err:  # noqa: BLE001
            logger.warning(
                "%s: no type for a copy's hydrogen state (%s)", lig.res_name, err
            )
            continue
        graph = sorted((n, h, sorted(nb)) for n, (h, nb) in st.items())
        name = (
            f"{base.residue_type.base_name}_"
            f"{hashlib.sha1(repr(graph).encode()).hexdigest()[:6].upper()}"
        )
        states.append(st)
        variants.append(
            replace(
                prep,
                residue_type=attr.evolve(
                    prep.residue_type,
                    name=name,
                    base_name=name,
                    io_equiv_class=base.residue_type.io_equiv_class,
                ),
            )
        )
    return variants


def prepare_ligands(  # noqa: C901
    atom_array: struc.AtomArray,
    ph: float = 7.4,
    params_files: list[str] | None = None,
    params_output: str | None = None,
    chem_comp_types: dict[str, str] | None = None,
    coordinating_atoms: dict[str, frozenset[str]] | None = None,
    seed: int | None = None,
    param_db: Optional[ParameterDatabase] = None,
    *,
    strict_atom_types: bool = False,
    strict_ligands: bool = True,
    input_hydrogen_names: bool = True,
    return_fragment_definitions: bool = False,
    return_cut_partners: bool = False,
    conformer_execution: ConformerExecution | None = None,
) -> tuple:
    """Prepare nonstandard residues and their attachments in a new database.

    Returns ``(param_db, canonical_ordering)``, followed by requested fragment
    definitions and cut partner names in that order. The input database is
    unchanged. Connected capped models supply attachment typing and bonded
    parameters while preserving residue charges and explicit connections.
    """
    if isinstance(atom_array, struc.AtomArrayStack):
        if len(atom_array) != 1:
            raise TypeError(
                "prepare_ligands expects a single AtomArray, not an "
                f"AtomArrayStack with {len(atom_array)} models. "
                "Select a single model first (e.g. stack[0])."
            )
        atom_array = atom_array[0]
    param_db = _require_param_db(param_db)
    if PROTONATION_VARIANT not in atom_array.get_annotation_categories():
        atom_array = _with_atomworks_hydrogens(
            atom_array, ph=ph, forms=_database_forms(param_db.chemical)
        )
    _assert_prepared_names_cover(atom_array, param_db)

    from tmol_core.ligand import _fragmentation as frag_api

    layouts, first_res, ann = {}, {}, frag_api.FRAGMENT_ID_ANNOTATION
    if ann in atom_array.get_annotation_categories():
        for a, b in _residue_ranges(atom_array):
            name, res = str(atom_array.res_name[a]), atom_array[a:b]
            ids = frag_api._fragment_ids_from_atom_array(res)
            lay = (
                None
                if ids is None
                else sorted(zip(map(str, res.atom_name), map(int, ids)))
            )
            if layouts.setdefault(name, lay) != lay:
                raise LigandPreparationError(
                    f"{name}: all residues with the same name must use the "
                    f"same {ann} annotation"
                )
            first_res.setdefault(name, res)

    def inject(preps):
        return _inject_ligand_preparations(
            param_db, preps, strict_atom_types=strict_atom_types
        )

    params_preps: list[LigandPreparation] = []
    if params_files:
        from tmol_core.ligand._params_file import _load_params_files

        params_preps = _load_params_files(params_files)
        param_db = inject(params_preps)
    sources = {p.residue_type.name: p for p in params_preps}
    if layouts:
        existing = {r.name: r for r in param_db.chemical.residues}
        for name, lay in layouts.items():
            if lay is not None and name not in sources and name in existing:
                sources[name] = _db_residue_preparation(
                    param_db, existing[name], build_missing_cartbonded=True
                )
    co = _rebuild_canonical_ordering(param_db)
    defs, frags, src_names = {}, [], set()

    def add_frag(lig_name, prep, source):
        try:
            defn = frag_api._build_ligand_fragment_definition(prep, source)
        except Exception as err:
            raise LigandPreparationError(
                f"{lig_name}: invalid {ann} annotation ({err})"
            ) from err
        if lig_name not in defs and defn is not None:
            defs[lig_name] = defn
            frags.extend(defn.fragment_preparations)

    def pack(db, ordering, partners):
        return (
            db,
            ordering,
            *((tuple(defs.values()),) if return_fragment_definitions else ()),
            *((frozenset(partners),) if return_cut_partners else ()),
        )

    def finish(preps=None, partners=frozenset()):
        db, recs, repls = _prepare_conjugate_params(
            atom_array, param_db, ph, strict_ligands=strict_ligands
        )
        ordering = (
            _rebuild_canonical_ordering(db) if preps or db is not param_db else co
        )
        if params_output:
            from tmol_core.ligand._params_io import write_params_file

            exp = list(params_preps)
            if preps:
                src_names.add(preps[0].residue_type.name)
                exp.extend(p for p in preps if p.residue_type.name in src_names)
            exp.extend(repls)
            if recs and not exp:
                rt = next(
                    r for r in db.chemical.residues if r.name == recs[0].block_type1
                )
                exp.append(_db_residue_preparation(db, rt, with_baseline_sha256=True))
            if exp:
                exp[0] = replace(
                    exp[0], connection_params=(*exp[0].connection_params, *recs)
                )
                write_params_file(exp, params_output)
                logger.info("Wrote params to %s", params_output)
        return pack(db, ordering, partners)

    for name, prep in sources.items():
        if name in first_res:
            add_frag(name, prep, first_res[name])
    if defs:
        _assert_fragment_names_available(param_db, frags)
        param_db = inject(frags)
        co = _rebuild_canonical_ordering(param_db)

    ligands = _detect_nonstandard_residues(
        atom_array, co, chem_comp_types=chem_comp_types
    )
    chemdb = param_db.chemical
    canon_sites = _canonical_conjugation_sites(atom_array, chemdb)
    if not ligands and not canon_sites:
        logger.info("No non-standard residues detected")
        return finish()
    logger.info("Found %d non-standard residue type(s) to prepare", len(ligands))
    sup_els = {
        at.element.strip().capitalize()
        for at in chemdb.atom_types
        if at.element and at.element.strip()
    }
    preps, frag_srcs = [], []
    by_name = {lig.res_name: lig for lig in ligands}
    pnames = set(by_name) | {
        n
        for lig in ligands
        for ps in (lig.connection_partners or {}).values()
        for n, _ in ps
    }
    ports = _retain_polymer_connected_ports(
        {n: _polymer_connection_atoms(n, by_name.get(n), co, chemdb) for n in pnames},
        by_name,
    )
    lengths = _bond_lengths_by_site(atom_array)
    common = dict(ph=ph, seed=seed, conformer_execution=conformer_execution)
    for lig in ligands:
        conjs = _conjugation_atoms(lig, ports)
        is_poly = _routes_to_polymer_path(lig, chemdb, conjs)
        if reason := _ligand_unsupported_reason(lig, sup_els, is_poly):
            if strict_ligands:
                raise LigandPreparationError(f"{reason}{_SKIP_HINT}")
            logger.warning("Skipping %s", reason)
            continue
        name = lig.res_name
        logger.info(
            "Preparing %s (declared component type: %s)", name, lig.component_type
        )
        try:
            bonds = lig.atom_array.bonds
            if len(lig.atom_array) > 1 and (
                bonds is None
                or bonds.get_bond_count() == 0
                or np.any(bonds.as_array()[:, 2] == struc.BondType.ANY)
            ):
                raise ValueError(
                    f"{name}: parameter generation requires chemical bond orders. "
                    "Supply a typed CIF/MOL2 or a CCD component code, "
                    "or load its prepared .tmol parameters with params_files."
                )
            if is_poly:
                prep = _prepare_polymer_residue(
                    lig.atom_array,
                    co,
                    param_db,
                    connection_atoms=_backbone_connections(lig, conjs),
                    **common,
                )
            else:
                src = lig
                bout = (lig.connection_atom_names or frozenset()) | (
                    coordinating_atoms or {}
                ).get(name, frozenset())
                lig = _as_free_molecule(
                    lig, ph, bout, bonded_copy=_covalently_bonded_copy(lig, atom_array)
                )
                opts = dict(
                    **common,
                    protonate=False,
                    generate_heavy_chi_samples=bool(conjs),
                    input_hydrogen_names=input_hydrogen_names,
                )
                prep = _prepare_ligand_via_smiles(lig, **opts)
                variants = _state_variants(src, prep, atom_array, opts)
        except Exception as err:  # noqa: BLE001
            kind = "polymer residue" if is_poly else "ligand"
            if strict_ligands:
                if isinstance(err, LigandPreparationError):
                    raise
                raise LigandPreparationError(
                    f"{lig.res_name}: failed to prepare {kind} ({err}){_SKIP_HINT}"
                ) from err
            logger.warning(
                "Skipping %s: %s preparation failed (%s)", lig.res_name, kind, err
            )
            continue
        preps.append(prep)
        src_names.add(prep.residue_type.name)
        if not is_poly:
            frag_srcs.append((lig, prep.residue_type.name))
            preps.extend(variants)

    if preps or canon_sites:
        chemistry = attr.evolve(
            chemdb, residues=(*chemdb.residues, *(p.residue_type for p in preps))
        )
        heavy_lv = conjugation._declared_heavy_leaving_groups(atom_array, chemistry)
        atom_array, cut = _without_unprepared_partners(
            atom_array, chemistry, strict_ligands
        )
        known = {n for r in chemdb.residues for n in (r.name, r.io_equiv_class)}
        for name, atoms in _canonical_conjugation_sites(atom_array, chemistry).items():
            if name in known:
                canon_sites.setdefault(name, set()).update(atoms)
        h_cnts, b_types, o_geom = _conjugation_chemistry(atom_array, chemistry, ph)

        def site_data(name, atom):
            k = (name, atom)
            return dict(
                n_hydrogens=h_cnts.get(k),
                bond_type=b_types.get(k, "SINGLE"),
                heavy_leaving=heavy_lv.get(k, ()),
                open_geometry=o_geom.get(k),
            )

        prep_by_n = {}
        for prep in preps:
            atoms = _conjugation_atoms(
                by_name[prep.residue_type.io_equiv_class], ports, any_instance=True
            )
            if atoms:
                pp, pq = conjugation._conjugation_patches(
                    prep, atoms, chemdb, lengths, site_data
                )
                if pp:
                    prep = _add_patches(prep, pp, pq)
            prep_by_n[prep.residue_type.name] = prep
        preps, inj = list(prep_by_n.values()), len(frags)
        for lig, name in frag_srcs:
            add_frag(lig.res_name, prep_by_n[name], lig.atom_array)
        preps.extend(frags[inj:])

    if strict_ligands and ligands and not preps:
        raise LigandPreparationError(
            f"All {len(ligands)} detected non-standard residue(s) "
            f"({', '.join(sorted(by_name))}) were skipped; none could be prepared. "
            "Pass strict_ligands=False to continue with these residues dropped."
        )
    if not preps and not canon_sites:
        return pack(param_db, co, ())
    _assert_fragment_names_available(param_db, frags)
    patches, charges = _canonical_conjugation_parameters(
        param_db, canon_sites, lengths, site_data
    )
    if not preps:
        res = next(
            r
            for r in chemdb.residues
            if r.io_equiv_class in canon_sites and r.name == r.base_name
        )
        preps.append(_db_residue_preparation(param_db, res))
    preps[0] = _add_patches(preps[0], patches, charges)
    param_db = inject(preps)
    return finish(preps, cut)


def _ligand_info_from_cif(
    cif_path: str, res_name: str | None, *, atom_array_reader=None
) -> NonStandardResidueInfo:
    """Read one ligand through the shared format, identity and completion path."""
    if atom_array_reader is None:
        raise ValueError("ligand file preparation requires an atom-array reader")
    arr = atom_array_reader(cif_path)
    if struc.get_residue_count(arr) != 1:
        raise ValueError("Single-ligand preparation requires exactly one residue")
    resolved = (res_name or str(arr.res_name[0])).strip()
    comp = str(getattr(arr, "chem_comp_type", ["UNKNOWN"])[0]) or "UNKNOWN"
    arr.res_name = np.full(len(arr), resolved)
    return NonStandardResidueInfo(
        res_name=resolved, component_type=comp, **_array_fields(arr)
    )


def _inject_single(
    prep: LigandPreparation,
    param_db: Optional[ParameterDatabase],
    strict_atom_types: bool,
) -> tuple[ParameterDatabase, CanonicalOrdering]:
    db = _inject_ligand_preparations(
        _require_param_db(param_db), [prep], strict_atom_types=strict_atom_types
    )
    return db, _rebuild_canonical_ordering(db)


def prepare_ligand_from_cif(
    cif_path: str,
    *,
    ph: float = 7.4,
    res_name: str | None = None,
    seed: int | None = None,
    param_db: Optional[ParameterDatabase] = None,
    strict_atom_types: bool = False,
    conformer_execution: ConformerExecution | None = None,
    atom_array_reader: Callable[[str], struc.AtomArray] | None = None,
) -> tuple[ParameterDatabase, CanonicalOrdering]:
    """Prepare one CIF residue and return the updated database and ordering."""
    lig = _ligand_info_from_cif(cif_path, res_name, atom_array_reader=atom_array_reader)
    prep = _prepare_ligand_via_smiles(
        lig, ph=ph, seed=seed, conformer_execution=conformer_execution
    )
    return _inject_single(prep, param_db, strict_atom_types)


def prepare_ligand_from_smiles(
    smiles: str,
    *,
    ph: float = 7.4,
    res_name: str | None = None,
    seed: int | None = None,
    param_db: Optional[ParameterDatabase] = None,
    strict_atom_types: bool = False,
    protonate: bool = True,
    conformer_execution: ConformerExecution | None = None,
) -> tuple[ParameterDatabase, CanonicalOrdering]:
    """Prepare a single ligand from a SMILES string and inject it into a database."""
    prep = _prepare_smiles(smiles, res_name, ph, protonate, seed, conformer_execution)
    return _inject_single(prep, param_db, strict_atom_types)


def _prepare_smiles(
    smiles, res_name, ph, protonate, seed, conformer_execution, **options
):
    path = None
    if (
        not options
        and _cacheable_seed(seed)
        and _standard_execution(conformer_execution)
        and _ligand_prep_cache_allowed()
        and not _LAST_SEEDED_COORD_GEN
    ):
        path = _cache_path(
            ("smiles", smiles, res_name, float(ph), bool(protonate), int(seed))
        )
        if (cached := _load(path)) is not None:
            return cached
    lig = nonstandard_residue_info_from_smiles_via_mol2(
        smiles,
        res_name=res_name,
        ph=ph,
        protonate=protonate,
        seed=seed,
        conformer_execution=conformer_execution,
    )
    prep = prepare_single_ligand(lig, **options)
    if path is not None and _ligand_prep_cache_allowed() and not _LAST_SEEDED_COORD_GEN:
        _store(path, prep)
    return prep


# Compare identities so even wrappers using functools.wraps bypass both caches.
_CACHE_GUARDED_ATTRS = tuple(
    (mod, getattr(mod, name))
    for mod, names in (
        (
            sys.modules[__name__],
            "prepare_single_ligand nonstandard_residue_info_from_smiles_via_mol2 "
            "_assign_tmol_atom_types _build_residue_type _build_cartbonded_params "
            "_prepare_smiles _ligand_atom_array_to_rdkit_mol "
            "_authoritative_charges_by_index",
        ),
        (_registry, "_build_cartbonded_params"),
        (_generated_geometry, "_correct_generated_geometry _restore_input_geometry"),
        (
            _detect,
            "smiles_to_charged_mol2 _dimorphite_protonate_smiles protonate_at_ph "
            "_nonstandard_residue_info_from_mol2_block "
            "_normalize_radical_oxygens_in_smiles",
        ),
        (
            _rdkit_backend,
            "_generate_coordinates _embed_ligand _forcefield_minimize _partial_charges "
            "_mmff94_partial_charges mmff94_charges _eem_partial_charges "
            "smiles_to_charged_mol2 _seeded_coordinates _conformer "
            "_seeded_coordinates_cached",
        ),
        (_conformer_generation, "_embed_ligand"),
        (_numpy_conformer, "planar_refine chiral_anneal stress_refine"),
        (_atom_typing, "_assign_tmol_atom_types _sanitize_tolerant"),
        (_residue_builder, "_build_residue_type"),
    )
    for name in names.split()
)


def _unused_ligand_name(taken) -> str:
    """Return the first ``L_n`` residue name not present in ``taken``."""
    return next(f"L_{i}" for i in itertools.count(1) if f"L_{i}" not in taken)


def _prepare_ligands_from_smiles(
    smiles,
    *,
    param_db: Optional[ParameterDatabase] = None,
    ph: float = 7.4,
    strict_atom_types: bool = False,
    protonate: bool = True,
    seed: int | None = None,
    conformer_execution=None,
) -> tuple[ParameterDatabase, dict]:
    """Prepare one residue type per unique SMILES and inject them in one batch."""
    param_db = _require_param_db(param_db)
    taken = {r.name for r in param_db.chemical.residues}
    names, preps = {}, []
    for smi in smiles:
        if smi in names:
            continue
        name = _unused_ligand_name(taken)
        taken.add(name)
        preps.append(
            _prepare_smiles(smi, name, ph, protonate, seed, conformer_execution)
        )
        names[smi] = name
    if preps:
        param_db = _inject_ligand_preparations(
            param_db, preps, strict_atom_types=strict_atom_types
        )
    return param_db, names


def _without_oxyacid_overprotonation(lig: NonStandardResidueInfo):
    """The ligand with over-protonated oxyacid groups deprotonated."""
    arr, promoted = _deprotonate_overprotonated_oxyacids(lig.atom_array)
    if arr is lig.atom_array:
        return lig
    fields = _array_fields(arr, copy_coords=False)
    kept = set(fields["atom_names"])
    if lig.partial_charges is not None:
        fields["partial_charges"] = {
            n: q for n, q in lig.partial_charges.items() if n in kept
        }
    if lig.original_single_bonds is not None:
        fields["original_single_bonds"] = frozenset(
            p for p in lig.original_single_bonds if p not in promoted and p <= kept
        )
    return attr.evolve(lig, **fields)


def _prepare_mol2(
    mol2_path,
    res_name=None,
    *,
    ph=7.4,
    mode="auto",
    geometry="optimize",
    seed=None,
    conformer_execution=None,
):
    if mode not in ("keep", "auto", "regenerate"):
        raise ValueError(
            f'MOL2 mode must be "keep", "auto", or "regenerate", got {mode!r}'
        )
    _validate_geometry(geometry)
    lig = _detect._nonstandard_residue_info_from_file(mol2_path, res_name=res_name)
    try:
        if mode != "regenerate" and not lig.protonate:
            return prepare_single_ligand(lig, name_source=lig, geometry=geometry)
        if mode == "keep":
            raise ValueError(
                'mode="keep" requires explicit hydrogens and authoritative partial '
                'charges that sum to zero or the formal charge. Use mode="auto" to '
                'generate them. To retain input coordinates, set geometry="keep".'
            )
        if mode == "regenerate":
            lig = _without_oxyacid_overprotonation(lig)
        return _prepare_ligand_via_smiles(
            lig,
            ph=ph,
            seed=seed,
            geometry=geometry,
            conformer_execution=conformer_execution,
        )
    except ValueError as err:
        raise ValueError(f"{mol2_path}: {err}") from err


def prepare_ligand_from_mol2(
    mol2_path: str,
    *,
    ph: float = 7.4,
    mode: str = "auto",
    geometry: str = "optimize",
    res_name: str | None = None,
    seed: int | None = None,
    param_db: Optional[ParameterDatabase] = None,
    strict_atom_types: bool = False,
    conformer_execution: ConformerExecution | None = None,
) -> tuple[ParameterDatabase, CanonicalOrdering]:
    """Prepare one MOL2 or SDF residue and return the updated database and ordering."""
    prep = _prepare_mol2(
        mol2_path,
        res_name,
        ph=ph,
        mode=mode,
        geometry=geometry,
        seed=seed,
        conformer_execution=conformer_execution,
    )
    return _inject_single(prep, param_db, strict_atom_types)
