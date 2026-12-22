"""A ligand donor that binds a metal as its conjugate base: its type and charges.

A sulfonamide, hydroxamate or thiol coordinates as its anion, so the bond that
declares the coordination also removes a hydrogen. The atom type that form takes
comes from the ligand typer. Charge changes use the whole bound topology, with
validated MMFF94 charges or the existing EEM model on reference coordinates.
"""

import logging
import math
import re
from types import SimpleNamespace

from tmol_core.chemical import (
    MAX_DEPROTONATED_BRIDGE,
    _metal_donor_connections,
    _metal_leaving_hydrogen,
)

logger = logging.getLogger(__name__)

# A charge shift below this is MMFF94 round-off, not a change worth a row.
_CHARGE_TOLERANCE = 1e-6


def mmff94_charges(mol):
    from tmol_core.ligand._rdkit_backend import mmff94_charges as _mmff94_charges

    return _mmff94_charges(mol)


def _eem_partial_charges(mol):
    from tmol_core.ligand._rdkit_backend import _eem_partial_charges as _eem

    return _eem(mol)


def _deprotonating_donors(restype, atom_types):
    """{donor atom: the hydrogen it gives up} for every such donor of a residue."""
    by_name = {t.name: t for t in atom_types}
    found = {}
    for atom in restype.atoms:
        hydrogen = _metal_leaving_hydrogen(restype, atom.name, by_name)
        if hydrogen is not None:
            found[atom.name] = hydrogen
    return found


def _molecule(restype, atom_types, omit=frozenset()):
    """The residue as a molecule, and the atom name behind each molecule atom."""
    from tmol_core.ligand._block_type_smiles import _mol_from_block_type

    mol, source = _mol_from_block_type(
        restype, SimpleNamespace(atom_types=tuple(atom_types)), omit=omit
    )
    return mol, [restype.atoms[i].name for i in source]


def _metal_bound_type(restype, atom_types, atom, hydrogen):
    """The atom type ``atom`` takes once ``hydrogen`` has left it."""
    from tmol_core.ligand._atom_typing import _assign_tmol_atom_types

    mol, names = _molecule(restype, atom_types, omit=frozenset((hydrogen,)))
    typed = {t.index: t.atom_type for t in _assign_tmol_atom_types(mol)}
    return typed[names.index(atom)]


def _deprotonated_charges(restype, atom_types, base_charges, donors):
    """Charge the joint state and preserve the supplied charge offsets.

    Use one charge model for both states. When MMFF cannot represent either
    state, use the existing EEM model on the same residue reference geometry.
    The supplied charge of each departing H belongs to its donor after removal.
    """
    from rdkit import Chem
    from tmol_core.ligand._rdkit_backend import _usable

    removed = frozenset(donors.values())
    neutral, names = _molecule(restype, atom_types)
    anion, kept = _molecule(restype, atom_types, omit=removed)
    if Chem.GetFormalCharge(anion) - Chem.GetFormalCharge(neutral) != -len(removed):
        raise ValueError(
            f"{restype.name}: inconsistent formal charge after deprotonation"
        )
    before, after = mmff94_charges(neutral), mmff94_charges(anion)
    if before is None or after is None:
        from tmol_core.chemical.restypes import cached_refined_from_raw

        refined = cached_refined_from_raw(restype, copy_derived=False)
        coords = {
            atom.name: refined.ideal_coords[refined.icoors_index[atom.name]]
            for atom in refined.atoms
        }
        for mol, atom_names in ((neutral, names), (anion, kept)):
            conformer = Chem.Conformer(mol.GetNumAtoms())
            for index, name in enumerate(atom_names):
                conformer.SetAtomPosition(index, [float(v) for v in coords[name]])
            mol.AddConformer(conformer, assignId=True)
        before, after = _eem_partial_charges(neutral), _eem_partial_charges(anion)
        if not _usable(before, neutral) or not _usable(after, anion):
            raise ValueError(
                f"{restype.name}: no valid joint deprotonation charges; "
                "provide explicit charges for the complete metal-bound variant"
            )
        logger.warning(
            "%s: using EEM for both deprotonation states because MMFF94 cannot "
            "represent their formal charges; EEM and MMFF94 are different models",
            restype.name,
        )
    neutral_charge = dict(zip(names, before))
    result = {
        name: charge for name, charge in base_charges.items() if name not in removed
    }
    for name, charge in zip(kept, after):
        result[name] += charge - neutral_charge[name]
    for donor, hydrogen in donors.items():
        result[donor] += base_charges[hydrogen] - neutral_charge[hydrogen]
    target = sum(base_charges.values()) - len(removed)
    if not all(math.isfinite(q) for q in result.values()) or not math.isclose(
        sum(result.values()), target, rel_tol=0, abs_tol=1e-5
    ):
        raise ValueError(f"{restype.name}: deprotonation did not conserve net charge")
    return result


def _metal_deprotonation_charges(restype, atom_types, base_charges):
    """Sparse single-donor charge rows; combined states are resolved on demand."""
    rows = {}
    for atom, hydrogen in _deprotonating_donors(restype, atom_types).items():
        try:
            charges = _deprotonated_charges(
                restype, atom_types, base_charges, {atom: hydrogen}
            )
        except (ValueError, RuntimeError) as error:
            logger.warning(
                "%s %s: no automatic bound charges (%s)", restype.name, atom, error
            )
            continue
        shifted = {
            name: charge
            for name, charge in charges.items()
            if abs(charge - base_charges[name]) > _CHARGE_TOLERANCE
        }
        for n_metals in range(1, MAX_DEPROTONATED_BRIDGE + 1):
            patch = _metal_donor_connections(atom, n_metals)[-1]
            rows[f"{restype.name}:{patch}"] = shifted
    return rows


def _metal_bound_charges(block_type, chem_db, residue_charges, resolve_charges):
    """Resolve coupled donors and missing single-donor rows on demand.

    Complete explicit compound rows take precedence. Customized single-donor
    rows cannot define a coupled state: callers must supply compound charges.
    """
    base, _, exact = block_type.name.partition(":")
    tags = exact.split(":")
    metal_tags = {tag: re.fullmatch(r"metal([0-9]*)_(.+)", tag) for tag in tags}
    metal_tags = {tag: match for tag, match in metal_tags.items() if match is not None}
    if not metal_tags or all(
        atom.name in residue_charges and exact in residue_charges[atom.name]
        for atom in block_type.atoms
    ):
        return None
    if len(metal_tags) == 1 and any(
        tag in variants for tag in metal_tags for variants in residue_charges.values()
    ):
        return None
    if chem_db is None:
        charged_tags = {
            tag
            for charges in residue_charges.values()
            for tag in metal_tags
            if tag in charges
        }
        if len(charged_tags) > 1:
            raise ValueError(
                f"{block_type.name}: combined metal charges require chem_db"
            )
        return None
    by_name = {res.name: res for res in chem_db.residues}
    # Metal patches remove the base residue's leaving H. Neutral coordination
    # (including on-demand neutral termini) needs no charge-model calculation.
    original = by_name[base]
    atom_types = {atom_type.name: atom_type for atom_type in chem_db.atom_types}
    present = {atom.name for atom in block_type.atoms}
    donors = {
        match[2]: hydrogen
        for match in metal_tags.values()
        if (hydrogen := _metal_leaving_hydrogen(original, match[2], atom_types))
        is not None
        and hydrogen not in present
    }
    if not donors:
        return None
    if len(donors) == 1 and any(
        tag in variants
        for tag, match in metal_tags.items()
        if match[2] in donors
        for variants in residue_charges.values()
    ):
        return None
    reference_name = ":".join([base, *(tag for tag in tags if tag not in metal_tags)])
    if reference_name not in by_name:
        raise ValueError(
            f"{block_type.name}: missing reference chemistry {reference_name}; "
            "provide explicit charges for the complete metal-bound variant"
        )
    reference = by_name[reference_name]
    expected = {atom.name for atom in reference.atoms} - set(donors.values())
    if present != expected:
        raise ValueError(
            f"{block_type.name}: compound metal atom layout differs from its reference"
        )
    # Detect user edits to individual donor tables rather than silently ignoring
    # them when constructing a coupled state. These tables were generated from
    # the unpatched base, even when the scored state also carries termini.
    original_charges = resolve_charges(original)
    generated = _metal_deprotonation_charges(
        original, chem_db.atom_types, original_charges
    )
    for tag in metal_tags:
        row_name = f"{base}:{tag}"
        automatic = generated[row_name] if row_name in generated else {}
        for atom, variants in residue_charges.items():
            if tag not in variants:
                continue
            expected_charge = (
                automatic[atom] if atom in automatic else original_charges[atom]
            )
            if not math.isclose(
                variants[tag], expected_charge, rel_tol=0, abs_tol=1e-6
            ):
                raise ValueError(
                    f"{block_type.name}: customized single-donor charges require "
                    "explicit charges for the complete metal-bound variant"
                )
    result = _deprotonated_charges(
        reference, chem_db.atom_types, resolve_charges(reference), donors
    )
    for atom in present:
        if atom in residue_charges and exact in residue_charges[atom]:
            result[atom] = residue_charges[atom][exact]
    return result
