"""A ligand donor that binds a metal as its conjugate base: its type and charges."""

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
_CHARGE_TOLERANCE = 1e-6


def mmff94_charges(mol):
    from tmol_core.ligand._rdkit_backend import mmff94_charges as _mmff94_charges

    return _mmff94_charges(mol)


def _eem_partial_charges(mol):
    from tmol_core.ligand._rdkit_backend import _eem_partial_charges as _eem

    return _eem(mol)


def _deprotonating_donors(restype, atom_types):
    """{donor atom: leaving hydrogen} for every deprotonating donor of a residue."""
    by_name = {t.name: t for t in atom_types}
    return {
        a.name: h
        for a in restype.atoms
        if (h := _metal_leaving_hydrogen(restype, a.name, by_name)) is not None
    }


def _molecule(restype, atom_types, omit=frozenset()):
    from tmol_core.ligand._block_type_smiles import _mol_from_block_type

    mol, source = _mol_from_block_type(
        restype, SimpleNamespace(atom_types=tuple(atom_types)), omit=omit
    )
    return mol, [restype.atoms[i].name for i in source]


def _metal_bound_type(restype, atom_types, atom, hydrogen):
    """The atom type ``atom`` takes once ``hydrogen`` has left it."""
    from tmol_core.ligand._atom_typing import _assign_tmol_atom_types

    mol, names = _molecule(restype, atom_types, omit=frozenset((hydrogen,)))
    return {t.index: t.atom_type for t in _assign_tmol_atom_types(mol)}[
        names.index(atom)
    ]


def _deprotonated_charges(restype, atom_types, base_charges, donors):
    """Charge the joint state and preserve supplied charge offsets."""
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
            a.name: refined.ideal_coords[refined.icoors_index[a.name]]
            for a in refined.atoms
        }
        for mol, atom_names in ((neutral, names), (anion, kept)):
            conf = Chem.Conformer(mol.GetNumAtoms())
            for idx, name in enumerate(atom_names):
                conf.SetAtomPosition(idx, [float(v) for v in coords[name]])
            mol.AddConformer(conf, assignId=True)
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
    neutral_q = dict(zip(names, before))
    result = {n: q for n, q in base_charges.items() if n not in removed}
    for name, q in zip(kept, after):
        result[name] += q - neutral_q[name]
    for donor, h in donors.items():
        result[donor] += base_charges[h] - neutral_q[h]
    target = sum(base_charges.values()) - len(removed)
    if not all(math.isfinite(q) for q in result.values()) or not math.isclose(
        sum(result.values()), target, rel_tol=0, abs_tol=1e-5
    ):
        raise ValueError(f"{restype.name}: deprotonation did not conserve net charge")
    return result


def _metal_deprotonation_charges(restype, atom_types, base_charges):
    """Sparse single-donor charge rows; combined states are resolved on demand."""
    rows = {}
    for atom, h in _deprotonating_donors(restype, atom_types).items():
        try:
            charges = _deprotonated_charges(
                restype, atom_types, base_charges, {atom: h}
            )
        except (ValueError, RuntimeError) as error:
            logger.warning(
                "%s %s: no automatic bound charges (%s)", restype.name, atom, error
            )
            continue
        shifted = {
            n: q
            for n, q in charges.items()
            if abs(q - base_charges[n]) > _CHARGE_TOLERANCE
        }
        for n_metals in range(1, MAX_DEPROTONATED_BRIDGE + 1):
            rows[f"{restype.name}:{_metal_donor_connections(atom, n_metals)[-1]}"] = (
                shifted
            )
    return rows


def _has_variant(residue_charges, tags):
    return any(t in v for t in tags for v in residue_charges.values())


def _metal_bound_charges(block_type, chem_db, residue_charges, resolve_charges):
    """Resolve coupled donors and missing single-donor rows on demand."""
    base, _, exact = block_type.name.partition(":")
    tags = exact.split(":")
    rc = residue_charges
    metal_tags = {
        t: m for t in tags if (m := re.fullmatch(r"metal([0-9]*)_(.+)", t)) is not None
    }
    if not metal_tags or all(exact in rc.get(a.name, ()) for a in block_type.atoms):
        return None
    if len(metal_tags) == 1 and _has_variant(rc, metal_tags):
        return None
    if chem_db is None:
        if len({t for v in rc.values() for t in metal_tags if t in v}) > 1:
            raise ValueError(
                f"{block_type.name}: combined metal charges require chem_db"
            )
        return None

    by_name = {res.name: res for res in chem_db.residues}
    original = by_name[base]
    atom_types = {at.name: at for at in chem_db.atom_types}
    present = {a.name for a in block_type.atoms}
    donors = {
        m[2]: h
        for m in metal_tags.values()
        if (h := _metal_leaving_hydrogen(original, m[2], atom_types)) is not None
        and h not in present
    }
    if not donors:
        return None
    donor_tags = [t for t, m in metal_tags.items() if m[2] in donors]
    if len(donors) == 1 and _has_variant(rc, donor_tags):
        return None

    ref_name = ":".join([base, *(t for t in tags if t not in metal_tags)])
    if ref_name not in by_name:
        raise ValueError(
            f"{block_type.name}: missing reference chemistry {ref_name}; "
            "provide explicit charges for the complete metal-bound variant"
        )
    reference = by_name[ref_name]
    if present != {a.name for a in reference.atoms} - set(donors.values()):
        raise ValueError(
            f"{block_type.name}: compound metal atom layout differs from its reference"
        )

    orig_q = resolve_charges(original)
    generated = _metal_deprotonation_charges(original, chem_db.atom_types, orig_q)
    for tag in metal_tags:
        auto = generated.get(f"{base}:{tag}", {})
        for atom, variants in rc.items():
            if tag in variants and not math.isclose(
                variants[tag], auto.get(atom, orig_q[atom]), rel_tol=0, abs_tol=1e-6
            ):
                raise ValueError(
                    f"{block_type.name}: customized single-donor charges require "
                    "explicit charges for the complete metal-bound variant"
                )

    result = _deprotonated_charges(
        reference, chem_db.atom_types, resolve_charges(reference), donors
    )
    result.update({a: rc[a][exact] for a in present if exact in rc.get(a, ())})
    return result
