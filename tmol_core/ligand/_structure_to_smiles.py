"""Derive a ligand SMILES string from a biotite ``AtomArray``.

This is the entry to tmol's unified ligand path: a CIF/atom-array ligand is
converted to a SMILES string here, then handed to the existing
SMILES -> params pipeline (:func:`nonstandard_residue_info_from_smiles_via_mol2`).

The SMILES always reflects the *input atoms as given* -- there is no residue-code
/ CCD-template lookup (that risks substituting an unrelated molecule when a CIF
uses a generic residue code such as ``L_1``).

Bond orders must come from the input: the ``AtomArray`` is required to carry a
bond table (e.g. a CIF with a ``_chem_comp_bond`` block, or a mol2 BOND
section). We deliberately do *not* perceive bonds from 3D geometry -- a
bonds-absent input (such as a plain PDB ligand) is a hard error, because guessed
bond orders would silently corrupt the generated params database.

The SMILES is built with the shared ligand builder
:func:`tmol_core.ligand._rdkit_mol._rdkit_mol_from_ligand_atom_array` -- the same
AtomArray -> RDKit path the params pipeline uses -- so the derived SMILES and
the prepared molecule always agree on chemistry.
"""

from __future__ import annotations

import logging

from biotite.structure import AtomArray
from rdkit import Chem
from tmol_core.ligand._input_repair import _correct_carboxylate_bond_orders
from tmol_core.ligand._rdkit_mol import (
    _heavy_atom_indices,
    _rdkit_mol_from_ligand_atom_array,
)

logger = logging.getLogger(__name__)


def _has_bonds(atom_array: AtomArray) -> bool:
    """Return True if the AtomArray carries a non-empty bond table."""
    return atom_array.bonds is not None and atom_array.bonds.get_bond_count() > 0


def _mol_to_smiles(mol: Chem.Mol) -> str | None:
    """Canonical heavy-atom SMILES for a Mol, or None if it can't be produced."""
    try:
        mol = Chem.RemoveHs(mol)
        smiles = Chem.MolToSmiles(mol)
    except Exception:
        logger.debug("MolToSmiles failed", exc_info=True)
        return None
    return smiles or None


def _tag_source_atom_map(mol: Chem.Mol, atom_array: AtomArray) -> None:
    """Tag each heavy atom with map number = source index + 1 (rides the SMILES
    through the mol2 pipeline for atom naming). No-op if counts disagree."""
    source_heavy = _heavy_atom_indices(atom_array)
    mol_heavy = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1]
    if len(mol_heavy) != len(source_heavy):
        return
    for mol_idx, source_idx in zip(mol_heavy, source_heavy):
        mol.GetAtomWithIdx(mol_idx).SetAtomMapNum(int(source_idx) + 1)


def ligand_smiles_from_atom_array(
    atom_array: AtomArray,
    *,
    res_name: str | None = None,
    with_atom_map: bool = False,
    keep_hydrogens: bool = False,
) -> str:
    """Derive a canonical SMILES for a ligand AtomArray from its bond table.

    The SMILES is derived purely from the input atoms and their explicit bonds
    (never a residue-code / CCD-template lookup, never geometry-based bond
    perception). Geometry-based bond-*order* corrections are still applied for
    motifs the input encodes inconsistently (carboxylates).

    Args:
        atom_array: The ligand sub-array (heavy + optional hydrogen atoms).
        res_name: Residue code, used only for log/error messages.
        with_atom_map: Tag heavy atoms with source-index map numbers for CIF
            atom naming downstream.
        keep_hydrogens: Preserve the supplied hydrogen counts, including zero,
            when the input already has its intended protonation state.

    Returns:
        A canonical SMILES string.

    Raises:
        ValueError: If the AtomArray carries no bond table (bond orders must be
            supplied by the input; a bonds-absent ligand such as a plain PDB
            cannot be prepared without guessing chemistry), or if no SMILES
            could be derived from the bonds present.
    """
    label = res_name or "<unknown>"
    if not _has_bonds(atom_array) and len(atom_array) != 1:
        raise ValueError(
            f"Ligand {label} has no bond table; bond orders are required to "
            "derive a SMILES. Supply an input with explicit bonds (CIF "
            "_chem_comp_bond block, mol2, or SMILES) -- bond perception from 3D "
            "geometry is intentionally disabled."
        )

    # Preserve input chemistry whenever the unmodified conversion succeeds.
    for repair in (False, True):
        try:
            mol = _rdkit_mol_from_ligand_atom_array(
                atom_array,
                res_name=res_name or "ligand",
                repair_chemistry=repair,
                keep_hydrogens=keep_hydrogens,
            )
            mol = _correct_carboxylate_bond_orders(mol)
            if with_atom_map:
                _tag_source_atom_map(mol, atom_array)
            smiles = _mol_to_smiles(mol)
        except Exception as err:
            mode = "repair" if repair else "no repair"
            logger.debug(
                f"SMILES derivation ({mode}) failed for %s", res_name, exc_info=True
            )
            if repair:
                raise ValueError(
                    f"Could not derive a SMILES for ligand {label} from its bond table."
                ) from err
        else:
            if smiles:
                return smiles
    raise ValueError(
        f"Could not derive a SMILES for ligand {label} from its bond table."
    )
