"""Read a MOL2/SDF molecule as its own component, and join an input split across
files (a PDB protein, a MOL2 ligand) into one structure."""

from __future__ import annotations

from pathlib import Path

import biotite.structure as struc
import numpy as np
from atomworks.io.utils.atom_array_plus import (
    as_atom_array_plus,
    concatenate_atom_array_plus,
)

# Chain IDs to draw from when a part collides with one already taken.
_CHAIN_ID_POOL = tuple("LMNOPQRSTUVWXYZABCDEFGHIJK")


def _atom_array_from_small_molecule(
    mol2_path: str | Path,
    *,
    res_name: str | None = None,
    chain_id: str = "L",
    res_id: int = 1,
) -> struc.AtomArray:
    from tmol_core.ligand._detect import _nonstandard_residue_info_from_file

    info = _nonstandard_residue_info_from_file(mol2_path, res_name=res_name)
    atom_array = as_atom_array_plus(info.atom_array.copy())
    atom_array.chain_id[:] = chain_id
    atom_array.res_id[:] = res_id
    atom_array.hetero[:] = True
    atom_array.set_annotation("chem_comp_type", np.full(len(atom_array), "NON-POLYMER"))
    atom_array._custom_ccd_registry[str(atom_array.res_name[0]).upper()] = (
        _component_template(atom_array)
    )
    return atom_array


def _component_template(residue: struc.AtomArray) -> struc.AtomArray:
    template = residue.copy()
    cats = template.get_annotation_categories()
    if "is_aromatic" not in cats:
        aromatic = (
            template.get_annotation("tmol_aromatic")
            if "tmol_aromatic" in cats
            else np.zeros(template.array_length(), dtype=bool)
        )
        template.set_annotation("is_aromatic", np.asarray(aromatic, dtype=bool))
    if "is_leaving_atom" not in cats:
        template.set_annotation(
            "is_leaving_atom", np.zeros(template.array_length(), dtype=bool)
        )
    return template


def _with_unique_chain_ids(parts: list[struc.AtomArray]) -> list[struc.AtomArray]:
    taken: set[str] = set()
    result = []
    for part in parts:
        part = part.copy()
        for collision in sorted({str(c) for c in np.unique(part.chain_id)} & taken):
            replacement = next(
                (
                    c
                    for c in _CHAIN_ID_POOL
                    if c not in taken and c not in part.chain_id
                ),
                None,
            )
            if replacement is None:
                raise ValueError("Ran out of chain IDs while assembling the input")
            part.chain_id[part.chain_id == collision] = replacement
            taken.add(replacement)
        taken.update(str(c) for c in np.unique(part.chain_id))
        result.append(part)
    return result


def _assemble_input(*parts: struc.AtomArray) -> struc.AtomArray:
    if not parts:
        raise ValueError("assemble_input requires at least one structure")
    prepared = _with_unique_chain_ids(list(parts))
    union = {
        cat: part.get_annotation(cat)
        for part in prepared
        for cat in part.get_annotation_categories()
    }
    for part in prepared:
        cats = part.get_annotation_categories()
        for cat, sample in union.items():
            if cat not in cats:
                part.set_annotation(
                    cat, np.zeros(part.array_length(), dtype=sample.dtype)
                )
    return concatenate_atom_array_plus(prepared)
