"""Prepared AtomArray chemistry, canonical layout and host metadata."""

from dataclasses import dataclass

import biotite.structure as struc
import numpy as np

from . import structure_context as context
from .atom_array import (
    EXPLICIT_TERMINI,
    PROTONATION_VARIANT,
    covalent_bonds_from_biotite,
    metal_coordination_from_biotite,
    template_array,
    with_metal_coordination_typed,
)
from .atom_metadata import populate_optional_atom_metadata
from .canonical_atom_mapping import (
    map_atoms_to_canonical,
    map_neutral_terminal_hydrogens,
)
from .polymer_gaps import break_polymer_gaps, orient_polymer_gap_flags


@dataclass(frozen=True)
class CanonicalAtomArrayPlan:
    structure: object
    residue_names: np.ndarray
    valid_atom_mask: np.ndarray
    valid_res_inds: np.ndarray
    valid_atom_inds: np.ndarray
    fields: dict


def canonical_reference_coords(atoms, n_residues, max_atoms, valid, residues, slots):
    """Scatter Biotite reference coordinates into canonical float32 ``[P, R, A, 3]``."""
    raw = atoms.coord[None] if atoms.coord.ndim == 2 else atoms.coord
    coords = np.full((len(raw), n_residues, max_atoms, 3), np.nan, np.float32)
    coords[:, residues, slots] = raw[:, valid]
    return coords


def bonds_for_poses(bonds, n_poses):
    """Prefix each bond row with its pose index, preserving absent disulfides."""
    if bonds is None:
        return None
    return np.column_stack(
        (np.repeat(np.arange(n_poses), len(bonds)), np.tile(bonds, (n_poses, 1)))
    ).astype(np.int64, copy=False)


def _optional_metadata(
    atoms, n_poses, n_res, max_atoms, valid, residues, slots, starts, categories, repeat
):
    b_factors, occupancy = populate_optional_atom_metadata(
        atoms, n_poses, n_res, max_atoms, residues, slots, valid
    )
    result = dict(atom_b_factor=b_factors, atom_occupancy=occupancy)
    for key, values in (
        ("metal_origins", context._metal_origins(atoms)),
        ("residue_annotations", context._residue_annotations(atoms)),
    ):
        result[key] = None if values is None else repeat(values)
    del values
    from .methyl_branches import _SOURCE_EQUIVALENT

    for key, ann, dtype in (
        ("protonation_variants", PROTONATION_VARIANT, np.int64),
        ("methyl_branch_is_equivalent", _SOURCE_EQUIVALENT, bool),
    ):
        result[key] = (
            repeat(atoms.get_annotation(ann)[starts]).astype(dtype)
            if ann in categories
            else None
        )
    return result


def _primary_atoms(atoms):
    """Keep the primary PDB alternate and trim fixed-width identity fields."""
    if "altloc_id" in atoms.get_annotation_categories():
        atoms = atoms[..., np.isin(np.char.strip(atoms.altloc_id), ("", "A", "1"))]
    names, labels = np.char.strip(atoms.res_name), np.char.strip(atoms.atom_name)
    if not (
        np.array_equal(names, atoms.res_name)
        and np.array_equal(labels, atoms.atom_name)
    ):
        atoms = atoms.copy()
        atoms.res_name, atoms.atom_name = names, labels
    return atoms


def prepare_canonical_atom_array(
    atoms,
    co,
    *,
    missing_density_distance_threshold=2.4,
    prepare_input=True,
    filter_missing_mainchain=True,
    cut_partners=frozenset(),
    atom37_n_poses=None,
    chemical_database=None,
    unknown_residues="drop",
):
    """Resolve prepared chemistry once for all poses with the same topology."""
    if isinstance(atoms, struc.AtomArrayStack) and not atoms.stack_depth():
        raise ValueError("structure contains no models")
    if prepare_input:
        atoms = context._normalize_input_identifiers(atoms, co.name3_aliases)
        atoms = context._with_input_chemistry_normalized(
            atoms, context._metal_atom_names(co=co)
        )
    else:
        atoms = _primary_atoms(atoms)
    if chemical_database is not None:
        atoms = context.with_supplied_terminal_chemistry(atoms, chemical_database, co)
    atoms = with_metal_coordination_typed(atoms)
    atoms, gaps = context._filter_supported_atoms_and_connectivity(
        atoms,
        co,
        filter_missing_mainchain=(
            prepare_input and filter_missing_mainchain and atom37_n_poses is None
        ),
        cut_partners=cut_partners,
        unknown_residues=unknown_residues,
    )
    chains, labels, insertion_codes, residue_labels, names = (
        context._extract_residue_metadata(atoms, gaps)
    )
    starts_with_stop = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    starts = starts_with_stop[:-1]
    atom_residues = np.repeat(
        np.arange(len(starts), dtype=np.intp), np.diff(starts_with_stop)
    )
    types = np.asarray([co.restype_index(name) for name in names], dtype=np.int32)
    valid, slots, residues = map_atoms_to_canonical(
        co, atom_residues, atoms.res_name, atoms.atom_name, atoms.element
    )
    if not prepare_input:
        if not len(names):
            raise ValueError("PDB contains no supported residues")
        if not valid.all():
            i = np.flatnonzero(~valid)[0]
            raise ValueError(
                f"{atoms.res_name[i]} atom {atoms.atom_name[i]} is not in the chemical atom set"
            )
    categories = atoms.get_annotation_categories()
    if PROTONATION_VARIANT in categories:
        map_neutral_terminal_hydrogens(
            co,
            atom_residues,
            atoms.res_name,
            atoms.atom_name,
            atoms.get_annotation(PROTONATION_VARIANT),
            valid,
            slots,
        )
    template = template_array(atoms)
    bonds, disulfides, inferred = covalent_bonds_from_biotite(
        template, co, atom_residues, types, valid, slots
    )
    metals = metal_coordination_from_biotite(template, atom_residues, valid, slots)
    if atom37_n_poses is None:
        coords = canonical_reference_coords(
            atoms, len(names), co.max_n_canonical_atoms, valid, residues, slots
        )
        n_poses = len(coords)
    else:
        coords, n_poses = None, atom37_n_poses
    if EXPLICIT_TERMINI in categories:
        stated = atoms.get_annotation(EXPLICIT_TERMINI)[starts]
        closed = (chains[:-1] == chains[1:]) & (
            ((stated[:-1] & 2) != 0) | ((stated[1:] & 1) != 0)
        )
        gaps[:-1, 1] |= closed
        gaps[1:, 0] |= closed
    if coords is not None:
        bonds = break_polymer_gaps(
            gaps,
            bonds,
            inferred,
            coords,
            types,
            chains,
            co,
            missing_density_distance_threshold,
        )
    orient_polymer_gap_flags(gaps, chains, types, bonds, co)

    def repeat(values):
        return np.repeat(values[None], n_poses, axis=0)

    fields = dict(
        coords=coords,
        chain_id=repeat(chains.astype(np.int32)),
        res_types=repeat(types),
        chain_labels=repeat(labels.astype(object)),
        res_labels=repeat(residue_labels),
        residue_insertion_codes=repeat(insertion_codes.astype(object)),
        res_not_connected=repeat(gaps),
        covalent_bonds=bonds_for_poses(bonds, n_poses),
        disulfides=bonds_for_poses(disulfides, n_poses),
        metal_coordination=bonds_for_poses(metals, n_poses),
        **_optional_metadata(
            atoms,
            n_poses,
            len(names),
            co.max_n_canonical_atoms,
            valid,
            residues,
            slots,
            starts,
            categories,
            repeat,
        ),
    )
    return CanonicalAtomArrayPlan(atoms, names, valid, residues, slots, fields)
