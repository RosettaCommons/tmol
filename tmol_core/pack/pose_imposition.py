"""Host metadata for imposing conformers on an existing pose topology."""

import copy
import numpy as np


def impose_pdb_atom_metadata(
    original_types,
    new_types,
    original_offsets,
    new_offsets,
    type_natoms,
    original_occupancy,
    original_b_factor,
    capacity,
    default_occupancy=1.0,
    default_b_factor=30.0,
):
    """Keep unchanged residue metadata and default newly designed residues.

    Coordinates and topology selection stay on the execution device. These
    arrays are host PDB metadata; padded atoms retain zero occupancy/B factor.
    """
    occupancy = np.zeros((new_types.shape[0], capacity), dtype=np.float32)
    b_factor = np.zeros_like(occupancy)
    for pose, block in zip(*np.nonzero(new_types >= 0)):
        kind = new_types[pose, block]
        count = type_natoms[kind]
        dest = slice(new_offsets[pose, block], new_offsets[pose, block] + count)
        if kind == original_types[pose, block]:
            source = slice(
                original_offsets[pose, block], original_offsets[pose, block] + count
            )
            occupancy[pose, dest] = original_occupancy[pose, source]
            b_factor[pose, dest] = original_b_factor[pose, source]
        else:
            occupancy[pose, dest] = default_occupancy
            b_factor[pose, dest] = default_b_factor
    return occupancy, b_factor


def impose_pdb_info(
    pdb_info,
    original_types,
    new_types,
    original_offsets,
    new_offsets,
    type_natoms,
    capacity,
    blocks,
):
    """Copy PDBInfo and update atom/residue annotations for designed blocks."""
    info = copy.deepcopy(pdb_info)
    if info is None:
        return None
    if info.atom_occupancy is not None and info.atom_b_factor is not None:
        info.atom_occupancy, info.atom_b_factor = impose_pdb_atom_metadata(
            original_types,
            new_types,
            original_offsets,
            new_offsets,
            type_natoms,
            info.atom_occupancy,
            info.atom_b_factor,
            capacity,
        )
    return info


def validate_constraint_identities(constraint_atoms, old, new, blocks):
    """Reject designs that change the identity of any constrained atom."""
    atoms = np.unique(np.asarray(constraint_atoms).reshape(-1, 3), axis=0)
    atoms = atoms[atoms[:, 0] >= 0]
    for pose, block, atom in atoms:
        original, selected = blocks[old[pose, block]], blocks[new[pose, block]]
        if (
            atom >= selected.n_atoms
            or original.atoms[atom].name != selected.atoms[atom].name
        ):
            raise NotImplementedError(
                "design with changed constraint atom identities requires remapping: "
                f"pose {pose}, block {block}, atom {atom}, "
                f"{original.name} -> {selected.name}"
            )


def select_pose_rotamers(
    original_types,
    fixed_rotamers,
    molten_counts,
    retained_offsets,
    retained_to_original,
    choices,
):
    """Map retained per-molten-block choices back to original conformer indices."""
    original_types = np.asarray(original_types, dtype=np.int64)
    fixed_rotamers = np.asarray(fixed_rotamers, dtype=np.int64)
    molten_counts = np.asarray(molten_counts, dtype=np.int64)
    retained_offsets = np.asarray(retained_offsets, dtype=np.int64)
    retained_to_original = np.asarray(retained_to_original, dtype=np.int64)
    choices = np.asarray(choices, dtype=np.int32)

    n_poses, n_blocks = original_types.shape
    if (
        fixed_rotamers.shape != (n_poses, n_blocks)
        or molten_counts.shape != (n_poses,)
        or choices.shape[0] != n_poses
        or retained_offsets.shape != choices.shape
    ):
        raise ValueError("Pose imposition axes differ")

    flags = (original_types >= 0) & (fixed_rotamers == -1)
    n_molten = flags.sum(axis=1, dtype=np.int64)
    errors = np.broadcast_to(
        (n_molten != molten_counts)[:, None], (n_poses, n_blocks)
    ).copy()
    selected = fixed_rotamers.copy()

    if np.any(flags):
        molten_idx = np.cumsum(flags, axis=1, dtype=np.int64) - 1
        p_idx, b_idx = np.nonzero(flags)
        m_idx = molten_idx[p_idx, b_idx]
        n_choices = choices.shape[1]
        n_ret = retained_to_original.shape[0]
        oob_m = m_idx >= n_choices
        safe_m = np.where(oob_m, 0, m_idx)
        ch = (
            choices[p_idx, safe_m].astype(np.int64)
            if n_choices > 0
            else np.full(len(p_idx), -1, dtype=np.int64)
        )
        off = (
            retained_offsets[p_idx, safe_m]
            if n_choices > 0
            else np.full(len(p_idx), -1, dtype=np.int64)
        )
        bad_lookup = oob_m | (ch < 0) | (off < 0) | (off >= n_ret) | (ch >= n_ret - off)
        safe_idx = np.where(bad_lookup, 0, off + ch)
        rot = (
            np.where(bad_lookup, -1, retained_to_original[safe_idx])
            if n_ret > 0
            else np.full(len(p_idx), -1, dtype=np.int64)
        )
        selected[p_idx, b_idx] = rot
        errors[p_idx, b_idx] |= bad_lookup

    errors |= (original_types < -1) | ((original_types >= 0) & (selected < 0))
    return selected, errors


def plan_pose_imposition(
    original_types,
    selected,
    rotamer_types,
    type_natoms,
    rotamer_offsets,
    original_offsets,
    original_capacity,
    n_coordinates,
    initial_errors=None,
):
    """Plan block types, atom offsets, and flat source/target coordinate indices."""
    original_types = np.asarray(original_types, dtype=np.int64)
    selected = np.asarray(selected, dtype=np.int64)
    rotamer_types = np.asarray(rotamer_types, dtype=np.int64)
    type_natoms = np.asarray(type_natoms, dtype=np.int32)
    rotamer_offsets = np.asarray(rotamer_offsets, dtype=np.int32)
    original_offsets = np.asarray(original_offsets, dtype=np.int32)

    n_poses, n_blocks = original_types.shape
    if (
        rotamer_types.shape != rotamer_offsets.shape
        or original_offsets.shape != (n_poses, n_blocks)
        or original_capacity < 0
        or n_coordinates < 0
    ):
        raise ValueError("Pose imposition topology axes differ")

    errors = (
        np.zeros((n_poses, n_blocks), dtype=bool)
        if initial_errors is None
        else np.asarray(initial_errors, dtype=bool).copy()
    )
    types = np.full((n_poses, n_blocks), -1, dtype=np.int64)
    counts = np.zeros((n_poses, n_blocks), dtype=np.int64)

    real = original_types >= 0
    if np.any(real):
        p_idx, b_idx = np.nonzero(real)
        rot = selected[p_idx, b_idx]
        bad_rot = (rot < 0) | (rot >= rotamer_types.shape[0])
        safe_rot = np.where(bad_rot, 0, rot)
        rt = (
            np.where(bad_rot, -1, rotamer_types[safe_rot])
            if rotamer_types.shape[0] > 0
            else np.full(len(rot), -1, dtype=np.int64)
        )
        bad_type = bad_rot | (rt < 0) | (rt >= type_natoms.shape[0])
        safe_rt = np.where(bad_type, 0, rt)
        cnt = (
            np.where(bad_type, 0, type_natoms[safe_rt].astype(np.int64))
            if type_natoms.shape[0] > 0
            else np.zeros(len(rot), dtype=np.int64)
        )
        ro = (
            np.where(bad_rot, -1, rotamer_offsets[safe_rot].astype(np.int64))
            if rotamer_offsets.shape[0] > 0
            else np.full(len(rot), -1, dtype=np.int64)
        )
        bad_coord = (
            bad_type
            | (cnt < 0)
            | (ro < 0)
            | (ro > n_coordinates)
            | (cnt > n_coordinates - ro)
        )
        types[p_idx, b_idx] = np.where(bad_rot, -1, rt)
        errors[p_idx, b_idx] |= bad_coord
        counts[p_idx, b_idx] = np.where(errors[p_idx, b_idx], 0, cnt)

    compact = bool(np.any(types != original_types))
    flat_counts = counts.reshape(-1)
    flat_prefix = np.cumsum(flat_counts, dtype=np.int64) - flat_counts
    total = int(flat_counts.sum())
    if total > np.iinfo(np.int32).max:
        raise OverflowError("pose imposition atom count exceeds int32 capacity")

    pose_totals = counts.sum(axis=1, dtype=np.int64)
    if compact:
        offset64 = np.cumsum(counts, axis=1, dtype=np.int64) - counts
    else:
        offset64 = original_offsets.astype(np.int64)

    i32_max = np.iinfo(np.int32).max
    bad_off = (offset64 > i32_max) | ((counts > 0) & (offset64 < 0))
    if not compact:
        bad_off |= (counts > 0) & (
            (offset64 > original_capacity) | (counts > original_capacity - offset64)
        )
    errors |= bad_off
    if np.any(errors):
        raise ValueError(
            "Invalid pose imposition assignment, topology, or coordinate offset"
        )

    offsets = offset64.astype(np.int32)
    capacity = int(pose_totals.max(initial=0)) if compact else int(original_capacity)
    if n_poses * capacity > i32_max or capacity > i32_max:
        raise OverflowError("pose imposition coordinate capacity exceeds int32")

    if total == 0:
        empty = np.empty(0, dtype=np.int64)
        return selected, types, offsets, empty, empty.copy(), capacity, compact

    owners = np.repeat(np.arange(n_poses * n_blocks, dtype=np.int64), flat_counts)
    atom = np.arange(total, dtype=np.int64) - flat_prefix[owners]
    p_own = owners // n_blocks
    b_own = owners % n_blocks
    source = rotamer_offsets[selected[p_own, b_own]].astype(np.int64) + atom
    target = p_own * capacity + offsets[p_own, b_own].astype(np.int64) + atom
    return selected, types, offsets, source, target, capacity, compact
