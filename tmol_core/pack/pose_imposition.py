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


def validate_constraint_identities(
    constraint_atoms, old, new, blocks, *, rotamer_ranges=None
):
    """Check each constrained atom in the proposed pose or all its candidate types."""
    atoms = np.unique(np.asarray(constraint_atoms).reshape(-1, 3), axis=0)
    atoms = atoms[atoms[:, 0] >= 0]
    for pose, block, atom in atoms:
        original = blocks[old[pose, block]]
        if rotamer_ranges is None:
            types = (new[pose, block],)
        else:
            offsets, counts = rotamer_ranges
            start = offsets[pose, block]
            types = np.unique(new[start : start + counts[pose, block]])
        for index in types:
            selected = blocks[index]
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
    *,
    collapse=None,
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
    if np.any(flags.sum(axis=1) != molten_counts) or np.any(
        molten_counts > choices.shape[1]
    ):
        raise ValueError("Invalid pose imposition assignment or molten count")
    selected = fixed_rotamers.copy()
    if np.any(flags):
        pose, block = np.nonzero(flags)
        molten = np.cumsum(flags, axis=1)[pose, block] - 1
        choice = choices[pose, molten]
        offset = retained_offsets[pose, molten]
        limit = retained_to_original.size
        if np.any(
            (offset < 0) | (offset >= limit) | (choice < 0) | (choice >= limit - offset)
        ):
            raise ValueError("Invalid pose imposition assignment")
        selected[pose, block] = retained_to_original[offset + choice]
    if np.any((original_types < -1) | ((original_types >= 0) & (selected < 0))):
        raise ValueError("Invalid pose imposition assignment")
    if collapse is not None:
        from .correlation import expand_group_assignments

        return expand_group_assignments(selected, collapse)
    return selected


def plan_pose_imposition(
    original_types,
    selected,
    rotamer_types,
    type_natoms,
    rotamer_offsets,
    original_offsets,
    original_capacity,
    n_coordinates,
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

    types = np.full((n_poses, n_blocks), -1, dtype=np.int64)
    counts = np.zeros((n_poses, n_blocks), dtype=np.int64)
    real = original_types >= 0
    rot = selected[real]
    if np.any((rot < 0) | (rot >= len(rotamer_types))):
        raise ValueError("Invalid pose imposition assignment")
    rt = rotamer_types[rot]
    if np.any((rt < 0) | (rt >= len(type_natoms))):
        raise ValueError("Invalid pose imposition topology")
    cnt = type_natoms[rt].astype(np.int64)
    ro = rotamer_offsets[rot].astype(np.int64)
    if np.any((cnt < 0) | (ro < 0) | (ro + cnt > n_coordinates)):
        raise ValueError("Invalid pose imposition coordinate offset")
    types[real], counts[real] = rt, cnt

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
    if np.any(bad_off):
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


def build_imposition_pose(
    pose,
    orig_types_np,
    orig_offsets_np,
    n_atoms_np,
    types_np,
    offsets_np,
    capacity,
    changed,
    *,
    coords=None,
    check_connections=False,
):
    """Construct the topology-updated ``PoseStack`` for an imposition plan."""
    from tmol_core.pose.bond_separation import InterBlockBondsep

    b, pbt = pose._backend(), pose.packed_block_types
    with b.device_scope(pose.device):
        new_coords = (
            b.zeros(
                (pose.n_poses, capacity, 3), dtype=pose.coords.dtype, device=pose.device
            )
            if coords is None
            else coords
        )
        if not changed:
            return pose.replace(coords=new_coords)
        types_i32 = types_np.astype(np.int32)
        blocks = pbt.active_block_types
        if pose.constraint_set is not None and pose.constraint_set.n_constraints:
            validate_constraint_identities(
                b.to_numpy(pose.constraint_set.constraint_atoms),
                orig_types_np,
                types_i32,
                blocks,
            )
        connections_np = b.to_numpy(pose.inter_residue_connections)
        if check_connections:
            for q, block, port in zip(*np.nonzero(connections_np[..., 0] >= 0)):
                old_name = blocks[orig_types_np[q, block]].connections[port].name
                if (
                    blocks[types_i32[q, block]].connection_to_cidx.get(old_name, -1)
                    != port
                ):
                    raise NotImplementedError(
                        "design must preserve bonded connection port identities"
                    )
        new_bt = b.from_numpy(types_i32, device=pose.device, dtype=b.dtype("int32"))
        new_off = b.from_numpy(offsets_np, device=pose.device, dtype=b.dtype("int32"))
        new_ibb = InterBlockBondsep.from_pbt(
            pbt, types_i32, connections_np, device=pose.device
        )
        new_pdb_info = impose_pdb_info(
            pose.pdb_info,
            orig_types_np,
            types_i32,
            orig_offsets_np,
            offsets_np,
            n_atoms_np,
            capacity,
            blocks,
        )
        return pose.replace(
            coords=new_coords,
            block_type_ind=new_bt,
            block_coord_offset=new_off,
            inter_block_bondsep=new_ibb,
            pdb_info=new_pdb_info,
        )
