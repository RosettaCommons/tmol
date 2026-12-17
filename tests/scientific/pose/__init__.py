"""Queries shared by pose, structure and scoring tests."""

from tmol_core.runtime import to_numpy


def block_type_names(pose, index=0):
    """Names of one pose's blocks, retaining any padding."""
    types = pose.packed_block_types.active_block_types
    return [
        types[i].name if i >= 0 else None for i in pose.block_type_ind[index].tolist()
    ]


def real_coords(pose, index=0):
    """Coordinates of one pose, excluding batch padding."""
    return to_numpy(pose.coords[index])[to_numpy(pose.real_atoms[index])]


def pdb_fragment(api, pdb, device, end=None):
    return api.pose_stack_from_file(
        pdb,
        device=device,
        residue_end=end,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


def ragged_ubiquitin(api, pdb, device):
    poses = [pdb_fragment(api, pdb, device, end) for end in (40, 60)]
    return api.PoseStackBuilder.from_poses(poses, device=device)


def distinct_proteins(api, systems_bysize, device):
    """Single-pose PoseStacks for three unrelated proteins (40, 75, 150 res)."""
    return [
        api.pose_stack_from_file(
            systems_bysize[nres],
            device=device,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
        for nres in (40, 75, 150)
    ]


def assert_all_source_connections(pose, array):
    """Compare every inter-residue bond by residue and atom identity."""
    import biotite.structure as struc
    import numpy as np

    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    assert int((pose.block_type_ind >= 0).sum()) == len(starts) - 1
    atom_res = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    expected = {
        frozenset(
            (
                (int(atom_res[a]), str(array.atom_name[a])),
                (int(atom_res[b]), str(array.atom_name[b])),
            )
        )
        for a, b, _ in array.bonds.as_array()
        if atom_res[a] != atom_res[b]
    }
    types = [
        pose.packed_block_types.active_block_types[int(i)]
        for i in to_numpy(pose.block_type_ind[0])
    ]
    actual = {
        frozenset(
            (
                (block, types[block].connections[conn].atom),
                (partner, types[partner].connections[port].atom),
            )
        )
        for block, row in enumerate(to_numpy(pose.inter_residue_connections[0]))
        for conn, (partner, port) in enumerate(row)
        if partner >= 0
    }
    assert actual == expected
