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
