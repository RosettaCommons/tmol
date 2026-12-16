"""Queries shared by pose, structure and scoring tests."""


def block_type_names(pose):
    """Names of the first pose's blocks, retaining any padding."""
    types = pose.packed_block_types.active_block_types
    return [types[i].name if i >= 0 else None for i in pose.block_type_ind[0].tolist()]
