from tmol._load_ext import _load_bridge

_bridge = _load_bridge()

_forward_kin_op = _bridge.kin_forward
_forward_only_op = _bridge.kin_forward_only
_forward_with_ht_op = _bridge.kin_forward_with_ht
_kin_deriv_op = _bridge.kin_deriv
_inverse_kin = _bridge.kin_inverse


def _assemble_pose(max_n_pose_atoms, *tensors):
    return _bridge.kin_stencil(0, list(tensors), int(max_n_pose_atoms), 0)


def _get_kfo_indices_for_atoms(*tensors):
    return _bridge.kin_stencil(1, list(tensors), 0, 0)


def _get_kfo_atom_parents(*tensors):
    return _bridge.kin_stencil(2, list(tensors), 0, 0)


def _get_children_op(*tensors):
    return _bridge.kin_stencil(3, list(tensors), 0, 0)


def _get_id_and_frame_xyz(max_n_pose_atoms, *tensors):
    return _bridge.kin_stencil(4, list(tensors), int(max_n_pose_atoms), 0)


def _calculate_ff_edge_delays(*tensors):
    return _bridge.kin_stencil(5, list(tensors), 0, 0)


def _get_jump_atom_indices(*tensors):
    return _bridge.kin_stencil(6, list(tensors), 0, 0)


def _get_block_parent_connectivity_from_toposort(*tensors):
    return _bridge.kin_stencil(7, list(tensors), 0, 0)[0]


def _get_kinforest_scans_from_stencils(max_n_atoms, t0, t1, t2, t3, max_delay, *rest):
    return _bridge.kin_stencil(
        8, [t0, t1, t2, t3, *rest], int(max_n_atoms), int(max_delay)
    )


_get_kinforest_scans_from_stencils2 = _get_kinforest_scans_from_stencils


def _minimizer_map_from_movemap(kinforest_id, max_n_atoms, *rest):
    pre = list(rest[:12])
    flags = rest[12:18]
    post = list(rest[18:])
    mask = sum((1 << i) for i, flag in enumerate(flags) if flag)
    return _bridge.kin_stencil(9, [kinforest_id, *pre, *post], int(max_n_atoms), mask)[
        0
    ]
