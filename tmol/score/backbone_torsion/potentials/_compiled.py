from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _backbone_torsion_pose_score(rot_coords, *rest):
    return _bridge.exact_pose_score(
        rot_coords, list(rest[:11]) + list(rest[12:-1]), 0, bool(rest[-1])
    )


def _backbone_torsion_rotamer_score(rot_coords, *rest):
    return _bridge.exact_rotamer_score(
        rot_coords, list(rest[:12]) + list(rest[13:-1]), 0, bool(rest[-1]), False
    )


def _iter_packing_rotamer_scores(*args):
    rot_coords, *rest, topology_only = args
    yield _bridge.exact_rotamer_score(
        rot_coords,
        list(rest[:12]) + list(rest[13:-1]),
        0,
        bool(rest[-1]),
        bool(topology_only),
    )
