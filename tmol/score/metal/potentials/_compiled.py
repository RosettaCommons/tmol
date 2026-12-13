from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _metal_coordination_pose_scores(rot_coords, *rest):
    return _bridge.exact_pose_score(
        rot_coords, list(rest[:11]) + list(rest[12:-1]), 5, bool(rest[-1])
    )


def _metal_coordination_rotamer_scores(rot_coords, *rest):
    return _bridge.exact_rotamer_score(
        rot_coords, list(rest[:11]) + list(rest[13:-1]), 5, bool(rest[-1]), False
    )
