from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _disulfide_pose_scores(rot_coords, *rest):
    return _bridge.exact_pose_score(
        rot_coords, list(rest[:11]) + list(rest[12:-1]), 4, bool(rest[-1])
    )


def _disulfide_rotamer_scores(rot_coords, *rest):
    return _bridge.exact_rotamer_score(
        rot_coords, list(rest[:11]) + list(rest[13:-1]), 4, bool(rest[-1]), False
    )
