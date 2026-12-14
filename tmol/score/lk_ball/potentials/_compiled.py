from tmol._load_ext import _load_bridge
from tmol.score.common._scoring_module import _shared_rotamer_tensors

_bridge = _load_bridge()


def _gen_pose_waters(rot_coords, *rest):
    return _bridge.water_gen(rot_coords, [*rest[:12], *rest[13:]])


def _lk_ball_pose_score(rot_coords, *rest, allow_split_backward=False):
    if len(rest) == 29:
        allow_split_backward = rest[28]
        rest = rest[:28]
    return _bridge.lk_ball_pose_score(
        rot_coords,
        rest[25],
        [*rest[:11], *rest[12:24], rest[27]],
        float(rest[24]),
        bool(rest[26]),
        bool(allow_split_backward),
    )


def _lk_ball_pose_score_water(
    coords, waters, score, water, max_rots, max_dis, block_pairs, split_pairs
):
    return _bridge.lk_ball_pose_score_water(
        coords,
        waters,
        list(score),
        list(water),
        float(max_dis),
        bool(block_pairs),
        bool(split_pairs),
    )


def _lk_ball_rotamer_score_shared(rot_coords, *rest):
    return _bridge.lk_ball_rotamer_score(
        rot_coords,
        rest[26],
        _shared_rotamer_tensors(rot_coords, rest, param_end=25),
        float(rest[25]),
        bool(rest[27]),
    )
