from tmol._load_ext import _load_bridge
from tmol.score.common._scoring_module import _shared_rotamer_tensors

_bridge = _load_bridge()


def _elec_pose_scores(rot_coords, *rest):
    return _bridge.nb_pose_score(
        rot_coords,
        [*rest[:11], *rest[12:22], rest[24]],
        0,
        float(rest[22]),
        bool(rest[23]),
        False,
    )


def _elec_rotamer_scores_shared(rot_coords, *rest):
    return _bridge.nb_rotamer_score(
        rot_coords,
        _shared_rotamer_tensors(rot_coords, rest, param_end=23),
        0,
        float(rest[23]),
        bool(rest[24]),
    )
