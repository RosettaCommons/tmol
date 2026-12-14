from tmol._load_ext import _load_bridge
from tmol.score.common._scoring_module import _shared_rotamer_tensors

_bridge = _load_bridge()


def _hbond_pose_scores(rot_coords, *rest, allow_split_pairs=False):
    if len(rest) == 38:
        allow_split_pairs = rest[37]
        rest = rest[:37]
    return _bridge.nb_pose_score(
        rot_coords,
        [*rest[:11], *rest[12:35], rest[36]],
        2,
        5.5,
        bool(rest[35]),
        bool(allow_split_pairs),
    )


def _hbond_rotamer_scores_shared(rot_coords, *rest):
    return _bridge.nb_rotamer_score(
        rot_coords,
        _shared_rotamer_tensors(rot_coords, rest, param_end=36),
        2,
        5.5,
        bool(rest[36]),
    )


def _hbond_rotamer_spheres(rot_coords, *rest):
    return _bridge.rotamer_spheres(rot_coords, list(rest))


def _hbond_rotamer_dispatch_page(first_rot_block_type, block_spheres, *rest):
    return _bridge.rotamer_dispatch_page(
        block_spheres,
        [first_rot_block_type, *rest[:4]],
        float(rest[4]),
        int(rest[5]),
        int(rest[6]),
    )


def _gen_hbond_bases(*args):
    return _bridge.hbond_bases(True, list(args))


def _gen_hbond_base_indices(*args):
    return _bridge.hbond_bases(False, list(args))


_gather_hbond_bases = _bridge.gather_hbond_bases
