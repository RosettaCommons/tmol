import torch
from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _ljlk_pose_scores(rot_coords, *rest):
    return _bridge.nb_pose_score(
        rot_coords,
        list(rest[:11]) + list(rest[12:24]) + [rest[26]],
        1,
        float(rest[24]),
        bool(rest[25]),
        False,
    )


def _ljlk_elec_pose_scores(rot_coords, *rest, n_valid_rots=-1):
    if len(rest) == 28:
        n_valid_rots = rest[27]
        rest = rest[:27]
    empty_w = torch.empty((0,), dtype=rot_coords.dtype, device=rot_coords.device)
    return _bridge.ljlk_elec_pose_score(
        rot_coords,
        list(rest[:11]) + list(rest[12:27]),
        empty_w,
        False,
        int(n_valid_rots),
    )


def _ljlk_elec_weighted_pose_scores(rot_coords, *rest, n_valid_rots=-1):
    if len(rest) == 29:
        n_valid_rots = rest[28]
        rest = rest[:28]
    return _bridge.ljlk_elec_pose_score(
        rot_coords,
        list(rest[:11]) + list(rest[12:27]),
        rest[27],
        True,
        int(n_valid_rots),
    )


_weighted_fused_score_sum = _bridge.weighted_fused_score_sum


def _ljlk_rotamer_scores(rot_coords, *rest):
    return _bridge.nb_rotamer_score(
        rot_coords,
        list(rest[:12]) + list(rest[13:25]),
        1,
        float(rest[25]),
        bool(rest[26]),
    )


def _ljlk_elec_rotamer_dispatch(rot_coords, *rest):
    return _bridge.ljlk_elec_rotamer_dispatch(
        rot_coords, list(rest[:7]), float(rest[7]), int(rest[8]), int(rest[9])
    )


def _ljlk_elec_weighted_rotamer_scores(rot_coords, *rest):
    return _bridge.ljlk_elec_weighted_rotamer_scores(
        rot_coords,
        list(rest[:12]) + list(rest[13:27]),
        float(rest[27]),
        rest[28],
        rest[29],
        rest[30],
    )


def _build_compact_block_neighbors(rot_coords, *rest):
    return _bridge.build_compact_block_neighbors(
        rot_coords, list(rest[:7]), float(rest[7])
    )
