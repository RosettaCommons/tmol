import torch
from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _gen_pose_waters(rot_coords, *rest):
    return _bridge.water_gen(rot_coords, list(rest[:12]) + list(rest[13:]))


def _lk_ball_pose_score(rot_coords, *rest, allow_split_backward=False):
    if len(rest) == 29:
        allow_split_backward = rest[28]
        rest = rest[:28]
    return _bridge.lk_ball_pose_score(
        rot_coords,
        rest[25],
        list(rest[:11]) + list(rest[12:24]) + [rest[27]],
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


def _lk_ball_rotamer_score(rot_coords, *rest):
    empty = torch.empty((0, 0), dtype=torch.int32, device=rot_coords.device)
    return _bridge.lk_ball_rotamer_score(
        rot_coords,
        rest[26],
        list(rest[:12]) + list(rest[13:25]) + [empty],
        float(rest[25]),
        bool(rest[27]),
    )


def _lk_ball_rotamer_score_shared(rot_coords, *rest):
    shared = rest[28]
    if shared.dim() != 2 or not (
        shared.size(0) == 3 or (shared.size(0) == 0 and shared.size(1) == 0)
    ):
        raise RuntimeError(
            "shared rotamer dispatch indices must have shape [3, nnz] or [0, 0]"
        )
    if shared.dtype != torch.int32:
        raise RuntimeError("shared rotamer dispatch indices must have dtype int32")
    if shared.device != rot_coords.device:
        raise RuntimeError(
            "shared rotamer dispatch indices must be on the coordinate device"
        )
    return _bridge.lk_ball_rotamer_score(
        rot_coords,
        rest[26],
        list(rest[:12]) + list(rest[13:25]) + [shared],
        float(rest[25]),
        bool(rest[27]),
    )
