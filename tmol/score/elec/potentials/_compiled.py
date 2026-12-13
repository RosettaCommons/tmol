import torch
from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _check_shared_dispatch(rot_coords, shared):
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


def _elec_pose_scores(rot_coords, *rest):
    return _bridge.nb_pose_score(
        rot_coords,
        list(rest[:11]) + list(rest[12:22]) + [rest[24]],
        0,
        float(rest[22]),
        bool(rest[23]),
        False,
    )


def _elec_rotamer_scores(rot_coords, *rest):
    empty = torch.empty((0, 0), dtype=torch.int32, device=rot_coords.device)
    return _bridge.nb_rotamer_score(
        rot_coords,
        list(rest[:12]) + list(rest[13:23]) + [empty],
        0,
        float(rest[23]),
        bool(rest[24]),
    )


def _elec_rotamer_scores_shared(rot_coords, *rest):
    _check_shared_dispatch(rot_coords, rest[25])
    return _bridge.nb_rotamer_score(
        rot_coords,
        list(rest[:12]) + list(rest[13:23]) + [rest[25]],
        0,
        float(rest[23]),
        bool(rest[24]),
    )
