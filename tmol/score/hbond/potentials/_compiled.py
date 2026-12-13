import torch
from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _hbond_pose_scores(rot_coords, *rest, allow_split_pairs=False):
    if len(rest) == 38:
        allow_split_pairs = rest[37]
        rest = rest[:37]
    return _bridge.nb_pose_score(
        rot_coords,
        list(rest[:11]) + list(rest[12:35]) + [rest[36]],
        2,
        5.5,
        bool(rest[35]),
        bool(allow_split_pairs),
    )


def _hbond_rotamer_scores(rot_coords, *rest):
    empty = torch.empty((0, 0), dtype=torch.int32, device=rot_coords.device)
    return _bridge.nb_rotamer_score(
        rot_coords,
        list(rest[:12]) + list(rest[13:36]) + [empty],
        2,
        5.5,
        bool(rest[36]),
    )


def _hbond_rotamer_scores_shared(rot_coords, *rest):
    shared = rest[37]
    if shared.dim() != 2 or shared.size(0) != 3:
        raise RuntimeError(
            "shared hydrogen-bond rotamer dispatch must have shape [3, nnz]"
        )
    if shared.dtype != torch.int32:
        raise RuntimeError(
            "shared hydrogen-bond rotamer dispatch must have dtype int32"
        )
    if shared.device != rot_coords.device:
        raise RuntimeError(
            "shared hydrogen-bond rotamer dispatch must be on the coordinate device"
        )
    return _bridge.nb_rotamer_score(
        rot_coords,
        list(rest[:12]) + list(rest[13:36]) + [shared],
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
