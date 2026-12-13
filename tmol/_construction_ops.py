"""Native pose-construction operators without importing structure-file readers."""

from types import SimpleNamespace

from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _gen_pose_leaf_atoms(orig_coords, *rest):
    return _bridge.leaf_atoms(orig_coords, list(rest))


def _resolve_his_taut(*args):
    return _bridge.io_op(0, list(args), 0.0, 0)[0]


def _hydrogen_completion(inputs, weights, coord_dir, dist_dir, mode):
    return tuple(
        _bridge.io_op(1, [*inputs, weights, coord_dir, dist_dir], 0.0, int(mode))
    )


def _hydrogen_input(inputs, tolerance):
    return _bridge.io_op(2, list(inputs), float(tolerance), 0)[0]


_ops = SimpleNamespace(
    gen_pose_leaf_atoms=_gen_pose_leaf_atoms,
    resolve_his_taut=_resolve_his_taut,
    hydrogen_completion=_hydrogen_completion,
    hydrogen_input=_hydrogen_input,
)
