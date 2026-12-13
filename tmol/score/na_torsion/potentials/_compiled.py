from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _na_torsion_pose_score(coords, *rest):
    return tuple(_bridge.na_torsion_pose(coords, list(rest[:-2]), rest[-2], rest[-1]))


def _na_torsion_native_score(coords, *rest):
    return tuple(
        _bridge.na_torsion_native(
            coords, list(rest[:-4]), rest[-4], rest[-3], rest[-2], bool(rest[-1])
        )
    )


def _na_rotamer_topology(*args):
    return tuple(_bridge.na_rotamer_topology(list(args)))
