"""Inputs and NumPy signatures shared by native values and Torch gradcheck."""

from types import SimpleNamespace
import numpy as np


def vectorized_geometry(module):
    """Broadcast scalar C++ values and their per-input Cartesian gradients."""
    functions = {}
    for name in ("distance", "interior_angle", "cos_interior_angle", "dihedral_angle"):
        args = "(3),(3),(3),(3)" if name == "dihedral_angle" else "(3),(3)"
        for suffix, result in (("_V", "()"), ("_V_dV", f"(),{args}")):
            key = name + suffix
            functions[key] = np.vectorize(
                getattr(module, key), signature=f"{args}->{result}"
            )
    return SimpleNamespace(**functions)


def dist_vecs(dist):
    return [[-dist / 2, 0.0, 0.0], [dist / 2, 0.0, 0.0]]


def angle_vecs(theta):
    return [[10.0, 0.0, 0.0], [2 * np.cos(theta), 2 * np.sin(theta), 0.0]]


def dihedral_points(chi):
    v1, v2 = angle_vecs(chi)

    return [[v1[0], v1[1], 0], [0, 0, 0.5], [0, 0, 1.75], [v2[0], v2[1], 2.25]]


def dihedral_test_data():
    from tmol_core.units import _parse_angle

    coords = np.array(
        [
            [24.969, 13.428, 30.692],  # N
            [24.044, 12.661, 29.808],  # CA
            [22.785, 13.482, 29.543],  # C
            [21.951, 13.670, 30.431],  # O
            [23.672, 11.328, 30.466],  # CB
            [22.881, 10.326, 29.620],  # CG
            [23.691, 9.935, 28.389],  # CD1
            [22.557, 9.096, 30.459],  # CD2
            [np.nan, np.nan, np.nan],
        ]
    )

    dihedral_atoms = np.array(
        [[0, 1, 2, 3], [0, 1, 4, 5], [1, 4, 5, 6], [1, 4, 5, 7], [8, 0, 1, 3]]
    )

    # The clipped native acos returns zero for the last, missing atom.
    angles = ("-71.21515 deg", "-171.94319 deg", "60.82226 deg", "-177.63641 deg", "0")
    return coords, dihedral_atoms, np.array([_parse_angle(a) for a in angles])
