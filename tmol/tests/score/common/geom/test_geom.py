"""Check the Torch backward wrapper for each native geometry derivative."""

import numpy as np
from scipy.stats import special_ortho_group
import torch

from tests.native.geometry import (
    angle_vecs,
    dihedral_points,
    dihedral_test_data,
    dist_vecs,
)
from tmol.tests import gradcheck, VectorizedOp
from . import geom


def check_gradient(fn, points, **options):
    inputs = tuple(torch.tensor(p).double().requires_grad_() for p in points)
    gradcheck(VectorizedOp(fn), inputs, **options)


def test_distance_gradcheck():
    dists = np.linspace(0, 10, 100, endpoint=True)
    points = np.array([dist_vecs(d) for d in dists]).swapaxes(0, 1)
    check_gradient(geom.distance_V_dV, points, eps=1e-3)


def angle_points():
    angles = np.linspace(1e-5, np.pi, 100, endpoint=False)
    return np.array([angle_vecs(a) for a in angles]).swapaxes(0, 1)


def test_interior_angle_gradcheck():
    check_gradient(geom.interior_angle_V_dV, angle_points())


def test_cos_interior_angle_gradcheck():
    check_gradient(geom.cos_interior_angle_V_dV, angle_points())


def test_dihedral_angle_values_gradcheck():
    rot = special_ortho_group.rvs(3)
    for chi in np.linspace(-np.pi, np.pi, 45, endpoint=False)[1:]:
        points = dihedral_points(chi)
        check_gradient(geom.dihedral_angle_V_dV, points)
        check_gradient(geom.dihedral_angle_V_dV, [p @ rot for p in points])


def test_coord_dihedral_angle_gradcheck():
    coords, atoms, _ = dihedral_test_data()
    # The missing atom participates only in the native value check.
    check_gradient(geom.dihedral_angle_V_dV, coords[atoms[:-1].T])
