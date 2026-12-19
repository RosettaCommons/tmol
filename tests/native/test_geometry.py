"""Value and rotation checks for the shared native geometry kernels."""

import pytest
from pytest import approx
from numpy import cos, linspace, pi
from scipy.stats import special_ortho_group

from . import ROOT, load_pybind, requires_cxx
from .geometry import (
    angle_vecs,
    dihedral_points,
    dihedral_test_data,
    dist_vecs,
    vectorized_geometry,
)

pytestmark = requires_cxx


@pytest.fixture(scope="module")
def geom(tmp_path_factory):
    module = load_pybind(
        tmp_path_factory.mktemp("geometry"),
        "_geometry",
        ROOT / "tmol/tests/score/common/geom/geom.pybind.cpp",
    )
    geom = vectorized_geometry(module)
    geom.single = vectorized_geometry(module.single)
    return geom


def test_distance_values(geom):
    dists = linspace(0, 10, 100, endpoint=True)
    rot = special_ortho_group.rvs(3)
    for dist in dists:
        v1, v2 = dist_vecs(dist)

        assert geom.distance_V(v1, v2) == approx(dist)
        assert geom.distance_V_dV(v1, v2)[0] == approx(dist)

        assert geom.distance_V(v1 @ rot, v2 @ rot) == approx(dist)
        assert geom.distance_V_dV(v1 @ rot, v2 @ rot)[0] == approx(dist)


def test_interior_angle_values(geom):
    thetas = linspace(0, pi, 250, endpoint=False)
    rot = special_ortho_group.rvs(3)

    for theta in thetas:
        v1, v2 = angle_vecs(theta)

        assert geom.interior_angle_V(v1, v2) == approx(theta)
        assert geom.interior_angle_V_dV(v1, v2)[0] == approx(theta)

        assert geom.interior_angle_V(v1 @ rot, v2 @ rot) == approx(theta)
        assert geom.interior_angle_V_dV(v1 @ rot, v2 @ rot)[0] == approx(theta)


@pytest.mark.parametrize("dy", [0.0, 1e-5, -1e-5])
def test_nearly_opposite_vectors(geom, dy):
    # In float32, both the dot product and the product of lengths round
    # to unit magnitude. The cross product still resolves the small bend.
    a, b = [1.0, 0.0, 0.0], [-1.0, dy, 0.0]
    expected = pi - abs(dy)
    angle, da, db = geom.single.interior_angle_V_dV(a, b)
    assert geom.single.interior_angle_V(a, b) == approx(expected, abs=2e-7)
    assert angle == approx(expected, abs=2e-7)
    # At exact collinearity there is no preferred bending direction.
    sign = (dy > 0) - (dy < 0)
    assert da == approx([0, -sign, 0], abs=2e-7)
    assert db == approx([-abs(dy), -sign, 0], abs=2e-7)


def test_cos_interior_angle_values(geom):
    thetas = linspace(0, pi, 250, endpoint=False)
    rot = special_ortho_group.rvs(3)

    for theta in thetas:
        v1, v2 = angle_vecs(theta)

        assert geom.cos_interior_angle_V(v1, v2) == approx(cos(theta))
        assert geom.cos_interior_angle_V_dV(v1, v2)[0] == approx(cos(theta))

        assert geom.cos_interior_angle_V(v1 @ rot, v2 @ rot) == approx(cos(theta))
        assert geom.cos_interior_angle_V_dV(v1 @ rot, v2 @ rot)[0] == approx(cos(theta))


def test_dihedral_angle_values(geom):
    chis = linspace(-pi, pi, 361, endpoint=False)[1:]
    rot = special_ortho_group.rvs(3)

    for chi in chis:
        I, J, K, L = dihedral_points(chi)

        assert geom.dihedral_angle_V(I, J, K, L) == approx(chi)
        assert geom.dihedral_angle_V(I @ rot, J @ rot, K @ rot, L @ rot) == approx(chi)


def test_coord_dihedrals(geom):
    coords, atoms, dihedrals = dihedral_test_data()
    points = coords[atoms.T]
    assert geom.dihedral_angle_V(*points) == approx(dihedrals, nan_ok=True)
    assert geom.dihedral_angle_V_dV(*points)[0] == approx(dihedrals, nan_ok=True)
