"""Precompiled geometry for Torch autograd tests."""

from tests.native.geometry import vectorized_geometry
from tmol._load_ext import _load_module

geom = vectorized_geometry(
    _load_module(
        __name__,
        __file__,
        "geom.pybind.cpp",
        "tmol.tests.score.common.geom._ext",
    )
)
dihedral_angle_V = geom.dihedral_angle_V
