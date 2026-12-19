"""Reference ions and donor positions used in metal geometry tests."""

import numpy

from tmol_core.chemical import _metal_table

IONS = {(ion["element"], ion["oxidation_state"]): ion for ion in _metal_table()["ions"]}
VERTICES = {g["name"]: g["vertices"] for g in _metal_table()["geometries"]}


def place(directions, distance):
    """Donors at a given distance along each direction, metal at the origin."""
    d = numpy.asarray(directions, dtype=numpy.float64)
    return d / numpy.linalg.norm(d, axis=1, keepdims=True) * distance
