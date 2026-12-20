"""Reference planes for extended polymer chains."""

import numpy as np
import pytest

from tmol_core.io.extended import _junction_atom


@pytest.mark.parametrize(
    "ref, expected",
    [
        ([0, 0, 0], [2, 1, 0]),
        ([1, 0, 0], [2, 1, 0]),
        ([1, 0, 1e-9], [2, 1, 0]),
        ([1e-6, 0, 1e-13], [2, 0, 1]),
    ],
)
def test_straight_junction_uses_a_fixed_plane_only_when_needed(ref, expected):
    # Along the x-axis, zero torsion follows the bend in z or defaults to y.
    point = _junction_atom(
        np.array(ref), np.zeros(3), np.array([2, 0, 0]), 1, np.pi / 2, 0
    )
    np.testing.assert_allclose(point, expected, atol=1e-14)


def test_coincident_junction_atoms_have_no_bond_axis():
    origin = np.zeros(3)
    with pytest.raises(np.linalg.LinAlgError, match="nonzero bond length"):
        _junction_atom(np.ones(3), origin, origin, 1, np.pi / 2, 0)
