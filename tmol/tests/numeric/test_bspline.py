import torch
import numpy
import pytest
from tmol.numeric._bspline import BSplineInterpolation


def _ricker_grid(*half_widths):
    ndim = len(half_widths)
    r2 = sum(
        torch.arange(-w, w + 1, dtype=torch.float).reshape(
            tuple(-1 if i == j else 1 for j in range(ndim))
        )
        ** 2
        for i, w in enumerate(half_widths)
    )
    return ((1 - r2) * torch.exp(-0.5 * r2)).type(torch.float)


def _assert_bspline_interpolates(half_widths, coords, expected=None):
    grid = _ricker_grid(*half_widths)
    interp = BSplineInterpolation.from_coordinates(grid).interpolate(
        torch.tensor(coords, dtype=torch.float)
    )
    if expected is None:
        expected = grid[tuple(int(v.item()) for v in coords)]
    numpy.testing.assert_allclose(interp, expected, atol=1e-5)


@pytest.mark.parametrize("input", [torch.tensor([2.0, 5.0]), torch.tensor([3.0, 4.0])])
def test_2d_bspline(input):
    _assert_bspline_interpolates((5, 5), input)


@pytest.mark.parametrize(
    "input, expected",
    [(torch.tensor([3.125, 4.5]), -0.406765), (torch.tensor([3.25, 4.75]), -0.414712)],
)
def test_2d_bspline_off_grid(input, expected):
    _assert_bspline_interpolates((5, 5), input, expected)


@pytest.mark.parametrize(
    "input, expected",
    [
        (torch.tensor([0.15625, 6 - 0.15625]), -0.004631),
        (torch.tensor([0.140625, 0.125]), -0.004126),
        (torch.tensor([5.140625, 0.125]), -0.019515),
        (torch.tensor([6.140625, 6.140625]), -0.000967),
    ],
)
def test_2d_bspline_off_grid_at_edges(input, expected):
    _assert_bspline_interpolates((3, 3), input, expected)


@pytest.mark.parametrize("input", [torch.tensor([2.0, 5.0]), torch.tensor([3.0, 4.0])])
def test_2d_bspline_not_square(input):
    _assert_bspline_interpolates((5, 8), input)


@pytest.mark.parametrize(
    "input", [torch.tensor([2.0, 3.0, 5.0]), torch.tensor([3.0, 4.0, 1.0])]
)
def test_3d_bspline(input):
    _assert_bspline_interpolates((5, 5, 5), input)


@pytest.mark.parametrize(
    "input", [torch.tensor([2.0, 3.0, 5.0]), torch.tensor([3.0, 4.0, 1.0])]
)
def test_3d_bspline_not_square(input):
    _assert_bspline_interpolates((4, 5, 6), input)


@pytest.mark.parametrize(
    "input", [torch.tensor([2.0, 3.0, 5.0, 7.0]), torch.tensor([3.0, 4.0, 1.0, 7.0])]
)
def test_4d_bspline(input):
    _assert_bspline_interpolates((5, 5, 5, 5), input)
