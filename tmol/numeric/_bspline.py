"""N-dimensional B-spline interpolation with periodic boundary conditions (Thevenaz et al., 2000)."""

import attr
import torch

from tmol.numeric.bspline_compiled import _compiled as compiled
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor

_FIT_OPS = {
    2: compiled._computeCoeffs2,
    3: compiled._computeCoeffs3,
    4: compiled._computeCoeffs4,
}
_BATCH_FIT_OPS = {
    2: compiled._computeCoeffs2Batch,
    3: compiled._computeCoeffs3Batch,
    4: compiled._computeCoeffs4Batch,
}
_INTERP_OPS = {
    2: compiled._interpolate2,
    3: compiled._interpolate3,
    4: compiled._interpolate4,
}


def _lookup_op(ops, ndim: int):
    op = ops.get(ndim)
    if op is None:
        raise ValueError("Unsupported dimensionality in BSplineInterpolation!")
    return op


@attr.s(auto_attribs=True, frozen=True, slots=True)
class BSplineInterpolation:
    """Periodic 2D-4D B-spline interpolation on unit-spaced CPU coordinate grids."""

    coeffs: Tensor[torch.float]
    n_interp_dims: int

    @classmethod
    @_validate_args
    def from_coordinates(cls, coords: Tensor[torch.float]):
        """Construct a BSplineInterpolation instance from 2D-4D input coordinates."""
        return cls(
            coeffs=cls._coefficients_from_coordinates(coords), n_interp_dims=coords.ndim
        )

    @staticmethod
    def _coefficients_from_coordinates(
        coords: Tensor[torch.float],
    ) -> Tensor[torch.float]:
        """Compute coefficients for already-validated CPU coordinates."""
        assert coords.device == torch.device("cpu")
        op = _FIT_OPS.get(coords.ndim)
        if op is None:
            raise ValueError("Unsupported dimensionality in BSplineInterpolation!")
        coeffs = coords.clone(memory_format=torch.contiguous_format)
        op(coeffs)
        return coeffs

    @staticmethod
    def _coefficients_from_coordinate_tables(coordinates):
        """Compute coefficients for a same-rank sequence of CPU tables."""
        coeffs = [
            table.clone(memory_format=torch.contiguous_format) for table in coordinates
        ]
        if not coeffs:
            return coeffs
        ndim = coeffs[0].ndim
        if any(table.ndim != ndim for table in coeffs):
            raise ValueError("B-spline coordinate tables must have the same rank")
        op = _BATCH_FIT_OPS.get(ndim)
        if op is None:
            raise ValueError("Unsupported dimensionality in BSplineInterpolation!")
        op(coeffs)
        return coeffs

    @_validate_args
    def interpolate(self, X: Tensor[torch.float][...]) -> Tensor[torch.float]:
        """Interpolate values at CPU points ``X`` of shape ``[n_points, n_interp_dims]``."""
        if X.ndim == 1:
            X = X[None, :]
        assert X.ndim == 2 and X.shape[1] == self.n_interp_dims
        assert X.device == torch.device("cpu")
        op = _INTERP_OPS.get(self.coeffs.ndim)
        if op is None:
            raise ValueError("Unsupported dimensionality in BSplineInterpolation!")
        return op(self.coeffs, X)[0]
