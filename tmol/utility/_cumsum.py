"""Legacy import paths for the validated prefix-sum helpers."""

from tmol_core.array import host_offsets
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.utility.tensor._common_operations import (  # noqa: F401
    _exclusive_cumsum1d,
    _exclusive_cumsum2d,
    _exclusive_cumsum2d_and_totals as _exclusive_cumsum2d_w_totals,
)


@_validate_args
def _exclusive_cumsum(inds: NDArray[int][:]) -> NDArray[int][:]:
    return host_offsets(inds)
