import numpy
from tmol_core.array import host_offsets
from tmol_core.array import invert_mapping as _invert_mapping  # noqa: F401
from typing import Union
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args


@_validate_args
def _exclusive_cumsum1d(
    inds: Union[NDArray[numpy.int32][:], NDArray[numpy.int64][:]],
) -> Union[NDArray[numpy.int32][:], NDArray[numpy.int64][:]]:
    return host_offsets(inds)


@_validate_args
def _exclusive_cumsum2d(
    inds: Union[NDArray[numpy.int32][:, :], NDArray[numpy.int64][:, :]],
) -> Union[NDArray[numpy.int32][:, :], NDArray[numpy.int64][:, :]]:
    return host_offsets(inds)
