"""Framework-neutral NumPy metadata operations."""

import numpy
from typing import Optional

_INT32_SAFE = frozenset(
    (numpy.int8, numpy.uint8, numpy.int16, numpy.uint16, numpy.int32)
)


def fits_int32(array: numpy.ndarray) -> bool:
    """Skip scanning indices when their dtype already fits in signed int32."""
    return (
        not array.size
        or array.dtype.type in _INT32_SAFE
        or (array.min() >= -(1 << 31) and array.max() < (1 << 31))
    )


def check_int32(value, message: str = "indices exceed int32") -> numpy.ndarray:
    """Validate signed int32 range and return an int32 NumPy view/copy."""
    arr = numpy.asarray(value)
    if not fits_int32(arr):
        raise OverflowError(message)
    return arr.astype(numpy.int32, copy=False)


def invert_mapping(
    a_2_b: numpy.ndarray,
    n_elements_b: Optional[int] = None,
    sentinel: Optional[int] = -1,
):
    """Create the inverse mapping, b_2_a, given the input mapping, a_2_b"""
    if n_elements_b is None:
        n_elements_b = numpy.max(a_2_b) + 1

    b_2_a = numpy.full((n_elements_b,), sentinel, dtype=a_2_b.dtype)

    b_2_a[a_2_b] = numpy.arange(a_2_b.shape[0], dtype=a_2_b.dtype)
    return b_2_a
