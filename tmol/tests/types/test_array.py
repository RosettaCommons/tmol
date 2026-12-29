"""Validation preserves the input type. Conversion may cast the dtype."""

import numpy as np
import pytest
import torch

from tmol.types._array import NDArray
from tmol.types._torch import Tensor

_a, _tf, _tt = np.array, torch.Tensor, torch.tensor


def _r30():
    return np.arange(30)


def _r3():
    return np.arange(3)


def _r30f():
    return np.arange(30, dtype="f")


def _t30():
    return torch.zeros(30)


def _tr30():
    return torch.arange(30)


def _tr3():
    return torch.arange(3)


integer_rows = [
    _r30().reshape(10, 3),
    _r3().reshape(1, 3),
    _a([[1, 2, 3]]),
    _a([[1.0, 2.0, 3.0]]).astype(int),
]
other_rows = [
    _r30().reshape(3, 10),
    _r3(),
    _r30().reshape(10, 3).astype(float),
    _a([[1.0, 2.0, 3.0]]),
    [1, 2, 3],
    [[1, 2, 3]],
    _a([["one", "two", "three"]]),
]
non_tensor_rows = integer_rows + other_rows
float_vectors = [_t30(), _tf([1, 2, 3])]
invalid_float_vectors = [
    _t30().reshape(3, 10),
    *(torch.zeros(30, dtype=d) for d in (torch.int32, torch.float64)),
    _a([1.0, 2.0, 3.0], dtype="f"),
    _r30f(),
    _r30(),
    np.arange(30, dtype=float),
    _a([1.0, 2.0, 3.0]),
    _r30f().reshape(10, 3),
    *other_rows,
]
_BAD_BOOL = [
    *non_tensor_rows,
    _a([[0, 1, 1]], dtype="u1"),
    torch.zeros(30, dtype=torch.int64).reshape(3, 10),
    _tf([True, True, False]),
    _tt([1, 1, 0], dtype=torch.uint8),
    _tf([[1, 2, 3]]),
    _t30(),
]
_OBJ_OK = [_a(v, dtype=object) for v in (["one", "two", "three"], [1, 2, 3])]
_VAL_CASES = [
    (NDArray[int][:, 3], integer_rows, other_rows),
    (
        NDArray[object][:],
        _OBJ_OK,
        [_a(["one", "two", "three"]), _r30(), *non_tensor_rows],
    ),
    (Tensor[bool][:], [_tr30() > 15, _tt([True, True, False])], _BAD_BOOL),
    (
        Tensor[int][:, 3],
        [_tr30().reshape(10, 3), _tt([[1, 2, 3]])],
        [*non_tensor_rows, _tr30().reshape(3, 10), _tf([[1, 2, 3]]), _t30()],
    ),
    (Tensor[torch.float32][:], float_vectors, invalid_float_vectors),
    (Tensor[float][:], float_vectors, invalid_float_vectors),
]


@pytest.mark.parametrize("spec, valid, invalid", _VAL_CASES)
def test_array_validation(spec, valid, invalid):
    for value in valid:
        assert spec.validate(value) and isinstance(value, spec)
    for value in invalid:
        assert not isinstance(value, spec)
        with pytest.raises((TypeError, ValueError)):
            spec.validate(value)


def _conv(ctor, *pairs):
    return [(src, ctor(dst)) for src, dst in pairs]


packed_dtype = np.dtype([("coord", float, 3), ("val", int)])
float_fields = np.dtype([("coord", float, 3), ("val", float)])
invalid_triples = [
    _a(list("abc")),
    _a(["a", "b", "c"], dtype=object),
    ["one", "two", "three"],
    _r30().reshape(10, 3),
    _r3().reshape(1, 3),
    [[1, 2, 3]],
]
_rec = [((1, 1, 1), 10), ((2, 2, 2), 20)]


def _c3():
    return (([1, 2, 3], [1, 2, 3]), ([True, True, False], [1, 1, 0]))


def _s1():
    return (
        (np.pi, [np.pi]),
        (1663, [1663.0]),
        ([1663], [1663.0]),
        (np.arange(10)[5], [5.0]),
        (np.arange(10)[6:7], [6.0]),
    )


_PACKED_CONV = [
    (_rec, _a(_rec, dtype=packed_dtype)),
    (np.zeros(3, dtype=packed_dtype), np.zeros(3, packed_dtype)),
    # Default unsafe cast converts fields by position and broadcasts scalars.
    (
        _a([((1, 2, 3), 4.5)], dtype=float_fields),
        _a([((1, 2, 3), 4)], dtype=packed_dtype),
    ),
    (np.arange(4), _a([((i, i, i), i) for i in range(4)], dtype=packed_dtype)),
]
_PACKED_BAD = [
    np.zeros(3, dtype=[("coord", float, 3)]),
    np.zeros((1, 10), dtype=packed_dtype),
    _a(["one"]),
]
_CONV_CASES = [
    (NDArray[packed_dtype][:], _PACKED_CONV, _PACKED_BAD),
    (
        NDArray[int][3],
        _conv(
            _a,
            *_c3(),
            ([1.1, 2.2, 3.3], [1, 2, 3]),
            (np.linspace(1.1, 1.5, 3), [1, 1, 1]),
        ),
        invalid_triples,
    ),
    (
        NDArray[float][1],
        _conv(_a, *_s1()),
        [_a(["one"]), _r3(), np.arange(3, dtype=float)],
    ),
    (
        Tensor[float][3],
        _conv(_tf, *_c3(), (_tr3() < 2, [1, 1, 0]), ([np.pi] * 3, [np.pi] * 3)),
        invalid_triples,
    ),
    (
        Tensor[float][1],
        _conv(
            _tf,
            *_s1()[:4],
            (torch.arange(10)[5], [5]),
            _s1()[4],
            (torch.arange(10)[6:7], [6]),
        ),
        [_a(["one"]), _tr3()],
    ),
    (Tensor[int][1], _conv(_tt, (np.pi, [3]), ([1], [1])), [_a(["one"]), _tr3()]),
    (
        Tensor[bool][:],
        _conv(
            _tt,
            ([True, True, True], [True, True, True]),
            (_r3() < 2, [True, True, False]),
            (_tr3(), [False, True, True]),
        ),
        [_a(["one"])],
    ),
]


@pytest.mark.parametrize("spec, conversions, invalid", _CONV_CASES)
def test_array_conversion(spec, conversions, invalid):
    for value, expected in conversions:
        actual = spec.convert(value)
        np.testing.assert_array_equal(actual, expected)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
    for value in invalid:
        with pytest.raises((TypeError, ValueError)):
            spec.convert(value)


@pytest.mark.parametrize("invalid_dtype", [packed_dtype, complex, "c8"])
def test_invalid_dtype(invalid_dtype):
    with pytest.raises(ValueError):
        Tensor[invalid_dtype]
