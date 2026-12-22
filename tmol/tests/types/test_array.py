"""Validation preserves the input type. Conversion may cast the dtype."""

import numpy as np
import pytest
import torch

from tmol.types._array import NDArray
from tmol.types._torch import Tensor

integer_rows = [
    np.arange(30).reshape(10, 3),
    np.arange(3).reshape(1, 3),
    np.array([[1, 2, 3]]),
    np.array([[1.0, 2.0, 3.0]]).astype(int),
]
other_rows = [
    np.arange(30).reshape(3, 10),
    np.arange(3),
    np.arange(30).reshape(10, 3).astype(float),
    np.array([[1.0, 2.0, 3.0]]),
    [1, 2, 3],
    [[1, 2, 3]],
    np.array([["one", "two", "three"]]),
]
non_tensor_rows = integer_rows + other_rows
float_vectors = [torch.zeros(30), torch.Tensor([1, 2, 3])]
invalid_float_vectors = [
    torch.zeros(30).reshape(3, 10),
    torch.zeros(30, dtype=torch.int32),
    torch.zeros(30, dtype=torch.float64),
    np.array([1.0, 2.0, 3.0], dtype="f"),
    np.arange(30, dtype="f"),
    np.arange(30),
    np.arange(30, dtype=float),
    np.array([1.0, 2.0, 3.0]),
    np.arange(30, dtype="f").reshape(10, 3),
    *other_rows,
]


@pytest.mark.parametrize(
    "spec, valid, invalid",
    [
        (NDArray[int][:, 3], integer_rows, other_rows),
        (
            NDArray[object][:],
            [
                np.array(["one", "two", "three"], dtype=object),
                np.array([1, 2, 3], dtype=object),
            ],
            [np.array(["one", "two", "three"]), np.arange(30), *non_tensor_rows],
        ),
        (
            Tensor[bool][:],
            [torch.arange(30) > 15, torch.tensor([True, True, False])],
            [
                *non_tensor_rows,
                np.array([[0, 1, 1]], dtype="u1"),
                torch.zeros(30, dtype=torch.int64).reshape(3, 10),
                torch.Tensor([True, True, False]),
                torch.tensor([1, 1, 0], dtype=torch.uint8),
                torch.Tensor([[1, 2, 3]]),
                torch.zeros(30),
            ],
        ),
        (
            Tensor[int][:, 3],
            [torch.arange(30).reshape(10, 3), torch.tensor([[1, 2, 3]])],
            [
                *non_tensor_rows,
                torch.arange(30).reshape(3, 10),
                torch.Tensor([[1, 2, 3]]),
                torch.zeros(30),
            ],
        ),
        (Tensor[torch.float32][:], float_vectors, invalid_float_vectors),
        (Tensor[float][:], float_vectors, invalid_float_vectors),
    ],
)
def test_array_validation(spec, valid, invalid):
    for value in valid:
        assert spec.validate(value)
        assert isinstance(value, spec)

    for value in invalid:
        assert not isinstance(value, spec)
        with pytest.raises((TypeError, ValueError)):
            spec.validate(value)


packed_dtype = np.dtype([("coord", float, 3), ("val", int)])
float_fields = np.dtype([("coord", float, 3), ("val", float)])
invalid_triples = [
    np.array(list("abc")),
    np.array(["a", "b", "c"], dtype=object),
    ["one", "two", "three"],
    np.arange(30).reshape(10, 3),
    np.arange(3).reshape(1, 3),
    [[1, 2, 3]],
]


@pytest.mark.parametrize(
    "spec, conversions, invalid",
    [
        (
            NDArray[packed_dtype][:],
            [
                (
                    [((1, 1, 1), 10), ((2, 2, 2), 20)],
                    np.array([((1, 1, 1), 10), ((2, 2, 2), 20)], dtype=packed_dtype),
                ),
                (np.zeros(3, dtype=packed_dtype), np.zeros(3, packed_dtype)),
                # The default unsafe cast converts fields by position and
                # broadcasts unstructured values to each field of a record.
                (
                    np.array([((1, 2, 3), 4.5)], dtype=float_fields),
                    np.array([((1, 2, 3), 4)], dtype=packed_dtype),
                ),
                (
                    np.arange(4),
                    np.array([((i, i, i), i) for i in range(4)], dtype=packed_dtype),
                ),
            ],
            [
                np.zeros(3, dtype=[("coord", float, 3)]),
                np.zeros((1, 10), dtype=packed_dtype),
                np.array(["one"]),
            ],
        ),
        (
            NDArray[int][3],
            [
                ([1, 2, 3], np.array([1, 2, 3])),
                ([True, True, False], np.array([1, 1, 0])),
                ([1.1, 2.2, 3.3], np.array([1, 2, 3])),
                (np.linspace(1.1, 1.5, 3), np.array([1, 1, 1])),
            ],
            invalid_triples,
        ),
        (
            NDArray[float][1],
            [
                (np.pi, np.array([np.pi])),
                (1663, np.array([1663.0])),
                ([1663], np.array([1663.0])),
                (np.arange(10)[5], np.array([5.0])),
                (np.arange(10)[6:7], np.array([6.0])),
            ],
            [np.array(["one"]), np.arange(3), np.arange(3, dtype=float)],
        ),
        (
            Tensor[float][3],
            [
                ([1, 2, 3], torch.Tensor([1, 2, 3])),
                ([True, True, False], torch.Tensor([1, 1, 0])),
                (torch.arange(3) < 2, torch.Tensor([1, 1, 0])),
                ([np.pi] * 3, torch.Tensor([np.pi] * 3)),
            ],
            invalid_triples,
        ),
        (
            Tensor[float][1],
            [
                (np.pi, torch.Tensor([np.pi])),
                (1663, torch.Tensor([1663])),
                ([1663], torch.Tensor([1663])),
                (np.arange(10)[5], torch.Tensor([5])),
                (torch.arange(10)[5], torch.Tensor([5])),
                (np.arange(10)[6:7], torch.Tensor([6])),
                (torch.arange(10)[6:7], torch.Tensor([6])),
            ],
            [np.array(["one"]), torch.arange(3)],
        ),
        (
            Tensor[int][1],
            [(np.pi, torch.tensor([3])), ([1], torch.tensor([1]))],
            [np.array(["one"]), torch.arange(3)],
        ),
        (
            Tensor[bool][:],
            [
                ([True, True, True], torch.tensor([True, True, True])),
                (np.arange(3) < 2, torch.tensor([True, True, False])),
                (torch.arange(3), torch.tensor([False, True, True])),
            ],
            [np.array(["one"])],
        ),
    ],
)
def test_array_conversion(spec, conversions, invalid):
    for value, expected in conversions:
        actual = spec.convert(value)
        np.testing.assert_array_equal(actual, expected)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype

    for value in invalid:
        with pytest.raises((TypeError, ValueError)):
            spec.convert(value)


@pytest.mark.parametrize("invalid_dtype", [packed_dtype, complex, "c8"])
def test_invalid_dtype(invalid_dtype):
    with pytest.raises(ValueError):
        Tensor[invalid_dtype]
