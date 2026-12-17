"""Host metadata operations for both frontends."""

import numpy

from tmol_core.array import condense_indices, host_offsets, invert_mapping


def test_invert_mapping():
    a_2_b = numpy.array([5, 4, 7, 1, 2, 0], dtype=numpy.int32)
    b_2_a = invert_mapping(a_2_b, 8)

    assert b_2_a.dtype == numpy.int32

    b_2_a_gold = numpy.array([5, 3, 4, -1, 1, 0, -1, 2], dtype=numpy.int32)
    numpy.testing.assert_equal(b_2_a_gold, b_2_a)


def test_exclusive_cumsum1d():
    arr = numpy.ones((50,), dtype=numpy.int32)
    excumsum = host_offsets(arr)
    gold = numpy.arange(50, dtype=numpy.int32)
    numpy.testing.assert_equal(excumsum, gold)


def test_exclusive_cumsum2d():
    arr = numpy.ones((50,), dtype=numpy.int32).reshape((2, 25))
    excumsum = host_offsets(arr)
    gold = numpy.tile(numpy.arange(25, dtype=numpy.int32), (2, 1))
    numpy.testing.assert_equal(excumsum, gold)


def test_condense_numpy_inds():
    vals = numpy.array(
        [[0, 1, -1, 3, 4], [-1, 1, 2, -1, -1], [0, -1, 2, 3, -1]], dtype=int
    )
    selection = vals != -1
    condensed_inds = condense_indices(selection)

    expected = numpy.array([[0, 1, 3, 4], [1, 2, -1, -1], [0, 2, 3, -1]], dtype=int)
    numpy.testing.assert_equal(condensed_inds, expected)


def test_condense_numpy_inds_from_doc_string():
    input = numpy.array([[0, 1, 0, 1], [1, 1, 0, 1]], dtype=int) == 1
    expected_output = numpy.array([[1, 3, -1], [0, 1, 3]], dtype=int)
    actual_output = condense_indices(input)
    numpy.testing.assert_equal(actual_output, expected_output)
