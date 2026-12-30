import numpy
import pytest
import torch

import tmol.score.common._stack_condense as sc


def _int32(data, device=None):
    return torch.tensor(data, dtype=torch.int32, device=device)


def _int64(data, device=None):
    return torch.tensor(data, dtype=torch.int64, device=device)


def _assert_close_tensor(actual, expected, dtype, device=None):
    torch.testing.assert_close(
        actual, torch.tensor(expected, dtype=dtype, device=device)
    )


def _doc_keep():
    return _int32([[1, 0, 1, 1, 0], [1, 1, 0, 1, 1]]) == 1


def _doc_vals_3d():
    vals = _int32([[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]])
    return torch.stack((vals, vals), dim=-1)


def test_condense_torch_inds(torch_device):
    selection = torch.tensor(
        [
            [True, True, False, True, True],
            [False, True, True, False, False],
            [True, False, True, True, False],
        ],
        device=torch_device,
    )
    out = sc._condense_torch_inds(selection, device=torch_device)
    _assert_close_tensor(
        out, [[0, 1, 3, 4], [1, 2, -1, -1], [0, 2, 3, -1]], torch.int64, torch_device
    )
    assert out.device == torch_device


def test_condense_torch_inds_from_doc_string():
    selection = _int32([[0, 1, 0, 1], [1, 1, 0, 1]]) == 1
    out = sc._condense_torch_inds(selection, torch.device("cpu"))
    _assert_close_tensor(out, [[1, 3, -1], [0, 1, 3]], torch.int64)
    assert out.device == torch.device("cpu")


def test_take_values_w_sentineled_index(torch_device):
    values = 2 * torch.arange(10, dtype=torch.int32, device=torch_device)
    index = _int64([[5, 4, 3, 2, -1], [9, 8, -1, 7, 6]], torch_device)
    out = sc._take_values_w_sentineled_index(values, index)
    _assert_close_tensor(
        out, [[10, 8, 6, 4, -1], [18, 16, -1, 14, 12]], torch.int32, torch_device
    )
    assert out.dtype == torch.int32 and out.device == torch_device


def test_take_values_w_sentineled_index_from_doc_string():
    values = _int32([10, 11, 12, 13, 14, 15])
    index = _int64([[2, 1, 2, 5, -1], [1, 4, 1, 5, 2]])
    out = sc._take_values_w_sentineled_index(values, index)
    _assert_close_tensor(out, [[12, 11, 12, 15, -1], [11, 14, 11, 15, 12]], torch.int32)
    assert out.dtype == torch.int32 and out.device == torch.device("cpu")


def test_take_values_w_sentineled_index_and_dest(torch_device):
    values = 2 * torch.arange(10, dtype=torch.int32, device=torch_device)
    index = _int64(
        [[1, 0, 3, 4, -1], [3, 4, 2, -1, -1], [8, -1, -1, -1, 5]], torch_device
    )
    dest = _int32([[1, 1, 1, 1], [1, 1, 1, -1], [1, 1, -1, -1]], torch_device)
    out = sc._take_values_w_sentineled_index_and_dest(values, index, dest)
    _assert_close_tensor(
        out, [[2, 0, 6, 8], [6, 8, 4, -1], [16, 10, -1, -1]], torch.int32, torch_device
    )


def test_take_values_w_sentineled_index_and_dest_from_doc_string():
    values = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.float)
    index = _int64([[2, -1, 2, 5, -1], [1, 4, -1, 5, 2]])
    dest = _int32([[1, 1, 1, -1], [1, 1, 1, 1]])
    out = sc._take_values_w_sentineled_index_and_dest(values, index, dest)
    _assert_close_tensor(out, [[12, 12, 15, -1], [11, 14, 15, 12]], torch.float)


def test_take_values_w_sentineled_dest_from_doc_string():
    vals_2d = _int32([[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]])
    dest = _int32([[1, 1, 1, -1], [1, 1, 1, 1]])
    _assert_close_tensor(
        sc._take_values_w_sentineled_dest(vals_2d, _doc_keep(), dest),
        [[10, 12, 13, -1], [20, 21, 23, 24]],
        torch.int32,
    )


def test_condense_subset_from_doc_string():
    expected = _int32([[10, 12, 13, -1], [20, 21, 23, 24]])
    torch.testing.assert_close(
        sc._condense_subset(_doc_vals_3d(), _doc_keep()),
        torch.stack((expected, expected), dim=-1),
    )


def test_take_condensed_3d_subset_from_doc_string():
    expected = _int32([[10, 12, 13, -1], [24, 23, 22, 24]])
    torch.testing.assert_close(
        sc._take_condensed_3d_subset(
            _doc_vals_3d(),
            _int64([[0, -1, 2, 3], [4, 3, 2, 4]]),
            _int64([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2], [1, 3]]),
        ),
        torch.stack((expected, expected), dim=-1),
    )


def test_condense_subset(torch_device):
    vals_dev = 2 * torch.arange(30, dtype=torch.int32, device=torch_device).view(
        2, 5, 3
    )
    keep_dev = _int32([[1, 1, 0, 1, 1], [0, 1, 1, 0, 1]], torch_device) != 0
    _assert_close_tensor(
        sc._condense_subset(vals_dev, keep_dev),
        [
            [[0, 2, 4], [6, 8, 10], [18, 20, 22], [24, 26, 28]],
            [[36, 38, 40], [42, 44, 46], [54, 56, 58], [-1, -1, -1]],
        ],
        torch.int32,
        torch_device,
    )


def test_condense_subset_gradients_and_fill(torch_device):
    grad_vals = torch.randn(2, 3, 2, device=torch_device, requires_grad=True)
    keep_grad = torch.tensor(
        [[False, True, False], [True, False, True]], device=torch_device
    )
    result = sc._condense_subset(grad_vals, keep_grad, default_fill=13)
    torch.testing.assert_close(result[0, 1], grad_vals.new_full((2,), 13))
    (grad,) = torch.autograd.grad(result.sum(), grad_vals)
    torch.testing.assert_close(
        grad, keep_grad[..., None].expand_as(grad_vals).to(grad_vals)
    )


@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (3, 5)])
def test_empty_selection(shape, torch_device):
    selection = torch.zeros(shape, dtype=torch.bool, device=torch_device)
    expected = numpy.empty((shape[0], 0), dtype=numpy.int64)
    numpy.testing.assert_equal(
        sc._condense_numpy_inds(selection.cpu().numpy()), expected
    )
    actual = sc._condense_torch_inds(selection, device=torch_device)
    torch.testing.assert_close(actual, torch.as_tensor(expected, device=torch_device))
