"""Left-align selected entries in each row and pad unused slots with -1."""

import torch

from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol_core.array import condense_indices as _condense_numpy_inds  # noqa: F401


def _condensed_mask(selection, device):
    counts = selection.sum(dim=1, keepdim=True)
    width = int(counts.max()) if counts.numel() else 0
    return torch.arange(width, device=device) < counts


def _condense_torch_inds(selection: Tensor[bool][:, :], device: torch.device):
    """Return selected column indices in row order."""
    mask = _condensed_mask(selection, device)
    indices = torch.full(mask.shape, -1, dtype=torch.int64, device=device)
    indices[mask] = torch.nonzero(selection, as_tuple=True)[1]
    return indices


def _fill_selected(values, mask, default_fill):
    """Write selected values into true slots in row-major order."""
    result = values.new_full((*mask.shape, *values.shape[1:]), default_fill)
    result[mask] = values
    return result


@_validate_args
def _take_values_w_sentineled_index(
    value_tensor, sentineled_index_tensor: Tensor[torch.int64][:, :], default_fill=-1
):
    assert value_tensor.ndim == 1
    valid = sentineled_index_tensor != -1
    return _fill_selected(
        value_tensor[sentineled_index_tensor[valid]], valid, default_fill
    )


@_validate_args
def _take_values_w_sentineled_index_and_dest(
    value_tensor,
    sentineled_index_tensor: Tensor[torch.int64][:, :],
    sentineled_dest_tensor,
    default_fill=-1,
):
    assert value_tensor.ndim == 1 and sentineled_dest_tensor.ndim == 2
    idx = sentineled_index_tensor[sentineled_index_tensor != -1]
    return _fill_selected(value_tensor[idx], sentineled_dest_tensor != -1, default_fill)


def _take_values_w_sentineled_dest(
    value_tensor, values_to_take, sentineled_dest_tensor, default_fill=-1
):
    assert value_tensor.shape == values_to_take.shape
    return _fill_selected(
        value_tensor[values_to_take], sentineled_dest_tensor != -1, default_fill
    )


def _condense_subset(values, values_to_keep, default_fill=-1):
    assert values.ndim == 3 and values.shape[:2] == values_to_keep.shape
    mask = _condensed_mask(values_to_keep, values.device)
    return _fill_selected(values[values_to_keep], mask, default_fill)


@_validate_args
def _take_condensed_3d_subset(
    values,
    condensed_inds_to_keep: Tensor[torch.int64][:, :],
    condensed_dst_inds: Tensor[torch.int64][:, 2],
    default_fill=-1,
):
    assert values.ndim == 3
    keep = condensed_inds_to_keep
    rows, cols = condensed_dst_inds.unbind(1)
    result = values.new_full((*keep.shape, values.shape[2]), default_fill)
    result[rows, cols] = values[rows, keep[keep != -1]]
    return result
