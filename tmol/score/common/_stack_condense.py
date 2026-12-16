"""Left-align selected entries in each row and pad unused slots with -1.

For example, the mask [[0, 1, 0, 1], [1, 1, 0, 1]] selects column indices
[[1, 3, -1], [0, 1, 3]]. A destination mask can place those entries elsewhere.
"""

from typing import Optional, Union

import numpy
import torch

from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol_core.scoring.tiling import tile_subset_indices

_Indices = Union[
    Tensor[torch.int32][:],
    Tensor[torch.int64][:],
    NDArray[numpy.int32][:],
    NDArray[numpy.int64][:],
]


def _condense_numpy_inds(selection: NDArray[bool][:, :]):
    """Return selected column indices in row order."""
    counts = selection.sum(axis=1, keepdims=True)
    width = counts.max(initial=0)
    indices = numpy.full((selection.shape[0], width), -1, dtype=int)
    indices[numpy.arange(width) < counts] = numpy.nonzero(selection)[1]
    return indices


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
    """Write the selected values into true slots in row-major order."""
    result = values.new_full((*mask.shape, *values.shape[1:]), default_fill)
    result[mask] = values
    return result


@_validate_args
def _take_values_w_sentineled_index(
    value_tensor, sentineled_index_tensor: Tensor[torch.int64][:, :], default_fill=-1
):
    """Gather a vector at each non-sentinel index, keeping the index shape."""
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
    """Gather non-sentinel indices into the destination's non-sentinel slots."""
    assert value_tensor.ndim == 1 and sentineled_dest_tensor.ndim == 2
    indices = sentineled_index_tensor[sentineled_index_tensor != -1]
    return _fill_selected(
        value_tensor[indices], sentineled_dest_tensor != -1, default_fill
    )


def _take_values_w_sentineled_dest(
    value_tensor, values_to_take, sentineled_dest_tensor, default_fill=-1
):
    """Place the masked subset into the destination's non-sentinel slots."""
    assert value_tensor.shape == values_to_take.shape
    return _fill_selected(
        value_tensor[values_to_take], sentineled_dest_tensor != -1, default_fill
    )


def _condense_subset(values, values_to_keep, default_fill=-1):
    """Left-align the selected vectors of a [stack, entry, channel] tensor."""
    assert values.ndim == 3 and values.shape[:2] == values_to_keep.shape
    return _fill_selected(
        values[values_to_keep],
        _condensed_mask(values_to_keep, values.device),
        default_fill,
    )


@_validate_args
def _take_condensed_3d_subset(
    values,
    condensed_inds_to_keep: Tensor[torch.int64][:, :],
    condensed_dst_inds: Tensor[torch.int64][:, 2],
    default_fill=-1,
):
    """Gather vectors with reusable source indices and (row, column) destinations."""
    assert values.ndim == 3
    keep = condensed_inds_to_keep
    rows, cols = condensed_dst_inds.unbind(1)
    result = values.new_full((*keep.shape, values.shape[2]), default_fill)
    result[rows, cols] = values[rows, keep[keep != -1]]
    return result


@_validate_args
def _tile_subset_indices(
    indices: _Indices, tile_size: int, max_entry: Optional[int] = None
):
    """Return tile-local offsets and counts, with -1 padding in each tile."""
    return _value_or_arg_tile_subset_indices(indices, tile_size, False, max_entry)


@_validate_args
def _arg_tile_subset_indices(
    indices: _Indices, tile_size: int, max_entry: Optional[int] = None
):
    """Return original array positions instead of tile-local offsets."""
    return _value_or_arg_tile_subset_indices(indices, tile_size, True, max_entry)


def _value_or_arg_tile_subset_indices(
    indices: _Indices,
    tile_size: int,
    return_args: bool,
    max_entry: Optional[int] = None,
):
    if isinstance(indices, numpy.ndarray):
        return tile_subset_indices(indices, tile_size, return_args, max_entry)
    arrays = tile_subset_indices(
        indices.detach().cpu().numpy(), tile_size, return_args, max_entry
    )
    return tuple(torch.as_tensor(a, device=indices.device) for a in arrays)
