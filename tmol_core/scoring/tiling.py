"""NumPy preparation of stable, padded tile-local indices."""

import numpy

from tmol_core.runtime import backend_name_for_object, get_runtime


def tile_subset_indices(indices, tile_size, return_args=False, max_entry=None):
    """Group selected atoms by tile, preserving order and padding with -1.

    Each slot stores the tile-local offset or, with return_args, the position
    in the input array. An inclusive max_entry keeps trailing tiles even when
    no atoms are selected. Preparation runs on the host. For device inputs
    both arrays go back to the original device.
    """
    name = (
        None if isinstance(indices, numpy.ndarray) else backend_name_for_object(indices)
    )
    if name is not None:
        runtime = get_runtime(name)
        device = indices.device
        indices = runtime.to_numpy(indices)
    else:
        indices = numpy.asarray(indices)
    if max_entry is None:
        max_entry = int(indices.max()) if indices.size else -1
    n_tiles = max_entry // tile_size + 1
    tiled_indices = numpy.full_like(indices, -1, shape=(n_tiles * tile_size,))
    n_in_tile = numpy.full_like(indices, 0, shape=(n_tiles,))
    if return_args:
        ind_arange = numpy.arange(indices.shape[0], dtype=indices.dtype)
    for i in range(n_tiles):
        subset = (indices >= i * tile_size) & (indices < (i + 1) * tile_size)
        subset_size = numpy.sum(subset)
        target = slice(i * tile_size, i * tile_size + subset_size)
        tiled_indices[target] = (
            ind_arange[subset] if return_args else indices[subset] - i * tile_size
        )
        n_in_tile[i] = subset_size
    if name is not None:
        return runtime.from_numpy(tiled_indices, device=device), runtime.from_numpy(
            n_in_tile, device=device
        )
    return tiled_indices, n_in_tile
