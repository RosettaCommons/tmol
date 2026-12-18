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
    tiled_indices = numpy.full(n_tiles * tile_size, -1, dtype=indices.dtype)
    counts = [0] * n_tiles
    # Visit each selected atom once and preserve input order within a tile.
    for pos, index in enumerate(indices.tolist()):
        tile, offset = divmod(index, tile_size)
        if not 0 <= tile < n_tiles:
            continue
        slot = counts[tile]
        if slot == tile_size:
            raise ValueError("Too many indices in one tile")
        tiled_indices[tile * tile_size + slot] = pos if return_args else offset
        counts[tile] += 1
    n_in_tile = numpy.asarray(counts, dtype=indices.dtype)
    if name is not None:
        return runtime.from_numpy(tiled_indices, device=device), runtime.from_numpy(
            n_in_tile, device=device
        )
    return tiled_indices, n_in_tile
