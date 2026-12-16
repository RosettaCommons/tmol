"""Zero-compile JAX interaction graph construction, group collapse, and streaming."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.pack.correlation import (
    collapse_rotamer_layout,
    interaction_graph_inputs,
)
from tmol_core.pack.streaming import (
    PACK_FUSED_ROTAMER_SCORE_WINDOW,
    PACK_ROTAMER_BLOCK_PAIR_WINDOW,
    block_pair_count,
    build_streaming_interaction_graph,
    rotamer_pair_bound,
    complete_table_fits_window,
)
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._dlpack import dlpack_build_ig, dlpack_stream_ig
from tmol_jax._ffi import validate_positive_int32
from .scoring import nonbonded_candidate_groups, precompute_rotamer_spheres

_LAYOUT_KEYS = (
    "block_pose_counts",
    "rotamer_pose_counts",
    "rotamer_pose_offsets",
    "block_rotamer_counts",
    "block_rotamer_offsets",
    "block_for_rotamer",
)
_RETAINED_KEYS = (*_LAYOUT_KEYS, "fixed", "inverse_rotamers")
_NEIGHBOR_KEYS = (
    "neighbor_row_offsets",
    "neighbor_blocks",
    "neighbor_chunk_offset_offsets",
    "chunk_offsets",
)
_GRAPH_KEYS = ("background", "energy1b", *_NEIGHBOR_KEYS, "energy2b")


def _annealing_arguments(graph):
    """Order the graph arrays for the native annealer."""
    return (
        *(graph["retained"][key] for key in _LAYOUT_KEYS),
        *(graph[key] for key in _NEIGHBOR_KEYS),
        graph["energy1b"],
        graph["energy2b"],
    )


@jit_without_autotuning
def _compatible_group(indices, group, conformer):
    a, b = indices[1:]
    return (group[a] < 0) | (group[a] != group[b]) | (conformer[a] == conformer[b])


@partial(jit_without_autotuning, static_argnames=("size",))
def _remap_group(values, indices, keep, mapping, blocks, *, size):
    if size != keep.size or size > np.iinfo(np.int32).max:
        sel = jnp.nonzero(keep, size=size)[0]
        values, indices = values[sel], indices[:, sel]
    a, b = mapping[indices[1:]]
    swap = blocks[a] > blocks[b]
    return values, jnp.stack((indices[0], jnp.where(swap, b, a), jnp.where(swap, a, b)))


@jit_without_autotuning
def _valid_entries(values, indices, pose_for_rotamer, block_for_rotamer, pose_counts):
    valid = (
        jnp.all(jnp.isfinite(values))
        & jnp.all(indices >= 0)
        & jnp.all(indices[0] < pose_counts.shape[0])
        & jnp.all(indices[1:] < pose_for_rotamer.size)
    )
    same_pose = jnp.all(pose_for_rotamer[indices[1:]] == indices[0])
    compatible = jnp.all(
        (indices[1] == indices[2])
        | (block_for_rotamer[indices[1]] != block_for_rotamer[indices[2]])
    )
    return jnp.stack((valid, same_pose, compatible))


def _collapse_for_graph(rotamers, values, indices):
    res = collapse_rotamer_layout(rotamers, rotamers.correlated_groups)
    if res is None:
        return interaction_graph_inputs(rotamers), values, indices, None
    collapse, group, conformer = res
    arrays = jax.device_put(
        tuple(
            np.asarray(a, np.int32)
            for a in (
                group,
                conformer,
                collapse.rot_map,
                collapse.compact_block_ind_for_rot,
            )
        ),
        rotamers.device,
    )
    keep = _compatible_group(indices, *arrays[:2])
    values, indices = _remap_group(
        values, indices, keep, *arrays[2:], size=int(np.asarray(jnp.sum(keep)))
    )
    compact = jax.device_put(
        tuple(
            np.asarray(x, np.int32)
            for x in interaction_graph_inputs(rotamers, collapse)
        ),
        rotamers.device,
    )
    return compact, values, indices, collapse


def build_interaction_graph(
    rotamers, values=None, indices=None, *, scorer=None, chunk_size=16, bump_check=False
):
    if scorer is not None:
        if values is not None or indices is not None:
            raise ValueError("supply either sparse entries or a scorer")
        values, indices = scorer(rotamers.coords)
    elif values is None or indices is None:
        raise ValueError("supply both values and indices, or a scorer")
    if any(isinstance(a, jax.core.Tracer) for a in (values, indices)):
        raise TypeError("dynamic interaction graphs must be built outside jit/vmap/AD")
    chunk_size = validate_positive_int32(
        chunk_size, "chunk_size must be a positive int32"
    )
    if values.ndim != 1 or values.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("interaction graph values must be a float32/64 vector")
    if indices.shape != (3, values.size) or indices.dtype != jnp.int32:
        raise TypeError("interaction graph indices must be int32 [3, entries]")
    if values.device != rotamers.device or indices.device != rotamers.device:
        raise ValueError("interaction graph inputs must share the conformer device")
    collapse, grouped = None, bool(rotamers.correlated_groups)
    if grouped:
        if values.size:
            valid, same_pose, compatible = np.asarray(
                _valid_entries(
                    values,
                    indices,
                    rotamers.pose_for_rot,
                    rotamers.block_ind_for_rot,
                    rotamers.n_rots_for_block,
                )
            )
            if not bool(valid):
                raise ValueError("invalid energy or sparse conformer index")
            if not same_pose:
                raise ValueError("sparse entries cannot join different poses")
            if not compatible:
                raise ValueError(
                    "sparse entries cannot join distinct alternatives of one block"
                )
        layout, values, indices, collapse = _collapse_for_graph(
            rotamers, values, indices
        )
    else:
        layout = interaction_graph_inputs(rotamers)
    out = dlpack_build_ig(
        (*layout, indices, values),
        bump_check=bump_check,
        chunk_size=chunk_size,
    )
    graph = _graph_from_arrays(out, chunk_size)
    if grouped:
        graph["retained"]["group_collapse"] = collapse
    return graph


def _graph_from_arrays(arrays, chunk_size):
    split = len(_RETAINED_KEYS)
    return dict(
        retained=dict(zip(_RETAINED_KEYS, arrays[:split])),
        chunk_size=chunk_size,
        **dict(zip(_GRAPH_KEYS, arrays[split:])),
    )


def _uses_wide_accumulator(values):
    return values.dtype == jnp.float32 and values.device.platform == "gpu"


class _GraphExecution:
    def __init__(self):
        self._wide = self._wide_shapes = None
        self._n_kept = 0

    def _build_interaction_graph(self, _bump, _chunk_size, layout, _indices, empty):
        # The streaming driver starts with empty entries and no pruning.
        _, pose_offsets, counts, offsets, poses, blocks = layout
        retained = dlpack_stream_ig(
            0,
            (counts, offsets, pose_offsets, poses, blocks),
            n_outputs=len(_RETAINED_KEYS),
        )
        self._n_kept = retained[-1].shape[0]

        # Wide accumulation produces all energies together at finalization.
        def initial_energy(size):
            return (
                empty
                if _uses_wide_accumulator(empty)
                else jnp.zeros((size,), empty.dtype)
            )

        # Only Torch needs the leading host maximum. Leave it unset to avoid
        # synchronizing the device and copying counts back to the host.
        return (
            None,
            *retained,
            initial_energy(counts.shape[0]),
            initial_energy(self._n_kept),
            *([None] * len(_NEIGHBOR_KEYS)),
            empty,
        )

    def _initialize_interaction_graph_topology(self, original, counts, _empty):
        return dlpack_stream_ig(1, (original, counts), n_outputs=2)

    def _note_interaction_graph_topology(self, blocks, mapping, adj, indices, _values):
        dlpack_stream_ig(2, (blocks, mapping, adj, indices), n_outputs=0)
        return (adj,)

    def _finalize_interaction_graph_topology(self, width, counts, adj, _empty):
        return dlpack_stream_ig(3, (counts, adj), n_outputs=5, iattrs=(int(width),))

    def _note_interaction_graph_chunk_topology(self, width, _orig, *rest):
        # rest: offsets..adjacency (8), indices, values
        dlpack_stream_ig(4, rest[:9], n_outputs=0, iattrs=(int(width),))
        return (rest[7],)

    def _finalize_interaction_graph_chunk_topology(self, width, *rest):
        # rest: counts, rows, neighbors, pair_offsets, word_offsets, adjacency, empty
        counts, empty = rest[0], rest[6]
        wide_f64 = _uses_wide_accumulator(empty)
        bits = 64 if empty.dtype == jnp.float64 else 32
        ch_off, energy_or_wide = dlpack_stream_ig(
            5,
            rest[:6],
            n_outputs=2,
            iattrs=(int(width), bits, self._n_kept, int(wide_f64)),
        )
        if wide_f64:
            p = int(counts.shape[0])
            self._wide = energy_or_wide
            self._wide_shapes = (
                p,
                self._n_kept,
                int(energy_or_wide.size) // 8 - p - self._n_kept,
            )
            return ch_off, empty
        return ch_off, energy_or_wide

    def _accumulate_interaction_graph_entries(self, width, _orig, *rest):
        # rest: offsets(0), blocks(1), mapping(2), fixed(3), counts(4), compact_offsets(5),
        #       rows(6), neighbors(7), pair_offsets(8), chunk_offsets(9),
        #       background(10), one_body(11), two_body(12), indices(13), values(14)
        args = (rest[13], rest[14], rest[1], rest[2], rest[0], *rest[3:10])
        if self._wide is not None:
            dlpack_stream_ig(
                6,
                (*args, self._wide),
                n_outputs=0,
                iattrs=(int(width), 1, *self._wide_shapes),
            )
        else:
            dlpack_stream_ig(
                6, (*args, *rest[10:13]), n_outputs=0, iattrs=(int(width), 0, 0, 0, 0)
            )
        return rest[10:13]

    def _finalize_wide(self, result):
        if self._wide is None:
            return result
        bg, e1b, e2b = dlpack_stream_ig(
            7, (self._wide,), n_outputs=3, iattrs=self._wide_shapes
        )
        self._wide = None
        return (*result[:9], bg, e1b, *result[11:15], e2b)


def streaming_interaction_graph(
    scorer,
    coords,
    *,
    chunk_size,
    block_pair_window=PACK_ROTAMER_BLOCK_PAIR_WINDOW,
    score_window=PACK_FUSED_ROTAMER_SCORE_WINDOW,
):
    scorer._validate_coordinates(coords)
    if not scorer.sum_terms:
        raise ValueError("packing graphs require summed scalar entries")
    rotamers = scorer.rotamers
    if rotamers.correlated_groups:
        raise ValueError("correlated packing requires the complete score table")
    execution = _GraphExecution()
    spheres_cache = (
        precompute_rotamer_spheres(rotamers, scorer.packed_block_types, coords=coords)
        if any(e[5] for e in scorer.entries)
        else None
    )

    def entries(*, topology_only):
        for values, indices in scorer.iter_packing_entries(
            coords,
            block_pair_window=block_pair_window,
            score_window=score_window,
            topology_only=topology_only,
            spheres_cache=spheres_cache,
            deduplicate_topology=True,
        ):
            yield None, indices, values

    graph_inputs = interaction_graph_inputs(rotamers)
    with jax.default_device(coords.device):
        result = execution._finalize_wide(
            build_streaming_interaction_graph(
                entries,
                graph_inputs,
                chunk_size,
                jnp.empty((3, 0), jnp.int32),
                jnp.empty((0,), coords.dtype),
                execution,
            )
        )
    graph = _graph_from_arrays(result[1:], chunk_size)
    graph.update(bump_check=False, correlated_groups=())
    return graph


def _nonspatial_entry_count(entry, n_rots):
    state = entry[4]
    if isinstance(state, tuple) and len(state) == 2 and hasattr(state[1], "shape"):
        return int(state[1].shape[-1])
    return n_rots


def complete_table_bound(
    scorer,
    coords,
    *,
    block_pair_window=PACK_ROTAMER_BLOCK_PAIR_WINDOW,
    score_window=PACK_FUSED_ROTAMER_SCORE_WINDOW,
    _cache_candidates=False,
):
    counts = np.asarray(scorer.rotamers.n_rots_for_pose, dtype=np.int64)
    n_rots = int(counts.sum())
    pair_bound = rotamer_pair_bound(counts)
    poses, blocks = scorer.rotamers.n_rots_for_block.shape
    block_pairs = block_pair_count(poses, blocks)
    if block_pairs > block_pair_window:
        return None
    reaches, itemsize = scorer._reaches, coords.dtype.itemsize
    actual_candidates = None
    pair_count = pair_bound * len(reaches)
    if not complete_table_fits_window(
        block_pairs,
        pair_count,
        pair_count * 12,
        itemsize,
        block_pair_window=block_pair_window,
        score_window=score_window,
    ):
        if not reaches:
            return None
        with jax.default_device(scorer.rotamers.device):
            actual_candidates = tuple(
                nonbonded_candidate_groups(
                    scorer.rotamers,
                    scorer.packed_block_types,
                    reaches=reaches,
                    coords=coords,
                )
            )
        pair_count = sum(c.shape[1] for c in actual_candidates)
        if not complete_table_fits_window(
            block_pairs,
            pair_count,
            pair_count * 12,
            itemsize,
            block_pair_window=block_pair_window,
            score_window=score_window,
        ):
            return None
    per_reach = (
        [c.shape[1] for c in actual_candidates]
        if actual_candidates is not None
        else [pair_bound] * len(reaches)
    )
    score_count = temporary = 0
    for entry, slot in zip(scorer.entries, scorer._candidate_slots):
        n = (
            per_reach[slot]
            if slot is not None
            else _nonspatial_entry_count(entry, n_rots)
        )
        score_count += n
        temporary += n * (len(entry[1]) * itemsize + 2 * itemsize + 12)
    temporary += 8 * itemsize * (n_rots + poses * blocks)
    temporary += len(reaches) * 64 * (block_pairs + 1) + 12 * pair_count
    if (
        _cache_candidates
        and actual_candidates is not None
        and complete_table_fits_window(
            block_pairs,
            score_count,
            temporary,
            itemsize,
            block_pair_window=block_pair_window,
            score_window=score_window,
        )
    ):
        scorer._cached_candidates = (coords, actual_candidates)
    return block_pairs, score_count, temporary


def use_complete_table(scorer, coords, **windows):
    bound = complete_table_bound(scorer, coords, _cache_candidates=True, **windows)
    return bound is not None and complete_table_fits_window(
        *bound, coords.dtype.itemsize, **windows
    )
