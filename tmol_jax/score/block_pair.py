"""Block-pair execution through the existing shared native conformer kernels."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import exclusive_cumsum
from tmol_core.pack.conformer_merge import ConformerOrigins, conformer_origin_prefixes
from tmol_core.pack.rotamer_set import ConformerContext, RotamerSet
from tmol_core.pack.streaming import rotamer_pair_bound
from tmol_core.scoring.score_function import normalized_movable_blocks
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax.pack.scoring import RotamerScorer
from tmol_jax.score._execution import zero_scores


@partial(jit_without_autotuning, static_argnames=("weights", "interaction_only"))
def _physical_pair_values(values, indices, blocks, *, weights, interaction_only):
    p, i, j = indices
    i, j = blocks[i], blocks[j]
    if interaction_only:
        values = jnp.where((i != j)[None], values, 0)
    if weights is not None:
        values *= jnp.asarray(weights, values.dtype)[:, None]
    return values, (p, i, j)


@partial(jit_without_autotuning, static_argnames=("block_shape", "sum_terms"))
def _pair_matrix(values, indices, block_shape, sum_terms):
    p, i, j = indices
    shape = (values.shape[0], *block_shape, block_shape[1])
    if not values.size:
        return zero_scores(values, shape[1:] if sum_terms else shape)
    matrix = jnp.zeros(shape, values.dtype).at[:, p, i, j].add(values)
    return matrix.sum(0) if sum_terms else matrix


@partial(jit_without_autotuning, static_argnames=("block_shape", "sum_terms"))
def _selected_pair_scores(values, indices, selected, *, block_shape, sum_terms):
    scores = _pair_matrix(values, indices, block_shape, sum_terms)
    i, j = selected.T
    return scores.at[..., i, j].get(mode="fill").sum(axis=-1)


def _current_indices(pose, types):
    # A fixed pose has exactly one conformer per real block.
    real = types >= 0
    p, b = np.nonzero(real)
    origins = ConformerOrigins(
        *conformer_origin_prefixes(real.ravel(), types.shape), p, b
    )
    if rotamer_pair_bound(origins.n_rots_for_pose) > np.iinfo(np.int32).max:
        raise OverflowError("dense block-pair count exceeds native int32 capacity")
    host = origins.host_indices(
        block_type_ind_for_rot=types[p, b],
        coord_offset_for_rot=np.asarray(pose.block_coord_offset)[p, b]
        + p * pose.coords.shape[1],
        pose_ind_for_atom=np.repeat(np.arange(types.shape[0]), pose.coords.shape[1]),
    )
    return dict(
        **jax.device_put(host, pose.device),
        max_n_rots_per_pose=int(origins.n_rots_for_pose.max(initial=0)),
    )


def _current_conformers(pose, types):
    return RotamerSet(
        **pose._cached("current_indices", lambda: _current_indices(pose, types)),
        coords=pose.coords.reshape(-1, 3),
        first_rot_block_type=pose.block_type_ind,
        context=ConformerContext(pose),
    )


def _spatial_pairs(types, mask, partner, fragments):
    movable = None if mask is None else np.asarray(mask, dtype=bool)
    rows, offset = [], 0
    for p, row in enumerate(types):
        blocks = np.flatnonzero(row >= 0)
        if partner is not None:
            left, right = np.meshgrid(
                np.searchsorted(blocks, fragments),
                np.flatnonzero(partner[p, blocks]),
                indexing="ij",
            )
            i, j = np.unique(
                np.sort(np.stack((left.ravel(), right.ravel())), axis=0), axis=1
            )
        elif movable is None:
            i, j = np.triu_indices(len(blocks))
        else:
            i, j = _movable_pairs(movable[p, blocks])
        pairs = np.empty((3, i.size), np.int32)
        pairs[0], pairs[1], pairs[2] = p, i, j
        pairs[1:] += offset
        rows.append(pairs)
        offset += len(blocks)
    if len(rows) == 1:
        return rows[0]
    return np.concatenate(rows, axis=1) if rows else np.empty((3, 0), np.int32)


def _movable_pairs(movable):
    # Upper-triangular rows include all partners for a movable block,
    # and only movable partners for a frozen block.
    blocks = np.arange(len(movable))
    active = blocks[movable]
    first = exclusive_cumsum(movable.astype(np.intp))
    sizes = np.where(movable, len(blocks) - blocks, len(active) - first)
    i = np.repeat(blocks, sizes)
    # Map each flat position into either all blocks or the active subset.
    starts = np.where(movable, blocks, first)
    j = np.arange(i.size) + (starts - exclusive_cumsum(sizes))[i]
    frozen = ~movable[i]
    j[frozen] = active[j[frozen]]
    return i, j


class BlockPairScorer:
    """Fixed topology with fresh coordinates, first reverse AD, jit and vmap."""

    def __init__(
        self,
        sfxn,
        pose,
        *,
        movable_blocks=None,
        interaction_only=False,
        _partner_mask=None,
        _fragment_blocks=(),
    ):
        pose = pose._snapshot_host_topology()
        self.shape, self.block_shape, self.interaction_only = (
            pose.coords.shape,
            pose.block_type_ind.shape,
            interaction_only,
        )
        with jax.default_device(pose.device):
            types = np.asarray(pose.block_type_ind)
            rotamers = _current_conformers(pose, types)
            mask = normalized_movable_blocks(
                pose, movable_blocks, collapse_all_movable=True
            )
            self.sparse = RotamerScorer(
                sfxn, pose, rotamers, False, False, fixed_pose=True, movable_blocks=mask
            )
            self.candidates = ()
            if self.sparse._reaches:
                pairs = _spatial_pairs(types, mask, _partner_mask, _fragment_blocks)
                self.candidates = (jax.device_put(pairs, pose.device),)
        self.blocks = rotamers.block_ind_for_rot
        self.weights = tuple(sfxn.get_weight(st) for st in self.sparse.score_types)

    def pair_values(self, coords, apply_weights=True):
        if coords.shape != self.shape:
            raise ValueError(f"expected coordinates with shape {self.shape}")
        values, indices = self.sparse._evaluate(
            coords.reshape(-1, 3),
            arrays=self.sparse._arrays,
            candidates=self.candidates,
        )
        return _physical_pair_values(
            values,
            indices,
            self.blocks,
            weights=self.weights if apply_weights else None,
            interaction_only=self.interaction_only,
        )

    def __call__(self, coords, sum_terms=True, apply_weights=True):
        values, indices = self.pair_values(coords, apply_weights)
        return _pair_matrix(values, indices, self.block_shape, sum_terms)

    def unweighted_scores(self, coords):
        return self(coords, sum_terms=False, apply_weights=False)

    def score_interactions(
        self, coords, block_pair_indices, *, sum_terms=True, apply_weights=True
    ):
        if block_pair_indices.ndim != 2 or block_pair_indices.shape[1] != 2:
            raise ValueError("block_pair_indices must have shape [n_pairs, 2]")
        if block_pair_indices.dtype not in (jnp.int32, jnp.int64):
            raise TypeError("block_pair_indices must have an integer dtype")
        if not isinstance(block_pair_indices, jax.core.Tracer):
            if (
                not isinstance(coords, jax.core.Tracer)
                and block_pair_indices.device != coords.device
            ):
                raise ValueError(
                    "block_pair_indices must be on the same device as coordinates"
                )
            idx, blocks = np.asarray(block_pair_indices), self.block_shape[1]
            if np.any((idx < -blocks) | (idx >= blocks)):
                raise IndexError("block pair index out of range")
        values, indices = self.pair_values(coords, apply_weights)
        return _selected_pair_scores(
            values,
            indices,
            block_pair_indices,
            block_shape=self.block_shape,
            sum_terms=sum_terms,
        )
