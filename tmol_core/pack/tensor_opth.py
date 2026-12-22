"""Fixed-topology OptH: atom selection and batched annealing for both frontends."""

from contextlib import nullcontext

import numpy as np

from tmol_core.pack.annealing import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    validate_anneal_trajectories,
)
from tmol_core.pack.correlation import _ROTAMER_LAYOUT_FIELDS
from tmol_core.pack.streaming import interaction_graph_chunk_size


def validate_seed(seed) -> int:
    """Require an integer seed in the shared signed/unsigned 64-bit range."""
    if (
        isinstance(seed, bool)
        or not isinstance(seed, (int, np.integer))
        or not -(1 << 63) <= int(seed) < 1 << 64
    ):
        raise ValueError("seed must be an integer in [-2**63, 2**64)")
    return int(seed)


def opth_atom_layout(rot, coord_offsets, topology):
    """Resolve the atom source for choice k as base + k * stride in pose order.

    OptH changes torsions only. Each rotamer of a block has the same atom
    layout, so no block selection or atom scatter is needed during scoring.
    """
    counts = rot["n_rots_for_block"]
    blocks = np.asarray(topology["block_for_atom"])
    dest = np.asarray(topology["destination"])
    atoms = np.asarray(topology["atom_in_block"])
    if len(counts) != 1 or not np.array_equal(np.sort(dest), np.arange(len(dest))):
        raise ValueError("Tensor OptH requires one unpadded pose")
    counts = counts[0]
    widths = np.bincount(blocks, minlength=len(counts))
    offsets = np.asarray(coord_offsets, dtype=np.int64)
    starts = rot["rot_offset_for_block"][0]
    if (
        len(widths) != len(counts)
        or np.any((widths > 0) & (counts < 1))
        or counts.sum() != len(offsets)
        or not np.array_equal(starts, counts.cumsum() - counts)
    ):
        raise ValueError("Invalid OptH block offsets or counts")
    sizes = np.repeat(widths, counts)
    if (
        not np.array_equal(offsets, sizes.cumsum() - sizes)
        or np.any((atoms < 0) | (atoms >= widths[blocks]))
        or sizes.sum() > np.iinfo(np.int32).max
    ):
        raise ValueError("OptH rotamer coordinates differ from the block layout")
    movable = counts > 1
    # Fixed blocks use a valid slot but have zero stride.
    layout = np.empty((3, len(dest)), np.int32)
    layout[:, dest] = (
        offsets[starts[blocks]] + atoms,
        (widths * movable)[blocks],
        np.maximum(movable.cumsum() - 1, 0)[blocks],
    )
    return layout


def pack_rotamer_layouts(rows):
    """Stack singleton layouts, translating local offsets to batch offsets."""
    counts = np.concatenate([row["n_rots_for_pose"] for row in rows]).astype(np.int64)
    offsets = counts.cumsum() - counts
    width = max(row["n_rots_for_block"].shape[1] for row in rows)
    per_block = np.zeros((len(rows), width), np.int64)
    starts = np.zeros_like(per_block)
    for i, row in enumerate(rows):
        n = row["n_rots_for_block"].shape[1]
        per_block[i, :n] = row["n_rots_for_block"][0]
        starts[i, :n] = row["rot_offset_for_block"][0] + offsets[i]
    poses = np.arange(len(rows))
    rot = {
        "n_rots_for_pose": counts,
        "rot_offset_for_pose": offsets,
        "n_rots_for_block": per_block,
        "rot_offset_for_block": starts,
        "pose_for_rot": np.repeat(poses, counts),
        "block_ind_for_rot": np.concatenate(
            [r["block_ind_for_rot"] for r in rows]
        ).astype(np.int32),
    }
    shifts = np.stack([poses, offsets, offsets], axis=1).astype(np.int32)[..., None]
    return rot, shifts


class BaseTensorOptH:
    """Static topology and annealing order shared by the two native adapters."""

    _stream = staticmethod(nullcontext)
    _layout_fields = _ROTAMER_LAYOUT_FIELDS

    def _prepare_topology(self, rot, topology, platform):
        self.chunk_size = interaction_graph_chunk_size(platform)
        self._rot_np = {k: np.asarray(rot[k]) for k in self._layout_fields}
        self._has_molten_blocks = bool((self._rot_np["n_rots_for_block"] > 1).any())
        if self._has_molten_blocks:
            self._layout = opth_atom_layout(
                self._rot_np, rot["coord_offset_for_rot"], topology
            )
            self._ig = self._ig_tensors(self._rot_np, self.device)

    def _entries(self, coords):
        rot = self.conformers.build(coords)
        return rot, *self.scorer.forward_sparse_entries(rot)

    def __call__(
        self, coords, *, seed, n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
    ):
        seed = validate_seed(seed)
        if not self._has_molten_blocks:
            return coords
        trajectories = validate_anneal_trajectories(n_anneal_trajectories)
        rot, indices, values = self._entries(coords)
        top = self._anneal(self._ig, indices, values, (seed,), trajectories)
        return self._gather_chosen(rot, top[0])

    @classmethod
    def _batch_static(cls, data, device):
        rot, shifts = data
        return cls._ig_tensors(rot, device), cls._put_shifts(shifts, device)

    def _anneal_batch(self, active, indices, values, seeds, pack_batch, streams):
        ig, shifts = pack_batch(self._batch_static, active)
        shifted = [ii + shifts[m] if m else ii for m, ii in enumerate(indices)]
        return self._anneal(
            ig,
            self._cat(shifted, axis=1),
            self._cat(values),
            seeds,
            DEFAULT_ANNEAL_TRAJECTORIES,
        )


def run_batch_opth(bounds, coords, seeds, pack_batch, *, streams=None, pullbacks=None):
    """Anneal movable poses together on CUDA and keep each pose's seed and frame."""
    indices = [i for i, b in enumerate(bounds) if b._hydrogen_mask is not None]
    if not indices:
        return
    active = [bounds[i]._opth for i in indices]
    streams = [streams[i] for i in indices] if streams else [None] * len(indices)
    first = active[0]
    batch = len(active) > 1 and first.plat == "cuda"
    if batch:
        entries = []
        for i, opth, stream in zip(indices, active, streams, strict=True):
            with first._stream(stream):
                entries.append(opth._entries(coords[i]))
        rotamers, rows, values = zip(*entries, strict=True)
        assignment = first._anneal_batch(
            active, rows, values, [seeds[i] for i in indices], pack_batch, streams
        )
        del entries, rows, values
    for m, i in enumerate(indices):
        steps = None if pullbacks is None else pullbacks[i]
        with first._stream(streams[m]):
            if batch:
                chosen = active[m]._gather_chosen(rotamers[m], assignment[m])
                coords[i] = bounds[i]._rebuild_selected(coords[i], chosen, steps)
            else:
                coords[i] = bounds[i]._apply_opth(coords[i], seeds[i], steps)
