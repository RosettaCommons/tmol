"""Eager metadata plans for combining conformer samplers and enforcing budgets."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from tmol_core.array import check_int32
from tmol_core.pack.correlation import correlation_indices
from tmol_core.runtime import Array, to_numpy


@dataclass(frozen=True)
class ConformerMerge:
    counts: np.ndarray
    sampler: np.ndarray
    considered: np.ndarray
    destinations: tuple[np.ndarray, ...]


def validate_conformer_samples(samples, integer_types):
    """Validate device metadata before dispatching a host or device merge."""
    if not samples:
        raise ValueError("At least one conformer sampler is required")
    device = samples[0][0].device
    for counts, indices, *_ in samples:
        if counts.device != device or indices.device != device:
            raise ValueError("Conformer samples must share a device")
        if counts.dtype not in integer_types or indices.dtype not in integer_types:
            raise ValueError("Conformer sample counts and indices must be integers")
        if counts.ndim != 1 or indices.ndim != 1:
            raise ValueError(
                "Conformer sample counts and indices must be integer vectors"
            )
    return device


def conformer_merge_prefixes(counts):
    """Shared array prefixes; allocation and reduction execution stay with callers."""
    ends = counts.cumsum(1)
    merged = counts.sum(0)
    offsets = merged.cumsum(0) - merged + counts.cumsum(0) - ends
    return merged, ends, offsets


def validate_conformer_counts(summary, sizes, n_choices):
    total = sum(sizes)
    if max(total, n_choices) > np.iinfo(np.int32).max:
        raise ValueError("Conformer sample counts exceed native 32-bit indexing")
    for (count, smallest, largest, ordered), size in zip(summary, sizes):
        if smallest < 0 or largest > size or count != size:
            raise ValueError("Conformer sample counts do not match the source rows")
        if not ordered:
            raise ValueError("Conformer source rows do not match ordered sample counts")
    return total


def conformer_rows_are_ordered(indices, counts, ends, choices):
    """Validate source intervals on arrays owned by the executor."""
    if not indices.shape[0]:
        return (indices >= 0).all()
    starts = (ends - counts).clip(0, indices.shape[0] - 1)
    last = (ends - 1).clip(0, indices.shape[0] - 1)
    boundaries = (indices[starts] == choices) & (indices[last] == choices)
    return ((counts == 0) | boundaries).all() & (indices[1:] >= indices[:-1]).all()


def conformer_destinations(offsets, choices, source_rows):
    """Map each source row into the common considered-type/sampler ordering."""
    return offsets[choices] + source_rows


def prepare_conformer_merge(samples):
    """Merge count and index columns on the host without copying payloads."""
    samples = [(to_numpy(c), to_numpy(i)) for c, i, *_ in samples]
    if not samples:
        raise ValueError("At least one conformer sampler is required")
    if any(
        a.ndim != 1 or a.dtype not in (np.int32, np.int64)
        for sample in samples
        for a in sample
    ):
        raise ValueError("Conformer sample counts and indices must be integer vectors")
    counts = np.stack([c for c, _ in samples])
    sizes = [i.size for _, i in samples]
    wide = counts.astype(np.int64, copy=False)
    totals = wide.sum(1)
    minima = wide.min(1) if wide.shape[1] else totals
    maxima = wide.max(1) if wide.shape[1] else totals
    total = validate_conformer_counts(
        zip(totals, minima, maxima, np.ones_like(totals)), sizes, counts.shape[1]
    )
    merged, ends, offsets = conformer_merge_prefixes(wide)
    choices = np.arange(counts.shape[1])
    for i, (_, indices) in enumerate(samples):
        if not conformer_rows_are_ordered(indices, wide[i], ends[i], choices):
            raise ValueError("Conformer source rows do not match ordered sample counts")
    sampler = np.empty(total, dtype=np.int64)
    considered = np.empty(total, dtype=np.result_type(*[s[1] for s in samples]))
    destinations = []
    for i, (_, indices) in enumerate(samples):
        destination = conformer_destinations(
            offsets[i], indices, np.arange(indices.size, dtype=np.int64)
        )
        sampler[destination] = i
        considered[destination] = indices
        destinations.append(destination)
    return ConformerMerge(
        merged.astype(counts.dtype), sampler, considered, tuple(destinations)
    )


def check_task_sample_budget(shape, pose_of, block_of, counts, budget):
    """Bound combined choices/samplers at each physical residue before merging."""
    if budget is None or not shape[0] * shape[1]:
        return
    counts = np.asarray(counts, dtype=np.int64)
    capacity = np.iinfo(np.int32).max
    if np.any(counts < 0) or np.any(counts > capacity):
        raise ValueError(
            "Sampling count exceeds index capacity or contains a negative count"
        )
    per_block = np.zeros(shape[0] * shape[1], dtype=np.int64)
    np.add.at(
        per_block,
        np.asarray(pose_of) * shape[1] + np.asarray(block_of),
        counts.sum(axis=0),
    )
    index = int(per_block.argmax())
    validate_task_sample_budget(int(per_block[index]), index, shape, budget)


def validate_task_sample_budget(largest, index, shape, budget):
    maximum = max(budget)
    if largest > maximum:
        raise ValueError(
            f"Sampling budget {maximum} cannot fit {largest} combined rotamers "
            f"at pose {index // shape[1]} block {index % shape[1]} "
            "across samplers and allowed residue types"
        )


class ConformerOrigins(NamedTuple):
    """Pose and block indices in the order used to construct a RotamerSet."""

    n_rots_for_pose: Array
    rot_offset_for_pose: Array
    n_rots_for_block: Array
    rot_offset_for_block: Array
    pose_for_rot: Array
    block_ind_for_rot: Array

    def layout_indices(self, types, n_atoms, groups=()):
        """Map physical blocks and individual atoms to their packed rotamers."""
        occupied = self.n_rots_for_block > 0
        first = np.full(occupied.shape, -1, np.int32)
        first[occupied] = types[self.rot_offset_for_block[occupied]]
        return self.host_indices(
            groups=groups,
            first_rot_block_type=first,
            pose_ind_for_atom=np.repeat(self.pose_for_rot, n_atoms),
        )

    def host_indices(self, *, pose_ind_for_atom, groups=(), **extra):
        """Check all host indices before transferring a native conformer layout."""
        counts = self.n_rots_for_block
        fields = dict(
            **self._asdict(),
            group_for_block=correlation_indices(counts.shape, groups, counts),
            pose_ind_for_atom=pose_ind_for_atom,
            **extra,
        )
        message = "conformer indices exceed the native int32 capacity"
        return {name: check_int32(v, message) for name, v in fields.items()}


def conformer_origin_prefixes(block_counts, shape):
    """Share pose/residue prefix semantics on executor-owned count arrays."""
    pose_counts = block_counts.reshape(shape).sum(1)
    return (
        pose_counts,
        pose_counts.cumsum(0) - pose_counts,
        block_counts.reshape(shape),
        (block_counts.cumsum(0) - block_counts).reshape(shape),
    )


def conformer_origin_counts(shape, pose_of, block_of, counts):
    """Aggregate host per-choice counts into physical residue and pose prefixes."""
    block_counts = np.zeros(shape[0] * shape[1], dtype=np.int64)
    np.add.at(
        block_counts, np.asarray(pose_of) * shape[1] + np.asarray(block_of), counts
    )
    return conformer_origin_prefixes(block_counts, shape)


def run_conformer_samplers(samplers, poses, task, *, copy_counts=None):
    """Run primary conformer samplers, then deferred gap-filling samplers."""
    samplers = tuple(samplers)
    if not samplers:
        raise ValueError("At least one conformer sampler is required")
    deferred = [i for i, s in enumerate(samplers) if s.samples_after_other_samplers]
    samples = [
        None if i in deferred else s.create_samples_for_poses(poses, task)
        for i, s in enumerate(samplers)
    ]
    if deferred:
        primary = (s[0] for s in samples if s is not None)
        built = next(primary, None)
        if built is not None:
            built = sum(
                primary, copy_counts(built) if copy_counts is not None else built
            )
        for i in deferred:
            samples[i] = samplers[i].create_samples_for_poses(
                poses, task, built_rotamer_counts=built
            )
    return samplers, samples


def prepare_conformer_origins(shape, pose_of, block_of, considered):
    """Index host-resident conformers by physical pose and residue position."""
    considered = np.asarray(considered)
    poses = np.asarray(pose_of, dtype=np.int64)[considered]
    blocks = np.asarray(block_of, dtype=np.int32)[considered]
    counts = np.bincount(considered, minlength=len(pose_of))
    return ConformerOrigins(
        *conformer_origin_counts(shape, pose_of, block_of, counts), poses, blocks
    )
