"""Bounded packing policy and the shared native three-pass graph lifecycle.

Execution owns buffer allocation, device queries and native bindings. The driver
owns replay order and bounds retained topology by one index page. Graph inputs
and outputs follow the existing native interaction-graph ABI.
"""

import os
from collections import deque
from itertools import islice

from tmol_core.runtime import backend_for_device

PACK_ROTAMER_BLOCK_PAIR_WINDOW = 128 * 1024
PACK_FUSED_ROTAMER_SCORE_WINDOW = 16 * 1024 * 1024

_SMALL_PACKING_POSE_CHUNK = 25
_SMALL_GPU_PACKING_POSE_CHUNK = 64
_DEFAULT_PACKING_POSE_CHUNK = 10
_ESTIMATED_PACKING_BYTES_PER_BLOCK = 2 * 1024 * 1024
_PACKING_FREE_MEMORY_FRACTION = 0.25
_CPU_INTERACTION_GRAPH_CHUNK_SIZE = 16
_CUDA_INTERACTION_GRAPH_CHUNK_SIZE = 32


def interaction_graph_chunk_size(device_kind):
    """Return the sparse-table chunk width for this device."""
    return (
        _CUDA_INTERACTION_GRAPH_CHUNK_SIZE
        if device_kind == "cuda"
        else _CPU_INTERACTION_GRAPH_CHUNK_SIZE
    )


def packing_pose_chunk_size(pose) -> int:
    """Return a bounded, memory-aware native-packer batch size.

    Native score dispatches use signed 32-bit per-chunk indices. Keeping the
    batch bounded prevents a wide pose stack from overflowing those indices
    and also limits transient score/index storage. The size cutoff and memory
    estimate are deliberately conservative: packing scratch grows with both
    residue count and rotamer density. The environment override is primarily
    for deterministic tests and performance tuning.
    """
    override = os.environ.get("TMOL_PACK_MAX_POSES_PER_CHUNK")
    if override is not None:
        try:
            chunk_size = int(override)
            if chunk_size > 0:
                return chunk_size
        except ValueError:
            pass
        raise ValueError(
            "TMOL_PACK_MAX_POSES_PER_CHUNK must be a positive integer; "
            f"got {override!r}"
        )

    # A single pose cannot be split. Avoid the CUDA memory query in this case.
    if pose.n_poses == 1:
        return 1
    runtime = backend_for_device(pose.device)
    cuda = runtime.device_kind(pose.device) == "cuda"
    blocks = pose.max_n_blocks
    limit = _DEFAULT_PACKING_POSE_CHUNK
    if blocks <= 256:
        limit = _SMALL_GPU_PACKING_POSE_CHUNK if cuda else _SMALL_PACKING_POSE_CHUNK
    if not cuda:
        return limit
    budget = int(
        runtime.available_cuda_memory(pose.device) * _PACKING_FREE_MEMORY_FRACTION
    )
    per_pose = max(1, blocks) * _ESTIMATED_PACKING_BYTES_PER_BLOCK
    return min(limit, max(1, budget // per_pose))


PACKER_TASK_POSE_TENSORS = (
    "is_real_block",
    "per_block_orig_block_type",
    "per_block_n_considered_block_types",
    "per_block_considered_block_types",
    "per_block_considered_block_types_is_orig",
    "restrict_to_repacking_masks",
    "per_block_is_block_type_allowed",
    "per_block_conformer_sampler_allowed",
    "per_block_chi_expansion",
)


def packing_chunks(pose_stack, task, limit):
    """Yield each pose view with a task bound to that exact view."""
    import copy
    from tmol_core.pack.task import SetPackerTask

    for first, count in packing_windows(pose_stack.n_poses, limit):
        window = slice(first, first + count)
        pose = pose_stack._select_poses(window, copy=False)
        chunk = copy.copy(task)
        chunk._bind_pose(pose)
        for cached in (
            "_source_conformer_geometry",
            "_target_conformer_geometry",
            "_assembly_execution",
        ):
            vars(chunk).pop(cached, None)
        for name in PACKER_TASK_POSE_TENSORS:
            setattr(chunk, name, getattr(task, name)[window])
        if isinstance(task, SetPackerTask):
            chunk = SetPackerTask.from_packer_task(chunk)
        elif hasattr(task, "real_block_pose"):
            chunk.real_block_pose, chunk.real_block_block = task._backend.nonzero_tuple(
                chunk.is_real_block
            )
        yield pose, chunk


def should_stream_interaction_graph(device_kind, correlated_groups, bump_check):
    """Use the mature inference-only GPU path when pruning permits replay."""
    return device_kind == "cuda" and not correlated_groups and not bump_check


def complete_table_fits_window(
    block_pair_count,
    score_count,
    transient_bytes,
    value_itemsize,
    *,
    block_pair_window=PACK_ROTAMER_BLOCK_PAIR_WINDOW,
    score_window=PACK_FUSED_ROTAMER_SCORE_WINDOW,
):
    """Allow complete execution only within one existing bounded score page.

    The executor supplies conservative counts and bytes for all simultaneously
    live candidate, channel, index and native scratch buffers. An unknown bound
    selects streaming. Persistent input tables and the final graph are common to
    both routes and are outside this transient budget. This is an explicit
    buffer bound, not an estimate of compiler/allocator/driver overhead.
    """
    if any(x is None for x in (block_pair_count, score_count, transient_bytes)):
        return False
    if min(block_pair_count, score_count, transient_bytes) < 0:
        raise ValueError("packing buffer bounds must be nonnegative")
    if min(value_itemsize, block_pair_window, score_window) <= 0:
        raise ValueError("packing page dimensions must be positive")
    # Each graph entry contains three int32 identities and one summed value.
    byte_budget = score_window * (3 * 4 + value_itemsize)
    return (
        block_pair_count <= block_pair_window
        and score_count <= score_window
        and transient_bytes <= byte_budget
    )


def block_pair_count(poses, blocks):
    """Count upper-triangular block pairs, including each diagonal."""
    return poses * blocks * (blocks + 1) // 2


def rotamer_pair_bound(counts):
    """Bound all within-pose pairs using host counts and wide integer arithmetic."""
    return sum(n * (n + 1) // 2 for n in map(int, counts))


def packing_windows(count, window):
    """Yield bounded (start, count) ranges in canonical candidate order."""
    if window <= 0:
        raise ValueError("packing window must be positive")
    for begin in range(0, count, window):
        yield begin, min(window, count - begin)


def build_streaming_interaction_graph(
    iter_entries,
    graph_inputs,
    chunk_size,
    empty_indices,
    empty_values,
    execution,
):
    """Replay bounded pages for block support, chunk support, then energies.

    ``iter_entries(topology_only=...)`` returns fresh ordered (term, indices,
    values) pages on every call. Execution provides the seven native graph
    functions. Sum energy pages in order, preserving duplicate entries and
    transpose symmetry.
    The caller disables autodiff retention for this inference-only operation.
    """
    n_rots_for_block, rot_offset_for_block = graph_inputs[2:4]
    block_ind_for_rot = graph_inputs[-1]
    # An empty table establishes the kept/fixed numbering without score storage.
    base = list(
        execution._build_interaction_graph(
            False, chunk_size, graph_inputs, empty_indices, empty_values
        )
    )
    block_adjacency, orig_block_to_molten = (
        execution._initialize_interaction_graph_topology(
            n_rots_for_block,
            base[4],
            empty_values,
        )
    )

    # Pass one records block topology only. Chunk support is allocated after
    # the sparse block graph is known, avoiding a global n_chunks**2 bitset.
    # Keep a suffix of topology, never energies. Its total storage is bounded
    # by one observed index page (and the configured maximum score page).
    # Copy indices: a slice may pin a larger dispatch or its producer may
    # refill the same buffer on the next yield.
    suffix = deque()
    capacity = used = prefix = 0
    runtime = backend_for_device(empty_indices.device)
    for _, indices, values in iter_entries(topology_only=True):
        (block_adjacency,) = execution._note_interaction_graph_topology(
            block_ind_for_rot,
            orig_block_to_molten,
            block_adjacency,
            indices,
            values,
        )
        size = indices.nbytes
        capacity = min(max(capacity, size), PACK_FUSED_ROTAMER_SCORE_WINDOW * 3 * 4)
        if size > capacity or indices.device != empty_values.device:
            prefix += len(suffix) + 1
            suffix.clear()
            used = 0
        else:
            while suffix and (used + size > capacity or len(suffix) >= 64):
                used -= suffix.popleft().nbytes
                prefix += 1
            suffix.append(runtime.clone(indices))
            used += size
        del indices, values

    chunk_topology = list(
        execution._finalize_interaction_graph_topology(
            chunk_size,
            base[4],
            block_adjacency,
            empty_values,
        )
    )
    del block_adjacency

    # Replay only the evicted prefix. Drain the suffix before scoring so the
    # scratch is not live alongside the final two-body table.
    def chunk_pages():
        if prefix:
            yield from islice(iter_entries(topology_only=True), prefix)
        while suffix:
            yield None, suffix.popleft(), empty_values

    for _, indices, values in chunk_pages():
        (chunk_topology[4],) = execution._note_interaction_graph_chunk_topology(
            chunk_size,
            rot_offset_for_block,
            block_ind_for_rot,
            orig_block_to_molten,
            base[4],
            chunk_topology[0],
            chunk_topology[1],
            chunk_topology[3],
            chunk_topology[4],
            indices,
            values,
        )
        del indices, values

    base[11], base[12], base[13] = chunk_topology[:3]
    base[14], base[15] = execution._finalize_interaction_graph_chunk_topology(
        chunk_size,
        base[4],
        *chunk_topology,
        empty_values,
    )
    del chunk_topology

    # Pass three adds terms in canonical order. Native accumulation is
    # additive, preserving duplicate coordinates and CSR transpose symmetry.
    accumulate_cast = getattr(execution, "_cast_for_accumulation", None)
    finalize_cast = getattr(execution, "_finalize_accumulation", None)
    if accumulate_cast is not None:
        for index in (9, 10, 15):
            base[index] = accumulate_cast(base[index])
    for _, indices, values in iter_entries(topology_only=False):
        if accumulate_cast is not None:
            values = accumulate_cast(values)
        base[9], base[10], base[15] = execution._accumulate_interaction_graph_entries(
            chunk_size,
            indices,
            values,
            block_ind_for_rot,
            orig_block_to_molten,
            rot_offset_for_block,
            base[7],
            base[4],
            base[5],
            *base[11:15],
            base[9],
            base[10],
            base[15],
        )
        del indices, values
    if finalize_cast is not None:
        for index in (9, 10, 15):
            base[index] = finalize_cast(base[index])
    return tuple(base)
