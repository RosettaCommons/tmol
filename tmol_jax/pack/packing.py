"""JAX packing driver, chunking, native annealing, and pose imposition."""

from __future__ import annotations

import copy
import ctypes
from dataclasses import dataclass
from functools import partial
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.pack.annealing import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    validate_anneal_trajectories,
)
from tmol_core.pack.pose_imposition import (
    impose_pdb_info,
    plan_pose_imposition,
    select_pose_rotamers,
    validate_constraint_identities,
)
from tmol_core.pack.streaming import (
    PACKER_TASK_POSE_TENSORS,
    interaction_graph_chunk_size,
    packing_pose_chunk_size,
    packing_windows,
    should_stream_interaction_graph,
)
from tmol_core.pack.task import SetPackerTask
from tmol_core.pose.builder import PoseStackBuilder, _bond_separation
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._dlpack import (
    dlpack_anneal,
    dlpack_gather_rows,
    dlpack_scatter_rows,
)
from tmol_jax._ffi import encode_i64, read_i64, validate_positive_int32
from tmol_jax.score._native import cfunc
from .graph import (
    build_interaction_graph,
    expand_selected,
    streaming_interaction_graph,
    use_complete_table,
)
from .rotamers import build_rotamers
from .scoring import validate_rotamer_context

# ---------------------------------------------------------------------------
# Batching / CUDA memory query
# ---------------------------------------------------------------------------


def cuda_memory_info(device):
    if (
        not isinstance(device, jax.Device)
        or device.platform != "gpu"
        or device not in jax.local_devices(backend="gpu")
    ):
        raise ValueError("CUDA memory queries require a local JAX GPU device")
    query = cfunc(
        "cuda",
        "tmol_cuda_memory_info",
        (
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ),
        ctypes.c_int,
        missing_message="CUDA packing memory query requires matching tmol-jax-native",
    )
    free, total = ctypes.c_uint64(), ctypes.c_uint64()
    status = query(device.local_hardware_id, ctypes.byref(free), ctypes.byref(total))
    if status:
        raise RuntimeError(f"CUDA packing memory query failed with status {status}")
    return free.value, total.value


def max_poses_per_chunk(pose):
    configured = os.environ.get("TMOL_PACK_MAX_POSES_PER_CHUNK")
    free = None
    if configured is None and pose.device.platform == "gpu" and pose.n_poses > 1:
        free, _ = cuda_memory_info(pose.device)
    return packing_pose_chunk_size(pose.max_n_blocks, free, configured)


def slice_task(task, pose, first, last):
    result = copy.copy(task)
    for cached in (
        "_source_conformer_geometry",
        "_target_conformer_geometry",
        "_assembly_execution",
    ):
        result.__dict__.pop(cached, None)
    for name in PACKER_TASK_POSE_TENSORS:
        setattr(result, name, getattr(task, name)[first:last])
    result.pose_stack = pose
    result._coordinate_shape = pose.coords.shape
    result._topology = (
        pose.block_type_ind,
        pose.block_coord_offset,
        pose.inter_residue_connections,
    )
    return SetPackerTask.from_packer_task(result)


# ---------------------------------------------------------------------------
# Native annealing
# ---------------------------------------------------------------------------


def cuda_phase_seeds(seed, call):
    from tmol_jax._host import invoke

    (values,) = invoke(17, np.uint64(seed).view(np.int64), call)
    return values.view(np.uint8).reshape(3, 8)


def cpu_thread_count():
    return max(1, os.cpu_count() or 1)


def _cpu_thread_budget():
    avail, req = cpu_thread_count(), os.environ.get("OMP_NUM_THREADS")
    return avail if req is None else min(avail, max(1, int(req)))


def _validate_graph_args(arguments, chunk_size, platform, label):
    if len(arguments) != 12:
        raise ValueError(f"{label} annealing requires twelve prepared graph arrays")
    chunk_size = validate_positive_int32(
        chunk_size, "annealing chunk size must be a positive int32"
    )
    if any(a.dtype != np.float32 for a in arguments[-2:]):
        raise TypeError(f"native {label} annealing requires float32 energy tables")
    if any(isinstance(a, jax.core.Tracer) for a in arguments):
        raise TypeError(f"native {label} annealing requires eager arrays")
    if any(
        isinstance(a, jax.Array) and a.device.platform != platform for a in arguments
    ):
        raise ValueError(
            f"the native {label} annealing schedule requires {label} arrays"
        )
    return int(chunk_size)


def anneal_cpu(
    *arguments, chunk_size, seed, n_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
):
    chunk_size = _validate_graph_args(arguments, chunk_size, "cpu", "CPU")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 1 << 64:
        raise ValueError("annealing seed must be an unsigned 64-bit integer")
    seed_bytes = np.array([seed], dtype=np.uint64).view(np.uint8).reshape(1, 8)
    return dlpack_anneal(
        (*arguments, seed_bytes),
        platform="cpu",
        chunk_size=chunk_size,
        max_rotamers=0,
        n_trajectories=validate_anneal_trajectories(n_trajectories),
        threads=_cpu_thread_budget(),
    )


def anneal_cuda(
    *arguments,
    chunk_size,
    phase_seeds,
    max_rotamers,
    n_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
):
    chunk_size = _validate_graph_args(arguments, chunk_size, "gpu", "CUDA")
    if (
        not isinstance(max_rotamers, (int, np.integer))
        or not 0 <= max_rotamers < 1 << 30
    ):
        raise ValueError("maximum conformer count exceeds native capacity")
    if phase_seeds.shape != (3, 8) or phase_seeds.dtype != np.uint8:
        raise TypeError("CUDA phase seeds require uint8[3,8]")
    if isinstance(phase_seeds, jax.core.Tracer):
        raise TypeError("native CUDA annealing requires eager arrays")
    if isinstance(phase_seeds, jax.Array) and phase_seeds.device.platform != "gpu":
        raise ValueError("native CUDA annealing requires CUDA arrays")
    return dlpack_anneal(
        (*arguments, phase_seeds),
        platform="cuda",
        chunk_size=chunk_size,
        max_rotamers=int(max_rotamers),
        n_trajectories=validate_anneal_trajectories(n_trajectories),
        threads=1,
    )


# ---------------------------------------------------------------------------
# Differentiable pose imposition
# ---------------------------------------------------------------------------


@partial(jit_without_autotuning, static_argnames=("shape",))
def _gather_coordinates(coords, source, target, *, shape):
    return (
        jnp.zeros((shape[0] * shape[1], 3), coords.dtype)
        .at[target]
        .set(coords[source])
        .reshape(shape)
    )


@dataclass(frozen=True)
class PoseImpositionPlan:
    pose: object
    source: jax.Array
    target: jax.Array
    selected: jax.Array
    input_shape: tuple

    def coordinates(self, rotamer_coords):
        if rotamer_coords.shape != self.input_shape:
            raise ValueError(
                "conformer coordinates no longer match the imposition plan"
            )
        if rotamer_coords.dtype not in (jnp.float32, jnp.float64):
            raise TypeError("pose imposition requires float32/64 coordinates")
        if (
            not isinstance(rotamer_coords, jax.core.Tracer)
            and rotamer_coords.device != self.source.device
        ):
            raise ValueError("imposition coordinates and plan must share a device")
        if not isinstance(rotamer_coords, jax.core.Tracer):
            gathered = dlpack_gather_rows(rotamer_coords, self.source)
            shape = self.pose.coords.shape
            return dlpack_scatter_rows(
                gathered, self.target, shape[0] * shape[1]
            ).reshape(shape)
        return _gather_coordinates(
            rotamer_coords, self.source, self.target, shape=self.pose.coords.shape
        )

    def apply(self, rotamer_coords):
        return self.pose.replace(coords=self.coordinates(rotamer_coords))


def prepare_pose_imposition(pose, rotamers, retained, assignments):
    if any(isinstance(x, jax.core.Tracer) for x in (pose.coords, assignments)):
        raise TypeError("pose imposition preparation requires eager discrete choices")
    validate_rotamer_context(pose, rotamers)
    if rotamers.correlated_groups and "group_collapse" not in retained:
        raise ValueError(
            "correlated imposition requires a graph's shared collapse plan"
        )
    p, b = pose.block_type_ind.shape
    m = retained["block_rotamer_counts"].shape[1]
    if (
        assignments.dtype != jnp.int32
        or assignments.ndim != 3
        or assignments.shape[0] != p
        or assignments.shape[1] < 1
        or assignments.shape[2] != m
    ):
        raise ValueError(
            "assignments must be int32[poses, trajectories, molten_blocks]"
        )
    if any(
        isinstance(x, jax.Array) and x.device != pose.device
        for x in (*retained.values(), assignments, rotamers.coords)
    ):
        raise ValueError("pose imposition arrays must share the pose device")
    (
        orig_types_h,
        orig_offsets_h,
        n_atoms_h,
        rot_types_h,
        rot_offsets_h,
        choices_h,
        counts_h,
        pose_counts_h,
        ret_offsets_h,
        fixed_h,
        inv_rot_h,
    ) = jax.device_get(
        (
            pose.block_type_ind,
            pose.block_coord_offset,
            pose.packed_block_types.n_atoms,
            rotamers.block_type_ind_for_rot,
            rotamers.coord_offset_for_rot,
            assignments[:, 0, :],
            retained["block_rotamer_counts"],
            retained["block_pose_counts"],
            retained["block_rotamer_offsets"],
            retained["fixed"],
            retained["inverse_rotamers"],
        )
    )
    orig_types_np = np.asarray(orig_types_h, dtype=np.int64)
    choices_np = np.asarray(choices_h, dtype=np.int32)
    counts_np = np.asarray(counts_h, dtype=np.int64)
    pose_counts_np = np.asarray(pose_counts_h, dtype=np.int64)
    real_m = np.arange(m)[None, :] < pose_counts_np[:, None]
    if np.any(real_m & ((choices_np < 0) | (choices_np >= counts_np))):
        raise ValueError("assignment exceeds a block's retained conformer count")
    selected_np, errors1 = select_pose_rotamers(
        orig_types_np,
        read_i64(fixed_h).reshape(p, b),
        pose_counts_np,
        np.asarray(ret_offsets_h, dtype=np.int64),
        read_i64(inv_rot_h).reshape(-1),
        choices_np,
    )
    if np.any(errors1):
        raise ValueError("invalid pose imposition assignment, topology or atom offsets")
    collapse = retained.get("group_collapse")
    if collapse is not None:
        selected_dev = expand_selected(
            jax.device_put(encode_i64(selected_np), pose.device), collapse, pose.device
        )
        selected_np = read_i64(jax.device_get(selected_dev)).reshape(p, b)
    else:
        selected_dev = jax.device_put(encode_i64(selected_np), pose.device)
    _, types_np, offsets_np, src_np, dst_np, capacity, compact = plan_pose_imposition(
        orig_types_np,
        selected_np,
        np.asarray(rot_types_h, dtype=np.int64),
        np.asarray(n_atoms_h, dtype=np.int32),
        np.asarray(rot_offsets_h, dtype=np.int32),
        np.asarray(orig_offsets_h, dtype=np.int32),
        pose.coords.shape[1],
        rotamers.coords.shape[0],
    )
    source, target = jax.device_put(
        (src_np.astype(np.int32), dst_np.astype(np.int32)), pose.device
    )
    with jax.default_device(pose.device):
        if compact:
            types_i32 = types_np.astype(np.int32)
            types_dev, offsets_dev = jax.device_put(
                (types_i32, offsets_np), pose.device
            )
            result = pose.replace(
                coords=jnp.zeros((p, capacity, 3), pose.coords.dtype),
                block_type_ind=types_dev,
                block_coord_offset=offsets_dev,
            )
            old = np.asarray(orig_types_h)
            connections = np.asarray(pose.inter_residue_connections)
            blocks = pose.packed_block_types.active_block_types
            if pose.constraint_set is not None and pose.constraint_set.n_constraints:
                validate_constraint_identities(
                    pose.constraint_set.constraint_atoms, old, types_i32, blocks
                )
            for q, block, port in zip(*np.nonzero(connections[..., 0] >= 0)):
                old_name = blocks[old[q, block]].connections[port].name
                if (
                    blocks[types_i32[q, block]].connection_to_cidx.get(old_name, -1)
                    != port
                ):
                    raise NotImplementedError(
                        "design must preserve bonded connection port identities"
                    )
            distances = _bond_separation(
                pose.packed_block_types, types_i32, connections
            )
            info = impose_pdb_info(
                pose.pdb_info,
                old,
                types_i32,
                np.asarray(orig_offsets_h),
                offsets_np,
                np.asarray(n_atoms_h),
                capacity,
                blocks,
            )
            result = result.replace(
                inter_block_bondsep=None,
                near_blocks=jnp.asarray(distances.near_blocks),
                bondsep=jnp.asarray(distances.bondsep),
                pdb_info=info,
            )
        else:
            result = pose.replace(coords=jnp.zeros((p, capacity, 3), pose.coords.dtype))
    return PoseImpositionPlan(
        result, source, target, selected_dev, rotamers.coords.shape
    )


def impose_top_rotamer_assignments(pose, rotamers, graph, assignments):
    return prepare_pose_imposition(
        pose, rotamers, graph["retained"], assignments
    ).apply(rotamers.coords)


# ---------------------------------------------------------------------------
# Main packing driver
# ---------------------------------------------------------------------------


def _seed_value(seed):
    if not isinstance(seed, (int, np.integer)) or not -(1 << 63) <= int(seed) < 1 << 64:
        raise ValueError("search seed must be an integer in [-2**63, 2**64)")
    return int(seed) & ((1 << 64) - 1)


def _new_seed_stream(device, seed):
    return np.random.RandomState(seed & 0xFFFFFFFF) if device.platform == "cpu" else [0]


def pack_rotamers(
    pose_stack,
    sfxn,
    task,
    *,
    seed=None,
    chunk_size=None,
    anneal_device=None,
    n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
    verbose=False,
):
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
    seed = _seed_value(seed)
    if verbose:
        pose_stack.coords.block_until_ready()
        started = time.perf_counter()
    result = _pack_rotamers(
        pose_stack,
        sfxn,
        task,
        seed,
        chunk_size,
        anneal_device,
        n_anneal_trajectories=n_anneal_trajectories,
    )
    if verbose:
        result.coords.block_until_ready()
        print(f"Packed {result.n_poses} poses in {time.perf_counter() - started:.3f}s")
    return result


def _pack_rotamers(
    pose_stack,
    sfxn,
    task,
    seed,
    chunk_size,
    anneal_device,
    seed_state=None,
    n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
):
    n_anneal_trajectories = validate_anneal_trajectories(n_anneal_trajectories)
    if isinstance(pose_stack.coords, jax.core.Tracer):
        raise TypeError("discrete packing requires eager coordinates and choices")
    if pose_stack.coords.dtype != np.float32:
        raise TypeError("native packing search requires float32 coordinates")
    if anneal_device is None:
        device = pose_stack.device
    elif isinstance(anneal_device, str):
        platform, _, index = anneal_device.partition(":")
        if platform not in ("cpu", "cuda", "gpu"):
            raise ValueError("annealing supports native CPU and CUDA devices")
        devices = jax.devices(platform)
        idx = int(index or 0)
        if not 0 <= idx < len(devices):
            raise ValueError("annealing device index is out of range")
        device = devices[idx]
    elif isinstance(anneal_device, jax.Device):
        device = anneal_device
    else:
        raise TypeError("anneal_device must be a JAX device or a device string")
    if device.platform not in ("cpu", "gpu"):
        raise ValueError("annealing supports native CPU and CUDA devices")
    if seed_state is None:
        seed_state = _new_seed_stream(device, seed)
    task._validate_pose(pose_stack)
    limit = max_poses_per_chunk(pose_stack)
    if pose_stack.n_poses > limit:
        chunks = [
            _pack_rotamers(
                pose_stack[first : first + count],
                sfxn,
                slice_task(
                    task, pose_stack[first : first + count], first, first + count
                ),
                seed=seed,
                chunk_size=chunk_size,
                anneal_device=device,
                seed_state=seed_state,
                n_anneal_trajectories=n_anneal_trajectories,
            )
            for first, count in packing_windows(pose_stack.n_poses, limit)
        ]
        return PoseStackBuilder.from_poses(chunks, device=pose_stack.device)
    kind = "cuda" if pose_stack.device.platform == "gpu" else pose_stack.device.platform
    if chunk_size is None:
        chunk_size = interaction_graph_chunk_size(kind)
    pose, rotamers = build_rotamers(
        pose_stack, task, pose_stack.packed_block_types.chem_db
    )
    scorer = sfxn.render_rotamer_scoring_module(pose, rotamers)
    stream = should_stream_interaction_graph(
        kind, rotamers.correlated_groups, task.bump_check
    )
    if stream and not use_complete_table(scorer, rotamers.coords):
        graph = streaming_interaction_graph(
            scorer, rotamers.coords, chunk_size=chunk_size
        )
    else:
        graph = build_interaction_graph(
            rotamers, scorer=scorer, chunk_size=chunk_size, bump_check=task.bump_check
        )
    r = graph["retained"]
    arguments = tuple(
        r[k]
        for k in (
            "block_pose_counts",
            "rotamer_pose_counts",
            "rotamer_pose_offsets",
            "block_rotamer_counts",
            "block_rotamer_offsets",
            "block_for_rotamer",
        )
    ) + tuple(
        graph[k]
        for k in (
            "neighbor_row_offsets",
            "neighbor_blocks",
            "neighbor_chunk_offset_offsets",
            "chunk_offsets",
            "energy1b",
            "energy2b",
        )
    )
    if device != pose.device:
        arguments = jax.device_put(arguments, device)
    if device.platform == "cpu":
        words = seed_state.randint(0, 1 << 32, 2, dtype=np.uint64)
        _, assignments = anneal_cpu(
            *arguments,
            chunk_size=chunk_size,
            seed=(int(words[0]) << 32) | int(words[1]),
            n_trajectories=n_anneal_trajectories,
        )
    else:
        seeds = cuda_phase_seeds(seed, seed_state[0])
        seed_state[0] += 1
        _, assignments = anneal_cuda(
            *arguments,
            chunk_size=chunk_size,
            phase_seeds=jax.device_put(seeds, device),
            max_rotamers=int(np.asarray(r["rotamer_pose_counts"]).max(initial=0)),
            n_trajectories=n_anneal_trajectories,
        )
    if device != pose.device:
        assignments = jax.device_put(assignments, pose.device)
    return impose_top_rotamer_assignments(pose, rotamers, graph, assignments)
