"""JAX packing driver, chunking, native annealing, and pose imposition."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import partial
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.pack.annealing import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    validate_anneal_trajectories,
)
from tmol_core.pack.pose_imposition import (
    build_imposition_pose,
    plan_pose_imposition,
    select_pose_rotamers,
)
from tmol_core.pack.streaming import (
    interaction_graph_chunk_size,
    packing_chunks,
    packing_pose_chunk_size,
    should_stream_interaction_graph,
)
from tmol_core.pose.builder import PoseStackBuilder
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._dlpack import dlpack_anneal, dlpack_gather_rows, dlpack_scatter_rows
from tmol_jax._ffi import encode_i64, read_i64, resolve_device, validate_positive_int32
from tmol_jax.score._native import cfunc
from ._prepared_opth import PreparedOptHTask
from .graph import (
    _annealing_arguments,
    build_interaction_graph,
    streaming_interaction_graph,
    use_complete_table,
)
from .rotamers import build_rotamers
from .scoring import validate_rotamer_context

_RETAINED_KEYS = (
    "block_rotamer_counts",
    "block_pose_counts",
    "block_rotamer_offsets",
    "fixed",
    "inverse_rotamers",
)


def cuda_memory_info(device):
    if (
        not isinstance(device, jax.Device)
        or device.platform != "gpu"
        or device not in jax.local_devices(backend="gpu")
    ):
        raise ValueError("CUDA memory queries require a local JAX GPU device")
    u64p = ctypes.POINTER(ctypes.c_uint64)
    query = cfunc(
        "cuda",
        "tmol_cuda_memory_info",
        (ctypes.c_int, u64p, u64p),
        ctypes.c_int,
        missing_message="CUDA packing memory query requires matching tmol-jax-native",
    )
    free, total = ctypes.c_uint64(), ctypes.c_uint64()
    if status := query(
        device.local_hardware_id, ctypes.byref(free), ctypes.byref(total)
    ):
        raise RuntimeError(f"CUDA packing memory query failed with status {status}")
    return free.value, total.value


def cuda_phase_seeds(seed, call):
    from tmol_core._host_ops import HostCall
    from tmol_jax._host import invoke

    (values,) = invoke(HostCall.PHASE_SEEDS, np.uint64(seed).view(np.int64), call)
    return values.view(np.uint8).reshape(3, 8)


def cpu_thread_count():
    return max(1, os.cpu_count() or 1)


def _cpu_thread_budget():
    avail, req = cpu_thread_count(), os.environ.get("OMP_NUM_THREADS")
    return avail if req is None else min(avail, max(1, int(req)))


def _run_anneal(arguments, seed_arg, chunk_size, platform, label, n_traj, **kw):
    if len(arguments) != 12:
        raise ValueError(f"{label} annealing requires twelve prepared graph arrays")
    msg = "annealing chunk size must be a positive int32"
    chunk_size = int(validate_positive_int32(chunk_size, msg))
    if any(a.dtype != np.float32 for a in arguments[-2:]):
        raise TypeError(f"native {label} annealing requires float32 energy tables")
    arrays = (*arguments, seed_arg) if platform == "gpu" else arguments
    if any(isinstance(a, jax.core.Tracer) for a in arrays):
        raise TypeError(f"native {label} annealing requires eager arrays")
    if any(isinstance(a, jax.Array) and a.device.platform != platform for a in arrays):
        raise ValueError(
            f"the native {label} annealing schedule requires {label} arrays"
        )
    if platform == "cpu":
        if not isinstance(seed_arg, (int, np.integer)) or not 0 <= seed_arg < 1 << 64:
            raise ValueError("annealing seed must be an unsigned 64-bit integer")
        seed_arg = np.array([seed_arg], dtype=np.uint64).view(np.uint8).reshape(1, 8)
    else:
        max_rot = kw["max_rotamers"]
        if not isinstance(max_rot, (int, np.integer)) or not 0 <= max_rot < 1 << 30:
            raise ValueError("maximum conformer count exceeds native capacity")
        kw["max_rotamers"] = int(max_rot)
        poses = arguments[0].shape[0]
        if seed_arg.shape not in ((3, 8), (poses, 3, 8)) or seed_arg.dtype != np.uint8:
            raise TypeError("CUDA phase seeds require uint8[3,8] or uint8[poses,3,8]")
    n_traj = validate_anneal_trajectories(n_traj)
    if platform == "cpu":
        kw["threads"] = _cpu_thread_budget()
    return dlpack_anneal(
        (*arguments, seed_arg),
        platform="cuda" if platform == "gpu" else "cpu",
        chunk_size=chunk_size,
        n_trajectories=n_traj,
        **kw,
    )


def _anneal_cpu_assignments(arguments, chunk_size, rng, trajectories, *, offload=False):
    w0, w1 = rng.randint(0, 1 << 32, 2, dtype=np.uint64)
    seed = (int(w0) << 32) | int(w1)
    return anneal_cpu(
        *arguments,
        chunk_size=chunk_size,
        seed=seed,
        n_trajectories=trajectories,
        offload=offload,
    )[1]


def anneal_cpu(
    *arguments,
    chunk_size,
    seed,
    n_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
    offload=False,
):
    return _run_anneal(
        arguments,
        seed,
        chunk_size,
        "cpu",
        "CPU",
        n_trajectories,
        max_rotamers=0,
        allow_metal=offload and sys.platform == "darwin",
    )


def anneal_cuda(
    *arguments,
    chunk_size,
    phase_seeds,
    max_rotamers,
    n_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
):
    return _run_anneal(
        arguments,
        phase_seeds,
        chunk_size,
        "gpu",
        "CUDA",
        n_trajectories,
        max_rotamers=max_rotamers,
    )


@partial(jit_without_autotuning, static_argnames=("shape",))
def _gather_coordinates(coords, source, target, *, shape):
    zeros = jnp.zeros((shape[0] * shape[1], 3), coords.dtype)
    return zeros.at[target].set(coords[source]).reshape(shape)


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
        shape = self.pose.coords.shape
        if isinstance(rotamer_coords, jax.core.Tracer):
            return _gather_coordinates(
                rotamer_coords, self.source, self.target, shape=shape
            )
        if rotamer_coords.device != self.source.device:
            raise ValueError("imposition coordinates and plan must share a device")
        gathered = dlpack_gather_rows(rotamer_coords, self.source)
        return dlpack_scatter_rows(gathered, self.target, shape[0] * shape[1]).reshape(
            shape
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
    bad_assign = (
        assignments.dtype != jnp.int32
        or assignments.ndim != 3
        or assignments.shape[::2] != (p, m)
        or assignments.shape[1] < 1
    )
    if bad_assign:
        raise ValueError(
            "assignments must be int32[poses, trajectories, molten_blocks]"
        )
    if any(
        isinstance(x, jax.Array) and x.device != pose.device
        for x in (*retained.values(), assignments, rotamers.coords)
    ):
        raise ValueError("pose imposition arrays must share the pose device")
    # Transfer all discrete choices in one batch, leaving energy tables on device.
    original = (
        pose.block_type_ind,
        pose.block_coord_offset,
        pose.packed_block_types.n_atoms,
    )
    rot = (rotamers.block_type_ind_for_rot, rotamers.coord_offset_for_rot)
    kept_dev = {k: retained[k] for k in _RETAINED_KEYS}
    original, rot, choices_np, kept = jax.device_get(
        (original, rot, assignments[:, 0, :], kept_dev)
    )
    orig_types = np.asarray(original[0], np.int64)
    choices_np = np.asarray(choices_np, np.int32)
    counts_np, pose_counts = (np.asarray(kept[k], np.int64) for k in _RETAINED_KEYS[:2])
    if np.any(
        (np.arange(m) < pose_counts[:, None])
        & ((choices_np < 0) | (choices_np >= counts_np))
    ):
        raise ValueError("assignment exceeds a block's retained conformer count")
    fixed_np = read_i64(kept["fixed"]).reshape(p, b)
    rot_offs = np.asarray(kept["block_rotamer_offsets"], np.int64)
    inv_np = read_i64(kept["inverse_rotamers"]).reshape(-1)
    selected_np = select_pose_rotamers(
        orig_types,
        fixed_np,
        pose_counts,
        rot_offs,
        inv_np,
        choices_np,
        collapse=retained.get("group_collapse"),
    )
    plan_args = (orig_types, selected_np, rot[0], original[2], rot[1], original[1])
    _, types_np, offs_np, src_np, dst_np, cap, compact = plan_pose_imposition(
        *plan_args, pose.coords.shape[1], rotamers.coords.shape[0]
    )
    dev_arrs = (
        src_np.astype(np.int32),
        dst_np.astype(np.int32),
        encode_i64(selected_np),
    )
    source, target, selected_dev = jax.device_put(dev_arrs, pose.device)
    orig_np = tuple(map(np.asarray, original))
    result = build_imposition_pose(
        pose, *orig_np, types_np, offs_np, cap, compact, check_connections=True
    )
    return PoseImpositionPlan(
        result, source, target, selected_dev, rotamers.coords.shape
    )


def impose_top_rotamer_assignments(pose, rotamers, graph, assignments):
    return prepare_pose_imposition(
        pose, rotamers, graph["retained"], assignments
    ).apply(rotamers.coords)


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
    """Pack a batch using the pose device unless anneal_device is specified."""
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
    seed = _seed_value(seed)
    if verbose:
        pose_stack.coords.block_until_ready()
        started = time.perf_counter()
    args = (pose_stack, sfxn, task, seed, chunk_size, anneal_device)
    result = _pack_rotamers(*args, n_anneal_trajectories=n_anneal_trajectories)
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
    n_traj = validate_anneal_trajectories(n_anneal_trajectories)
    if isinstance(pose_stack.coords, jax.core.Tracer):
        raise TypeError("discrete packing requires eager coordinates and choices")
    if pose_stack.coords.dtype != np.float32:
        raise TypeError("native packing search requires float32 coordinates")
    device, dev_err = anneal_device, "annealing supports native CPU and CUDA devices"
    if device is None:
        device = pose_stack.device
    elif isinstance(device, str):
        if device.partition(":")[0] not in ("cpu", "cuda", "gpu"):
            raise ValueError(dev_err)
        device = resolve_device(device)
    elif not isinstance(device, jax.Device):
        raise TypeError("anneal_device must be a JAX device or a device string")
    if device.platform not in ("cpu", "gpu"):
        raise ValueError(dev_err)
    if (
        pose_stack.device.platform == "cpu"
        and sfxn.offload is False
        and device.platform != "cpu"
    ):
        raise ValueError("a non-CPU anneal_device conflicts with offload=False")
    if seed_state is None:
        seed_state = _new_seed_stream(device, seed)
    prep = task if isinstance(task, PreparedOptHTask) else None
    if prep is not None:
        task = prep.bind(pose_stack)
    else:
        task._validate_pose(pose_stack)
    if pose_stack.n_poses > (limit := packing_pose_chunk_size(pose_stack)):
        base = prep._unprepared_task if prep is not None else task
        chunks = [
            _pack_rotamers(
                pose, sfxn, ctask, seed, chunk_size, anneal_device, seed_state, n_traj
            )
            for pose, ctask in packing_chunks(pose_stack, base, limit)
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
    arguments = _annealing_arguments(graph)
    if device != pose.device:
        arguments = jax.device_put(arguments, device)
    if device.platform == "cpu":
        # A different proposal stream can change the best assignment for
        # the same seed. Preserve the existing CPU schedule unless requested.
        assignments = _anneal_cpu_assignments(
            arguments,
            chunk_size,
            seed_state,
            n_traj,
            offload=sfxn.offload is True and anneal_device is None,
        )
    else:
        seeds = cuda_phase_seeds(seed, seed_state[0])
        seed_state[0] += 1
        max_rot = int(
            np.asarray(graph["retained"]["rotamer_pose_counts"]).max(initial=0)
        )
        _, assignments = anneal_cuda(
            *arguments,
            chunk_size=chunk_size,
            phase_seeds=jax.device_put(seeds, device),
            max_rotamers=max_rot,
            n_trajectories=n_traj,
        )
    if device != pose.device:
        assignments = jax.device_put(assignments, pose.device)
    return impose_top_rotamer_assignments(pose, rotamers, graph, assignments)
