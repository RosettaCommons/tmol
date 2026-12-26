"""PyTorch rotamer packing, interaction-graph construction, annealing, and imposition."""

import contextlib
import copy
import time
from typing import TYPE_CHECKING

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.pack.rotamer._build_rotamers import build_rotamers, copy_conformer_rows
from tmol.pack.rotamer._samplers import (
    DunbrackChiSampler,
    NaChiRotamerSampler,
    OptHSampler,
    _collapse_group_energies,
    _collapse_group_rotamers,
    _construct_single_residue_kinforest,
)
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.pose.builder import PoseStackBuilder
from tmol.score._score_function import ScoreFunction
from tmol.types._attrs import ConvertAttrs
from tmol.types._tensor import TensorGroup
from tmol.types._torch import Tensor
from tmol.utility._device import (
    _check_same_device,
    _numpy_from_tensors,
    _synchronize_device,
)
from tmol_core.pack.annealing import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    validate_anneal_trajectories,
)
from tmol_core.pack.correlation import interaction_graph_inputs
from tmol_core.pack.input_completion import (
    packer_atom_mask,
    prepare_input_completion_task,
)
from tmol_core.pack.pose_imposition import (
    build_imposition_pose,
    plan_pose_imposition,
    select_pose_rotamers,
)
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.streaming import (
    block_pair_count,
    build_streaming_interaction_graph,
    rotamer_pair_bound,
    complete_table_fits_window,
    interaction_graph_chunk_size,
    packing_chunks,
    packing_pose_chunk_size,
    should_stream_interaction_graph,
)
from tmol_core.pack.task import PackerTask, SetPackerTask

if TYPE_CHECKING:
    from tmol.pack._prepared_opth import PreparedOptHTask


# ---------------------------------------------------------------------------
# Energy tables, annealing, and pose imposition
# ---------------------------------------------------------------------------


@attr.s(auto_attribs=True, frozen=True)
class PackerEnergyTables(TensorGroup, ConvertAttrs):
    """One- and two-body energy tables plus their packed rotamer indexing."""

    max_n_rotamers_per_pose: int
    chunk_size: int
    pose_n_res: Tensor[torch.int32][:]
    pose_n_rotamers: Tensor[torch.int32][:]
    pose_rotamer_offset: Tensor[torch.int32][:]
    nrotamers_for_res: Tensor[torch.int32][:, :]
    oneb_offsets: Tensor[torch.int32][:, :]
    res_for_rot: Tensor[torch.int32][:]
    neighbor_row_offsets: Tensor[torch.int64][:]
    neighbor_blocks: Tensor[torch.int32][:]
    neighbor_chunk_offset_offsets: Tensor[torch.int64][:]
    chunk_offsets: Tensor[torch.int64][:]
    energy1b: Tensor[torch.float32][:]
    energy2b: Tensor[torch.float32][:]


def _impose_top_rotamer_assignments_cuda_same_types(
    orig_pose_stack: PoseStack,
    rotamer_set: RotamerSet,
    rotamer_for_nonmolten_block: Tensor[torch.int64][:, :],
    n_molten_blocks_per_pose: Tensor[torch.int64][:],
    bc_rot_offset_for_molten_block: Tensor[torch.int64][:, :],
    bc_rot_to_orig_rot: Tensor[torch.int64][:],
    bc_assignment: Tensor[torch.int32][:, :, :],
):
    """Device-resident imposition fast path when block types are unchanged."""
    pbt, device = orig_pose_stack.packed_block_types, orig_pose_stack.device
    orig_types = orig_pose_stack.block_type_ind64
    n_poses, n_blocks = orig_types.shape
    max_molten = bc_assignment.shape[2]
    capacity = int(orig_pose_stack.max_n_pose_atoms)
    i32_max = 2147483647
    if (
        device.type != "cuda"
        or rotamer_set.coords.device != device
        or rotamer_for_nonmolten_block.device != device
        or n_molten_blocks_per_pose.device != device
        or bc_rot_offset_for_molten_block.device != device
        or bc_rot_to_orig_rot.device != device
        or rotamer_set.block_type_ind_for_rot.device != device
        or rotamer_set.coord_offset_for_rot.device != device
        or rotamer_for_nonmolten_block.shape != (n_poses, n_blocks)
        or n_molten_blocks_per_pose.shape != (n_poses,)
        or bc_assignment.shape[0] != n_poses
        or bc_rot_offset_for_molten_block.shape != (n_poses, max_molten)
        or capacity < 0
        or capacity > i32_max
        or n_poses * capacity > i32_max
    ):
        return None

    real = orig_types >= 0
    flags = real & (rotamer_for_nonmolten_block == -1)
    limit = int(bc_rot_to_orig_rot.shape[0])
    n_rots = int(rotamer_set.block_type_ind_for_rot.shape[0])
    n_coords = int(rotamer_set.coords.shape[0])

    ok = (
        (flags.sum(dim=1) == n_molten_blocks_per_pose).all()
        & (n_molten_blocks_per_pose <= max_molten).all()
        & (orig_types >= -1).all()
    )
    if max_molten > 0:
        choices = bc_assignment[:, 0, :].to(device=device, dtype=torch.int64)
        molten = (flags.to(torch.int64).cumsum(dim=1) - 1).clamp(0, max_molten - 1)
        choice = choices.gather(1, molten)
        offset = bc_rot_offset_for_molten_block.gather(1, molten)
        molten_ok = (
            (
                (offset >= 0)
                & (offset < limit)
                & (choice >= 0)
                & (choice < (limit - offset))
            )
            | ~flags
        ).all()
        if limit > 0:
            idx = (offset + choice).clamp(0, limit - 1)
            selected = torch.where(
                flags, bc_rot_to_orig_rot[idx], rotamer_for_nonmolten_block
            )
        else:
            selected = rotamer_for_nonmolten_block
        ok = ok & molten_ok
    else:
        selected = rotamer_for_nonmolten_block
        ok = ok & (~flags).all()

    rot_ok = (((selected >= 0) & (selected < n_rots)) | ~real).all()
    if n_rots > 0:
        safe_sel = selected.clamp(0, n_rots - 1)
        sel_types = torch.where(
            real,
            rotamer_set.block_type_ind_for_rot[safe_sel].to(torch.int64),
            orig_types,
        )
        src_off_2d = rotamer_set.coord_offset_for_rot[safe_sel].to(torch.int64)
    else:
        sel_types = orig_types
        src_off_2d = torch.zeros_like(orig_types)

    same_types = (sel_types == orig_types).all()
    counts_2d = torch.where(
        real,
        pbt.n_atoms[orig_types.clamp(min=0)].to(torch.int64),
        torch.zeros_like(orig_types),
    )
    dst_off_2d = orig_pose_stack.block_coord_offset64
    bounds_ok = (
        (
            (counts_2d >= 0)
            & (src_off_2d >= 0)
            & (src_off_2d + counts_2d <= n_coords)
            & (
                (counts_2d == 0)
                | (
                    (dst_off_2d >= 0)
                    & (dst_off_2d <= capacity)
                    & (counts_2d <= capacity - dst_off_2d)
                )
            )
        )
        | ~real
    ).all()

    flat_counts = counts_2d.reshape(-1)
    ends = flat_counts.cumsum(0)
    total_atoms = ends[-1] if ends.numel() > 0 else flat_counts.new_zeros(())
    total_ok = total_atoms <= i32_max

    fast_ok_int, n_rows = (
        torch.stack(
            (
                (ok & rot_ok & same_types & bounds_ok & total_ok).to(torch.int64),
                total_atoms,
            )
        )
        .cpu()
        .tolist()
    )
    if not fast_ok_int:
        return None

    new_coords = torch.zeros(
        (n_poses * capacity, 3), dtype=orig_pose_stack.coords.dtype, device=device
    )
    if n_rows > 0:
        from tmol.pack.rotamer._build_rotamers import _CopyConformerRows
        from tmol.pack.rotamer._conformer_compiled import (
            copy_conformer_rows as native_copy,
        )

        pose_base = (
            torch.arange(n_poses, dtype=torch.int64, device=device).unsqueeze(1)
            * capacity
        )
        target_offsets = (pose_base + dst_off_2d).reshape(-1).contiguous()
        source_offsets = src_off_2d.reshape(-1).contiguous()
        packed_offsets = torch.cat((ends.new_zeros(1), ends))
        src_coords = rotamer_set.coords.to(new_coords.dtype).contiguous()
        if torch.is_grad_enabled() and src_coords.requires_grad:
            _CopyConformerRows.apply(
                source_offsets,
                target_offsets,
                packed_offsets,
                src_coords,
                new_coords,
                n_rows,
                0,
            )
        else:
            native_copy(
                source_offsets,
                target_offsets,
                packed_offsets,
                src_coords,
                new_coords,
                n_rows,
                0,
            )
    return orig_pose_stack.replace(coords=new_coords.view(n_poses, capacity, 3))


def _impose_top_rotamer_assignments(
    orig_pose_stack: PoseStack,
    rotamer_set: RotamerSet,
    rotamer_for_nonmolten_block: Tensor[torch.int64][:, :],
    n_molten_blocks_per_pose: Tensor[torch.int64][:],
    bc_rot_offset_for_molten_block: Tensor[torch.int64][:, :],
    bc_rot_to_orig_rot: Tensor[torch.int64][:],
    bc_assignment: Tensor[torch.int32][:, :, :],
    collapse=None,
):
    if collapse is None and orig_pose_stack.device.type == "cuda":
        fast_pose = _impose_top_rotamer_assignments_cuda_same_types(
            orig_pose_stack,
            rotamer_set,
            rotamer_for_nonmolten_block,
            n_molten_blocks_per_pose,
            bc_rot_offset_for_molten_block,
            bc_rot_to_orig_rot,
            bc_assignment,
        )
        if fast_pose is not None:
            return fast_pose

    pbt, device = orig_pose_stack.packed_block_types, orig_pose_stack.device
    n_poses = orig_pose_stack.n_poses
    (
        orig_types_np,
        orig_offsets_np,
        n_atoms_np,
        nonmolten,
        n_molten,
        molten_offsets,
        rot_to_orig,
        assignment,
        rot_types,
        rot_offsets,
    ) = _numpy_from_tensors(
        orig_pose_stack.block_type_ind64,
        orig_pose_stack.block_coord_offset,
        pbt.n_atoms,
        rotamer_for_nonmolten_block,
        n_molten_blocks_per_pose,
        bc_rot_offset_for_molten_block,
        bc_rot_to_orig_rot,
        bc_assignment[:, 0, :],
        rotamer_set.block_type_ind_for_rot,
        rotamer_set.coord_offset_for_rot,
    )
    selected = select_pose_rotamers(
        orig_types_np,
        nonmolten,
        n_molten,
        molten_offsets,
        rot_to_orig,
        assignment,
        collapse=collapse,
    )
    _, types_np, offsets_np, src_np, dst_np, capacity, changed = plan_pose_imposition(
        orig_types_np,
        selected,
        rot_types,
        n_atoms_np,
        rot_offsets,
        orig_offsets_np,
        orig_pose_stack.max_n_pose_atoms,
        rotamer_set.coords.shape[0],
    )
    new_coords = torch.zeros(
        (n_poses * capacity, 3), dtype=orig_pose_stack.coords.dtype, device=device
    )
    dst = torch.from_numpy(dst_np).to(device, non_blocking=True)
    src = torch.from_numpy(src_np).to(device, non_blocking=True)
    new_coords[dst] = rotamer_set.coords[src].to(new_coords.dtype)
    return build_imposition_pose(
        orig_pose_stack,
        orig_types_np,
        orig_offsets_np,
        n_atoms_np,
        types_np,
        offsets_np,
        capacity,
        changed,
        coords=new_coords.view(n_poses, capacity, 3),
    )


# ---------------------------------------------------------------------------
# Missing-sidechain completion
# ---------------------------------------------------------------------------


def _atoms_placed_by_samplers(rt: RefinedResidueType, samplers) -> numpy.ndarray:
    return packer_atom_mask(rt, samplers, _construct_single_residue_kinforest)


def _build_missing_sidechains(
    pose_stack: PoseStack,
    sfxn: ScoreFunction,
    dunbrack_sampler: DunbrackChiSampler,
    block_has_missing_atoms: Tensor[torch.bool][:, :],
    optimize_hydrogens: bool = True,
    na_sampler: NaChiRotamerSampler | None = None,
    has_missing_atoms: bool | None = None,
    seed: int | None = None,
    flip_NHQ: bool = True,
) -> PoseStack:
    assert block_has_missing_atoms.device == pose_stack.device
    if has_missing_atoms is None:
        has_missing_atoms = bool(torch.any(block_has_missing_atoms))
    task = prepare_input_completion_task(
        pose_stack,
        block_has_missing_atoms,
        dunbrack=dunbrack_sampler,
        opth=None if not optimize_hydrogens else OptHSampler(flip_NHQ=flip_NHQ),
        nucleic_acid=na_sampler,
        has_missing_atoms=has_missing_atoms,
    )
    if not torch.is_grad_enabled() or not pose_stack.coords.requires_grad:
        return pack_rotamers(pose_stack, sfxn, task, verbose=False, seed=seed)
    with torch.no_grad():
        result = pack_rotamers(pose_stack, sfxn, task, verbose=False, seed=seed)
    frozen = task.is_real_block & ~task.per_block_is_block_type_allowed.any(dim=-1)
    pose, block = torch.nonzero(frozen, as_tuple=True)
    types = pose_stack.block_type_ind64[pose, block]
    coords = result.coords.clone()
    copy_conformer_rows(
        pose_stack.packed_block_types.n_atoms[types].long(),
        pose_stack.block_coord_offset64[pose, block]
        + pose * pose_stack.max_n_pose_atoms,
        result.block_coord_offset64[pose, block] + pose * result.max_n_pose_atoms,
        pose_stack.coords.reshape(-1, 3),
        coords.reshape(-1, 3),
    )
    result = copy.copy(result)
    result.coords = coords
    return result


# ---------------------------------------------------------------------------
# Main packing driver, chunking, interaction-graph construction & streaming
# ---------------------------------------------------------------------------


def pack_rotamers(
    pose_stack: PoseStack,
    sfxn: ScoreFunction,
    task: "PackerTask | PreparedOptHTask",
    seed: int | None = None,
    anneal_device: torch.device | str | None = None,
    n_anneal_trajectories: int = DEFAULT_ANNEAL_TRAJECTORIES,
    *,
    verbose: bool = False,
) -> PoseStack:
    """Return a new pose stack with the best rotamer assignment found per pose.

    The task selects which positions, residue types and conformers to try.
    Call ``task.restrict_to_repacking()`` to keep the sequence. For repeated
    hydrogen optimization on the same topology, pass a ``PreparedOptHTask``.

    Use ``seed`` to seed this call without advancing the global Torch generator.
    ``anneal_device`` selects where to search the energy tables. CPU poses use
    Metal when offload is enabled. ``n_anneal_trajectories`` must be at least
    four and controls the parallel annealer.
    """
    _check_same_device(("pose_stack", pose_stack), ("sfxn", sfxn), ("task", task))
    if pose_stack.n_poses == 0:
        validate_anneal_trajectories(n_anneal_trajectories)
        return pose_stack.clone()
    if seed is not None:
        cuda = pose_stack.device.type == "cuda"
        with torch.random.fork_rng(devices=[pose_stack.device] if cuda else []):
            torch.random.default_generator.manual_seed(seed)
            if cuda:
                with torch.cuda.device(pose_stack.device):
                    torch.cuda.manual_seed(seed)
            return pack_rotamers(
                pose_stack,
                sfxn,
                task,
                verbose=verbose,
                anneal_device=anneal_device,
                n_anneal_trajectories=n_anneal_trajectories,
            )

    from tmol.pack._prepared_opth import PreparedOptHTask

    prepared_task = task if isinstance(task, PreparedOptHTask) else None
    bound_task = prepared_task.bind(pose_stack) if prepared_task is not None else None
    max_poses_per_chunk = packing_pose_chunk_size(pose_stack)
    if pose_stack.n_poses > max_poses_per_chunk:
        if prepared_task is not None:
            task = prepared_task._unprepared_task
        packed_chunks = [
            pack_rotamers(
                pose,
                sfxn,
                chunk_task,
                verbose=verbose,
                anneal_device=anneal_device,
                n_anneal_trajectories=n_anneal_trajectories,
            )
            for pose, chunk_task in packing_chunks(
                pose_stack, task, max_poses_per_chunk
            )
        ]
        return _in_caller_dtype(
            PoseStackBuilder.from_poses(packed_chunks, device=pose_stack.device),
            pose_stack,
        )

    if verbose:
        _synchronize_device(pose_stack.device)
    t0 = time.perf_counter()
    concrete = (
        bound_task if bound_task is not None else SetPackerTask.from_packer_task(task)
    )
    pose_stack, rotamer_set = build_rotamers(
        pose_stack,
        concrete,
        pose_stack.packed_block_types.chem_db,
        _annotation_plan=prepared_task,
    )
    if verbose:
        _synchronize_device(pose_stack.device)
    t1 = time.perf_counter()
    stream_ig = _should_stream_interaction_graph(pose_stack, rotamer_set, concrete)
    (
        energy_tables,
        rot_nonmolten,
        n_molten,
        bc_off,
        bc_to_orig,
        collapse,
        _bg_bg,
        t2,
        t3,
    ) = _calculate_packer_energies(
        pose_stack, sfxn, rotamer_set, concrete, verbose=verbose, stream_ig=stream_ig
    )
    if verbose:
        _synchronize_device(pose_stack.device)
    t4 = time.perf_counter()
    _, assignments = _anneal_on(
        energy_tables, anneal_device, pose_stack.device, n_anneal_trajectories
    )
    if verbose:
        _synchronize_device(pose_stack.device)
    t5 = time.perf_counter()
    with torch.no_grad() if stream_ig else contextlib.nullcontext():
        new_pose = _impose_top_rotamer_assignments(
            pose_stack,
            rotamer_set,
            rot_nonmolten,
            n_molten,
            bc_off,
            bc_to_orig,
            assignments,
            collapse=collapse,
        )
    if verbose:
        _synchronize_device(pose_stack.device)
        t6 = time.perf_counter()
        print(
            f"pack_rotamers {t6 - t0: .2f}"
            f" build rots: {t1 - t0: .2f} calcRPEs: {t2 - t1: .2f}"
            f" build IG: {t3 - t2: .2f} build IG part2: {t4 - t3: .2f}"
            f" run SA: {t5 - t4: .2f} pose ctor: {t6 - t5: .2f}"
        )
    return _in_caller_dtype(new_pose, pose_stack)


def _in_caller_dtype(packed: PoseStack, original: PoseStack) -> PoseStack:
    if packed.coords.dtype == original.coords.dtype:
        return packed
    return attr.evolve(packed, coords=packed.coords.to(original.coords.dtype))


def _anneal_on(energy_tables, anneal_device, pose_device, n_trajectories):
    if anneal_device is None and pose_device.type == "cpu":
        from tmol.score._mps_offload import mps_offload_enabled

        if mps_offload_enabled():
            anneal_device = "mps"
    from tmol.pack.compiled._compiled import _bridge

    maximum, width, *arrays = attr.astuple(energy_tables, recurse=False)
    if anneal_device is not None:
        arrays = [t.to(anneal_device) for t in arrays]
    scores, assignments = _bridge.pack_anneal(
        maximum, width, validate_anneal_trajectories(n_trajectories), arrays
    )
    if anneal_device is None:
        return scores, assignments
    return scores.to(pose_device), assignments.to(pose_device)


def _should_stream_interaction_graph(pose_stack, rotamer_set, task) -> bool:
    if not should_stream_interaction_graph(
        pose_stack.device.type, rotamer_set.correlated_groups, task.bump_check
    ):
        return False
    from tmol.score import _score_function

    block_pairs = block_pair_count(*rotamer_set.n_rots_for_block.shape)
    counts = rotamer_set.n_rots_for_pose
    pair_bound = rotamer_pair_bound(
        [rotamer_set.max_n_rots_per_pose]
        if counts.numel() == 1
        else counts.cpu().tolist()
    )
    score_bound = pair_bound * 3
    return not complete_table_fits_window(
        block_pairs,
        score_bound,
        score_bound * 16,
        rotamer_set.coords.element_size(),
        block_pair_window=_score_function._PACK_ROTAMER_BLOCK_PAIR_WINDOW,
        score_window=_score_function._PACK_FUSED_ROTAMER_SCORE_WINDOW,
    )


def _complete_graph_entries(pose_stack, rotamers, scorer, bump_check):
    """Return indices, values, unique prefix length and optional group mapping."""
    coords = rotamers.coords
    groups = rotamers.correlated_groups
    if not groups and not hasattr(scorer, "unique_prefix_nnz"):
        with torch.no_grad() if not bump_check else contextlib.nullcontext():
            indices, values = scorer.forward_sparse_entries(coords)
        return indices, values, -1 if pose_stack.device.type == "cuda" else 0, None

    # Use a known distinct prefix directly. Only the duplicate tail needs
    # serial accumulation when the CPU builds an offloaded graph.
    if not groups and hasattr(scorer, "unique_prefix_nnz"):
        indices, values = scorer.forward_sparse_entries(coords)
        if scorer.unique_prefix_nnz is not None:
            return indices, values, scorer.unique_prefix_nnz, None
        energies = torch.sparse_coo_tensor(
            indices, values, scorer.shape, device=values.device
        )
    else:
        energies = scorer(coords)
    collapse = None
    if groups:
        grouped = _collapse_group_rotamers(pose_stack, rotamers, groups)
        if grouped is not None:
            collapse = grouped[0]
            energies = _collapse_group_energies(energies, *grouped)
    energies = energies.coalesce()
    return energies.indices().to(torch.int32), energies.values(), -1, collapse


def _calculate_packer_energies(
    pose_stack, sfxn, rotamer_set, task, verbose=False, *, stream_ig=None
):
    from tmol.pack.compiled._compiled import _annealing_inputs, _build_interaction_graph

    rsm = sfxn.render_rotamer_scoring_module(pose_stack, rotamer_set)
    if stream_ig is None:
        stream_ig = _should_stream_interaction_graph(pose_stack, rotamer_set, task)
    collapse = device_entries = None
    if not stream_ig:
        if (
            hasattr(rsm, "forward_device_entries")
            and not rotamer_set.correlated_groups
            and not task.bump_check
            and pose_stack.device.type != "cuda"
        ):
            device_entries = rsm.forward_device_entries(rotamer_set.coords)
        else:
            energy_indices, energy_values, n_unique, collapse = _complete_graph_entries(
                pose_stack, rotamer_set, rsm, task.bump_check
            )

    if verbose:
        _synchronize_device(pose_stack.device)
    t2 = time.perf_counter()
    chunk_size = interaction_graph_chunk_size(pose_stack.device.type)
    graph_inputs = interaction_graph_inputs(rotamer_set, collapse)
    if stream_ig:
        graph_result = _build_streaming_interaction_graph(
            rsm, rotamer_set.coords, chunk_size, graph_inputs
        )
    elif device_entries is not None:
        graph_result = _build_device_interaction_graph(
            device_entries, chunk_size, graph_inputs
        )
    else:
        graph_result = _build_interaction_graph(
            task.bump_check,
            chunk_size,
            graph_inputs,
            energy_indices,
            energy_values,
            n_unique,
        )
    maximum, arrays = _annealing_inputs(graph_result)
    rot_nonmolten, bc_to_orig, bg_bg = graph_result[7:10]
    tables = PackerEnergyTables(maximum, chunk_size, *arrays)
    if verbose:
        _synchronize_device(pose_stack.device)
    t3 = time.perf_counter()

    return (
        tables,
        rot_nonmolten,
        graph_result[1],
        graph_result[5],
        bc_to_orig,
        collapse,
        bg_bg,
        t2,
        t3,
    )


class _DeviceSplitGraphExecution:
    def __init__(self, compiled, device):
        self._compiled, self._device, self._cached = compiled, device, {}

    def _up(self, value):
        if not isinstance(value, torch.Tensor):
            return value
        cached = self._cached.get(id(value))
        if cached is None:
            cached = (value, value.to(self._device))
            self._cached[id(value)] = cached
        return cached[1]

    def __getattr__(self, name):
        return getattr(self._compiled, name)

    def _note_interaction_graph_topology(self, *args):
        return self._compiled._note_interaction_graph_topology(
            self._up(args[0]), self._up(args[1]), args[2].to(self._device), *args[3:]
        )

    def _finalize_interaction_graph_topology(self, chunk, n_bc, adj, empty):
        return self._compiled._finalize_interaction_graph_topology(
            chunk, n_bc, adj.cpu(), empty
        )

    def _note_interaction_graph_chunk_topology(self, chunk, *args):
        return self._compiled._note_interaction_graph_chunk_topology(
            chunk, *(self._up(x) for x in args[:7]), args[7].to(self._device), *args[8:]
        )

    def _finalize_interaction_graph_chunk_topology(self, *args):
        return self._compiled._finalize_interaction_graph_chunk_topology(
            *args[:6], args[6].cpu(), *args[7:]
        )

    def _accumulate_interaction_graph_entries(self, chunk, indices, values, *args):
        return self._compiled._accumulate_interaction_graph_entries(
            chunk,
            indices,
            values,
            *(self._up(x) for x in args[:-3]),
            *(x.to(self._device) for x in args[-3:]),
        )


@torch.no_grad()
def _build_device_interaction_graph(entries, chunk_size, graph_inputs):
    from tmol.pack.compiled import _compiled as compiled

    device = entries[0][1].device if entries else torch.device("cpu")
    base = list(
        build_streaming_interaction_graph(
            lambda topology_only=False: ((None, idx, val) for idx, val in entries),
            graph_inputs,
            chunk_size,
            torch.empty((3, 0), dtype=torch.int32),
            torch.empty(0, dtype=torch.float32),
            _DeviceSplitGraphExecution(compiled, device),
        )
    )
    base[9] = base[9].cpu()
    return tuple(base)


@torch.no_grad()
def _build_streaming_interaction_graph(
    rotamer_scoring_module, coords, chunk_size, graph_inputs
):
    from tmol.pack.compiled import _compiled as compiled

    execution = compiled
    if coords.device.type == "cuda":

        class _WideAccumulation:
            __getattr__ = staticmethod(lambda name: getattr(compiled, name))
            _cast_for_accumulation = staticmethod(lambda x: x.to(torch.float64))
            _finalize_accumulation = staticmethod(lambda x: x.float())

        execution = _WideAccumulation()

    return build_streaming_interaction_graph(
        lambda *, topology_only: rotamer_scoring_module._iter_weighted_sparse_entries(
            coords, retain_shared_dispatch=False, topology_only=topology_only
        ),
        graph_inputs,
        chunk_size,
        torch.empty((3, 0), dtype=torch.int32, device=coords.device),
        torch.empty(0, dtype=torch.float32, device=coords.device),
        execution,
    )
