"""PyTorch rotamer packing, interaction-graph construction, annealing, and imposition."""

import contextlib
import time
from typing import TYPE_CHECKING

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.pack.rotamer._build_rotamers import (
    _CopyConformerRows,
    _dispatch_inplace,
    build_rotamers,
    copy_conformer_rows,
)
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
    resolve_device,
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


def _stamp(device: torch.device, verbose: bool) -> float:
    if not verbose:
        return 0.0
    _synchronize_device(device)
    return time.perf_counter()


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
    capacity, i32_max = int(orig_pose_stack.max_n_pose_atoms), 2147483647
    same_dev = (
        rotamer_set.coords,
        rotamer_set.block_type_ind_for_rot,
        rotamer_set.coord_offset_for_rot,
        rotamer_for_nonmolten_block,
        n_molten_blocks_per_pose,
        bc_rot_offset_for_molten_block,
        bc_rot_to_orig_rot,
    )
    if (
        device.type != "cuda"
        or bc_assignment.ndim != 3
        or bc_assignment.shape[0] != n_poses
        or bc_assignment.shape[1] == 0
        or rotamer_for_nonmolten_block.shape != (n_poses, n_blocks)
        or n_molten_blocks_per_pose.shape != (n_poses,)
        or bc_rot_offset_for_molten_block.shape != (n_poses, bc_assignment.shape[2])
        or not 0 <= capacity <= i32_max
        or n_poses * capacity > i32_max
        or any(t.device != device for t in same_dev)
    ):
        return None

    max_molten = bc_assignment.shape[2]
    real = orig_types >= 0
    flags = real & (rotamer_for_nonmolten_block == -1)
    limit = int(bc_rot_to_orig_rot.shape[0])
    n_rots = int(rotamer_set.block_type_ind_for_rot.shape[0])
    n_coords = int(rotamer_set.coords.shape[0])

    bad = orig_types < -1
    if max_molten > 0 and n_blocks > 0:
        molten_scan = flags.to(torch.int64).cumsum(dim=1)
        molten_totals = molten_scan[:, -1]
        molten = (molten_scan - 1).clamp(0, max_molten - 1)
        choice = (
            bc_assignment[:, 0, :]
            .to(device=device, dtype=torch.int64)
            .gather(1, molten)
        )
        offset = bc_rot_offset_for_molten_block.gather(1, molten)
        bad |= flags & ((offset < 0) | (choice < 0) | (choice >= limit - offset))
        selected = (
            torch.where(
                flags,
                bc_rot_to_orig_rot[(offset + choice).clamp(0, limit - 1)],
                rotamer_for_nonmolten_block,
            )
            if limit > 0
            else rotamer_for_nonmolten_block
        )
    else:
        molten_totals = flags.sum(dim=1)
        selected = rotamer_for_nonmolten_block
        bad |= flags

    pose_ok = (molten_totals == n_molten_blocks_per_pose) & (
        n_molten_blocks_per_pose <= max_molten
    )
    bad |= real & ((selected < 0) | (selected >= n_rots))
    if n_rots > 0:
        safe_sel = selected.clamp(0, n_rots - 1)
        bad |= real & (rotamer_set.block_type_ind_for_rot[safe_sel] != orig_types)
        src_off_2d = rotamer_set.coord_offset_for_rot[safe_sel].to(torch.int64)
    else:
        src_off_2d = torch.zeros_like(orig_types)

    counts_2d = pbt.n_atoms[orig_types.clamp_min(0)].to(torch.int64) * real
    dst_off_2d = orig_pose_stack.block_coord_offset64
    bad |= real & (
        (counts_2d < 0) | (src_off_2d < 0) | (src_off_2d > n_coords - counts_2d)
    )
    bad |= (counts_2d > 0) & ((dst_off_2d < 0) | (dst_off_2d > capacity - counts_2d))

    flat_counts = counts_2d.reshape(-1)
    packed_offsets = flat_counts.new_empty(flat_counts.numel() + 1)
    packed_offsets[:1].zero_()
    if flat_counts.numel() > 0:
        torch.cumsum(flat_counts, 0, out=packed_offsets[1:])
    pose_all, has_bad, n_rows = (
        torch.stack((pose_ok.all(), bad.any(), packed_offsets[-1])).cpu().tolist()
    )
    if not pose_all or has_bad or n_rows > i32_max:
        return None

    new_coords = torch.zeros(
        (n_poses * capacity, 3), dtype=orig_pose_stack.coords.dtype, device=device
    )
    if n_rows > 0:
        from tmol.pack.rotamer._conformer_compiled import (
            copy_conformer_rows as native_copy,
        )

        target_offsets = dst_off_2d
        if n_poses > 1:
            target_offsets = (
                torch.arange(n_poses, dtype=torch.int64, device=device)[:, None]
                * capacity
                + dst_off_2d
            )
        src_coords = rotamer_set.coords.to(new_coords.dtype).contiguous()
        _dispatch_inplace(
            native_copy,
            _CopyConformerRows,
            (src_coords,),
            src_off_2d.reshape(-1).contiguous(),
            target_offsets.reshape(-1).contiguous(),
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
        *sel_args,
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
    selected = select_pose_rotamers(orig_types_np, *sel_args, collapse=collapse)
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
    return attr.evolve(result, coords=coords)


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
    n_anneal_trajectories = validate_anneal_trajectories(n_anneal_trajectories)
    if pose_stack.n_poses == 0:
        return pose_stack.clone()
    if seed is not None:
        devs = (
            pose_stack.device,
            resolve_device(anneal_device) if anneal_device is not None else None,
        )
        cuda_devices = list(dict.fromkeys(d for d in devs if d and d.type == "cuda"))
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(seed)
            for cuda_dev in cuda_devices:
                with torch.cuda.device(cuda_dev):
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

    t0 = _stamp(pose_stack.device, verbose)
    concrete = (
        bound_task if bound_task is not None else SetPackerTask.from_packer_task(task)
    )
    pose_stack, rotamer_set = build_rotamers(
        pose_stack,
        concrete,
        pose_stack.packed_block_types.chem_db,
        _annotation_plan=prepared_task,
    )
    t1 = _stamp(pose_stack.device, verbose)
    stream_ig = _should_stream_interaction_graph(pose_stack, rotamer_set, concrete)
    energy_tables, rot_nonmolten, n_molten, bc_off, bc_to_orig, collapse, _, t2, t3 = (
        _calculate_packer_energies(
            pose_stack,
            sfxn,
            rotamer_set,
            concrete,
            verbose=verbose,
            stream_ig=stream_ig,
        )
    )
    t4 = _stamp(pose_stack.device, verbose)
    _, assignments = _anneal_on(
        energy_tables, anneal_device, pose_stack.device, n_anneal_trajectories
    )
    t5 = _stamp(pose_stack.device, verbose)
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
        t6 = _stamp(pose_stack.device, True)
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
    elem_size = rotamer_set.coords.element_size()

    def fits(pair_bound: int) -> bool:
        score_bound = pair_bound * 3
        return complete_table_fits_window(
            block_pairs,
            score_bound,
            score_bound * 16,
            elem_size,
            block_pair_window=_score_function._PACK_ROTAMER_BLOCK_PAIR_WINDOW,
            score_window=_score_function._PACK_FUSED_ROTAMER_SCORE_WINDOW,
        )

    counts = rotamer_set.n_rots_for_pose
    n_poses, max_rots = counts.numel(), int(rotamer_set.max_n_rots_per_pose)
    if n_poses <= 1 or max_rots <= 0:
        return not fits(max_rots * (max_rots + 1) // 2 if n_poses == 1 else 0)
    # Convexity bounds avoid a CUDA sync unless a ragged batch straddles the window.
    total = int(rotamer_set.pose_for_rot.shape[0])
    if max_rots <= total <= n_poses * max_rots:
        q, r = divmod(total - max_rots, n_poses - 1)
        k, rem = divmod(total, max_rots)
        tri = max_rots * (max_rots + 1) // 2
        lo = tri + (n_poses - 1 - r) * (q * (q + 1) // 2) + r * ((q + 1) * (q + 2) // 2)
        if fits(k * tri + rem * (rem + 1) // 2):
            return False
        if not fits(lo):
            return True
    return not fits(rotamer_pair_bound(counts.cpu().tolist()))


def _complete_graph_entries(pose_stack, rotamers, scorer, bump_check):
    """Return indices, values, unique prefix length and optional group mapping."""
    coords = rotamers.coords
    groups = rotamers.correlated_groups
    if not groups:
        if not hasattr(scorer, "unique_prefix_nnz"):
            with torch.no_grad() if not bump_check else contextlib.nullcontext():
                indices, values = scorer.forward_sparse_entries(coords)
            return indices, values, -1 if pose_stack.device.type == "cuda" else 0, None
        # Use a known distinct prefix directly; only the duplicate tail needs
        # serial accumulation when the CPU builds an offloaded graph.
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

    t2 = _stamp(pose_stack.device, verbose)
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
    t3 = _stamp(pose_stack.device, verbose)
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
        if (cached := self._cached.get(id(value))) is None:
            self._cached[id(value)] = cached = (value, value.to(self._device))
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
    base = build_streaming_interaction_graph(
        lambda topology_only=False: ((None, idx, val) for idx, val in entries),
        graph_inputs,
        chunk_size,
        torch.empty((3, 0), dtype=torch.int32),
        torch.empty(0, dtype=torch.float32),
        _DeviceSplitGraphExecution(compiled, device),
    )
    return (*base[:9], base[9].cpu(), *base[10:])


class _WideAccumulation:
    def __init__(self, compiled):
        self._compiled = compiled

    def __getattr__(self, name):
        return getattr(self._compiled, name)

    _cast_for_accumulation = staticmethod(lambda x: x.to(torch.float64))
    _finalize_accumulation = staticmethod(lambda x: x.float())


@torch.no_grad()
def _build_streaming_interaction_graph(
    rotamer_scoring_module, coords, chunk_size, graph_inputs
):
    from tmol.pack.compiled import _compiled as compiled

    execution = (
        _WideAccumulation(compiled) if coords.device.type == "cuda" else compiled
    )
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
