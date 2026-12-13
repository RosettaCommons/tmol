"""PyTorch rotamer packing, interaction-graph construction, annealing, and imposition."""

import contextlib
import copy
import os
import time
from typing import TYPE_CHECKING

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.pack.rotamer._build_rotamers import build_rotamers, copy_conformer_rows
from tmol.pack.rotamer._samplers import (
    DunbrackChiSampler,
    FixedAAChiSampler,
    NaChiRotamerSampler,
    OptHSampler,
    _bfs_sidechain_atoms,
    _collapse_group_energies,
    _collapse_group_rotamers,
    _construct_single_residue_kinforest,
    _write_group_members,
)
from tmol.pose._pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY
from tmol.pose._pose_stack import PoseStack
from tmol.pose._pose_stack_builder import PoseStackBuilder
from tmol.score._score_function import ScoreFunction
from tmol.types._attrs import ConvertAttrs
from tmol.types._tensor import TensorGroup
from tmol.types._torch import Tensor
from tmol.utility._device import _check_same_device, _synchronize_device
from tmol_core.pack.annealing import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    validate_anneal_trajectories,
)
from tmol_core.pack.input_completion import prepare_input_completion_task
from tmol_core.pack.pose_imposition import (
    impose_pdb_atom_metadata,
    plan_pose_imposition,
    select_pose_rotamers,
    validate_constraint_identities,
)
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.streaming import (
    PACKER_TASK_POSE_TENSORS as _PACKER_TASK_POSE_TENSORS,
    build_streaming_interaction_graph,
    complete_table_fits_window,
    interaction_graph_chunk_size,
    packing_pose_chunk_size,
    should_stream_interaction_graph,
)
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask

if TYPE_CHECKING:
    from tmol.pack._prepared_opth import PreparedOptHTask


# ---------------------------------------------------------------------------
# Energy tables, annealing, and pose imposition
# ---------------------------------------------------------------------------


@attr.s(auto_attribs=True, frozen=True)
class PackerEnergyTables(TensorGroup, ConvertAttrs):
    """One- and two-body energy tables plus their packed rotamer indexing."""

    max_n_rotamers_per_pose: int
    pose_n_res: Tensor[torch.int32][:]
    pose_n_rotamers: Tensor[torch.int32][:]
    pose_rotamer_offset: Tensor[torch.int32][:]
    nrotamers_for_res: Tensor[torch.int32][:, :]
    oneb_offsets: Tensor[torch.int32][:, :]
    res_for_rot: Tensor[torch.int32][:]
    chunk_size: int
    neighbor_row_offsets: Tensor[torch.int64][:]
    neighbor_blocks: Tensor[torch.int32][:]
    neighbor_chunk_offset_offsets: Tensor[torch.int64][:]
    chunk_offsets: Tensor[torch.int64][:]
    energy1b: Tensor[torch.float32][:]
    energy2b: Tensor[torch.float32][:]


def _run_simulated_annealing(
    energy_tables: PackerEnergyTables,
    n_trajectories: int = DEFAULT_ANNEAL_TRAJECTORIES,
) -> tuple[Tensor[torch.float32][:, :], Tensor[torch.int32][:, :, :]]:
    from tmol.pack.compiled._compiled import _pack_anneal

    return _pack_anneal(
        energy_tables.max_n_rotamers_per_pose,
        energy_tables.pose_n_res,
        energy_tables.pose_n_rotamers,
        energy_tables.pose_rotamer_offset,
        energy_tables.nrotamers_for_res,
        energy_tables.oneb_offsets,
        energy_tables.res_for_rot,
        energy_tables.chunk_size,
        energy_tables.neighbor_row_offsets,
        energy_tables.neighbor_blocks,
        energy_tables.neighbor_chunk_offset_offsets,
        energy_tables.chunk_offsets,
        energy_tables.energy1b,
        energy_tables.energy2b,
        validate_anneal_trajectories(n_trajectories),
    )


def _chosen_rotamer_for_block(
    orig_pose_stack,
    rotamer_for_nonmolten_block,
    n_molten_blocks_per_pose,
    bc_rot_offset_for_molten_block,
    bc_rot_to_orig_rot,
    bc_assignment,
):
    selected, errors = select_pose_rotamers(
        orig_pose_stack.block_type_ind64.cpu().numpy(),
        rotamer_for_nonmolten_block.cpu().numpy(),
        n_molten_blocks_per_pose.cpu().numpy(),
        bc_rot_offset_for_molten_block.cpu().numpy(),
        bc_rot_to_orig_rot.cpu().numpy(),
        bc_assignment.cpu().numpy(),
    )
    if numpy.any(errors):
        raise RuntimeError("Invalid pose imposition assignment or molten count")
    return torch.from_numpy(selected).to(orig_pose_stack.device)


def _impose_top_rotamer_assignments(
    orig_pose_stack: PoseStack,
    rotamer_set: RotamerSet,
    rotamer_for_nonmolten_block: Tensor[torch.int64][:, :],
    n_molten_blocks_per_pose: Tensor[torch.int64][:],
    bc_rot_offset_for_molten_block: Tensor[torch.int64][:, :],
    bc_rot_to_orig_rot: Tensor[torch.int64][:],
    bc_assignment: Tensor[torch.int32][:, :, :],
):
    pbt, device = orig_pose_stack.packed_block_types, orig_pose_stack.device
    n_poses = orig_pose_stack.n_poses
    orig_types_np = orig_pose_stack.block_type_ind64.cpu().numpy()
    orig_offsets_np = orig_pose_stack.block_coord_offset.cpu().numpy()
    n_atoms_np = pbt.n_atoms.cpu().numpy()
    selected, errors1 = select_pose_rotamers(
        orig_types_np,
        rotamer_for_nonmolten_block.cpu().numpy(),
        n_molten_blocks_per_pose.cpu().numpy(),
        bc_rot_offset_for_molten_block.cpu().numpy(),
        bc_rot_to_orig_rot.cpu().numpy(),
        bc_assignment[:, 0, :].cpu().numpy(),
    )
    _, types_np, offsets_np, src_np, dst_np, capacity, changed = plan_pose_imposition(
        orig_types_np,
        selected,
        rotamer_set.block_type_ind_for_rot.cpu().numpy(),
        n_atoms_np,
        rotamer_set.coord_offset_for_rot.cpu().numpy(),
        orig_offsets_np,
        orig_pose_stack.max_n_pose_atoms,
        rotamer_set.coords.shape[0],
        initial_errors=errors1,
    )
    new_bt64 = torch.from_numpy(types_np).to(device)
    new_bt32 = new_bt64.to(torch.int32)
    if changed:
        if (
            orig_pose_stack.constraint_set is not None
            and orig_pose_stack.constraint_set.n_constraints
        ):
            validate_constraint_identities(
                orig_pose_stack.constraint_set.constraint_atoms.cpu().numpy(),
                orig_types_np,
                types_np,
                pbt.active_block_types,
            )
        new_off32 = torch.from_numpy(offsets_np).to(device)
        new_off64 = new_off32.to(torch.int64)
        new_ibb = InterBlockBondsep.from_pbt(
            pbt,
            new_bt32,
            orig_pose_stack.inter_residue_connections,
        )
        occ, bfac = impose_pdb_atom_metadata(
            orig_types_np,
            types_np,
            orig_offsets_np,
            offsets_np,
            n_atoms_np,
            orig_pose_stack.pdb_info.atom_occupancy,
            orig_pose_stack.pdb_info.atom_b_factor,
            capacity,
            DEFAULT_ATOM_OCCUPANCY,
            DEFAULT_ATOM_B_FACTOR,
        )
        new_pdb_info = attr.evolve(
            orig_pose_stack.pdb_info, atom_occupancy=occ, atom_b_factor=bfac
        )
    else:
        new_off32 = orig_pose_stack.block_coord_offset
        new_off64 = orig_pose_stack.block_coord_offset64
        new_ibb = orig_pose_stack.inter_block_bondsep
        new_pdb_info = orig_pose_stack.pdb_info
    new_coords = torch.zeros(
        (n_poses * capacity, 3), dtype=orig_pose_stack.coords.dtype, device=device
    )
    new_coords[torch.from_numpy(dst_np).to(device)] = rotamer_set.coords[
        torch.from_numpy(src_np).to(device)
    ].to(new_coords.dtype)
    return PoseStack(
        packed_block_types=pbt,
        coords=new_coords.view(n_poses, capacity, 3),
        block_coord_offset=new_off32,
        block_coord_offset64=new_off64,
        inter_residue_connections=orig_pose_stack.inter_residue_connections,
        inter_residue_connections64=orig_pose_stack.inter_residue_connections64,
        inter_block_bondsep=new_ibb,
        block_type_ind=new_bt32,
        block_type_ind64=new_bt64,
        chain_id=orig_pose_stack.chain_id,
        chain_id64=orig_pose_stack.chain_id64,
        pdb_info=new_pdb_info,
        constraint_set=orig_pose_stack.constraint_set,
        device=device,
        split_block_mapping=orig_pose_stack.split_block_mapping,
    )


# ---------------------------------------------------------------------------
# Missing-sidechain completion
# ---------------------------------------------------------------------------


def _atoms_placed_by_samplers(rt: RefinedResidueType, samplers) -> numpy.ndarray:
    placed = numpy.zeros(rt.n_atoms, dtype=bool)
    for sampler in samplers:
        if sampler is not None and sampler.defines_rotamers_for_residue_type(rt):
            _construct_single_residue_kinforest(rt)
            roots = [
                rt.atom_to_idx[a] for a in sampler.first_sc_atoms_for_residue_type(rt)
            ]
            placed |= _bfs_sidechain_atoms(rt, roots).astype(bool)
    return placed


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
        task=PackerTask(pose_stack, PackerPalette()),
        dunbrack=dunbrack_sampler,
        fixed=FixedAAChiSampler(),
        opth=None if not optimize_hydrogens else OptHSampler(flip_NHQ=flip_NHQ),
        nucleic_acid=na_sampler,
        has_missing_atoms=has_missing_atoms,
        supported_blocks=lambda sampler, pose: sampler.defines_rotamers_for_block_types(
            pose.packed_block_types, pose.block_type_ind64.clamp_min(0)
        ),
        any_block=torch.any,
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
    """Optimize side-chain conformers for a pose stack."""
    _check_same_device(("pose_stack", pose_stack), ("sfxn", sfxn), ("task", task))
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
    max_poses_per_chunk = _max_poses_per_packing_chunk(pose_stack)
    if pose_stack.n_poses > max_poses_per_chunk:
        if prepared_task is not None:
            task = prepared_task._unprepared_task
        packed_chunks = [
            pack_rotamers(
                _slice_pose_stack_for_packing(pose_stack, first, last),
                sfxn,
                _slice_packer_task(task, first, last),
                verbose=verbose,
                anneal_device=anneal_device,
                n_anneal_trajectories=n_anneal_trajectories,
            )
            for first in range(0, pose_stack.n_poses, max_poses_per_chunk)
            for last in (min(first + max_poses_per_chunk, pose_stack.n_poses),)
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
        pose_stack, sfxn, rotamer_set, concrete, verbose=verbose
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
    ctx = (
        torch.no_grad()
        if _should_stream_interaction_graph(pose_stack, rotamer_set, concrete)
        else contextlib.nullcontext()
    )
    with ctx:
        new_pose = _impose_top_rotamer_assignments(
            pose_stack,
            rotamer_set,
            rot_nonmolten,
            n_molten,
            bc_off,
            bc_to_orig,
            assignments,
        )
    if collapse is not None:
        chosen = _chosen_rotamer_for_block(
            pose_stack,
            rot_nonmolten,
            n_molten,
            bc_off,
            bc_to_orig,
            assignments[:, 0, :],
        )
        new_pose = _write_group_members(new_pose, rotamer_set, collapse, chosen)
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


def _interaction_graph_chunk_size(device: torch.device) -> int:
    return interaction_graph_chunk_size(device.type)


def _max_poses_per_packing_chunk(pose_stack: PoseStack) -> int:
    configured = os.environ.get("TMOL_PACK_MAX_POSES_PER_CHUNK")
    free_bytes = None
    if configured is None and pose_stack.device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(pose_stack.device)
        free_bytes += torch.cuda.memory_reserved(
            pose_stack.device
        ) - torch.cuda.memory_allocated(pose_stack.device)
    return packing_pose_chunk_size(pose_stack.max_n_blocks, free_bytes, configured)


def _slice_pose_stack_for_packing(
    pose_stack: PoseStack, first_pose: int, last_pose: int
) -> PoseStack:
    if pose_stack.split_block_mapping:
        return PoseStackBuilder.from_poses(
            [pose_stack.split(i) for i in range(first_pose, last_pose)],
            device=pose_stack.device,
        )
    chunk_cs = None
    if pose_stack.constraint_set is not None:
        cs = pose_stack.constraint_set
        cp = cs.constraint_atoms[:, :, 0]
        sel = torch.where(((cp >= first_pose) & (cp < last_pose)).any(dim=1))[0]
        c_atoms = cs.constraint_atoms[sel].clone()
        c_p = c_atoms[:, :, 0]
        c_p[c_p != -1] -= first_pose
        c_atoms[:, :, 0] = c_p
        c_ub = cs.constraint_unique_blocks[sel].clone()
        c_ub[:, 0] -= first_pose
        chunk_cs = attr.evolve(
            cs,
            n_poses=last_pose - first_pose,
            constraint_function_inds=cs.constraint_function_inds[sel],
            constraint_atoms=c_atoms,
            constraint_params=cs.constraint_params[sel],
            constraint_num_unique_blocks=cs.constraint_num_unique_blocks[sel],
            constraint_unique_blocks=c_ub,
        )

    def view(t):
        return t[first_pose:last_pose].detach()

    return PoseStack(
        packed_block_types=pose_stack.packed_block_types,
        coords=view(pose_stack.coords),
        block_coord_offset=view(pose_stack.block_coord_offset),
        block_coord_offset64=view(pose_stack.block_coord_offset64),
        inter_residue_connections=view(pose_stack.inter_residue_connections),
        inter_residue_connections64=view(pose_stack.inter_residue_connections64),
        inter_block_bondsep=pose_stack.inter_block_bondsep.select_poses(
            first_pose, last_pose
        ),
        block_type_ind=view(pose_stack.block_type_ind),
        block_type_ind64=view(pose_stack.block_type_ind64),
        chain_id=view(pose_stack.chain_id),
        chain_id64=view(pose_stack.chain_id64),
        pdb_info=pose_stack.pdb_info.sliced(first_pose, last_pose),
        constraint_set=chunk_cs,
        device=pose_stack.device,
        split_block_mapping=None,
    )


def _slice_packer_task(task: PackerTask, first_pose: int, last_pose: int) -> PackerTask:
    chunk = copy.copy(task)
    for name in _PACKER_TASK_POSE_TENSORS:
        setattr(chunk, name, getattr(task, name)[first_pose:last_pose])
    chunk.real_block_pose, chunk.real_block_block = torch.nonzero(
        chunk.is_real_block, as_tuple=True
    )
    return chunk


def _anneal_on(energy_tables, anneal_device, pose_device, n_trajectories):
    if anneal_device is None and pose_device.type == "cpu":
        from tmol.score._mps_offload import mps_offload_enabled

        if mps_offload_enabled():
            anneal_device = "mps"
    if anneal_device is None:
        return _run_simulated_annealing(energy_tables, n_trajectories)
    anneal_device = torch.device(anneal_device)
    moved = attr.evolve(
        energy_tables,
        **{
            k: v.to(anneal_device)
            for k, v in attr.asdict(energy_tables, recurse=False).items()
            if torch.is_tensor(v)
        },
    )
    scores, assignments = _run_simulated_annealing(moved, n_trajectories)
    return scores.to(pose_device), assignments.to(pose_device)


def _should_stream_interaction_graph(pose_stack, rotamer_set, task) -> bool:
    if not should_stream_interaction_graph(
        pose_stack.device.type, rotamer_set.correlated_groups, task.bump_check
    ):
        return False
    from tmol.score import _score_function

    n_poses, max_n_blocks = rotamer_set.n_rots_for_block.shape
    block_pairs = n_poses * max_n_blocks * (max_n_blocks + 1) // 2
    pair_bound = sum(
        int(n) * (int(n) + 1) // 2 for n in rotamer_set.n_rots_for_pose.cpu().tolist()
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


def _calculate_packer_energies(pose_stack, sfxn, rotamer_set, task, verbose=False):
    from tmol.pack.compiled._compiled import _build_interaction_graph

    pbt = pose_stack.packed_block_types
    rsm = sfxn.render_rotamer_scoring_module(pose_stack, rotamer_set)
    stream_ig = _should_stream_interaction_graph(pose_stack, rotamer_set, task)
    n_unique, device_entries, energy_indices, energy_values = -1, None, None, None

    if stream_ig:
        pass
    elif pose_stack.device.type == "cuda" and not rotamer_set.correlated_groups:
        with torch.no_grad() if not task.bump_check else contextlib.nullcontext():
            energy_indices, energy_values = rsm.forward_sparse_entries(
                rotamer_set.coords
            )
    elif (
        hasattr(rsm, "forward_device_entries")
        and not rotamer_set.correlated_groups
        and not task.bump_check
    ):
        device_entries = rsm.forward_device_entries(rotamer_set.coords)
    elif hasattr(rsm, "unique_prefix_nnz") and not rotamer_set.correlated_groups:
        energy_indices, energy_values = rsm.forward_sparse_entries(rotamer_set.coords)
        n_unique = rsm.unique_prefix_nnz
        if n_unique is None:
            energies = torch.sparse_coo_tensor(
                energy_indices, energy_values, rsm.shape, device=energy_values.device
            ).coalesce()
            energy_indices, energy_values, n_unique = (
                energies.indices().to(torch.int32),
                energies.values(),
                -1,
            )
    else:
        energies = rsm(rotamer_set.coords)
        unique_prefix = getattr(rsm, "unique_prefix_nnz", None)
        if unique_prefix is None:
            energies = energies.coalesce()
        else:
            n_unique = int(unique_prefix)
        energy_indices, energy_values = (
            energies._indices().to(torch.int32),
            energies._values(),
        )

    collapsed = _collapse_group_rotamers(
        pose_stack, rotamer_set, rotamer_set.correlated_groups
    )
    if collapsed is not None:
        collapse, group_of_rot, conformer_of_rot = collapsed
        energies = _collapse_group_energies(
            energies, collapse, group_of_rot, conformer_of_rot
        )
        energy_indices, energy_values, n_unique = (
            energies.indices().to(torch.int32),
            energies.values(),
            -1,
        )
        graph_src = (
            collapse.compact_n_rots_for_pose,
            collapse.compact_rot_offset_for_pose,
            collapse.compact_n_rots_for_block,
            collapse.compact_rot_offset_for_block,
            collapse.compact_pose_for_rot,
            collapse.compact_block_type_ind_for_rot,
            collapse.compact_block_ind_for_rot,
        )
    else:
        collapse = None
        graph_src = (
            rotamer_set.n_rots_for_pose,
            rotamer_set.rot_offset_for_pose,
            rotamer_set.n_rots_for_block,
            rotamer_set.rot_offset_for_block,
            rotamer_set.pose_for_rot,
            rotamer_set.block_type_ind_for_rot,
            rotamer_set.block_ind_for_rot,
        )

    if verbose:
        _synchronize_device(pose_stack.device)
    t2 = time.perf_counter()
    chunk_size = _interaction_graph_chunk_size(pose_stack.device)
    graph_inputs = (pbt.n_types, *graph_src)
    if stream_ig:
        graph_result = _build_streaming_interaction_graph(
            rsm, rotamer_set.coords, chunk_size, graph_inputs, verbose
        )
    elif device_entries is not None:
        graph_result = _build_device_interaction_graph(
            device_entries, chunk_size, graph_inputs, verbose
        )
    else:
        wide_cuda = (
            pose_stack.device.type == "cuda"
            and energy_values.dtype == torch.float32
            and not task.bump_check
        )
        graph_result = _build_interaction_graph(
            task.bump_check,
            chunk_size,
            *graph_inputs,
            energy_indices,
            energy_values.to(torch.float64) if wide_cuda else energy_values,
            n_unique,
            verbose,
        )
        if wide_cuda:
            graph_result = tuple(
                v.float() if i in (9, 10, 15) else v for i, v in enumerate(graph_result)
            )
    (
        max_n_bc_rots_t,
        n_molten,
        n_bc_rots,
        bc_rot_off,
        n_bc_for_mb,
        bc_off_for_mb,
        mb_for_bc,
        rot_nonmolten,
        bc_to_orig,
        bg_bg,
        energy1b,
        nbr_rows,
        nbr_blocks,
        nbr_chunk_off_off,
        chunk_pair_off,
        energy2b,
    ) = graph_result
    if verbose:
        _synchronize_device(pose_stack.device)
    t3 = time.perf_counter()

    if collapse is not None:
        bc_to_orig = collapse.compact_to_orig[bc_to_orig]
        rot_nonmolten = torch.where(
            rot_nonmolten != -1,
            collapse.compact_to_orig[rot_nonmolten.clamp(min=0)],
            rot_nonmolten,
        )
    return (
        PackerEnergyTables(
            max_n_rotamers_per_pose=max_n_bc_rots_t.item(),
            pose_n_res=n_molten,
            pose_n_rotamers=n_bc_rots,
            pose_rotamer_offset=bc_rot_off,
            nrotamers_for_res=n_bc_for_mb,
            oneb_offsets=bc_off_for_mb,
            res_for_rot=mb_for_bc,
            chunk_size=chunk_size,
            neighbor_row_offsets=nbr_rows,
            neighbor_blocks=nbr_blocks,
            neighbor_chunk_offset_offsets=nbr_chunk_off_off,
            chunk_offsets=chunk_pair_off,
            energy1b=energy1b,
            energy2b=energy2b,
        ),
        rot_nonmolten,
        n_molten,
        bc_off_for_mb,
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

    def _note_interaction_graph_chunk_topology(self, *args):
        return self._compiled._note_interaction_graph_chunk_topology(
            *(self._up(x) for x in args[:9]), args[9].to(self._device), *args[10:]
        )

    def _finalize_interaction_graph_chunk_topology(self, *args):
        return self._compiled._finalize_interaction_graph_chunk_topology(
            *args[:6], args[6].cpu(), *args[7:]
        )

    def _accumulate_interaction_graph_entries(self, *args):
        return self._compiled._accumulate_interaction_graph_entries(
            *(self._up(x) for x in args[:12]),
            *(x.to(self._device) for x in args[12:15]),
            *args[15:],
        )


@torch.no_grad()
def _build_device_interaction_graph(entries, chunk_size, graph_inputs, verbose):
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
            verbose=verbose,
        )
    )
    base[9] = base[9].cpu()
    return tuple(base)


@torch.no_grad()
def _build_streaming_interaction_graph(
    rotamer_scoring_module, coords, chunk_size, graph_inputs, verbose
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
        verbose,
    )
