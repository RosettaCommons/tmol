"""PyTorch rotamer packing, interaction-graph construction, annealing, and imposition."""

import contextlib
from functools import partial
import time
from typing import TYPE_CHECKING

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.pack.rotamer._build_rotamers import (
    _copy_packed_rows,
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
    complete_table_fits_window,
    interaction_graph_chunk_size,
    packing_chunks,
    packing_pose_chunk_size,
    rotamer_pair_bound,
    should_stream_interaction_graph,
)
from tmol_core.pack.task import PackerTask, SetPackerTask
from tmol_core.pose.builder import PoseStackBuilder
from tmol_core.pose.pose_stack import PoseStack

if TYPE_CHECKING:
    from tmol.pack._prepared_opth import PreparedOptHTask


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
    ps, rs = orig_pose_stack, rotamer_set
    pbt, dev, otypes = ps.packed_block_types, ps.device, ps.block_type_ind64
    n_poses, n_blocks = otypes.shape
    cap, i32_max = int(ps.max_n_pose_atoms), 2147483647
    r_non, n_m = rotamer_for_nonmolten_block, n_molten_blocks_per_pose
    bc_off, bc_map = bc_rot_offset_for_molten_block, bc_rot_to_orig_rot
    rs_bt, rs_co = rs.block_type_ind_for_rot, rs.coord_offset_for_rot
    if (
        dev.type != "cuda"
        or bc_assignment.ndim != 3
        or bc_assignment.shape[0] != n_poses
        or bc_assignment.shape[1] == 0
        or r_non.shape != (n_poses, n_blocks)
        or n_m.shape != (n_poses,)
        or bc_off.shape != (n_poses, bc_assignment.shape[2])
        or not 0 <= cap <= i32_max
        or n_poses * cap > i32_max
        or any(
            t.device != dev
            for t in (rs.coords, rs_bt, rs_co, r_non, n_m, bc_off, bc_map)
        )
    ):
        return None

    max_m, real = bc_assignment.shape[2], otypes >= 0
    flags, bad = real & (r_non == -1), otypes < -1
    lim, n_rots, n_c = (
        int(bc_map.shape[0]),
        int(rs_bt.shape[0]),
        int(rs.coords.shape[0]),
    )
    if max_m > 0 and n_blocks > 0:
        mscan = flags.to(torch.int64).cumsum(dim=1)
        m_tot, molten = mscan[:, -1], (mscan - 1).clamp(0, max_m - 1)
        choice = (
            bc_assignment[:, 0, :].to(device=dev, dtype=torch.int64).gather(1, molten)
        )
        off = bc_off.gather(1, molten)
        bad |= flags & ((off < 0) | (choice < 0) | (choice >= lim - off))
        sel = (
            torch.where(flags, bc_map[(off + choice).clamp(0, lim - 1)], r_non)
            if lim > 0
            else r_non
        )
    else:
        m_tot, sel = flags.sum(dim=1), r_non
        bad |= flags

    pose_ok = (m_tot == n_m) & (n_m <= max_m)
    bad |= real & ((sel < 0) | (sel >= n_rots))
    if n_rots > 0:
        safe = sel.clamp(0, n_rots - 1)
        bad |= real & (rs_bt[safe] != otypes)
        src_off = rs_co[safe].to(torch.int64)
    else:
        src_off = torch.zeros_like(otypes)

    counts, dst_off = (
        pbt.n_atoms[otypes.clamp_min(0)].to(torch.int64) * real,
        ps.block_coord_offset64,
    )
    bad |= real & ((counts < 0) | (src_off < 0) | (src_off > n_c - counts))
    bad |= (counts > 0) & ((dst_off < 0) | (dst_off > cap - counts))

    flat_c = counts.reshape(-1)
    poff = flat_c.new_empty(flat_c.numel() + 1)
    poff[:1].zero_()
    if flat_c.numel() > 0:
        torch.cumsum(flat_c, 0, out=poff[1:])
    pose_all, has_bad, n_rows = (
        torch.stack((pose_ok.all(), bad.any(), poff[-1])).cpu().tolist()
    )
    if not pose_all or has_bad or n_rows > i32_max:
        return None

    new_c = torch.zeros((n_poses * cap, 3), dtype=ps.coords.dtype, device=dev)
    if n_rows > 0:
        tgt = (
            torch.arange(n_poses, dtype=torch.int64, device=dev)[:, None] * cap
            + dst_off
            if n_poses > 1
            else dst_off
        )
        _copy_packed_rows(
            src_off.reshape(-1).contiguous(),
            tgt.reshape(-1).contiguous(),
            poff,
            rs.coords.to(new_c.dtype).contiguous(),
            new_c,
            n_rows,
            0,
        )
    return ps.replace(coords=new_c.view(n_poses, cap, 3))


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
    ps, rs = orig_pose_stack, rotamer_set
    sel = (
        rotamer_for_nonmolten_block,
        n_molten_blocks_per_pose,
        bc_rot_offset_for_molten_block,
        bc_rot_to_orig_rot,
    )
    if collapse is None and ps.device.type == "cuda":
        fast = _impose_top_rotamer_assignments_cuda_same_types(
            ps, rs, *sel, bc_assignment
        )
        if fast is not None:
            return fast

    dev, n_poses = ps.device, ps.n_poses
    orig_t, orig_o, n_at, *sel_a, rot_t, rot_o = _numpy_from_tensors(
        ps.block_type_ind64,
        ps.block_coord_offset,
        ps.packed_block_types.n_atoms,
        *sel,
        bc_assignment[:, 0, :],
        rs.block_type_ind_for_rot,
        rs.coord_offset_for_rot,
    )
    chosen = select_pose_rotamers(orig_t, *sel_a, collapse=collapse)
    _, types_np, off_np, src_np, dst_np, cap, chg = plan_pose_imposition(
        orig_t,
        chosen,
        rot_t,
        n_at,
        rot_o,
        orig_o,
        ps.max_n_pose_atoms,
        rs.coords.shape[0],
    )
    new_c = torch.zeros((n_poses * cap, 3), dtype=ps.coords.dtype, device=dev)
    dst = torch.from_numpy(dst_np).to(dev, non_blocking=True)
    src = torch.from_numpy(src_np).to(dev, non_blocking=True)
    new_c[dst] = rs.coords[src].to(new_c.dtype)
    return build_imposition_pose(
        ps,
        orig_t,
        orig_o,
        n_at,
        types_np,
        off_np,
        cap,
        chg,
        coords=new_c.view(n_poses, cap, 3),
    )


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
        opth=OptHSampler(flip_NHQ=flip_NHQ) if optimize_hydrogens else None,
        nucleic_acid=na_sampler,
        has_missing_atoms=has_missing_atoms,
    )
    if not (torch.is_grad_enabled() and pose_stack.coords.requires_grad):
        return pack_rotamers(pose_stack, sfxn, task, verbose=False, seed=seed)
    with torch.no_grad():
        res = pack_rotamers(pose_stack, sfxn, task, verbose=False, seed=seed)
    frozen = task.is_real_block & ~task.per_block_is_block_type_allowed.any(dim=-1)
    pose, blk = torch.nonzero(frozen, as_tuple=True)
    coords = res.coords.clone()
    copy_conformer_rows(
        pose_stack.packed_block_types.n_atoms[
            pose_stack.block_type_ind64[pose, blk]
        ].long(),
        pose_stack.block_coord_offset64[pose, blk] + pose * pose_stack.max_n_pose_atoms,
        res.block_coord_offset64[pose, blk] + pose * res.max_n_pose_atoms,
        pose_stack.coords.reshape(-1, 3),
        coords.reshape(-1, 3),
    )
    return attr.evolve(res, coords=coords)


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
    """Return a new pose stack with the best rotamer assignment found per pose."""
    _check_same_device(("pose_stack", pose_stack), ("sfxn", sfxn), ("task", task))
    n_anneal_trajectories = validate_anneal_trajectories(n_anneal_trajectories)
    if pose_stack.n_poses == 0:
        return pose_stack.clone()

    dev = pose_stack.device
    pack_chunk = partial(
        pack_rotamers,
        sfxn=sfxn,
        verbose=verbose,
        anneal_device=anneal_device,
        n_anneal_trajectories=n_anneal_trajectories,
    )
    if seed is not None:
        ad = None if anneal_device is None else resolve_device(anneal_device)
        cdevs = list(dict.fromkeys(d for d in (dev, ad) if d and d.type == "cuda"))
        with torch.random.fork_rng(devices=cdevs):
            torch.random.default_generator.manual_seed(seed)
            for cd in cdevs:
                with torch.cuda.device(cd):
                    torch.cuda.manual_seed(seed)
            return pack_chunk(pose_stack, task=task)

    from tmol.pack._prepared_opth import PreparedOptHTask

    prep = task if isinstance(task, PreparedOptHTask) else None
    bound = prep.bind(pose_stack) if prep is not None else None
    max_p = packing_pose_chunk_size(pose_stack)
    if pose_stack.n_poses > max_p:
        base = prep._unprepared_task if prep is not None else task
        poses = [
            pack_chunk(p, task=ct) for p, ct in packing_chunks(pose_stack, base, max_p)
        ]
        return _in_caller_dtype(
            PoseStackBuilder.from_poses(poses, device=dev), pose_stack
        )

    t0 = _stamp(dev, verbose)
    concrete = bound if bound is not None else SetPackerTask.from_packer_task(task)
    pose_stack, rotamer_set = build_rotamers(
        pose_stack,
        concrete,
        pose_stack.packed_block_types.chem_db,
        _annotation_plan=prep,
    )
    t1 = _stamp(dev, verbose)
    stream_ig = _should_stream_interaction_graph(pose_stack, rotamer_set, concrete)
    tables, *sel, collapse, _, t2, t3 = _calculate_packer_energies(
        pose_stack, sfxn, rotamer_set, concrete, verbose=verbose, stream_ig=stream_ig
    )
    t4 = _stamp(dev, verbose)
    _, assigns = _anneal_on(tables, anneal_device, dev, n_anneal_trajectories)
    t5 = _stamp(dev, verbose)
    with torch.no_grad() if stream_ig else contextlib.nullcontext():
        new_pose = _impose_top_rotamer_assignments(
            pose_stack, rotamer_set, *sel, assigns, collapse=collapse
        )
    if verbose:
        t6 = _stamp(dev, True)
        print(
            f"pack_rotamers {t6 - t0: .2f} build rots: {t1 - t0: .2f}"
            f" calcRPEs: {t2 - t1: .2f} build IG: {t3 - t2: .2f}"
            f" build IG part2: {t4 - t3: .2f} run SA: {t5 - t4: .2f} pose ctor: {t6 - t5: .2f}"
        )
    return _in_caller_dtype(new_pose, pose_stack)


def _in_caller_dtype(packed: PoseStack, original: PoseStack) -> PoseStack:
    dt = original.coords.dtype
    return (
        packed
        if packed.coords.dtype == dt
        else attr.evolve(packed, coords=packed.coords.to(dt))
    )


def _anneal_on(energy_tables, anneal_device, pose_device, n_trajectories):
    if anneal_device is None and pose_device.type == "cpu":
        from tmol.score._mps_offload import mps_offload_enabled

        if mps_offload_enabled():
            anneal_device = "mps"
    from tmol.pack.compiled._compiled import _bridge

    maximum, width, *arrays = attr.astuple(energy_tables, recurse=False)
    if anneal_device is not None:
        arrays = [t.to(anneal_device) for t in arrays]
    scores, assigns = _bridge.pack_anneal(
        maximum, width, validate_anneal_trajectories(n_trajectories), arrays
    )
    return (
        (scores, assigns)
        if anneal_device is None
        else (scores.to(pose_device), assigns.to(pose_device))
    )


def _should_stream_interaction_graph(pose_stack, rotamer_set, task) -> bool:
    if not should_stream_interaction_graph(
        pose_stack.device.type, rotamer_set.correlated_groups, task.bump_check
    ):
        return False
    from tmol.score import _score_function as _sf

    bpairs = block_pair_count(*rotamer_set.n_rots_for_block.shape)
    esize = rotamer_set.coords.element_size()

    def tri(n: int) -> int:
        return n * (n + 1) // 2

    def fits(pb: int) -> bool:
        return complete_table_fits_window(
            bpairs,
            pb * 3,
            pb * 48,
            esize,
            block_pair_window=_sf._PACK_ROTAMER_BLOCK_PAIR_WINDOW,
            score_window=_sf._PACK_FUSED_ROTAMER_SCORE_WINDOW,
        )

    counts = rotamer_set.n_rots_for_pose
    n_poses, max_r = counts.numel(), int(rotamer_set.max_n_rots_per_pose)
    if n_poses <= 1 or max_r <= 0:
        return not fits(tri(max_r) if n_poses == 1 else 0)
    # Convexity bounds avoid a CUDA sync unless a ragged batch straddles the window.
    total = int(rotamer_set.pose_for_rot.shape[0])
    if max_r <= total <= n_poses * max_r:
        q, r = divmod(total - max_r, n_poses - 1)
        k, rem = divmod(total, max_r)
        mt = tri(max_r)
        if fits(k * mt + tri(rem)):
            return False
        if not fits(mt + (n_poses - 1 - r) * tri(q) + r * tri(q + 1)):
            return True
    return not fits(rotamer_pair_bound(counts.cpu().tolist()))


def _complete_graph_entries(pose_stack, rotamers, scorer, bump_check):
    coords, groups, collapse = rotamers.coords, rotamers.correlated_groups, None
    if groups:
        energies = scorer(coords)
        if (
            grouped := _collapse_group_rotamers(pose_stack, rotamers, groups)
        ) is not None:
            collapse = grouped[0]
            energies = _collapse_group_energies(energies, *grouped)
    else:
        has_up = hasattr(scorer, "unique_prefix_nnz")
        ctx = (
            torch.no_grad()
            if not has_up and not bump_check
            else contextlib.nullcontext()
        )
        with ctx:
            indices, values = scorer.forward_sparse_entries(coords)
        if not has_up:
            return indices, values, -1 if pose_stack.device.type == "cuda" else 0, None
        if scorer.unique_prefix_nnz is not None:
            return indices, values, scorer.unique_prefix_nnz, None
        energies = torch.sparse_coo_tensor(
            indices, values, scorer.shape, device=values.device
        )
    energies = energies.coalesce()
    return energies.indices().to(torch.int32), energies.values(), -1, collapse


def _calculate_packer_energies(
    pose_stack, sfxn, rotamer_set, task, verbose=False, *, stream_ig=None
):
    from tmol.pack.compiled._compiled import _annealing_inputs, _build_interaction_graph

    dev = pose_stack.device
    rsm = sfxn.render_rotamer_scoring_module(pose_stack, rotamer_set)
    if stream_ig is None:
        stream_ig = _should_stream_interaction_graph(pose_stack, rotamer_set, task)
    collapse, entries = None, ()
    if stream_ig:
        build = partial(_build_streaming_interaction_graph, rsm, rotamer_set.coords)
    elif (
        hasattr(rsm, "forward_device_entries")
        and not rotamer_set.correlated_groups
        and not task.bump_check
        and dev.type != "cuda"
    ):
        build = partial(
            _build_device_interaction_graph,
            rsm.forward_device_entries(rotamer_set.coords),
        )
    else:
        *entries, collapse = _complete_graph_entries(
            pose_stack, rotamer_set, rsm, task.bump_check
        )
        build = partial(_build_interaction_graph, task.bump_check)

    t2, chunk_size = _stamp(dev, verbose), interaction_graph_chunk_size(dev.type)
    g = build(chunk_size, interaction_graph_inputs(rotamer_set, collapse), *entries)
    maximum, arrays = _annealing_inputs(g)
    return (
        PackerEnergyTables(maximum, chunk_size, *arrays),
        g[7],
        g[1],
        g[5],
        g[8],
        collapse,
        g[9],
        t2,
        _stamp(dev, verbose),
    )


class _CompiledProxy:
    def __init__(self, compiled):
        self._compiled = compiled

    def __getattr__(self, name):
        return getattr(self._compiled, name)


class _DeviceSplitGraphExecution(_CompiledProxy):
    def __init__(self, compiled, device):
        super().__init__(compiled)
        self._device, self._cached = device, {}

    def _up(self, v):
        if not isinstance(v, torch.Tensor):
            return v
        if (c := self._cached.get(id(v))) is None:
            self._cached[id(v)] = c = (v, v.to(self._device))
        return c[1]

    def _fwd(self, name, args, up=(), dev=(), cpu=()):
        a = list(args)
        for i in up:
            a[i] = self._up(a[i])
        for i in dev:
            a[i] = a[i].to(self._device)
        for i in cpu:
            a[i] = a[i].cpu()
        return getattr(self._compiled, name)(*a)

    def _note_interaction_graph_topology(self, *a):
        return self._fwd("_note_interaction_graph_topology", a, (0, 1), (2,))

    def _finalize_interaction_graph_topology(self, *a):
        return self._fwd("_finalize_interaction_graph_topology", a, cpu=(2,))

    def _note_interaction_graph_chunk_topology(self, *a):
        return self._fwd("_note_interaction_graph_chunk_topology", a, range(1, 8), (8,))

    def _finalize_interaction_graph_chunk_topology(self, *a):
        return self._fwd("_finalize_interaction_graph_chunk_topology", a, cpu=(6,))

    def _accumulate_interaction_graph_entries(self, *a):
        n = len(a)
        return self._fwd(
            "_accumulate_interaction_graph_entries", a, range(3, n - 3), range(n - 3, n)
        )


def _run_streaming_ig(entries_fn, graph_inputs, chunk_size, device, executor):
    return build_streaming_interaction_graph(
        entries_fn,
        graph_inputs,
        chunk_size,
        torch.empty((3, 0), dtype=torch.int32, device=device),
        torch.empty(0, dtype=torch.float32, device=device),
        executor,
    )


@torch.no_grad()
def _build_device_interaction_graph(entries, chunk_size, graph_inputs):
    from tmol.pack.compiled import _compiled as compiled

    dev = entries[0][1].device if entries else torch.device("cpu")
    base = _run_streaming_ig(
        lambda topology_only=False: ((None, idx, val) for idx, val in entries),
        graph_inputs,
        chunk_size,
        None,
        _DeviceSplitGraphExecution(compiled, dev),
    )
    return (*base[:9], base[9].cpu(), *base[10:])


class _WideAccumulation(_CompiledProxy):
    _cast_for_accumulation = staticmethod(lambda x: x.to(torch.float64))
    _finalize_accumulation = staticmethod(lambda x: x.float())


@torch.no_grad()
def _build_streaming_interaction_graph(
    rotamer_scoring_module, coords, chunk_size, graph_inputs
):
    from tmol.pack.compiled import _compiled as compiled

    return _run_streaming_ig(
        lambda *, topology_only: rotamer_scoring_module._iter_weighted_sparse_entries(
            coords, retain_shared_dispatch=False, topology_only=topology_only
        ),
        graph_inputs,
        chunk_size,
        coords.device,
        _WideAccumulation(compiled) if coords.device.type == "cuda" else compiled,
    )
