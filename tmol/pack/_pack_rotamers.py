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
    _packed_offsets,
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
    ps: PoseStack, rs: RotamerSet, r_non, n_m, bc_off, bc_map, bc_assignment
):
    """Device-resident imposition fast path when block types are unchanged."""
    pbt, dev, otypes = ps.packed_block_types, ps.device, ps.block_type_ind64
    n_poses, n_blocks = otypes.shape
    cap, i32_max = int(ps.max_n_pose_atoms), 2147483647
    rs_bt, rs_co = rs.block_type_ind_for_rot, rs.coord_offset_for_rot
    devs = (rs.coords, rs_bt, rs_co, r_non, n_m, bc_off, bc_map)
    if (
        dev.type != "cuda"
        or bc_assignment.ndim != 3
        or bc_assignment.shape[0] != n_poses
        or not bc_assignment.shape[1]
        or (r_non.shape, n_m.shape, bc_off.shape)
        != ((n_poses, n_blocks), (n_poses,), (n_poses, bc_assignment.shape[2]))
        or not 0 <= cap <= i32_max
        or n_poses * cap > i32_max
        or any(t.device != dev for t in devs)
    ):
        return None

    max_m, real = bc_assignment.shape[2], otypes >= 0
    flags, bad = real & (r_non == -1), otypes < -1
    lim, n_rots, n_c = len(bc_map), len(rs_bt), len(rs.coords)
    if max_m > 0 and n_blocks > 0:
        mscan = flags.to(torch.int64).cumsum(dim=1)
        m_tot, molten = mscan[:, -1], (mscan - 1).clamp(0, max_m - 1)
        bc0 = bc_assignment[:, 0, :].to(device=dev, dtype=torch.int64)
        choice, off = bc0.gather(1, molten), bc_off.gather(1, molten)
        bad |= flags & ((off < 0) | (choice < 0) | (choice >= lim - off))
        sel = r_non
        if lim > 0:
            sel = torch.where(flags, bc_map[(off + choice).clamp(0, lim - 1)], r_non)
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

    counts = pbt.n_atoms[otypes.clamp_min(0)].to(torch.int64) * real
    dst_off = ps.block_coord_offset64
    bad |= real & ((counts < 0) | (src_off < 0) | (src_off > n_c - counts))
    bad |= (counts > 0) & ((dst_off < 0) | (dst_off > cap - counts))

    poff = _packed_offsets(counts.reshape(-1))
    pose_all, has_bad, n_rows = (
        torch.stack((pose_ok.all(), bad.any(), poff[-1])).cpu().tolist()
    )
    if not pose_all or has_bad or n_rows > i32_max:
        return None

    new_c = torch.zeros((n_poses * cap, 3), dtype=ps.coords.dtype, device=dev)
    if n_rows > 0:
        if n_poses > 1:
            ar = torch.arange(n_poses, dtype=torch.int64, device=dev)[:, None]
            tgt = dst_off + ar * cap
        else:
            tgt = dst_off
        s_flat, t_flat = src_off.reshape(-1).contiguous(), tgt.reshape(-1).contiguous()
        rc = rs.coords.to(new_c.dtype).contiguous()
        _copy_packed_rows(s_flat, t_flat, poff, rc, new_c, n_rows, 0)
    return ps.replace(coords=new_c.view(n_poses, cap, 3))


def _impose_top_rotamer_assignments(
    ps, rs, r_non, n_m, bc_off, bc_map, bc_assignment, collapse=None
):
    sel = (r_non, n_m, bc_off, bc_map)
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
        orig_t, chosen, rot_t, n_at, rot_o, orig_o, ps.max_n_pose_atoms, len(rs.coords)
    )
    new_c = torch.zeros((n_poses * cap, 3), dtype=ps.coords.dtype, device=dev)
    dst, src = (
        torch.from_numpy(a).to(dev, non_blocking=True) for a in (dst_np, src_np)
    )
    new_c[dst] = rs.coords[src].to(new_c.dtype)
    meta = (orig_t, orig_o, n_at, types_np, off_np, cap, chg)
    return build_imposition_pose(ps, *meta, coords=new_c.view(n_poses, cap, 3))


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
    grad = torch.is_grad_enabled() and pose_stack.coords.requires_grad
    with torch.no_grad() if grad else contextlib.nullcontext():
        res = pack_rotamers(pose_stack, sfxn, task, verbose=False, seed=seed)
    if not grad:
        return res
    frozen = task.is_real_block & ~task.per_block_is_block_type_allowed.any(dim=-1)
    pose, blk = torch.nonzero(frozen, as_tuple=True)
    coords, bt = res.coords.clone(), pose_stack.block_type_ind64[pose, blk]
    sizes = pose_stack.packed_block_types.n_atoms[bt].long()
    src_off, dst_off = (
        p.block_coord_offset64[pose, blk] + pose * p.max_n_pose_atoms
        for p in (pose_stack, res)
    )
    copy_conformer_rows(
        sizes, src_off, dst_off, pose_stack.coords.reshape(-1, 3), coords.reshape(-1, 3)
    )
    return res.replace(coords=coords)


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
    if (
        dev.type == "cpu"
        and sfxn.offload is False
        and anneal_device is not None
        and resolve_device(anneal_device).type != "cpu"
    ):
        raise ValueError("a non-CPU anneal_device conflicts with offload=False")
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
    if pose_stack.n_poses > (max_p := packing_pose_chunk_size(pose_stack)):
        base = prep._unprepared_task if prep is not None else task
        poses = [
            pack_chunk(p, task=ct) for p, ct in packing_chunks(pose_stack, base, max_p)
        ]
        new_pose = PoseStackBuilder.from_poses(poses, device=dev)
    else:
        t0 = _stamp(dev, verbose)
        concrete = bound if bound is not None else SetPackerTask.from_packer_task(task)
        chem_db = pose_stack.packed_block_types.chem_db
        pose_stack, rotamer_set = build_rotamers(
            pose_stack, concrete, chem_db, _annotation_plan=prep
        )
        t1 = _stamp(dev, verbose)
        stream_ig = _should_stream_interaction_graph(pose_stack, rotamer_set, concrete)
        tables, *sel, collapse, _, t2, t3 = _calculate_packer_energies(
            pose_stack,
            sfxn,
            rotamer_set,
            concrete,
            verbose=verbose,
            stream_ig=stream_ig,
        )
        t4 = _stamp(dev, verbose)
        _, assigns = _anneal_on(
            tables, anneal_device, dev, n_anneal_trajectories, offload=sfxn.offload
        )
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
    dt = pose_stack.coords.dtype
    return (
        new_pose
        if new_pose.coords.dtype == dt
        else new_pose.replace(coords=new_pose.coords.to(dt))
    )


def _anneal_on(
    energy_tables, anneal_device, pose_device, n_trajectories, *, offload=None
):
    from tmol.pack.compiled._compiled import _bridge

    maximum, width, *arrays = attr.astuple(energy_tables, recurse=False)
    trials = validate_anneal_trajectories(n_trajectories)
    if offload is not False and anneal_device is None and pose_device.type == "cpu":
        from tmol._cpp_lib import _native
        from tmol.score._mps_offload import mps_offload_enabled

        if mps_offload_enabled():
            if getattr(_native, "has_native_metal", False) and all(
                t.is_cpu for t in arrays
            ):
                return _bridge.pack_anneal(maximum, width, trials, arrays, True)
            anneal_device = "mps"
    if anneal_device is not None:
        arrays = [t.to(anneal_device) for t in arrays]
    scores, assigns = _bridge.pack_anneal(maximum, width, trials, arrays)
    if anneal_device is None:
        return scores, assigns
    return scores.to(pose_device), assigns.to(pose_device)


def _should_stream_interaction_graph(pose_stack, rotamer_set, task) -> bool:
    if not should_stream_interaction_graph(
        pose_stack.device.type, rotamer_set.correlated_groups, task.bump_check
    ):
        return False
    from tmol.score import _score_function as _sf

    bpairs = block_pair_count(*rotamer_set.n_rots_for_block.shape)
    esize = rotamer_set.coords.element_size()
    bpw, sw = _sf._PACK_ROTAMER_BLOCK_PAIR_WINDOW, _sf._PACK_FUSED_ROTAMER_SCORE_WINDOW

    def fits(pb: int) -> bool:
        return complete_table_fits_window(
            bpairs, pb * 3, pb * 48, esize, block_pair_window=bpw, score_window=sw
        )

    def _tri(n: int) -> int:
        return n * (n + 1) // 2

    counts = rotamer_set.n_rots_for_pose
    n_poses, max_r = counts.numel(), int(rotamer_set.max_n_rots_per_pose)
    if n_poses <= 1 or max_r <= 0:
        return not fits(_tri(max_r) if n_poses == 1 else 0)
    # Convexity bounds avoid a CUDA sync unless a ragged batch straddles the window.
    total = int(rotamer_set.pose_for_rot.shape[0])
    if max_r <= total <= n_poses * max_r:
        q, r = divmod(total - max_r, n_poses - 1)
        k, rem = divmod(total, max_r)
        mt = _tri(max_r)
        if fits(k * mt + _tri(rem)):
            return False
        if not fits(mt + (n_poses - 1 - r) * _tri(q) + r * _tri(q + 1)):
            return True
    return not fits(rotamer_pair_bound(counts.cpu().tolist()))


def _complete_graph_entries(ps, rs, scorer, bump_check):
    coords, groups, collapse = rs.coords, rs.correlated_groups, None
    if groups:
        energies = scorer(coords)
        if (grouped := _collapse_group_rotamers(ps, rs, groups)) is not None:
            collapse, energies = grouped[0], _collapse_group_energies(
                energies, *grouped
            )
    else:
        has_up = hasattr(scorer, "unique_prefix_nnz")
        with contextlib.nullcontext() if has_up or bump_check else torch.no_grad():
            indices, values = scorer.forward_sparse_entries(coords)
        if not has_up:
            return indices, values, -1 if ps.device.type == "cuda" else 0, None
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

    dev, coords = pose_stack.device, rotamer_set.coords
    rsm = sfxn.render_rotamer_scoring_module(pose_stack, rotamer_set)
    if stream_ig is None:
        stream_ig = _should_stream_interaction_graph(pose_stack, rotamer_set, task)
    collapse, entries = None, ()
    if stream_ig:
        build = partial(_build_streaming_interaction_graph, rsm, coords)
    elif (
        hasattr(rsm, "forward_device_entries")
        and not (rotamer_set.correlated_groups or task.bump_check)
        and dev.type != "cuda"
    ):
        build = partial(
            _build_device_interaction_graph, rsm.forward_device_entries(coords)
        )
    else:
        *entries, collapse = _complete_graph_entries(
            pose_stack, rotamer_set, rsm, task.bump_check
        )
        build = partial(_build_interaction_graph, task.bump_check)

    t2, chunk_size = _stamp(dev, verbose), interaction_graph_chunk_size(dev.type)
    g = build(chunk_size, interaction_graph_inputs(rotamer_set, collapse), *entries)
    maximum, arrays = _annealing_inputs(g)
    tables = PackerEnergyTables(maximum, chunk_size, *arrays)
    return tables, g[7], g[1], g[5], g[8], collapse, g[9], t2, _stamp(dev, verbose)


class _DeviceSplitGraphExecution:
    # int => single arg to .cpu(); (lo, mid, hi) => cached up + .to(dev).
    _SPECS = {
        "_note_interaction_graph_topology": (0, 2, 3),
        "_finalize_interaction_graph_topology": 2,
        "_note_interaction_graph_chunk_topology": (1, 8, 9),
        "_finalize_interaction_graph_chunk_topology": 6,
        "_accumulate_interaction_graph_entries": (3, -3, None),
    }

    def __init__(self, compiled, device):
        self._compiled, self._device, self._cached = compiled, device, {}

    def _up(self, v):
        if not isinstance(v, torch.Tensor):
            return v
        if (c := self._cached.get(id(v))) is None:
            self._cached[id(v)] = c = (v, v.to(self._device))
        return c[1]

    def __getattr__(self, name):
        fn = getattr(self._compiled, name)
        if (spec := self._SPECS.get(name)) is None:
            return fn

        def call(*args):
            a = list(args)
            if isinstance(spec, int):
                a[spec] = a[spec].cpu()
            else:
                lo, mid, hi = spec
                a[lo:mid] = [self._up(v) for v in a[lo:mid]]
                a[mid:hi] = [v.to(self._device) for v in a[mid:hi]]
            return fn(*a)

        return call


class _WideAccumulation:
    def __init__(self, compiled):
        self._compiled = compiled

    def __getattr__(self, name):
        return getattr(self._compiled, name)

    _cast_for_accumulation = staticmethod(lambda x: x.to(torch.float64))
    _finalize_accumulation = staticmethod(lambda x: x.float())


def _run_streaming_ig(entries_fn, graph_inputs, chunk_size, device, wrap=None):
    from tmol.pack.compiled import _compiled as compiled

    idx = torch.empty((3, 0), dtype=torch.int32, device=device)
    val = torch.empty(0, dtype=torch.float32, device=device)
    ex = wrap(compiled) if wrap else compiled
    return build_streaming_interaction_graph(
        entries_fn, graph_inputs, chunk_size, idx, val, ex
    )


@torch.no_grad()
def _build_device_interaction_graph(entries, chunk_size, graph_inputs):
    dev = entries[0][1].device if entries else torch.device("cpu")
    base = _run_streaming_ig(
        lambda topology_only=False: ((None, idx, val) for idx, val in entries),
        graph_inputs,
        chunk_size,
        None,
        partial(_DeviceSplitGraphExecution, device=dev),
    )
    return (*base[:9], base[9].cpu(), *base[10:])


@torch.no_grad()
def _build_streaming_interaction_graph(
    rotamer_scoring_module, coords, chunk_size, graph_inputs
):
    wrap = _WideAccumulation if coords.device.type == "cuda" else None
    gen = partial(
        rotamer_scoring_module._iter_weighted_sparse_entries,
        coords,
        retain_shared_dispatch=False,
    )
    return _run_streaming_ig(gen, graph_inputs, chunk_size, coords.device, wrap)
