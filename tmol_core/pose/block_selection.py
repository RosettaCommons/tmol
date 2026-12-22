"""Host plans and backend-neutral PoseStack block/pose selection operations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import attr
import numpy

from tmol_core.chemical.constants import MAX_SIG_BOND_SEPARATION
from tmol_core.io.pdb_info import PDBInfo
from tmol_core.pose.bond_separation import InterBlockBondsep, compact_dense_bondsep
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.runtime import Array, backend_for_array

_PDB_FIELDS = (
    "residue_labels",
    "residue_insertion_codes",
    "chain_labels",
    "atom_occupancy",
    "atom_b_factor",
    "metal_origins",
    "residue_annotations",
)


@dataclass(frozen=True)
class BlockSelectionPlan:
    blocks: numpy.ndarray
    source_atoms: numpy.ndarray
    block_types: numpy.ndarray
    offsets: numpy.ndarray
    connections: numpy.ndarray


def selection_plan(
    blocks,
    block_types,
    block_offsets,
    n_atoms_by_type,
    connections,
    *,
    split_block_mapping=None,
):
    """Plan homogeneous-layout block selection using host integer arrays."""
    if split_block_mapping:
        raise ValueError("selecting blocks does not support split-block metadata")
    from tmol_core.runtime import to_numpy

    keep = to_numpy(blocks, dtype=numpy.int64).reshape(-1)
    block_types = to_numpy(block_types, dtype=numpy.int64)
    if keep.size == 0 or numpy.any(block_types[:, keep] < 0):
        raise ValueError("blocks must be a non-empty set present in every pose")
    block_offsets = to_numpy(block_offsets, dtype=numpy.int64)
    selected_types = block_types[:, keep]
    if not numpy.all(selected_types == selected_types[0:1]):
        raise ValueError("selecting blocks requires a homogeneous block layout")

    old_to_new = numpy.full(block_types.shape[1], -1, dtype=numpy.int64)
    old_to_new[keep] = numpy.arange(keep.size, dtype=numpy.int64)
    connections = to_numpy(connections, dtype=numpy.int64)[:, keep].copy()
    partners = connections[..., 0]
    real = partners >= 0
    mapped = numpy.full_like(partners, -1)
    mapped[real] = old_to_new[partners[real]]
    connections[real & (mapped < 0)] = -1
    partners[mapped >= 0] = mapped[mapped >= 0]

    new_types = selected_types.copy()
    n_atoms = numpy.asarray(n_atoms_by_type, dtype=numpy.int64)[new_types[0]]
    offsets = numpy.zeros_like(new_types)
    offsets[:, 1:] = numpy.cumsum(n_atoms[:-1])[None, :]
    source_atoms = numpy.concatenate(
        [
            block_offsets[0, b] + numpy.arange(n, dtype=numpy.int64)
            for b, n in zip(keep, n_atoms)
        ]
    )
    return BlockSelectionPlan(keep, source_atoms, new_types, offsets, connections)


def select_pdb_info(pdb, plan):
    by_residue = {
        name: getattr(pdb, name)[:, plan.blocks].copy()
        for name in (
            "residue_labels",
            "residue_insertion_codes",
            "chain_labels",
            "metal_origins",
            "residue_annotations",
        )
        if getattr(pdb, name) is not None
    }
    return PDBInfo(
        atom_occupancy=pdb.atom_occupancy[:, plan.source_atoms].copy(),
        atom_b_factor=pdb.atom_b_factor[:, plan.source_atoms].copy(),
        **by_residue,
    )


def validate_repeat(n_source_poses, split_block_mapping=None):
    if n_source_poses != 1:
        raise ValueError("only a single reference pose can be replicated")
    if split_block_mapping:
        raise ValueError("replicating split-block metadata is not supported")


def repeat_pdb_info(pdb, n_poses):
    return PDBInfo(
        **{
            name: None if val is None else numpy.repeat(val, n_poses, axis=0)
            for name, val in attr.asdict(pdb, recurse=False).items()
        }
    )


def _restrict_inter_block_bondsep(
    pose_stack: PoseStack, blocks_np: numpy.ndarray
) -> InterBlockBondsep:
    b, dev = backend_for_array(pose_stack.coords), pose_stack.device
    src = pose_stack._ensure_bondsep()
    n_blocks = int(blocks_np.size)
    if n_blocks == 0 or src.n_slots == 0:
        return InterBlockBondsep.empty(src.n_poses, n_blocks, src.max_n_conn, dev, 1)
    if len(numpy.unique(blocks_np % src.max_n_blocks)) != n_blocks:
        if b.name == "torch":
            raise ValueError("selecting blocks requires distinct block indices")
        sub = b.to_numpy(src.to_dense())[:, blocks_np[:, None], blocks_np[None, :]]
        near_np, bsep_np = compact_dense_bondsep(sub)
        return InterBlockBondsep(
            near_blocks=b.from_numpy(near_np, device=dev),
            bondsep=b.from_numpy(bsep_np, device=dev),
        )
    with b.device_scope(dev):
        keep = b.from_numpy(blocks_np, device=dev, dtype=b.idx_dtype)
        new_of_old = b.scatter_set(
            b.full((src.max_n_blocks,), -1, dtype=b.idx_dtype, device=dev),
            keep,
            b.arange(n_blocks, dtype=b.idx_dtype, device=dev),
        )
        near, bsep = src.near_blocks[:, keep], src.bondsep[:, keep]
        block2 = new_of_old[b.clip_min(b.cast(near[..., 0], b.idx_dtype), 0)]
        kept = (
            (near[..., 0] >= 0)
            & (block2 >= 0)
            & (near[..., 1] < MAX_SIG_BOND_SEPARATION)
        )
        order = b.argsort(b.where(kept, block2, n_blocks), axis=2, stable=True)
        i32 = b.dtype("int32")
        partner = b.cast(b.where(kept, block2, -1), i32)
        mins = b.cast(b.where(kept, near[..., 1], MAX_SIG_BOND_SEPARATION), i32)
        sorted_near = b.take_along_axis(
            b.stack((partner, mins), axis=-1), order[..., None], axis=2
        )
        sorted_bsep = b.take_along_axis(
            b.where(kept[..., None, None], bsep, MAX_SIG_BOND_SEPARATION),
            order[..., None, None],
            axis=2,
        )
        if not b.is_tracer(kept):
            n_slots = min(
                int(b.to_numpy(b.sum(kept, axis=2)).max(initial=0)) + 1,
                sorted_near.shape[2],
            )
            sorted_near, sorted_bsep = (
                sorted_near[:, :, :n_slots],
                sorted_bsep[:, :, :n_slots],
            )
        return InterBlockBondsep(near_blocks=sorted_near, bondsep=sorted_bsep)


def select_blocks(pose_stack: PoseStack, blocks: Sequence[int]) -> PoseStack:
    """Compact PoseStack holding ``blocks`` (in the given order) of every pose."""
    b, dev, pbt = (
        backend_for_array(pose_stack.coords),
        pose_stack.device,
        pose_stack.packed_block_types,
    )
    plan = selection_plan(
        blocks,
        b.to_numpy(pose_stack.block_type_ind),
        b.to_numpy(pose_stack.block_coord_offset),
        b.to_numpy(pbt.n_atoms),
        b.to_numpy(pose_stack.inter_residue_connections),
        split_block_mapping=pose_stack.split_block_mapping,
    )
    i32 = b.dtype("int32")
    with b.device_scope(dev):
        keep = b.from_numpy(plan.blocks, device=dev, dtype=b.idx_dtype)
        src_atoms = b.from_numpy(plan.source_atoms, device=dev, dtype=b.idx_dtype)
        chains, coords = pose_stack.chain_id[:, keep], pose_stack.coords[:, src_atoms]
        if b.is_mutable:
            chains, coords = b.clone(chains), b.clone(coords)
        return PoseStack._from_layout(
            packed_block_types=pbt,
            coords=coords,
            block_coord_offset=b.from_numpy(plan.offsets, device=dev, dtype=i32),
            inter_residue_connections=b.from_numpy(
                plan.connections, device=dev, dtype=i32
            ),
            inter_block_bondsep=_restrict_inter_block_bondsep(pose_stack, plan.blocks),
            block_type_ind=b.from_numpy(plan.block_types, device=dev, dtype=i32),
            chain_id=chains,
            pdb_info=(
                None
                if pose_stack.pdb_info is None
                else select_pdb_info(pose_stack.pdb_info, plan)
            ),
            constraint_set=None,
            split_block_mapping=None,
            device=dev,
        )


def repeat_pose_stack(pose_stack: PoseStack, n_poses: int) -> PoseStack:
    """A PoseStack of ``n_poses`` independent copies of a single pose."""
    validate_repeat(pose_stack.n_poses, pose_stack.split_block_mapping)
    b = backend_for_array(pose_stack.coords)

    def tile(a):
        return b.tile(a, (n_poses,) + (1,) * (a.ndim - 1))

    cs = (
        None
        if pose_stack.constraint_set is None
        else type(pose_stack.constraint_set).concatenate(
            [pose_stack.constraint_set] * n_poses,
            from_multiple_pose_stacks=True,
            n_poses=n_poses,
            pose_stack_offset=numpy.arange(n_poses, dtype=numpy.int64),
        )
    )
    ibb = pose_stack._ensure_bondsep()
    return attr.evolve(
        pose_stack,
        coords=tile(pose_stack.coords),
        block_coord_offset=tile(pose_stack.block_coord_offset),
        inter_residue_connections=tile(pose_stack.inter_residue_connections),
        block_type_ind=tile(pose_stack.block_type_ind),
        chain_id=tile(pose_stack.chain_id),
        inter_block_bondsep=InterBlockBondsep(
            near_blocks=tile(ibb.near_blocks), bondsep=tile(ibb.bondsep)
        ),
        pdb_info=(
            None
            if pose_stack.pdb_info is None
            else repeat_pdb_info(pose_stack.pdb_info, n_poses)
        ),
        constraint_set=cs,
    )


def select_poses(pose_stack: PoseStack, poses: Array) -> PoseStack:
    """The poses at ``poses``, in that order; constraints are dropped."""
    if pose_stack.split_block_mapping:
        raise ValueError("selecting poses does not support split-block metadata")
    host = backend_for_array(pose_stack.coords).to_numpy(poses)
    return attr.evolve(pose_stack[host], constraint_set=None)


def replace_poses(
    pose_stack: PoseStack, poses: Array, replacement_pose_stack: PoseStack
) -> PoseStack:
    """``pose_stack`` with the poses at ``poses`` taken from ``replacement_pose_stack``."""
    if replacement_pose_stack.packed_block_types is not pose_stack.packed_block_types:
        raise ValueError("replacement poses use other packed block types")
    if replacement_pose_stack.max_n_blocks != pose_stack.max_n_blocks:
        raise ValueError("replacement poses have another block count")
    b, dev = backend_for_array(pose_stack.coords), pose_stack.device
    host = b.to_numpy(poses)
    if replacement_pose_stack.n_poses != len(host):
        raise ValueError("one replacement pose is needed per replaced index")
    idx = b.from_numpy(host, device=dev, dtype=b.idx_dtype)
    n_atoms = max(pose_stack.max_n_pose_atoms, replacement_pose_stack.max_n_pose_atoms)

    def merged(name: str) -> Array:
        val, part = getattr(pose_stack, name), getattr(replacement_pose_stack, name)
        if name != "coords":
            return b.scatter_set(val, idx, part)
        out = b.zeros((val.shape[0], n_atoms, 3), dtype=val.dtype, device=dev)
        out = b.scatter_set(out, (slice(None), slice(0, val.shape[1])), val)
        out = b.scatter_set(out, idx, 0)
        return b.scatter_set(out, (idx, slice(0, part.shape[1])), part)

    def merged_pdb(name: str):
        val, part = getattr(pose_stack.pdb_info, name), getattr(
            replacement_pose_stack.pdb_info, name
        )
        if val is None or part is None:
            return val
        if name.startswith("atom_"):
            out = numpy.zeros((val.shape[0], n_atoms), dtype=val.dtype)
            out[:, : val.shape[1]] = val
            out[host] = 0
            out[host, : part.shape[1]] = part
            return out
        out = val.copy()
        out[host] = part
        return out

    old, new = pose_stack._ensure_bondsep(), replacement_pose_stack._ensure_bondsep()
    n_conn = max(old.max_n_conn, new.max_n_conn)
    widen = InterBlockBondsep.empty(0, old.max_n_blocks, n_conn, dev, new.n_slots)
    bondsep = InterBlockBondsep.concatenate([old, widen], old.max_n_blocks, n_conn)
    k, m = new.n_slots, new.max_n_conn
    near = b.scatter_set(bondsep.near_blocks, idx, MAX_SIG_BOND_SEPARATION)
    near = b.scatter_set(near, (idx, slice(None), slice(None), 0), -1)
    near = b.scatter_set(near, (idx, slice(None), slice(0, k)), new.near_blocks)
    bsep = b.scatter_set(bondsep.bondsep, idx, MAX_SIG_BOND_SEPARATION)
    bsep = b.scatter_set(
        bsep, (idx, slice(None), slice(0, k), slice(0, m), slice(0, m)), new.bondsep
    )
    return attr.evolve(
        pose_stack,
        **{
            name: merged(name)
            for name in (
                "coords",
                "block_coord_offset",
                "inter_residue_connections",
                "block_type_ind",
                "chain_id",
            )
        },
        inter_block_bondsep=InterBlockBondsep(near_blocks=near, bondsep=bsep),
        pdb_info=(
            None
            if pose_stack.pdb_info is None
            else PDBInfo(**{name: merged_pdb(name) for name in _PDB_FIELDS})
        ),
    )
