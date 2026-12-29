"""Selection of the movable ligand/sidechain partition of a docking complex."""

from typing import NamedTuple

import attr
import torch

from tmol.pose import select_blocks
from tmol_core.pose.block_selection import selection_plan
from tmol_core.pose.pose_stack import PoseStack


def has_nonpolymer_connection(
    pose_stack: PoseStack, block: int, block_type_index: int
) -> bool:
    """Return True if the block has a realized non-polymer connection (e.g. disulfide)."""
    bt = pose_stack.packed_block_types.active_block_types[block_type_index]
    other = [
        i
        for i in range(bt.n_conn)
        if i not in (bt.down_connection_ind, bt.up_connection_ind)
    ]
    return bool(other) and bool(
        (pose_stack.inter_residue_connections64[:, block, other, 0] >= 0).any()
    )


def _single_polymer_bt(
    ps: PoseStack, active, block: int, absent: str, mismatch: str, nonpoly: str
):
    inds = ps.block_type_ind64[:, block]
    if bool(torch.any(inds < 0)):
        raise ValueError(absent.format(block=block))
    if bool(torch.any(inds != inds[0])):
        raise ValueError(mismatch.format(block=block))
    ti = int(inds[0])
    bt = active[ti]
    if not bt.properties.polymer.is_polymer:
        raise ValueError(
            nonpoly.format(block=block, name=bt.name)
            if "{name}" in nonpoly
            else nonpoly.format(block=block)
        )
    return ti, bt


def resolve_ligand_block(pose_stack: PoseStack, ligand) -> int:
    """Block index of the ligand to dock (name3 string, block index, or atom mask)."""
    bts = pose_stack.block_type_ind64[0]
    if isinstance(ligand, str):
        active = pose_stack.packed_block_types.active_block_types
        blocks = [
            b
            for b, i in enumerate(bts.tolist())
            if i >= 0 and active[i].name3 == ligand
        ]
    elif isinstance(ligand, int):
        blocks = [ligand] if 0 <= ligand < bts.numel() and bts[ligand] >= 0 else []
    else:
        mask = torch.as_tensor(ligand, dtype=torch.bool, device=pose_stack.device)
        if mask.shape != pose_stack.coords.shape[1:2]:
            raise ValueError(
                f"a ligand mask needs one entry per atom "
                f"({pose_stack.coords.shape[1]}), got shape {tuple(mask.shape)}"
            )
        atom, block, _, _ = pose_atom_table(pose_stack)
        blocks = block[mask[atom]].unique().tolist()
        if len(blocks) == 1 and int(mask.sum()) != int((block == blocks[0]).sum()):
            raise ValueError("a ligand mask must select all atoms of its block")
    if len(blocks) != 1:
        raise ValueError(f"ligand {ligand!r} selects {len(blocks)} blocks, not one")
    return blocks[0]


def validated_sidechain_blocks(
    pose_stack: PoseStack, ligand_block: int, sidechain_blocks
) -> tuple[int, ...]:
    """Normalize and validate a deterministic set of polymer blocks."""
    if isinstance(sidechain_blocks, torch.Tensor):
        vals = sidechain_blocks.detach().cpu().tolist()
    else:
        try:
            vals = list(sidechain_blocks)
        except TypeError as exc:
            raise TypeError("sidechain_blocks must be an iterable of integers") from exc
    for b in vals:
        if b < 0 or b >= pose_stack.max_n_blocks:
            raise ValueError(f"sidechain block {b} is out of range")
        if b == ligand_block:
            raise ValueError("the ligand block cannot be a sidechain block")
    if len(set(vals)) != len(vals):
        raise ValueError("sidechain_blocks must not contain duplicates")
    norm = tuple(sorted(vals))
    active = pose_stack.packed_block_types.active_block_types
    for b in norm:
        ti, bt = _single_polymer_bt(
            pose_stack,
            active,
            b,
            "sidechain block {block} is absent from at least one pose",
            "all poses must use the same type at sidechain block {block}",
            "sidechain block {block} ({name}) is not polymeric",
        )
        if has_nonpolymer_connection(pose_stack, b, ti):
            raise ValueError(
                f"sidechain block {b} ({bt.name}) has a non-polymer covalent "
                "connection (e.g. a disulfide); flexible-docking kinematics cannot "
                "preserve that bond, so such residues must not be selected as flexible"
            )
        if int(bt.n_sc_torsions) == 0:
            raise ValueError(
                f"sidechain block {b} ({bt.name}) has no sidechain chi torsions and "
                "cannot be made flexible (nothing to move); do not select chi-less "
                "residues such as ALA or GLY"
            )
    return norm


def sidechain_context_blocks(
    pose_stack: PoseStack, ligand_block: int, sidechain_blocks=()
) -> tuple[int, ...]:
    """Return unique immediate polymer neighbors of selected sidechains."""
    return _context_blocks(
        pose_stack,
        ligand_block,
        validated_sidechain_blocks(pose_stack, ligand_block, sidechain_blocks),
    )


def _context_blocks(pose_stack, ligand_block, sidechain_blocks):
    if not sidechain_blocks:
        return ()
    active = pose_stack.packed_block_types.active_block_types
    excluded, ctx = {ligand_block, *sidechain_blocks}, set()
    conns = pose_stack.inter_residue_connections64
    for b in sidechain_blocks:
        bt = active[int(pose_stack.block_type_ind64[0, b])]
        for conn in (bt.down_connection_ind, bt.up_connection_ind):
            if conn < 0:
                continue
            partners, pconns = conns[:, b, conn, 0], conns[:, b, conn, 1]
            if bool(torch.any(partners != partners[0])):
                raise ValueError(
                    "movable grid docking requires identical peptide context across poses"
                )
            p = int(partners[0])
            if p < 0 or p in excluded:
                continue
            _, pbt = _single_polymer_bt(
                pose_stack,
                active,
                p,
                "a sidechain peptide neighbor is absent from at least one pose",
                "all poses must use the same peptide-neighbor block type",
                "a declared polymer connection points to a non-polymer block",
            )
            exp = (
                pbt.up_connection_ind
                if conn == bt.down_connection_ind
                else pbt.down_connection_ind
            )
            if bool(torch.any(pconns != exp)):
                raise ValueError(
                    "a declared polymer connection is not reciprocally peptide-linked"
                )
            ctx.add(p)
    return tuple(sorted(ctx))


def movable_block_mapping(
    pose_stack: PoseStack,
    ligand_block: int,
    sidechain_blocks=(),
    extra_blocks=(),
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return compact source order and flexible/context compact indices."""
    sc = validated_sidechain_blocks(pose_stack, ligand_block, sidechain_blocks)
    ctx = set(_context_blocks(pose_stack, ligand_block, sc))
    ctx |= {int(b) for b in extra_blocks} - {ligand_block} - set(sc)
    ctx_t = tuple(sorted(ctx))
    src = (ligand_block,) + tuple(sorted(sc + ctx_t))
    to_c = {s: i for i, s in enumerate(src)}
    return src, tuple(to_c[b] for b in sc), tuple(to_c[b] for b in ctx_t)


def movable_pose_stack(
    pose_stack: PoseStack, ligand_block: int, sidechain_blocks=(), extra_blocks=()
) -> PoseStack:
    """Compact PoseStack of the ligand (block 0), sidechains and peptide context."""
    src, _, _ = movable_block_mapping(
        pose_stack, ligand_block, sidechain_blocks, extra_blocks
    )
    return _compact_pose(pose_stack, src)


def _check_ligand_bonds(pose_stack, source_blocks):
    partners = pose_stack.inter_residue_connections64[:, source_blocks[0], :, 0]
    retained = torch.tensor(source_blocks, dtype=partners.dtype, device=partners.device)
    if bool(torch.any((partners >= 0) & ~torch.isin(partners, retained))):
        raise ValueError(
            "grid docking requires every ligand bond to reach a retained block"
        )


def _compact_pose(pose_stack, source_blocks):
    _check_ligand_bonds(pose_stack, source_blocks)
    compact = select_blocks(pose_stack, source_blocks)
    ch = compact.chain_id64.clone()
    ch[:, 0] = ch[:, 1:].amax(dim=1) + 1 if ch.shape[1] > 1 else 0
    return attr.evolve(compact, chain_id=ch.to(torch.int32), chain_id64=ch)


class MovableAtoms(NamedTuple):
    """Where the moving blocks' atoms sit in the compact docking pose."""

    source_blocks: tuple[int, ...]
    compact_offsets: tuple[int, ...]
    atom_map: torch.Tensor
    n_atoms: int


def movable_atoms(
    pose_stack: PoseStack, ligand_block: int, sidechain_blocks=(), extra_blocks=()
) -> MovableAtoms:
    """Compact-pose index of every atom of the ligand, sidechains and context."""
    src, _, _ = movable_block_mapping(
        pose_stack, ligand_block, sidechain_blocks, extra_blocks
    )
    _check_ligand_bonds(pose_stack, src)
    plan = selection_plan(
        src,
        pose_stack.block_type_ind,
        pose_stack.block_coord_offset,
        pose_stack.packed_block_types.host_data.n_atoms,
        pose_stack.inter_residue_connections,
        split_block_mapping=pose_stack.split_block_mapping,
    )
    slots = torch.as_tensor(plan.source_atoms, device=pose_stack.device)
    amap = slots.new_full((pose_stack.max_n_pose_atoms,), -1)
    amap[slots] = torch.arange(slots.numel(), device=slots.device)
    return MovableAtoms(src, tuple(plan.offsets[0].tolist()), amap, slots.numel())


def live_query_atoms(
    pose_stack,
    ligand_block,
    sidechain_blocks,
    extra_blocks,
    chosen_atoms,
    label,
    moving=None,
):
    """Return compact atom indices and the subset queried by a live grid term."""
    if pose_stack.n_poses != 1:
        raise ValueError(f"live {label} construction requires one pose")
    if sidechain_blocks and chosen_atoms is None:
        raise ValueError("sidechain_blocks require the compact movable_atoms")
    if moving is None:
        moving = movable_atoms(pose_stack, ligand_block, sidechain_blocks, extra_blocks)
    if chosen_atoms is None:
        return moving, torch.ones(
            moving.n_atoms, dtype=torch.bool, device=pose_stack.device
        )
    q = torch.zeros(moving.n_atoms, dtype=torch.bool, device=pose_stack.device)
    idx = chosen_atoms if isinstance(chosen_atoms, torch.Tensor) else list(chosen_atoms)
    q[torch.as_tensor(idx, dtype=torch.int64, device=pose_stack.device)] = True
    return moving, q


def ligand_variants(pose_stack: PoseStack, ligand_block: int, atom_maps: dict):
    """Yield each one-block pose and its local-atom to movable-slot mapping."""
    one = select_blocks(pose_stack, [ligand_block])
    w, dev = one.max_n_pose_atoms, one.device
    for idx, amap in atom_maps.items():
        loc = amap.to(device=dev, dtype=torch.int64)
        pres = loc >= 0
        slots = torch.nonzero(pres).squeeze(1)
        inv = torch.full((w,), -1, dtype=torch.int64, device=dev)
        inv[loc[pres]] = slots
        coords = one.coords.clone()
        coords[0, loc[pres]] = one.coords[0, slots]
        bts = torch.full_like(one.block_type_ind64, idx)
        yield idx, attr.evolve(
            one, coords=coords, block_type_ind=bts.to(torch.int32), block_type_ind64=bts
        ), inv


def pose_atom_table(pose_stack: PoseStack) -> tuple[torch.Tensor, ...]:
    """``(atom, block, block type, block-local atom)`` of each real atom of pose 0."""
    bts = pose_stack.block_type_ind64[0]
    valid = pose_stack.packed_block_types.atom_is_real[bts.clamp_min(0)]
    b, loc = (valid & (bts >= 0)[:, None]).nonzero(as_tuple=True)
    return pose_stack.block_coord_offset64[0, b] + loc, b, bts[b], loc
