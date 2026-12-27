"""Selection of the movable ligand/sidechain partition of a docking complex."""

from typing import NamedTuple

import attr
import torch

from tmol_core.pose.block_selection import selection_plan
from tmol_core.pose.pose_stack import PoseStack
from tmol.pose import select_blocks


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


def resolve_ligand_block(pose_stack: PoseStack, ligand) -> int:
    """Block index of the ligand to dock (name3 string, block index, or atom mask)."""
    block_types = pose_stack.block_type_ind64[0]
    if isinstance(ligand, str):
        types = pose_stack.packed_block_types.active_block_types
        blocks = [
            block
            for block, index in enumerate(block_types.tolist())
            if index >= 0 and types[index].name3 == ligand
        ]
    elif isinstance(ligand, int):
        blocks = (
            [ligand]
            if 0 <= ligand < block_types.numel() and block_types[ligand] >= 0
            else []
        )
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
        values = sidechain_blocks.detach().cpu().tolist()
    else:
        try:
            values = list(sidechain_blocks)
        except TypeError as exc:
            raise TypeError("sidechain_blocks must be an iterable of integers") from exc

    for block in values:
        if block < 0 or block >= pose_stack.max_n_blocks:
            raise ValueError(f"sidechain block {block} is out of range")
        if block == ligand_block:
            raise ValueError("the ligand block cannot be a sidechain block")
    if len(set(values)) != len(values):
        raise ValueError("sidechain_blocks must not contain duplicates")

    normalized = tuple(sorted(values))
    active = pose_stack.packed_block_types.active_block_types
    for block in normalized:
        bt_inds = pose_stack.block_type_ind64[:, block]
        if bool(torch.any(bt_inds < 0)):
            raise ValueError(
                f"sidechain block {block} is absent from at least one pose"
            )
        if bool(torch.any(bt_inds != bt_inds[0])):
            raise ValueError(
                f"all poses must use the same type at sidechain block {block}"
            )
        type_index = int(bt_inds[0])
        bt = active[type_index]
        if not bt.properties.polymer.is_polymer:
            raise ValueError(f"sidechain block {block} ({bt.name}) is not polymeric")
        if has_nonpolymer_connection(pose_stack, block, type_index):
            raise ValueError(
                f"sidechain block {block} ({bt.name}) has a non-polymer "
                "covalent connection (e.g. a disulfide); flexible-docking kinematics "
                "cannot preserve that bond, so such residues must not be selected as "
                "flexible"
            )
        if int(bt.n_sc_torsions) == 0:
            raise ValueError(
                f"sidechain block {block} ({bt.name}) has no sidechain chi "
                "torsions and cannot be made flexible (nothing to move); do not "
                "select chi-less residues such as ALA or GLY"
            )
    return normalized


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
    excluded = {ligand_block, *sidechain_blocks}
    context: set[int] = set()
    conns = pose_stack.inter_residue_connections64
    for block in sidechain_blocks:
        bt = active[int(pose_stack.block_type_ind64[0, block])]
        for conn in (bt.down_connection_ind, bt.up_connection_ind):
            if conn < 0:
                continue
            partners, partner_conns = conns[:, block, conn, 0], conns[:, block, conn, 1]
            if bool(torch.any(partners != partners[0])):
                raise ValueError(
                    "movable grid docking requires identical peptide context "
                    "across poses"
                )
            partner = int(partners[0])
            if partner < 0 or partner in excluded:
                continue
            partner_types = pose_stack.block_type_ind64[:, partner]
            if bool(torch.any(partner_types < 0)):
                raise ValueError(
                    "a sidechain peptide neighbor is absent from at least one pose"
                )
            if bool(torch.any(partner_types != partner_types[0])):
                raise ValueError(
                    "all poses must use the same peptide-neighbor block type"
                )
            partner_bt = active[int(partner_types[0])]
            if not partner_bt.properties.polymer.is_polymer:
                raise ValueError(
                    "a declared polymer connection points to a non-polymer block"
                )
            expected = (
                partner_bt.up_connection_ind
                if conn == bt.down_connection_ind
                else partner_bt.down_connection_ind
            )
            if bool(torch.any(partner_conns != expected)):
                raise ValueError(
                    "a declared polymer connection is not reciprocally peptide-linked"
                )
            context.add(partner)
    return tuple(sorted(context))


def movable_block_mapping(
    pose_stack: PoseStack,
    ligand_block: int,
    sidechain_blocks=(),
    extra_blocks=(),
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return compact source order and flexible/context compact indices."""
    sidechains = validated_sidechain_blocks(pose_stack, ligand_block, sidechain_blocks)
    context = set(_context_blocks(pose_stack, ligand_block, sidechains))
    context |= {int(b) for b in extra_blocks} - {ligand_block} - set(sidechains)
    context_blocks = tuple(sorted(context))
    source_blocks = (ligand_block,) + tuple(sorted(sidechains + context_blocks))
    to_compact = {src: i for i, src in enumerate(source_blocks)}
    return (
        source_blocks,
        tuple(to_compact[b] for b in sidechains),
        tuple(to_compact[b] for b in context_blocks),
    )


def movable_pose_stack(
    pose_stack: PoseStack, ligand_block: int, sidechain_blocks=(), extra_blocks=()
) -> PoseStack:
    """Compact PoseStack of the ligand (block 0), sidechains and peptide context."""
    source_blocks, _, _ = movable_block_mapping(
        pose_stack, ligand_block, sidechain_blocks, extra_blocks
    )
    return _compact_pose(pose_stack, source_blocks)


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
    chains = compact.chain_id64.clone()
    chains[:, 0] = chains[:, 1:].amax(dim=1) + 1 if chains.shape[1] > 1 else 0
    return attr.evolve(compact, chain_id=chains.to(torch.int32), chain_id64=chains)


class MovableAtoms(NamedTuple):
    """Where the moving blocks' atoms sit in the compact docking pose."""

    source_blocks: tuple[int, ...]
    compact_offsets: tuple[int, ...]
    atom_map: torch.Tensor  # [pose atom] -> compact atom index, -1 for fixed atoms
    n_atoms: int


def movable_atoms(
    pose_stack: PoseStack, ligand_block: int, sidechain_blocks=(), extra_blocks=()
) -> MovableAtoms:
    """Compact-pose index of every atom of the ligand, sidechains and context."""
    source_blocks, _, _ = movable_block_mapping(
        pose_stack, ligand_block, sidechain_blocks, extra_blocks
    )
    _check_ligand_bonds(pose_stack, source_blocks)
    plan = selection_plan(
        source_blocks,
        pose_stack.block_type_ind,
        pose_stack.block_coord_offset,
        pose_stack.packed_block_types.host_data.n_atoms,
        pose_stack.inter_residue_connections,
        split_block_mapping=pose_stack.split_block_mapping,
    )
    slots = torch.as_tensor(plan.source_atoms, device=pose_stack.device)
    atom_map = slots.new_full((pose_stack.max_n_pose_atoms,), -1)
    atom_map[slots] = torch.arange(slots.numel(), device=slots.device)
    return MovableAtoms(
        source_blocks, tuple(plan.offsets[0].tolist()), atom_map, slots.numel()
    )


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
    is_query = torch.zeros(moving.n_atoms, dtype=torch.bool, device=pose_stack.device)
    chosen = torch.as_tensor(
        chosen_atoms if isinstance(chosen_atoms, torch.Tensor) else list(chosen_atoms),
        dtype=torch.int64,
        device=pose_stack.device,
    )
    is_query[chosen] = True
    return moving, is_query


def ligand_variants(pose_stack: PoseStack, ligand_block: int, atom_maps: dict):
    """Yield each one-block pose and its local-atom to movable-slot mapping."""
    one = select_blocks(pose_stack, [ligand_block])
    width = one.max_n_pose_atoms
    for index, atom_map in atom_maps.items():
        local = atom_map.to(device=one.device, dtype=torch.int64)
        present = local >= 0
        slots = torch.nonzero(present).squeeze(1)
        inverse = torch.full((width,), -1, dtype=torch.int64, device=one.device)
        inverse[local[present]] = slots
        coords = one.coords.clone()
        coords[0, local[present]] = one.coords[0, slots]
        types = torch.full_like(one.block_type_ind64, index)
        variant = attr.evolve(
            one,
            coords=coords,
            block_type_ind=types.to(torch.int32),
            block_type_ind64=types,
        )
        yield index, variant, inverse


def pose_atom_table(pose_stack: PoseStack) -> tuple[torch.Tensor, ...]:
    """``(atom, block, block type, block-local atom)`` of each real atom of pose 0."""
    block_types = pose_stack.block_type_ind64[0]
    valid = pose_stack.packed_block_types.atom_is_real[block_types.clamp_min(0)]
    block, local = (valid & (block_types >= 0)[:, None]).nonzero(as_tuple=True)
    return (
        pose_stack.block_coord_offset64[0, block] + local,
        block,
        block_types[block],
        local,
    )
