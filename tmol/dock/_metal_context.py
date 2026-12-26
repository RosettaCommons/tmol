"""Receptor metals a docked ligand could reach without leaving the search box."""

import torch

from tmol_core.chemical import _metal_table
from tmol_core.io.metal_detection import metal_site_geometries
from tmol.io._pose_stack_construction import _without_metal_coordination
from tmol_core.pose.pose_stack import PoseStack
from tmol.score.gridscore.grid import compute_grid_geometry


def _max_metal_donor_distance() -> float:
    """The longest ideal metal-donor bond any ion in the table forms."""
    return max(
        distance
        for ion in _metal_table()["ions"]
        for distance in ion.get("distances", {}).values()
    )


def _metal_blocks(pose_stack: PoseStack) -> list[int]:
    """Blocks whose type declares metal coordination sites."""
    sites = metal_site_geometries(
        pose_stack.packed_block_types, pose_stack.block_type_ind[:1].cpu().numpy()
    )
    return [block for _, block in sites]


def _has_open_site(pose_stack: PoseStack, block: int, ligand_block: int) -> bool:
    """True if any of this metal's site connections is open to the ligand.

    A site the ligand already fills counts as open: the search is free to let
    go of it, and the reference may or may not have been built coordinated.
    """
    index = int(pose_stack.block_type_ind64[0, block])
    block_type = pose_stack.packed_block_types.active_block_types[index]
    n_conn = len(block_type.connections)
    if n_conn == 0:
        return False
    partners = pose_stack.inter_residue_connections64[:, block, :n_conn, 0]
    filled = (partners >= 0) & (partners != ligand_block)
    return bool((~filled).any())


def _metal_atom_coords(pose_stack: PoseStack, block: int) -> torch.Tensor:
    bt = pose_stack.block_type(0, block)
    start = int(pose_stack.block_coord_offset64[0, block])
    atoms = [start + bt.atom_to_idx[site.metal_atom] for site in bt.metal_sites]
    return pose_stack.coords[0, atoms]


def _bridging_metal_pairs(pose_stack: PoseStack, metal_blocks) -> bool:
    """Whether two metals sit within two ideal metal-donor bond lengths."""
    if not metal_blocks:
        return False
    reach = 2.0 * _max_metal_donor_distance()
    centers = torch.cat(
        [_metal_atom_coords(pose_stack, b) for b in metal_blocks], dim=0
    )
    if centers.shape[0] < 2:
        return False
    dists = (centers[:, None] - centers[None, :]).norm(dim=-1)
    upper = torch.triu(torch.ones_like(dists, dtype=torch.bool), diagonal=1)
    return bool((upper & (dists.double() <= reach)).any())


def released_ligand(pose_stack: PoseStack, ligand_block: int) -> PoseStack:
    """Return ``pose_stack`` with the docked ligand's metal bonds opened."""
    return _without_metal_coordination(pose_stack, [ligand_block])


def ligand_donor_patches(pose_stack: PoseStack, ligand_block: int, chemical_db):
    """Enumerate every metal-donor patch the search can apply to this ligand."""
    from tmol.io.details._canonical_details import _metal_donor_patch
    from tmol_core.ligand._metal_deprotonation import (
        _deprotonating_donors,
        _metal_bound_type,
    )

    atom_types = chemical_db.atom_types
    by_name = {t.name: t for t in atom_types}
    block_type = pose_stack.block_type(0, ligand_block)
    leaving = _deprotonating_donors(block_type, atom_types)
    metals = [b for b in _metal_blocks(pose_stack) if b != ligand_block]
    max_metals = 2 if _bridging_metal_pairs(pose_stack, metals) else 1
    patches = []
    for atom in block_type.atoms[: block_type.n_atoms]:
        donor = by_name.get(atom.atom_type)
        if donor is None or not donor.is_metal_donor:
            continue
        hydrogen = leaving.get(atom.name)
        bound_type = (
            _metal_bound_type(block_type, atom_types, atom.name, hydrogen)
            if hydrogen is not None
            else None
        )
        for n_metals in range(1, max_metals + 1):
            patches.append(
                _metal_donor_patch(
                    block_type.base_name,
                    atom.name,
                    n_metals,
                    leaving=hydrogen,
                    bound_type=bound_type,
                )
            )
    return tuple(patches)


def ligand_variant_atom_maps(pose_stack: PoseStack, ligand_block: int) -> dict:
    """Map ``block_type_index -> [slot] -> local_atom`` (-1 if absent) by atom name."""
    pbt = pose_stack.packed_block_types
    reference = pose_stack.block_type(0, ligand_block)
    slots = [atom.name for atom in reference.atoms[: reference.n_atoms]]
    slot_set = set(slots)
    base = reference.name.split(":")[0]
    maps = {}
    for other, bt in enumerate(pbt.active_block_types):
        if bt.name.split(":")[0] != base:
            continue
        local = {a.name: i for i, a in enumerate(bt.atoms[: bt.n_atoms])}
        if set(local) - slot_set:
            continue
        maps[other] = torch.tensor(
            [local.get(name, -1) for name in slots],
            dtype=torch.int64,
            device=pose_stack.device,
        )
    return maps


def ligand_metal_atom_types(block_type, chemical_db) -> tuple[str, ...]:
    """Atom types the ligand's deprotonating donors take once they bind a metal."""
    from tmol_core.ligand._metal_deprotonation import (
        _deprotonating_donors,
        _metal_bound_type,
    )

    atom_types = chemical_db.atom_types
    return tuple(
        sorted(
            {
                _metal_bound_type(block_type, atom_types, atom, h)
                for atom, h in _deprotonating_donors(block_type, atom_types).items()
            }
        )
    )


def reachable_metal_blocks(
    pose_stack: PoseStack,
    ligand_block: int,
    *,
    voxel_spacing: float,
    bbox_padding: float,
    tolerance: float = 0.55,
) -> tuple[int, ...]:
    """Metals with an open site close enough to the search box to be bound."""
    metals = _metal_blocks(pose_stack)
    if not metals:
        return ()
    offset = int(pose_stack.block_coord_offset64[0, ligand_block])
    n_atoms = int(pose_stack.n_ats_per_block[0, ligand_block])
    geometry = compute_grid_geometry(
        pose_stack.coords[0, offset : offset + n_atoms].to(torch.float64),
        voxel_spacing,
        bbox_padding,
    )
    reach = _max_metal_donor_distance() + tolerance
    lower = geometry.origin - reach
    upper = (
        geometry.origin
        + geometry.origin.new_tensor(geometry.dims).sub(1) * geometry.voxel_spacing
        + reach
    )
    reachable = []
    for block in metals:
        if not _has_open_site(pose_stack, block, ligand_block):
            continue
        xyz = _metal_atom_coords(pose_stack, block).to(lower.device, torch.float64)
        if bool(((xyz >= lower) & (xyz <= upper)).all(dim=1).any()):
            reachable.append(block)
    return tuple(reachable)
