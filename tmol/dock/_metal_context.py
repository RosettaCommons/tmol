"""Receptor metals a docked ligand could reach without leaving the search box."""

import torch

from tmol.io._pose_stack_construction import _without_metal_coordination
from tmol.score.gridscore.grid import compute_grid_geometry
from tmol_core.chemical import _metal_table
from tmol_core.io.metal_detection import metal_site_geometries
from tmol_core.ligand._metal_deprotonation import (
    _deprotonating_donors,
    _metal_bound_type,
)
from tmol_core.pose.pose_stack import PoseStack


def _max_metal_donor_distance() -> float:
    """The longest ideal metal-donor bond any ion in the table forms."""
    return max(
        distance
        for ion in _metal_table()["ions"]
        for distance in ion.get("distances", {}).values()
    )


def _metal_blocks(pose_stack: PoseStack) -> list[int]:
    """Blocks whose type declares metal coordination sites."""
    return [
        block
        for _, block in metal_site_geometries(
            pose_stack.packed_block_types, pose_stack.block_type_ind[:1].cpu().numpy()
        )
    ]


def _has_open_site(pose_stack: PoseStack, block: int, ligand_block: int) -> bool:
    """True if any of this metal's site connections is open (or held by the ligand)."""
    n_conn = len(pose_stack.block_type(0, block).connections)
    if n_conn == 0:
        return False
    partners = pose_stack.inter_residue_connections64[:, block, :n_conn, 0]
    return bool(((partners < 0) | (partners == ligand_block)).any())


def _metal_atom_coords(pose_stack: PoseStack, block: int) -> torch.Tensor:
    bt = pose_stack.block_type(0, block)
    start = int(pose_stack.block_coord_offset64[0, block])
    return pose_stack.coords[
        0, [start + bt.atom_to_idx[site.metal_atom] for site in bt.metal_sites]
    ]


def _bridging_metal_pairs(pose_stack: PoseStack, metal_blocks) -> bool:
    """Whether two metals sit within two ideal metal-donor bond lengths."""
    if not metal_blocks:
        return False
    reach = 2.0 * _max_metal_donor_distance()
    centers = torch.cat([_metal_atom_coords(pose_stack, b) for b in metal_blocks])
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

    atom_types = chemical_db.atom_types
    by_name = {t.name: t for t in atom_types}
    bt = pose_stack.block_type(0, ligand_block)
    leaving = _deprotonating_donors(bt, atom_types)
    metals = [b for b in _metal_blocks(pose_stack) if b != ligand_block]
    max_metals = 2 if _bridging_metal_pairs(pose_stack, metals) else 1
    patches = []
    for atom in bt.atoms[: bt.n_atoms]:
        donor = by_name.get(atom.atom_type)
        if donor is None or not donor.is_metal_donor:
            continue
        h = leaving.get(atom.name)
        bound = (
            _metal_bound_type(bt, atom_types, atom.name, h) if h is not None else None
        )
        for n in range(1, max_metals + 1):
            patches.append(
                _metal_donor_patch(
                    bt.base_name, atom.name, n, leaving=h, bound_type=bound
                )
            )
    return tuple(patches)


def ligand_variant_atom_maps(pose_stack: PoseStack, ligand_block: int) -> dict:
    """Map ``block_type_index -> [slot] -> local_atom`` (-1 if absent) by atom name."""
    ref = pose_stack.block_type(0, ligand_block)
    slots = [a.name for a in ref.atoms[: ref.n_atoms]]
    slot_set, base = set(slots), ref.name.split(":")[0]
    maps = {}
    for other, bt in enumerate(pose_stack.packed_block_types.active_block_types):
        if bt.name.split(":")[0] != base:
            continue
        local = {a.name: i for i, a in enumerate(bt.atoms[: bt.n_atoms])}
        if local.keys() <= slot_set:
            maps[other] = torch.tensor(
                [local.get(name, -1) for name in slots],
                dtype=torch.int64,
                device=pose_stack.device,
            )
    return maps


def ligand_metal_atom_types(block_type, chemical_db) -> tuple[str, ...]:
    """Atom types the ligand's deprotonating donors take once they bind a metal."""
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
    geom = compute_grid_geometry(
        pose_stack.coords[0, offset : offset + n_atoms].to(torch.float64),
        voxel_spacing,
        bbox_padding,
    )
    reach = _max_metal_donor_distance() + tolerance
    lower = geom.origin - reach
    upper = (
        geom.origin
        + geom.origin.new_tensor(geom.dims).sub(1) * geom.voxel_spacing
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
