"""Public fixed-topology missing-atom, hydrogen, and metal-virtual completion."""

from __future__ import annotations

import copy
from typing import Any, Optional

import torch

from tmol.io._canonical import CanonicalOrdering, _canonical_form_from_pose_stack
from tmol.io._pose_stack_construction import _declared_metal_sites
from tmol.io.details._canonical_details import (
    _find_metal_geometries,
    _place_site_virtuals,
)
from tmol.io.details._missing_atoms import (
    _build_missing_by_context,
    _build_missing_leaf_atoms,
)
from tmol_core.pose.pose_stack import PoseStack
from tmol.utility.weak_identity_cache import WeakIdentityLRU

_PBT_FLAG_CACHE: WeakIdentityLRU = WeakIdentityLRU(capacity=64)
_METAL_TOPO_CACHE: WeakIdentityLRU = WeakIdentityLRU(capacity=128)


def _block_type_flags(
    pbt: Any, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device.type, -1 if device.index is None else int(device.index))

    def _build() -> tuple[torch.Tensor, torch.Tensor]:
        max_atoms = int(pbt.max_n_atoms)
        virtual_rows = [
            [bool(getattr(a, "is_virtual", False)) for a in bt.atoms]
            + [False] * (max_atoms - int(bt.n_atoms))
            for bt in pbt.active_block_types
        ]
        small_rows = [
            int(bt.n_atoms) == 3
            and not bt.connections
            and not bt.properties.polymer.is_polymer
            for bt in pbt.active_block_types
        ]
        return (
            torch.tensor(virtual_rows, dtype=torch.bool, device=device),
            torch.tensor(small_rows, dtype=torch.bool, device=device),
        )

    return _PBT_FLAG_CACHE.get_or_create(pbt, key, _build)


def _metal_topology_plan(
    pose_stack: PoseStack,
    canonical_ordering: CanonicalOrdering,
    device: torch.device,
) -> tuple[tuple[int, ...], Any, torch.Tensor, torch.Tensor, Any, Any]:
    subkey = (
        device.type,
        -1 if device.index is None else int(device.index),
        tuple(pose_stack.block_type_ind64.detach().cpu().reshape(-1).tolist()),
    )

    def _build():
        n_poses, max_atoms = pose_stack.coords.shape[:2]
        tagged = copy.copy(pose_stack)
        tagged.coords = (
            torch.arange(n_poses * max_atoms, device=device, dtype=torch.float32)
            .reshape(n_poses, max_atoms, 1)
            .expand(n_poses, max_atoms, 3)
            .clone()
        )
        canonical = _canonical_form_from_pose_stack(canonical_ordering, tagged)
        labels = canonical.coords[..., 0].reshape(-1)
        # Keep both index arrays on device. Their order is immaterial as
        # long as the canonical and packed indices remain paired.
        selected = torch.where(torch.isfinite(labels))[0]
        packed_indices = labels[selected].long()
        declared, required = _declared_metal_sites(
            canonical.res_types, canonical.metal_sites, canonical.metal_coordination
        )
        return (
            tuple(canonical.coords.shape),
            canonical.res_types,
            selected,
            packed_indices,
            declared,
            required,
        )

    return _METAL_TOPO_CACHE.get_or_create_many(
        (pose_stack.inter_residue_connections, canonical_ordering), subkey, _build
    )


def rebuild_missing_atoms(
    pose_stack: PoseStack,
    atom_mask: Optional[torch.Tensor] = None,
    *,
    canonical_ordering: Optional[CanonicalOrdering] = None,
) -> PoseStack:
    """Rebuild missing leaf atoms, small-component hydrogens, and metal virtuals.

    A true mask entry requests reconstruction. Pass either a packed atom mask
    or a per-block mask. Omitting it selects nonfinite coordinates. Virtual
    atoms are always rebuilt. Unmasked, non-virtual atoms must be finite and
    retain both their exact input coordinates and gradients. Rebuilt atoms
    are fixed during differentiation. The input pose is unchanged.
    """
    pbt = pose_stack.packed_block_types
    types = pose_stack.block_type_ind64
    device = pose_stack.coords.device
    in_dtype = pose_stack.coords.dtype

    real_blocks = types >= 0
    clamped = types.clamp_min(0)
    counts = pbt.n_atoms[clamped]
    block_real = (
        torch.arange(pbt.max_n_atoms, device=device)[None, None] < counts[..., None]
    ) & real_blocks[..., None]
    block_hydrogen = pbt.atom_is_hydrogen[clamped].bool() & block_real
    virtual_bt, small_bt = _block_type_flags(pbt, device)
    block_virtual = virtual_bt[clamped] & block_real

    coords_in = pose_stack.coords
    coords32 = coords_in.detach().to(torch.float32)
    block = torch.zeros((*block_real.shape, 3), device=device, dtype=torch.float32)
    block[block_real] = coords32[pose_stack.real_atoms]

    if atom_mask is None:
        block_mask = block_real & (~torch.isfinite(block).all(dim=-1) | block_virtual)
    else:
        mask = atom_mask.to(device=device, dtype=torch.bool)
        if mask.shape == pose_stack.real_atoms.shape:
            block_mask = torch.zeros_like(block_real)
            block_mask[block_real] = mask[pose_stack.real_atoms]
        elif mask.shape == block_real.shape:
            block_mask = mask & block_real
        else:
            raise ValueError(
                f"atom_mask shape {tuple(mask.shape)} does not match pose_stack"
            )

    fixed = block_real & ~block_mask & ~block_virtual
    if not bool(torch.isfinite(block[fixed]).all()):
        raise ValueError("nonfinite coordinates in unmasked pose atoms")

    rebuild = block_mask | block_virtual
    if not bool(rebuild.any()):
        out = copy.copy(pose_stack)
        out.coords = coords_in.clone()
        return out

    block[rebuild] = float("nan")

    # 1. Build any masked heavy leaf atoms (e.g. terminal metal-donor oxygens) first.
    heavy_targets = block_mask & ~block_hydrogen & ~block_virtual
    if bool(heavy_targets.any()):
        completed, offsets, _, real, unbuilt = _build_missing_leaf_atoms(
            pbt,
            types,
            block_real,
            block,
            heavy_targets,
            pose_stack.inter_residue_connections,
            fail_on_missing_nonleaf_atoms=True,
        )
        packed_heavy = torch.zeros_like(pose_stack.real_atoms)
        packed_heavy[pose_stack.real_atoms] = heavy_targets[block_real]
        if (
            not torch.equal(offsets, pose_stack.block_coord_offset)
            or not torch.equal(real, pose_stack.real_atoms)
            or bool(unbuilt.any())
            or not bool(torch.isfinite(completed[packed_heavy]).all())
        ):
            raise ValueError("heavy leaf-atom construction left unresolved atoms")
        block[heavy_targets] = completed[packed_heavy]

    pending = rebuild & ~heavy_targets

    # 2. Orient declared metal coordination virtual sites from live donor coordinates.
    if bool(block_virtual.any()):
        ordering = (
            CanonicalOrdering.from_chemdb(pbt.chem_db)
            if canonical_ordering is None
            else canonical_ordering
        )
        cf_shape, res_types, selected, packed_indices, declared, required = (
            _metal_topology_plan(pose_stack, ordering, device)
        )
        coordinates = torch.full(
            cf_shape, float("nan"), dtype=torch.float32, device=device
        )
        packed_now = torch.full_like(coords32, float("nan"))
        packed_now[pose_stack.real_atoms] = block[block_real]
        coordinates.reshape(-1, 3)[selected] = packed_now.reshape(-1, 3)[packed_indices]
        _, assignments = _find_metal_geometries(
            ordering,
            pbt.chem_db,
            res_types,
            coordinates,
            declared_sites=declared,
            required_donors=required,
            find_additional=False,
        )
        block, pending = _place_site_virtuals(
            pbt, types, block, pending | block_virtual, assignments
        )

    # 3. Build declared hydrogens on 3-atom connection-free non-polymer components.
    small_targets = (
        pending & block_hydrogen & small_bt[clamped][..., None] & real_blocks[..., None]
    )
    if bool(small_targets.any()):
        packed_now = torch.zeros_like(coords32)
        packed_now[pose_stack.real_atoms] = block[block_real]
        packed_missing = torch.zeros_like(pose_stack.real_atoms)
        packed_missing[pose_stack.real_atoms] = pending[block_real]
        packed_targets = torch.zeros_like(pose_stack.real_atoms)
        packed_targets[pose_stack.real_atoms] = small_targets[block_real]
        completed, built = _build_missing_by_context(
            pbt,
            packed_now,
            packed_missing,
            packed_targets,
            pose_stack.block_coord_offset,
            pose_stack.block_type_ind,
            pose_stack.inter_residue_connections,
            heavy_only=False,
        )
        if not torch.equal(built, packed_targets) or not bool(
            torch.isfinite(completed[packed_targets]).all()
        ):
            raise ValueError(
                "small-component hydrogen construction left unresolved atoms"
            )
        if not torch.equal(completed[~packed_missing], packed_now[~packed_missing]):
            raise ValueError(
                "small-component hydrogen construction changed supplied atoms"
            )
        block = block.clone()
        block[small_targets] = completed[packed_targets]
        pending = pending & ~small_targets

    # 4. Build remaining missing leaf atoms / hydrogens.
    if bool(pending.any()):
        coords_out, offsets, _, real, unbuilt = _build_missing_leaf_atoms(
            pbt,
            types,
            block_real,
            block,
            pending,
            pose_stack.inter_residue_connections,
            fail_on_missing_nonleaf_atoms=True,
        )
        if not torch.equal(offsets, pose_stack.block_coord_offset) or not torch.equal(
            real, pose_stack.real_atoms
        ):
            raise ValueError("missing-atom construction changed packed topology")
        if bool(unbuilt.any()) or not bool(torch.isfinite(coords_out[real]).all()):
            raise ValueError(
                "missing-atom construction left unresolved or nonfinite atoms"
            )
    else:
        coords_out = torch.zeros_like(coords32)
        coords_out[pose_stack.real_atoms] = block[block_real]
        if not bool(torch.isfinite(coords_out[pose_stack.real_atoms]).all()):
            raise ValueError(
                "missing-atom construction left unresolved or nonfinite atoms"
            )

    final_coords = coords_out.to(in_dtype)
    packed_fixed = torch.zeros_like(pose_stack.real_atoms)
    packed_fixed[pose_stack.real_atoms] = fixed[block_real]

    if coords_in.requires_grad:
        final_coords = torch.where(packed_fixed[..., None], coords_in, final_coords)
    else:
        final_coords[packed_fixed] = coords_in[packed_fixed]
    out = copy.copy(pose_stack)
    out.coords = final_coords
    return out
