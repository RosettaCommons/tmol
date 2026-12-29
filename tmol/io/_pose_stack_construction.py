"""Torch canonical pose-stack construction and metal-coordination editing."""

from typing import Optional, Sequence

import attr
import numpy
import torch

from tmol_core.chemical import _site_connections, _site_metal
from tmol.io._canonical import (
    CanonicalForm,
    CanonicalOrdering,
    _canonical_form_from_pose_stack,
)
from tmol.io.details._canonical_details import (
    _find_cyclic_closures_host,
    _hydrogens_regenerated_info,
    _left_justify_canonical_form,
    _methyl_type_tables_host,
    _normalize_methyl_block_coords,
    _normalize_methyl_block_coords_host,
    _place_site_virtuals,
    _remap_atoms,
    _resolve_his_tautomerization_host,
    _take_block_type_atoms_from_canonical,
    _wire_block_types_with_host,
    _with_donor_patches,
)
from tmol.io.details._missing_atoms import _build_missing_leaf_atoms
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY, PDBInfo
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility._device import _numpy_from_tensors
from tmol_core.io.canonical_records import CanonicalResidueOrder
from tmol_core.io.canonical_selection import (
    resolve_canonical_variants_host,
    validate_canonical_coordinate_shape,
)
from tmol_core.io.metal_detection import (
    declared_metal_sites,
    metal_site_geometries,
    plan_metal_redetection,
)
from tmol_core.io.metal_geometry import _unit

_CANONICAL_FIELDS = tuple(attr.fields_dict(CanonicalForm))
# Positional fields of _left_justify_canonical_form after atom presence.
_BONDS = ("disulfides", "cyclic_bonds", "covalent_bonds", "res_not_connected")
_METADATA = (
    "res_labels",
    "residue_insertion_codes",
    "chain_labels",
    "atom_occupancy",
    "atom_b_factor",
)
_ASSEMBLE_OPTIONS = (
    "ligand_hydrogens",
    "find_additional_disulfides",
    "find_additional_cyclic_closures",
    "find_additional_metal_coordination",
    "require_all_metal_donors",
    "return_chain_ind",
    "return_atom_mapping",
    "return_block_has_missing_atoms",
    "packer_atoms",
)


def _opt_numpy(value):
    if value is None:
        return None
    return (
        value.detach().cpu().numpy()
        if isinstance(value, torch.Tensor)
        else numpy.asarray(value)
    )


def _assemble_canonical_pose(  # noqa: C901
    canonical_ordering: CanonicalOrdering,
    pbt: PackedBlockTypes,
    chains_np: numpy.ndarray,
    types_np: numpy.ndarray,
    coords: torch.Tensor | numpy.ndarray,
    fields: dict,
    *,
    chain_id: torch.Tensor | None = None,
    ligand_hydrogens: str = "names",
    find_additional_disulfides: Optional[bool] = True,
    find_additional_cyclic_closures: Optional[bool] = True,
    find_additional_metal_coordination: bool = True,
    require_all_metal_donors: bool = False,
    return_chain_ind: bool = False,
    return_atom_mapping: bool = False,
    return_block_has_missing_atoms: bool = False,
    return_pose_at_is_real: bool = False,
    packer_atoms=None,
):
    tensor_coords = isinstance(coords, torch.Tensor)
    if tensor_coords:
        present = ~torch.isnan(coords).any(dim=3)
    elif coords.ndim == 4 and coords.shape[3] == 3:
        # Avoid a short-axis reduction for every xyz triplet.
        x, y, z = numpy.moveaxis(numpy.isnan(coords), -1, 0)
        present = ~(x | y | z)
    else:
        present = numpy.all(~numpy.isnan(coords), axis=3)
    layout = CanonicalResidueOrder(types_np)
    sites, donors = declared_metal_sites(
        layout.remap(_opt_numpy(fields.get("metal_sites")), (1,)),
        layout.remap(_opt_numpy(fields.get("metal_coordination")), (1, 3)),
    )
    chains = chains_np if chain_id is None else chain_id
    aligned = {name: _opt_numpy(fields.get(name)) for name in _BONDS}
    aligned.update({name: fields.get(name) for name in _METADATA})
    if types_np.shape[1] != 1:
        chains, types_np, coords, present, *values = _left_justify_canonical_form(
            chains, types_np, coords, present, *aligned.values(), layout=layout
        )
        aligned = dict(zip(aligned, values, strict=True))
        chains_np = chains if chain_id is None else layout.take(chains_np, -1)

    xyz_np, present_np = (
        _numpy_from_tensors(coords, present) if tensor_coords else (coords, present)
    )
    validate_canonical_coordinate_shape(xyz_np.shape)
    device = pbt.device if chain_id is None else chain_id.device
    coords_t, atom_is_present_t = (coords, present) if tensor_coords else (None, None)
    chain_id_t = chains if chain_id is not None else None
    methyl_branch_is_equivalent_np = layout.take(
        _opt_numpy(fields.get("methyl_branch_is_equivalent")), False
    )

    def _apply_swaps(swaps):
        nonlocal coords_t, atom_is_present_t
        if coords_t is not None:
            coords_t, atom_is_present_t = coords_t.clone(), atom_is_present_t.clone()
            for pose, res, a, b in swaps:
                coords_t[pose, res, [a, b]] = coords_t[pose, res, [b, a]]
                atom_is_present_t[pose, res, [a, b]] = atom_is_present_t[
                    pose, res, [b, a]
                ]

    def _apply_his_remaps(remaps):
        nonlocal coords_t, atom_is_present_t
        if coords_t is not None:
            coords_t, atom_is_present_t = _remap_atoms(
                coords_t, atom_is_present_t, remaps
            )

    (
        pbt,
        found_dslf_np,
        variants_np,
        resolved_coords_np,
        resolved_present_np,
        metal_assignments,
        metal_rows,
        _,
    ) = resolve_canonical_variants_host(
        canonical_ordering,
        pbt,
        types_np,
        xyz_np,
        present_np,
        disulfides=aligned["disulfides"],
        find_additional_disulfides=find_additional_disulfides,
        explicit_protonation=layout.take(
            _opt_numpy(fields.get("protonation_variants")), -1
        ),
        declared_metal_sites=sites,
        required_metal_donors=donors,
        find_additional_metal_coordination=find_additional_metal_coordination,
        require_all_metal_donors=require_all_metal_donors,
        extra_bonds=aligned["covalent_bonds"],
        grow_palette=lambda cur, patches, _mcls: _with_donor_patches(cur, patches),
        resolve_histidine=lambda obs, t, v, pres, his_rows: _resolve_his_tautomerization_host(
            canonical_ordering,
            t,
            v,
            obs,
            pres,
            his_rows,
            device=device,
            on_remaps=_apply_his_remaps,
        ),
        on_metal_swaps=_apply_swaps,
        skip_single_res_disulfide=True,
    )
    cyclic_closures_np = _find_cyclic_closures_host(
        canonical_ordering,
        chains_np,
        types_np,
        resolved_coords_np,
        aligned["cyclic_bonds"],
        find_additional_cyclic_closures,
    )

    (
        block_types32,
        block_types64,
        inter_residue_connections,
        inter_residue_connections64,
        uploaded_chain_id,
        inter_block_bondsep,
        selected_host,
        _,
    ) = _wire_block_types_with_host(
        canonical_ordering,
        pbt,
        upload_chains=chains_np if chain_id_t is None else None,
        present=resolved_present_np,
        chains=chains_np,
        types=types_np,
        variants=variants_np,
        disulfides=found_dslf_np,
        gaps=aligned["res_not_connected"],
        cycles=cyclic_closures_np,
        covalent_bonds=aligned["covalent_bonds"],
        metal_rows=metal_rows,
    )

    if coords_t is None:
        coords_t = torch.as_tensor(
            resolved_coords_np, dtype=torch.float32, device=device
        )
        atom_is_present_t = (
            torch.from_numpy(resolved_present_np)
            if device.type == "cpu"
            else ~torch.isnan(coords_t).any(dim=3)
        )
    if chain_id_t is None:
        chain_id_t = uploaded_chain_id

    block_coords, missing_atoms, real_atoms, real_can_inds, _, _ = (
        _take_block_type_atoms_from_canonical(
            pbt,
            block_types64,
            coords_t,
            atom_is_present_t,
            ligand_hydrogens=ligand_hydrogens,
            return_real_can_inds=return_atom_mapping,
            _selected_host=selected_host,
        )
    )

    bt_host_safe = numpy.maximum(selected_host, 0)
    real_host = (selected_host != -1)[..., None] & pbt.host_data.atom_is_real[
        bt_host_safe
    ]
    can_inds_host = pbt._canonical_selection_host.bt_canonical_atom_ind_map[
        bt_host_safe
    ]
    missing_host = (
        real_host.copy()
        if resolved_coords_np.shape[2] == 0
        else real_host
        & (
            (can_inds_host < 0)
            | ~numpy.take_along_axis(
                resolved_present_np, numpy.maximum(can_inds_host, 0), axis=2
            )
        )
    )

    any_regen, _, regen_flags_host = _hydrogens_regenerated_info(pbt)
    methyl_perm = None
    if any_regen and bool(
        numpy.any(regen_flags_host & (_methyl_type_tables_host(pbt)[1] != 0))
    ):
        block_coords, methyl_perm = _normalize_methyl_block_coords(
            pbt,
            block_types64,
            block_coords,
            missing_atoms,
            (
                None
                if methyl_branch_is_equivalent_np is None
                else torch.as_tensor(
                    methyl_branch_is_equivalent_np, dtype=torch.bool, device=device
                )
            ),
        )
        perm_np = None if methyl_perm is None else methyl_perm.cpu().numpy()
    elif (
        perm_np := _normalize_methyl_block_coords_host(
            pbt,
            selected_host,
            resolved_coords_np,
            can_inds_host,
            missing_host,
            methyl_branch_is_equivalent_np,
        )
    ) is not None:
        methyl_perm = torch.as_tensor(perm_np, dtype=torch.int64, device=device)
        block_coords = torch.gather(
            block_coords, 2, methyl_perm[..., None].expand_as(block_coords)
        )

    if methyl_perm is not None:
        missing_atoms = torch.gather(missing_atoms, 2, methyl_perm)
        missing_host = numpy.take_along_axis(missing_host, perm_np, axis=2)
        if return_atom_mapping:
            can_inds = pbt.canonical_ordering_annotation.bt_canonical_atom_ind_map[
                block_types64.clamp_min(0)
            ]
            real_can_inds = torch.gather(can_inds, 2, methyl_perm)[real_atoms]

    block_coords, missing_atoms = _place_site_virtuals(
        pbt,
        block_types64,
        block_coords,
        missing_atoms,
        metal_assignments,
        _selected_host=selected_host,
        _missing_host=None if any_regen else missing_host,
    )
    (
        pose_stack_coords,
        block_coord_offset,
        _,
        pose_at_is_real,
        block_has_missing_atoms,
    ) = _build_missing_leaf_atoms(
        pbt,
        block_types64,
        real_atoms,
        block_coords,
        missing_atoms,
        inter_residue_connections,
        fail_on_missing_nonleaf_atoms=not return_block_has_missing_atoms,
        packer_atoms=packer_atoms,
        _selected_host=selected_host,
    )
    del block_coords, missing_atoms

    atom_occupancy, atom_b_factor = aligned["atom_occupancy"], aligned["atom_b_factor"]
    if atom_occupancy is not None or atom_b_factor is not None:
        pose, block, local = numpy.nonzero(real_host)
        if perm_np is not None:
            local = perm_np[pose, block, local]
        source = pose, block, can_inds_host[pose, block, local]
        counts_host = numpy.where(
            selected_host >= 0, pbt.host_data.n_atoms[bt_host_safe], 0
        ).sum(axis=1, keepdims=True)
        pose_at_is_real_np = numpy.arange(pose_stack_coords.shape[1]) < counts_host

    def _pack_atom_meta(values, default):
        out = numpy.full(pose_stack_coords.shape[:2], default, dtype=numpy.float32)
        if values is not None:
            out[pose_at_is_real_np] = values[source]
        return out

    block_coord_offset64 = block_coord_offset.to(torch.int64)
    ps = PoseStack(
        packed_block_types=pbt,
        coords=pose_stack_coords,
        block_coord_offset=block_coord_offset,
        block_coord_offset64=block_coord_offset64,
        inter_residue_connections=inter_residue_connections,
        inter_residue_connections64=inter_residue_connections64,
        inter_block_bondsep=inter_block_bondsep,
        block_type_ind=block_types32,
        block_type_ind64=block_types64,
        chain_id=chain_id_t,
        chain_id64=chain_id_t.to(torch.int64),
        pdb_info=PDBInfo(
            residue_labels=aligned["res_labels"],
            residue_insertion_codes=aligned["residue_insertion_codes"],
            chain_labels=aligned["chain_labels"],
            atom_occupancy=_pack_atom_meta(atom_occupancy, DEFAULT_ATOM_OCCUPANCY),
            atom_b_factor=_pack_atom_meta(atom_b_factor, DEFAULT_ATOM_B_FACTOR),
            metal_origins=layout.take(fields.get("metal_origins"), None),
            residue_annotations=layout.take(fields.get("residue_annotations")),
        ),
        constraint_set=None,
        device=pbt.device,
    )

    opt_return_vals = {}
    if return_chain_ind:
        opt_return_vals["chain_ind"] = chain_id_t
    if return_atom_mapping:
        nz_p, nz_b, nz_a = torch.nonzero(real_atoms, as_tuple=True)
        opt_return_vals["can_atom_mapping"] = torch.stack(
            (nz_p, nz_b, real_can_inds), dim=1
        )
        opt_return_vals["ps_atom_mapping"] = torch.stack(
            (nz_p, block_coord_offset64[nz_p, nz_b] + nz_a), dim=1
        )
    if return_block_has_missing_atoms:
        opt_return_vals["block_has_missing_atoms"] = block_has_missing_atoms
    if return_pose_at_is_real:
        opt_return_vals["_pose_at_is_real"] = pose_at_is_real
    return (ps, opt_return_vals) if opt_return_vals else ps


def _pose_stack_from_host_canonical_form(
    canonical_ordering: CanonicalOrdering,
    pbt: PackedBlockTypes,
    fields: dict,
    *,
    coords_tensor: Optional[torch.Tensor] = None,
    **kwargs,
):
    """Build a PoseStack directly from host canonical plan fields without H2D/D2H ping-pong."""
    chains_np = numpy.asarray(fields["chain_id"], dtype=numpy.int32)
    types_np = numpy.asarray(fields["res_types"], dtype=numpy.int32)
    coords = (
        numpy.asarray(fields["coords"], dtype=numpy.float32)
        if coords_tensor is None
        else coords_tensor
    )
    assert types_np.shape == chains_np.shape == coords.shape[:2]
    assert coords_tensor is None or coords.device == pbt.device
    assert coords.shape[2] == canonical_ordering.max_n_canonical_atoms
    return _assemble_canonical_pose(
        canonical_ordering, pbt, chains_np, types_np, coords, fields, **kwargs
    )


@_validate_args
def _pose_stack_from_canonical_form(  # noqa: C901
    canonical_ordering: CanonicalOrdering,
    pbt: PackedBlockTypes,
    chain_id: Tensor[torch.int32][:, :],
    res_types: Tensor[torch.int32][:, :],
    coords: Tensor[torch.float32][:, :, :, 3],
    res_labels: Optional[NDArray[int][:, :]],
    res_ins_codes: Optional[NDArray[object][:, :]],
    chain_labels: Optional[NDArray[object][:, :]],
    atom_occupancy: Optional[NDArray[numpy.float32][:, :, :]] = None,
    atom_b_factor: Optional[NDArray[numpy.float32][:, :, :]] = None,
    disulfides: Optional[Tensor[torch.int64][:, 3]] = None,
    res_not_connected: Optional[Tensor[torch.bool][:, :, 2]] = None,
    cyclic_bonds: Optional[Tensor[torch.int64][:, 3]] = None,
    covalent_bonds: Optional[Tensor[torch.int64][:, 5]] = None,
    metal_sites: Optional[Tensor[torch.int64][:, 3]] = None,
    metal_coordination: Optional[Tensor[torch.int64][:, 5]] = None,
    metal_origins: Optional[NDArray[object][:, :]] = None,
    residue_annotations: Optional[numpy.ndarray] = None,
    protonation_variants: Optional[Tensor[torch.int64][:, :]] = None,
    methyl_branch_is_equivalent: Optional[Tensor[torch.bool][:, :]] = None,
    *,
    ligand_hydrogens: str = "names",
    find_additional_disulfides: Optional[bool] = True,
    find_additional_cyclic_closures: Optional[bool] = True,
    find_additional_metal_coordination: bool = True,
    require_all_metal_donors: bool = False,
    return_chain_ind: bool = False,
    return_atom_mapping: bool = False,
    return_block_has_missing_atoms: bool = False,
    packer_atoms=None,
    _return_pose_at_is_real: bool = False,
):
    """Build a PoseStack from canonical-ordering tensors."""
    assert chain_id.device == res_types.device == coords.device
    shape = chain_id.shape
    assert res_types.shape == shape and coords.shape[:2] == shape
    assert coords.shape[2] == canonical_ordering.max_n_canonical_atoms
    # Canonical form fields share the argument names except for insertion codes.
    args = dict(locals(), residue_insertion_codes=res_ins_codes)
    for name in (*_METADATA, "res_not_connected"):
        assert args[name] is None or args[name].shape[:2] == shape
    types_np, chains_np = _numpy_from_tensors(res_types, chain_id)
    return _assemble_canonical_pose(
        canonical_ordering,
        pbt,
        chains_np,
        types_np,
        coords,
        {name: args[name] for name in _CANONICAL_FIELDS},
        chain_id=chain_id,
        return_pose_at_is_real=_return_pose_at_is_real,
        **{name: args[name] for name in _ASSEMBLE_OPTIONS},
    )


# ---- Metal coordination editing ----


def _rows(metal_coordination):
    return (
        []
        if metal_coordination is None
        else [tuple(r) for r in metal_coordination.tolist()]
    )


def _block_type(pose_stack, pose, res):
    bt_ind = int(pose_stack.block_type_ind64[pose, res])
    if bt_ind < 0:
        raise ValueError(f"pose {pose} has no residue {res}")
    return pose_stack.packed_block_types.active_block_types[bt_ind]


def _closest_open_site(pose_stack, pose, metal, donor, atom, open_sites):
    metal_bt = _block_type(pose_stack, pose, metal)
    if not any(site.site_virts for site in metal_bt.metal_sites):
        return open_sites[0]
    xyz = pose_stack.coords[pose].detach().cpu().numpy().astype(numpy.float64)
    offset = int(pose_stack.block_coord_offset64[pose, metal])
    donor_bt = _block_type(pose_stack, pose, donor)
    donor_xyz = xyz[
        int(pose_stack.block_coord_offset64[pose, donor]) + donor_bt.atom_to_idx[atom]
    ]

    def alignment(k):
        site, local = _site_metal(metal_bt, k)
        m_xyz = xyz[offset + metal_bt.atom_to_idx[site.metal_atom]]
        ray = xyz[offset + metal_bt.atom_to_idx[site.site_virts[local]]] - m_xyz
        return _unit(ray) @ _unit(donor_xyz - m_xyz)

    return max(open_sites, key=alignment)


def _rebuild_with_rows(canonical_ordering, pose_stack, edit_fn, preserve_dtype=False):
    dtype = pose_stack.coords.dtype
    cast = preserve_dtype and dtype != torch.float32
    ps = (
        attr.evolve(pose_stack, coords=pose_stack.coords.float())
        if cast
        else pose_stack
    )
    edited = edit_fn(
        _canonical_form_from_pose_stack(canonical_ordering, ps, chain_id=ps.chain_id)
    )
    if edited is None:
        return pose_stack
    cf, rows = edited
    coord = (
        torch.tensor(rows, dtype=torch.int64, device=ps.device).view(-1, 5)
        if rows
        else None
    )
    out = _pose_stack_from_canonical_form(
        canonical_ordering,
        ps.packed_block_types,
        *attr.evolve(cf, metal_coordination=coord),
        ligand_hydrogens="input",
        find_additional_disulfides=False,
        find_additional_cyclic_closures=False,
        find_additional_metal_coordination=False,
    )
    return attr.evolve(out, coords=out.coords.to(dtype)) if cast else out


def _add_metal_coordination(
    canonical_ordering: CanonicalOrdering,
    pose_stack: PoseStack,
    pose: int,
    metal: int,
    donor: int,
    atom: str,
    site: Optional[int] = None,
) -> PoseStack:
    def _edit(cf):
        rows = _rows(cf.metal_coordination)
        metal_bt = _block_type(pose_stack, pose, metal)
        if not metal_bt.metal_sites:
            raise ValueError(f"residue {metal} ({metal_bt.name}) is not a metal")
        filled = {s for p, m, s, _, _ in rows if (p, m) == (pose, metal)}
        open_sites = [
            k for k in range(len(_site_connections(metal_bt))) if k not in filled
        ]
        if site is None:
            if not open_sites:
                raise ValueError(f"{metal_bt.name} at residue {metal} has no open site")
            chosen = _closest_open_site(
                pose_stack, pose, metal, donor, atom, open_sites
            )
        elif site not in open_sites:
            raise ValueError(f"site {site} of {metal_bt.name} is not open")
        else:
            chosen = site

        donor_bt = _block_type(pose_stack, pose, donor)
        index = canonical_ordering.restypes_atom_index_mapping[donor_bt.io_equiv_class]
        rows.append((pose, metal, chosen, donor, index[atom]))
        is_h = pose_stack.packed_block_types.atom_is_hydrogen[
            int(pose_stack.block_type_ind64[pose, donor])
        ]
        donor_atom = donor_bt.atom_to_idx[atom]
        h_slots = [
            index[donor_bt.atoms[int(b)].name]
            for a, b in donor_bt.bond_indices.tolist()
            if a == donor_atom and bool(is_h[b]) and donor_bt.atoms[b].name in index
        ]
        if h_slots:
            coords = cf.coords.clone()
            coords[pose, donor, h_slots] = float("nan")
            cf = attr.evolve(cf, coords=coords)
        return cf, rows

    return _rebuild_with_rows(canonical_ordering, pose_stack, _edit)


def _remove_metal_coordination(
    canonical_ordering: CanonicalOrdering,
    pose_stack: PoseStack,
    pose: int,
    metal: int,
    site: int,
) -> PoseStack:
    def _edit(cf):
        rows = _rows(cf.metal_coordination)
        kept = [r for r in rows if r[:3] != (pose, metal, site)]
        if len(kept) == len(rows):
            raise ValueError(f"site {site} of residue {metal} is not filled")
        return cf, kept

    return _rebuild_with_rows(canonical_ordering, pose_stack, _edit)


def redetect_metal_coordination(
    pose_stack: PoseStack,
    *,
    protonated_donors: Optional[Tensor[torch.bool][:, :]] = None,
    tolerance: float = 0.55,
    only_donor_blocks: Sequence[int] | None = None,
    drop_existing: bool | Sequence[int] = False,
    canonical_ordering: Optional[CanonicalOrdering] = None,
) -> PoseStack:
    """Update metal coordination from the current coordinates."""
    plan = plan_metal_redetection(
        pose_stack,
        canonical_ordering,
        protonated_donors=protonated_donors,
        tolerance=tolerance,
        only_donor_blocks=only_donor_blocks,
        drop_existing=drop_existing,
    )
    if plan is None:
        return pose_stack
    co, sites, rows, cf_coords = plan
    dev = pose_stack.device
    return _rebuild_with_rows(
        co,
        pose_stack,
        lambda cf: (
            attr.evolve(
                cf,
                coords=torch.from_numpy(cf_coords).to(
                    device=dev, dtype=cf.coords.dtype
                ),
                metal_sites=torch.tensor(sites, dtype=torch.int64, device=dev),
            ),
            rows,
        ),
        preserve_dtype=True,
    )


def _without_metal_coordination(
    pose_stack: PoseStack,
    blocks,
    canonical_ordering: Optional[CanonicalOrdering] = None,
) -> PoseStack:
    if not metal_site_geometries(
        pose_stack.packed_block_types, pose_stack.block_type_ind.cpu().numpy()
    ):
        return pose_stack
    co = canonical_ordering or CanonicalOrdering.from_chemdb(
        pose_stack.packed_block_types.chem_db
    )
    released = {int(block) for block in blocks}

    def _drop(cf):
        rows = _rows(cf.metal_coordination)
        kept = [r for r in rows if r[1] not in released and r[3] not in released]
        return None if len(kept) == len(rows) else (cf, kept)

    return _rebuild_with_rows(co, pose_stack, _drop, preserve_dtype=True)
