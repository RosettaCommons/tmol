"""Torch canonical pose-stack construction and metal-coordination editing."""

from typing import Optional, Sequence

import attr
import numpy
import torch

from tmol_core.chemical import _site_connections, _site_metal
from tmol.io._canonical import CanonicalOrdering, _canonical_form_from_pose_stack
from tmol.io.details._canonical_details import (
    _find_cyclic_closures_host,
    _hydrogens_regenerated_info,
    _left_justify_canonical_form,
    _methyl_type_tables_host,
    _normalize_methyl_block_coords,
    _normalize_methyl_block_coords_host,
    _place_site_virtuals,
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


def _opt_numpy(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return numpy.asarray(value)


def _build_pose_stack_from_canonical_host(  # noqa: C901
    canonical_ordering: CanonicalOrdering,
    pbt: PackedBlockTypes,
    device: torch.device,
    chains_np: numpy.ndarray,
    types_np: numpy.ndarray,
    xyz_np: numpy.ndarray,
    present_np: numpy.ndarray,
    *,
    coords_t: Optional[torch.Tensor] = None,
    atom_is_present_t: Optional[torch.Tensor] = None,
    chain_id_t: Optional[torch.Tensor] = None,
    res_labels: Optional[numpy.ndarray] = None,
    res_ins_codes: Optional[numpy.ndarray] = None,
    chain_labels: Optional[numpy.ndarray] = None,
    atom_occupancy: Optional[numpy.ndarray] = None,
    atom_b_factor: Optional[numpy.ndarray] = None,
    disulfides_np: Optional[numpy.ndarray] = None,
    res_not_connected_np: Optional[numpy.ndarray] = None,
    cyclic_bonds_np: Optional[numpy.ndarray] = None,
    covalent_bonds_np: Optional[numpy.ndarray] = None,
    metal_origins: Optional[numpy.ndarray] = None,
    residue_annotations: Optional[numpy.ndarray] = None,
    protonation_variants_np: Optional[numpy.ndarray] = None,
    methyl_branch_is_equivalent_np: Optional[numpy.ndarray] = None,
    declared_metal_sites_map,
    required_metal_donors,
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
    validate_canonical_coordinate_shape(xyz_np.shape)

    def _apply_swaps(swaps):
        nonlocal coords_t, atom_is_present_t, xyz_np, present_np
        xyz_np, present_np = xyz_np.copy(), present_np.copy()
        for pose, res, a, b in swaps:
            xyz_np[pose, res, [a, b]] = xyz_np[pose, res, [b, a]]
            present_np[pose, res, [a, b]] = present_np[pose, res, [b, a]]
        if coords_t is not None:
            coords_t, atom_is_present_t = coords_t.clone(), atom_is_present_t.clone()
            for pose, res, a, b in swaps:
                coords_t[pose, res, [a, b]] = coords_t[pose, res, [b, a]]
                atom_is_present_t[pose, res, [a, b]] = atom_is_present_t[
                    pose, res, [b, a]
                ]

    def _apply_his_remaps(remaps):
        nonlocal coords_t, atom_is_present_t
        if coords_t is not None and remaps:
            orig_coords = coords_t
            orig_present = atom_is_present_t
            coords_t = orig_coords.clone()
            atom_is_present_t = orig_present.clone()
            for pose, res, dst_i, src_i in remaps:
                coords_t[pose, res, dst_i] = orig_coords[pose, res, src_i]
                atom_is_present_t[pose, res, dst_i] = orig_present[pose, res, src_i]

    def _resolve_his(obs, t, v, pres, his_rows):
        return _resolve_his_tautomerization_host(
            canonical_ordering,
            t,
            v,
            obs,
            pres,
            his_rows,
            device=device,
            on_remaps=_apply_his_remaps,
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
        disulfides=disulfides_np,
        find_additional_disulfides=find_additional_disulfides,
        explicit_protonation=protonation_variants_np,
        declared_metal_sites=declared_metal_sites_map,
        required_metal_donors=required_metal_donors,
        find_additional_metal_coordination=find_additional_metal_coordination,
        require_all_metal_donors=require_all_metal_donors,
        extra_bonds=covalent_bonds_np,
        grow_palette=lambda cur, patches, _mcls: _with_donor_patches(cur, patches),
        resolve_histidine=_resolve_his,
        on_metal_swaps=_apply_swaps,
        skip_single_res_disulfide=True,
    )
    cyclic_closures_np = _find_cyclic_closures_host(
        canonical_ordering,
        chains_np,
        types_np,
        resolved_coords_np,
        cyclic_bonds_np,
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
        gaps=res_not_connected_np,
        cycles=cyclic_closures_np,
        covalent_bonds=covalent_bonds_np,
        metal_rows=metal_rows,
    )

    if coords_t is None:
        coords_t = torch.as_tensor(
            resolved_coords_np, dtype=torch.float32, device=device
        )
    if atom_is_present_t is None:
        atom_is_present_t = torch.all(torch.logical_not(torch.isnan(coords_t)), dim=3)
    if chain_id_t is None:
        chain_id_t = uploaded_chain_id

    (
        block_coords,
        missing_atoms,
        real_atoms,
        real_can_inds,
        atom_occupancy,
        atom_b_factor,
    ) = _take_block_type_atoms_from_canonical(
        pbt,
        block_types64,
        coords_t,
        atom_is_present_t,
        atom_occupancy,
        atom_b_factor,
        ligand_hydrogens=ligand_hydrogens,
        return_real_can_inds=return_atom_mapping,
        _selected_host=selected_host,
    )

    bt_host_safe = numpy.maximum(selected_host, 0)
    real_host = (selected_host != -1)[..., None] & pbt.host_data.atom_is_real[
        bt_host_safe
    ]
    can_inds_host = pbt._canonical_selection_host.bt_canonical_atom_ind_map[
        bt_host_safe
    ]
    if resolved_coords_np.shape[2] == 0:
        missing_host = real_host.copy()
    else:
        missing_host = real_host & (
            (can_inds_host < 0)
            | ~numpy.take_along_axis(
                resolved_present_np, numpy.maximum(can_inds_host, 0), axis=2
            )
        )

    any_regen, _, regen_flags_host = _hydrogens_regenerated_info(pbt)
    _, desired_host, _ = _methyl_type_tables_host(pbt)
    if any_regen and bool(numpy.any(regen_flags_host & (desired_host != 0))):
        methyl_allowed_t = (
            None
            if methyl_branch_is_equivalent_np is None
            else torch.as_tensor(
                methyl_branch_is_equivalent_np, dtype=torch.bool, device=device
            )
        )
        block_coords, methyl_perm = _normalize_methyl_block_coords(
            pbt, block_types64, block_coords, missing_atoms, methyl_allowed_t
        )
        perm_np = None if methyl_perm is None else methyl_perm.cpu().numpy()
    else:
        perm_np = _normalize_methyl_block_coords_host(
            pbt,
            selected_host,
            resolved_coords_np,
            can_inds_host,
            missing_host,
            methyl_branch_is_equivalent_np,
        )
        if perm_np is not None:
            methyl_perm = torch.as_tensor(perm_np, dtype=torch.int64, device=device)
            block_coords = torch.gather(
                block_coords, 2, methyl_perm[..., None].expand_as(block_coords)
            )
        else:
            methyl_perm = None

    if methyl_perm is not None:
        missing_atoms = torch.gather(missing_atoms, 2, methyl_perm)
        missing_host = numpy.take_along_axis(missing_host, perm_np, axis=2)
        if return_atom_mapping:
            can_inds = pbt.canonical_ordering_annotation.bt_canonical_atom_ind_map[
                block_types64.clamp_min(0)
            ]
            real_can_inds = torch.gather(can_inds, 2, methyl_perm)[real_atoms]
        for metadata in (atom_occupancy, atom_b_factor):
            if metadata is not None:
                metadata[:] = numpy.take_along_axis(metadata, perm_np, axis=2)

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
        _real_block_atoms,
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

    if atom_occupancy is not None or atom_b_factor is not None:
        n_atoms_host = numpy.where(
            selected_host >= 0, pbt.host_data.n_atoms[bt_host_safe], 0
        )
        counts_host = n_atoms_host.sum(axis=1, keepdims=True)
        pose_at_is_real_np = numpy.arange(pose_stack_coords.shape[1]) < counts_host

    def _pack_atom_meta(values, default):
        out = numpy.full(pose_stack_coords.shape[:2], default, dtype=numpy.float32)
        if values is not None:
            out[pose_at_is_real_np] = values[real_host]
        return out

    occ_layout = _pack_atom_meta(atom_occupancy, DEFAULT_ATOM_OCCUPANCY)
    b_layout = _pack_atom_meta(atom_b_factor, DEFAULT_ATOM_B_FACTOR)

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
            residue_labels=res_labels,
            residue_insertion_codes=res_ins_codes,
            chain_labels=chain_labels,
            atom_occupancy=occ_layout,
            atom_b_factor=b_layout,
            metal_origins=metal_origins,
            residue_annotations=residue_annotations,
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
    device = pbt.device
    chains_np = numpy.asarray(fields["chain_id"], dtype=numpy.int32)
    types_np = numpy.asarray(fields["res_types"], dtype=numpy.int32)
    shape = chains_np.shape
    assert types_np.shape == shape

    res_labels = fields.get("res_labels")
    res_ins_codes = fields.get("residue_insertion_codes")
    chain_labels = fields.get("chain_labels")
    atom_occupancy = fields.get("atom_occupancy")
    atom_b_factor = fields.get("atom_b_factor")
    disulfides_np = _opt_numpy(fields.get("disulfides"))
    res_not_connected_np = _opt_numpy(fields.get("res_not_connected"))
    cyclic_bonds_np = _opt_numpy(fields.get("cyclic_bonds"))
    covalent_bonds_np = _opt_numpy(fields.get("covalent_bonds"))
    metal_sites_np = _opt_numpy(fields.get("metal_sites"))
    metal_coordination_np = _opt_numpy(fields.get("metal_coordination"))
    metal_origins = fields.get("metal_origins")
    residue_annotations = fields.get("residue_annotations")
    protonation_variants_np = _opt_numpy(fields.get("protonation_variants"))
    methyl_branch_is_equivalent_np = _opt_numpy(
        fields.get("methyl_branch_is_equivalent")
    )

    if coords_tensor is not None:
        assert coords_tensor.device == device
        assert coords_tensor.shape[:2] == shape
        assert coords_tensor.shape[2] == canonical_ordering.max_n_canonical_atoms
        coords_t = coords_tensor
        atom_is_present_t = torch.all(torch.logical_not(torch.isnan(coords_t)), dim=3)
    else:
        xyz_raw = numpy.asarray(fields["coords"], dtype=numpy.float32)
        assert xyz_raw.shape[:2] == shape
        assert xyz_raw.shape[2] == canonical_ordering.max_n_canonical_atoms
        coords_t = None
        atom_is_present_t = None
        present_raw = numpy.all(~numpy.isnan(xyz_raw), axis=3)

    layout = CanonicalResidueOrder(types_np)
    protonation_variants_np = layout.take(protonation_variants_np, -1)
    methyl_branch_is_equivalent_np = layout.take(methyl_branch_is_equivalent_np, False)
    metal_origins = layout.take(metal_origins, None)
    residue_annotations = layout.take(residue_annotations)
    declared_metal_sites_map, required_metal_donors = declared_metal_sites(
        layout.remap(metal_sites_np, (1,)),
        layout.remap(metal_coordination_np, (1, 3)),
    )
    if types_np.shape[1] != 1:
        (
            chains_np,
            types_np,
            coords_out,
            present_out,
            disulfides_np,
            cyclic_bonds_np,
            covalent_bonds_np,
            res_not_connected_np,
            res_labels,
            res_ins_codes,
            chain_labels,
            atom_occupancy,
            atom_b_factor,
        ) = _left_justify_canonical_form(
            chains_np,
            types_np,
            coords_t if coords_t is not None else xyz_raw,
            atom_is_present_t if coords_t is not None else present_raw,
            disulfides_np,
            cyclic_bonds_np,
            covalent_bonds_np,
            res_not_connected_np,
            res_labels,
            res_ins_codes,
            chain_labels,
            atom_occupancy,
            atom_b_factor,
            layout=layout,
        )
        if coords_t is not None:
            coords_t, atom_is_present_t = coords_out, present_out
        else:
            xyz_np, present_np = coords_out, present_out
    elif coords_t is None:
        xyz_np, present_np = xyz_raw, present_raw

    if coords_t is not None:
        xyz_np, present_np = _numpy_from_tensors(coords_t, atom_is_present_t)

    return _build_pose_stack_from_canonical_host(
        canonical_ordering,
        pbt,
        device,
        chains_np,
        types_np,
        xyz_np,
        present_np,
        coords_t=coords_t,
        atom_is_present_t=atom_is_present_t,
        chain_id_t=None,
        res_labels=res_labels,
        res_ins_codes=res_ins_codes,
        chain_labels=chain_labels,
        atom_occupancy=atom_occupancy,
        atom_b_factor=atom_b_factor,
        disulfides_np=disulfides_np,
        res_not_connected_np=res_not_connected_np,
        cyclic_bonds_np=cyclic_bonds_np,
        covalent_bonds_np=covalent_bonds_np,
        metal_origins=metal_origins,
        residue_annotations=residue_annotations,
        protonation_variants_np=protonation_variants_np,
        methyl_branch_is_equivalent_np=methyl_branch_is_equivalent_np,
        declared_metal_sites_map=declared_metal_sites_map,
        required_metal_donors=required_metal_donors,
        **kwargs,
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
    for arr in (
        res_labels,
        res_ins_codes,
        chain_labels,
        atom_occupancy,
        atom_b_factor,
        res_not_connected,
    ):
        assert arr is None or arr.shape[:2] == shape

    device = res_types.device
    atom_is_present = torch.all(torch.logical_not(torch.isnan(coords)), dim=3)
    types_np, chains_np = _numpy_from_tensors(res_types, chain_id)
    layout = CanonicalResidueOrder(types_np)
    protonation_variants_np = layout.take(_opt_numpy(protonation_variants), -1)
    methyl_branch_is_equivalent_np = layout.take(
        _opt_numpy(methyl_branch_is_equivalent), False
    )
    metal_origins = layout.take(metal_origins, None)
    residue_annotations = layout.take(residue_annotations)
    declared_metal_sites_map, required_metal_donors = declared_metal_sites(
        layout.remap(_opt_numpy(metal_sites), (1,)),
        layout.remap(_opt_numpy(metal_coordination), (1, 3)),
    )
    disulfides_np = _opt_numpy(disulfides)
    cyclic_bonds_np = _opt_numpy(cyclic_bonds)
    covalent_bonds_np = _opt_numpy(covalent_bonds)
    res_not_connected_np = _opt_numpy(res_not_connected)

    if res_types.shape[1] != 1:
        (
            chain_id,
            types_np,
            coords,
            atom_is_present,
            disulfides_np,
            cyclic_bonds_np,
            covalent_bonds_np,
            res_not_connected_np,
            res_labels,
            res_ins_codes,
            chain_labels,
            atom_occupancy,
            atom_b_factor,
        ) = _left_justify_canonical_form(
            chain_id,
            types_np,
            coords,
            atom_is_present,
            disulfides_np,
            cyclic_bonds_np,
            covalent_bonds_np,
            res_not_connected_np,
            res_labels,
            res_ins_codes,
            chain_labels,
            atom_occupancy,
            atom_b_factor,
            layout=layout,
        )
        chains_np = layout.take(chains_np, -1)

    xyz_np, present_np = _numpy_from_tensors(coords, atom_is_present)
    return _build_pose_stack_from_canonical_host(
        canonical_ordering,
        pbt,
        device,
        chains_np,
        types_np,
        xyz_np,
        present_np,
        coords_t=coords,
        atom_is_present_t=atom_is_present,
        chain_id_t=chain_id,
        res_labels=res_labels,
        res_ins_codes=res_ins_codes,
        chain_labels=chain_labels,
        atom_occupancy=atom_occupancy,
        atom_b_factor=atom_b_factor,
        disulfides_np=disulfides_np,
        res_not_connected_np=res_not_connected_np,
        cyclic_bonds_np=cyclic_bonds_np,
        covalent_bonds_np=covalent_bonds_np,
        metal_origins=metal_origins,
        residue_annotations=residue_annotations,
        protonation_variants_np=protonation_variants_np,
        methyl_branch_is_equivalent_np=methyl_branch_is_equivalent_np,
        declared_metal_sites_map=declared_metal_sites_map,
        required_metal_donors=required_metal_donors,
        ligand_hydrogens=ligand_hydrogens,
        find_additional_disulfides=find_additional_disulfides,
        find_additional_cyclic_closures=find_additional_cyclic_closures,
        find_additional_metal_coordination=find_additional_metal_coordination,
        require_all_metal_donors=require_all_metal_donors,
        return_chain_ind=return_chain_ind,
        return_atom_mapping=return_atom_mapping,
        return_block_has_missing_atoms=return_block_has_missing_atoms,
        return_pose_at_is_real=_return_pose_at_is_real,
        packer_atoms=packer_atoms,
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
    ps = (
        pose_stack
        if not preserve_dtype or dtype == torch.float32
        else attr.evolve(pose_stack, coords=pose_stack.coords.to(torch.float32))
    )
    cf = _canonical_form_from_pose_stack(canonical_ordering, ps, chain_id=ps.chain_id)
    edited = edit_fn(cf)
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
    return (
        out
        if not preserve_dtype or dtype == torch.float32
        else attr.evolve(out, coords=out.coords.to(dtype))
    )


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
        chosen = site
        if chosen is None:
            if not open_sites:
                raise ValueError(f"{metal_bt.name} at residue {metal} has no open site")
            chosen = _closest_open_site(
                pose_stack, pose, metal, donor, atom, open_sites
            )
        elif chosen not in open_sites:
            raise ValueError(f"site {chosen} of {metal_bt.name} is not open")

        donor_bt = _block_type(pose_stack, pose, donor)
        index = canonical_ordering.restypes_atom_index_mapping[donor_bt.io_equiv_class]
        rows.append((pose, metal, chosen, donor, index[atom]))
        is_h = pose_stack.packed_block_types.atom_is_hydrogen[
            int(pose_stack.block_type_ind64[pose, donor])
        ]
        donor_atom = donor_bt.atom_to_idx[atom]
        hydrogens = [
            int(b)
            for a, b in donor_bt.bond_indices.tolist()
            if a == donor_atom and bool(is_h[b]) and donor_bt.atoms[b].name in index
        ]
        if hydrogens:
            coords = cf.coords.clone()
            for h in hydrogens:
                coords[pose, donor, index[donor_bt.atoms[h].name]] = float("nan")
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
    """Update metal coordination from the current coordinates.

    By default, fill open sites and keep existing bonds. Set ``drop_existing``
    to ``True`` to reconsider all donors, or pass the block indices of just
    the donors to reconsider. ``only_donor_blocks`` limits which blocks can
    fill open sites. Use a boolean ``[pose, block]`` mask in
    ``protonated_donors`` to allow donors that still carry a hydrogen.
    """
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
    return _rebuild_with_rows(
        co,
        pose_stack,
        lambda cf: (
            attr.evolve(
                cf,
                coords=torch.from_numpy(cf_coords).to(
                    device=cf.coords.device, dtype=cf.coords.dtype
                ),
                metal_sites=torch.tensor(
                    sites, dtype=torch.int64, device=cf.coords.device
                ),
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
    if canonical_ordering is None:
        canonical_ordering = CanonicalOrdering.from_chemdb(
            pose_stack.packed_block_types.chem_db
        )
    released = {int(block) for block in blocks}

    def _drop(cf):
        rows = _rows(cf.metal_coordination)
        kept = [r for r in rows if r[1] not in released and r[3] not in released]
        return None if len(kept) == len(rows) else (cf, kept)

    return _rebuild_with_rows(
        canonical_ordering, pose_stack, _drop, preserve_dtype=True
    )
