"""Torch canonical pose-stack construction and metal-coordination editing."""

from typing import Optional, Sequence

import attr
import numpy
import torch

from tmol_core.chemical import GEOMETRY_NAMES, _site_connections, _site_metal
from tmol.io._canonical import CanonicalOrdering, _canonical_form_from_pose_stack
from tmol.io.details import _canonical_details as _cd
from tmol.io.details._canonical_details import (
    _assign_block_types,
    _find_cyclic_closures,
    _left_justify_canonical_form,
    _left_justify_residue_indices,
    _normalize_methyl_block_coords,
    _place_site_virtuals,
    _resolve_his_tautomerization,
    _take_block_type_atoms_from_canonical,
    _with_donor_patches,
)
from tmol.io.details._missing_atoms import _build_missing_leaf_atoms
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY, PDBInfo
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol_core.io.canonical_selection import resolve_canonical_variants_host
from tmol_core.io.metal_detection import declared_metal_sites, plan_metal_redetection
from tmol_core.io.metal_geometry import _unit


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

    atom_is_present = torch.all(torch.logical_not(torch.isnan(coords)), dim=3)
    declared_metal_sites_map, required_metal_donors = _declared_metal_sites(
        res_types, metal_sites, metal_coordination
    )

    real = res_types != -1
    order = torch.argsort((~real).to(torch.int8), dim=1, stable=True)
    kept = torch.gather(real, 1, order)
    if protonation_variants is not None:
        protonation_variants = torch.where(
            kept,
            torch.gather(protonation_variants.to(res_types.device), 1, order),
            -1,
        )
    if methyl_branch_is_equivalent is not None:
        methyl_branch_is_equivalent = kept & torch.gather(
            methyl_branch_is_equivalent, 1, order
        )
    if metal_origins is not None:
        metal_origins = numpy.where(
            kept.cpu().numpy(),
            numpy.take_along_axis(metal_origins, order.cpu().numpy(), 1),
            None,
        )
    if residue_annotations is not None:
        residue_annotations = numpy.take_along_axis(
            residue_annotations, order.cpu().numpy(), 1
        )
    if res_types.shape[1] != 1:
        (
            chain_id,
            res_types,
            coords,
            atom_is_present,
            disulfides,
            cyclic_bonds,
            covalent_bonds,
            res_not_connected,
            res_labels,
            res_ins_codes,
            chain_labels,
            atom_occupancy,
            atom_b_factor,
        ) = _left_justify_canonical_form(
            chain_id,
            res_types,
            coords,
            atom_is_present,
            disulfides,
            cyclic_bonds,
            covalent_bonds,
            res_not_connected,
            res_labels,
            res_ins_codes,
            chain_labels,
            atom_occupancy,
            atom_b_factor,
        )

    if res_types.shape[1] == 0:
        raise ValueError(
            "pose_stack_from_canonical_form: no recognized residues found in input. "
            "Check that residue names match entries in the CanonicalOrdering and that "
            "the structure was parsed via biotite (HETATM records are supported) rather "
            "than the internal PDB parser (ATOM records only)."
        )

    device = res_types.device

    def _find_metals(co, chem_db, _t, _c, **kw):
        excl = kw.pop("excluded_donor_residues", None)
        v_t, assigns = _cd._find_metal_geometries(
            co,
            chem_db,
            res_types,
            coords,
            excluded_donor_residues=(
                None if excl is None else torch.from_numpy(excl).to(device)
            ),
            **kw,
        )
        return v_t.cpu().numpy(), assigns

    def _apply_swaps(swaps):
        nonlocal coords, atom_is_present
        coords, atom_is_present = coords.clone(), atom_is_present.clone()
        for pose, res, a, b in swaps:
            coords[pose, res, [a, b]] = coords[pose, res, [b, a]]
            atom_is_present[pose, res, [a, b]] = atom_is_present[pose, res, [b, a]]

    def _resolve_his(obs, _t, v, _pres, _his_rows):
        _, v_t, _, pres_t = _resolve_his_tautomerization(
            canonical_ordering,
            res_types,
            torch.from_numpy(v).to(device=device, dtype=res_types.dtype),
            coords,
            atom_is_present,
        )
        return v_t.cpu().numpy(), obs, pres_t.cpu().numpy()

    (
        pbt,
        found_dslf_np,
        variants_np,
        _,
        resolved_present_np,
        metal_assignments,
        metal_rows,
        _,
    ) = resolve_canonical_variants_host(
        canonical_ordering,
        pbt,
        res_types.cpu().numpy(),
        coords.detach().cpu().numpy(),
        atom_is_present.cpu().numpy(),
        disulfides=None if disulfides is None else disulfides.cpu().numpy(),
        find_additional_disulfides=find_additional_disulfides,
        explicit_protonation=(
            None if protonation_variants is None else protonation_variants.cpu().numpy()
        ),
        declared_metal_sites=declared_metal_sites_map,
        required_metal_donors=required_metal_donors,
        find_additional_metal_coordination=find_additional_metal_coordination,
        require_all_metal_donors=require_all_metal_donors,
        extra_bonds=None if covalent_bonds is None else covalent_bonds.cpu().numpy(),
        grow_palette=lambda cur, patches, _mcls: _with_donor_patches(cur, patches),
        resolve_histidine=_resolve_his,
        find_metal_geometries_fn=_find_metals,
        on_metal_swaps=_apply_swaps,
        skip_single_res_disulfide=True,
    )
    found_disulfides = torch.from_numpy(found_dslf_np.astype(numpy.int64)).to(device)
    res_type_variants = torch.from_numpy(variants_np).to(
        device=device, dtype=res_types.dtype
    )
    resolved_atom_is_present = torch.from_numpy(resolved_present_np).to(device)
    cyclic_closures = _find_cyclic_closures(
        canonical_ordering,
        chain_id,
        res_types,
        coords,
        cyclic_bonds,
        find_additional_cyclic_closures,
    )

    block_types64, inter_residue_connections64, inter_block_bondsep = (
        _assign_block_types(
            canonical_ordering,
            pbt,
            resolved_atom_is_present,
            chain_id,
            res_types,
            res_type_variants,
            found_disulfides,
            res_not_connected,
            cyclic_closures,
            covalent_bonds,
            metal_rows.tolist(),
        )
    )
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
        coords,
        atom_is_present,
        atom_occupancy,
        atom_b_factor,
        ligand_hydrogens=ligand_hydrogens,
    )
    block_coords, methyl_perm = _normalize_methyl_block_coords(
        pbt, block_types64, block_coords, missing_atoms, methyl_branch_is_equivalent
    )
    if methyl_perm is not None:
        missing_atoms = torch.gather(missing_atoms, 2, methyl_perm)
        can_inds = pbt.canonical_ordering_annotation.bt_canonical_atom_ind_map[
            block_types64.clamp_min(0)
        ]
        real_can_inds = torch.gather(can_inds, 2, methyl_perm)[real_atoms]
        if atom_occupancy is not None or atom_b_factor is not None:
            perm_np = methyl_perm.cpu().numpy()
            for metadata in (atom_occupancy, atom_b_factor):
                if metadata is not None:
                    metadata[:] = numpy.take_along_axis(metadata, perm_np, axis=2)

    block_coords, missing_atoms = _place_site_virtuals(
        pbt, block_types64, block_coords, missing_atoms, metal_assignments
    )
    inter_residue_connections = inter_residue_connections64.to(torch.int32)
    (
        pose_stack_coords,
        block_coord_offset,
        real_block_atoms,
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
    )

    if atom_occupancy is not None or atom_b_factor is not None:
        real_block_atoms = real_block_atoms.cpu().numpy()
        pose_at_is_real = pose_at_is_real.cpu().numpy()
    occ_layout = numpy.full(
        pose_stack_coords.shape[:2], DEFAULT_ATOM_OCCUPANCY, dtype=numpy.float32
    )
    if atom_occupancy is not None:
        occ_layout[pose_at_is_real] = atom_occupancy[real_block_atoms]
    b_layout = numpy.full(
        pose_stack_coords.shape[:2], DEFAULT_ATOM_B_FACTOR, dtype=numpy.float32
    )
    if atom_b_factor is not None:
        b_layout[pose_at_is_real] = atom_b_factor[real_block_atoms]

    block_coord_offset64 = block_coord_offset.to(torch.int64)
    ps = PoseStack(
        packed_block_types=pbt,
        coords=pose_stack_coords,
        block_coord_offset=block_coord_offset,
        block_coord_offset64=block_coord_offset64,
        inter_residue_connections=inter_residue_connections,
        inter_residue_connections64=inter_residue_connections64,
        inter_block_bondsep=inter_block_bondsep,
        block_type_ind=block_types64.to(torch.int32),
        block_type_ind64=block_types64,
        chain_id=chain_id,
        chain_id64=chain_id.to(torch.int64),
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
        opt_return_vals["chain_ind"] = chain_id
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
    return (ps, opt_return_vals) if opt_return_vals else ps


def _declared_metal_sites(res_types, metal_sites, metal_coordination):
    if res_types.shape[1] != 1:
        if metal_sites is not None:
            metal_sites = _left_justify_residue_indices(res_types, metal_sites, (1,))
        if metal_coordination is not None:
            metal_coordination = _left_justify_residue_indices(
                res_types, metal_coordination, (1, 3)
            )
    return declared_metal_sites(
        None if metal_sites is None else metal_sites.cpu().numpy(),
        None if metal_coordination is None else metal_coordination.cpu().numpy(),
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


def _rebuild(canonical_ordering, pose_stack, cf, rows):
    coord = (
        torch.tensor(rows, dtype=torch.int64, device=pose_stack.device).view(-1, 5)
        if rows
        else None
    )
    cf = attr.evolve(cf, metal_coordination=coord)
    return _pose_stack_from_canonical_form(
        canonical_ordering,
        pose_stack.packed_block_types,
        *cf,
        ligand_hydrogens="input",
        find_additional_disulfides=False,
        find_additional_cyclic_closures=False,
        find_additional_metal_coordination=False,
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
    cf = _canonical_form_from_pose_stack(
        canonical_ordering, pose_stack, chain_id=pose_stack.chain_id
    )
    rows = _rows(cf.metal_coordination)
    metal_bt = _block_type(pose_stack, pose, metal)
    if not metal_bt.metal_sites:
        raise ValueError(f"residue {metal} ({metal_bt.name}) is not a metal")
    filled = {s for p, m, s, _, _ in rows if (p, m) == (pose, metal)}
    open_sites = [k for k in range(len(_site_connections(metal_bt))) if k not in filled]
    if site is None:
        if not open_sites:
            raise ValueError(f"{metal_bt.name} at residue {metal} has no open site")
        site = _closest_open_site(pose_stack, pose, metal, donor, atom, open_sites)
    elif site not in open_sites:
        raise ValueError(f"site {site} of {metal_bt.name} is not open")

    donor_bt = _block_type(pose_stack, pose, donor)
    index = canonical_ordering.restypes_atom_index_mapping[donor_bt.io_equiv_class]
    rows.append((pose, metal, site, donor, index[atom]))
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
    return _rebuild(canonical_ordering, pose_stack, cf, rows)


def _remove_metal_coordination(
    canonical_ordering: CanonicalOrdering,
    pose_stack: PoseStack,
    pose: int,
    metal: int,
    site: int,
) -> PoseStack:
    cf = _canonical_form_from_pose_stack(
        canonical_ordering, pose_stack, chain_id=pose_stack.chain_id
    )
    rows = _rows(cf.metal_coordination)
    kept = [r for r in rows if r[:3] != (pose, metal, site)]
    if len(kept) == len(rows):
        raise ValueError(f"site {site} of residue {metal} is not filled")
    return _rebuild(canonical_ordering, pose_stack, cf, kept)


def _holds_a_metal(pose_stack: PoseStack) -> bool:
    pbt = pose_stack.packed_block_types
    with_sites = torch.tensor(
        [bool(bt.metal_sites) for bt in pbt.active_block_types],
        dtype=torch.bool,
        device=pose_stack.device,
    )
    present = pose_stack.block_type_ind64
    return bool(with_sites[present[present >= 0]].any()) if with_sites.any() else False


def redetect_metal_coordination(
    pose_stack: PoseStack,
    *,
    protonated_donors: Optional[Tensor[torch.bool][:, :]] = None,
    tolerance: float = 0.55,
    only_donor_blocks: Sequence[int] | None = None,
    drop_existing: bool | Sequence[int] = False,
    canonical_ordering: Optional[CanonicalOrdering] = None,
) -> PoseStack:
    """Redeclare metal coordination sites on ``pose_stack`` from its coordinates."""
    if not _holds_a_metal(pose_stack):
        return pose_stack
    co = canonical_ordering or CanonicalOrdering.from_chemdb(
        pose_stack.packed_block_types.chem_db
    )
    plan = plan_metal_redetection(
        pose_stack,
        co,
        protonated_donors=protonated_donors,
        tolerance=tolerance,
        only_donor_blocks=only_donor_blocks,
        drop_existing=drop_existing,
    )
    if plan is None:
        return pose_stack
    geometries, rows, cf_coords = plan
    dtype = pose_stack.coords.dtype
    if dtype != torch.float32:
        pose_stack = attr.evolve(pose_stack, coords=pose_stack.coords.to(torch.float32))
    cf = _canonical_form_from_pose_stack(co, pose_stack, chain_id=pose_stack.chain_id)
    cf = attr.evolve(
        cf,
        coords=torch.from_numpy(cf_coords).to(
            device=cf.coords.device, dtype=cf.coords.dtype
        ),
        metal_sites=torch.tensor(
            [
                [pose, metal, GEOMETRY_NAMES.index(name)]
                for (pose, metal), name in sorted(geometries.items())
            ],
            dtype=torch.int64,
            device=cf.coords.device,
        ),
    )
    out = _rebuild(co, pose_stack, cf, rows)
    return (
        out if dtype == torch.float32 else attr.evolve(out, coords=out.coords.to(dtype))
    )


def _without_metal_coordination(
    pose_stack: PoseStack,
    blocks,
    canonical_ordering: Optional[CanonicalOrdering] = None,
) -> PoseStack:
    if not _holds_a_metal(pose_stack):
        return pose_stack
    if canonical_ordering is None:
        canonical_ordering = CanonicalOrdering.from_chemdb(
            pose_stack.packed_block_types.chem_db
        )
    dtype = pose_stack.coords.dtype
    if dtype != torch.float32:
        pose_stack = attr.evolve(pose_stack, coords=pose_stack.coords.to(torch.float32))
    cf = _canonical_form_from_pose_stack(
        canonical_ordering, pose_stack, chain_id=pose_stack.chain_id
    )
    rows = _rows(cf.metal_coordination)
    released = {int(block) for block in blocks}
    kept = [row for row in rows if row[1] not in released and row[3] not in released]
    out = (
        pose_stack
        if len(kept) == len(rows)
        else _rebuild(canonical_ordering, pose_stack, cf, kept)
    )
    return (
        out if dtype == torch.float32 else attr.evolve(out, coords=out.coords.to(dtype))
    )
