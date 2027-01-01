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
from tmol.io.details import _canonical_details as _cd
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
_BONDS = "disulfides cyclic_bonds covalent_bonds res_not_connected".split()
_METADATA = "res_labels residue_insertion_codes chain_labels atom_occupancy atom_b_factor".split()
_ASSEMBLE_OPTIONS = "ligand_hydrogens find_additional_disulfides find_additional_cyclic_closures find_additional_metal_coordination require_all_metal_donors return_chain_ind return_atom_mapping return_block_has_missing_atoms packer_atoms".split()
_WIRE_KEYS = "present chains types variants disulfides gaps cycles covalent_bonds metal_rows".split()


def _opt_numpy(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return numpy.asarray(value)


def _assemble_canonical_pose(  # noqa: C901
    canonical_ordering,
    pbt,
    chains_np,
    types_np,
    coords,
    fields,
    *,
    chain_id=None,
    ligand_hydrogens="names",
    find_additional_disulfides=True,
    find_additional_cyclic_closures=True,
    find_additional_metal_coordination=True,
    require_all_metal_donors=False,
    return_chain_ind=False,
    return_atom_mapping=False,
    return_block_has_missing_atoms=False,
    return_pose_at_is_real=False,
    packer_atoms=None,
):
    co, tensor_coords = canonical_ordering, isinstance(coords, torch.Tensor)
    if tensor_coords:
        present = ~torch.isnan(coords).any(dim=3)
    elif coords.ndim == 4 and coords.shape[3] == 3:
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
    al = {
        **{k: _opt_numpy(fields.get(k)) for k in _BONDS},
        **{k: fields.get(k) for k in _METADATA},
    }
    if types_np.shape[1] != 1:
        chains, types_np, coords, present, *vals = _cd._left_justify_canonical_form(
            chains, types_np, coords, present, *al.values(), layout=layout
        )
        al = dict(zip(al, vals, strict=True))
        chains_np = chains if chain_id is None else layout.take(chains_np, -1)
    xyz_np, pres_np = (
        _numpy_from_tensors(coords, present) if tensor_coords else (coords, present)
    )
    coords_t, pres_t = (coords, present) if tensor_coords else (None, None)
    validate_canonical_coordinate_shape(xyz_np.shape)
    dev = pbt.device if chain_id is None else chain_id.device
    chain_id_t = chains if chain_id is not None else None
    m_eq = layout.take(_opt_numpy(fields.get("methyl_branch_is_equivalent")), False)

    def _apply_swaps(swaps):
        nonlocal coords_t, pres_t
        if coords_t is not None:
            coords_t, pres_t = coords_t.clone(), pres_t.clone()
            for p, r, a, b in swaps:
                coords_t[p, r, [a, b]] = coords_t[p, r, [b, a]]
                pres_t[p, r, [a, b]] = pres_t[p, r, [b, a]]

    def _apply_his_remaps(remaps):
        nonlocal coords_t, pres_t
        if coords_t is not None:
            coords_t, pres_t = _cd._remap_atoms(coords_t, pres_t, remaps)

    def _his(obs, t, v, pr, hr):
        return _cd._resolve_his_tautomerization_host(
            co, t, v, obs, pr, hr, device=dev, on_remaps=_apply_his_remaps
        )

    var_kw = {
        "disulfides": al["disulfides"],
        "explicit_protonation": layout.take(
            _opt_numpy(fields.get("protonation_variants")), -1
        ),
        "declared_metal_sites": sites,
        "required_metal_donors": donors,
        "extra_bonds": al["covalent_bonds"],
        "grow_palette": lambda cur, patches, _m: _cd._with_donor_patches(cur, patches),
        "resolve_histidine": _his,
        "on_metal_swaps": _apply_swaps,
        "skip_single_res_disulfide": True,
        "find_additional_disulfides": find_additional_disulfides,
        "find_additional_metal_coordination": find_additional_metal_coordination,
        "require_all_metal_donors": require_all_metal_donors,
    }
    pbt, dslf_np, var_np, res_xyz, res_pres, metal_assign, metal_rows, _ = (
        resolve_canonical_variants_host(co, pbt, types_np, xyz_np, pres_np, **var_kw)
    )
    cycles_np = _cd._find_cyclic_closures_host(
        co,
        chains_np,
        types_np,
        res_xyz,
        al["cyclic_bonds"],
        find_additional_cyclic_closures,
    )
    up_ch = chains_np if chain_id_t is None else None
    w_vals = (res_pres, chains_np, types_np, var_np, dslf_np)
    w_vals += (al["res_not_connected"], cycles_np, al["covalent_bonds"], metal_rows)
    bt32, bt64, irc, irc64, up_chain, bondsep, sel_host, _ = (
        _cd._wire_block_types_with_host(
            co, pbt, upload_chains=up_ch, **dict(zip(_WIRE_KEYS, w_vals))
        )
    )
    if coords_t is None:
        coords_t = torch.as_tensor(res_xyz, dtype=torch.float32, device=dev)
        if dev.type == "cpu":
            pres_t = torch.from_numpy(res_pres)
        else:
            pres_t = ~coords_t.isnan().any(3)
    chain_id_t = up_chain if chain_id_t is None else chain_id_t
    tkw = dict(
        ligand_hydrogens=ligand_hydrogens,
        return_real_can_inds=return_atom_mapping,
        _selected_host=sel_host,
    )
    bc, miss, real, real_can_inds, _, _ = _cd._take_block_type_atoms_from_canonical(
        pbt, bt64, coords_t, pres_t, **tkw
    )
    bt_safe = numpy.maximum(sel_host, 0)
    real_host = (sel_host != -1)[..., None] & pbt.host_data.atom_is_real[bt_safe]
    can_host = pbt._canonical_selection_host.bt_canonical_atom_ind_map[bt_safe]
    if res_xyz.shape[2] == 0:
        miss_host = real_host.copy()
    else:
        got = numpy.take_along_axis(res_pres, numpy.maximum(can_host, 0), axis=2)
        miss_host = real_host & ((can_host < 0) | ~got)
    any_regen, _, regen_host = _cd._hydrogens_regenerated_info(pbt)
    m_perm = perm_np = None
    if any_regen and bool(
        numpy.any(regen_host & (_cd._methyl_type_tables_host(pbt)[1] != 0))
    ):
        eq_t = None
        if m_eq is not None:
            eq_t = torch.as_tensor(m_eq, dtype=torch.bool, device=dev)
        bc, m_perm = _cd._normalize_methyl_block_coords(pbt, bt64, bc, miss, eq_t)
        perm_np = None if m_perm is None else m_perm.cpu().numpy()
    elif (
        perm_np := _cd._normalize_methyl_block_coords_host(
            pbt, sel_host, res_xyz, can_host, miss_host, m_eq
        )
    ) is not None:
        m_perm = torch.as_tensor(perm_np, dtype=torch.int64, device=dev)
        bc = torch.gather(bc, 2, m_perm[..., None].expand_as(bc))
    if m_perm is not None:
        miss = torch.gather(miss, 2, m_perm)
        miss_host = numpy.take_along_axis(miss_host, perm_np, axis=2)
        if return_atom_mapping:
            cmap = pbt.canonical_ordering_annotation.bt_canonical_atom_ind_map
            real_can_inds = torch.gather(cmap[bt64.clamp_min(0)], 2, m_perm)[real]
    m_host = None if any_regen else miss_host
    bc, miss = _cd._place_site_virtuals(
        pbt, bt64, bc, miss, metal_assign, _selected_host=sel_host, _missing_host=m_host
    )
    m_args = (pbt, bt64, real, bc, miss, irc, not return_block_has_missing_atoms)
    ps_coords, b_off, _, pose_at_is_real, block_has_missing = _build_missing_leaf_atoms(
        *m_args, packer_atoms, _selected_host=sel_host
    )
    del bc, miss, m_args
    occ, bfac = al["atom_occupancy"], al["atom_b_factor"]
    meta_out = [
        numpy.full(ps_coords.shape[:2], d, dtype=numpy.float32)
        for d in (DEFAULT_ATOM_OCCUPANCY, DEFAULT_ATOM_B_FACTOR)
    ]
    if occ is not None or bfac is not None:
        pose, blk, loc = numpy.nonzero(real_host)
        if perm_np is not None:
            loc = perm_np[pose, blk, loc]
        src = pose, blk, can_host[pose, blk, loc]
        cnts = numpy.where(sel_host >= 0, pbt.host_data.n_atoms[bt_safe], 0)
        real_np = numpy.arange(ps_coords.shape[1]) < cnts.sum(1, keepdims=True)
        for out, vals in zip(meta_out, (occ, bfac)):
            if vals is not None:
                out[real_np] = vals[src]
    b_off64 = b_off.to(torch.int64)
    pdb_info = PDBInfo(
        *(al[k] for k in _METADATA[:3]),
        *meta_out,
        metal_origins=layout.take(fields.get("metal_origins"), None),
        residue_annotations=layout.take(fields.get("residue_annotations")),
    )
    ps_args = (pbt, ps_coords, b_off, b_off64, irc, irc64, bondsep, bt32, bt64)
    ps = PoseStack(
        *ps_args,
        chain_id_t,
        chain_id_t.to(torch.int64),
        pdb_info,
        None,
        device=pbt.device,
    )
    opt = {}
    if return_chain_ind:
        opt["chain_ind"] = chain_id_t
    if return_atom_mapping:
        nz_p, nz_b, nz_a = torch.nonzero(real, as_tuple=True)
        opt["can_atom_mapping"] = torch.stack((nz_p, nz_b, real_can_inds), dim=1)
        opt["ps_atom_mapping"] = torch.stack((nz_p, b_off64[nz_p, nz_b] + nz_a), dim=1)
    if return_block_has_missing_atoms:
        opt["block_has_missing_atoms"] = block_has_missing
    if return_pose_at_is_real:
        opt["_pose_at_is_real"] = pose_at_is_real
    return (ps, opt) if opt else ps


def _pose_stack_from_host_canonical_form(
    canonical_ordering, pbt, fields, *, coords_tensor=None, **kwargs
):
    """Build a PoseStack directly from host canonical plan fields without H2D/D2H ping-pong."""
    chains_np = numpy.asarray(fields["chain_id"], dtype=numpy.int32)
    types_np = numpy.asarray(fields["res_types"], dtype=numpy.int32)
    coords = coords_tensor
    if coords is None:
        coords = numpy.asarray(fields["coords"], dtype=numpy.float32)
    assert types_np.shape == chains_np.shape == coords.shape[:2]
    assert coords_tensor is None or coords.device == pbt.device
    assert coords.shape[2] == canonical_ordering.max_n_canonical_atoms
    return _assemble_canonical_pose(
        canonical_ordering, pbt, chains_np, types_np, coords, fields, **kwargs
    )


@_validate_args
def _pose_stack_from_canonical_form(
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
    cf_fields = {n: args[n] for n in _CANONICAL_FIELDS}
    opts = {n: args[n] for n in _ASSEMBLE_OPTIONS}
    opts.update(chain_id=chain_id, return_pose_at_is_real=_return_pose_at_is_real)
    return _assemble_canonical_pose(
        canonical_ordering, pbt, chains_np, types_np, coords, cf_fields, **opts
    )


def _rows(metal_coordination):
    mc = metal_coordination
    return [] if mc is None else list(map(tuple, mc.tolist()))


def _block_type(pose_stack, pose, res):
    if (bt_ind := int(pose_stack.block_type_ind64[pose, res])) < 0:
        raise ValueError(f"pose {pose} has no residue {res}")
    return bt_ind, pose_stack.packed_block_types.active_block_types[bt_ind]


def _closest_open_site(ps, pose, metal, metal_bt, donor, donor_bt, atom, open_sites):
    if not any(site.site_virts for site in metal_bt.metal_sites):
        return open_sites[0]
    xyz = ps.coords[pose].detach().cpu().numpy().astype(numpy.float64)
    offs = ps.block_coord_offset64
    offset = int(offs[pose, metal])
    donor_xyz = xyz[int(offs[pose, donor]) + donor_bt.atom_to_idx[atom]]

    def alignment(k):
        site, local = _site_metal(metal_bt, k)
        m_xyz = xyz[offset + metal_bt.atom_to_idx[site.metal_atom]]
        ray = xyz[offset + metal_bt.atom_to_idx[site.site_virts[local]]] - m_xyz
        return _unit(ray) @ _unit(donor_xyz - m_xyz)

    return max(open_sites, key=alignment)


def _rebuild_with_rows(canonical_ordering, pose_stack, edit_fn, preserve_dtype=False):
    dtype = pose_stack.coords.dtype
    cast = preserve_dtype and dtype != torch.float32
    ps = pose_stack
    if cast:
        ps = attr.evolve(ps, coords=ps.coords.float())
    cf0 = _canonical_form_from_pose_stack(canonical_ordering, ps, chain_id=ps.chain_id)
    edited = edit_fn(cf0)
    del cf0
    if edited is None:
        return pose_stack
    cf, rows = edited
    del edited
    coord = None
    if rows:
        coord = torch.tensor(rows, dtype=torch.int64, device=ps.device).view(-1, 5)
    no_find = dict.fromkeys(_ASSEMBLE_OPTIONS[1:4], False)
    cf, pbt = attr.evolve(cf, metal_coordination=coord), ps.packed_block_types
    out = _pose_stack_from_canonical_form(
        canonical_ordering, pbt, *cf, ligand_hydrogens="input", **no_find
    )
    return attr.evolve(out, coords=out.coords.to(dtype)) if cast else out


def _add_metal_coordination(
    canonical_ordering, pose_stack, pose, metal, donor, atom, site=None
):
    def _edit(cf):
        rows = _rows(cf.metal_coordination)
        _, m_bt = _block_type(pose_stack, pose, metal)
        if not m_bt.metal_sites:
            raise ValueError(f"residue {metal} ({m_bt.name}) is not a metal")
        filled = {s for p, m, s, _, _ in rows if (p, m) == (pose, metal)}
        open_s = [k for k in range(len(_site_connections(m_bt))) if k not in filled]
        if site is None and not open_s:
            raise ValueError(f"{m_bt.name} at residue {metal} has no open site")
        if site is not None and site not in open_s:
            raise ValueError(f"site {site} of {m_bt.name} is not open")
        d_ind, d_bt = _block_type(pose_stack, pose, donor)
        chosen = site
        if chosen is None:
            chosen = _closest_open_site(
                pose_stack, pose, metal, m_bt, donor, d_bt, atom, open_s
            )
        index = canonical_ordering.restypes_atom_index_mapping[d_bt.io_equiv_class]
        rows.append((pose, metal, chosen, donor, index[atom]))
        is_h = pose_stack.packed_block_types.atom_is_hydrogen[d_ind]
        d_atom = d_bt.atom_to_idx[atom]
        h_slots = [
            index[nm]
            for a, b in d_bt.bond_indices.tolist()
            if a == d_atom and bool(is_h[b]) and (nm := d_bt.atoms[b].name) in index
        ]
        if h_slots:
            coords = cf.coords.clone()
            coords[pose, donor, h_slots] = float("nan")
            cf = attr.evolve(cf, coords=coords)
        return cf, rows

    return _rebuild_with_rows(canonical_ordering, pose_stack, _edit)


def _remove_metal_coordination(canonical_ordering, pose_stack, pose, metal, site):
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

    def _apply(cf):
        xyz = torch.from_numpy(cf_coords).to(device=dev, dtype=cf.coords.dtype)
        ms = torch.tensor(sites, dtype=torch.int64, device=dev)
        return attr.evolve(cf, coords=xyz, metal_sites=ms), rows

    return _rebuild_with_rows(co, pose_stack, _apply, preserve_dtype=True)


def _without_metal_coordination(pose_stack, blocks, canonical_ordering=None):
    pbt = pose_stack.packed_block_types
    if not metal_site_geometries(pbt, pose_stack.block_type_ind.cpu().numpy()):
        return pose_stack
    co = canonical_ordering or CanonicalOrdering.from_chemdb(pbt.chem_db)
    released = {int(block) for block in blocks}

    def _drop(cf):
        rows = _rows(cf.metal_coordination)
        kept = [r for r in rows if r[1] not in released and r[3] not in released]
        return None if len(kept) == len(rows) else (cf, kept)

    return _rebuild_with_rows(co, pose_stack, _drop, preserve_dtype=True)
