"""Torch adapters for canonical left-justification, variants, metals, and selection."""

import logging
from typing import Optional, Tuple

import attr
import numpy
import toolz.functoolz
import torch
from tmol._load_ext import _load_bridge

from tmol.io._canonical import CanonicalOrdering, HisSpecialCaseIndices
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol.pose._packed_block_types import (
    PackedBlockTypes,
    _annotate_packed_block_types_w_dslf_conn_inds,
)
from tmol_core.io.canonical_records import (  # noqa: F401
    left_justify_canonical_form as _left_justify_canonical_form,
)
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility._device import _numpy_from_tensors
from tmol.utility._auto_number import AutoNumber
from tmol_core.io import (
    canonical as _canonical,
    canonical_selection as _sel,
    connections as _connections,
    disulfides as _disulfides,
    metal_detection as _metal_common,
    methyl_branches as _methyl,
    missing_atoms as _missing,
)
from tmol_core.io.canonical_ordering import histidine_atom_indices

logger = logging.getLogger(__name__)


def _pack_numpy_to_device(
    arrays: dict[str, numpy.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    """Upload same-dtype NumPy arrays to a non-CPU device in one transfer per dtype."""
    if device.type == "cpu":
        return {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
    groups: dict[numpy.dtype, list[tuple[str, numpy.ndarray]]] = {}
    for name, arr in arrays.items():
        np_arr = numpy.asarray(arr, order="C")
        groups.setdefault(np_arr.dtype, []).append((name, np_arr))
    result: dict[str, torch.Tensor] = {}
    for dt, items in groups.items():
        if len(items) == 1 or not any(arr.size for _, arr in items):
            result.update({k: torch.as_tensor(v, device=device) for k, v in items})
            continue
        names, group_arrs = zip(*items)
        packed = torch.as_tensor(
            numpy.concatenate([a.ravel() for a in group_arrs], dtype=dt), device=device
        )
        views = [
            part.view(a.shape)
            for part, a in zip(packed.split([a.size for a in group_arrs]), group_arrs)
        ]
        # Keep independent storage and version counters for each table.
        dsts = [v.new_empty(v.shape) for v in views]
        torch._foreach_copy_(dsts, views)
        result.update(zip(names, dsts))
    return result


def _pack_numpy_tuple(
    arrays: tuple[numpy.ndarray, ...], device: torch.device
) -> tuple[torch.Tensor, ...]:
    packed = _pack_numpy_to_device(
        {str(i): arr for i, arr in enumerate(arrays)}, device
    )
    return tuple(packed[str(i)] for i in range(len(arrays)))


def _opt_numpy(tensor: Optional[torch.Tensor]) -> Optional[numpy.ndarray]:
    return None if tensor is None else tensor.cpu().numpy()


def _pbt_cached(pbt: PackedBlockTypes, attr_name: str, build):
    if not hasattr(pbt, attr_name):
        setattr(pbt, attr_name, build())
    return getattr(pbt, attr_name)


# Special-case variant indices for HIS (0=HIS-E, 1=HIS-D, 2=HIP)
his_taut_variant_NE2_protonated = 0
his_taut_variant_ND1_protonated = 1
his_taut_variant_both_ND1_and_NE2_protonated = 2


class HisTautomerResolution(AutoNumber):
    his_taut_missing_atoms = ()
    his_taut_HD1 = ()
    his_taut_HE2 = ()
    his_taut_NH_is_ND1 = ()
    his_taut_NN_is_ND1 = ()
    his_taut_HD1_HE2 = ()
    his_taut_unresolved = ()


def __getattr__(name):
    return getattr(_metal_common, name)


# ---- Disulfides, cycles, histidine tautomers, protonation ----


@_validate_args
def _find_disulfides(
    canonical_ordering: CanonicalOrdering,
    res_types: Tensor[torch.int32][:, :],
    coords: Tensor[torch.float32][:, :, :, 3],
    disulfides: Optional[Tensor[torch.int64][:, 3]] = None,
    find_additional_disulfides: Optional[bool] = True,
    cutoff_dis: float = 2.5,
):
    cys = canonical_ordering.cys_inds
    if not cys.cys_co_aa_inds:
        return (
            torch.zeros((0, 3), dtype=torch.int64, device=res_types.device),
            torch.zeros_like(res_types),
        )
    plan = _disulfides.prepare_disulfide_search(
        cys.cys_co_aa_inds,
        res_types.cpu().numpy(),
        _opt_numpy(disulfides),
        find_additional_disulfides,
        cys.sg_atoms_for_co_cys if cys.sg_atom_for_co_cys < 0 else None,
    )
    if not plan.search and disulfides is not None:
        return disulfides, torch.from_numpy(plan.variants).to(device=res_types.device)
    found, variants = _disulfides.resolve_disulfides(
        plan,
        coords.detach().cpu().numpy() if plan.search else None,
        cys.sg_atom_for_co_cys,
        cutoff_dis,
    )
    return _pack_numpy_tuple((found, variants), coords.device)


def _can_find_cycles(conn, types, enabled):
    return enabled and types.shape[1] != 0 and len(conn.up_atom_for_co_restype) != 0


def _find_cyclic_closures_host(
    canonical_ordering,
    chains: numpy.ndarray,
    types: numpy.ndarray,
    coords_np: numpy.ndarray,
    cyclic_bonds_np: Optional[numpy.ndarray] = None,
    find_additional_cyclic_closures: bool = True,
    cutoff_dis: float = 2.0,
) -> numpy.ndarray:
    explicit = (
        numpy.empty((0, 3), dtype=numpy.int64)
        if cyclic_bonds_np is None
        else numpy.asarray(cyclic_bonds_np, dtype=numpy.int64).reshape(-1, 3)
    )
    conn = canonical_ordering.polymer_conn_inds
    if not _can_find_cycles(conn, types, find_additional_cyclic_closures):
        return explicit
    partners = _sel.canonical_cycles(
        numpy.asarray(types, dtype=numpy.int64),
        chains,
        conn.up_atom_for_co_restype,
        conn.down_atom_for_co_restype,
        coords_np,
        explicit,
        cutoff_dis,
    )
    pose, last = numpy.nonzero(partners >= 0)
    if not len(pose):
        return explicit
    found = numpy.column_stack((pose, last, partners[pose, last])).astype(
        numpy.int64, copy=False
    )
    return found if not len(explicit) else numpy.concatenate((explicit, found), axis=0)


def _find_cyclic_closures(
    canonical_ordering,
    chain_id,
    res_types,
    coords,
    cyclic_bonds=None,
    find_additional_cyclic_closures=True,
    cutoff_dis=2.0,
):
    device = res_types.device
    explicit = (
        torch.empty((0, 3), dtype=torch.int64, device=device)
        if cyclic_bonds is None
        else cyclic_bonds
    )
    if not _can_find_cycles(
        canonical_ordering.polymer_conn_inds, res_types, find_additional_cyclic_closures
    ):
        return explicit
    found = _find_cyclic_closures_host(
        canonical_ordering,
        *_numpy_from_tensors(chain_id, res_types, coords, explicit),
        cutoff_dis=cutoff_dis,
    )
    return torch.as_tensor(found, dtype=torch.int64, device=device)


def _his_taut_native(
    canonical_ordering: CanonicalOrdering,
    res_types: Tensor[torch.int32][:, :],
    res_type_variants: Tensor[torch.int32][:, :],
    coords: Tensor[torch.float32][:, :, :, 3],
    atom_is_present: Tensor[torch.bool][:, :, :],
):
    his_inds = canonical_ordering.his_inds
    if not his_inds.his_co_aa_inds:
        return None
    his_ids = torch.tensor(
        his_inds.his_co_aa_inds, dtype=res_types.dtype, device=res_types.device
    )
    his_pose_ind, his_res_ind = torch.nonzero(
        torch.isin(res_types, his_ids), as_tuple=True
    )
    if his_pose_ind.shape[0] == 0:
        return None
    args = [
        coords,
        res_types,
        res_type_variants,
        his_pose_ind,
        his_res_ind,
        atom_is_present,
        _his_atom_inds_tensor(his_inds, coords.device),
    ]
    return _load_bridge().io_op(0, args, 0.0, 0)


def _remap_atoms(coords, present, remaps):
    if not remaps:
        return coords, present
    is_torch = isinstance(coords, torch.Tensor)
    xyz = coords.clone() if is_torch else coords.copy()
    mask = present.clone() if is_torch else present.copy()
    for pose, res, dst, src in remaps:
        xyz[pose, res, dst] = coords[pose, res, src]
        mask[pose, res, dst] = present[pose, res, src]
    return xyz, mask


def _resolve_his_row_host(
    p_row: numpy.ndarray, c_row: numpy.ndarray, inds: tuple[int, ...]
) -> tuple[int, tuple[tuple[int, int], ...], bool]:
    nd1, ne2, hd1, he2, hn, nh, nn, cg = inds
    nd1_p, ne2_p, hd1_p, he2_p, hn_p, nh_p, nn_p, cg_p = (bool(p_row[i]) for i in inds)
    if hd1_p != he2_p:
        var = (
            his_taut_variant_ND1_protonated
            if hd1_p
            else his_taut_variant_NE2_protonated
        )
        return var, (), False
    named = hn_p and not hd1_p and nd1_p and ne2_p
    if named or (nh_p and nn_p and hn_p and cg_p):
        # Named nitrogens: locate H relative to ND1 and NE2. Otherwise
        # locate the protonated and unprotonated nitrogens relative to CG.
        first, second, ref = (nd1, ne2, hn) if named else (nh, nn, cg)
        d1, d2 = (
            float(numpy.sum((c_row[a] - c_row[ref]) ** 2, dtype=numpy.float64))
            for a in (first, second)
        )
        if not (numpy.isfinite(d1) and numpy.isfinite(d2)) or abs(
            d1 - d2
        ) <= 1e-5 * max(1.0, d1, d2):
            return 3, (), True
        if d1 < d2:
            remap = ((hd1, hn),) if named else ((nd1, nh), (hd1, hn), (ne2, nn))
            return his_taut_variant_ND1_protonated, remap, False
        remap = ((he2, hn),) if named else ((nd1, nn), (he2, hn), (ne2, nh))
        return his_taut_variant_NE2_protonated, remap, False
    if not hd1_p and not hn_p:
        return his_taut_variant_NE2_protonated, (), False
    var = his_taut_variant_both_ND1_and_NE2_protonated if hd1_p else 3
    return var, (), False


def _resolve_his_tautomerization_host(
    canonical_ordering: CanonicalOrdering,
    res_types: numpy.ndarray,
    res_type_variants: numpy.ndarray,
    coords: numpy.ndarray,
    atom_is_present: numpy.ndarray,
    his_rows: tuple[numpy.ndarray, numpy.ndarray],
    *,
    device: torch.device | None = None,
    on_remaps=None,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Resolve histidine tautomer variants and atom presence on host NumPy arrays."""
    his_pose_ind, his_res_ind = his_rows
    if not len(his_pose_ind):
        return res_type_variants, coords, atom_is_present
    table = histidine_atom_indices(canonical_ordering.his_inds)
    n_poses, max_n_blocks, max_n_atoms = atom_is_present.shape
    variants, all_remaps, near_tie = res_type_variants.copy(), [], False
    for ip, ir in zip(his_pose_ind.tolist(), his_res_ind.tolist()):
        if not (0 <= ip < n_poses and 0 <= ir < max_n_blocks):
            continue
        row_idx = 0 if table.shape[0] == 1 else int(res_types[ip, ir])
        if not (0 <= row_idx < table.shape[0]):
            continue
        inds = tuple(int(x) for x in table[row_idx])
        if min(inds) < 0 or max(inds) >= max_n_atoms:
            continue
        variant, remaps, near_tie = _resolve_his_row_host(
            atom_is_present[ip, ir],
            numpy.asarray(coords[ip, ir], dtype=numpy.float32),
            inds,
        )
        if near_tie:
            break
        variants[ip, ir] = variant
        all_remaps.extend((ip, ir, dst, src) for dst, src in remaps)

    if near_tie:
        dev = torch.device("cpu") if device is None else device
        native = _his_taut_native(
            canonical_ordering,
            torch.as_tensor(res_types, dtype=torch.int32, device=dev),
            torch.as_tensor(res_type_variants, dtype=torch.int32, device=dev),
            torch.as_tensor(coords, dtype=torch.float32, device=dev),
            torch.as_tensor(atom_is_present, dtype=torch.bool, device=dev),
        )
        if native is None:
            variants, all_remaps = res_type_variants, []
        else:
            variants, dst_np = _numpy_from_tensors(native[0], native[1])
            ident = numpy.arange(max_n_atoms, dtype=dst_np.dtype)
            all_remaps = [
                (p, r, d, int(dst_np[p, r, d]))
                for p, r, d in numpy.argwhere(dst_np != ident).tolist()
            ]

    coords_out, present = _remap_atoms(coords, atom_is_present, all_remaps)
    if all_remaps and on_remaps is not None:
        on_remaps(all_remaps)
    return variants, coords_out, present


@_validate_args
def _resolve_his_tautomerization(
    canonical_ordering: CanonicalOrdering,
    res_types: Tensor[torch.int32][:, :],
    res_type_variants: Tensor[torch.int32][:, :],
    coords: Tensor[torch.float32][:, :, :, 3],
    atom_is_present: Tensor[torch.bool][:, :, :],
) -> Tuple[
    Tensor[torch.int32][:, :],
    Tensor[torch.int32][:, :],
    Tensor[torch.float32][:, :, :, 3],
    Tensor[torch.bool][:, :, :],
]:
    native = _his_taut_native(
        canonical_ordering, res_types, res_type_variants, coords, atom_is_present
    )
    if native is None:
        return (torch.zeros_like(res_types), res_type_variants, coords, atom_is_present)
    res_type_variants, dst, his_taut = native
    return (
        his_taut.to(dtype=torch.int32, device=coords.device),
        res_type_variants,
        torch.gather(coords, dim=2, index=dst.unsqueeze(3).expand(-1, -1, -1, 3)),
        torch.gather(atom_is_present, dim=2, index=dst),
    )


@toolz.functoolz.memoize(key=lambda args, kwargs: (hash(args[0]), args[1]))
def _his_atom_inds_tensor(his_inds: HisSpecialCaseIndices, device: torch.device):
    return torch.tensor(
        histidine_atom_indices(his_inds), dtype=torch.int32, device=device
    )


def _with_donor_patches(pbt: PackedBlockTypes, patches) -> PackedBlockTypes:
    if not patches:
        return pbt
    root = getattr(pbt, "_donor_patch_root", pbt)
    newest = getattr(root, "_donor_patch_newest", root)
    known = {v.name for v in newest.chem_db.variants}
    extra = tuple(p for p in patches if p.name not in known)
    if extra:
        chem_db = newest.chem_db.with_variants_applied(extra)
        rts = newest.restype_set.extended(chem_db)
        newest = PackedBlockTypes.from_restype_list(
            chem_db, rts, rts.residue_types, device=pbt.device
        )
        setattr(newest, "_donor_patch_root", root)
        setattr(root, "_donor_patch_newest", newest)
    return newest


def _translated(metal, offset, wide):
    if wide:
        source = metal.cpu() if metal.device.type == "mps" else metal
        return (
            source.double()
            + torch.as_tensor(offset, dtype=torch.float64, device=source.device)
        ).to(device=metal.device, dtype=metal.dtype)
    return metal + metal.new_tensor(offset)


def _place_site_virtuals(
    pbt,
    block_types64,
    block_coords,
    missing_atoms,
    assignments,
    *,
    _selected_host: Optional[numpy.ndarray] = None,
    _missing_host: Optional[numpy.ndarray] = None,
):
    if not assignments:
        return block_coords, missing_atoms
    bt_np = block_types64.cpu().numpy() if _selected_host is None else _selected_host
    miss_np = missing_atoms.cpu().numpy() if _missing_host is None else _missing_host
    for pose, res, atom, metal, offset, wide in _metal_common.metal_virtual_placements(
        pbt.active_block_types,
        bt_np,
        miss_np,
        assignments,
    ):
        block_coords[pose, res, atom] = _translated(
            block_coords[pose, res, metal], offset, wide
        )
        missing_atoms[pose, res, atom] = False
        if _missing_host is not None:
            _missing_host[pose, res, atom] = False
    return block_coords, missing_atoms


# ---- Methyl branch canonicalization ----


def _methyl_type_tables_host(pbt):
    return _pbt_cached(
        pbt,
        "_methyl_type_tables_host",
        lambda: _methyl.methyl_type_tables_np(
            pbt.active_block_types, pbt.chem_db, pbt.max_n_atoms
        ),
    )


def _methyl_type_tables(pbt):
    return _pbt_cached(
        pbt,
        "_methyl_type_tables",
        lambda: _pack_numpy_tuple(_methyl_type_tables_host(pbt), pbt.device),
    )


def _methyl_swap_mask(defining: torch.Tensor, desired: torch.Tensor) -> torch.Tensor:
    vol_src = defining.detach()
    if vol_src.device.type == "mps":
        vol_src, desired = vol_src.cpu().to(torch.float64), desired.cpu()
    else:
        vol_src = vol_src.to(torch.float64)
    return (_methyl._normalized_methyl_volume(vol_src) * desired < 0).to(
        defining.device
    )


def _methyl_swap_permutation(block_types, missing, allowed, tables, get_swap):
    definitions, desired, swaps = tables
    is_torch = isinstance(block_types, torch.Tensor)
    types = block_types.clamp_min(0) if is_torch else numpy.maximum(block_types, 0)
    rows = definitions[types]
    miss = (
        torch.gather(missing, 2, rows).any(dim=-1)
        if is_torch
        else numpy.take_along_axis(missing, rows, axis=2).any(axis=-1)
    )
    eligible = (block_types >= 0) & (desired[types] != 0) & ~miss
    if allowed is not None:
        eligible = eligible & allowed
    pi, bi = (
        torch.nonzero(eligible, as_tuple=True) if is_torch else numpy.nonzero(eligible)
    )
    if not len(pi):
        return None
    swap = get_swap(pi, bi, rows[pi, bi], desired[types[pi, bi]])
    pi, bi = pi[swap], bi[swap]
    if not len(pi):
        return None
    shape = (*block_types.shape, swaps.shape[1])
    perm = (
        torch.arange(shape[2], device=block_types.device).expand(shape).clone()
        if is_torch
        else numpy.broadcast_to(numpy.arange(shape[2], dtype=numpy.int64), shape).copy()
    )
    perm[pi, bi] = swaps[types[pi, bi]]
    return perm


def _normalize_methyl_block_coords_host(
    pbt,
    selected_np: numpy.ndarray,
    canonical_coords_np: numpy.ndarray,
    can_inds_np: numpy.ndarray,
    missing_np: numpy.ndarray,
    allowed_np: Optional[numpy.ndarray] = None,
) -> Optional[numpy.ndarray]:
    """Plan methyl-branch swap permutations on host without device syncs."""

    def _swap(pi, bi, def_rows, desired_sel):
        can_rows = can_inds_np[pi[:, None], bi[:, None], def_rows]
        defining = numpy.asarray(
            canonical_coords_np[pi[:, None], bi[:, None], can_rows], dtype=numpy.float64
        )
        volume = _methyl._normalized_methyl_volume(defining)
        if not bool((numpy.abs(volume) > _methyl._ORIENTATION_ROUNDOFF_BOUND).all()):
            raise ValueError(
                "Cannot canonically name a planar or numerically unresolved methyl-branch center"
            )
        return volume * desired_sel < 0

    return _methyl_swap_permutation(
        selected_np, missing_np, allowed_np, _methyl_type_tables_host(pbt), _swap
    )


def _normalize_methyl_block_coords(pbt, block_types, coords, missing, allowed=None):
    perm = _methyl_swap_permutation(
        block_types,
        missing,
        allowed,
        _methyl_type_tables(pbt),
        lambda pi, bi, def_rows, desired_sel: _methyl_swap_mask(
            coords[pi[:, None], bi[:, None], def_rows], desired_sel
        ),
    )
    if perm is None:
        return coords, None
    return torch.gather(coords, 2, perm[..., None].expand_as(coords)), perm


# ---- Block-type selection & canonical-atom extraction ----


@attr.s(auto_attribs=True, frozen=True)
class CanonicalOrderingAnnotation:
    max_n_candidates_for_var_combo: int
    co_equiv_class_is_polymeric: Tensor[torch.bool][:]
    co_polymer_connection_atoms: Tensor[torch.int64][:, 2]
    var_combo_is_real_candidate: Tensor[torch.bool][:, :, :, :]
    var_combo_candidate_bt_index: Tensor[torch.int64][:, :, :, :]
    bt_canonical_atom_is_absent: Tensor[torch.bool][:, :]
    bt_non_term_patch_added_canonical_atom_is_present: Tensor[torch.bool][:, :]
    bt_is_non_default_terminus: Tensor[torch.bool][:]
    bt_ind_to_canonical_io_equiv_class_ind: Tensor[torch.int64][:]
    bt_canonical_atom_ind_map: Tensor[torch.int64][:, :]


def _to_device_attrs(cls, host, device):
    fields = attr.asdict(host, recurse=False)
    arrays = {k: v for k, v in fields.items() if isinstance(v, numpy.ndarray)}
    fields.update(_pack_numpy_to_device(arrays, device))
    return cls(**fields)


@_validate_args
def _annotate_packed_block_types_w_canonical_res_order(
    canonical_ordering, pbt: PackedBlockTypes
):
    if getattr(pbt, "_canonical_ordering_source", None) is canonical_ordering:
        return
    _annotate_packed_block_types_w_conjugations(pbt)
    host = _canonical.prepare_canonical_selection(
        canonical_ordering,
        pbt.active_block_types,
        pbt.max_n_atoms,
        conjugations=pbt._conjugation_metadata,
    )
    pbt._canonical_selection_host = host
    pbt.canonical_ordering_annotation = _to_device_attrs(
        CanonicalOrderingAnnotation, host, pbt.device
    )
    pbt._canonical_ordering_source = canonical_ordering


def _annotate_packed_block_types_w_conjugations(pbt: PackedBlockTypes):
    if hasattr(pbt, "_conjugation_metadata"):
        return
    _annotate_packed_block_types_w_dslf_conn_inds(pbt)
    pbt._conjugation_metadata = _canonical.prepare_conjugations(pbt.active_block_types)
    for name, value in vars(pbt._conjugation_metadata).items():
        setattr(pbt, name, value)


@_validate_args
def _apply_conjugated_variants(
    canonical_ordering, pbt, block_type_ind64, covalent_bonds64
):
    if covalent_bonds64 is None or covalent_bonds64.shape[0] == 0:
        return []
    _annotate_packed_block_types_w_conjugations(pbt)
    plan = _connections.prepare_covalent_connections(
        canonical_ordering,
        pbt.active_block_types,
        pbt._conjugation_metadata,
        block_type_ind64.cpu().tolist(),
        covalent_bonds64.cpu().tolist(),
    )
    block_type_ind64.copy_(
        torch.tensor(plan.block_type_rows, dtype=torch.int64, device=pbt.device)
    )
    for message in plan.warnings:
        logger.warning(message)
    return plan.connections


@_validate_args
def _assign_block_types(
    canonical_ordering: CanonicalOrdering,
    packed_block_types: PackedBlockTypes,
    atom_is_present: Tensor[torch.bool][:, :, :],
    chain_id: Tensor[torch.int32][:, :],
    res_types: Tensor[torch.int32][:, :],
    res_type_variants: Tensor[torch.int32][:, :],
    found_disulfides64: Tensor[torch.int64][:, 3],
    res_not_connected: Optional[Tensor[torch.bool][:, :, 2]] = None,
    cyclic_closures64: Optional[Tensor[torch.int64][:, 3]] = None,
    covalent_bonds64: Optional[Tensor[torch.int64][:, 5]] = None,
    metal_connections: Optional[list] = None,
) -> Tuple[
    Tensor[torch.int64][:, :], Tensor[torch.int64][:, :, :, 2], InterBlockBondsep
]:
    _, bt64, _, conn64, _, bondsep, _, _ = _wire_block_types_with_host(
        canonical_ordering,
        packed_block_types,
        present=atom_is_present.cpu().numpy(),
        chains=chain_id.cpu().numpy(),
        types=res_types.cpu().numpy(),
        variants=res_type_variants.cpu().numpy(),
        disulfides=found_disulfides64.cpu().numpy(),
        gaps=_opt_numpy(res_not_connected),
        cycles=_opt_numpy(cyclic_closures64),
        covalent_bonds=_opt_numpy(covalent_bonds64),
        metal_rows=metal_connections,
    )
    return bt64, conn64, bondsep


def _wire_block_types_with_host(
    canonical_ordering,
    pbt,
    *,
    upload_chains: Optional[numpy.ndarray] = None,
    **host_fields,
):
    _annotate_packed_block_types_w_canonical_res_order(canonical_ordering, pbt)
    _annotate_packed_block_types_w_dslf_conn_inds(pbt)
    selected, connections = _sel.select_and_wire_canonical_host(
        canonical_ordering,
        pbt.active_block_types,
        pbt._canonical_selection_host,
        pbt._conjugation_metadata,
        **host_fields,
        max_n_conn=pbt.max_n_conn,
        logger=logger,
        strict_error_cls=RuntimeError,
    )
    selected_i64 = numpy.asarray(selected, dtype=numpy.int64)
    connections_i64 = numpy.asarray(connections, dtype=numpy.int64)
    to_upload: dict[str, numpy.ndarray] = {
        "selected": selected_i64.astype(numpy.int32, copy=False),
        "connections": connections_i64.astype(numpy.int32, copy=False),
    }
    if upload_chains is not None:
        to_upload["chains"] = numpy.asarray(upload_chains, dtype=numpy.int32)
    uploaded = _pack_numpy_to_device(to_upload, pbt.device)
    selected_i32, connections_i32 = uploaded["selected"], uploaded["connections"]
    return (
        selected_i32,
        selected_i32.to(torch.int64),
        connections_i32,
        connections_i32.to(torch.int64),
        uploaded.get("chains"),
        InterBlockBondsep.from_pbt(pbt, selected_i64, connections_i64),
        selected_i64,
        connections_i64,
    )


def _hydrogens_on_their_parents(pbt, block_types64, block_coords, missing_atoms):
    parent, dist = _pbt_cached(
        pbt,
        "_hydrogen_parent_tables",
        lambda: _pack_numpy_tuple(
            _missing.prepare_hydrogen_parents(
                pbt.active_block_types, pbt.host_data.atom_is_hydrogen, pbt.max_n_atoms
            ),
            pbt.device,
        ),
    )
    inputs = [
        block_coords,
        block_types64,
        missing_atoms,
        parent,
        dist.to(block_coords.dtype),
    ]
    if block_coords.device.type == "mps":
        inputs = [x.cpu() for x in inputs]
    return (
        _load_bridge()
        .io_op(2, inputs, _missing.BONDED_H_TOLERANCE, 0)[0]
        .to(block_coords.device)
    )


def _hydrogens_regenerated_info(pbt: PackedBlockTypes):
    def _build():
        flags = numpy.array(
            [bool(bt.hydrogens_regenerated) for bt in pbt.active_block_types],
            dtype=bool,
        )
        return (
            bool(flags.any()),
            torch.as_tensor(flags, dtype=torch.bool, device=pbt.device),
            flags,
        )

    return _pbt_cached(pbt, "_hydrogens_regenerated_info", _build)


@_validate_args
def _take_block_type_atoms_from_canonical(
    packed_block_types: PackedBlockTypes,
    block_types64: Tensor[torch.int64][:, :],
    coords: Tensor[torch.float32][:, :, :, 3],
    atom_is_present: Tensor[torch.bool][:, :, :],
    atom_occupancy: Optional[NDArray[numpy.float32][:, :, :]] = None,
    atom_b_factor: Optional[NDArray[numpy.float32][:, :, :]] = None,
    *,
    ligand_hydrogens: str = "names",
    return_real_can_inds: bool = True,
    _selected_host: Optional[numpy.ndarray] = None,
):
    pbt = packed_block_types
    assert hasattr(pbt, "canonical_ordering_annotation")
    bt_safe = block_types64.clamp_min(0)
    real_atoms = (block_types64 != -1).unsqueeze(-1) & pbt.atom_is_real[bt_safe]
    can_inds = pbt.canonical_ordering_annotation.bt_canonical_atom_ind_map[bt_safe]
    if coords.shape[2] == 0:
        block_coords = coords.new_zeros((*real_atoms.shape, 3), device=pbt.device)
        missing_atoms = torch.zeros_like(real_atoms)
    else:
        can_inds_safe = can_inds.clamp_min(0)
        block_coords = torch.where(
            real_atoms.unsqueeze(-1),
            torch.gather(coords, 2, can_inds_safe.unsqueeze(-1).expand(-1, -1, -1, 3)),
            0.0,
        )
        missing_atoms = real_atoms & ~torch.gather(atom_is_present, 2, can_inds_safe)

    _missing.validate_ligand_hydrogens(ligand_hydrogens)
    any_regen, regenerate, _ = _hydrogens_regenerated_info(pbt)
    if any_regen:
        rebuild = (
            regenerate[bt_safe].unsqueeze(-1)
            & pbt.atom_is_hydrogen[bt_safe].bool()
            & real_atoms
        )
        if ligand_hydrogens == "input":
            rebuild &= ~_hydrogens_on_their_parents(
                pbt, bt_safe, block_coords.detach(), missing_atoms
            )
        missing_atoms |= rebuild

    real_can_inds, meta = None, [None, None]
    if atom_occupancy is not None or atom_b_factor is not None:
        if _selected_host is None:
            p, b, a = torch.nonzero(real_atoms, as_tuple=True)
            real_can_inds = can_inds[p, b, a]
            pose, block, local, atom = _numpy_from_tensors(p, b, a, real_can_inds)
        else:
            bt_h = numpy.maximum(_selected_host, 0)
            real_h = (_selected_host != -1)[..., None] & pbt.host_data.atom_is_real[
                bt_h
            ]
            pose, block, local = numpy.nonzero(real_h)
            atom = pbt._canonical_selection_host.bt_canonical_atom_ind_map[
                _selected_host[pose, block], local
            ]
        for i, values in enumerate((atom_occupancy, atom_b_factor)):
            if values is not None:
                out = numpy.zeros(real_atoms.shape, dtype=numpy.float32)
                out[pose, block, local] = values[pose, block, atom]
                meta[i] = out
    if return_real_can_inds and real_can_inds is None:
        real_can_inds = can_inds[real_atoms]
    return (block_coords, missing_atoms, real_atoms, real_can_inds, meta[0], meta[1])
