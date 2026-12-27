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
from tmol_core.io import canonical as _canonical
from tmol_core.io import canonical_selection as _sel
from tmol_core.io import connections as _connections
from tmol_core.io import metal_detection as _metal_common
from tmol_core.io import missing_atoms as _missing
from tmol_core.io.canonical_ordering import histidine_atom_indices
from tmol_core.io.disulfides import (
    prepare_disulfide_search,
    resolve_disulfides,
)
from tmol_core.io.methyl_branches import (
    _ORIENTATION_ROUNDOFF_BOUND,
    _normalized_methyl_volume,
    methyl_type_tables_np,
)
from tmol_core.io.missing_atoms import (
    BONDED_H_TOLERANCE as _BONDED_H_TOLERANCE,
    validate_ligand_hydrogens as _validate_ligand_hydrogens,
)

logger = logging.getLogger(__name__)


def _pack_numpy_to_device(
    arrays: dict[str, numpy.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    """Upload same-dtype NumPy arrays to a non-CPU device in one transfer per dtype."""
    if device.type == "cpu":
        return {
            name: torch.as_tensor(arr, device=device) for name, arr in arrays.items()
        }
    groups: dict[numpy.dtype, list[tuple[str, numpy.ndarray]]] = {}
    for name, arr in arrays.items():
        np_arr = numpy.asarray(arr, order="C")
        groups.setdefault(np_arr.dtype, []).append((name, np_arr))
    result: dict[str, torch.Tensor] = {}
    for dt, items in groups.items():
        if len(items) == 1:
            name, arr = items[0]
            result[name] = torch.as_tensor(arr, device=device)
            continue
        total = sum(arr.size for _, arr in items)
        if total == 0:
            for name, arr in items:
                result[name] = torch.as_tensor(arr, device=device)
            continue
        buf = numpy.empty(total, dtype=dt)
        slices: list[tuple[str, int, int, tuple[int, ...]]] = []
        offset = 0
        for name, arr in items:
            end = offset + arr.size
            if arr.size:
                buf[offset:end] = arr.ravel()
            slices.append((name, offset, end, arr.shape))
            offset = end
        dev_buf = torch.as_tensor(buf, device=device)
        views = [dev_buf[start:end].reshape(shape) for _, start, end, shape in slices]
        dsts = [
            torch.empty(shape, dtype=dev_buf.dtype, device=device)
            for _, _, _, shape in slices
        ]
        torch._foreach_copy_(dsts, views)
        for (name, _, _, _), dst in zip(slices, dsts):
            result[name] = dst
    return result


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
    plan = prepare_disulfide_search(
        cys.cys_co_aa_inds,
        res_types.cpu().numpy(),
        None if disulfides is None else disulfides.cpu().numpy(),
        find_additional_disulfides,
        cys.sg_atoms_for_co_cys if cys.sg_atom_for_co_cys < 0 else None,
    )
    if not plan.search and disulfides is not None:
        return disulfides, torch.from_numpy(plan.variants).to(device=res_types.device)
    found, variants = resolve_disulfides(
        plan,
        coords.detach().cpu().numpy() if plan.search else None,
        cys.sg_atom_for_co_cys,
        cutoff_dis,
    )
    return (
        torch.from_numpy(found).to(device=coords.device),
        torch.from_numpy(variants).to(device=coords.device),
    )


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
    if (
        not find_additional_cyclic_closures
        or types.shape[1] == 0
        or len(conn.up_atom_for_co_restype) == 0
    ):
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
    conn = canonical_ordering.polymer_conn_inds
    if (
        not find_additional_cyclic_closures
        or res_types.shape[1] == 0
        or len(conn.up_atom_for_co_restype) == 0
    ):
        return explicit
    chains_np, types_np, coords_np, explicit_np = _numpy_from_tensors(
        chain_id, res_types, coords, explicit
    )
    found_all = _find_cyclic_closures_host(
        canonical_ordering,
        chains_np,
        types_np,
        coords_np,
        explicit_np,
        find_additional_cyclic_closures=find_additional_cyclic_closures,
        cutoff_dis=cutoff_dis,
    )
    return torch.as_tensor(found_all, dtype=torch.int64, device=device)


def _his_taut_native(
    canonical_ordering: CanonicalOrdering,
    res_types: Tensor[torch.int32][:, :],
    res_type_variants: Tensor[torch.int32][:, :],
    coords: Tensor[torch.float32][:, :, :, 3],
    atom_is_present: Tensor[torch.bool][:, :, :],
):
    his_inds = canonical_ordering.his_inds
    his_pose_ind, his_res_ind = torch.nonzero(
        torch.isin(
            res_types,
            torch.tensor(
                his_inds.his_co_aa_inds, dtype=res_types.dtype, device=res_types.device
            ),
        ),
        as_tuple=True,
    )
    if his_pose_ind.shape[0] == 0:
        return None
    return _load_bridge().io_op(
        0,
        [
            coords,
            res_types,
            res_type_variants,
            his_pose_ind,
            his_res_ind,
            atom_is_present,
            _his_atom_inds_tensor(his_inds, coords.device),
        ],
        0.0,
        0,
    )


def _his_near_tie(d1: float, d2: float) -> bool:
    if not (numpy.isfinite(d1) and numpy.isfinite(d2)):
        return True
    return abs(d1 - d2) <= 1e-5 * max(1.0, d1, d2)


def _resolve_his_near_tie_native(
    canonical_ordering: CanonicalOrdering,
    res_types: numpy.ndarray,
    res_type_variants: numpy.ndarray,
    coords: numpy.ndarray,
    atom_is_present: numpy.ndarray,
    device: torch.device | None,
):
    target_device = torch.device("cpu") if device is None else device
    native = _his_taut_native(
        canonical_ordering,
        torch.as_tensor(res_types, dtype=torch.int32, device=target_device),
        torch.as_tensor(res_type_variants, dtype=torch.int32, device=target_device),
        torch.as_tensor(coords, dtype=torch.float32, device=target_device),
        torch.as_tensor(atom_is_present, dtype=torch.bool, device=target_device),
    )
    if native is None:
        return res_type_variants, coords, atom_is_present, []
    variants_t, dst_t, _ = native
    variants = variants_t.cpu().numpy()
    dst_np = dst_t.cpu().numpy()
    ident = numpy.arange(atom_is_present.shape[2], dtype=dst_np.dtype)
    changed = numpy.argwhere(dst_np != ident)
    if not changed.size:
        return variants, coords, atom_is_present, []
    present = atom_is_present.copy()
    coords_out = coords.copy()
    remaps: list[tuple[int, int, int, int]] = []
    for ip, ir, dst_i in changed.tolist():
        src_i = int(dst_np[ip, ir, dst_i])
        present[ip, ir, dst_i] = atom_is_present[ip, ir, src_i]
        coords_out[ip, ir, dst_i] = coords[ip, ir, src_i]
        remaps.append((ip, ir, dst_i, src_i))
    return variants, coords_out, present, remaps


def _resolve_his_row_host(
    p_row: numpy.ndarray, c_row: numpy.ndarray, inds: tuple[int, ...]
) -> tuple[int, tuple[tuple[int, int], ...], bool]:
    nd1, ne2, hd1, he2, hn, nh, nn, cg = inds
    nd1_p, ne2_p, hd1_p, he2_p = (
        bool(p_row[nd1]),
        bool(p_row[ne2]),
        bool(p_row[hd1]),
        bool(p_row[he2]),
    )
    hn_p, nh_p, nn_p, cg_p = (
        bool(p_row[hn]),
        bool(p_row[nh]),
        bool(p_row[nn]),
        bool(p_row[cg]),
    )
    if hd1_p and not he2_p:
        return his_taut_variant_ND1_protonated, (), False
    if he2_p and not hd1_p:
        return his_taut_variant_NE2_protonated, (), False
    if hn_p and not hd1_p and not he2_p and nd1_p and ne2_p:
        d_nd1 = c_row[nd1] - c_row[hn]
        d_ne2 = c_row[ne2] - c_row[hn]
        dis2_nd1 = float(numpy.sum(d_nd1 * d_nd1, dtype=numpy.float64))
        dis2_ne2 = float(numpy.sum(d_ne2 * d_ne2, dtype=numpy.float64))
        if _his_near_tie(dis2_nd1, dis2_ne2):
            return 3, (), True
        if dis2_nd1 < dis2_ne2:
            return his_taut_variant_ND1_protonated, ((hd1, hn),), False
        return his_taut_variant_NE2_protonated, ((he2, hn),), False
    if nh_p and nn_p and hn_p and cg_p:
        d_nh = c_row[nh] - c_row[cg]
        d_nn = c_row[nn] - c_row[cg]
        dis2_nh = float(numpy.sum(d_nh * d_nh, dtype=numpy.float64))
        dis2_nn = float(numpy.sum(d_nn * d_nn, dtype=numpy.float64))
        if _his_near_tie(dis2_nh, dis2_nn):
            return 3, (), True
        if dis2_nh < dis2_nn:
            return (
                his_taut_variant_ND1_protonated,
                ((nd1, nh), (hd1, hn), (ne2, nn)),
                False,
            )
        return (
            his_taut_variant_NE2_protonated,
            ((nd1, nn), (he2, hn), (ne2, nh)),
            False,
        )
    if not hd1_p and not he2_p and not hn_p:
        return his_taut_variant_NE2_protonated, (), False
    if hd1_p and he2_p:
        return his_taut_variant_both_ND1_and_NE2_protonated, (), False
    return 3, (), False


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
    variants = res_type_variants.copy()
    present = atom_is_present
    coords_out = coords
    copied = False
    all_remaps: list[tuple[int, int, int, int]] = []
    near_tie = False
    for ip, ir in zip(his_pose_ind.tolist(), his_res_ind.tolist()):
        if ip < 0 or ip >= n_poses or ir < 0 or ir >= max_n_blocks:
            continue
        row_idx = 0 if table.shape[0] == 1 else int(res_types[ip, ir])
        if row_idx < 0 or row_idx >= table.shape[0]:
            continue
        inds = tuple(int(x) for x in table[row_idx])
        if min(inds) < 0 or max(inds) >= max_n_atoms:
            continue
        p_row = atom_is_present[ip, ir]
        c_row = numpy.asarray(coords[ip, ir], dtype=numpy.float32)
        variant, remaps, near_tie = _resolve_his_row_host(p_row, c_row, inds)
        if near_tie:
            break
        variants[ip, ir] = variant
        if remaps:
            if not copied:
                present = atom_is_present.copy()
                coords_out = coords.copy()
                copied = True
            for dst_i, src_i in remaps:
                present[ip, ir, dst_i] = p_row[src_i]
                coords_out[ip, ir, dst_i] = coords[ip, ir, src_i]
                all_remaps.append((ip, ir, dst_i, src_i))

    if near_tie:
        variants, coords_out, present, all_remaps = _resolve_his_near_tie_native(
            canonical_ordering,
            res_types,
            res_type_variants,
            coords,
            atom_is_present,
            device,
        )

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
    if not canonical_ordering.his_inds.his_co_aa_inds:
        return (torch.zeros_like(res_types), res_type_variants, coords, atom_is_present)

    native = _his_taut_native(
        canonical_ordering, res_types, res_type_variants, coords, atom_is_present
    )
    if native is None:
        return (torch.zeros_like(res_types), res_type_variants, coords, atom_is_present)
    res_type_variants, dst, his_taut = native
    dst3 = dst.unsqueeze(3).expand(-1, -1, -1, 3)
    return (
        his_taut.to(dtype=torch.int32, device=coords.device),
        res_type_variants,
        torch.gather(coords, dim=2, index=dst3),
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
    if hasattr(pbt, "_methyl_type_tables_host"):
        return pbt._methyl_type_tables_host
    arrays = methyl_type_tables_np(pbt.active_block_types, pbt.chem_db, pbt.max_n_atoms)
    pbt._methyl_type_tables_host = arrays
    return arrays


def _methyl_type_tables(pbt):
    if hasattr(pbt, "_methyl_type_tables"):
        return pbt._methyl_type_tables
    definitions, desired, swaps = _methyl_type_tables_host(pbt)
    packed = _pack_numpy_to_device(
        {"definitions": definitions, "desired": desired, "swaps": swaps}, pbt.device
    )
    result = (packed["definitions"], packed["desired"], packed["swaps"])
    pbt._methyl_type_tables = result
    return result


def _methyl_swap_mask(defining: torch.Tensor, desired: torch.Tensor) -> torch.Tensor:
    vol_src = defining.detach()
    if vol_src.device.type == "mps":
        vol_src, desired = vol_src.cpu().to(torch.float64), desired.cpu()
    else:
        vol_src = vol_src.to(torch.float64)
    volume = _normalized_methyl_volume(vol_src)
    return (volume * desired < 0).to(defining.device)


def _normalize_methyl_block_coords_host(
    pbt,
    selected_np: numpy.ndarray,
    canonical_coords_np: numpy.ndarray,
    can_inds_np: numpy.ndarray,
    missing_np: numpy.ndarray,
    allowed_np: Optional[numpy.ndarray] = None,
) -> Optional[numpy.ndarray]:
    """Plan methyl-branch swap permutations on host without device syncs."""
    definitions, desired, swaps = _methyl_type_tables_host(pbt)
    types = numpy.maximum(selected_np, 0)
    rows = definitions[types]
    eligible = (selected_np >= 0) & (desired[types] != 0)
    if allowed_np is not None:
        eligible = eligible & allowed_np
    eligible = eligible & ~numpy.take_along_axis(missing_np, rows, axis=2).any(axis=-1)
    pi, bi = numpy.nonzero(eligible)
    if not len(pi):
        return None
    can_rows = can_inds_np[pi[:, None], bi[:, None], rows[pi, bi]]
    defining = numpy.asarray(
        canonical_coords_np[pi[:, None], bi[:, None], can_rows], dtype=numpy.float64
    )
    volume = _normalized_methyl_volume(defining)
    if not bool((numpy.abs(volume) > _ORIENTATION_ROUNDOFF_BOUND).all()):
        raise ValueError(
            "Cannot canonically name a planar or numerically unresolved methyl-branch center"
        )
    swap = volume * desired[types[pi, bi]] < 0
    pi, bi = pi[swap], bi[swap]
    if not len(pi):
        return None
    permutation = numpy.broadcast_to(
        numpy.arange(pbt.max_n_atoms, dtype=numpy.int64),
        (*selected_np.shape, pbt.max_n_atoms),
    ).copy()
    permutation[pi, bi] = swaps[types[pi, bi]]
    return permutation


def _normalize_methyl_block_coords(pbt, block_types, coords, missing, allowed=None):
    definitions, desired, swaps = _methyl_type_tables(pbt)
    types = block_types.clamp_min(0)
    rows = definitions[types]
    eligible = (block_types >= 0) & (desired[types] != 0)
    if allowed is not None:
        eligible = eligible & allowed
    eligible = eligible & ~torch.gather(missing, 2, rows).any(dim=-1)
    pi, bi = torch.nonzero(eligible, as_tuple=True)
    if not len(pi):
        return coords, None
    swap = _methyl_swap_mask(
        coords[pi[:, None], bi[:, None], rows[pi, bi]], desired[types[pi, bi]]
    )
    pi, bi = pi[swap], bi[swap]
    if not len(pi):
        return coords, None
    permutation = (
        torch.arange(coords.shape[2], device=coords.device)
        .expand(coords.shape[:3])
        .clone()
    )
    permutation[pi, bi] = swaps[types[pi, bi]]
    return (
        torch.gather(coords, 2, permutation[..., None].expand_as(coords)),
        permutation,
    )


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
    np_fields = {}
    other_fields = {}
    for f in attr.fields(type(host)):
        v = getattr(host, f.name)
        if isinstance(v, numpy.ndarray):
            np_fields[f.name] = v
        else:
            other_fields[f.name] = v
    dev_fields = _pack_numpy_to_device(np_fields, pbt.device)
    pbt.canonical_ordering_annotation = CanonicalOrderingAnnotation(
        **other_fields, **dev_fields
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
    return _wire_block_types(
        canonical_ordering,
        packed_block_types,
        present=atom_is_present.cpu().numpy(),
        chains=chain_id.cpu().numpy(),
        types=res_types.cpu().numpy(),
        variants=res_type_variants.cpu().numpy(),
        disulfides=found_disulfides64.cpu().numpy(),
        gaps=None if res_not_connected is None else res_not_connected.cpu().numpy(),
        cycles=None if cyclic_closures64 is None else cyclic_closures64.cpu().numpy(),
        covalent_bonds=(
            None if covalent_bonds64 is None else covalent_bonds64.cpu().numpy()
        ),
        metal_rows=metal_connections,
    )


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
    selected_i32 = uploaded["selected"]
    connections_i32 = uploaded["connections"]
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


def _wire_block_types(canonical_ordering, pbt, **host_fields):
    _, bt64, _, conn64, _, bondsep, _, _ = _wire_block_types_with_host(
        canonical_ordering, pbt, **host_fields
    )
    return bt64, conn64, bondsep


def _annotate_pbt_w_hydrogen_parents(pbt: PackedBlockTypes):
    if hasattr(pbt, "hydrogen_parent"):
        return
    parent, length = _missing.prepare_hydrogen_parents(
        pbt.active_block_types, pbt.host_data.atom_is_hydrogen, pbt.max_n_atoms
    )
    pbt.hydrogen_parent = torch.as_tensor(parent, device=pbt.device)
    pbt.hydrogen_parent_distance = torch.as_tensor(length, device=pbt.device)


def _hydrogens_on_their_parents(pbt, block_types64, block_coords, missing_atoms):
    _annotate_pbt_w_hydrogen_parents(pbt)
    inputs = [
        block_coords,
        block_types64,
        missing_atoms,
        pbt.hydrogen_parent,
        pbt.hydrogen_parent_distance.to(block_coords.dtype),
    ]
    if block_coords.device.type == "mps":
        inputs = [x.cpu() for x in inputs]
    return (
        _load_bridge()
        .io_op(2, inputs, _BONDED_H_TOLERANCE, 0)[0]
        .to(block_coords.device)
    )


def _hydrogens_regenerated_info(pbt: PackedBlockTypes):
    regen_info = getattr(pbt, "_hydrogens_regenerated_info", None)
    if regen_info is None:
        flags = numpy.array(
            [bool(bt.hydrogens_regenerated) for bt in pbt.active_block_types],
            dtype=bool,
        )
        regen_info = (
            bool(flags.any()),
            torch.as_tensor(flags, dtype=torch.bool, device=pbt.device),
            flags,
        )
        pbt._hydrogens_regenerated_info = regen_info
    return regen_info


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
    can_ann = pbt.canonical_ordering_annotation
    device = pbt.device
    bt_safe = block_types64.clamp_min(0)
    real_atoms = (block_types64 != -1).unsqueeze(-1) & pbt.atom_is_real[bt_safe]
    can_inds = can_ann.bt_canonical_atom_ind_map[bt_safe]
    if coords.shape[2] == 0:
        block_coords = coords.new_zeros((*real_atoms.shape, 3), device=device)
        missing_atoms = torch.zeros_like(real_atoms)
    else:
        can_inds_safe = can_inds.clamp_min(0)
        block_coords = torch.where(
            real_atoms.unsqueeze(-1),
            torch.gather(coords, 2, can_inds_safe.unsqueeze(-1).expand(-1, -1, -1, 3)),
            0.0,
        )
        missing_atoms = real_atoms & ~torch.gather(atom_is_present, 2, can_inds_safe)

    _validate_ligand_hydrogens(ligand_hydrogens)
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

    real_can_inds = None
    need_meta = atom_occupancy is not None or atom_b_factor is not None
    if need_meta and _selected_host is not None:
        bt_host_safe = numpy.maximum(_selected_host, 0)
        real_host = (_selected_host != -1)[..., None] & pbt.host_data.atom_is_real[
            bt_host_safe
        ]
        pose, block, local = numpy.nonzero(real_host)
        atom = pbt._canonical_selection_host.bt_canonical_atom_ind_map[
            _selected_host[pose, block], local
        ]
        if return_real_can_inds:
            real_can_inds = can_inds[real_atoms]
    elif need_meta:
        p, b, a = torch.nonzero(real_atoms, as_tuple=True)
        real_can_inds = can_inds[p, b, a]
        pose, block, local, atom = _numpy_from_tensors(p, b, a, real_can_inds)
    elif return_real_can_inds:
        real_can_inds = can_inds[real_atoms]

    def block_layout(values):
        if values is None:
            return None
        result = numpy.zeros(real_atoms.shape, dtype=numpy.float32)
        result[pose, block, local] = values[pose, block, atom]
        return result

    return (
        block_coords,
        missing_atoms,
        real_atoms,
        real_can_inds,
        block_layout(atom_occupancy),
        block_layout(atom_b_factor),
    )
