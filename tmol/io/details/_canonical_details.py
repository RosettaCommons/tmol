"""Torch adapters for canonical left-justification, variants, metals, and selection."""

import logging
from typing import Optional, Tuple

import attr
import numpy  # noqa: F401
import numpy as np
import toolz.functoolz
import torch

from tmol._load_ext import _load_bridge
from tmol.io._canonical import CanonicalOrdering, HisSpecialCaseIndices
from tmol.pose._packed_block_types import (
    PackedBlockTypes,
    _annotate_packed_block_types_w_dslf_conn_inds,
)
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility._auto_number import AutoNumber
from tmol.utility._device import _numpy_from_tensors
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
from tmol_core.io.canonical_records import (  # noqa: F401
    left_justify_canonical_form as _left_justify_canonical_form,
)
from tmol_core.pose.bond_separation import InterBlockBondsep

logger = logging.getLogger(__name__)


def _pack_numpy_to_device(
    arrays: dict[str, np.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    """Upload same-dtype NumPy arrays to a non-CPU device in one transfer per dtype."""
    if device.type == "cpu":
        return {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
    groups: dict[np.dtype, list[tuple[str, np.ndarray]]] = {}
    for name, arr in arrays.items():
        a = np.asarray(arr, order="C")
        groups.setdefault(a.dtype, []).append((name, a))
    out: dict[str, torch.Tensor] = {}
    for dt, items in groups.items():
        if len(items) == 1 or not any(a.size for _, a in items):
            out.update((k, torch.as_tensor(v, device=device)) for k, v in items)
            continue
        names, arrs = zip(*items)
        packed = torch.as_tensor(
            np.concatenate([a.ravel() for a in arrs], dtype=dt), device=device
        )
        parts = packed.split([a.size for a in arrs])
        views = [p.view(a.shape) for p, a in zip(parts, arrs)]
        # Keep independent storage and version counters for each table.
        dsts = [v.new_empty(v.shape) for v in views]
        torch._foreach_copy_(dsts, views)
        out.update(zip(names, dsts))
    return out


def _pack_numpy_tuple(arrays, device: torch.device) -> tuple[torch.Tensor, ...]:
    packed = _pack_numpy_to_device(dict(enumerate(arrays)), device)
    return tuple(packed[i] for i in range(len(arrays)))


def _opt_numpy(tensor: torch.Tensor | None) -> np.ndarray | None:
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
    cys, dev = canonical_ordering.cys_inds, res_types.device
    if not cys.cys_co_aa_inds:
        z = torch.zeros((0, 3), dtype=torch.int64, device=dev)
        return z, torch.zeros_like(res_types)
    sg = cys.sg_atoms_for_co_cys if cys.sg_atom_for_co_cys < 0 else None
    rt_np, d_np = res_types.cpu().numpy(), _opt_numpy(disulfides)
    plan = _disulfides.prepare_disulfide_search(
        cys.cys_co_aa_inds, rt_np, d_np, find_additional_disulfides, sg
    )
    if not plan.search and disulfides is not None:
        return disulfides, torch.from_numpy(plan.variants).to(device=dev)
    xyz = coords.detach().cpu().numpy() if plan.search else None
    res = _disulfides.resolve_disulfides(plan, xyz, cys.sg_atom_for_co_cys, cutoff_dis)
    return _pack_numpy_tuple(res, coords.device)


def _can_find_cycles(conn, types, enabled):
    return enabled and types.shape[1] != 0 and len(conn.up_atom_for_co_restype) != 0


def _find_cyclic_closures_host(
    canonical_ordering,
    chains: np.ndarray,
    types: np.ndarray,
    coords_np: np.ndarray,
    cyclic_bonds_np: np.ndarray | None = None,
    find_additional_cyclic_closures: bool = True,
    cutoff_dis: float = 2.0,
) -> np.ndarray:
    exp = (
        np.empty((0, 3), dtype=np.int64)
        if cyclic_bonds_np is None
        else np.asarray(cyclic_bonds_np, dtype=np.int64).reshape(-1, 3)
    )
    conn = canonical_ordering.polymer_conn_inds
    if not _can_find_cycles(conn, types, find_additional_cyclic_closures):
        return exp
    up, dn = conn.up_atom_for_co_restype, conn.down_atom_for_co_restype
    t64 = np.asarray(types, dtype=np.int64)
    partners = _sel.canonical_cycles(t64, chains, up, dn, coords_np, exp, cutoff_dis)
    pose, last = np.nonzero(partners >= 0)
    if not len(pose):
        return exp
    cols = (pose, last, partners[pose, last])
    found = np.column_stack(cols).astype(np.int64, copy=False)
    return np.concatenate((exp, found), axis=0) if len(exp) else found


def _find_cyclic_closures(
    canonical_ordering,
    chain_id,
    res_types,
    coords,
    cyclic_bonds=None,
    find_additional_cyclic_closures=True,
    cutoff_dis=2.0,
):
    dev, conn = res_types.device, canonical_ordering.polymer_conn_inds
    exp = (
        torch.empty((0, 3), dtype=torch.int64, device=dev)
        if cyclic_bonds is None
        else cyclic_bonds
    )
    if not _can_find_cycles(conn, res_types, find_additional_cyclic_closures):
        return exp
    host = _numpy_from_tensors(chain_id, res_types, coords, exp)
    found = _find_cyclic_closures_host(canonical_ordering, *host, cutoff_dis=cutoff_dis)
    return torch.as_tensor(found, dtype=torch.int64, device=dev)


def _his_taut_native(co, res_types, variants, coords, present):
    his = co.his_inds
    if not his.his_co_aa_inds:
        return None
    ids = torch.tensor(
        his.his_co_aa_inds, dtype=res_types.dtype, device=res_types.device
    )
    pi, ri = torch.nonzero(torch.isin(res_types, ids), as_tuple=True)
    if pi.shape[0] == 0:
        return None
    hi = _his_atom_inds_tensor(his, coords.device)
    args = [coords, res_types, variants, pi, ri, present, hi]
    return _load_bridge().io_op(0, args, 0.0, 0)


def _remap_atoms(coords, present, remaps):
    if not remaps:
        return coords, present
    cp = torch.Tensor.clone if isinstance(coords, torch.Tensor) else np.ndarray.copy
    xyz, mask = cp(coords), cp(present)
    for p, r, dst, src in remaps:
        xyz[p, r, dst], mask[p, r, dst] = coords[p, r, src], present[p, r, src]
    return xyz, mask


def _resolve_his_row_host(
    p_row: np.ndarray, c_row: np.ndarray, inds: tuple[int, ...]
) -> tuple[int, tuple[tuple[int, int], ...], bool]:
    nd1, ne2, hd1, he2, hn, nh, nn, cg = inds
    nd1_p, ne2_p, hd1_p, he2_p, hn_p, nh_p, nn_p, cg_p = (bool(p_row[i]) for i in inds)
    v_ne2, v_nd1 = his_taut_variant_NE2_protonated, his_taut_variant_ND1_protonated
    if hd1_p != he2_p:
        return (v_nd1 if hd1_p else v_ne2), (), False
    named = hn_p and not hd1_p and nd1_p and ne2_p
    if named or (nh_p and nn_p and hn_p and cg_p):
        # Named nitrogens: locate H relative to ND1 and NE2. Otherwise
        # locate the protonated and unprotonated nitrogens relative to CG.
        a, b, ref = (nd1, ne2, hn) if named else (nh, nn, cg)
        d1 = float(np.sum((c_row[a] - c_row[ref]) ** 2, dtype=np.float64))
        d2 = float(np.sum((c_row[b] - c_row[ref]) ** 2, dtype=np.float64))
        tol = 1e-5 * max(1.0, d1, d2)
        if not (np.isfinite(d1) and np.isfinite(d2)) or abs(d1 - d2) <= tol:
            return 3, (), True
        if d1 < d2:
            rm = ((hd1, hn),) if named else ((nd1, nh), (hd1, hn), (ne2, nn))
            return v_nd1, rm, False
        rm = ((he2, hn),) if named else ((nd1, nn), (he2, hn), (ne2, nh))
        return v_ne2, rm, False
    if not hd1_p and not hn_p:
        return v_ne2, (), False
    return (his_taut_variant_both_ND1_and_NE2_protonated if hd1_p else 3), (), False


def _resolve_his_tautomerization_host(
    canonical_ordering: CanonicalOrdering,
    res_types: np.ndarray,
    res_type_variants: np.ndarray,
    coords: np.ndarray,
    atom_is_present: np.ndarray,
    his_rows: tuple[np.ndarray, np.ndarray],
    *,
    device: torch.device | None = None,
    on_remaps=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve histidine tautomer variants and atom presence on host NumPy arrays."""
    his_p, his_r = his_rows
    if not len(his_p):
        return res_type_variants, coords, atom_is_present
    table = histidine_atom_indices(canonical_ordering.his_inds)
    n_poses, max_b, max_a = atom_is_present.shape
    variants, all_remaps, near_tie = res_type_variants.copy(), [], False
    for ip, ir in zip(his_p.tolist(), his_r.tolist()):
        if not (0 <= ip < n_poses and 0 <= ir < max_b):
            continue
        ridx = 0 if table.shape[0] == 1 else int(res_types[ip, ir])
        if not (0 <= ridx < table.shape[0]):
            continue
        inds = tuple(int(x) for x in table[ridx])
        if min(inds) < 0 or max(inds) >= max_a:
            continue
        var, remaps, near_tie = _resolve_his_row_host(
            atom_is_present[ip, ir], np.asarray(coords[ip, ir], np.float32), inds
        )
        if near_tie:
            break
        variants[ip, ir] = var
        all_remaps.extend((ip, ir, dst, src) for dst, src in remaps)

    if near_tie:
        dev = torch.device("cpu") if device is None else device
        dts = (torch.int32, torch.int32, torch.float32, torch.bool)
        arrs = (res_types, res_type_variants, coords, atom_is_present)
        ts = (torch.as_tensor(a, dtype=dt, device=dev) for a, dt in zip(arrs, dts))
        native = _his_taut_native(canonical_ordering, *ts)
        if native is None:
            variants, all_remaps = res_type_variants, []
        else:
            variants, dst_np = _numpy_from_tensors(native[0], native[1])
            ident = np.arange(max_a, dtype=dst_np.dtype)
            rows = np.argwhere(dst_np != ident).tolist()
            all_remaps = [(p, r, d, int(dst_np[p, r, d])) for p, r, d in rows]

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
        return torch.zeros_like(res_types), res_type_variants, coords, atom_is_present
    variants, dst, his_taut = native
    g_c = torch.gather(coords, 2, dst.unsqueeze(3).expand(-1, -1, -1, 3))
    g_p = torch.gather(atom_is_present, 2, dst)
    return his_taut.to(dtype=torch.int32, device=coords.device), variants, g_c, g_p


@toolz.functoolz.memoize(key=lambda args, kwargs: (hash(args[0]), args[1]))
def _his_atom_inds_tensor(his_inds: HisSpecialCaseIndices, device: torch.device):
    idx = histidine_atom_indices(his_inds)
    return torch.tensor(idx, dtype=torch.int32, device=device)


def _with_donor_patches(pbt: PackedBlockTypes, patches) -> PackedBlockTypes:
    if not patches:
        return pbt
    root = getattr(pbt, "_donor_patch_root", pbt)
    newest = getattr(root, "_donor_patch_newest", root)
    known = {v.name for v in newest.chem_db.variants}
    if extra := tuple(p for p in patches if p.name not in known):
        db = newest.chem_db.with_variants_applied(extra)
        rts = newest.restype_set.extended(db)
        fn = PackedBlockTypes.from_restype_list
        newest = fn(db, rts, rts.residue_types, device=pbt.device)
        newest._donor_patch_root, root._donor_patch_newest = root, newest
    return newest


def _translated(metal, offset, wide):
    if not wide:
        return metal + metal.new_tensor(offset)
    src = metal.cpu() if metal.device.type == "mps" else metal
    out = src.double() + torch.as_tensor(offset, dtype=torch.float64, device=src.device)
    return out.to(device=metal.device, dtype=metal.dtype)


def _place_site_virtuals(
    pbt,
    block_types64,
    block_coords,
    missing_atoms,
    assignments,
    *,
    _selected_host: np.ndarray | None = None,
    _missing_host: np.ndarray | None = None,
):
    if not assignments:
        return block_coords, missing_atoms
    bt_np = block_types64.cpu().numpy() if _selected_host is None else _selected_host
    miss_np = missing_atoms.cpu().numpy() if _missing_host is None else _missing_host
    pts = _metal_common.metal_virtual_placements(
        pbt.active_block_types, bt_np, miss_np, assignments
    )
    for p, r, a, m, off, wide in pts:
        block_coords[p, r, a] = _translated(block_coords[p, r, m], off, wide)
        missing_atoms[p, r, a] = False
        if _missing_host is not None:
            _missing_host[p, r, a] = False
    return block_coords, missing_atoms


# ---- Methyl branch canonicalization ----


def _methyl_type_tables_host(pbt):
    def build():
        return _methyl.methyl_type_tables_np(
            pbt.active_block_types,
            pbt.chem_db,
            pbt.max_n_atoms,
        )

    return _pbt_cached(pbt, "_methyl_type_tables_host", build)


def _methyl_type_tables(pbt):
    def build():
        return _pack_numpy_tuple(_methyl_type_tables_host(pbt), pbt.device)

    return _pbt_cached(pbt, "_methyl_type_tables", build)


def _methyl_swap_mask(defining: torch.Tensor, desired: torch.Tensor) -> torch.Tensor:
    vol = defining.detach()
    if vol.device.type == "mps":
        vol, desired = vol.cpu(), desired.cpu()
    m = _methyl._normalized_methyl_volume(vol.to(torch.float64)) * desired < 0
    return m.to(defining.device)


def _methyl_swap_permutation(block_types, missing, allowed, tables, get_swap):
    defs, desired, swaps = tables
    is_t = isinstance(block_types, torch.Tensor)
    types = block_types.clamp_min(0) if is_t else np.maximum(block_types, 0)
    rows = defs[types]
    if is_t:
        miss = torch.gather(missing, 2, rows).any(dim=-1)
    else:
        miss = np.take_along_axis(missing, rows, axis=2).any(axis=-1)
    elig = (block_types >= 0) & (desired[types] != 0) & ~miss
    if allowed is not None:
        elig = elig & allowed
    pi, bi = torch.nonzero(elig, as_tuple=True) if is_t else np.nonzero(elig)
    if not len(pi):
        return None
    swap = get_swap(pi, bi, rows[pi, bi], desired[types[pi, bi]])
    pi, bi = pi[swap], bi[swap]
    if not len(pi):
        return None
    sh = (*block_types.shape, swaps.shape[1])
    if is_t:
        perm = torch.arange(sh[2], device=block_types.device).expand(sh).clone()
    else:
        perm = np.broadcast_to(np.arange(sh[2], dtype=np.int64), sh).copy()
    perm[pi, bi] = swaps[types[pi, bi]]
    return perm


def _normalize_methyl_block_coords_host(
    pbt,
    selected_np: np.ndarray,
    canonical_coords_np: np.ndarray,
    can_inds_np: np.ndarray,
    missing_np: np.ndarray,
    allowed_np: np.ndarray | None = None,
) -> np.ndarray | None:
    """Plan methyl-branch swap permutations on host without device syncs."""

    def _swap(pi, bi, def_rows, desired_sel):
        can = can_inds_np[pi[:, None], bi[:, None], def_rows]
        xyz = np.asarray(
            canonical_coords_np[pi[:, None], bi[:, None], can], dtype=np.float64
        )
        vol = _methyl._normalized_methyl_volume(xyz)
        if not bool((np.abs(vol) > _methyl._ORIENTATION_ROUNDOFF_BOUND).all()):
            raise ValueError(
                "Cannot canonically name a planar or numerically unresolved methyl-branch center"
            )
        return vol * desired_sel < 0

    tbls = _methyl_type_tables_host(pbt)
    return _methyl_swap_permutation(selected_np, missing_np, allowed_np, tbls, _swap)


def _normalize_methyl_block_coords(pbt, block_types, coords, missing, allowed=None):
    def _swap(pi, bi, rows, des):
        return _methyl_swap_mask(coords[pi[:, None], bi[:, None], rows], des)

    tbls = _methyl_type_tables(pbt)
    perm = _methyl_swap_permutation(block_types, missing, allowed, tbls, _swap)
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
    flds = attr.asdict(host, recurse=False)
    arrs = {k: v for k, v in flds.items() if isinstance(v, np.ndarray)}
    flds.update(_pack_numpy_to_device(arrs, device))
    return cls(**flds)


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
    ann = _to_device_attrs(CanonicalOrderingAnnotation, host, pbt.device)
    pbt.canonical_ordering_annotation = ann
    pbt._canonical_ordering_source = canonical_ordering


def _annotate_packed_block_types_w_conjugations(pbt: PackedBlockTypes):
    if hasattr(pbt, "_conjugation_metadata"):
        return
    _annotate_packed_block_types_w_dslf_conn_inds(pbt)
    meta = _canonical.prepare_conjugations(pbt.active_block_types)
    pbt._conjugation_metadata = meta
    for name, value in vars(meta).items():
        setattr(pbt, name, value)


@_validate_args
def _apply_conjugated_variants(
    canonical_ordering, pbt, block_type_ind64, covalent_bonds64
):
    if covalent_bonds64 is None or covalent_bonds64.shape[0] == 0:
        return []
    _annotate_packed_block_types_w_conjugations(pbt)
    bt_l, cb_l = block_type_ind64.cpu().tolist(), covalent_bonds64.cpu().tolist()
    plan = _connections.prepare_covalent_connections(
        canonical_ordering,
        pbt.active_block_types,
        pbt._conjugation_metadata,
        bt_l,
        cb_l,
    )
    rows = torch.tensor(plan.block_type_rows, dtype=torch.int64, device=pbt.device)
    block_type_ind64.copy_(rows)
    for msg in plan.warnings:
        logger.warning(msg)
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
    res = _wire_block_types_with_host(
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
    return res[1], res[3], res[5]


def _wire_block_types_with_host(
    canonical_ordering,
    pbt,
    *,
    upload_chains: np.ndarray | None = None,
    **host_fields,
):
    _annotate_packed_block_types_w_canonical_res_order(canonical_ordering, pbt)
    _annotate_packed_block_types_w_dslf_conn_inds(pbt)
    sel, conn = _sel.select_and_wire_canonical_host(
        canonical_ordering,
        pbt.active_block_types,
        pbt._canonical_selection_host,
        pbt._conjugation_metadata,
        **host_fields,
        max_n_conn=pbt.max_n_conn,
        logger=logger,
        strict_error_cls=RuntimeError,
    )
    sel64, conn64 = np.asarray(sel, np.int64), np.asarray(conn, np.int64)
    up = {
        "sel": sel64.astype(np.int32, copy=False),
        "conn": conn64.astype(np.int32, copy=False),
    }
    if upload_chains is not None:
        up["chains"] = np.asarray(upload_chains, dtype=np.int32)
    dev_t = _pack_numpy_to_device(up, pbt.device)
    s32, c32 = dev_t["sel"], dev_t["conn"]
    s64, c64 = s32.to(torch.int64), c32.to(torch.int64)
    sep = InterBlockBondsep.from_pbt(pbt, sel64, conn64)
    return s32, s64, c32, c64, dev_t.get("chains"), sep, sel64, conn64


def _hydrogens_on_their_parents(pbt, bt64, block_coords, missing_atoms):
    def build():
        ts = _missing.prepare_hydrogen_parents(
            pbt.active_block_types, pbt.host_data.atom_is_hydrogen, pbt.max_n_atoms
        )
        return _pack_numpy_tuple(ts, pbt.device)

    parent, dist = _pbt_cached(pbt, "_hydrogen_parent_tables", build)
    ins = [block_coords, bt64, missing_atoms, parent, dist.to(block_coords.dtype)]
    if block_coords.device.type == "mps":
        ins = [x.cpu() for x in ins]
    out = _load_bridge().io_op(2, ins, _missing.BONDED_H_TOLERANCE, 0)[0]
    return out.to(block_coords.device)


def _hydrogens_regenerated_info(pbt: PackedBlockTypes):
    def _build():
        f = np.array(
            [bool(b.hydrogens_regenerated) for b in pbt.active_block_types], bool
        )
        return bool(f.any()), torch.as_tensor(f, dtype=torch.bool, device=pbt.device), f

    return _pbt_cached(pbt, "_hydrogens_regenerated_info", _build)


@_validate_args
def _take_block_type_atoms_from_canonical(
    packed_block_types: PackedBlockTypes,
    block_types64: Tensor[torch.int64][:, :],
    coords: Tensor[torch.float32][:, :, :, 3],
    atom_is_present: Tensor[torch.bool][:, :, :],
    atom_occupancy: Optional[NDArray[np.float32][:, :, :]] = None,
    atom_b_factor: Optional[NDArray[np.float32][:, :, :]] = None,
    *,
    ligand_hydrogens: str = "names",
    return_real_can_inds: bool = True,
    _selected_host: Optional[np.ndarray] = None,
):
    pbt = packed_block_types
    assert hasattr(pbt, "canonical_ordering_annotation")
    bt_safe = block_types64.clamp_min(0)
    real = (block_types64 != -1).unsqueeze(-1) & pbt.atom_is_real[bt_safe]
    can = pbt.canonical_ordering_annotation.bt_canonical_atom_ind_map[bt_safe]
    if coords.shape[2] == 0:
        b_coords = coords.new_zeros((*real.shape, 3), device=pbt.device)
        missing = torch.zeros_like(real)
    else:
        csafe = can.clamp_min(0)
        g_c = torch.gather(coords, 2, csafe.unsqueeze(-1).expand(-1, -1, -1, 3))
        b_coords = torch.where(real.unsqueeze(-1), g_c, 0.0)
        missing = real & ~torch.gather(atom_is_present, 2, csafe)

    _missing.validate_ligand_hydrogens(ligand_hydrogens)
    any_regen, regen, _ = _hydrogens_regenerated_info(pbt)
    if any_regen:
        h_mask = pbt.atom_is_hydrogen[bt_safe].bool()
        rebuild = regen[bt_safe].unsqueeze(-1) & h_mask & real
        if ligand_hydrogens == "input":
            on_p = _hydrogens_on_their_parents(pbt, bt_safe, b_coords.detach(), missing)
            rebuild &= ~on_p
        missing |= rebuild

    real_can, meta = None, [None, None]
    if atom_occupancy is not None or atom_b_factor is not None:
        if _selected_host is None:
            p, b, a = torch.nonzero(real, as_tuple=True)
            real_can = can[p, b, a]
            pose, blk, loc, atom = _numpy_from_tensors(p, b, a, real_can)
        else:
            bt_h = np.maximum(_selected_host, 0)
            real_h = (_selected_host != -1)[..., None] & pbt.host_data.atom_is_real[
                bt_h
            ]
            pose, blk, loc = np.nonzero(real_h)
            cmap = pbt._canonical_selection_host.bt_canonical_atom_ind_map
            atom = cmap[_selected_host[pose, blk], loc]
        for i, vals in enumerate((atom_occupancy, atom_b_factor)):
            if vals is not None:
                out = np.zeros(real.shape, dtype=np.float32)
                out[pose, blk, loc] = vals[pose, blk, atom]
                meta[i] = out
    if return_real_can_inds and real_can is None:
        real_can = can[real]
    return b_coords, missing, real, real_can, meta[0], meta[1]
