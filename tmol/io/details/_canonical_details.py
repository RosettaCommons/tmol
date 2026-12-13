"""Torch adapters for canonical left-justification, variants, metals, and selection."""

import logging
from typing import Optional, Tuple

import attr
import numpy
import toolz.functoolz
import torch

from tmol.database.chemical import NEUTRAL_TERMINUS_VAR_BASE
from tmol.io._canonical_ordering import CanonicalOrdering, HisSpecialCaseIndices
from tmol.pose._connections import (  # noqa: F401
    _assert_connections_are_well_formed,
    _wire_canonical_connections,
)
from tmol.pose._inter_block_bondsep import InterBlockBondsep
from tmol.pose._packed_block_types import (
    PackedBlockTypes,
    _annotate_packed_block_types_w_dslf_conn_inds,
)
from tmol.pose._pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY
from tmol.pose._pose_stack_builder import PoseStackBuilder
from tmol.score.common._stack_condense import _condense_torch_inds
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility._auto_number import AutoNumber
from tmol_core.chemical import _metal_table
from tmol_core.io import canonical as _canonical
from tmol_core.io import canonical_selection as _sel
from tmol_core.io import connections as _connections
from tmol_core.io import metal_detection as _metal_common
from tmol_core.io import missing_atoms as _missing
from tmol_core.io.canonical import (  # noqa: F401
    _assign_var_inds_for_bt,
    _map_term_to_int,
    _term_and_spcase_var_candidate_lists,
)
from tmol_core.io.canonical_ordering import histidine_atom_indices
from tmol_core.io.disulfides import (  # noqa: F401
    find_disulfide_pairs as _find_disulf_numba,
    prepare_disulfide_search,
    resolve_disulfides,
)
from tmol_core.io.methyl_branches import (  # noqa: F401
    _DEFINITIONS,
    _SOURCE_EQUIVALENT,
    annotate_methyl_source_equivalence as _annotate_methyl_source_equivalence,
    methyl_type_tables_np,
)
from tmol_core.io.missing_atoms import (  # noqa: F401
    BONDED_H_TOLERANCE as _BONDED_H_TOLERANCE,
    LIGAND_HYDROGEN_MODES,
    validate_ligand_hydrogens as _validate_ligand_hydrogens,
)
from tmol_core.io.protonation import (
    neutral_terminus_patches,
    select_protonation_variants_host,
    variant_atoms,
)

logger = logging.getLogger(__name__)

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


def _to_host(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value


# ---- Left justification ----


def _left_justify_residue_indices(res_types, rows, res_columns):
    """Rewrite a pose-indexed table's residue columns to left-justified indices."""
    is_real = res_types != -1
    old_2_new = torch.full(
        res_types.shape, -1, dtype=torch.int64, device=res_types.device
    )
    old_2_new[is_real] = torch.cumsum(is_real, dim=1)[is_real] - 1
    pose_ind = rows[:, 0]
    rewritten = rows.clone()
    for column in res_columns:
        rewritten[:, column] = old_2_new[pose_ind, rows[:, column]]
        if not bool((rewritten[:, column] >= 0).all()):
            missing = rows[rewritten[:, column] < 0][:20].tolist()
            raise ValueError(
                "bond endpoints name residues that are not present "
                f"(pose, ...): {missing}"
            )
    return rewritten


def _left_justify_canonical_form(
    chain_id: Tensor[torch.int32][:, :],
    res_types: Tensor[torch.int32][:, :],
    coords: Tensor[torch.float32][:, :, :, 3],
    atom_is_present: Optional[Tensor[torch.bool][:, :, :]] = None,
    disulfides: Optional[Tensor[torch.int64][:, 3]] = None,
    cyclic_bonds: Optional[Tensor[torch.int64][:, 3]] = None,
    covalent_bonds: Optional[Tensor[torch.int64][:, 5]] = None,
    res_not_connected: Optional[Tensor[torch.bool][:, :, 2]] = None,
    res_labels: Optional[NDArray[int][:, :]] = None,
    res_ins_codes: Optional[NDArray[str][:, :]] = None,
    chain_labels: Optional[NDArray[str][:, :]] = None,
    atom_occupancy: Optional[NDArray[float][:, :, :]] = None,
    atom_b_factor: Optional[NDArray[float][:, :, :]] = None,
):
    old_res_types = res_types
    cinds = _condense_torch_inds(res_types != -1, res_types.device)
    good_cinds = cinds[cinds >= 0].view(-1)
    nz_cinds = torch.nonzero(cinds >= 0, as_tuple=False)
    np_nz = nz_cinds.cpu().numpy()
    np_good = good_cinds.cpu().numpy()

    def lj(x, fill):
        if x is None:
            return None
        out = torch.full_like(x, fill)
        out[nz_cinds[:, 0], nz_cinds[:, 1]] = x[nz_cinds[:, 0], good_cinds]
        return out

    def lj_np(x, fill):
        if x is None:
            return None
        out = numpy.full_like(x, fill)
        out[np_nz[:, 0], np_nz[:, 1]] = x[np_nz[:, 0], np_good]
        return out

    def lj_rows(rows, cols):
        return (
            None
            if rows is None
            else _left_justify_residue_indices(old_res_types, rows, cols)
        )

    return (
        lj(chain_id, -1),
        lj(res_types, -1),
        lj(coords, float("nan")),
        lj(atom_is_present, 0),
        lj_rows(disulfides, (1, 2)),
        lj_rows(cyclic_bonds, (1, 2)),
        lj_rows(covalent_bonds, (1, 3)),
        lj(res_not_connected, False),
        lj_np(res_labels, 0),
        lj_np(res_ins_codes, ""),
        lj_np(chain_labels, ""),
        lj_np(atom_occupancy, DEFAULT_ATOM_OCCUPANCY),
        lj_np(atom_b_factor, DEFAULT_ATOM_B_FACTOR),
    )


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
    partners = torch.from_numpy(
        _sel.canonical_cycles(
            res_types.to(torch.int64).cpu().numpy(),
            chain_id.cpu().numpy(),
            conn.up_atom_for_co_restype,
            conn.down_atom_for_co_restype,
            coords.detach().cpu().numpy(),
            explicit.cpu().numpy(),
            cutoff_dis,
        )
    ).to(device)
    pose, last = (partners >= 0).nonzero(as_tuple=True)
    return torch.cat(
        (explicit, torch.stack((pose, last, partners[pose, last]), dim=1)), dim=0
    )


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
    his_inds = canonical_ordering.his_inds
    if not his_inds.his_co_aa_inds:
        return (torch.zeros_like(res_types), res_type_variants, coords, atom_is_present)
    from tmol.io.details.compiled._compiled import _resolve_his_taut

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
        return (torch.zeros_like(res_types), res_type_variants, coords, atom_is_present)
    dst = torch.tile(
        torch.arange(
            canonical_ordering.max_n_canonical_atoms,
            dtype=torch.int64,
            device=res_types.device,
        ),
        (res_types.shape[0], res_types.shape[1], 1),
    )
    his_taut = _resolve_his_taut(
        coords,
        res_types,
        res_type_variants,
        his_pose_ind,
        his_res_ind,
        atom_is_present,
        _his_atom_inds_tensor(his_inds, coords.device),
        dst,
    )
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


def _neutral_terminus_patches(canonical_ordering, chemical_db, res_types, variants):
    return neutral_terminus_patches(
        canonical_ordering, chemical_db, _to_host(res_types), _to_host(variants)
    )


def _select_protonation_variants(
    canonical_ordering,
    chemical_db,
    res_types,
    variants,
    atom_is_present,
    metal_assignments=(),
    extra_bonds=None,
):
    out = select_protonation_variants_host(
        canonical_ordering,
        chemical_db,
        res_types.detach().cpu().numpy(),
        variants.detach().cpu().numpy(),
        atom_is_present.detach().cpu().numpy(),
        metal_assignments=metal_assignments,
        extra_bonds=None if extra_bonds is None else extra_bonds.detach().cpu().numpy(),
    )
    return torch.from_numpy(out).to(device=variants.device, dtype=variants.dtype)


def _variant_atoms(canonical_ordering, chemical_db, res_types):
    return variant_atoms(canonical_ordering, chemical_db, res_types.cpu().numpy())


# ---- Metal detection & virtual placement ----


def _find_metal_geometries(
    canonical_ordering,
    chemical_db,
    res_types,
    coords,
    table=None,
    geometries=None,
    tolerance=0.55,
    excluded_donor_residues=None,
    declared_sites=None,
    find_additional=True,
    required_donors=None,
    require_all_donors=False,
    protonated_donors=None,
):
    table = _metal_table() if table is None else table
    tables = _metal_common._build_canonical_metal_tables(
        canonical_ordering, chemical_db, table
    )
    if (
        not tables.ion_for_class
        and not tables.cluster_for_class
        and not (declared_sites or required_donors or geometries)
    ):
        return torch.zeros_like(res_types, dtype=torch.int32), []
    variants, assignments = _metal_common.find_metal_geometries(
        canonical_ordering,
        chemical_db,
        res_types.cpu().numpy(),
        lambda: coords.detach().cpu().numpy(),
        table,
        geometries,
        tolerance,
        (
            None
            if excluded_donor_residues is None
            else excluded_donor_residues.cpu().numpy()
        ),
        declared_sites,
        find_additional,
        required_donors,
        require_all_donors,
        protonated_donors=(
            None if protonated_donors is None else _to_host(protonated_donors)
        ),
    )
    return torch.from_numpy(variants).to(res_types.device), assignments


def _hydrogens_facing_metals(
    canonical_ordering, chemical_db, res_types, coords, atom_is_present, assignments
):
    if not assignments:
        return coords, atom_is_present
    swaps = _metal_common.hydrogens_facing_metals_swaps(
        canonical_ordering,
        chemical_db,
        res_types.detach().cpu().numpy(),
        coords.detach().cpu().numpy(),
        assignments,
    )
    if not swaps:
        return coords, atom_is_present
    coords, atom_is_present = coords.clone(), atom_is_present.clone()
    for pose, res, a, b in swaps:
        coords[pose, res, [a, b]] = coords[pose, res, [b, a]]
        atom_is_present[pose, res, [a, b]] = atom_is_present[pose, res, [b, a]]
    return coords, atom_is_present


def _donor_patches(canonical_ordering, chemical_db, res_types, assignments):
    if not assignments:
        return ()
    return _metal_common._donor_patches(
        canonical_ordering, chemical_db, res_types.cpu().numpy(), assignments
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


def _place_cluster_virtuals(bt, coords, missing, rotations):
    for atom, metal, offset, wide in _metal_common.cluster_virtual_placements(
        bt, missing.cpu().numpy(), rotations
    ):
        coords[atom] = _translated(coords[metal], offset, wide)
        missing[atom] = False


def _place_site_virtuals(pbt, block_types64, block_coords, missing_atoms, assignments):
    if not assignments:
        return block_coords, missing_atoms
    for pose, res, atom, metal, offset, wide in _metal_common.metal_virtual_placements(
        pbt.active_block_types,
        block_types64.cpu().numpy(),
        missing_atoms.cpu().numpy(),
        assignments,
    ):
        block_coords[pose, res, atom] = _translated(
            block_coords[pose, res, metal], offset, wide
        )
        missing_atoms[pose, res, atom] = False
    return block_coords, missing_atoms


# ---- Methyl branch canonicalization ----


def _methyl_type_tables(pbt):
    if hasattr(pbt, "_methyl_type_tables"):
        return pbt._methyl_type_tables
    arrays = methyl_type_tables_np(pbt.active_block_types, pbt.chem_db, pbt.max_n_atoms)
    result = tuple(torch.as_tensor(a, device=pbt.device) for a in arrays)
    pbt._methyl_type_tables = result
    return result


def _normalize_methyl_block_coords(pbt, block_types, coords, missing, allowed=None):
    from tmol.io._methyl_branches import (
        _ORIENTATION_ROUNDOFF_BOUND,
        _normalized_methyl_volume,
    )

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
    defining = coords[pi[:, None], bi[:, None], rows[pi, bi]]
    volume = _normalized_methyl_volume(defining.detach().to(torch.float64))
    if bool((volume.abs() <= _ORIENTATION_ROUNDOFF_BOUND).any()):
        raise ValueError(
            "Cannot canonically name a planar or numerically unresolved methyl-branch center"
        )
    swap = volume * desired[types[pi, bi]] < 0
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
        canonical_ordering, pbt.active_block_types, pbt.max_n_atoms
    )
    pbt.canonical_ordering_annotation = CanonicalOrderingAnnotation(
        **{
            f.name: (
                torch.as_tensor(v, device=pbt.device)
                if isinstance(v, numpy.ndarray)
                else v
            )
            for f in attr.fields(type(host))
            for v in (getattr(host, f.name),)
        }
    )
    pbt._canonical_ordering_source = canonical_ordering


def _annotate_packed_block_types_w_conjugations(pbt: PackedBlockTypes):
    if hasattr(pbt, "_conjugation_metadata"):
        return
    _annotate_packed_block_types_w_dslf_conn_inds(pbt)
    pbt._conjugation_metadata = _canonical.prepare_conjugations(pbt.active_block_types)
    for name, value in vars(pbt._conjugation_metadata).items():
        setattr(pbt, name, value)


def _apply_connection_plan(pbt, block_type_ind64, plan):
    block_type_ind64.copy_(
        torch.tensor(plan.block_type_rows, dtype=torch.int64, device=pbt.device)
    )
    for message in plan.warnings:
        logger.warning(message)
    return plan.connections


@_validate_args
def _apply_conjugated_variants(
    canonical_ordering, pbt, block_type_ind64, covalent_bonds64
):
    if covalent_bonds64 is None or covalent_bonds64.shape[0] == 0:
        return []
    _annotate_packed_block_types_w_conjugations(pbt)
    return _apply_connection_plan(
        pbt,
        block_type_ind64,
        _connections.prepare_covalent_connections(
            canonical_ordering,
            pbt.active_block_types,
            pbt._conjugation_metadata,
            block_type_ind64.cpu().tolist(),
            covalent_bonds64.cpu().tolist(),
        ),
    )


def _apply_metal_connections(
    canonical_ordering, pbt, block_type_ind64, metal_connections
):
    if not metal_connections:
        return []
    _annotate_packed_block_types_w_conjugations(pbt)
    return _apply_connection_plan(
        pbt,
        block_type_ind64,
        _connections.prepare_metal_connections(
            canonical_ordering,
            pbt.active_block_types,
            pbt._conjugation_metadata,
            block_type_ind64.cpu().tolist(),
            metal_connections,
        ),
    )


@_validate_args
def _determine_chain_ending_status(
    pbt: PackedBlockTypes,
    chain_id: Tensor[torch.int32][:, :],
    res_types64: Tensor[torch.int64][:, :],
    res_not_connected: Optional[Tensor[torch.bool][:, :, 2]],
    is_real_res: Tensor[torch.bool][:, :],
    cyclic_closures64: Optional[Tensor[torch.int64][:, 3]] = None,
    explicit_polymer_connections: Optional[Tensor[torch.bool][:, :, 2]] = None,
):
    ann = pbt.canonical_ordering_annotation
    cycles = (
        numpy.empty((0, 3), dtype=numpy.int64)
        if cyclic_closures64 is None
        else cyclic_closures64.cpu().numpy()
    )
    disconnected = (
        numpy.zeros((*chain_id.shape, 2), dtype=bool)
        if res_not_connected is None
        else res_not_connected.cpu().numpy()
    )
    explicit = (
        numpy.zeros_like(disconnected)
        if explicit_polymer_connections is None
        else explicit_polymer_connections.cpu().numpy()
    )
    out = _sel.canonical_chain_endings(
        chain_id.cpu().numpy(),
        res_types64.cpu().numpy(),
        disconnected,
        is_real_res.cpu().numpy(),
        ann.co_equiv_class_is_polymeric.cpu().numpy(),
        ann.co_polymer_connection_atoms.cpu().numpy(),
        cycles,
        explicit,
    )
    return tuple(torch.from_numpy(x).to(pbt.device) for x in out)


def _termini_the_atoms_state(pbt, present, restypes, variants, termini, broken, real):
    ann = pbt.canonical_ordering_annotation
    out = _sel.canonical_atom_termini(
        present.cpu().numpy(),
        restypes.cpu().numpy(),
        variants.cpu().numpy(),
        termini.cpu().numpy(),
        broken.cpu().numpy(),
        real.cpu().numpy(),
        ann.var_combo_candidate_bt_index.cpu().numpy(),
        ann.var_combo_is_real_candidate.cpu().numpy(),
        ann.bt_canonical_atom_is_absent.cpu().numpy(),
    )
    return torch.from_numpy(out).to(present.device)


@_validate_args
def _select_best_block_type_candidate(  # noqa: C901
    canonical_ordering: CanonicalOrdering,
    pbt: PackedBlockTypes,
    atom_is_present: Tensor[torch.bool][:, :, :],
    is_real_res: Tensor[torch.bool][:, :],
    nz_is_real_res: Tensor[torch.int64][:, :],
    res_types64: Tensor[torch.int64][:, :],
    termini_variants: Tensor[torch.int64][:, :],
    res_type_variants64: Tensor[torch.int64][:, :],
):
    device = pbt.device
    ann = pbt.canonical_ordering_annotation
    sel_np, score_np, _ = _sel.select_canonical_candidates(
        atom_is_present.cpu().numpy(),
        is_real_res.cpu().numpy(),
        res_types64.cpu().numpy(),
        termini_variants.cpu().numpy(),
        res_type_variants64.cpu().numpy(),
        ann.var_combo_candidate_bt_index.cpu().numpy(),
        ann.var_combo_is_real_candidate.cpu().numpy(),
        ann.bt_canonical_atom_is_absent.cpu().numpy(),
        ann.bt_non_term_patch_added_canonical_atom_is_present.cpu().numpy(),
        ann.bt_is_non_default_terminus.cpu().numpy(),
    )
    selected = torch.from_numpy(sel_np).to(device)
    best_score = torch.from_numpy(score_np).to(device)
    warn_th, fail_th = _canonical.candidate_score_thresholds(
        canonical_ordering.max_n_canonical_atoms
    )
    if not torch.any(best_score >= warn_th):
        return selected

    bad_rows = torch.nonzero(is_real_res & (best_score >= warn_th))
    rt_np, term_np, var_np = (
        res_types64.cpu().numpy(),
        termini_variants.cpu().numpy(),
        res_type_variants64.cpu().numpy(),
    )
    pres_np = atom_is_present.cpu().numpy()
    cand_bt_np = ann.var_combo_candidate_bt_index.cpu().numpy()
    cand_ok_np = ann.var_combo_is_real_candidate.cpu().numpy()
    bt_abs_np = ann.bt_canonical_atom_is_absent.cpu().numpy()
    bt_patch_np = ann.bt_non_term_patch_added_canonical_atom_is_present.cpu().numpy()
    err_msg = []
    for i, j in bad_rows.tolist():
        rt, tv, vv = int(rt_np[i, j]), int(term_np[i, j]), int(var_np[i, j])
        eq = canonical_ordering.restype_io_equiv_classes[rt]
        cands, ok = cand_bt_np[rt, tv, vv], cand_ok_np[rt, tv, vv]
        if not ok.any():
            err_msg.append(
                f"No block type candidates for pose={i} residue={j} {eq}: "
                f"termini={('down', 'neither', 'up', 'both')[tv]}, variant={vv}. "
                "Check prepared polymer connections and input chain topology.\n"
            )
            continue
        for k in numpy.flatnonzero(ok).tolist():
            which_bt = int(cands[k])
            cand_bt = pbt.active_block_types[which_bt]
            err_msg.append(
                f"Failed to resolve block type for {i} {j} {eq}\n"
                f" {i} {j} {k} {which_bt} {cand_bt.name} restype {rt} equiv class {eq}\n"
            )
            atom_names = canonical_ordering.restypes_ordered_atom_names[
                cand_bt.io_equiv_class
            ]
            for mask, msg in (
                (
                    pres_np[i, j] & bt_abs_np[which_bt],
                    "provided but absent from candidate",
                ),
                (
                    (~pres_np[i, j]) & bt_patch_np[which_bt],
                    "missing but present in candidate",
                ),
            ):
                for a in numpy.flatnonzero(mask).tolist():
                    err_msg.append(f" atom {atom_names[a]} {msg} {cand_bt.name}\n")
    full_msg = (
        "failed to resolve a block type from the candidates available\n "
        + " ".join(err_msg)
    )
    if torch.any(best_score >= fail_th):
        raise RuntimeError(full_msg + "Best candidate exceeds failure threshold")
    logger.warning(full_msg)
    return selected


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
    pbt = packed_block_types
    _annotate_packed_block_types_w_canonical_res_order(canonical_ordering, pbt)
    _annotate_packed_block_types_w_dslf_conn_inds(pbt)

    device = pbt.device
    n_poses, max_n_res = chain_id.shape
    res_types64 = res_types.to(torch.int64)
    res_type_variants64 = res_type_variants.to(torch.int64)
    is_real_res = res_types64 != -1
    nz_is_real_res = torch.nonzero(is_real_res)

    if res_not_connected is None:
        res_not_connected = torch.zeros(
            (n_poses, max_n_res, 2), dtype=torch.bool, device=device
        )
    explicit_polymer_connections = torch.zeros(
        (n_poses, max_n_res, 2), dtype=torch.bool, device=device
    )
    if covalent_bonds64 is not None and covalent_bonds64.numel():
        poses = covalent_bonds64[:, 0].repeat_interleave(2)
        residues = covalent_bonds64[:, (1, 3)].reshape(-1)
        atoms = covalent_bonds64[:, (2, 4)].reshape(-1)
        ports = pbt.canonical_ordering_annotation.co_polymer_connection_atoms[
            res_types64[poses, residues]
        ]
        endpoints, sides = torch.nonzero(atoms[:, None] == ports, as_tuple=True)
        explicit_polymer_connections[poses[endpoints], residues[endpoints], sides] = (
            True
        )

    termini_variants, is_first, is_last, is_polymeric = _determine_chain_ending_status(
        pbt,
        chain_id,
        res_types64,
        res_not_connected,
        is_real_res,
        cyclic_closures64,
        explicit_polymer_connections,
    )
    termini_variants = _termini_the_atoms_state(
        pbt,
        atom_is_present,
        res_types64,
        res_type_variants64,
        termini_variants,
        res_not_connected & is_polymeric[..., None],
        is_real_res,
    )
    res_type_variants64 = torch.from_numpy(
        _sel.canonical_variants(
            res_types64.cpu().numpy(),
            res_type_variants64.cpu().numpy(),
            termini_variants.cpu().numpy(),
            pbt.canonical_ordering_annotation.var_combo_is_real_candidate.cpu().numpy(),
            NEUTRAL_TERMINUS_VAR_BASE,
        )
    ).to(device)
    block_type_ind64 = _select_best_block_type_candidate(
        canonical_ordering,
        pbt,
        atom_is_present,
        is_real_res,
        nz_is_real_res,
        res_types64,
        termini_variants,
        res_type_variants64,
    )
    conjugation_conns = _apply_conjugated_variants(
        canonical_ordering, pbt, block_type_ind64, covalent_bonds64
    ) + _apply_metal_connections(
        canonical_ordering, pbt, block_type_ind64, metal_connections
    )
    inter_residue_connections64 = _wire_canonical_connections(
        pbt,
        block_type_ind64,
        is_polymeric,
        is_first,
        is_last,
        res_not_connected,
        found_disulfides64,
        cyclic_closures64,
        conjugation_conns,
    )
    inter_block_bondsep = PoseStackBuilder._inter_block_bondsep_from_connections(
        pbt, block_type_ind64, is_real_res, inter_residue_connections64
    )
    return (block_type_ind64, inter_residue_connections64, inter_block_bondsep)


def _annotate_pbt_w_hydrogen_parents(pbt: PackedBlockTypes):
    if hasattr(pbt, "hydrogen_parent"):
        return
    parent, length = _missing.prepare_hydrogen_parents(
        pbt.active_block_types, pbt.atom_is_hydrogen.cpu().numpy(), pbt.max_n_atoms
    )
    pbt.hydrogen_parent = torch.tensor(parent, device=pbt.device)
    pbt.hydrogen_parent_distance = torch.tensor(length, device=pbt.device)


def _hydrogens_on_their_parents(pbt, block_types64, block_coords, missing_atoms):
    from tmol.io.details.compiled._compiled import _ops

    _annotate_pbt_w_hydrogen_parents(pbt)
    inputs = [
        block_types64,
        block_coords,
        missing_atoms,
        pbt.hydrogen_parent,
        pbt.hydrogen_parent_distance.to(block_coords.dtype),
    ]
    if block_coords.device.type == "mps":
        inputs = [x.cpu() for x in inputs]
    return _ops.hydrogen_input(inputs, _BONDED_H_TOLERANCE).to(block_coords.device)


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
):
    pbt = packed_block_types
    assert hasattr(pbt, "canonical_ordering_annotation")
    can_ann = pbt.canonical_ordering_annotation
    device = pbt.device
    n_poses, max_n_blocks = block_types64.shape
    real_block_types = block_types64 != -1
    real_atoms = torch.zeros(
        (n_poses, max_n_blocks, pbt.max_n_atoms), dtype=torch.bool, device=device
    )
    real_atoms[real_block_types] = pbt.atom_is_real[block_types64[real_block_types]]
    canonical_atom_inds = torch.full(
        (n_poses, max_n_blocks, pbt.max_n_atoms), -1, dtype=torch.int64, device=device
    )
    canonical_atom_inds[real_block_types] = can_ann.bt_canonical_atom_ind_map[
        block_types64[real_block_types]
    ]
    nz_p, nz_b, _ = torch.nonzero(real_atoms, as_tuple=True)
    block_coords = torch.zeros(
        (n_poses, max_n_blocks, pbt.max_n_atoms, 3), dtype=torch.float32, device=device
    )
    missing_atoms = torch.zeros(
        (n_poses, max_n_blocks, pbt.max_n_atoms), dtype=torch.bool, device=device
    )
    real_can_inds = canonical_atom_inds[real_atoms]
    block_coords[real_atoms] = coords[nz_p, nz_b, real_can_inds]
    missing_atoms[real_atoms] = torch.logical_not(
        atom_is_present[nz_p, nz_b, real_can_inds]
    )

    _validate_ligand_hydrogens(ligand_hydrogens)
    regenerate = torch.tensor(
        [bool(bt.hydrogens_regenerated) for bt in pbt.active_block_types],
        dtype=torch.bool,
        device=device,
    )
    indices = block_types64.clamp_min(0)
    rebuild = (
        regenerate[indices].unsqueeze(-1)
        & pbt.atom_is_hydrogen[indices].bool()
        & real_atoms
    )
    if ligand_hydrogens == "input":
        rebuild &= ~_hydrogens_on_their_parents(
            pbt, indices, block_coords.detach(), missing_atoms
        )
    missing_atoms |= rebuild

    canonical_atom_occupancy = canonical_atom_b_factor = None
    if atom_occupancy is not None or atom_b_factor is not None:
        real_n = real_atoms.cpu().numpy()
        src = (nz_p.cpu().numpy(), nz_b.cpu().numpy(), real_can_inds.cpu().numpy())

        def block_layout(values):
            if values is None:
                return None
            laid = numpy.zeros(real_n.shape, dtype=numpy.float32)
            laid[real_n] = values[src]
            return laid

        canonical_atom_occupancy = block_layout(atom_occupancy)
        canonical_atom_b_factor = block_layout(atom_b_factor)

    return (
        block_coords,
        missing_atoms,
        real_atoms,
        real_can_inds,
        canonical_atom_occupancy,
        canonical_atom_b_factor,
    )
