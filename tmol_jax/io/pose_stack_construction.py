"""JAX canonical pose-stack construction and differentiable hydrogen optimization."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.cache import AnnotationKey
from tmol_core.io.canonical import prepare_canonical_selection
from tmol_core.io.canonical_records import left_justify_canonical_host
from tmol_core.io.methyl_branches import (
    _ORIENTATION_ROUNDOFF_BOUND,
    methyl_type_tables_np,
    normalized_methyl_volume_np,
)
from tmol_core.io.missing_atoms import (
    prepare_leaf_atom_flags,
    validate_ligand_hydrogens,
)
from tmol_core.io.optimize_hydrogens import (
    PROTON_CHI_MIN_OPTIONS,
    plan_optimized_leaf_dihedrals,
    proton_chi_torsion_mask,
    run_optimize_hydrogens,
)
from tmol_core.pack.input_completion import (
    packer_atom_mask,
    prepare_input_completion_task,
)
from tmol_jax.io._completion import (
    _rows,
    apply_input_policy,
    canonical_construction_result,
    canonical_metadata_for_pose,
    complete_missing_atoms,
    leaf_execution_metadata,
    leaf_icoor_and_downstream,
    prepare_metal_completion,
    select_and_connect,
)
from tmol_jax.io._native import generate_leaf_atoms


def _normalise_res_names(
    cf: Dict[str, Any], n_poses: int, max_n_res: int
) -> List[List[str]]:
    if "res_name" in cf or "res_names" in cf:
        raw = cf.get("res_name", cf.get("res_names"))
        seq = raw.tolist() if isinstance(raw, np.ndarray) else raw
        res_names = [[str(x) if x is not None else "" for x in row] for row in seq]
        for row in res_names:
            row.extend("" for _ in range(max_n_res - len(row)))
        return res_names
    if "res_types" in cf:
        types = np.asarray(cf["res_types"])
        co = cf.get("canonical_ordering")
        if co is None or not hasattr(co, "restype_io_equiv_classes"):
            raise ValueError(
                "pose_stack_from_canonical_form: got res_types but no "
                "canonical_ordering to resolve them. Either pass "
                "'res_name' directly or include 'canonical_ordering'."
            )
        classes = list(co.restype_io_equiv_classes)
        return [
            [
                classes[idx] if 0 <= (idx := int(types[p, r])) < len(classes) else ""
                for r in range(max_n_res)
            ]
            for p in range(n_poses)
        ]
    raise ValueError(
        "pose_stack_from_canonical_form: canonical_form_dict must include "
        "'res_name' (list[list[str]]) or 'res_types' (+ 'canonical_ordering')."
    )


def _canonical_metadata(pbt, co):
    key = AnnotationKey.from_sources(
        co, pbt.chem_db, *pbt.active_block_types, settings=(pbt.max_n_atoms,)
    )
    cached = getattr(pbt, "_canonical_input_metadata", None)
    if cached is not None and cached[0].matches(key):
        return cached[1:]
    prepared = prepare_canonical_selection(co, pbt.active_block_types, pbt.max_n_atoms)
    leaves = prepare_leaf_atom_flags(
        pbt.active_block_types, np.asarray(pbt.atom_is_hydrogen), pbt.max_n_atoms
    ).is_leaf_atom
    object.__setattr__(pbt, "_canonical_input_metadata", (key, prepared, leaves))
    return prepared, leaves


def _canonical_rows(value, shape, default, name):
    array = np.asarray(default if value is None else value, dtype=object)
    if array.ndim == 1:
        array = array[None, :]
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {array.shape}")
    return array


def _require_rebuildable(residue, available, leaf):
    missing = ~available & ~leaf[: residue.n_atoms]
    if missing.any():
        atoms = ", ".join(residue.atoms[i].name for i in np.flatnonzero(missing))
        raise ValueError(f"missing non-leaf atoms on {residue.name}: {atoms}")


def _map_residue_atoms(residue, source, present, mapping, leaf, allow_nonleaf=False):
    mapping = mapping[: residue.n_atoms]
    valid = (mapping >= 0) & (mapping < source.shape[0])
    safe = np.where(valid, mapping, 0)
    available = valid & present[safe]
    coords = np.where(available[:, None], source[safe], 0)
    if not allow_nonleaf:
        _require_rebuildable(residue, available, leaf)
    return coords, available


def _canonical_coordinates(cf, co):
    coords = np.asarray(cf["coords"])
    if coords.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("canonical coordinates require float32 or float64")
    if coords.dtype == np.dtype("float64") and not jax.config.x64_enabled:
        raise ValueError("float64 coordinates require jax_enable_x64=True")
    if coords.ndim != 4 or coords.shape[-1] != 3 or min(coords.shape[:3]) == 0:
        raise ValueError("coords must have nonempty shape [poses, residues, atoms, 3]")
    shape = coords.shape[:2]
    present = np.asarray(
        cf.get("atom_is_present", np.isfinite(coords).all(axis=-1)), bool
    )
    if present.shape != coords.shape[:-1] or np.any(
        present & ~np.isfinite(coords).all(axis=-1)
    ):
        raise ValueError("atom_is_present must match finite canonical coordinates")
    if "res_types" in cf:
        source_types = np.asarray(cf["res_types"])
        if (
            source_types.shape != shape
            or source_types.dtype.kind not in "iu"
            or np.any(source_types < -1)
            or np.any(source_types >= co.n_restype_io_equiv_classes)
        ):
            raise ValueError("res_types must contain canonical indices or -1 padding")
    if coords.shape[2] != co.max_n_canonical_atoms:
        raise ValueError("canonical atom extent must match the supplied ordering")
    return coords, present


def _input_missing_nonleaf(result, rows, masks, pbt, leaves, packer_atoms, requested):
    if not requested:
        return None
    missing_nonleaf = np.zeros(result.block_type_ind.shape, bool)
    for p, row in enumerate(rows):
        for r, kind in enumerate(row):
            mask = masks[p][r]
            missing = ~mask & ~leaves[kind, : len(mask)]
            if missing.any() and packer_atoms is not None:
                missing &= packer_atoms(pbt.active_block_types[kind])
            missing_nonleaf[p, r] = np.any(missing)
    return missing_nonleaf


def pose_stack_from_canonical_form(
    canonical_form_dict,
    packed_block_types,
    chain_id=None,
    res_num=None,
    *,
    compact_padding=False,
    build_missing_context=False,
    ligand_hydrogens=None,
    require_all_metal_donors=None,
    return_block_has_missing_atoms=False,
    return_chain_ind=False,
    return_atom_mapping=False,
    packer_atoms=None,
):
    """Select chemical variants and build a JAX pose from canonical atom identities."""
    from .structure import default_canonical_ordering
    from tmol_core.pose.builder import PoseStackBuilder

    cf = dict(canonical_form_dict)
    cf["require_all_metal_donors"] = (
        cf.get("require_all_metal_donors", False)
        if require_all_metal_donors is None
        else require_all_metal_donors
    )
    mode = (
        cf.get("ligand_hydrogens", "input")
        if ligand_hydrogens is None
        else ligand_hydrogens
    )
    validate_ligand_hydrogens(mode)
    pbt = packed_block_types
    co = cf.get("canonical_ordering") or default_canonical_ordering()
    coords, present = _canonical_coordinates(cf, co)
    shape = coords.shape[:2]
    names = _normalise_res_names(dict(cf, canonical_ordering=co), *shape)
    if len(names) != shape[0] or any(len(row) != shape[1] for row in names):
        raise ValueError("residue names must match the canonical coordinate shape")
    classes = {name: i for i, name in enumerate(co.restype_io_equiv_classes)}
    unknown = {name for row in names for name in row if name and name not in classes}
    if unknown:
        raise NotImplementedError("unsupported residues: " + ", ".join(sorted(unknown)))
    types = np.array([[classes.get(n, -1) for n in row] for row in names], np.int32)
    if "res_types" in cf and not np.array_equal(types, np.asarray(cf["res_types"])):
        raise ValueError("canonical residue names and res_types disagree")
    real = types >= 0
    if np.any(~real.any(axis=1)):
        raise ValueError("each pose must contain at least one molecular residue")
    chains = _canonical_rows(
        cf.get("chain_id") if cf.get("chain_id") is not None else chain_id,
        shape,
        np.zeros(shape, np.int32),
        "chain_id",
    )
    labels = _canonical_rows(cf.get("chain_labels"), shape, chains, "chain_labels")
    numbers = _canonical_rows(
        cf.get("res_num") if cf.get("res_num") is not None else res_num,
        shape,
        np.broadcast_to(np.arange(shape[1]) + 1, shape),
        "res_num",
    )
    disconnected = np.asarray(
        cf.get("res_not_connected", np.zeros((*shape, 2), bool)), bool
    )
    gaps = np.asarray(cf.get("res_gap", np.zeros((*shape, 2), bool)), bool)
    if disconnected.shape != (*shape, 2) or gaps.shape != (*shape, 2):
        raise ValueError("res_not_connected and res_gap require [poses, residues, 2]")
    (
        order,
        types,
        coords,
        present,
        chains,
        labels,
        numbers,
        disconnected,
        gaps,
        real,
        chain_indices,
    ) = left_justify_canonical_host(
        cf,
        types,
        coords,
        present,
        chains,
        labels,
        numbers,
        disconnected,
        gaps,
        compact_padding=compact_padding,
        extract_rows=_rows,
    )
    selected, connections, coords, present, pbt, assignments = select_and_connect(
        co, pbt, cf, types, chain_indices, coords, present, gaps
    )
    prepared, leaves = _canonical_metadata(pbt, co)
    methyl_equiv = cf.get("methyl_branch_is_equivalent")
    if methyl_equiv is not None:
        methyl_equiv = np.take_along_axis(np.asarray(methyl_equiv, bool), order, axis=1)
    methyl_defs, methyl_desired, methyl_swaps = methyl_type_tables_np(
        pbt.active_block_types, pbt.chem_db, pbt.max_n_atoms
    )
    rows, xyz, masks, authors, residue_numbers, residue_names, chain_rows = (
        [] for _ in range(7)
    )
    methyl_perms = {}
    for p in range(shape[0]):
        indices = np.flatnonzero(real[p])
        kinds = selected[p, indices]
        mapped = []
        for b_out, (r, kind) in enumerate(zip(indices, kinds)):
            block_xyz, block_mask = _map_residue_atoms(
                pbt.active_block_types[kind],
                coords[p, r],
                present[p, r],
                prepared.bt_canonical_atom_ind_map[kind],
                leaves[kind],
                allow_nonleaf=build_missing_context or bool(assignments),
            )
            desired_sign = int(methyl_desired[kind])
            if desired_sign != 0 and (methyl_equiv is None or bool(methyl_equiv[p, r])):
                def_idx = methyl_defs[kind]
                if bool(block_mask[def_idx].all()):
                    vol = float(normalized_methyl_volume_np(block_xyz[def_idx]))
                    if abs(vol) <= _ORIENTATION_ROUNDOFF_BOUND:
                        raise ValueError(
                            "Cannot canonically name a planar or numerically unresolved methyl-branch center"
                        )
                    if vol * desired_sign < 0:
                        perm = methyl_swaps[kind, : len(block_mask)]
                        block_xyz, block_mask = block_xyz[perm], block_mask[perm]
                        methyl_perms[(p, b_out)] = perm
            mapped.append((block_xyz, block_mask))
        rows.append(kinds)
        xyz.append(np.concatenate([x for x, _ in mapped]))
        masks.append([m for _, m in mapped])
        authors.append([str(labels[p, r]) for r in indices])
        residue_numbers.append([int(numbers[p, r]) for r in indices])
        residue_names.append(
            [co.restype_io_equiv_classes[types[p, r]] for r in indices]
        )
        chain_rows.append(chain_indices[p, indices])

    table = connections[:, : max(map(len, rows)), : pbt.max_n_conn]
    result = PoseStackBuilder.from_block_types_and_coords(
        pbt,
        rows,
        xyz,
        chain_rows,
        residue_numbers,
        residue_names,
        _connection_table=table,
        _logical_chain_ids=chain_indices[:, : max(map(len, rows))],
    )
    result, masks, metal_replay = prepare_metal_completion(
        result, masks, assignments, return_plan=True
    )
    if assignments and not build_missing_context:
        for p, row in enumerate(rows):
            for r, kind in enumerate(row):
                _require_rebuildable(
                    pbt.active_block_types[kind], masks[p][r], leaves[kind]
                )
    missing_nonleaf = _input_missing_nonleaf(
        result, rows, masks, pbt, leaves, packer_atoms, return_block_has_missing_atoms
    )
    masks = apply_input_policy(result, masks, mode)
    result, context_replay = complete_missing_atoms(
        result,
        masks,
        build_context=build_missing_context,
        return_plan=True,
        packer_atoms=packer_atoms,
    )
    result = result.replace(
        pdb_info=canonical_metadata_for_pose(
            result,
            cf,
            order,
            rows,
            prepared.bt_canonical_atom_ind_map,
            authors,
            methyl_perms=methyl_perms,
        )
    )
    object.__setattr__(result, "_canonical_metal_replay", metal_replay)
    object.__setattr__(result, "_canonical_context_replay", context_replay)
    return canonical_construction_result(
        result,
        co,
        chains,
        real,
        missing_nonleaf,
        return_chain_ind=return_chain_ind,
        return_atom_mapping=return_atom_mapping,
        return_block_has_missing_atoms=return_block_has_missing_atoms,
    )


# ---- Input completion, optH, and proton-chi minimization ----


def _supported_blocks(sampler, pose):
    return sampler.defines_rotamers_for_block_types(
        pose.packed_block_types, jnp.maximum(pose.block_type_ind, 0)
    )


def complete_input(
    pose,
    missing,
    context,
    *,
    optimize_hydrogens=True,
    seed,
    flip_NHQ=True,
    optH_minimize=False,
    return_frozen=False,
):
    from tmol_jax.pack import FixedAAChiSampler, OptHSampler, PackerTask, pack_rotamers

    has_missing = bool(np.asarray(missing).any())
    if not has_missing and not optimize_hydrogens:
        return (pose, pose.block_type_ind >= 0) if return_frozen else pose
    task = prepare_input_completion_task(
        pose,
        missing,
        task=PackerTask(pose),
        dunbrack=context._dunbrack_sampler if has_missing else None,
        fixed=FixedAAChiSampler(),
        opth=OptHSampler(flip_NHQ=flip_NHQ) if optimize_hydrogens else None,
        nucleic_acid=context._na_sampler if has_missing else None,
        has_missing_atoms=has_missing,
        supported_blocks=_supported_blocks,
        any_block=lambda mask: bool(np.asarray(mask).any()),
    )
    score = (
        context._packing_score_function if has_missing else context._opth_score_function
    )
    if seed is None:
        seed = int(np.random.PCG64().random_raw())
    result = pack_rotamers(pose, score, task, seed=seed)
    if optH_minimize and optimize_hydrogens:
        result = minimize_proton_chis(result, context._opth_score_function)
    if not return_frozen:
        return result
    frozen = task.is_real_block & ~task.per_block_is_block_type_allowed.any(axis=-1)
    return result, frozen


def input_packer_atoms(context):
    from tmol_core.pack.kinematics import annotate_residue_rotamer_kinematics
    from tmol_jax.kinematics.pose import NativePosePlanner
    from tmol_jax.pack import FixedAAChiSampler

    prepare = partial(
        annotate_residue_rotamer_kinematics,
        inverse_kinematics=NativePosePlanner().inverse_kinematics,
    )
    return partial(
        packer_atom_mask,
        samplers=(context._dunbrack_sampler, FixedAAChiSampler()),
        prepare_kinematics=prepare,
    )


def minimize_proton_chis(pose_stack, sfxn):
    from tmol_jax.kinematics import FoldForest, MoveMap
    from tmol_jax.optimization import run_kin_min

    pbt = pose_stack.packed_block_types
    max_n_torsions = max((len(bt.torsions) for bt in pbt.active_block_types), default=0)
    if not max_n_torsions:
        return pose_stack
    types = np.asarray(pose_stack.block_type_ind)
    selected = (types >= 0)[..., None] & proton_chi_torsion_mask(
        pbt.active_block_types, max_n_torsions
    )[np.maximum(types, 0)]
    if not np.any(selected):
        return pose_stack
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.set_move_named_torsion_for_blocks(*np.nonzero(selected))
    return run_kin_min(
        pose_stack,
        sfxn,
        FoldForest.reasonable_fold_forest(pose_stack),
        mm,
        optimizer_kwargs=PROTON_CHI_MIN_OPTIONS,
    )


def measure_opth_dihedrals(pose_stack, packed, *, flip_NHQ=False):
    pbt = packed.packed_block_types
    info, downstream = leaf_icoor_and_downstream(pbt)
    return plan_optimized_leaf_dihedrals(
        pbt.active_block_types,
        np.asarray(pbt.n_atoms),
        np.asarray(pbt.atom_is_hydrogen),
        pbt.max_n_atoms,
        info.anc_uaids,
        downstream,
        np.asarray(pose_stack.block_type_ind),
        np.asarray(pose_stack.block_coord_offset),
        np.asarray(pose_stack.coords),
        np.asarray(packed.block_type_ind),
        np.asarray(packed.block_coord_offset),
        np.asarray(packed.inter_residue_connections),
        np.asarray(packed.coords),
        flip_NHQ=flip_NHQ,
    )


def optimize_hydrogens(
    pose_stack, sfxn, *, seed=None, minimize=False, flip_NHQ=False, context=None
):
    if context is None:
        context = SimpleNamespace(
            _opth_score_function=sfxn,
            _packing_score_function=sfxn,
            _dunbrack_sampler=None,
            _na_sampler=None,
        )
    zeros = np.zeros(pose_stack.block_type_ind.shape, dtype=bool)
    device, dihedrals_dev = pose_stack.device, [None]

    def scatter_retyped(orig, packed, plan):
        src = plan["has_source"]
        return (
            jnp.full_like(packed.coords, jnp.nan)
            .at[plan["pose"][src], plan["ind"][src]]
            .set(orig.coords[plan["pose"][src], plan["source"][src]])
        )

    def rebuild_wave(packed, coords, targets, missing_atoms, dihedrals):
        if dihedrals_dev[0] is None:
            dihedrals_dev[0] = jax.device_put(dihedrals, device)
        meta = jax.device_put(
            leaf_execution_metadata(packed, targets, missing_atoms), device
        )
        return generate_leaf_atoms(coords, meta, dihedrals=dihedrals_dev[0])

    return run_optimize_hydrogens(
        pose_stack,
        pack=lambda pose: complete_input(
            pose,
            zeros,
            context,
            optimize_hydrogens=True,
            seed=seed,
            flip_NHQ=flip_NHQ,
            optH_minimize=minimize,
        ),
        measure_plan=lambda orig, packed: measure_opth_dihedrals(
            orig, packed, flip_NHQ=flip_NHQ
        ),
        scatter_retyped=scatter_retyped,
        rebuild_wave=rebuild_wave,
        to_numpy=np.asarray,
        replace_pose=lambda base, orig, coords: base.replace(
            coords=coords, pdb_info=orig.pdb_info, constraint_set=orig.constraint_set
        ),
        to_device_int64=lambda arr: jax.device_put(arr, device),
        flip_NHQ=flip_NHQ,
    )


__all__ = [
    "complete_input",
    "input_packer_atoms",
    "measure_opth_dihedrals",
    "minimize_proton_chis",
    "optimize_hydrogens",
    "pose_stack_from_canonical_form",
]
