"""Torch-free exporter producing the shared cross-backend EnergyTensorPlan schema."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from tmol_core.io.tensor_plan import (
    conformer_record,
    packing_topology,
    pose_score_inputs,
    rotamer_score_inputs,
)
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.scoring.atom_types import atom_type_parameters
from tmol_core.scoring.channels import TERM_CHANNELS, TERM_CLASSES
from tmol_core.scoring.dunbrack_topology import (
    pack_dunbrack_blocks,
    prepare_dunbrack_block,
)
from tmol_core.scoring.lk_ball import (
    native_lk_ball_global_parameters,
    native_water_gen_global_parameters,
)
from tmol_core.scoring.na_torsion_params import (
    NA_NATIVE_PARAMETER_FIELDS,
    prepare_na_torsion_parameters,
)
from tmol_core.scoring.na_torsion_topology import prepare_na_torsion_topology
from tmol_core.scoring.ref import reference_energies
from tmol_core.scoring.tiling import tile_subset_indices
from tmol_core.runtime import backend_for_pose
from tmol_core.scoring.tensor_leaf import prepare_tensor_leaf_plan_numpy
from tmol_core.scoring.tensor_store import ScoreRecord, TAKES_MOVABLE
from tmol_jax._dlpack import dlpack_call_ffi
from tmol_jax.score._native import atom_downstream_of_conn, hbond_neighbor_reach
from tmol_jax.score.terms import (
    _electrostatic_parameters,
    _ljlk_parameters,
    _ljlk_distances,
    na_block_parameters,
    prepare_dunbrack_parameters,
    prepare_hbond,
    prepare_lk_ball,
)


def _as_host_i32(x):
    return np.ascontiguousarray(x, dtype=np.int32)


def _ljlk_tiles_numpy(pbt: Any) -> tuple[np.ndarray, np.ndarray]:
    tile_size = 32
    max_tiles = (pbt.max_n_atoms - 1) // tile_size + 1
    heavy = np.full((pbt.n_types, max_tiles * tile_size), -1, dtype=np.int32)
    n_heavy = np.zeros((pbt.n_types, max_tiles), dtype=np.int32)
    names, flags = atom_type_parameters(pbt.chem_db.atom_types)
    is_h_by_name = dict(zip(names, np.asarray(flags["is_hydrogen"], dtype=bool)))
    for i, bt in enumerate(pbt.active_block_types):
        is_h = np.asarray([is_h_by_name[a.atom_type] for a in bt.atoms], dtype=bool)
        heavy_inds = np.nonzero(~is_h)[0]
        h, c = tile_subset_indices(heavy_inds, tile_size, False, None)
        heavy[i, : c.shape[0] * tile_size] = h
        n_heavy[i, : c.shape[0]] = c
    return n_heavy, heavy


def _export_term_numpy(  # noqa: C901
    term: Any,
    pose_stack: Any,
    sfxn: Any,
    *,
    rotamers: RotamerSet | None,
    record: ScoreRecord,
    common,
    topology,
) -> dict[str, Any]:
    key = getattr(term, "_term_key", None)
    if key not in TERM_CLASSES:
        raise ValueError(f"Unsupported custom scoring term: {type(term).__name__}")
    cname = TERM_CLASSES[key].removesuffix("EnergyTerm")
    db = sfxn.param_db
    pbt = pose_stack.packed_block_types
    dev = pose_stack.coords.device
    is_rot = rotamers is not None
    n_st = len(TERM_CHANNELS[key])
    bti, conns, n_atoms_bt, n_conn_bt, conn_atom_bt = topology
    if cname in ("LJLK", "Elec", "HBond", "LKBall"):
        near_blocks = _as_host_i32(pose_stack.near_blocks)
        bondsep = np.ascontiguousarray(pose_stack.bondsep, np.int8)
    zero = {"name": cname, "zero": True, "shape": (n_st, pose_stack.n_poses)}

    cutoff: float | None = None
    no_grad = False
    acc_shared = False
    disp_key: str | None = None
    pack_iter = False
    args: tuple[Any, ...]

    if cname == "LJLK":
        soft_rep = bool(sfxn._options.get("soft_rep", False))
        type_p, glob_p = _ljlk_parameters(pose_stack, db, soft_repulsive=soft_rep)
        n_hvy, hvy = _ljlk_tiles_numpy(pbt)
        dists, all_lig = _ljlk_distances(pose_stack, db)
        max_dis = float(db.scoring.ljlk.global_parameters.max_dis)
        cutoff, acc_shared, disp_key = max_dis, True, "nonbonded"
        args = (
            near_blocks,
            bondsep,
            n_atoms_bt,
            n_hvy,
            hvy,
            _as_host_i32(pbt.atom_types),
            n_conn_bt,
            conn_atom_bt,
            _as_host_i32(dists),
            _as_host_i32(all_lig),
            np.ascontiguousarray(type_p, np.float32),
            np.ascontiguousarray(glob_p, np.float32),
            max_dis,
        )
    elif cname == "Elec":
        elec = _electrostatic_parameters(pose_stack, db)
        max_dis = float(elec.global_parameters[0, 4])
        cutoff, no_grad, acc_shared, disp_key = max_dis, True, True, "nonbonded"
        args = (
            near_blocks,
            bondsep,
            n_atoms_bt,
            np.ascontiguousarray(elec.charges, np.float32),
            n_conn_bt,
            conn_atom_bt,
            _as_host_i32(elec.inter),
            _as_host_i32(elec.intra),
            _as_host_i32(elec.all_ligand_typed),
            np.ascontiguousarray(elec.global_parameters, np.float32),
            max_dis,
        )
    elif cname == "HBond":
        # The native layout packs the float64 polynomial as bytes even when
        # JAX x64 is disabled. Restore its original shape for the shared record.
        hb = prepare_hbond(pose_stack, db, rotamers=rotamers)
        poly = np.ascontiguousarray(hb[24]).view(np.float64)
        cutoff = float(hbond_neighbor_reach())
        no_grad = dev.platform == "gpu"
        acc_shared, pack_iter = True, True
        args = (
            conns,
            near_blocks,
            bondsep,
            *(_as_host_i32(hb[i]) for i in (*range(8, 14), *range(15, 23), 14)),
            np.ascontiguousarray(hb[23], np.float32),
            poly,
            np.ascontiguousarray(hb[25], np.float32),
            False,
            _as_host_i32(hb[26]),
        )
    elif cname == "LKBall":
        lk_params, lk_reach, _ = prepare_lk_ball(pose_stack, db)
        gp = db.scoring.ljlk.global_parameters
        cutoff, acc_shared, disp_key = float(lk_reach), True, "nonbonded"
        args = (
            conns,
            *(_as_host_i32(lk_params[i]) for i in (*range(6, 12), *range(13, 21), 12)),
            np.ascontiguousarray(native_water_gen_global_parameters(gp), np.float32),
            np.ascontiguousarray(gp.lkb_water_tors_sp2, np.float32),
            np.ascontiguousarray(gp.lkb_water_tors_sp3, np.float32),
            np.ascontiguousarray(gp.lkb_water_tors_ring, np.float32),
            near_blocks,
            bondsep,
            _as_host_i32(lk_params[28]),
            _as_host_i32(lk_params[29]),
            _as_host_i32(lk_params[30]),
            np.ascontiguousarray(lk_params[31], np.float32),
            _as_host_i32(lk_params[27]),
            np.ascontiguousarray(native_lk_ball_global_parameters(gp), np.float32),
            float(lk_reach),
            False,
            False,
        )
    elif cname in {
        "CartBonded",
        "GenBonded",
        "BackboneTorsion",
        "Disulfide",
        "MetalCoordination",
    }:
        pack_iter = cname in {"CartBonded", "GenBonded", "BackboneTorsion"}
        no_grad = cname == "GenBonded" or (
            cname == "Disulfide" and dev.platform == "gpu"
        )
        # The native states start with four pose arguments. Replace them with
        # the common record layout, keeping the backend's own term parameters.
        if cname in {"GenBonded", "Disulfide", "MetalCoordination"}:
            state = term.setup_for_pose_stack(pose_stack, include_empty=is_rot)
            if not state:
                return zero
        else:
            state = term.setup_for_pose_stack(pose_stack)
        head = (bti, conns) if cname in {"BackboneTorsion", "Disulfide"} else (conns,)
        params = state.parameters if pack_iter else state
        args = (*head, *map(np.ascontiguousarray, params[4:]))
    elif cname == "Dunbrack":
        tables = prepare_dunbrack_parameters(
            db, table_indices=None, include_sampling=False
        )
        lookup = (
            tables.all_table_indices,
            tables.rotameric_table_indices,
            tables.semirotameric_table_indices,
        )
        blocks = pack_dunbrack_blocks(
            [
                prepare_dunbrack_block(bt, lookup, tables.scoring_db_aux)
                for bt in pbt.active_block_types
            ]
        )
        if not is_rot and not np.any(blocks["rotamer_table_set"][bti[bti >= 0]] >= 0):
            return zero
        no_grad = True
        args = (
            conns,
            _as_host_i32(atom_downstream_of_conn(pbt)),
            *map(np.ascontiguousarray, tables.scoring_db.values()),
            *(_as_host_i32(v) for v in blocks.values()),
        )
    elif cname == "NaTorsion":
        packed = na_block_parameters(pbt)
        has_na = bool(np.any(packed["base"][bti[bti >= 0]] >= 0))
        if not is_rot and not has_na:
            return zero
        downstream = _as_host_i32(atom_downstream_of_conn(pbt))
        bco = _as_host_i32(pose_stack.block_coord_offset)
        blocks = tuple(
            np.ascontiguousarray(packed[k]) for k in ("base", "uaids", "ring", "down")
        )
        topo_na = prepare_na_torsion_topology(
            _as_host_i32(pose_stack.block_type_ind_for_rot),
            *blocks,
            downstream,
            bco,
            conns,
            int(pose_stack.coords.shape[1]),
        )
        na_p = prepare_na_torsion_parameters(db.scoring.na_torsion)
        args = (
            has_na,
            *map(np.ascontiguousarray, topo_na),
            *blocks,
            downstream,
            bco,
            conns,
            *(np.ascontiguousarray(na_p[k]) for k in NA_NATIVE_PARAMETER_FIELDS[:-3]),
            float(na_p["pucker_temperature"]),
            float(na_p["bin_blend_sdev"]),
            *(np.ascontiguousarray(na_p[k]) for k in NA_NATIVE_PARAMETER_FIELDS[-3:]),
        )
        if rotamers is not None:
            from tmol_jax.pack.scoring import _na_topology, _rot_head

            with jax.default_device(dev):
                base, prev, is_na, tors, atom_ok, tors_ok, ring, ring_ok = _na_topology(
                    (
                        rotamers.block_type_ind_for_rot,
                        rotamers.pose_for_rot,
                        rotamers.block_ind_for_rot,
                        *_rot_head(rotamers),
                        pose_stack.inter_residue_connections,
                        *jax.device_put((downstream, *blocks), dev),
                    )
                )

            def i64(arr):
                return np.ascontiguousarray(arr).view(np.int64).squeeze(-1)

            args += (
                i64(base),
                np.asarray(is_na),
                i64(tors),
                np.asarray(atom_ok),
                np.asarray(tors_ok),
                i64(ring),
                np.asarray(ring_ok),
                i64(prev),
            )
    elif cname == "Ref":
        term.set_options(sfxn._options)
        ref_w = term.block_type_values(pbt)
        block_ref, pose_ref = reference_energies(bti, ref_w)
        args = (
            np.ascontiguousarray(block_ref, np.float32),
            np.ascontiguousarray(pose_ref, np.float32)[None, :],
            ref_w,
        )
    else:
        raise ValueError(f"Unsupported score term: {cname}")

    n_parameters = len(args)
    if not is_rot and cname in TAKES_MOVABLE:
        args = (*args, np.empty((0, 0), dtype=np.int32))
    entry = record.term(cname, n_st, common, args, cutoff, n_parameters=n_parameters)
    if is_rot:
        entry.update(
            accepts_shared_dispatch=acc_shared,
            dispatch_key=disp_key,
            packing_iterator=pack_iter,
        )
    else:
        entry["n_atoms"] = record.encode(n_atoms_bt, record.share_blocks)
        entry["score_only_in_no_grad"] = no_grad
    return entry


def _export_sfxn_numpy(
    sfxn: Any,
    pose_stack: Any,
    parameters: Any,
    *,
    rotamers: RotamerSet | None = None,
    share_block_types: bool = False,
) -> dict[str, Any]:
    record = ScoreRecord(
        parameters, rotamers=rotamers is not None, share_blocks=share_block_types
    )
    layout = (
        pose_score_inputs(pose_stack)
        if rotamers is None
        else rotamer_score_inputs(rotamers, rotamers.group_for_block)
    )
    common = (*map(_as_host_i32, layout[:-1]), int(layout[-1]))
    pbt = pose_stack.packed_block_types
    topology = (
        _as_host_i32(pose_stack.block_type_ind),
        _as_host_i32(pose_stack.inter_residue_connections),
        _as_host_i32(pbt.n_atoms),
        _as_host_i32(pbt.n_conn),
        _as_host_i32(pbt.conn_atoms),
    )
    terms, weights = [], []
    for term in sfxn.terms:
        w = [float(sfxn.get_weight(st)) for st in term.score_types_provided()]
        if any(w):
            terms.append(
                _export_term_numpy(
                    term,
                    pose_stack,
                    sfxn,
                    rotamers=rotamers,
                    record=record,
                    common=common,
                    topology=topology,
                )
            )
            weights.extend(w)
    shape = (pose_stack if rotamers is None else rotamers).coords.shape
    return record.finish(shape, terms, np.asarray(weights, np.float32))


def _export_opth_packing_numpy(
    pose_stack: Any,
    orientation_score: Any,
    parameters: Any,
    *,
    share_block_types: bool,
) -> dict[str, Any] | None:
    from tmol_jax.pack.rotamers import build_rotamers
    from tmol_jax.pack.samplers import (
        OptHSampler,
        prepare_rotamer_kinematics,
    )

    pbt = pose_stack.packed_block_types
    opth_s = OptHSampler(flip_NHQ=False)
    types = pose_stack.block_type_ind
    enabled = (types >= 0) & opth_s.defines_rotamers_for_block_types(
        pbt, types.clip(min=0)
    )
    if not bool(enabled.any()):
        return None

    task = PackerTask(pose_stack, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler_by_block_mask(opth_s, enabled)
    task.disable_packing_by_block_mask((types >= 0) & ~enabled)
    set_task = SetPackerTask.from_packer_task(task)
    _, rotamers = build_rotamers(pose_stack, set_task, pbt.chem_db)
    conformers = conformer_record(
        pose_stack, set_task, rotamers, prepare_rotamer_kinematics(pbt)
    )
    rot_scoring = _export_sfxn_numpy(
        orientation_score,
        pose_stack,
        parameters,
        rotamers=rotamers,
        share_block_types=share_block_types,
    )

    return {
        "conformers": conformers,
        "scoring": rot_scoring,
        "topology": packing_topology(pose_stack),
    }


def export_jax_pose_plan(
    pose_stack,
    active,
    source,
    scorer,
    orientation_score,
    optimize_hydrogens,
    share_blocks,
):
    from tmol_jax.score import ScoreFunction, beta2016_score_function

    src_np = np.asarray(source)
    if src_np.dtype.kind not in "iu":
        raise ValueError("Invalid heavy-atom mapping")
    src_np = src_np.astype(np.int64, copy=False)
    dev = pose_stack.coords.device
    if scorer is None:
        db = orientation_score.param_db if orientation_score is not None else None
        base_sfxn = beta2016_score_function(db, device=dev)
    elif isinstance(scorer, ScoreFunction):
        base_sfxn = scorer
    else:
        raise TypeError(
            "JAX EnergyTensorPlan.from_pose accepts a ScoreFunction (or None for beta2016)"
        )

    if orientation_score is None and optimize_hydrogens:
        orientation_score = backend_for_pose(pose_stack).opth_score_function(
            base_sfxn.param_db, device=dev
        )

    def run_probe(coords_np: np.ndarray, args_np: tuple[np.ndarray, ...]) -> np.ndarray:
        c_d = jax.device_put(np.ascontiguousarray(coords_np, np.float32), dev)
        a_d = tuple(jax.device_put(np.ascontiguousarray(x), dev) for x in args_np)
        out = dlpack_call_ffi(
            "tmol_leaf_atoms",
            (c_d, *a_d),
            jax.ShapeDtypeStruct(c_d.shape, np.float32),
            attrs={
                "operation": np.int64(0),
                "extent": np.int64(0),
                "width": np.int64(0),
            },
        )
        return np.asarray(out)

    leaf = prepare_tensor_leaf_plan_numpy(pose_stack, src_np, run_leaf_probe=run_probe)
    packing = None
    if optimize_hydrogens:
        packing = _export_opth_packing_numpy(
            pose_stack, orientation_score, active, share_block_types=share_blocks
        )
    scoring = _export_sfxn_numpy(
        base_sfxn, pose_stack, active, share_block_types=share_blocks
    )
    return leaf, packing, scoring
