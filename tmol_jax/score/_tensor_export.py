"""Torch-free exporter producing the shared cross-backend EnergyTensorPlan schema."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from tmol_core.io.tensor_plan import conformer_record, packing_topology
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
from tmol_core.scoring.tensor_leaf import (
    default_physical_heavy_indices_numpy,
    pose_atom_masks_numpy,
    prepare_tensor_leaf_plan_numpy,
)
from tmol_core.scoring.tensor_store import (
    OPTH_ZERO_TERMS,
    TENSOR_PLAN_SCHEMA,
    ScoreRecord,
)
from tmol_jax._dlpack import dlpack_call_ffi
from tmol_jax.score._native import atom_downstream_of_conn, hbond_neighbor_reach
from tmol_jax.score.score_types import ScoreType
from tmol_jax.score.terms import (
    BackboneTorsionEnergyTerm,
    CartBondedEnergyTerm,
    GenBondedEnergyTerm,
    MetalCoordinationEnergyTerm,
    RefEnergyTerm,
    _electrostatic_parameters,
    _ljlk_parameters,
    _ljlk_distances,
    DisulfideEnergyTerm,
    na_block_parameters,
    prepare_dunbrack_parameters,
    prepare_hbond,
    prepare_lk_ball,
)

_TAKES_MOVABLE = frozenset(
    ("BackboneTorsion", "CartBonded", "Dunbrack", "GenBonded", "MetalCoordination")
)


def _as_host_i32(x: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x), dtype=np.int32)


def _as_host(x: Any, dtype: Any = None) -> np.ndarray:
    arr = np.asarray(x)
    if dtype is not None and arr.dtype != np.dtype(dtype):
        arr = arr.astype(dtype)
    return np.ascontiguousarray(arr)


def _pose_common_numpy(pose_stack: Any) -> tuple[Any, ...]:
    return (
        _as_host_i32(pose_stack.rot_coord_offset),
        _as_host_i32(pose_stack.pose_ind_for_atom),
        _as_host_i32(pose_stack.first_rot_for_block),
        _as_host_i32(pose_stack.block_type_ind),
        _as_host_i32(pose_stack.block_ind_for_rot),
        _as_host_i32(pose_stack.pose_ind_for_rot),
        _as_host_i32(pose_stack.block_type_ind_for_rot),
        _as_host_i32(pose_stack.n_rots_for_pose),
        _as_host_i32(pose_stack.rot_offset_for_pose),
        _as_host_i32(pose_stack.n_rots_for_block),
        _as_host_i32(pose_stack.rot_offset_for_block),
        int(pose_stack.max_n_rots_per_pose),
    )


def _rotamer_common_numpy(rotamers: RotamerSet) -> tuple[Any, ...]:
    return (
        _as_host_i32(rotamers.coord_offset_for_rot),
        _as_host_i32(rotamers.pose_ind_for_atom),
        _as_host_i32(rotamers.rot_offset_for_block),
        _as_host_i32(rotamers.first_rot_block_type),
        _as_host_i32(rotamers.block_ind_for_rot),
        _as_host_i32(rotamers.pose_for_rot),
        _as_host_i32(rotamers.block_type_ind_for_rot),
        _as_host_i32(rotamers.n_rots_for_pose),
        _as_host_i32(rotamers.rot_offset_for_pose),
        _as_host_i32(rotamers.n_rots_for_block),
        _as_host_i32(rotamers.rot_offset_for_block),
        _as_host_i32(rotamers.group_for_block),
        int(rotamers.max_n_rots_per_pose),
    )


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
    bti = _as_host_i32(pose_stack.block_type_ind)
    conns = _as_host_i32(pose_stack.inter_residue_connections)
    n_atoms_bt = _as_host_i32(pbt.n_atoms)
    n_conn_bt = _as_host_i32(pbt.n_conn)
    conn_atom_bt = _as_host_i32(pbt.conn_atoms)
    near_blocks = _as_host_i32(pose_stack.near_blocks)
    bondsep = _as_host(pose_stack.bondsep, np.int8)
    soft_rep = bool(sfxn._options.get("soft_rep", False))

    cutoff: float | None = None
    no_grad = False
    acc_shared = False
    disp_key: str | None = None
    pack_iter = False
    args: tuple[Any, ...]

    if cname == "LJLK":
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
            _as_host(type_p, np.float32),
            _as_host(glob_p, np.float32),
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
            _as_host(elec.charges, np.float32),
            n_conn_bt,
            conn_atom_bt,
            _as_host_i32(elec.inter),
            _as_host_i32(elec.intra),
            _as_host_i32(elec.all_ligand_typed),
            _as_host(elec.global_parameters, np.float32),
            max_dis,
        )
    elif cname == "HBond":
        # The native layout packs the float64 polynomial as bytes even when
        # JAX x64 is disabled. Restore its original shape for the shared record.
        hb = prepare_hbond(pose_stack, db, rotamers=rotamers)
        poly = _as_host(hb[24]).view(np.float64)
        cutoff = float(hbond_neighbor_reach())
        no_grad = dev.platform == "gpu"
        acc_shared, pack_iter = True, True
        args = (
            conns,
            near_blocks,
            bondsep,
            *(_as_host_i32(hb[i]) for i in (*range(8, 14), *range(15, 23), 14)),
            _as_host(hb[23], np.float32),
            poly,
            _as_host(hb[25], np.float32),
            False,
            _as_host_i32(hb[26]),
        )
    elif cname == "LKBall":
        lk_params, lk_reach, _ = prepare_lk_ball(pose_stack, db)
        gp = db.scoring.ljlk.global_parameters
        p_np = [np.asarray(x) for x in lk_params]
        cutoff, acc_shared, disp_key = float(lk_reach), True, "nonbonded"
        args = (
            conns,
            *(_as_host_i32(p_np[i]) for i in (*range(6, 12), *range(13, 21), 12)),
            _as_host(native_water_gen_global_parameters(gp), np.float32),
            _as_host(gp.lkb_water_tors_sp2, np.float32),
            _as_host(gp.lkb_water_tors_sp3, np.float32),
            _as_host(gp.lkb_water_tors_ring, np.float32),
            near_blocks,
            bondsep,
            _as_host_i32(p_np[28]),
            _as_host_i32(p_np[29]),
            _as_host_i32(p_np[30]),
            _as_host(p_np[31], np.float32),
            _as_host_i32(p_np[27]),
            _as_host(native_lk_ball_global_parameters(gp), np.float32),
            float(lk_reach),
            False,
            False,
        )
    elif cname == "CartBonded":
        st = CartBondedEnergyTerm(db).setup_for_pose_stack(pose_stack).parameters
        pack_iter = True
        args = (conns, *(np.ascontiguousarray(np.asarray(x)) for x in st[4:]))
    elif cname == "GenBonded":
        st_gb = GenBondedEnergyTerm(db).setup_for_pose_stack(
            pose_stack, include_empty=is_rot
        )
        if not is_rot and not st_gb:
            return {"name": cname, "zero": True, "shape": (n_st, pose_stack.n_poses)}
        no_grad, pack_iter = True, True
        args = (
            conns,
            *(np.ascontiguousarray(np.asarray(x)) for x in st_gb.parameters[4:]),
        )
    elif cname == "BackboneTorsion":
        st_bb = (
            BackboneTorsionEnergyTerm(db).setup_for_pose_stack(pose_stack).parameters
        )
        pack_iter = True
        args = (bti, conns, *(np.ascontiguousarray(np.asarray(x)) for x in st_bb[4:]))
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
            return {"name": cname, "zero": True, "shape": (n_st, pose_stack.n_poses)}
        no_grad = True
        args = (
            conns,
            _as_host_i32(atom_downstream_of_conn(pbt)),
            *(np.ascontiguousarray(np.asarray(v)) for v in tables.scoring_db.values()),
            *(_as_host_i32(v) for v in blocks.values()),
        )
    elif cname == "Disulfide":
        state = DisulfideEnergyTerm(db).setup_for_pose_stack(
            pose_stack, include_empty=is_rot
        )
        if not state:
            return {"name": cname, "zero": True, "shape": (n_st, pose_stack.n_poses)}
        no_grad = dev.platform == "gpu"
        args = (
            bti,
            conns,
            _as_host(state[4], bool),
            _as_host_i32(state[5]),
            _as_host(state[6], np.float32),
        )
    elif cname == "MetalCoordination":
        st_m = MetalCoordinationEnergyTerm(db).setup_for_pose_stack(
            pose_stack, include_empty=is_rot
        )
        if not is_rot and not st_m:
            return {"name": cname, "zero": True, "shape": (n_st, pose_stack.n_poses)}
        args = (conns, *(np.ascontiguousarray(np.asarray(x)) for x in st_m[4:]))
    elif cname == "NaTorsion":
        packed = na_block_parameters(pbt)
        has_na = bool(np.any(packed["base"][bti[bti >= 0]] >= 0))
        if not is_rot and not has_na:
            return {"name": cname, "zero": True, "shape": (n_st, pose_stack.n_poses)}
        downstream = _as_host_i32(atom_downstream_of_conn(pbt))
        bco = _as_host_i32(pose_stack.block_coord_offset)
        topo_na = prepare_na_torsion_topology(
            _as_host_i32(pose_stack.block_type_ind_for_rot),
            packed["base"],
            packed["uaids"],
            packed["ring"],
            packed["down"],
            downstream,
            bco,
            conns,
            int(pose_stack.coords.shape[1]),
        )
        na_p = prepare_na_torsion_parameters(db.scoring.na_torsion)
        base_args = (
            has_na,
            *(np.ascontiguousarray(x) for x in topo_na),
            *(
                np.ascontiguousarray(packed[k])
                for k in ("base", "uaids", "ring", "down")
            ),
            downstream,
            bco,
            conns,
            *(np.ascontiguousarray(na_p[k]) for k in NA_NATIVE_PARAMETER_FIELDS[:-3]),
            float(na_p["pucker_temperature"]),
            float(na_p["bin_blend_sdev"]),
            *(np.ascontiguousarray(na_p[k]) for k in NA_NATIVE_PARAMETER_FIELDS[-3:]),
        )
        if is_rot:
            from tmol_jax.pack.scoring import _na_topology

            assert rotamers is not None
            with jax.default_device(dev):
                na_in = jax.device_put(
                    (
                        _as_host_i32(rotamers.block_type_ind_for_rot),
                        _as_host_i32(rotamers.pose_for_rot),
                        _as_host_i32(rotamers.block_ind_for_rot),
                        _as_host_i32(rotamers.coord_offset_for_rot),
                        _as_host_i32(rotamers.rot_offset_for_block),
                        _as_host_i32(rotamers.first_rot_block_type),
                        conns,
                        downstream,
                        packed["base"],
                        packed["uaids"],
                        packed["ring"],
                        packed["down"],
                    ),
                    dev,
                )
                r_base, r_prev, r_is, r_tors, r_aok, r_tok, r_ring, r_rok = (
                    _na_topology(na_in)
                )

            def _u8_to_i64(arr: Any) -> np.ndarray:
                u8 = np.ascontiguousarray(np.asarray(arr, dtype=np.uint8))
                return np.ascontiguousarray(u8.view(np.int64).squeeze(-1))

            rot_na = (
                _u8_to_i64(r_base),
                np.ascontiguousarray(np.asarray(r_is, dtype=bool)),
                _u8_to_i64(r_tors),
                np.ascontiguousarray(np.asarray(r_aok, dtype=bool)),
                np.ascontiguousarray(np.asarray(r_tok, dtype=bool)),
                _u8_to_i64(r_ring),
                np.ascontiguousarray(np.asarray(r_rok, dtype=bool)),
                _u8_to_i64(r_prev),
            )
            args = (*base_args, *rot_na)
        else:
            args = base_args
    elif cname == "Ref":
        ref_term = RefEnergyTerm(db)
        ref_term.set_options(sfxn._options)
        ref_w = _as_host(ref_term.block_type_values(pbt), np.float32)
        block_ref, pose_ref = reference_energies(bti, ref_w)
        args = (
            _as_host(block_ref, np.float32),
            _as_host(pose_ref, np.float32)[None, :],
            ref_w,
        )
    else:
        raise ValueError(f"Unsupported score term: {cname}")

    n_parameters = len(args)
    if not is_rot and cname in _TAKES_MOVABLE:
        args = (*args, np.empty((0, 0), dtype=np.int32))
    common = (
        _rotamer_common_numpy(rotamers)
        if rotamers is not None
        else _pose_common_numpy(pose_stack)
    )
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
    terms, weights = [], []
    for term in sfxn.terms:
        w = [float(sfxn.get_weight(st)) for st in term.score_types_provided()]
        if any(w):
            terms.append(
                _export_term_numpy(
                    term, pose_stack, sfxn, rotamers=rotamers, record=record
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
    pose_stack: Any,
    parameters: Any,
    source_heavy_to_packed: Any = None,
    scorer: Any = None,
    orientation_score: Any = None,
    *,
    optimize_hydrogens: bool = True,
) -> dict[str, Any]:
    from tmol_jax.database import ParameterDatabase
    from tmol_jax.score import ScoreFunction, beta2016_score_function

    inline = parameters is None
    if inline:
        from tmol_jax.score.tensor_energy import ScoringTensorParameters

        active = ScoringTensorParameters()
    else:
        active = parameters

    if source_heavy_to_packed is None:
        src_np = default_physical_heavy_indices_numpy(pose_stack)
    else:
        src_np = np.ascontiguousarray(
            np.asarray(source_heavy_to_packed), dtype=np.int64
        )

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
        orientation_score = beta2016_score_function(base_sfxn.param_db, device=dev)
        for name in OPTH_ZERO_TERMS:
            if hasattr(ScoreType, name):
                orientation_score.set_weight(getattr(ScoreType, name), 0.0)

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
    share_bt = (
        not inline
        and pose_stack.packed_block_types.chem_db
        is ParameterDatabase.get_default().chemical
    )
    packing = (
        _export_opth_packing_numpy(
            pose_stack,
            orientation_score,
            active,
            share_block_types=share_bt,
        )
        if optimize_hydrogens
        else None
    )
    real_np, is_h_np = pose_atom_masks_numpy(pose_stack)
    hydrogen_idx = np.flatnonzero(is_h_np[real_np]).astype(np.int64)
    scoring_st = _export_sfxn_numpy(
        base_sfxn, pose_stack, active, rotamers=None, share_block_types=share_bt
    )
    return {
        "schema": TENSOR_PLAN_SCHEMA,
        "runtime_id": active.runtime_id,
        "scoring": scoring_st,
        "packing": packing,
        "leaf": leaf,
        "hydrogen": hydrogen_idx,
        "inline_tables": dict(active._tables) if inline else None,
    }
