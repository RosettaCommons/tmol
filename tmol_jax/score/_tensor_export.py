"""Torch-free exporter producing the shared cross-backend EnergyTensorPlan schema."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from tmol_core.chemical.bonds import pack_bond_topology
from tmol_core.pack.chi import chi4_by_defining_atom, ring_chi_phi_c_corrections
from tmol_core.pack.conformer_layout import prepare_conformer_layout
from tmol_core.pack.conformer_merge import (
    prepare_conformer_merge,
    run_conformer_samplers,
)
from tmol_core.pack.rotamer_set import ConformerContext, RotamerSet
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.scoring.atom_types import atom_type_parameters
from tmol_core.scoring.channels import TERM_CHANNELS
from tmol_core.scoring.count_pair import packed_ljlk_distances
from tmol_core.scoring.disulfide import (
    native_disulfide_parameters,
    pack_disulfide_connections,
)
from tmol_core.scoring.dunbrack_topology import (
    pack_dunbrack_blocks,
    prepare_dunbrack_block,
)
from tmol_core.scoring.hbond import native_hbond_parameters
from tmol_core.scoring.ljlk import (
    ljlk_type_parameters,
    native_ljlk_global_parameters,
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
    TENSOR_SCORE_SCHEMA,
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
    _hbond_base_indices,
    _nonbonded_topology,
    na_block_parameters,
    prepare_dunbrack_parameters,
    prepare_hbond_metadata,
    prepare_lk_ball,
)

_CLASS_BY_KEY = {
    "ljlk": "LJLK",
    "elec": "Elec",
    "hbond": "HBond",
    "lk_ball": "LKBall",
    "cartbonded": "CartBonded",
    "genbonded": "GenBonded",
    "backbone_torsion": "BackboneTorsion",
    "dunbrack": "Dunbrack",
    "disulfide": "Disulfide",
    "metal": "MetalCoordination",
    "na_torsion": "NaTorsion",
    "ref": "Ref",
}

_SHARED_SPECS: dict[str, tuple[tuple[int, ...], Any]] = {
    "BackboneTorsion": ((9, 10, 11, 12), range(2, 9)),
    "CartBonded": ((), slice(1, None)),
    "Disulfide": ((), (2, 3, 4)),
    "Dunbrack": (tuple(range(2, 20)), (1, slice(20, None))),
    "Elec": ((9,), range(2, 9)),
    "GenBonded": ((), slice(1, None)),
    "HBond": ((18, 19, 20), tuple(range(3, 18))),
    "LJLK": ((10, 11), range(2, 10)),
    "LKBall": ((16, 17, 18, 19, 27), (*range(1, 16), 22, 23, 24, 25, 26)),
    "MetalCoordination": ((), slice(1, None)),
    "NaTorsion": (tuple(range(15, 32)), range(8, 13)),
    "Ref": ((), (2,)),
}

_TAKES_MOVABLE = frozenset(
    ("BackboneTorsion", "CartBonded", "Dunbrack", "GenBonded", "MetalCoordination")
)


def _expand_shared(spec: Any, n: int) -> tuple[int, ...]:
    if isinstance(spec, (slice, range)):
        return tuple(range(*spec.indices(n)) if isinstance(spec, slice) else spec)
    out: list[int] = []
    for item in spec:
        out.extend(range(*item.indices(n)) if isinstance(item, slice) else (int(item),))
    return tuple(out)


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
    share_bt: bool,
    encode: Any,
) -> dict[str, Any]:
    key = getattr(term, "_term_key", None)
    if key not in _CLASS_BY_KEY:
        raise ValueError(f"Unsupported custom scoring term: {type(term).__name__}")
    cname = _CLASS_BY_KEY[key]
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
        names, flags = atom_type_parameters(db.chemical.atom_types)
        lj = ljlk_type_parameters(names, db.scoring.ljlk)
        type_p = _as_host(lj.native_parameters(flags), np.float32)
        glob_p = _as_host(
            native_ljlk_global_parameters(
                db.scoring.ljlk.global_parameters, soft_repulsive=soft_rep
            ),
            np.float32,
        )
        n_hvy, hvy = _ljlk_tiles_numpy(pbt)
        dists, all_lig = packed_ljlk_distances(
            pbt.active_block_types, pbt.max_n_atoms, db.scoring.genbonded.rosetta_typed
        )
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
            type_p,
            glob_p,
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
        _, hb = prepare_hbond_metadata(pbt, db)
        bonds = pack_bond_topology(pbt.active_block_types, max_n_atoms=pbt.max_n_atoms)
        hb_p = native_hbond_parameters(db.chemical, db.scoring.hbond)
        topo = _nonbonded_topology(pose_stack)
        if not is_rot:
            t_hb = (
                topo[0],
                topo[1],
                topo[4],
                topo[2],
                topo[3],
                pose_stack.inter_residue_connections,
            )
            extra_hb, n_coords = (), int(
                pose_stack.coords.shape[0] * pose_stack.coords.shape[1]
            )
        else:
            assert rotamers is not None
            t_hb = (
                rotamers.coord_offset_for_rot,
                rotamers.rot_offset_for_block,
                rotamers.first_rot_block_type,
                rotamers.block_ind_for_rot,
                rotamers.pose_for_rot,
                pose_stack.inter_residue_connections,
            )
            extra_hb = (jax.device_put(rotamers.block_type_ind_for_rot, dev),)
            n_coords = int(rotamers.coords.shape[0])
        chem_dev = jax.device_put(
            (
                n_atoms_bt,
                n_conn_bt,
                conn_atom_bt,
                bonds["n_all_bonds"],
                bonds["all_bonds"],
                bonds["atom_all_bond_ranges"],
                hb["is_hydrogen"],
                hb["tile_n_donH"],
                hb["tile_n_acc"],
                hb["tile_donH_inds"],
                hb["tile_acc_inds"],
                hb["tile_acceptor_hybridization"],
            ),
            dev,
        )
        base_inds = _as_host_i32(
            _hbond_base_indices(
                (*t_hb, *chem_dev, *extra_hb), op=int(is_rot), n_coords=n_coords
            )
        )
        cutoff = float(hbond_neighbor_reach())
        no_grad = dev.platform == "gpu"
        acc_shared, pack_iter = True, True
        args = (
            conns,
            near_blocks,
            bondsep,
            n_atoms_bt,
            n_conn_bt,
            conn_atom_bt,
            _as_host_i32(bonds["n_all_bonds"]),
            _as_host_i32(bonds["all_bonds"]),
            _as_host_i32(bonds["atom_all_bond_ranges"]),
            _as_host_i32(bonds["bond_separation"]),
            _as_host_i32(hb["tile_n_donH"]),
            _as_host_i32(hb["tile_n_acc"]),
            _as_host_i32(hb["tile_donH_inds"]),
            _as_host_i32(hb["tile_acc_inds"]),
            _as_host_i32(hb["tile_donorH_type"]),
            _as_host_i32(hb["tile_acceptor_type"]),
            _as_host_i32(hb["tile_acceptor_hybridization"]),
            _as_host_i32(hb["is_hydrogen"]),
            _as_host(hb_p["pair_param_table"], np.float32),
            _as_host(hb_p["pair_poly_table"], np.float64),
            _as_host(hb_p["global_param_table"], np.float32),
            False,
            base_inds,
        )
    elif cname == "LKBall":
        lk_params, lk_reach, _ = prepare_lk_ball(pose_stack, db)
        gp = db.scoring.ljlk.global_parameters
        p_np = [np.asarray(x) for x in lk_params]
        cutoff, acc_shared, disp_key = float(lk_reach), True, "nonbonded"
        args = (
            conns,
            _as_host_i32(p_np[6]),
            _as_host_i32(p_np[7]),
            _as_host_i32(p_np[8]),
            _as_host_i32(p_np[9]),
            _as_host_i32(p_np[10]),
            _as_host_i32(p_np[11]),
            _as_host_i32(p_np[13]),
            _as_host_i32(p_np[14]),
            _as_host_i32(p_np[15]),
            _as_host_i32(p_np[16]),
            _as_host_i32(p_np[17]),
            _as_host_i32(p_np[18]),
            _as_host_i32(p_np[19]),
            _as_host_i32(p_np[20]),
            _as_host_i32(p_np[12]),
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
        d_conns, mirrored = pack_disulfide_connections(
            pbt.active_block_types, max_n_conn=pbt.max_n_conn
        )
        if not is_rot:
            real = bti >= 0
            has_dslf = (
                bool(d_conns.size)
                and bool(real.any())
                and bool(
                    (
                        d_conns[np.maximum(bti, 0)]
                        & (conns[..., 0] >= 0)
                        & real[..., None]
                    ).any()
                )
            )
            if not has_dslf:
                return {
                    "name": cname,
                    "zero": True,
                    "shape": (n_st, pose_stack.n_poses),
                }
        no_grad = dev.platform == "gpu"
        args = (
            bti,
            conns,
            _as_host(d_conns, bool),
            _as_host_i32(atom_downstream_of_conn(pbt)),
            _as_host(
                native_disulfide_parameters(
                    db.scoring.disulfide.global_parameters, mirrored
                ),
                np.float32,
            ),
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

    if not is_rot and cname in _TAKES_MOVABLE:
        args = (*args, np.empty((0, 0), dtype=np.int32))

    g_sh, b_spec = _SHARED_SPECS[cname]
    n_share = len(args) - (1 if (not is_rot and cname in _TAKES_MOVABLE) else 0)
    shared = frozenset(g_sh + _expand_shared(b_spec, n_share) if share_bt else g_sh)
    common = (
        _rotamer_common_numpy(rotamers)  # type: ignore[arg-type]
        if is_rot
        else _pose_common_numpy(pose_stack)
    )
    entry: dict[str, Any] = {
        "name": cname,
        "zero": False,
        "n_score_types": n_st,
        "common": tuple(encode(p) for p in common),
        "arguments": tuple(encode(p, i in shared) for i, p in enumerate(args)),
        "cutoff": cutoff,
    }
    if is_rot:
        entry.update(
            accepts_shared_dispatch=acc_shared,
            dispatch_key=disp_key,
            packing_iterator=pack_iter,
        )
    else:
        entry["n_atoms"] = encode(n_atoms_bt, share_bt)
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
    is_rot = rotamers is not None
    cshape = (
        tuple(int(d) for d in rotamers.coords.shape)
        if is_rot
        else tuple(int(d) for d in pose_stack.coords.shape)
    )
    local: dict[str, np.ndarray] = {}

    def encode(val: Any, shared: bool = False) -> tuple[str, Any]:
        if isinstance(val, np.ndarray):
            arr = np.ascontiguousarray(val)
            if shared:
                return ("shared", parameters._add(arr))
            key = str(len(local))
            local[key] = arr
            return ("local", key)
        if type(val) not in (int, float, bool, type(None)):
            raise ValueError(f"Unsupported scoring argument: {type(val).__name__}")
        return ("scalar", val)

    terms = []
    weights_flat: list[float] = []
    for term in sfxn.terms:
        provided = tuple(term.score_types_provided())
        w_term = [float(sfxn.get_weight(st)) for st in provided]
        if not any(w_term):
            continue
        terms.append(
            _export_term_numpy(
                term,
                pose_stack,
                sfxn,
                rotamers=rotamers,
                share_bt=share_block_types,
                encode=encode,
            )
        )
        weights_flat.extend(w_term)

    w_arr = np.asarray(weights_flat, dtype=np.float32)
    return {
        "schema": TENSOR_SCORE_SCHEMA,
        "kind": "plan",
        "rotamers": is_rot,
        "runtime_id": parameters.runtime_id,
        "coordinate_shape": cshape,
        "terms": terms,
        "weights": encode(w_arr, True),
        "tensors": local,
    }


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
    bti_np = np.asarray(pose_stack.block_type_ind, np.int64)
    per_type = np.asarray(
        [
            bool(opth_s.defines_rotamers_for_residue_type(bt))
            for bt in pbt.active_block_types
        ],
        dtype=bool,
    )
    enabled_np = (bti_np >= 0) & (
        per_type[np.maximum(bti_np, 0)] if per_type.size else False
    )
    if not bool(enabled_np.any()):
        return None

    dev = pose_stack.coords.device
    task = PackerTask(pose_stack, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler_by_block_mask(opth_s, jax.device_put(enabled_np, dev))
    task.disable_packing_by_block_mask(jax.device_put((bti_np >= 0) & ~enabled_np, dev))
    set_task = SetPackerTask.from_packer_task(task)
    samplers, samples = run_conformer_samplers(
        set_task.conformer_samplers, pose_stack, set_task
    )
    host_samples = [(np.asarray(s[0]), np.asarray(s[1])) for s in samples]
    merge = prepare_conformer_merge(host_samples)
    active = [i for i, s in enumerate(samples) if s[1].size]
    act_samples = [samples[i] for i in active]
    destinations = [np.asarray(merge.destinations[i], np.int64) for i in active]

    _, rotamers = build_rotamers(pose_stack, set_task, pbt.chem_db)
    types = np.asarray(rotamers.block_type_ind_for_rot, np.int64)
    offsets = np.asarray(rotamers.coord_offset_for_rot, np.int64)
    n_total = int(rotamers.coords.shape[0])
    n_atoms_by_type = np.asarray(
        [bt.n_atoms for bt in pbt.active_block_types], np.int32
    )
    packed_kin = prepare_rotamer_kinematics(pbt)
    tgt_layout = prepare_conformer_layout(
        packed_kin, pbt.max_n_atoms, n_atoms_by_type, types.astype(np.int32)
    )

    bti = np.asarray(pose_stack.block_type_ind, np.int64)
    src_types = bti.ravel().astype(np.int32)
    real_blk = src_types >= 0
    bco = np.asarray(pose_stack.block_coord_offset, np.int64)
    coord_offsets = (
        bco
        + np.arange(pose_stack.n_poses, dtype=np.int64)[:, None]
        * pose_stack.coords.shape[1]
    ).ravel()
    src_layout = prepare_conformer_layout(
        packed_kin,
        pbt.max_n_atoms,
        n_atoms_by_type,
        src_types[real_blk],
        coord_offsets[real_blk].astype(np.int32),
    )

    bt_clamped = np.maximum(bti, 0)
    src_counts = (
        np.where(bti >= 0, n_atoms_by_type[bt_clamped], 0).ravel().astype(np.int64)
    )
    src_offsets = np.cumsum(src_counts) - src_counts
    rot_n_atoms = n_atoms_by_type[types].astype(np.int64)
    owners = np.repeat(np.arange(len(types), dtype=np.int64), rot_n_atoms)
    atom_in_rot = np.arange(n_total, dtype=np.int64) - offsets[owners]
    pose_for_rot = np.asarray(rotamers.pose_for_rot, np.int64)
    blk_for_rot = np.asarray(rotamers.block_ind_for_rot, np.int64)
    src_blocks = pose_for_rot * bti.shape[1] + blk_for_rot
    dof_source = src_offsets[src_blocks[owners]] + atom_in_rot + 1

    kfidx = np.asarray(packed_kin.kinforest_idx, np.int64)
    chi4 = np.asarray(
        chi4_by_defining_atom(pbt.active_block_types, pbt.max_n_atoms), np.int64
    )
    ring = np.asarray(
        ring_chi_phi_c_corrections(pbt.active_block_types, pbt.max_n_atoms), np.float32
    )

    chi_t, chi_i, copied = [], [], []
    corr_t, corr_a, corr_v, chi_int = [], [], [], []
    for sample, idx in zip(act_samples, destinations, strict=True):
        vals = sample[2]
        if vals.get("copy_input_coordinates"):
            copied.append(idx)
        if "chi_for_rotamers" not in vals:
            continue
        defining = np.asarray(vals["chi_defining_atom_for_rotamer"], np.int64)
        intended = np.asarray(vals["chi_for_rotamers"], np.float32)
        bt, off, safe = types[idx, None], offsets[idx, None], np.maximum(defining, 0)
        target = kfidx[bt, safe] + off + 1
        sel = defining >= 0
        four = chi4[bt, safe]
        valid = (sel & np.all(four >= 0, axis=-1)).ravel()
        chi_t.append(target[sel].astype(np.int64))
        chi_i.append((intended - ring[bt, safe])[sel].astype(np.float32))
        corr_t.append(np.where(valid, target.ravel(), 0).astype(np.int64))
        corr_a.append(
            np.where(four >= 0, four + off[..., None], 0)
            .reshape(-1, 4)
            .astype(np.int64)
        )
        corr_v.append(valid.astype(bool))
        corr_int = intended.ravel().astype(np.float64)
        chi_int.append(corr_int)

    def cat_np(rows: list[np.ndarray], shape: tuple[int, ...], dt: Any) -> np.ndarray:
        return (
            np.ascontiguousarray(np.concatenate(rows), dtype=dt)
            if rows
            else np.empty(shape, dtype=dt)
        )

    is_copied = np.zeros(len(types), dtype=bool)
    if copied:
        is_copied[np.concatenate(copied)] = True
    copy_t = np.arange(n_total, dtype=np.int64)[is_copied[owners]]
    co = owners[copy_t]
    copy_s = (
        pose_for_rot[co] * pose_stack.coords.shape[1]
        + bco[pose_for_rot[co], blk_for_rot[co]]
        + atom_in_rot[copy_t]
    ).astype(np.int64)

    rot_indices = {
        "n_rots_for_pose": np.asarray(rotamers.n_rots_for_pose, np.int64),
        "rot_offset_for_pose": np.asarray(rotamers.rot_offset_for_pose, np.int64),
        "n_rots_for_block": np.asarray(rotamers.n_rots_for_block, np.int64),
        "rot_offset_for_block": np.asarray(rotamers.rot_offset_for_block, np.int64),
        "pose_for_rot": pose_for_rot,
        "block_type_ind_for_rot": types,
        "block_ind_for_rot": blk_for_rot.astype(np.int32),
        "coord_offset_for_rot": offsets.astype(np.int32),
        "group_for_block": _as_host_i32(rotamers.group_for_block),
        "first_rot_block_type": _as_host_i32(rotamers.first_rot_block_type),
        "max_n_rots_per_pose": int(rotamers.max_n_rots_per_pose),
        "pose_ind_for_atom": np.asarray(rotamers.pose_ind_for_atom, np.int64),
    }
    conformers = {
        "original_forest": tuple(
            np.ascontiguousarray(src_layout.forest[i], np.int32) for i in range(6)
        ),
        "conformer_forest": np.ascontiguousarray(tgt_layout.forest.T, np.int32),
        "nodes": np.ascontiguousarray(tgt_layout.nodes, np.int32),
        "scans": np.ascontiguousarray(tgt_layout.scans, np.int32),
        "generations": np.ascontiguousarray(tgt_layout.gens, np.int32),
        "dof_source": np.ascontiguousarray(dof_source, np.int64),
        "chi_target": cat_np(chi_t, (0,), np.int64),
        "chi_initial": cat_np(chi_i, (0,), np.float32),
        "correction_target": cat_np(corr_t, (0,), np.int64),
        "correction_atoms": cat_np(corr_a, (0, 4), np.int64),
        "correction_valid": cat_np(corr_v, (0,), bool),
        "chi_intended": cat_np(chi_int, (0,), np.float64),
        "copy_target": np.ascontiguousarray(copy_t, np.int64),
        "copy_source": np.ascontiguousarray(copy_s, np.int64),
        "rotamer_indices": rot_indices,
        "coordinate_shape": tuple(int(d) for d in pose_stack.coords.shape),
    }

    rot_with_ctx = RotamerSet(
        coords=rotamers.coords,
        context=ConformerContext(pose_stack),
        **{
            k: getattr(rotamers, k)
            for k in (
                "n_rots_for_pose",
                "rot_offset_for_pose",
                "n_rots_for_block",
                "rot_offset_for_block",
                "pose_for_rot",
                "block_type_ind_for_rot",
                "block_ind_for_rot",
                "coord_offset_for_rot",
                "group_for_block",
                "first_rot_block_type",
                "max_n_rots_per_pose",
                "pose_ind_for_atom",
            )
        },
    )
    rot_scoring = _export_sfxn_numpy(
        orientation_score,
        pose_stack,
        parameters,
        rotamers=rot_with_ctx if rotamers.context is None else rotamers,
        share_block_types=share_block_types,
    )

    counts_blk = n_atoms_by_type[bt_clamped]
    atom_grid = np.arange(pbt.max_n_atoms, dtype=np.int64)[None, None, :]
    poses_idx, blocks_idx, atoms_idx = np.where(
        (bti >= 0)[..., None] & (atom_grid < counts_blk[..., None])
    )
    dest = (
        poses_idx * pose_stack.coords.shape[1] + bco[poses_idx, blocks_idx] + atoms_idx
    ).astype(np.int64)
    topology = {
        "block_types": np.ascontiguousarray(bti, np.int64),
        "n_types": int(pbt.n_types),
        "destination": np.ascontiguousarray(dest, np.int64),
        "pose_for_atom": np.ascontiguousarray(poses_idx, np.int64),
        "block_for_atom": np.ascontiguousarray(blocks_idx, np.int64),
        "atom_in_block": np.ascontiguousarray(atoms_idx, np.int64),
    }
    return {
        "conformers": conformers,
        "scoring": rot_scoring,
        "topology": topology,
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
        "inline_tables": dict(active._host_tables) if inline else None,
    }
