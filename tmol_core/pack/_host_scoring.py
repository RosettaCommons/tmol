"""Private synchronous CPU beta2016 scoring for packed NumPy rotamers."""

from functools import partial

import attr
import numpy as np

from tmol_core._host_ops import HostCall, bind_host
from tmol_core.array import check_int32, host_offsets
from tmol_core.pack.rotamer_set import _ROTAMER_LEAVES
from tmol_core.pack.samplers import matches_pose_chemistry
from tmol_core.pack.streaming import block_pair_count
from tmol_core.scoring import _host, channels, hbond, plan
from tmol_core.scoring.score_function import beta2016_weights


def _diagonal(poses):
    rows = np.arange(len(poses), dtype=np.int32)
    return np.stack((poses, rows, rows))


def _spatial_inputs(pose, rot, db, host, invoke, preset):
    pbt, topo = pose.packed_block_types, pose.topology()
    radial, (tabs, *params), (pre, suf), reaches = _host._pair_tables(pbt, db, host)
    types = rot.block_type_ind_for_rot
    sep = (topo.near_blocks, topo.bondsep)
    base = (*plan.rotamer_indices(rot), topo.connections)
    bases = invoke(
        HostCall.ROTAMER_HBOND_BASES,
        len(rot.coords),
        *base,
        *hbond.hbond_base_inputs(tabs),
        types,
    )
    weights = np.asarray(
        [preset[k] for k in channels.FUSED_PAIR_CHANNEL_NAMES], np.float32
    )
    radial_args = (
        *plan.radial_rotamer_inputs(rot),
        *sep,
        pbt.n_atoms,
        *radial,
        weights,
    )
    hb_args = (*base, *sep, *tabs, *params, bases, types)
    water_args = (
        *plan.water_inputs(rot),
        topo.connections,
        *pre,
        *sep,
        *suf,
        types,
        rot.group_for_block,
    )
    return {
        plan.PLAN_LJLK_ELEC: (radial_args, max(reaches["ljlk"], reaches["elec"])),
        plan.PLAN_HBOND: (hb_args, reaches["hbond"]),
        plan.PLAN_LK_BALL: (water_args, reaches["lk_ball"]),
    }


def _fixed_inputs(pose, rot, db, host, invoke):
    pbt, conns = pose.packed_block_types, pose.inter_residue_connections
    sites = (rot.block_ind_for_rot, rot.pose_for_rot)
    types, groups = rot.block_type_ind_for_rot, rot.group_for_block
    counts, offs = rot.n_rots_for_block, rot.rot_offset_for_block
    head = (*plan.rotamer_head(rot), conns)
    result = {}
    bonded = None
    for bit, params in _host._bonded_tables(pose, db, host, sampled=True):
        if bit in (plan.PLAN_CARTBONDED, plan.PLAN_GENBONDED):
            if bonded is None:
                bonded = invoke(
                    HostCall.ROTAMER_CANDIDATES,
                    2,
                    *sites,
                    types,
                    counts,
                    groups,
                    conns,
                    offs,
                )
            owners, pairs = bonded
            args = (rot.coord_offset_for_rot, *sites, conns, *params, types, owners)
        elif bit == plan.PLAN_BACKBONE:
            _, pairs = invoke(
                HostCall.ROTAMER_CANDIDATES,
                3,
                counts,
                rot.first_rot_block_type,
                conns,
                params[4],
                offs,
                groups,
            )
            args = (*head, *params, rot.block_ind_for_rot, types, groups)
        else:
            args = (*head, *params, *sites, types, counts)
            pairs, ids = invoke(
                HostCall.ROTAMER_CONNECTIONS, bit, rot.coords, *args, groups
            )
            args = (*args, ids)
        if pairs.shape[1]:
            result[bit] = (args, pairs)
    dun = _host._dunbrack(host, pbt, pose.block_type_ind, db.scoring.dunbrack, types)
    diag = _diagonal(rot.pose_for_rot)
    args = (*head, *dun, rot.pose_for_rot, rot.block_ind_for_rot, types) if dun else ()
    result[plan.PLAN_DUNBRACK] = (args, diag)
    packed = _host.na_block_parameters(pbt)
    if np.any(packed["base"][types] >= 0):
        indices = invoke(
            HostCall.ROTAMER_NA_TOPOLOGY,
            types,
            rot.pose_for_rot,
            rot.block_ind_for_rot,
            *head,
            pbt.atom_downstream_of_conn,
            *packed.values(),
        )
        tabs, attrs = _host.na_parameter_state(db)
        result[plan.PLAN_NA_TORSION] = ((tuple(attrs.values()), *indices, *tabs), diag)
    return result


def _snapshot(pose, rotamers):
    """Validate packed row boundaries before handing offsets to native kernels."""
    fields = {}
    for key in _ROTAMER_LEAVES:
        if key == "coords":
            continue
        indices = getattr(rotamers, key)
        if not isinstance(indices, np.ndarray) or indices.dtype.kind not in "iu":
            raise TypeError("expected integer NumPy rotamer indices")
        fields[key] = check_int32(indices).copy()
    r = attr.evolve(rotamers, **fields)
    counts, types = r.n_rots_for_block, r.block_type_ind_for_rot
    shape = pose.block_type_ind.shape
    pbt = pose.packed_block_types
    if (
        not counts.size
        or counts.shape != shape
        or np.any(counts <= 0)
        or types.shape != (counts.sum(),)
        or np.any(types < 0)
        or np.any(types >= pbt.n_types)
        or r.group_for_block.shape != shape
        or np.any(r.group_for_block != -1)
    ):
        raise ValueError(
            "expected unpadded independent host rotamers matching the pose layout"
        )
    offsets = host_offsets(counts.ravel()).reshape(shape)
    rows = np.repeat(np.arange(counts.size), counts.ravel())
    atoms = pbt.n_atoms[types]
    if (
        r.coords.dtype != np.float32
        or r.coords.shape != (atoms.sum(), 3)
        or not np.array_equal(r.coord_offset_for_rot, host_offsets(atoms))
        or not np.array_equal(r.rot_offset_for_block, offsets)
        or not np.array_equal(r.first_rot_block_type, types[offsets])
        or not np.array_equal(r.block_ind_for_rot, rows % shape[1])
        or not np.array_equal(r.pose_for_rot, rows // shape[1])
    ):
        raise ValueError("invalid float32 rotamer coordinates or indices")
    return r


def prepare_rotamer_score(pose, rotamers, database, host, *, fa_rep_weight=None):
    """Prepare a fixed repacking layout and rescore live Cartesian coordinates.

    The weighted sparse table uses global rotamer IDs, including in batches.
    Rows with the same (pose, left, right) key add across distinct candidate lists.
    A supplied fa_rep_weight replaces just the preset fa_ljrep coefficient.
    """
    pbt = pose.packed_block_types
    if not matches_pose_chemistry(pbt, database):
        raise ValueError("rotamer scoring requires the pose's chemical database")
    preset = dict(beta2016_weights())
    if fa_rep_weight is not None:
        if (
            not np.isfinite(fa_rep_weight)
            or abs(fa_rep_weight) > np.finfo(np.float32).max
        ):
            raise ValueError("fa_rep_weight must fit a finite float32")
        preset["fa_ljrep"] = float(fa_rep_weight)
    r = _snapshot(pose, rotamers)
    invoke = bind_host(partial(getattr, host.lib))
    spatial = _spatial_inputs(pose, r, database, host, invoke, preset)
    fixed = _fixed_inputs(pose, r, database, host, invoke)
    ref = (
        _host._reference_values(pbt, database)[r.block_type_ind_for_rot] * preset["ref"]
    )
    reaches = np.asarray(
        list(dict.fromkeys(reach for _, reach in spatial.values())), np.float64
    )
    count = block_pair_count(*r.n_rots_for_block.shape)
    # Follow the public channel order. Terms sharing a candidate list also
    # share the weighted accumulator and only emit their indices once.
    entries = []
    for key, names in channels.TERM_CHANNELS.items():
        if key == "elec" or not any(name in preset for name in names):
            continue
        bit = plan.PLAN_BITS[key]
        weights = [preset[k] for k in names]
        if key == "ref":
            entries.append((bit, None, None, None, _diagonal(r.pose_for_rot)))
            continue
        if bit in spatial:
            params, reach = spatial[bit]
            ids = None
            if bit == plan.PLAN_LJLK_ELEC:
                weights = [1.0]
        elif bit in fixed:
            params, ids = fixed[bit]
            reach = 0.0
        else:
            continue
        attrs = np.asarray([reach], np.float64)
        if bit == plan.PLAN_NA_TORSION:
            attrs, params = np.asarray(params[0], np.float64), params[1:]
        else:
            params = tuple(check_int32(p) if p.dtype == np.int64 else p for p in params)
        entries.append((bit, attrs, np.array(weights, np.float64), params, ids))

    def score(coords):
        if (
            coords.shape != r.coords.shape
            or coords.dtype != np.float32
            or not np.isfinite(coords).all()
        ):
            raise ValueError(
                f"expected finite float32 coordinates with shape {r.coords.shape}"
            )
        layout = (r.n_rots_for_block, r.rot_offset_for_block)
        spheres, sites = invoke(
            HostCall.ROTAMER_CANDIDATES,
            0,
            coords,
            r.coord_offset_for_rot,
            r.block_type_ind_for_rot,
            pbt.n_atoms,
            *layout,
        )
        candidates = invoke(
            HostCall.ROTAMER_CANDIDATES,
            1,
            count,
            reaches,
            sites,
            r.first_rot_block_type,
            *layout,
            spheres,
            r.group_for_block,
        )
        by_reach = dict(zip(reaches, candidates, strict=True))
        combined = {}
        empty = np.empty(0, np.float32)
        for bit, reach, weights, params, fixed_ids in entries:
            ids = by_reach[reach[0]] if fixed_ids is None else fixed_ids
            if bit == 0:
                values = ref
            elif not params:
                values = np.zeros(ids.shape[1], np.float32)
            else:
                accum = combined[id(ids)][0] if id(ids) in combined else empty
                tail = (
                    () if bit in (plan.PLAN_DUNBRACK, plan.PLAN_NA_TORSION) else (ids,)
                )
                values = invoke(
                    HostCall.ROTAMER_SCORE,
                    bit,
                    reach,
                    weights,
                    accum,
                    coords,
                    *params,
                    *tail,
                )
            combined[id(ids)] = (values, ids)
        values, indices = zip(*combined.values())
        return np.concatenate(values), np.concatenate(indices, axis=1)

    return score
