"""Prepare the private whole-pose CPU/CUDA operand layout from host arrays."""

from typing import NamedTuple

import numpy as np

from tmol_core._native import CpuPlan, HostOp
from tmol_core.array import check_int32
from tmol_core.scoring import (
    _cached_or_build_many,
    _freeze_array,
    channels,
    dunbrack,
    dunbrack_topology,
    hbond,
    ljlk,
    lk_ball,
    na_torsion,
    na_torsion_params as na,
    na_torsion_topology,
    plan,
    ref,
)
from tmol_core.scoring.score_function import (
    _normalized_movable_blocks_np,
    beta2016_weights,
    validate_offload,
)
from tmol_core.weak_identity_cache import WeakIdentityLRU

# Whole-pose scoring and live repacking repeatedly use the same coefficient
# tables. Bound retention to one active library subset and its live owners.
_DUNBRACK_TABLES = WeakIdentityLRU(capacity=1)
_PAIR_TABLES = WeakIdentityLRU(capacity=1)


class PreparedScore(NamedTuple):
    inputs: tuple
    terms: int
    flags: int
    reach: float
    precise: bool


def radial_tables(term, pbt):
    palette = term.palette_tables(pbt)
    derived = term.parameter_tables(term.parameter_sets(), palette, np)
    return term.tables(pbt, palette, derived)


def na_block_parameters(pbt):
    elems = {at.name: at.element for at in pbt.chem_db.atom_types}
    blocks = [na_torsion._block_type_params(bt, elems) for bt in pbt.active_block_types]
    return na.pack_na_block_parameters(blocks)


def na_parameter_state(database):
    p = na.prepare_na_torsion_parameters(database.scoring.na_torsion)
    tabs = tuple(p[n] for n in na.NA_NATIVE_PARAMETER_FIELDS)
    attrs = {n: np.float64(p[n]) for n in na.NA_SCALAR_ATTRIBUTE_FIELDS}
    return tabs, attrs


def na_topology(pose, packed, downstream):
    bti = np.asarray(pose.block_type_ind)
    if not np.any(packed["base"][bti[bti >= 0]] >= 0):
        return ()
    shp = pose.coords.shape
    if max(bti.size, shp[0] * shp[1]) > np.iinfo(np.int32).max:
        raise ValueError("native NA topology exceeds int32 indexing")
    topo = na_torsion_topology.prepare_na_torsion_topology(
        bti,
        *packed.values(),
        downstream(),
        np.asarray(pose.block_coord_offset),
        np.asarray(pose.inter_residue_connections),
        shp[1],
    )
    return tuple(a.astype(np.int32) if a.dtype.kind == "i" else a for a in topo)


def hbond_tables(pbt, db, hb, bonds, neighbor_reach):
    raw = hbond.native_hbond_parameters(db.chemical, db.scoring.hbond)
    pair, poly, glob = hbond.hbond_parameter_tables(raw)
    reach = max(neighbor_reach, abs(float(glob[0, 5])))
    return (hbond.hbond_tables(pbt, hb, bonds), pair, poly, glob), reach


def water_tables(pbt, gp, hb, lk, bonds):
    torsions = (
        np.asarray(getattr(gp, n), np.float32) for n in lk_ball.WATER_TORSION_FIELDS
    )
    water = lk_ball.native_water_gen_global_parameters(gp)
    pre = lk_ball.water_tables(pbt, hb, water, torsions, bonds)
    global_params = lk_ball.native_lk_ball_global_parameters(gp)
    return pre, lk_ball.lk_ball_tables(lk, bonds["bond_separation"], global_params)


def dunbrack_blocks(pbt, tables):
    make = dunbrack_topology.prepare_dunbrack_block
    blocks = [make(b, *tables.block_parameters) for b in pbt.active_block_types]
    return dunbrack_topology.pack_dunbrack_blocks(blocks)


def _dunbrack(host, pbt, ids, library, *additional):
    lookup = dunbrack_topology.scoring_library_indices(pbt.active_block_types, library)
    active = dunbrack_topology.active_scoring_libraries(lookup, ids, *additional)
    if not active:
        return ()
    return _cached_or_build_many(
        _DUNBRACK_TABLES,
        (pbt, library, host.lib),
        active,
        lambda: _dunbrack_inputs(host, pbt, library, active),
    )


def _dunbrack_inputs(host, pbt, library, active):
    tables = dunbrack.prepare_dunbrack_tables(
        library,
        lambda values: list(map(host.spline, values)),
        table_indices=active,
        include_sampling=False,
    )
    blocks = dunbrack_blocks(pbt, tables)
    raw = (*tables.scoring_db.values(), *blocks.values())
    inputs = tuple(
        (
            check_int32(a)
            if np.issubdtype(a.dtype, np.integer)
            else a.astype(np.float32, copy=False)
        )
        for a in raw
    )
    return (pbt.atom_downstream_of_conn, *inputs)


class _Term:
    @staticmethod
    def _registered_term_class(key):
        return _PREPARATIONS[key]

    def __init__(self, database, host):
        self.fit_spline_coefficients = host.spline
        self._init_preparations(database)
        self.set_options({})


_PREPARATIONS = {
    key: type(
        spec.preparation,
        (_Term, channels.preparation_class(spec.preparation)),
        {"_native": spec, "_term_key": key},
    )
    for key, spec in channels.NATIVE_SCORES.items()
    if spec.preparation
}


def _pair_tables(pbt, db, host):
    """Build the same pair potentials for fixed and sampled conformations."""
    return _cached_or_build_many(
        _PAIR_TABLES,
        (pbt, db, host.lib),
        (),
        lambda: _prepare_pair_tables(pbt, db, host),
    )


def _prepare_pair_tables(pbt, db, host):
    lj, el = (_PREPARATIONS[k](db, host) for k in channels.FUSED_PAIR_TERMS)
    radial = plan.fused_radial_tables(radial_tables(lj, pbt), radial_tables(el, pbt))
    reaches = dict(ljlk=lj.reach(), elec=el.reach())
    hbb, hb = hbond.prepare_hbond_palette(
        pbt.active_block_types, pbt.max_n_atoms, db.chemical, db.scoring.hbond
    )
    bonds = pbt.bond_topology
    hb_params, reaches["hbond"] = hbond_tables(
        pbt, db, hb, bonds, host.lib.tmol_cpu_hbond_reach_v1()
    )
    gp = db.scoring.ljlk.global_parameters
    lk = lk_ball.prepare_lk_ball_palette(pbt, hbb, ljlk.ljlk_palette_fields(pbt, db))
    reaches["lk_ball"] = gp.max_dis
    return radial, hb_params, water_tables(pbt, gp, hb, lk, bonds), reaches


def _reference_values(pbt, db):
    reference = ref.ReferenceEnergy()
    reference.setup_residue(db)
    return np.asarray(
        list(map(reference.block_type_value, pbt.active_block_types)), np.float32
    )


def _bonded_tables(pose, db, host, *, sampled=False):
    pbt, ids = pose.packed_block_types, pose.block_type_ind
    conns = pose.inter_residue_connections
    for key in ("cartbonded", "genbonded", "backbone_torsion", "disulfide", "metal"):
        t = _PREPARATIONS[key](db, host)
        include_empty = sampled and key != "backbone_torsion"
        if not include_empty and not t.applies_to_pose(pbt, ids):
            continue
        tabs = t.prepare_native(pbt)
        if key in ("cartbonded", "genbonded"):
            tabs = (pbt.atom_paths_from_conn, *tabs)
        elif key == "backbone_torsion":
            tabs = (pbt.atom_downstream_of_conn, *tabs)
        else:
            if not sampled and not t.active(ids, conns, tabs):
                continue
            if t.validate is not None:
                t.validate(ids, conns, tabs)
            tabs = t.native_inputs(
                tabs,
                connection_atoms=pbt.conn_atom,
                downstream=lambda: pbt.atom_downstream_of_conn,
            )
            if key == "disulfide" and not sampled:
                tabs = (tabs[1], tabs[0], tabs[2])
        yield plan.PLAN_BITS[key], tabs


def prepare_score(pose, db, host, *, offload=None, movable_blocks=None):
    """Prepare a weighted scorer, caching fixed-block interactions if requested."""
    validate_offload(offload)
    pbt, ids = pose.packed_block_types, pose.block_type_ind
    movable = _normalized_movable_blocks_np(
        pose, movable_blocks, collapse_all_movable=True
    )
    topo = pose.topology()
    radial, (tabs, *params), (pre, suf), reaches = _pair_tables(pbt, db, host)
    payloads = {plan.PLAN_LJLK_ELEC: radial}
    base = (
        *plan.rotamer_indices(topo),
        topo.connections,
        *hbond.hbond_base_inputs(tabs),
    )
    indices = host.stage(
        HostOp.HBOND_BASES, base, np.full((pose.coords.size // 3, 3), -1, np.int32)
    )
    # The plan header already carries the atom counts for both pair terms.
    payloads[plan.PLAN_HBOND] = (*tabs[1:], *params, indices)
    payloads[plan.PLAN_LK_BALL] = (*pre[1:], *suf)
    if tables := _dunbrack(host, pbt, ids, db.scoring.dunbrack):
        payloads[plan.PLAN_DUNBRACK] = tables
    na_arrays = na_topology(
        pose, na_block_parameters(pbt), lambda: pbt.atom_downstream_of_conn
    )
    if na_arrays:
        tabs, attrs = na_parameter_state(db)
        payloads[plan.PLAN_NA_TORSION] = (
            *na_arrays,
            *tabs,
            np.asarray(tuple(attrs.values()), dtype=pose.coords.dtype),
        )
    payloads.update(_bonded_tables(pose, db, host))
    offset = ref.reference_energies(ids, _reference_values(pbt, db))[1]
    keys = [
        key for key, bit in plan.PLAN_BITS.items() if bit in payloads or key == "ref"
    ]
    mask, reach, _ = plan.compute_plan_mask_and_reach(keys, reaches.get)
    preset = beta2016_weights()
    weights = np.zeros(plan.PLAN_WEIGHT_COUNT, np.float32)
    for key in keys:
        for name in channels.TERM_CHANNELS[key]:
            weights[plan.PLAN_WEIGHT_SLOT[name]] = preset.get(name, 0)

    def prepared(moving=None, frozen=None):
        head, tail, flags = plan.assemble_plan_operands(
            header=topo, term_mask=mask, movable=moving, ref=offset, payloads=payloads
        )
        if plan.use_native_metal(offload, ids.shape):
            flags |= plan.PLAN_ALLOW_METAL
        if frozen is not None:
            flags |= plan.PLAN_HAS_OFFSET
            head = (*head, frozen)
        # Plans borrow shared tables. Freeze only their views, leaving the
        # caller's coordinate and topology arrays untouched.
        inputs = (
            np.ascontiguousarray(pose.coords),
            weights,
            *(_freeze_array(np.ascontiguousarray(a).view()) for a in (*head, *tail)),
        )
        return PreparedScore(inputs, mask, flags, reach, False)

    whole = prepared()
    if movable is None:
        return whole
    # The receptor contribution stays constant as long as fixed atoms do.
    # Evaluate it once, sharing all term tables and one workspace at a time.
    with CpuPlan(host, whole) as score:
        total = score(whole.inputs[0])
    with CpuPlan(host, prepared(movable)) as score:
        frozen = total - score(whole.inputs[0])
    return prepared(movable, frozen)
