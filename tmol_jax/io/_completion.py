"""JAX canonical variant resolution, selection, metal/context/leaf/H completion, and metadata."""

from functools import partial
import logging
from operator import attrgetter

import attrs
import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import fits_int32
from tmol_core.io import (
    canonical_selection as _cs,
    context as _ctx,
    metal_detection as _md,
    missing_atoms as _ma,
)
from tmol_core.io.atom37 import canonical_atom_indices
from tmol_core.io.canonical import prepare_conjugations
from tmol_core.io.canonical_ordering import histidine_atom_indices
from tmol_jax._compilation import jit_without_autotuning as _jit
from tmol_jax._ffi import encode_i64 as _wide, stage
from . import _native

logger = logging.getLogger(__name__)
_S = jax.ShapeDtypeStruct
_block_layout = attrgetter(
    "block_coord_offset", "block_type_ind", "inter_residue_connections"
)
_hydrogen_indices = attrgetter("parent", "neigh", "n_neigh", "par_conn", "n_par_conn")


# ---- Native geometric hydrogen completion (custom_vjp with 1st & 2nd derivs) ----


@partial(jax.jit, static_argnames=("mode",))
def _stage(coords, distances, metadata, weights=None, directions=(), *, mode=0):
    xyz = _S(coords.shape, coords.dtype)
    outs = (xyz, _S(distances.shape, distances.dtype), xyz)[: mode + 1]
    args = (coords, *metadata[:9], distances, *metadata[9:])
    tail = (weights, *directions) if mode else ()
    return stage(args + tail, "tmol_hydrogen_completion", outs, mode)


@jax.custom_vjp
def _gradient(coords, distances, weights, metadata):
    return tuple(_stage(coords, distances, metadata, weights, mode=1))


_gradient.defvjp(
    lambda c, d, w, m: (_gradient(c, d, w, m), (c, d, w, m)),
    lambda s, dirs: (*_stage(s[0], s[1], s[3], s[2], dirs, mode=2), None),
)


@jax.custom_vjp
def complete_hydrogens(coords, distances, metadata):
    """Reorient eligible rebuilt H, retaining first and second reverse derivatives."""
    return _stage(coords, distances, metadata)[0]


complete_hydrogens.defvjp(
    lambda c, d, m: (complete_hydrogens(c, d, m), (c, d, m)),
    lambda s, w: (*_gradient(s[0], s[1], w, s[2]), None),
)


@partial(jax.jit, static_argnames=("tolerance",))
def retained_hydrogens(coords, types, missing, parents, distances, *, tolerance):
    ops = (coords, types, missing, parents, distances)
    ext = np.float64(tolerance).view(np.int64)
    return stage(
        ops, "tmol_hydrogen_completion", _S(missing.shape, np.bool_), 3, extent=ext
    )


def _palette_metadata(pbt, name, prepare):
    if (cached := getattr(pbt, name, None)) is None:
        cached = prepare(
            pbt.active_block_types, np.asarray(pbt.atom_is_hydrogen), pbt.max_n_atoms
        )
        object.__setattr__(pbt, name, cached)
    return cached


def _completion_info(pbt):
    return _palette_metadata(
        pbt, "_hydrogen_completion_metadata", _ma.prepare_h_completion_metadata
    )


def execution_metadata(pose, rebuilt):
    pbt, host = pose.packed_block_types, _completion_info(pose.packed_block_types)
    offsets, types, conns = _block_layout(pose)
    layout = (types, offsets, conns, pbt.conn_atoms, rebuilt, host.eligible)
    meta = (*layout, *map(_wide, _hydrogen_indices(host)))
    return jax.device_put((host.dist.astype(pose.coords.dtype), meta), pose.device)


def reorient_rebuilt_hydrogens(pose, rebuilt, coords):
    host = _completion_info(pose.packed_block_types)
    types = np.asarray(pose.block_type_ind)
    if not np.any(
        host.eligible[np.maximum(types, 0)] & (types >= 0)[..., None] & rebuilt
    ):
        return coords
    return complete_hydrogens(coords, *execution_metadata(pose, rebuilt))


def _iter_blocks(available, offsets):
    for p, row in enumerate(available):
        for r, mask in enumerate(row):
            s = offsets[p, r]
            yield p, r, mask, slice(s, s + len(mask))


def _missing_blocks(available, offsets, shape, *, coords=None):
    """Pad ragged atom masks, optionally unpacking the corresponding coordinates."""
    missing = np.ones(shape, bool)
    blocks = None if coords is None else np.zeros((*shape, 3), coords.dtype)
    if coords is not None:
        coords = np.asarray(coords)
    for p, r, mask, sl in _iter_blocks(available, offsets):
        missing[p, r, : len(mask)] = ~mask
        if blocks is not None:
            blocks[p, r, : len(mask)] = coords[p, sl]
    return missing, blocks


def apply_input_policy(pose, available, mode):
    _ma.validate_ligand_hydrogens(mode)
    pbt, types = pose.packed_block_types, np.asarray(pose.block_type_ind)
    gen, is_h = _palette_metadata(
        pbt,
        "_hydrogen_input_metadata",
        lambda blks, h, _: (
            np.asarray([bool(t.hydrogens_regenerated) for t in blks]),
            h,
        ),
    )
    if not np.any(gen[np.maximum(types, 0)] & (types >= 0)):
        return available
    retained = None
    if mode == "input":
        offs, shp = np.asarray(pose.block_coord_offset), (*types.shape, pbt.max_n_atoms)
        missing, bcoords = _missing_blocks(available, offs, shp, coords=pose.coords)
        key = (pose.coords.dtype, pose.device)
        cached = getattr(pbt, "_hydrogen_parent_execution", None)
        if cached is None or cached[0] != key:
            parents, dists = _ma.prepare_hydrogen_parents(
                pbt.active_block_types, is_h, pbt.max_n_atoms
            )
            cached = key, jax.device_put(
                (_wide(parents), dists.astype(bcoords.dtype)), pose.device
            )
            object.__setattr__(pbt, "_hydrogen_parent_execution", cached)
        args = jax.device_put(
            (bcoords, pose.block_type_ind, missing, *cached[1]), pose.device
        )
        retained = np.asarray(
            retained_hydrogens(*args, tolerance=_ma.BONDED_H_TOLERANCE)
        )

    def keep(p, r, mask):
        kind = types[p, r]
        regen = gen[kind] & is_h[kind, : len(mask)]
        if retained is not None:
            regen &= ~retained[p, r, : len(mask)]
        return mask & ~regen

    return [
        [keep(p, r, m) for r, m in enumerate(row)] for p, row in enumerate(available)
    ]


# ---- Metal virtual placement & palette growth ----


@_jit
def execute_metal_placement(coords, rows, offset_bytes, wide):
    parent = coords[rows[:, 0], rows[:, 2]]
    with jax.enable_x64(True):
        offsets = jax.lax.bitcast_convert_type(offset_bytes, jnp.float64)
        widened = (parent.astype(jnp.float64) + offsets).astype(coords.dtype)
        ordinary = parent + offsets.astype(coords.dtype)
    return coords.at[rows[:, 0], rows[:, 1]].set(
        jnp.where(wide[:, None], widened, ordinary)
    )


def prepare_metal_completion(pose, available, assignments, *, return_plan=False):
    def _ret(p, a, d):
        return (p, a, d) if return_plan else (p, a)

    if not assignments:
        return _ret(pose, available, None)
    pbt = pose.packed_block_types
    types, offs = map(np.asarray, (pose.block_type_ind, pose.block_coord_offset))
    missing, _ = _missing_blocks(available, offs, (*types.shape, pbt.max_n_atoms))
    blks = pbt.active_block_types
    places = list(_md.metal_virtual_placements(blks, types, missing, assignments))
    if not places:
        return _ret(pose, available, None)
    rows, shifts, wide = [], [], []
    updated = [[m.copy() for m in row] for row in available]
    for p, r, atom, metal, shift, widened in places:
        rows.append((p, offs[p, r] + atom, offs[p, r] + metal))
        shifts.append(shift)
        wide.append(widened)
        updated[p][r][atom] = True
    shifts = np.asarray(shifts, np.float64).view(np.uint8).reshape((-1, 3, 8))
    raw = (np.asarray(rows, np.int32), shifts, np.asarray(wide, bool))
    data = jax.device_put(raw, pose.device)
    placed = pose.replace(coords=execute_metal_placement(pose.coords, *data))
    return _ret(placed, updated, data)


def grow_palette(pbt, co, patches, metal_classes):
    from tmol_jax.chemical.restypes import _refined_from_raw
    from tmol_jax.pose.packed_block_types import PackedBlockTypes

    root = getattr(pbt, "_donor_patch_root", pbt)
    newest = getattr(root, "_donor_patch_newest", root)
    if newest.n_atoms.device != pbt.n_atoms.device:
        newest = pbt
    mset = set(metal_classes)
    if not patches and mset <= {t.io_equiv_class for t in pbt.active_block_types}:
        return pbt
    known = {p.name for p in newest.chem_db.variants}
    extra = tuple(p for p in patches if p.name not in known)
    if not extra and mset <= {t.io_equiv_class for t in newest.active_block_types}:
        return newest
    chem = newest.chem_db.with_variants_applied(extra)
    base_db = getattr(newest.chem_db, "_base_chem_db", newest.chem_db)
    object.__setattr__(chem, "_base_chem_db", base_db)
    existing = {t.name for t in newest.active_block_types}
    refined = tuple(newest.active_block_types) + tuple(
        _refined_from_raw(t) for t in chem.residues if t.name not in existing
    )
    with jax.default_device(pbt.n_atoms.device):
        expanded = PackedBlockTypes.from_restypes(chem, refined)
    object.__setattr__(expanded, "_donor_patch_root", root)
    object.__setattr__(root, "_donor_patch_newest", expanded)
    return expanded


# ---- Variant resolution & canonical selection ----


def _rows(cf, name, width, shape, endpoints):
    val = cf.get(name)
    src = np.asarray(() if val is None else val)
    if src.size and (src.dtype.kind not in "iu" or not fits_int32(src)):
        raise ValueError(f"{name} requires integer indices within the int32 range")
    vals = src.astype(np.int32).reshape(-1, width)
    if len(vals):
        if np.any((vals[:, 0] < 0) | (vals[:, 0] >= shape[0])):
            raise ValueError(f"{name}: pose index outside input")
        for col in endpoints:
            if np.any((vals[:, col] < 0) | (vals[:, col] >= shape[1])):
                raise ValueError(f"{name}: residue index outside input")
    return vals


def resolve_input_variants(co, pbt, cf, types, coords, present, bonds):
    dev = pbt.n_atoms.device
    disulfides = _rows(cf, "disulfides", 3, types.shape, (1, 2))
    declared, required = _md.declared_metal_sites(
        cf.get("metal_sites"), cf.get("metal_coordination")
    )

    def _resolve_his(obs, t, v, pres, hrows):
        h_idx = histidine_atom_indices(co.his_inds)
        args = (obs, t, v, _wide(hrows[0]), _wide(hrows[1]), pres, h_idx)
        vo, co_, po = _native.histidine_coordinates(*jax.device_put(args, dev))
        return np.asarray(vo), np.asarray(co_), np.asarray(po, dtype=bool)

    return _cs.resolve_canonical_variants_host(
        co,
        pbt,
        types,
        coords,
        present,
        disulfides=disulfides if "disulfides" in cf else None,
        find_additional_disulfides=cf.get("find_additional_disulfides", True),
        explicit_protonation=cf.get("protonation_variants"),
        declared_metal_sites=declared,
        required_metal_donors=required,
        find_additional_metal_coordination=cf.get(
            "find_additional_metal_coordination", True
        ),
        require_all_metal_donors=cf.get("require_all_metal_donors", False),
        extra_bonds=bonds,
        grow_palette=lambda cur, patches, mcls: grow_palette(cur, co, patches, mcls),
        resolve_histidine=_resolve_his,
    )[:-1]


def _conjugations(pbt, prepared):
    cached = getattr(pbt, "_canonical_conjugations", None)
    if cached is None or cached[0] is not prepared:
        cached = (prepared, prepare_conjugations(pbt.active_block_types))
        object.__setattr__(pbt, "_canonical_conjugations", cached)
    return cached[1]


def _cyclic_closures(cf, types, chains, coords, connection_atoms):
    cycles = _rows(cf, "cyclic_bonds", 3, types.shape, (1, 2))
    if cf.get("find_additional_cyclic_closures", True):
        ports = connection_atoms.astype(np.int32, copy=False)
        partners = _cs.canonical_cycles(
            types, chains, ports[:, 1], ports[:, 0], coords, cycles
        )
        p, r = np.nonzero(partners >= 0)
        if len(p):
            extra = np.stack((p, r, partners[p, r]), axis=1).astype(np.int32)
            cycles = np.concatenate((cycles, extra))
    return cycles


def select_and_connect(co, pbt, cf, types, chains, coords, present, gaps):
    from .pose_stack_construction import _canonical_metadata

    covalent_bonds = _rows(cf, "covalent_bonds", 5, types.shape, (1, 3))
    pbt, disulfides, variants, coords, present, assigns, mrows = resolve_input_variants(
        co, pbt, cf, types, coords, present, covalent_bonds
    )
    prepared, _ = _canonical_metadata(pbt, co)
    cycles = _cyclic_closures(
        cf, types, chains, coords, prepared.co_polymer_connection_atoms
    )
    metal_rows = np.concatenate(
        (mrows, _rows(cf, "metal_connections", 5, types.shape, (1, 3)))
    )
    selected, conns = _cs.select_and_wire_canonical_host(
        co,
        pbt.active_block_types,
        prepared,
        _conjugations(pbt, prepared),
        present=present,
        chains=chains,
        types=types,
        variants=variants,
        disulfides=disulfides,
        gaps=gaps,
        cycles=cycles,
        covalent_bonds=covalent_bonds,
        metal_rows=metal_rows,
        max_n_conn=pbt.max_n_conn,
        logger=logger,
    )
    return selected, conns, coords, present, pbt, assigns


# ---- Context-dependent & leaf-atom missing-atom completion ----


def _plan(b):
    steps = tuple(
        (int(s.atom), s.refs, s.dist, s.theta, s.phi + b.chosen.get(s.axis, 0.0))
        for s in b.steps
    )
    nodes = tuple((int(k), int(v)) for k, v in b.node_global.items())
    return int(b.pose), int(b.s), tuple(map(int, b.known_atoms)), nodes, steps


def _apply_plan(coords, plan, xp, *, in_place):
    pose, start, known, nodes, steps = plan
    local = {a: coords[pose, start + a] for a in known}
    for node, idx in nodes:
        local[node] = coords[pose, idx]
    for atom, refs, dist, theta, phi in steps:
        pt = _ctx.context_frame_xyz(local, refs, dist, theta, phi, xp)
        local[atom] = pt
        if in_place:
            coords[pose, start + atom] = pt
        else:
            coords = coords.at[pose, start + atom].set(pt)
    return coords


@partial(jax.jit, static_argnames=("plans",))
def execute_context_plan(coords, plans):
    for plan in plans:
        coords = _apply_plan(coords, plan, jnp, in_place=False)
    return coords


def prepare_context_completion(pose, missing, targets, *, heavy_only=True):
    pbt = pose.packed_block_types
    chost, plans = np.array(pose.coords, copy=True), []

    def place(build):
        plan = _plan(build)
        plans.append(plan)
        _apply_plan(chost, plan, np, in_place=True)
        return {
            a: chost[build.pose, build.s + a].astype(np.float64) for a in build.built
        }

    hd = getattr(pbt, "_host_data", None)
    conn_atoms = np.asarray(pbt.conn_atoms) if hd is None else hd.conn_atom
    chem = (pbt.active_block_types, pbt.chem_db.atom_types, conn_atoms)
    masks = (np.asarray(missing), np.asarray(targets))
    layout = tuple(map(np.asarray, _block_layout(pose)))
    built = _ctx.build_missing_by_context(
        *chem, chost.astype(np.float64, copy=False), *masks, *layout, place, heavy_only
    )
    out = jax.device_put(chost, pose.coords.device) if plans else pose.coords
    return out, built, tuple(plans)


def leaf_icoor_and_downstream(pbt):
    def prepare(blocks, hydrogen, max_atoms):
        from tmol_jax.score._native import atom_downstream_of_conn

        meta = _ma.prepare_leaf_icoor_metadata(blocks, hydrogen, max_atoms)
        return meta, np.asarray(atom_downstream_of_conn(pbt))

    return _palette_metadata(pbt, "_leaf_icoor_and_downstream", prepare)


def leaf_execution_metadata(pose, missing, flat_missing):
    pbt, dt = pose.packed_block_types, pose.coords.dtype
    info, downstream = leaf_icoor_and_downstream(pbt)
    geom = (
        info.anc_uaids,
        info.geom.astype(dt),
        info.anc_uaids_backup,
        info.geom_backup.astype(dt),
    )
    return (missing, flat_missing, *_block_layout(pose), pbt.n_atoms, downstream, *geom)


def _device_leaf_metadata(pose, missing, flat_missing, device):
    return jax.device_put(leaf_execution_metadata(pose, missing, flat_missing), device)


def _iterative_leaf_and_context_pass(
    pose, available, offsets, missing, pending, coords, plans
):
    def unresolved(x):
        return np.isnan(np.asarray(x)).any(axis=-1)

    still, plist = unresolved(coords), list(plans)
    while (targets := still & ~pending).any():
        iter_miss = np.zeros_like(missing)
        for p, r, mask, sl in _iter_blocks(available, offsets):
            iter_miss[p, r, : len(mask)] = targets[p, sl]
        nxt = _native.generate_leaf_atoms(
            coords, _device_leaf_metadata(pose, iter_miss, still, pose.device)
        )
        nmiss = unresolved(nxt)
        if np.array_equal(nmiss, still):
            nxt, _, extra = prepare_context_completion(
                pose.replace(coords=nxt), still, targets, heavy_only=False
            )
            plist.extend(extra)
            nmiss = unresolved(nxt)
            if np.array_equal(nmiss, still):
                return nxt, tuple(plist)
        coords, still = nxt, nmiss
    return coords, tuple(plist)


def complete_missing_atoms(
    pose, available, flags, *, build_context=False, return_plan=False, packer_atoms=None
):
    if all(mask.all() for row in available for mask in row):
        return (pose, ()) if return_plan else pose
    plans, pbt = (), pose.packed_block_types
    missing = np.zeros((*pose.block_type_ind.shape, pbt.max_n_atoms), bool)
    flat_miss = np.zeros(pose.coords.shape[:2], bool)
    reserved = np.zeros_like(flat_miss)
    targets = np.zeros_like(flat_miss) if build_context else None
    offs, types = map(np.asarray, (pose.block_coord_offset, pose.block_type_ind))
    for p, r, mask, sl in _iter_blocks(available, offs):
        absent, kind = ~mask, types[p, r]
        missing[p, r, : len(mask)] = flat_miss[p, sl] = absent
        blk = pbt.active_block_types[kind]
        if packer_atoms is not None:
            reserved[p, sl] = absent & packer_atoms(blk)
        if build_context:
            # Ordinary leaves (including terminal O/OXT) use the same internal
            # coordinates as differentiable replay. Conformers can supply a frame.
            elig = ~blk.leaf_atom_ann.buildable(mask)
            if flags.has_conformer_frames:
                elig |= flags.conformer_atoms[kind, : len(mask)]
            targets[p, sl] = absent & elig & ~reserved[p, sl]
    has_res = reserved.any()
    if has_res:
        res_dev = jax.device_put(reserved, pose.device)[..., None]
        pose = pose.replace(coords=jnp.where(res_dev, jnp.nan, pose.coords))
    if build_context and targets.any():
        coords, built, plans = prepare_context_completion(pose, flat_miss, targets)
        pose = pose.replace(coords=coords)
        flat_miss &= ~built
        for p, r, mask, sl in _iter_blocks(available, offs):
            missing[p, r, : len(mask)] &= ~built[p, sl]
        if not flat_miss.any():
            return (pose, plans) if return_plan else pose
    pending = reserved.copy() if has_res else reserved
    if has_res:
        for p, r, mask, sl in _iter_blocks(available, offs):
            if not (loc_res := reserved[p, sl]).any():
                continue
            loc_leaf = pbt.active_block_types[types[p, r]].leaf_atom_ann.buildable(mask)
            if np.any(loc_res & ~loc_leaf):
                pending[p, sl] |= missing[p, r, : len(mask)] & loc_leaf
            missing[p, r, : len(mask)] &= ~loc_res | loc_leaf
    coords = _native.generate_leaf_atoms(
        pose.coords, _device_leaf_metadata(pose, missing, flat_miss, pose.device)
    )
    coords, plans = _iterative_leaf_and_context_pass(
        pose, available, offs, missing, pending, coords, plans
    )
    coords = reorient_rebuilt_hydrogens(pose, missing, coords)
    host = np.asarray(coords)
    if not (np.isfinite(host).all(-1) | (pending & np.isnan(host).all(-1))).all():
        raise ValueError(
            "missing atoms could not be reconstructed from available chemical frames"
        )
    res = pose.replace(coords=coords)
    return (res, plans) if return_plan else res


# ---- Metadata transport ----


@attrs.frozen
class CanonicalReplay:
    metal: tuple | None
    context: tuple
    methyl_perms: dict


def canonical_atom_mappings(pose, mapping, methyl_perms):
    types, offs = map(np.asarray, (pose.block_type_ind, pose.block_coord_offset))
    can, packed = canonical_atom_indices(types, offs, mapping, methyl_perms)
    data = {"can_atom_mapping": can.T, "ps_atom_mapping": packed[[0, 3]].T}
    return jax.device_put(data, pose.device)


def canonical_construction_result(
    pose,
    mapping,
    chains,
    real,
    missing,
    *,
    return_chain_ind,
    return_atom_mapping,
    return_block_has_missing_atoms,
):
    details = {}
    if return_block_has_missing_atoms:
        details["block_has_missing_atoms"] = jax.device_put(missing, pose.device)
    if return_chain_ind:
        # Compaction removes columns that are padding in every input pose.
        ids = np.where(real, chains, -1)[:, : pose.max_n_blocks].astype(np.int32)
        details["chain_ind"] = jax.device_put(ids, pose.device)
    if return_atom_mapping:
        perms = pose._canonical_replay.methyl_perms
        details.update(canonical_atom_mappings(pose, mapping, perms))
    return (pose, details) if details else pose


def canonical_metadata_for_pose(
    pose, canonical, order, rows, atom_indices, authors, methyl_perms=None
):
    width = pose.max_n_blocks
    labels = np.full((pose.n_poses, width), "", object)
    for p, row in enumerate(authors):
        labels[p, : len(row)] = [str(x) for x in row]
    info = attrs.evolve(pose.pdb_info, chain_labels=labels)
    for field, key in (
        ("residue_insertion_codes", "res_ins_codes"),
        ("metal_origins", "metal_origins"),
        ("residue_annotations", "residue_annotations"),
    ):
        if (src := canonical.get(key)) is not None:
            src = np.asarray(src)
            if src.shape != order.shape:
                raise ValueError(f"{key} must have the canonical residue shape")
            vals = np.take_along_axis(src, order, axis=1)[:, :width].copy()
            setattr(info, field, vals)
    offs, cols = np.asarray(pose.block_coord_offset), {}
    for field in ("atom_occupancy", "atom_b_factor"):
        if (src := canonical.get(field)) is None:
            continue
        src = np.asarray(src)
        if src.ndim != 3 or src.shape[:2] != order.shape:
            raise ValueError(f"{field} must have the canonical atom shape")
        target = getattr(info, field).copy()
        for p, row in enumerate(rows):
            for b, kind in enumerate(row):
                # Permuted blocks have their own columns. Others share by type.
                key = (p, b) if methyl_perms and (p, b) in methyl_perms else kind
                if key not in cols:
                    mp = atom_indices[kind]
                    if isinstance(key, tuple):
                        mp = mp[methyl_perms[key]]
                    atoms = np.flatnonzero(mp >= 0)
                    cols[key] = atoms, mp[atoms]
                atoms, idx = cols[key]
                target[p, offs[p, b] + atoms] = src[p, order[p, b], idx]
        setattr(info, field, target)
    return info
