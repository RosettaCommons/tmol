"""JAX canonical variant resolution, selection, metal/context/leaf/H completion, and metadata."""

from functools import partial
import logging
import math

import attrs
import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.cache import AnnotationKey
from tmol_core.chemical import NEUTRAL_TERMINUS_VAR_BASE
from tmol_core.io.canonical import (
    _create_bt_to_canonical_atom_mapping,
    candidate_score_thresholds,
    prepare_conjugations,
)
from tmol_core.io.canonical_ordering import histidine_atom_indices
from tmol_core.io.canonical_selection import (
    canonical_atom_termini,
    canonical_chain_endings,
    canonical_cycles,
    canonical_variants,
    canonical_wiring,
    select_canonical_candidates,
)
from tmol_core.io.connections import (
    prepare_covalent_connections,
    prepare_metal_connections,
)
from tmol_core.io.context import build_missing_by_context
from tmol_core.io.disulfides import prepare_disulfide_search, resolve_disulfides
from tmol_core.io.metal_detection import (
    _donor_patches,
    _metal_connection_rows,
    declared_metal_sites,
    find_metal_geometries,
    hydrogens_facing_metals_swaps,
    metal_virtual_placements,
)
from tmol_core.io.missing_atoms import (
    BONDED_H_TOLERANCE,
    prepare_h_completion_metadata,
    prepare_hydrogen_parents,
    prepare_leaf_atom_flags,
    prepare_leaf_icoor_metadata,
    validate_ligand_hydrogens,
)
from tmol_core.io.protonation import (
    neutral_terminus_patches,
    select_protonation_variants_host,
)
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._ffi import encode_i64 as _wide, stage
from . import _native

logger = logging.getLogger(__name__)
_S = jax.ShapeDtypeStruct


# ---- Native geometric hydrogen completion (custom_vjp with 1st & 2nd derivs) ----


@partial(jax.jit, static_argnames=("mode",))
def _stage(coords, distances, metadata, weights=None, directions=(), *, mode=0):
    outputs = (
        _S(coords.shape, coords.dtype),
        _S(distances.shape, distances.dtype),
        _S(coords.shape, coords.dtype),
    )[: mode + 1]
    args = (coords, *metadata[:9], distances, *metadata[9:])
    return stage(
        args + ((weights, *directions) if mode else ()),
        "tmol_hydrogen_completion",
        outputs,
        mode,
    )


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
    return stage(
        (coords, types, missing, parents, distances),
        "tmol_hydrogen_completion",
        _S(missing.shape, np.bool_),
        3,
        extent=np.float64(tolerance).view(np.int64),
    )


def _completion_info(pbt):
    cached = getattr(pbt, "_hydrogen_completion_metadata", None)
    if cached is None:
        cached = prepare_h_completion_metadata(
            pbt.active_block_types, np.asarray(pbt.atom_is_hydrogen), pbt.max_n_atoms
        )
        object.__setattr__(pbt, "_hydrogen_completion_metadata", cached)
    return cached


def execution_metadata(pose, rebuilt):
    pbt = pose.packed_block_types
    host = _completion_info(pbt)
    metadata = (
        pose.block_type_ind,
        pose.block_coord_offset,
        pose.inter_residue_connections,
        pbt.conn_atoms,
        rebuilt,
        host.eligible,
        *(
            _wide(getattr(host, f))
            for f in ("parent", "neigh", "n_neigh", "par_conn", "n_par_conn")
        ),
    )
    return jax.device_put((host.dist.astype(pose.coords.dtype), metadata), pose.device)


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


def apply_input_policy(pose, available, mode):
    validate_ligand_hydrogens(mode)
    pbt = pose.packed_block_types
    cached = getattr(pbt, "_hydrogen_input_metadata", None)
    if cached is None:
        cached = (
            np.asarray([bool(t.hydrogens_regenerated) for t in pbt.active_block_types]),
            np.asarray(pbt.atom_is_hydrogen),
        )
        object.__setattr__(pbt, "_hydrogen_input_metadata", cached)
    generated, is_h = cached
    types = np.asarray(pose.block_type_ind)
    if not np.any(generated[np.maximum(types, 0)] & (types >= 0)):
        return available
    offsets, shape = np.asarray(pose.block_coord_offset), (
        *types.shape,
        pbt.max_n_atoms,
    )
    missing = np.ones(shape, bool)
    block_coords = np.zeros((*shape, 3), pose.coords.dtype)
    coords = np.asarray(pose.coords)
    for p, r, mask, sl in _iter_blocks(available, offsets):
        missing[p, r, : len(mask)] = ~mask
        block_coords[p, r, : len(mask)] = coords[p, sl]
    retained = np.zeros(shape, bool)
    if mode == "input":
        key = (pose.coords.dtype, pose.device)
        cached = getattr(pbt, "_hydrogen_parent_execution", None)
        if cached is None or cached[0] != key:
            parents, dists = prepare_hydrogen_parents(
                pbt.active_block_types, is_h, pbt.max_n_atoms
            )
            cached = (
                key,
                jax.device_put(
                    (_wide(parents), dists.astype(coords.dtype)), pose.device
                ),
            )
            object.__setattr__(pbt, "_hydrogen_parent_execution", cached)
        args = jax.device_put(
            (block_coords, pose.block_type_ind, missing, *cached[1]), pose.device
        )
        retained = np.asarray(retained_hydrogens(*args, tolerance=BONDED_H_TOLERANCE))
    return [
        [
            mask
            & ~(
                generated[types[p, r]]
                & is_h[types[p, r], : len(mask)]
                & ~retained[p, r, : len(mask)]
            )
            for r, mask in enumerate(row)
        ]
        for p, row in enumerate(available)
    ]


# ---- Metal virtual placement & palette growth ----


@jit_without_autotuning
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
    if not assignments:
        return (pose, available, None) if return_plan else (pose, available)
    pbt = pose.packed_block_types
    types, offsets = map(np.asarray, (pose.block_type_ind, pose.block_coord_offset))
    missing = np.ones((*types.shape, pbt.max_n_atoms), bool)
    for p, row in enumerate(available):
        for r, mask in enumerate(row):
            missing[p, r, : len(mask)] = ~mask
    placements = list(
        metal_virtual_placements(pbt.active_block_types, types, missing, assignments)
    )
    if not placements:
        return (pose, available, None) if return_plan else (pose, available)
    rows, shifts, wide = [], [], []
    updated = [[mask.copy() for mask in row] for row in available]
    for p, r, atom, metal, shift, widened in placements:
        rows.append((p, offsets[p, r] + atom, offsets[p, r] + metal))
        shifts.append(shift)
        wide.append(widened)
        updated[p][r][atom] = True
    shifts = np.asarray(shifts, np.float64)
    data = jax.device_put(
        (
            np.asarray(rows, np.int32),
            shifts.view(np.uint8).reshape((-1, 3, 8)),
            np.asarray(wide, bool),
        ),
        pose.device,
    )
    result = pose.replace(coords=execute_metal_placement(pose.coords, *data))
    return (result, updated, data) if return_plan else (result, updated)


def grow_palette(pbt, co, patches, metal_classes):
    from tmol_jax.chemical.restypes import _refined_from_raw
    from tmol_jax.pose.packed_block_types import PackedBlockTypes

    active_classes = {t.io_equiv_class for t in pbt.active_block_types}
    known = {patch.name for patch in pbt.chem_db.variants}
    extra = tuple(patch for patch in patches if patch.name not in known)
    if not extra and set(metal_classes) <= active_classes:
        return pbt
    key = AnnotationKey.from_sources(
        co,
        pbt.chem_db,
        *pbt.active_block_types,
        settings=(
            tuple(p.name for p in extra),
            tuple(sorted(metal_classes)),
            pbt.n_atoms.device,
        ),
    )
    cached = getattr(pbt, "_canonical_grown_palette", None)
    if cached is not None and cached[0].matches(key):
        return cached[1]
    chemistry = pbt.chem_db.with_variants_applied(extra)
    object.__setattr__(
        chemistry, "_base_chem_db", getattr(pbt.chem_db, "_base_chem_db", pbt.chem_db)
    )
    with jax.default_device(pbt.n_atoms.device):
        expanded = PackedBlockTypes.from_restypes(
            chemistry, tuple(_refined_from_raw(t) for t in chemistry.residues)
        )
    object.__setattr__(pbt, "_canonical_grown_palette", (key, expanded))
    return expanded


# ---- Variant resolution & canonical selection ----


def _rows(cf, name, width, shape, endpoints):
    value = cf.get(name)
    source = np.asarray(() if value is None else value)
    if source.size and (
        source.dtype.kind not in "iu"
        or np.any(source > np.iinfo(np.int32).max)
        or (source.dtype.kind == "i" and np.any(source < np.iinfo(np.int32).min))
    ):
        raise ValueError(f"{name} requires integer indices within the int32 range")
    values = source.astype(np.int32).reshape(-1, width)
    if len(values):
        p = values[:, 0]
        if np.any((p < 0) | (p >= shape[0])):
            raise ValueError(f"{name}: pose index outside input")
        for col in endpoints:
            if np.any((values[:, col] < 0) | (values[:, col] >= shape[1])):
                raise ValueError(f"{name}: residue index outside input")
    return values


def resolve_input_variants(co, pbt, cf, types, coords, present, bonds):
    device = pbt.n_atoms.device
    disulfides = _rows(cf, "disulfides", 3, types.shape, (1, 2))
    plan = prepare_disulfide_search(
        co.cys_inds.cys_co_aa_inds,
        types,
        disulfides if "disulfides" in cf else None,
        cf.get("find_additional_disulfides", True),
        sg_atoms=co.cys_inds.sg_atoms_for_co_cys,
    )
    observed = np.where(present[..., None], coords, np.nan)
    disulfides, variants = resolve_disulfides(
        plan, observed, co.cys_inds.sg_atom_for_co_cys
    )
    disulfides = disulfides.astype(np.int32)
    explicit = cf.get("protonation_variants")
    if explicit is not None:
        pbt = grow_palette(
            pbt,
            co,
            neutral_terminus_patches(co, pbt.chem_db, types, np.asarray(explicit)),
            set(),
        )
    declared, required = declared_metal_sites(
        cf.get("metal_sites"), cf.get("metal_coordination")
    )
    metal_variants, assignments = find_metal_geometries(
        co,
        pbt.chem_db,
        types,
        observed,
        excluded_donor_residues=variants != 0,
        declared_sites=declared,
        required_donors=required,
        find_additional=cf.get("find_additional_metal_coordination", True),
        require_all_donors=cf.get("require_all_metal_donors", False),
    )
    variants = np.where(metal_variants != 0, metal_variants, variants)
    swaps = hydrogens_facing_metals_swaps(co, pbt.chem_db, types, observed, assignments)
    if swaps:
        observed, present = observed.copy(), present.copy()
        for pose, res, a, b in swaps:
            observed[pose, res, [a, b]] = observed[pose, res, [b, a]]
            present[pose, res, [a, b]] = present[pose, res, [b, a]]
    his_rows = np.nonzero(np.isin(types, co.his_inds.his_co_aa_inds))
    if len(his_rows[0]):
        variants, observed, present = _native.histidine_coordinates(
            *jax.device_put(
                (
                    observed,
                    types,
                    variants,
                    _wide(his_rows[0]),
                    _wide(his_rows[1]),
                    present,
                    histidine_atom_indices(co.his_inds),
                ),
                device,
            )
        )
    variants = select_protonation_variants_host(
        co,
        pbt.chem_db,
        types,
        np.asarray(variants),
        np.asarray(present),
        metal_assignments=assignments,
        extra_bonds=bonds,
    )
    if explicit is not None:
        explicit = np.asarray(explicit, np.int32).copy()
        explicit[disulfides[:, 0], disulfides[:, 1]] = -1
        explicit[disulfides[:, 0], disulfides[:, 2]] = -1
        variants = np.where(explicit >= 0, explicit, variants)
    patches = _donor_patches(
        co, pbt.chem_db, types, assignments
    ) + neutral_terminus_patches(co, pbt.chem_db, types, np.asarray(variants))
    metal_classes = {
        co.restype_io_equiv_classes[types[p, r]] for (p, r), _ in assignments
    }
    pbt = grow_palette(pbt, co, patches, metal_classes)
    return (
        pbt,
        disulfides,
        variants,
        observed,
        present,
        assignments,
        np.asarray(_metal_connection_rows(assignments), np.int32).reshape(-1, 5),
    )


def _execution_metadata(pbt, prepared):
    cached = getattr(pbt, "_canonical_execution_metadata", None)
    if cached is not None and cached[0] is prepared:
        return cached[1:]
    types = pbt.active_block_types
    arrays = (
        (
            prepared.var_combo_candidate_bt_index.astype(np.int32),
            prepared.var_combo_is_real_candidate,
            prepared.bt_canonical_atom_is_absent,
            prepared.bt_non_term_patch_added_canonical_atom_is_present,
            prepared.bt_is_non_default_terminus,
        ),
        prepared.co_equiv_class_is_polymeric,
        prepared.co_polymer_connection_atoms.astype(np.int32),
        prepared.co_polymer_connection_atoms[:, 1].astype(np.int32),
        prepared.co_polymer_connection_atoms[:, 0].astype(np.int32),
        np.array([bt.up_connection_ind for bt in types], np.int32),
        np.array([bt.down_connection_ind for bt in types], np.int32),
        np.array([bt.connection_to_cidx.get("dslf", -1) for bt in types], np.int32),
    )
    conjugations = prepare_conjugations(types)
    object.__setattr__(
        pbt, "_canonical_execution_metadata", (prepared, arrays, conjugations)
    )
    return arrays, conjugations


def select_and_connect(co, pbt, cf, types, chains, coords, present, gaps):
    from .pose_stack_construction import _canonical_metadata

    bonds = _rows(cf, "covalent_bonds", 5, types.shape, (1, 3))
    pbt, disulfides, variants, coords, present, assignments, metal_rows = (
        resolve_input_variants(co, pbt, cf, types, coords, present, bonds)
    )
    coords_np = np.asarray(coords)
    present_np = np.asarray(present, dtype=bool)
    variants_np = np.asarray(variants, dtype=np.int32)
    disulfides_np = np.asarray(disulfides, dtype=np.int32)
    prepared, _ = _canonical_metadata(pbt, co)
    (
        metadata,
        class_polymeric,
        class_ports,
        class_up,
        class_down,
        up,
        down,
        dslf,
    ), conjugations = _execution_metadata(pbt, prepared)
    real = types >= 0
    cycles = _rows(cf, "cyclic_bonds", 3, types.shape, (1, 2))
    explicit_ports = np.zeros((*types.shape, 2), bool)
    if len(bonds):
        for col in (1, 3):
            p, r, a = bonds[:, 0], bonds[:, col], bonds[:, col + 1]
            if np.any(~real[p, r]) or np.any((a < 0) | (a >= present_np.shape[2])):
                raise ValueError("covalent_bonds must refer to real canonical atoms")
            ports = prepared.co_polymer_connection_atoms[types[p, r]]
            rows, sides = np.nonzero(a[:, None] == ports)
            explicit_ports[p[rows], r[rows], sides] = True
    if cf.get("find_additional_cyclic_closures", True):
        partners = canonical_cycles(
            types, chains, class_up, class_down, coords_np, cycles
        )
        p, r = np.nonzero(partners >= 0)
        if len(p):
            cycles = np.concatenate(
                (cycles, np.stack((p, r, partners[p, r]), axis=1).astype(np.int32))
            )
    termini, first, last, polymeric = canonical_chain_endings(
        chains, types, gaps, real, class_polymeric, class_ports, cycles, explicit_ports
    )
    termini = canonical_atom_termini(
        present_np,
        types,
        variants_np,
        termini,
        gaps & polymeric[..., None],
        real,
        *metadata[:3],
    )
    variants_np = canonical_variants(
        types, variants_np, termini, metadata[1], NEUTRAL_TERMINUS_VAR_BASE
    )
    selected, scores, _ = select_canonical_candidates(
        present_np, real, types, termini, variants_np, *metadata
    )
    warning, failure = candidate_score_thresholds(co.max_n_canonical_atoms)
    failed = real & ((selected < 0) | (scores >= failure))
    if failed.any():
        rows = [
            (int(p), int(r), co.restype_io_equiv_classes[types[p, r]])
            for p, r in zip(*np.nonzero(failed))
        ]
        raise ValueError(
            f"no acceptable chemical variant for canonical residues {rows}"
        )
    if np.any(real & (scores >= warning)):
        logger.warning(
            "canonical input contains atoms absent from the best available chemical variant at %s",
            np.argwhere(real & (scores >= warning)).tolist(),
        )
    covalent = prepare_covalent_connections(
        co, pbt.active_block_types, conjugations, selected, bonds
    )
    metal = prepare_metal_connections(
        co,
        pbt.active_block_types,
        conjugations,
        covalent.block_types,
        np.concatenate(
            (metal_rows, _rows(cf, "metal_connections", 5, types.shape, (1, 3)))
        ),
    )
    for message in (*covalent.warnings, *metal.warnings):
        logger.warning(message)
    selected = metal.block_types.astype(np.int32)
    edges = np.asarray(covalent.connections + metal.connections, np.int32).reshape(
        -1, 5
    )
    connections, status = canonical_wiring(
        selected,
        polymeric,
        first,
        last,
        gaps,
        up,
        down,
        dslf,
        disulfides_np,
        cycles,
        edges,
        pbt.max_n_conn,
    )
    if np.any(status):
        raise ValueError(
            f"invalid canonical connection topology (per-pose status {status.tolist()})"
        )
    return selected, connections, coords_np, present_np, pbt, assignments


# ---- Context-dependent & leaf-atom missing-atom completion ----


def _plan(build):
    return (
        int(build.pose),
        int(build.s),
        tuple(map(int, build.known_atoms)),
        tuple((int(k), int(v)) for k, v in build.node_global.items()),
        tuple(
            (
                int(step.atom),
                step.refs,
                step.dist,
                step.theta,
                step.phi + build.chosen.get(step.axis, 0.0),
            )
            for step in build.steps
        ),
    )


def _apply_plan(coords, plan, xp, *, in_place):
    pose, start, known, nodes, steps = plan
    dtype = coords.dtype
    eps = xp.asarray(1e-24, dtype)

    def norm(v):
        return v / xp.sqrt(xp.maximum(xp.sum(v * v), eps))

    local = {a: coords[pose, start + a] for a in known}
    for node, idx in nodes:
        local[node] = coords[pose, idx]
    eye = xp.eye(3, dtype=dtype)

    def resolve(ref):
        if not isinstance(ref, tuple):
            return local[ref]
        kind, origin, through = ref
        point = local[origin]
        if kind == "perp" and through is not None:
            axis = norm(local[through] - point)
            return point + xp.cross(axis, eye[xp.argmin(xp.abs(axis))])
        return point + eye[0 if kind == "perp" else 1]

    for atom, refs, dist, theta, phi in steps:
        a, b, c = map(resolve, refs)
        bc = norm(c - b)
        n = norm(xp.cross(b - a, bc))
        m = xp.cross(n, bc)
        pt = c + xp.asarray(dist, dtype) * (
            xp.asarray(-math.cos(theta), dtype) * bc
            + xp.asarray(math.sin(theta) * math.cos(phi), dtype) * m
            + xp.asarray(math.sin(theta) * math.sin(phi), dtype) * n
        )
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
    coords_host, plans = np.array(pose.coords, copy=True), []

    def place(build):
        plan = _plan(build)
        plans.append(plan)
        _apply_plan(coords_host, plan, np, in_place=True)
        return {
            a: coords_host[build.pose, build.s + a].astype(np.float64)
            for a in build.built
        }

    conn_atoms = (
        pbt._host_data.conn_atom
        if getattr(pbt, "_host_data", None) is not None
        else np.asarray(pbt.conn_atoms)
    )
    built = build_missing_by_context(
        pbt.active_block_types,
        pbt.chem_db.atom_types,
        conn_atoms,
        coords_host.astype(np.float64, copy=False),
        np.asarray(missing),
        np.asarray(targets),
        np.asarray(pose.block_coord_offset),
        np.asarray(pose.block_type_ind),
        np.asarray(pose.inter_residue_connections),
        place,
        heavy_only,
    )
    out = (
        pose.coords
        if not plans
        else jax.device_put(coords_host, device=pose.coords.device)
    )
    return out, built, tuple(plans)


def leaf_icoor_and_downstream(pbt):
    cached = getattr(pbt, "_leaf_icoor_and_downstream", None)
    if cached is None:
        from tmol_jax.score._native import atom_downstream_of_conn

        info = prepare_leaf_icoor_metadata(
            pbt.active_block_types, np.asarray(pbt.atom_is_hydrogen), pbt.max_n_atoms
        )
        cached = (info, np.asarray(atom_downstream_of_conn(pbt)))
        object.__setattr__(pbt, "_leaf_icoor_and_downstream", cached)
    return cached


def leaf_execution_metadata(pose, missing, flat_missing):
    pbt, dtype = pose.packed_block_types, pose.coords.dtype
    info, downstream = leaf_icoor_and_downstream(pbt)
    return (
        missing,
        flat_missing,
        pose.block_coord_offset,
        pose.block_type_ind,
        pose.inter_residue_connections,
        pbt.n_atoms,
        downstream,
        info.anc_uaids,
        info.geom.astype(dtype),
        info.anc_uaids_backup,
        info.geom_backup.astype(dtype),
    )


def _iterative_leaf_and_context_pass(
    pose, available, offsets, missing, pending, coords, plans
):
    still = np.isnan(np.asarray(coords)).any(axis=-1)
    if not (still & ~pending).any():
        return coords, plans
    plans_list = list(plans)
    while (still & ~pending).any():
        iter_missing = np.zeros_like(missing)
        for p, r, mask, sl in _iter_blocks(available, offsets):
            iter_missing[p, r, : len(mask)] = still[p, sl] & ~pending[p, sl]
        next_coords = _native.generate_leaf_atoms(
            coords,
            jax.device_put(
                leaf_execution_metadata(pose, iter_missing, still), pose.device
            ),
        )
        next_missing = np.isnan(np.asarray(next_coords)).any(axis=-1)
        if np.array_equal(next_missing, still):
            next_coords, _, extra = prepare_context_completion(
                pose.replace(coords=next_coords),
                still,
                still & ~pending,
                heavy_only=False,
            )
            plans_list.extend(extra)
            next_missing = np.isnan(np.asarray(next_coords)).any(axis=-1)
            if np.array_equal(next_missing, still):
                return next_coords, tuple(plans_list)
        coords, still = next_coords, next_missing
    return coords, tuple(plans_list)


def complete_missing_atoms(
    pose, available, *, build_context=False, return_plan=False, packer_atoms=None
):
    if all(mask.all() for row in available for mask in row):
        return (pose, ()) if return_plan else pose
    plans, pbt = (), pose.packed_block_types
    missing = np.zeros((*pose.block_type_ind.shape, pbt.max_n_atoms), bool)
    flat_missing = np.zeros(pose.coords.shape[:2], bool)
    reserved = np.zeros_like(flat_missing)
    offsets, types = np.asarray(pose.block_coord_offset), np.asarray(
        pose.block_type_ind
    )
    for p, r, mask, sl in _iter_blocks(available, offsets):
        missing[p, r, : len(mask)] = flat_missing[p, sl] = ~mask
        if packer_atoms is not None:
            reserved[p, sl] = ~mask & packer_atoms(pbt.active_block_types[types[p, r]])
    if reserved.any():
        pose = pose.replace(
            coords=jnp.where(
                jax.device_put(reserved, pose.device)[..., None], jnp.nan, pose.coords
            )
        )
    if build_context:
        coords, built, plans = prepare_context_completion(
            pose, flat_missing, flat_missing & ~reserved
        )
        pose = pose.replace(coords=coords)
        flat_missing &= ~built
        for p, r, mask, sl in _iter_blocks(available, offsets):
            missing[p, r, : len(mask)] &= ~built[p, sl]
        if not flat_missing.any():
            return (pose, plans) if return_plan else pose
    pending = reserved.copy()
    if reserved.any():
        leaves = prepare_leaf_atom_flags(
            pbt.active_block_types, np.asarray(pbt.atom_is_hydrogen), pbt.max_n_atoms
        ).is_leaf_atom
        for p, r, mask, sl in _iter_blocks(available, offsets):
            loc_res, loc_leaf = reserved[p, sl], leaves[types[p, r], : len(mask)]
            if np.any(loc_res & ~loc_leaf):
                pending[p, sl] |= missing[p, r, : len(mask)] & loc_leaf
            missing[p, r, : len(mask)] &= ~loc_res | loc_leaf
    original_missing = missing.copy()
    coords = _native.generate_leaf_atoms(
        pose.coords,
        jax.device_put(
            leaf_execution_metadata(pose, missing, flat_missing), pose.device
        ),
    )
    coords, plans = _iterative_leaf_and_context_pass(
        pose, available, offsets, missing, pending, coords, plans
    )
    coords = reorient_rebuilt_hydrogens(pose, original_missing, coords)
    host = np.asarray(coords)
    if not (
        np.isfinite(host).all(axis=-1) | (pending & np.isnan(host).all(axis=-1))
    ).all():
        raise ValueError(
            "missing atoms could not be reconstructed from available chemical frames"
        )
    result = pose.replace(coords=coords)
    return (result, plans) if return_plan else result


# ---- Metadata transport ----


def canonical_atom_mappings(pose, ordering):
    pbt = pose.packed_block_types
    cached = getattr(pbt, "_canonical_atom_mapping_cache", None)
    if cached is not None and cached[0] is ordering:
        mapping = cached[1]
    else:
        _, mapping = _create_bt_to_canonical_atom_mapping(ordering, pbt)
        object.__setattr__(pbt, "_canonical_atom_mapping_cache", (ordering, mapping))
    types = np.asarray(pose.block_type_ind)
    local = np.arange(pbt.max_n_atoms)
    real = (types[..., None] >= 0) & (
        local < np.asarray(pbt.n_atoms)[np.maximum(types, 0), None]
    )
    p, b, a = np.nonzero(real)
    canonical = np.stack((p, b, mapping[types[p, b], a]), axis=-1)
    packed = np.stack((p, np.asarray(pose.block_coord_offset)[p, b] + a), axis=-1)
    return {
        name: jax.device_put(value.astype(np.int32), pbt.n_atoms.device)
        for name, value in (
            ("can_atom_mapping", canonical),
            ("ps_atom_mapping", packed),
        )
    }


def canonical_construction_result(
    pose,
    ordering,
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
        details["chain_ind"] = jax.device_put(
            np.where(real, chains, -1).astype(np.int32), pose.device
        )
    if return_atom_mapping:
        details.update(canonical_atom_mappings(pose, ordering))
    return (pose, details) if details else pose


def canonical_metadata_for_pose(
    pose, canonical, order, rows, atom_indices, authors, methyl_perms=None
):
    width = pose.max_n_blocks
    chain_labels = np.full((pose.n_poses, width), "", object)
    for p, row in enumerate(authors):
        chain_labels[p, : len(row)] = [str(label) for label in row]
    info = attrs.evolve(pose.pdb_info, chain_labels=chain_labels)
    for field, key in (
        ("residue_insertion_codes", "res_ins_codes"),
        ("metal_origins", "metal_origins"),
        ("residue_annotations", "residue_annotations"),
    ):
        source = canonical.get(key)
        if source is not None:
            source = np.asarray(source)
            if source.shape != order.shape:
                raise ValueError(f"{key} must have the canonical residue shape")
            setattr(
                info, field, np.take_along_axis(source, order, axis=1)[:, :width].copy()
            )
    offsets = np.asarray(pose.block_coord_offset)
    for field in ("atom_occupancy", "atom_b_factor"):
        source = canonical.get(field)
        if source is None:
            continue
        source = np.asarray(source)
        if source.ndim != 3 or source.shape[:2] != order.shape:
            raise ValueError(f"{field} must have the canonical atom shape")
        target = getattr(info, field).copy()
        for p, row in enumerate(rows):
            for b, kind in enumerate(row):
                mapping = atom_indices[kind]
                if methyl_perms and (p, b) in methyl_perms:
                    mapping = mapping[methyl_perms[(p, b)]]
                atoms = np.flatnonzero(mapping >= 0)
                target[p, offsets[p, b] + atoms] = source[
                    p, order[p, b], mapping[atoms]
                ]
        setattr(info, field, target)
    return info
