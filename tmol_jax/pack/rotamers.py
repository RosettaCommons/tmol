"""JAX conformer geometry and eager rotamer assembly over shared layout plans."""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.cache import AnnotationKey, PreparationCache, _AnnotationLRU
from tmol_core.kinematics.scan_ordering import scan_ordering_from_forward
from tmol_core.pack.chi import chi4_by_defining_atom, ring_chi_phi_c_corrections
from tmol_core.pack.conformer_layout import prepare_conformer_layout
from tmol_core.pack.conformer_merge import (
    check_task_sample_budget,
    prepare_conformer_merge,
    prepare_conformer_origins,
    run_conformer_samplers,
)
from tmol_core.pack.correlation import (
    correlated_groups_for_samples,
    correlation_indices,
)
from tmol_core.pack.rotamer_set import ConformerContext, RotamerSet
from tmol_core.pack.task import PackerTask, SetPackerTask
from tmol_jax._dlpack import (
    dlpack_call_ffi,
    dlpack_gather_rows,
    dlpack_scatter_rows,
)
from tmol_jax._ffi import check_int32
from tmol_jax.kinematics._native import (
    _scan_workspace_size,
    forward_coordinates,
    inverse_coordinates,
)
from tmol_jax.score._native import workspace_sizes
from ._native import (
    assign_conformer_chi,
    copy_conformer_dofs,
    copy_conformer_rows,
    correct_conformer_chi,
    reset_opth_dofs,
)
from .samplers import prepare_atom_copy_plan, prepare_rotamer_kinematics

# ---------------------------------------------------------------------------
# Device conformer forests
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
class ConformerGeometry:
    def __init__(self, layout, device):
        self.total, self.device = layout.total, device
        self.ids, self.forest, self.inverse_indices, fwd_scan = jax.device_put(
            (
                layout.forest[0],
                layout.forest.T,
                tuple(layout.forest[i] for i in (2, 3, 4, 5, 1)),
                (layout.nodes, layout.scans),
            ),
            device,
        )
        self._fwd_plan = (*fwd_scan, layout.gens)
        self._bwd_plan = None
        self._bwd_source = (layout.forest[2], layout.nodes, layout.scans, layout.gens)

    @property
    def plans(self):
        if self._bwd_plan is None:
            bwd = scan_ordering_from_forward(*self._bwd_source).backward
            bwd_nodes, bwd_scans = jax.device_put((bwd.nodes, bwd.scans), self.device)
            self._bwd_plan = (bwd_nodes, bwd_scans, bwd.gens)
            self._bwd_source = None
        return (self._fwd_plan, self._bwd_plan)

    def tree_flatten(self):
        plans = self.plans
        return (
            (
                self.ids,
                self.forest,
                self.inverse_indices,
                tuple((n, s) for n, s, _ in plans),
            ),
            (
                self.total,
                self.device,
                tuple(tuple(map(tuple, p[2])) for p in plans),
            ),
        )

    @classmethod
    def tree_unflatten(cls, metadata, arrays):
        obj = cls.__new__(cls)
        obj.total, obj.device, generations = metadata
        obj.ids, obj.forest, obj.inverse_indices, plans = arrays
        built = tuple(
            (n, s, np.asarray(g, np.int32).reshape(-1, 2))
            for (n, s), g in zip(plans, generations)
        )
        obj._fwd_plan, obj._bwd_plan = built
        obj._bwd_source = None
        return obj

    def inverse(self, coordinates):
        if not isinstance(coordinates, jax.core.Tracer):
            gathered = dlpack_gather_rows(
                coordinates.reshape(-1, 3), self.ids[1:], leading_zero=True
            )
            count = gathered.shape[0]
            ws = workspace_sizes(
                "tmol_inverse_kinematics", (count,), gathered.dtype.itemsize * 8
            )[0]
            return dlpack_call_ffi(
                "tmol_inverse_kinematics",
                (gathered, *self.inverse_indices),
                (
                    jax.ShapeDtypeStruct((count, 9), gathered.dtype),
                    jax.ShapeDtypeStruct((int(ws),), np.uint8),
                ),
                keep_outputs=(True, False),
            )[0]
        with jax.default_device(self.device):
            gathered = jnp.concatenate(
                (
                    jnp.zeros((1, 3), coordinates.dtype),
                    coordinates.reshape(-1, 3)[self.ids[1:]],
                )
            )
        return inverse_coordinates(gathered, self.inverse_indices)

    def forward(self, dofs):
        if not isinstance(dofs, jax.core.Tracer):
            count = dofs.shape[0]
            nodes, scans, gens = self._fwd_plan
            gen_flat = tuple(np.asarray(gens, np.int32).ravel())
            plat = "cuda" if dofs.device.platform == "gpu" else "cpu"
            ws = _scan_workspace_size(
                plat, count, gen_flat, dofs.dtype.itemsize * 8, False
            )
            coords = dlpack_call_ffi(
                "tmol_forward_kinematics",
                (dofs, self.forest, nodes, scans),
                (
                    jax.ShapeDtypeStruct((count, 3), dofs.dtype),
                    jax.ShapeDtypeStruct((count, 16), dofs.dtype),
                    jax.ShapeDtypeStruct((int(ws),), np.uint8),
                ),
                attrs={"generations": np.asarray(gen_flat, np.int32)},
                keep_outputs=(True, False, False),
                platform=plat,
            )[0]
            return dlpack_scatter_rows(coords, self.ids[1:], self.total, src_offset=1)
        coords = forward_coordinates(dofs, self.forest, *self.plans)
        with jax.default_device(self.device):
            return (
                jnp.zeros((self.total, 3), dofs.dtype).at[self.ids[1:]].set(coords[1:])
            )


_SOURCE_GEOMETRY_CACHE = _AnnotationLRU(capacity=16)
_TARGET_GEOMETRY_CACHE = _AnnotationLRU(capacity=4)


def geometry_for_task(
    task, name, packed, max_n_atoms, atom_counts, types, device, coordinate_offsets=None
):
    types_arr = np.asarray(types, dtype=np.int32)
    off_arr = (
        None
        if coordinate_offsets is None
        else np.asarray(coordinate_offsets, dtype=np.int32)
    )
    key = AnnotationKey.from_sources(
        packed,
        settings=(
            max_n_atoms,
            device,
            types_arr.shape,
            types_arr.tobytes(),
            None if off_arr is None else (off_arr.shape, off_arr.tobytes()),
        ),
    )
    previous = getattr(task, name, None)
    if previous is not None and previous[0].matches(key):
        return previous[1:]

    cache = (
        _SOURCE_GEOMETRY_CACHE
        if name == "_source_conformer_geometry"
        else _TARGET_GEOMETRY_CACHE
    )
    hit = cache.get(key)
    if hit is None:
        layout = prepare_conformer_layout(
            packed, max_n_atoms, atom_counts, types, coordinate_offsets
        )
        hit = (layout, ConformerGeometry(layout, device))
        cache.store(key, hit, (), ())
    layout, geometry = hit
    setattr(task, name, (key, layout, geometry))
    return layout, geometry


# ---------------------------------------------------------------------------
# Eager rotamer builder
# ---------------------------------------------------------------------------


class _AssemblyPlan(NamedTuple):
    geometry: Any
    source_geometry: Any
    ideal_indices: Any
    type_indices: Any
    target_offsets: Any
    selections: tuple
    chi_plans: tuple
    copy_arrays: tuple
    coordinate_arrays: tuple
    copied_arrays: Any
    fingerprints: tuple
    kinematic_index: Any
    chi_atoms: Any
    ring_corrections: Any
    opth_metadata: tuple
    packed_ideal: Any


def _host_i32(value):
    return check_int32(value, "conformer indices exceed the native int32 capacity")


def _validate_payloads(samples, coords):
    for _, choices, payload in samples:
        fields = set(payload) - {"correlated_gbts"}
        if "opth_dof_initialization" in fields:
            if payload["opth_dof_initialization"] is not True:
                raise ValueError("OptH DOF initialization requires a true marker")
            fields.remove("opth_dof_initialization")
        if fields == {"copy_input_coordinates"}:
            if payload["copy_input_coordinates"] is not True:
                raise ValueError("input-coordinate payload requires a true copy marker")
        elif fields == {"conformer_coordinates"}:
            v = payload["conformer_coordinates"]
            if (
                v.ndim != 2
                or v.shape[1] != 3
                or v.dtype != coords.dtype
                or v.device != coords.device
            ):
                raise ValueError(
                    "conformer coordinates must match pose dtype/device and xyz shape"
                )
        elif fields == {"chi_for_rotamers", "chi_defining_atom_for_rotamer"}:
            chi, atoms = (
                payload["chi_for_rotamers"],
                payload["chi_defining_atom_for_rotamer"],
            )
            if (
                chi.ndim != 2
                or chi.shape != atoms.shape
                or chi.shape[0] != choices.size
                or chi.dtype != coords.dtype
                or atoms.dtype != jnp.int32
                or chi.device != coords.device
                or atoms.device != coords.device
            ):
                raise ValueError(
                    "chi samples require matching pose dtype/device and int32 atom identities"
                )
        else:
            raise NotImplementedError(
                f"unsupported conformer payload fields: {sorted(fields)}"
            )


def _sample_conformers(poses, task):
    samplers, samples = run_conformer_samplers(task.conformer_samplers, poses, task)
    if not samples:
        raise ValueError("At least one conformer sampler is required")
    device = samples[0][0].device
    if any(a.device != device for s in samples for a in s[:2]):
        raise ValueError("Conformer samples must share a device")
    if any(a.dtype not in (jnp.int32, jnp.int64) for s in samples for a in s[:2]):
        raise ValueError("Conformer sample counts and indices must be integers")
    _validate_payloads(samples, poses.coords)
    host = [(np.asarray(s[0]), np.asarray(s[1])) for s in samples]
    host_counts = np.stack([h[0] for h in host])
    pose_of, block_of = np.asarray(task.cons_bt_pose), np.asarray(task.cons_bt_block)
    check_task_sample_budget(
        poses.block_type_ind.shape,
        pose_of,
        block_of,
        host_counts,
        task.chi_sample_budget,
    )
    decls = [
        (i, rows)
        for i, s in enumerate(samples)
        for rows in s[2].get("correlated_gbts", ())
        if rows
    ]
    groups = (
        correlated_groups_for_samples(pose_of, block_of, host_counts, decls)
        if decls
        else ()
    )
    plan = prepare_conformer_merge(host)
    active = [i for i, s in enumerate(samples) if s[1].size]
    return (
        tuple(samplers[i] for i in active),
        tuple(samples[i] for i in active),
        np.asarray(plan.considered, np.int32),
        tuple(np.asarray(plan.destinations[i], np.int32) for i in active),
        groups,
    )


def build_rotamers(poses, task, chem_db=None):
    """Build task-selected coordinates using a bounded reusable execution plan."""
    if isinstance(poses.coords, jax.core.Tracer):
        raise TypeError("conformer assembly requires eager coordinates")
    cache_owner = task
    if isinstance(task, PackerTask):
        task = SetPackerTask.from_packer_task(task)
    task._validate_pose(poses)
    pose_chem = poses.packed_block_types.chem_db
    if (
        chem_db is not None
        and chem_db is not pose_chem
        and chem_db is not getattr(pose_chem, "_base_chem_db", None)
    ):
        raise ValueError("conformer chemistry must match the pose parameter context")
    samplers, samples, choices, destinations, groups = _sample_conformers(poses, task)
    copy_input = tuple(s[2].get("copy_input_coordinates", False) for s in samples)
    direct = tuple("conformer_coordinates" in s[2] for s in samples)
    atom_counts = np.asarray(poses.packed_block_types.n_atoms)
    cons_bt = np.asarray(task.cons_bt_block_type)
    for sample, enabled in zip(samples, direct):
        if enabled:
            if sample[2]["conformer_coordinates"].shape[0] != int(
                atom_counts[cons_bt[np.asarray(sample[1])]].sum()
            ):
                raise ValueError(
                    "conformer coordinate rows must cover every selected atom"
                )
    opth_options = tuple(
        (
            (s.flip_NHQ, task.chi_sample_budget or s.budget)
            if sample[2].get("opth_dof_initialization", False)
            else None
        )
        for s, sample in zip(samplers, samples)
    )
    key = AnnotationKey.from_sources(
        *samplers,
        settings=(
            poses.coords.dtype,
            poses.device,
            copy_input,
            direct,
            opth_options,
            groups,
        ),
    )
    identities = (
        choices,
        np.asarray(task.cons_bt_pose),
        np.asarray(task.cons_bt_block),
        cons_bt,
        np.asarray(task.global_block_ind_for_considered_block_types),
        *destinations,
    )
    previous = getattr(cache_owner, "_assembly_execution", None)
    if (
        previous is None
        or not previous[0].matches(key)
        or any(
            not np.array_equal(a, b)
            for a, b in zip(previous[1], identities, strict=True)
        )
    ):
        execute, fields = _assembly_plan(
            poses,
            cache_owner,
            samplers,
            copy_input,
            direct,
            opth_options,
            identities,
            groups,
        )
        previous = (
            key,
            tuple(np.array(a, copy=True) for a in identities),
            execute,
            fields,
        )
        cache_owner._assembly_execution = previous
    payloads = tuple(
        (
            ()
            if copy
            else (
                s[2]["conformer_coordinates"]
                if coord
                else (s[2]["chi_for_rotamers"], s[2]["chi_defining_atom_for_rotamer"])
            )
        )
        for copy, coord, s in zip(copy_input, direct, samples)
    )
    with jax.default_device(poses.device):
        coordinates = previous[2](poses.coords, payloads)
    return poses, RotamerSet(coords=coordinates, **previous[3])


def _chi_geometry(pbt, packed, dtype):
    device = pbt.n_atoms.device
    key = AnnotationKey.from_sources(
        *pbt.scoring_sources, settings=(device, dtype, pbt.max_n_atoms)
    )
    if not hasattr(pbt, "_chi_geometry_cache"):
        pbt._chi_geometry_cache = PreparationCache(max_entries=1)
    return pbt._chi_geometry_cache.get_or_create(
        "geometry",
        key,
        lambda: jax.device_put(
            (
                _host_i32(packed.kinforest_idx),
                chi4_by_defining_atom(pbt.active_block_types, pbt.max_n_atoms),
                ring_chi_phi_c_corrections(
                    pbt.active_block_types, pbt.max_n_atoms
                ).astype(dtype),
            ),
            device,
        ),
    )


def _assembly_plan(
    poses, task, samplers, copy_input, direct, opth_options, identities, groups
):
    pbt, device = poses.packed_block_types, poses.device
    packed = prepare_rotamer_kinematics(pbt)
    choices, pose_of, block_of, considered, global_blocks, *destinations = identities
    types, shape = considered[choices], poses.block_type_ind.shape
    n_atoms_by_type = np.asarray(
        [bt.n_atoms for bt in pbt.active_block_types], np.int32
    )
    layout, geometry = geometry_for_task(
        task,
        "_target_conformer_geometry",
        packed,
        pbt.max_n_atoms,
        n_atoms_by_type,
        types,
        device,
    )
    source_types = np.asarray(poses.block_type_ind).ravel()
    real = source_types >= 0
    coord_offsets = (
        np.asarray(poses.block_coord_offset)
        + np.arange(poses.n_poses)[:, None] * poses.max_n_atoms_per_pose
    ).ravel()
    src_layout, src_geom = geometry_for_task(
        task,
        "_source_conformer_geometry",
        packed,
        pbt.max_n_atoms,
        n_atoms_by_type,
        source_types[real],
        device,
        coord_offsets[real],
    )
    source_offsets = np.zeros(len(source_types), np.int32)
    source_offsets[real] = src_layout.offsets
    source_residues = global_blocks[choices]
    type_indices, target_offsets, ideal_indices = jax.device_put(
        tuple(map(_host_i32, (types, layout.offsets, layout.ideal_indices))), device
    )

    def row_plan(selected, offsets=None):
        prefix = np.r_[0, np.cumsum(layout.n_atoms[selected], dtype=np.int64)]
        sources = prefix[:-1] if offsets is None else offsets[source_residues[selected]]
        return (
            _host_i32(sources),
            _host_i32(layout.offsets[selected]),
            _host_i32(prefix),
            int(prefix[-1]),
        )

    copy_plans, chi_plans, copied, opth_meta, coord_plans = [], [], [], [], []
    for sampler, copy_flag, coord, opt, sel in zip(
        samplers, copy_input, direct, opth_options, destinations
    ):
        coord_plans.append(row_plan(sel) if coord else None)
        src = source_residues[sel]
        chi_plans.append(
            None
            if (copy_flag or coord)
            else (
                _host_i32(source_types[src]),
                _host_i32(source_offsets[src]),
                _host_i32(types[sel]),
                _host_i32(layout.offsets[sel]),
            )
        )
        copy_plans.append(row_plan(sel, source_offsets) if opt is not None else None)
        opth_meta.append(
            sampler._metadata(pbt, device, opt[1])[0] if opt is not None else None
        )
        if copy_flag:
            if not np.array_equal(source_types[src], types[sel]):
                raise ValueError(
                    "input conformers must retain their original chemical identity"
                )
            copied.append(sel)
    copied_rows = row_plan(np.concatenate(copied), coord_offsets) if copied else None
    chi_samplers = tuple(not (c or d) for c, d in zip(copy_input, direct))
    if any(chi_samplers):
        fp = prepare_atom_copy_plan(
            pbt, [s for s, chi in zip(samplers, chi_samplers) if chi]
        )
        kin_idx, chi_atoms, ring_corr = _chi_geometry(pbt, packed, poses.coords.dtype)
        sampler_ids = tuple(
            (
                fp.sampler_mapping[id(s)]
                if chi and len(sel) and fp.atom_mapping.shape[1]
                else -1
            )
            for s, chi, sel in zip(samplers, chi_samplers, destinations)
        )
        fp_arrays = (fp.source_fingerprint, fp.source_atom_mapping, fp.atom_mapping)
    else:
        fp_arrays, kin_idx, chi_atoms, ring_corr, sampler_ids = (), None, None, None, ()

    plan = jax.device_put(
        _AssemblyPlan(
            geometry=geometry,
            source_geometry=src_geom,
            ideal_indices=ideal_indices,
            type_indices=type_indices,
            target_offsets=target_offsets,
            selections=tuple(map(_host_i32, destinations)),
            chi_plans=tuple(chi_plans),
            copy_arrays=tuple(None if p is None else p[:-1] for p in copy_plans),
            coordinate_arrays=tuple(None if p is None else p[:-1] for p in coord_plans),
            copied_arrays=None if copied_rows is None else copied_rows[:-1],
            fingerprints=fp_arrays,
            kinematic_index=kin_idx,
            chi_atoms=chi_atoms,
            ring_corrections=ring_corr,
            opth_metadata=tuple(opth_meta),
            packed_ideal=packed.dofs_ideal,
        ),
        device,
    )
    execute = partial(
        _execute_assembly,
        plan=plan,
        total=layout.total,
        copy_input=copy_input,
        opth_options=tuple(None if o is None else o[0] for o in opth_options),
        sampler_indices=sampler_ids,
        copy_counts=tuple(None if p is None else p[-1] for p in copy_plans),
        coordinate_counts=tuple(None if p is None else p[-1] for p in coord_plans),
        copied_count=None if copied_rows is None else copied_rows[-1],
    )
    origins = prepare_conformer_origins(shape, pose_of, block_of, choices)
    first_type = np.full(shape, -1, np.int32)
    occ = origins[2] > 0
    first_type[occ] = types[origins[3][occ]]
    group_ids = correlation_indices(shape, groups, origins[2])
    atom_poses = np.repeat(origins[4], layout.n_atoms)
    dev = jax.device_put(
        tuple(map(_host_i32, (*origins, first_type, group_ids, atom_poses))), device
    )
    fields = dict(
        zip(
            (
                "n_rots_for_pose",
                "rot_offset_for_pose",
                "n_rots_for_block",
                "rot_offset_for_block",
                "pose_for_rot",
                "block_ind_for_rot",
                "first_rot_block_type",
                "group_for_block",
                "pose_ind_for_atom",
            ),
            dev,
        ),
        block_type_ind_for_rot=type_indices,
        coord_offset_for_rot=target_offsets,
        max_n_rots_per_pose=int(origins[0].max(initial=0)),
        correlated_groups=groups,
        context=ConformerContext(poses),
    )
    return execute, fields


def _copy_rows(target, source, arrays, count, root_shift):
    return copy_conformer_rows(
        target, source, *arrays, n_rows=count, root_shift=root_shift
    )


def _copy_coordinate_payloads(coords, payloads, arrays, counts):
    for payload, arr, n in zip(payloads, arrays, counts):
        if n is not None:
            coords = _copy_rows(coords, payload, arr, n, 0)
    return coords


def _execute_assembly(
    coords,
    payloads,
    plan: _AssemblyPlan,
    *,
    total,
    copy_input,
    opth_options,
    sampler_indices,
    copy_counts,
    coordinate_counts,
    copied_count,
):
    chi_samplers = tuple(
        not (c or n is not None) for c, n in zip(copy_input, coordinate_counts)
    )
    if not any(chi_samplers):
        out = jnp.zeros((total, 3), coords.dtype)
        if copied_count is not None:
            out = _copy_rows(
                out, coords.reshape(-1, 3), plan.copied_arrays, copied_count, 0
            )
        return _copy_coordinate_payloads(
            out, payloads, plan.coordinate_arrays, coordinate_counts
        )
    ideal_flat = plan.packed_ideal.reshape(-1, 9)
    if ideal_flat.dtype != coords.dtype:
        ideal_flat = ideal_flat.astype(coords.dtype)
    dofs = dlpack_gather_rows(ideal_flat, plan.ideal_indices, leading_zero=True)
    src_dofs = plan.source_geometry.inverse(coords)
    for i, (is_chi, sel) in enumerate(zip(chi_samplers, plan.selections)):
        if not is_chi:
            continue
        if opth_options[i] is not None:
            dofs = _copy_rows(dofs, src_dofs, plan.copy_arrays[i], copy_counts[i], 1)
            dofs = reset_opth_dofs(
                dofs,
                plan.packed_ideal.astype(coords.dtype),
                plan.type_indices,
                plan.target_offsets,
                sel,
                payloads[i][1],
                plan.opth_metadata[i]["nhq_downstream_kfo"],
                plan.opth_metadata[i]["nhq_downstream_count"],
                flip=opth_options[i],
            )
        elif len(sel) and plan.fingerprints[2].shape[1]:
            dofs = copy_conformer_dofs(
                dofs,
                src_dofs,
                *plan.chi_plans[i],
                *plan.fingerprints,
                plan.kinematic_index,
                sampler=sampler_indices[i],
            )
        dofs = assign_conformer_chi(
            dofs,
            payloads[i][0],
            plan.type_indices,
            plan.target_offsets,
            sel,
            payloads[i][1],
            plan.kinematic_index,
            plan.ring_corrections,
        )
    trial = plan.geometry.forward(dofs)
    for i, (is_chi, sel) in enumerate(zip(chi_samplers, plan.selections)):
        if is_chi:
            dofs = correct_conformer_chi(
                dofs,
                payloads[i][0],
                trial,
                plan.type_indices,
                plan.target_offsets,
                sel,
                payloads[i][1],
                plan.chi_atoms,
                plan.kinematic_index,
            )
    out = plan.geometry.forward(dofs)
    if copied_count is not None:
        out = _copy_rows(
            out, coords.reshape(-1, 3), plan.copied_arrays, copied_count, 0
        )
    return _copy_coordinate_payloads(
        out, payloads, plan.coordinate_arrays, coordinate_counts
    )
