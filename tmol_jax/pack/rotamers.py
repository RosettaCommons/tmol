"""JAX conformer geometry and eager rotamer assembly over shared layout plans."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.cache import AnnotationKey, PreparationCache, _AnnotationLRU
from tmol_core.kinematics.scan_ordering import scan_ordering_from_forward
from tmol_core.pack.chi import chi4_by_defining_atom, ring_chi_phi_c_corrections
from tmol_core.pack.conformer_layout import prepare_conformer_layout
from tmol_core.pack.conformer_merge import (
    prepare_conformer_merge,
    prepare_conformer_origins,
    run_conformer_samplers,
    validate_conformer_samples,
)
from tmol_core.pack.correlation import correlated_groups_from_sample_dicts
from tmol_core.pack.rotamer_set import ConformerContext, RotamerSet
from tmol_core.pack.samplers import _check_task_sample_budget
from tmol_core.pack.task import PackerTask, SetPackerTask
from tmol_jax._dlpack import dlpack_call_ffi, dlpack_gather_rows, dlpack_scatter_rows
from tmol_jax.kinematics._native import (
    _INVERSE,
    _inverse_outputs,
    _scan_workspace_size,
    forward_coordinates,
    inverse_coordinates,
)
from tmol_jax.score._native import _workspace_spec, workspace_sizes  # noqa: F401
from tmol_jax.types import Array, pytree_dataclass
from ._native import (
    assign_conformer_chi,
    copy_conformer_dofs,
    copy_conformer_rows,
    correct_conformer_chi,
    reset_opth_dofs,
)
from .samplers import prepare_atom_copy_plan, prepare_rotamer_kinematics

_GEOMETRY_CACHES = {
    "_source_conformer_geometry": _AnnotationLRU(capacity=16),
    "_target_conformer_geometry": _AnnotationLRU(capacity=4),
}


def _inverse_indices(forest):
    """Order parent, frame axes and DOF type for the inverse kinematics ABI."""
    return tuple(forest[i] for i in (2, 3, 4, 5, 1))


def _eager_inverse(coordinates, ids, indices):
    gathered = dlpack_gather_rows(coordinates.reshape(-1, 3), ids, leading_zero=True)
    out, scratch = _inverse_outputs(gathered)
    return dlpack_call_ffi(_INVERSE, (gathered, *indices), out, scratch=(scratch,))


def _eager_forward(dofs, forest, scan):
    """Return coordinates in forest order so torsion correction can use them directly."""
    count, (nodes, scans, gens) = dofs.shape[0], scan
    gen_flat = np.asarray(gens, np.int32).ravel()
    plat = "cuda" if dofs.device.platform == "gpu" else "cpu"
    ws = _scan_workspace_size(
        plat, count, tuple(gen_flat), dofs.dtype.itemsize * 8, False
    )
    out = jax.ShapeDtypeStruct((count, 3), dofs.dtype)
    scratch = (jax.ShapeDtypeStruct((count, 16), dofs.dtype), _workspace_spec(int(ws)))
    return dlpack_call_ffi(
        "tmol_forward_kinematics",
        (dofs, forest, nodes, scans),
        out,
        scratch=scratch,
        attrs={"generations": gen_flat},
        platform=plat,
    )


@jax.tree_util.register_pytree_node_class
class ConformerGeometry:
    def __init__(self, layout, device):
        self.total, self.device = layout.total, device
        # Omit the virtual root before device transfer.
        payload = (
            layout.forest[0, 1:],
            layout.forest.T,
            _inverse_indices(layout.forest),
            (layout.nodes, layout.scans),
        )
        self.ids, self.forest, self.inverse_indices, fwd_scan = jax.device_put(
            payload, device
        )
        self._fwd_plan, self._bwd_plan = (*fwd_scan, layout.gens), None
        self._bwd_source = (layout.forest[2], layout.nodes, layout.scans, layout.gens)

    @property
    def plans(self):
        if self._bwd_plan is None:
            bwd = scan_ordering_from_forward(*self._bwd_source).backward
            dev_bwd = jax.device_put((bwd.nodes, bwd.scans), self.device)
            self._bwd_plan, self._bwd_source = (*dev_bwd, bwd.gens), None
        return (self._fwd_plan, self._bwd_plan)

    def tree_flatten(self):
        plans = self.plans
        scans = tuple((n, s) for n, s, _ in plans)
        gens = tuple(tuple(map(tuple, g)) for _, _, g in plans)
        meta = (self.total, self.device, gens)
        return (self.ids, self.forest, self.inverse_indices, scans), meta

    @classmethod
    def tree_unflatten(cls, metadata, arrays):
        obj = cls.__new__(cls)
        obj.total, obj.device, gens = metadata
        obj.ids, obj.forest, obj.inverse_indices, plans = arrays
        obj._fwd_plan, obj._bwd_plan = (
            (n, s, np.asarray(g, np.int32).reshape(-1, 2))
            for (n, s), g in zip(plans, gens)
        )
        obj._bwd_source = None
        return obj

    def inverse(self, coordinates):
        if not isinstance(coordinates, jax.core.Tracer):
            return _eager_inverse(coordinates, self.ids, self.inverse_indices)
        with jax.default_device(self.device):
            root = jnp.zeros((1, 3), coordinates.dtype)
            gathered = jnp.concatenate((root, coordinates.reshape(-1, 3)[self.ids]))
        return inverse_coordinates(gathered, self.inverse_indices)

    def forward(self, dofs):
        if not isinstance(dofs, jax.core.Tracer):
            coords = _eager_forward(dofs, self.forest, self._fwd_plan)
            return dlpack_scatter_rows(coords, self.ids, self.total, src_offset=1)
        coords = forward_coordinates(dofs, self.forest, *self.plans)
        with jax.default_device(self.device):
            return jnp.zeros((self.total, 3), dofs.dtype).at[self.ids].set(coords[1:])


@pytree_dataclass
class _RowCopy:
    """Keep the native row count on the host when uploading the copy indices."""

    sources: Array
    targets: Array
    prefix: Array
    count: int

    def __call__(self, target, source, root_shift=0):
        args = (target, source, self.sources, self.targets, self.prefix)
        return copy_conformer_rows(*args, n_rows=self.count, root_shift=root_shift)


def _host_i32(value):
    return check_int32(value, "conformer indices exceed the native int32 capacity")


def _validate_and_unpack_payloads(samples, coords):
    """Validate sampler payload schemas and extract normalized flags and data."""
    dt, dev = coords.dtype, coords.device
    parsed = []
    for _, choices, payload in samples:
        fields = set(payload) - {"correlated_gbts"}
        is_opth = "opth_dof_initialization" in fields
        if is_opth:
            if payload["opth_dof_initialization"] is not True:
                raise ValueError("OptH DOF initialization requires a true marker")
            fields.remove("opth_dof_initialization")
        if fields == {"copy_input_coordinates"}:
            if payload["copy_input_coordinates"] is not True:
                raise ValueError("input-coordinate payload requires a true copy marker")
            parsed.append((True, False, is_opth, ()))
        elif fields == {"conformer_coordinates"}:
            xyz = payload["conformer_coordinates"]
            if (
                xyz.ndim != 2
                or xyz.shape[1] != 3
                or xyz.dtype != dt
                or xyz.device != dev
            ):
                raise ValueError(
                    "conformer coordinates must match pose dtype/device and xyz shape"
                )
            parsed.append((False, True, is_opth, xyz))
        elif fields == {"chi_for_rotamers", "chi_defining_atom_for_rotamer"}:
            chi = payload["chi_for_rotamers"]
            atoms = payload["chi_defining_atom_for_rotamer"]
            bad = (
                chi.ndim != 2
                or chi.shape != atoms.shape
                or chi.shape[0] != choices.size
                or chi.dtype != dt
                or atoms.dtype != jnp.int32
                or chi.device != dev
                or atoms.device != dev
            )
            if bad:
                raise ValueError(
                    "chi samples require matching pose dtype/device and int32 atom identities"
                )
            parsed.append((False, False, is_opth, (chi, atoms)))
        else:
            raise NotImplementedError(
                f"unsupported conformer payload fields: {sorted(fields)}"
            )
    return parsed


def build_rotamers(poses, task, chem_db=None):
    """Build task-selected coordinates using a bounded reusable execution plan."""
    if isinstance(poses.coords, jax.core.Tracer):
        raise TypeError("conformer assembly requires eager coordinates")
    poses = poses._snapshot_host_topology()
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
    all_samplers, all_samples = run_conformer_samplers(
        task.conformer_samplers, poses, task
    )
    validate_conformer_samples(all_samples, (jnp.int32, jnp.int64))
    parsed = _validate_and_unpack_payloads(all_samples, poses.coords)
    _check_task_sample_budget(task, all_samples)
    groups = correlated_groups_from_sample_dicts(task, all_samples)
    merge_plan = prepare_conformer_merge(all_samples)
    active = [i for i, s in enumerate(all_samples) if s[1].size]
    samplers = tuple(all_samplers[i] for i in active)
    choices = np.asarray(merge_plan.considered, np.int32)
    destinations = tuple(
        np.asarray(merge_plan.destinations[i], np.int32) for i in active
    )
    atom_counts, cons_bt = None, np.asarray(task.cons_bt_block_type)
    options_list, payloads_list = [], []
    for idx in active:
        sampler = all_samplers[idx]
        copy_flag, direct, is_opth, data = parsed[idx]
        opt = (
            (sampler.flip_NHQ, task.chi_sample_budget or sampler.budget)
            if is_opth
            else None
        )
        options_list.append((copy_flag, direct, opt))
        if direct:
            if atom_counts is None:
                atom_counts = np.asarray(poses.packed_block_types.n_atoms)
            if data.shape[0] != int(
                atom_counts[cons_bt[np.asarray(all_samples[idx][1])]].sum()
            ):
                raise ValueError(
                    "conformer coordinate rows must cover every selected atom"
                )
        payloads_list.append(data)
    options, payloads = tuple(options_list), tuple(payloads_list)
    key = AnnotationKey.from_sources(
        *samplers, settings=(poses.coords.dtype, poses.device, options, groups)
    )
    identities = (
        choices,
        np.asarray(task.cons_bt_pose),
        np.asarray(task.cons_bt_block),
        cons_bt,
        np.asarray(task.global_block_ind_for_considered_block_types),
        *destinations,
    )
    prev = getattr(cache_owner, "_assembly_execution", None)
    if (
        prev is None
        or not prev[0].matches(key)
        or any(
            not np.array_equal(a, b) for a, b in zip(prev[1], identities, strict=True)
        )
    ):
        plan = _assembly_plan(poses, cache_owner, samplers, options, identities, groups)
        prev = (key, tuple(np.array(a, copy=True) for a in identities), *plan)
        cache_owner._assembly_execution = prev
    with jax.default_device(poses.device):
        coordinates = prev[2](poses.coords, payloads)
    return poses, RotamerSet(coords=coordinates, **prev[3])


def geometry_for_task(
    task, name, packed, max_n_atoms, atom_counts, types, device, coordinate_offsets=None
):
    t_arr = np.asarray(types, np.int32)
    o_arr = (
        None if coordinate_offsets is None else np.asarray(coordinate_offsets, np.int32)
    )
    o_sig = None if o_arr is None else (o_arr.shape, o_arr.tobytes())
    key = AnnotationKey.from_sources(
        packed, settings=(max_n_atoms, device, t_arr.shape, t_arr.tobytes(), o_sig)
    )
    prev = getattr(task, name, None)
    if prev is not None and prev[0].matches(key):
        return prev[1:]
    cache = _GEOMETRY_CACHES.get(name, _GEOMETRY_CACHES["_target_conformer_geometry"])
    hit = cache.get(key)
    if hit is None:
        layout = prepare_conformer_layout(
            packed, max_n_atoms, atom_counts, types, coordinate_offsets
        )
        hit = (layout, ConformerGeometry(layout, device))
        cache.store(key, hit, (), ())
    setattr(task, name, (key, *hit))
    return hit


def _assembly_plan(poses, task, samplers, options, identities, groups):
    pbt, dev = poses.packed_block_types, poses.device
    packed = prepare_rotamer_kinematics(pbt)
    choices, pose_of, block_of, considered, global_blocks, *destinations = identities
    types, shape = considered[choices], poses.block_type_ind.shape
    n_atoms = np.asarray([bt.n_atoms for bt in pbt.active_block_types], np.int32)
    geom_args = (packed, pbt.max_n_atoms, n_atoms)
    layout, geometry = geometry_for_task(
        task, "_target_conformer_geometry", *geom_args, types, dev
    )
    src_types = np.asarray(poses.block_type_ind).ravel()
    real = src_types >= 0
    coord_offsets = (
        np.asarray(poses.block_coord_offset)
        + np.arange(poses.n_poses)[:, None] * poses.max_n_atoms_per_pose
    ).ravel()
    src_layout, src_geom = geometry_for_task(
        task,
        "_source_conformer_geometry",
        *geom_args,
        src_types[real],
        dev,
        coord_offsets[real],
    )
    src_offsets = np.zeros(len(src_types), np.int32)
    src_offsets[real] = src_layout.offsets
    src_residues = global_blocks[choices]
    indices = jax.device_put(
        tuple(map(_host_i32, (types, layout.offsets, layout.ideal_indices))), dev
    )

    def row_plan(selected, offsets=None):
        prefix = np.zeros(selected.size + 1, dtype=np.int64)
        np.cumsum(layout.n_atoms[selected], dtype=np.int64, out=prefix[1:])
        srcs = prefix[:-1] if offsets is None else offsets[src_residues[selected]]
        return _RowCopy(
            *map(_host_i32, (srcs, layout.offsets[selected], prefix)), int(prefix[-1])
        )

    chi_plans, opth, direct, copied = {}, {}, {}, []
    for i, (copy_flag, coord, opt) in enumerate(options):
        sel = destinations[i]
        src = src_residues[sel]
        if coord:
            direct[i] = row_plan(sel)
        elif not copy_flag:
            cols = (src_types[src], src_offsets[src], types[sel], layout.offsets[sel])
            chi_plans[i] = tuple(map(_host_i32, cols))
        if opt is not None:
            meta = samplers[i]._annotate_packed_block_types(pbt, budget=opt[1])
            row = row_plan(sel, src_offsets)
            opth[i] = (row, meta.nhq_downstream_kfo, meta.nhq_downstream_count, opt[0])
        if copy_flag:
            if not np.array_equal(src_types[src], types[sel]):
                raise ValueError(
                    "input conformers must retain their original chemical identity"
                )
            copied.append(sel)
    copied_rows = row_plan(np.concatenate(copied), coord_offsets) if copied else None
    build_chi = _bind_chi(
        (pbt, poses.coords.dtype, dev, packed),
        (samplers, destinations, indices, geometry, src_geom),
        (chi_plans, opth),
    )
    direct, copied_rows = jax.device_put((direct, copied_rows), dev)
    total = layout.total

    def execute(coords, payloads):
        out = (
            build_chi(coords, payloads)
            if build_chi is not None
            else jnp.zeros((total, 3), coords.dtype)
        )
        if copied_rows is not None:
            out = copied_rows(out, coords.reshape(-1, 3))
        for i, copy in direct.items():
            out = copy(out, payloads[i])
        return out

    origins = prepare_conformer_origins(shape, pose_of, block_of, choices)
    first_type = np.full(shape, -1, np.int32)
    occ = origins.n_rots_for_block > 0
    first_type[occ] = types[origins.rot_offset_for_block[occ]]
    host = origins.host_indices(
        groups=groups,
        first_rot_block_type=first_type,
        pose_ind_for_atom=np.repeat(origins.pose_for_rot, layout.n_atoms),
    )
    fields = dict(
        **jax.device_put(host, dev),
        block_type_ind_for_rot=indices[0],
        coord_offset_for_rot=indices[1],
        max_n_rots_per_pose=int(origins.n_rots_for_pose.max(initial=0)),
        correlated_groups=groups,
        context=ConformerContext(poses),
    )
    return execute, fields


def _bind_chi(ctx, geom_info, plans):
    pbt, dtype, dev, packed = ctx
    samplers, destinations, indices, geometry, src_geom = geom_info
    chi_plans, opth = plans
    selections = tuple(map(_host_i32, destinations))
    if not chi_plans:
        return None
    fp = prepare_atom_copy_plan(pbt, [samplers[i] for i in chi_plans])
    bts, max_a = pbt.active_block_types, pbt.max_n_atoms
    key = AnnotationKey.from_sources(*pbt.scoring_sources, settings=(dev, dtype, max_a))
    cache = getattr(pbt, "_chi_geometry_cache", None)
    if cache is None:
        cache = pbt._chi_geometry_cache = PreparationCache(max_entries=1)

    def _make_chi_geom():
        corr = ring_chi_phi_c_corrections(bts, max_a).astype(dtype)
        raw = (
            _host_i32(packed.kinforest_idx),
            chi4_by_defining_atom(bts, max_a),
            corr,
        )
        return jax.device_put(raw, dev)

    kin_idx, chi_atoms, ring_corr = cache.get_or_create("geometry", key, _make_chi_geom)
    sampler_ids = {
        i: fp.sampler_mapping[id(samplers[i])]
        for i in chi_plans
        if len(destinations[i]) and fp.atom_mapping.shape[1]
    }
    type_indices, target_offsets, ideal_indices = indices
    fp_arrays = (fp.source_fingerprint, fp.source_atom_mapping, fp.atom_mapping)
    # Flattening the device geometries would eagerly build backward scan plans.
    opth_flips = {i: v[3] for i, v in opth.items()}
    opth_dev = {i: v[:3] for i, v in opth.items()}
    selections, chi_plans, fp_arrays, opth_dev, ideal = jax.device_put(
        (selections, chi_plans, fp_arrays, opth_dev, packed.dofs_ideal), dev
    )

    def build_chi(coords, payloads):
        def chi_args(i):
            return type_indices, target_offsets, selections[i], payloads[i][1]

        ideal_c = ideal if ideal.dtype == coords.dtype else ideal.astype(coords.dtype)
        dofs = dlpack_gather_rows(
            ideal_c.reshape(-1, 9), ideal_indices, leading_zero=True
        )
        src_dofs = src_geom.inverse(coords)
        for i, chi_plan in chi_plans.items():
            if i in opth_dev:
                copy, downstream, count = opth_dev[i]
                dofs = copy(dofs, src_dofs, root_shift=1)
                dofs = reset_opth_dofs(
                    dofs, ideal_c, *chi_args(i), downstream, count, flip=opth_flips[i]
                )
            elif i in sampler_ids:
                args = (dofs, src_dofs, *chi_plan, *fp_arrays, kin_idx)
                dofs = copy_conformer_dofs(*args, sampler=sampler_ids[i])
            dofs = assign_conformer_chi(
                dofs, payloads[i][0], *chi_args(i), kin_idx, ring_corr
            )
        trial = geometry.forward(dofs)
        for i in chi_plans:
            dofs = correct_conformer_chi(
                dofs, payloads[i][0], trial, *chi_args(i), chi_atoms, kin_idx
            )
        return geometry.forward(dofs)

    return build_chi
