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
from tmol_jax.score._native import _workspace_spec
from tmol_jax.score._native import workspace_sizes  # noqa: F401 - compatibility
from tmol_jax.types import Array, pytree_dataclass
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


def _inverse_indices(forest):
    """Order parent, frame axes and DOF type for the inverse kinematics ABI."""
    return tuple(forest[i] for i in (2, 3, 4, 5, 1))


def _eager_inverse(coordinates, ids, indices):
    gathered = dlpack_gather_rows(coordinates.reshape(-1, 3), ids, leading_zero=True)
    output, scratch = _inverse_outputs(gathered)
    return dlpack_call_ffi(_INVERSE, (gathered, *indices), output, scratch=(scratch,))


def _eager_forward(dofs, forest, scan):
    """Return coordinates in forest order so torsion correction can use them directly."""
    count = dofs.shape[0]
    nodes, scans, gens = scan
    gen_flat = np.asarray(gens, np.int32).ravel()
    plat = "cuda" if dofs.device.platform == "gpu" else "cpu"
    ws = _scan_workspace_size(
        plat, count, tuple(gen_flat), dofs.dtype.itemsize * 8, False
    )
    return dlpack_call_ffi(
        "tmol_forward_kinematics",
        (dofs, forest, nodes, scans),
        jax.ShapeDtypeStruct((count, 3), dofs.dtype),
        scratch=(
            jax.ShapeDtypeStruct((count, 16), dofs.dtype),
            _workspace_spec(int(ws)),
        ),
        attrs={"generations": gen_flat},
        platform=plat,
    )


@jax.tree_util.register_pytree_node_class
class ConformerGeometry:
    def __init__(self, layout, device):
        self.total, self.device = layout.total, device
        self.ids, self.forest, self.inverse_indices, fwd_scan = jax.device_put(
            (
                layout.forest[0, 1:],  # Omit the virtual root before device transfer.
                layout.forest.T,
                _inverse_indices(layout.forest),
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
        scans = tuple((n, s) for n, s, _ in plans)
        generations = tuple(tuple(map(tuple, g)) for _, _, g in plans)
        arrays = self.ids, self.forest, self.inverse_indices, scans
        return arrays, (self.total, self.device, generations)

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
    setattr(task, name, (key, *hit))
    return hit


# ---------------------------------------------------------------------------
# Eager rotamer builder
# ---------------------------------------------------------------------------


@pytree_dataclass
class _RowCopy:
    """Keep the native row count on the host when uploading the copy indices."""

    sources: Array
    targets: Array
    prefix: Array
    count: int

    def __call__(self, target, source, root_shift=0):
        return copy_conformer_rows(
            target,
            source,
            self.sources,
            self.targets,
            self.prefix,
            n_rows=self.count,
            root_shift=root_shift,
        )


def _host_i32(value):
    return check_int32(value, "conformer indices exceed the native int32 capacity")


def _chi_payload(data):
    return data["chi_for_rotamers"], data["chi_defining_atom_for_rotamer"]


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
            chi, atoms = _chi_payload(payload)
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
    validate_conformer_samples(samples, (jnp.int32, jnp.int64))
    _validate_payloads(samples, poses.coords)
    _check_task_sample_budget(task, samples)
    groups = correlated_groups_from_sample_dicts(task, samples)
    plan = prepare_conformer_merge(samples)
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
    samplers, samples, choices, destinations, groups = _sample_conformers(poses, task)
    atom_counts = None
    cons_bt = np.asarray(task.cons_bt_block_type)
    options, payloads = [], []
    for sampler, (_, selected, data) in zip(samplers, samples):
        copy = data.get("copy_input_coordinates", False)
        direct = "conformer_coordinates" in data
        opt = None
        if data.get("opth_dof_initialization", False):
            opt = sampler.flip_NHQ, task.chi_sample_budget or sampler.budget
        options.append((copy, direct, opt))
        if direct:
            if atom_counts is None:
                atom_counts = np.asarray(poses.packed_block_types.n_atoms)
            xyz = data["conformer_coordinates"]
            if xyz.shape[0] != int(atom_counts[cons_bt[np.asarray(selected)]].sum()):
                raise ValueError(
                    "conformer coordinate rows must cover every selected atom"
                )
            payloads.append(xyz)
        else:
            payloads.append(() if copy else _chi_payload(data))
    key = AnnotationKey.from_sources(
        *samplers, settings=(poses.coords.dtype, poses.device, tuple(options), groups)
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
        previous = (
            key,
            tuple(np.array(a, copy=True) for a in identities),
            *_assembly_plan(poses, cache_owner, samplers, options, identities, groups),
        )
        cache_owner._assembly_execution = previous
    with jax.default_device(poses.device):
        coordinates = previous[2](poses.coords, tuple(payloads))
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


def _assembly_plan(poses, task, samplers, options, identities, groups):
    pbt, device = poses.packed_block_types, poses.device
    packed = prepare_rotamer_kinematics(pbt)
    choices, pose_of, block_of, considered, global_blocks, *destinations = identities
    types, shape = considered[choices], poses.block_type_ind.shape
    n_atoms_by_type = np.asarray(
        [bt.n_atoms for bt in pbt.active_block_types], np.int32
    )

    def geometry_for(name, types, offsets=None):
        return geometry_for_task(
            task, name, packed, pbt.max_n_atoms, n_atoms_by_type, types, device, offsets
        )

    layout, geometry = geometry_for("_target_conformer_geometry", types)
    source_types = np.asarray(poses.block_type_ind).ravel()
    real = source_types >= 0
    coord_offsets = (
        np.asarray(poses.block_coord_offset)
        + np.arange(poses.n_poses)[:, None] * poses.max_n_atoms_per_pose
    ).ravel()
    src_layout, src_geom = geometry_for(
        "_source_conformer_geometry", source_types[real], coord_offsets[real]
    )
    source_offsets = np.zeros(len(source_types), np.int32)
    source_offsets[real] = src_layout.offsets
    source_residues = global_blocks[choices]
    target_layout = (types, layout.offsets, layout.ideal_indices)
    indices = jax.device_put(tuple(map(_host_i32, target_layout)), device)

    def row_plan(selected, offsets=None):
        prefix = np.empty(selected.size + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(layout.n_atoms[selected], dtype=np.int64, out=prefix[1:])
        sources = prefix[:-1] if offsets is None else offsets[source_residues[selected]]
        rows = map(_host_i32, (sources, layout.offsets[selected], prefix))
        return _RowCopy(*rows, int(prefix[-1]))

    chi_plans, opth, direct, copied = {}, {}, {}, []
    for i, (copy_flag, coord, opt) in enumerate(options):
        sel = destinations[i]
        if coord:
            direct[i] = row_plan(sel)
        src = source_residues[sel]
        if not (copy_flag or coord):
            source = _host_i32(source_types[src]), _host_i32(source_offsets[src])
            chi_plans[i] = (
                *source,
                _host_i32(types[sel]),
                _host_i32(layout.offsets[sel]),
            )
        if opt is not None:
            copy = row_plan(sel, source_offsets)
            meta = samplers[i]._annotate_packed_block_types(pbt, budget=opt[1])
            opth[i] = copy, meta.nhq_downstream_kfo, meta.nhq_downstream_count
        if copy_flag:
            if not np.array_equal(source_types[src], types[sel]):
                raise ValueError(
                    "input conformers must retain their original chemical identity"
                )
            copied.append(sel)
    copied_rows = row_plan(np.concatenate(copied), coord_offsets) if copied else None
    build_chi = _bind_chi(
        poses,
        packed,
        samplers,
        options,
        destinations,
        indices,
        geometry,
        src_geom,
        chi_plans,
        opth,
    )
    direct, copied_rows = jax.device_put((direct, copied_rows), device)
    total = layout.total

    def execute(coords, payloads):
        if build_chi is not None:
            out = build_chi(coords, payloads)
        else:
            out = jnp.zeros((total, 3), coords.dtype)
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
        **jax.device_put(host, device),
        block_type_ind_for_rot=indices[0],
        coord_offset_for_rot=indices[1],
        max_n_rots_per_pose=int(origins.n_rots_for_pose.max(initial=0)),
        correlated_groups=groups,
        context=ConformerContext(poses),
    )
    return execute, fields


def _bind_chi(
    poses,
    packed,
    samplers,
    options,
    destinations,
    indices,
    geometry,
    src_geom,
    chi_plans,
    opth,
):
    if not chi_plans:
        for selection in destinations:
            _host_i32(selection)
        return None
    pbt = poses.packed_block_types
    fp = prepare_atom_copy_plan(pbt, [samplers[i] for i in chi_plans])
    kin_idx, chi_atoms, ring_corr = _chi_geometry(pbt, packed, poses.coords.dtype)
    sampler_ids = {
        i: fp.sampler_mapping[id(samplers[i])]
        for i in chi_plans
        if len(destinations[i]) and fp.atom_mapping.shape[1]
    }
    type_indices, target_offsets, ideal_indices = indices
    fp_arrays = fp.source_fingerprint, fp.source_atom_mapping, fp.atom_mapping
    # Flattening the device geometries would eagerly build backward scan plans.
    selections = tuple(map(_host_i32, destinations))
    selections, chi_plans, fp_arrays, opth, ideal = jax.device_put(
        (selections, chi_plans, fp_arrays, opth, packed.dofs_ideal), poses.device
    )

    def build_chi(coords, payloads):
        def chi_args(i):
            return type_indices, target_offsets, selections[i], payloads[i][1]

        ideal_flat = ideal.reshape(-1, 9)
        if ideal_flat.dtype != coords.dtype:
            ideal_flat = ideal_flat.astype(coords.dtype)
        dofs = dlpack_gather_rows(ideal_flat, ideal_indices, leading_zero=True)
        src_dofs = src_geom.inverse(coords)
        for i, chi_plan in chi_plans.items():
            if i in opth:
                copy, downstream, count = opth[i]
                dofs = copy(dofs, src_dofs, root_shift=1)
                dofs = reset_opth_dofs(
                    dofs,
                    ideal.astype(coords.dtype),
                    *chi_args(i),
                    downstream,
                    count,
                    flip=options[i][2][0],
                )
            elif i in sampler_ids:
                dofs = copy_conformer_dofs(
                    dofs,
                    src_dofs,
                    *chi_plan,
                    *fp_arrays,
                    kin_idx,
                    sampler=sampler_ids[i],
                )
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
