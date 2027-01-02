"""JAX kinematic forest, pose kinematics, move maps, and named torsion updates."""

from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.chemical.packed import PackedBlockTypesData
from tmol_core.kinematics import (
    BondDOFTypes,
    KinematicForestIndices,
    n_movable_jump_dof_types,
    prepare_kinematic_forest,
)
from tmol_core.kinematics.fold_forest import EdgeType, FoldForest  # noqa: F401
from tmol_core.kinematics.move_map import (  # noqa: F401
    CartesianMoveMap,
    MoveMap as CoreMoveMap,
)
from tmol_core.kinematics.scan_ordering import ScanOrdering, ScanPlan
from tmol_core.kinematics.torsion_updates import (  # noqa: F401
    collect_torsion_labels,
    controlling_node,
    controlling_node_and_atoms,
    layer_torsion_deltas,
    plan_torsion_updates,
    require_bonded_node,
    set_named_torsions,
)
from tmol_core._host_ops import HostCall
from tmol_jax._host import invoke
from tmol_jax.types import pytree_dataclass
from ._native import forward_coordinates, inverse_coordinates

_OPERATIONS = dict(
    get_children=HostCall.GET_CHILDREN,
    create_minimizer_map=HostCall.CREATE_MINIMIZER_MAP,
    assemble_pose=HostCall.ASSEMBLE_POSE,
    inverse_kinematics=HostCall.INVERSE_KINEMATICS,
)
_STENCIL_FIELDS = tuple(
    "jump_atom parents dof_type n_gens scan_path_seg_that_builds_output_conn "
    "nodes_for_gen n_scan_path_segs scan_path_seg_starts scan_path_seg_is_real "
    "scan_path_seg_is_inter_block scan_path_seg_lengths".split()
)
_HOST_ASM_FIELDS = (
    "n_atoms",
    "atom_is_real",
    "n_conn",
    "conn_atom",
    "polymeric_conn_inds",
)
_HOST_MM_FIELDS = tuple(
    "n_atoms n_torsions torsion_uaids is_torsion_mc which_mcsc_torsions "
    "atom_downstream_of_conn".split()
)
_FOREST_ATTRS = ("_indices", "_arrays", "_ordering", "_device_binding")
_COORD_ATTRS = ("initial_dofs", "_reference_angles", "_tree", "_forward", "_backward")
_POSE_KIN_ATTRS = tuple(
    "forest _pose _host_data _pose_topology atom_ids block_in_and_first_out "
    "keep_atom_fixed atom_for_jump atom_for_root_jump".split()
)


def _set_attrs(obj, names, values):
    for name, val in zip(names, values, strict=True):
        object.__setattr__(obj, name, val)


class NativePosePlanner:
    """Host execution protocol consumed by shared topology preparation."""

    def __getattr__(self, name):
        try:
            return partial(invoke, _OPERATIONS[name])
        except KeyError as error:
            raise AttributeError(name) from error


class MoveMap(CoreMoveMap):
    """NumPy movement selections, prepared before JAX coordinate execution."""

    __slots__ = ()

    def __init__(
        self,
        n_poses,
        max_n_blocks,
        max_n_named_torsions,
        max_n_atoms_per_block,
        *,
        device=None,
    ):
        del device
        super().__init__(
            n_poses, max_n_blocks, max_n_named_torsions, max_n_atoms_per_block
        )

    @classmethod
    def from_pose_stack(cls, pose, *, device=None):
        """Construct a pose-sized map with every degree of freedom disabled."""
        del device
        return cls(
            pose.n_poses,
            pose.max_n_blocks,
            pose.packed_block_types.max_n_torsions,
            pose.max_n_atoms_per_block,
        )


@dataclass(frozen=True, eq=False, init=False)
class KinematicForest:
    """Validate a forest once and initialize DOFs for changing coordinates."""

    _indices: object = field(repr=False)
    _arrays: tuple = field(repr=False)
    _ordering: object = field(repr=False)
    _device_binding: object = field(repr=False)

    def __init__(
        self,
        parent,
        frame_x,
        frame_y,
        frame_z,
        doftype,
        *,
        device=None,
        scan_ordering=None,
        _prevalidated=False,
    ):
        fields = parent, frame_x, frame_y, frame_z, doftype
        if _prevalidated:
            indices = KinematicForestIndices(*(np.asarray(v, np.int32) for v in fields))
        else:
            indices = prepare_kinematic_forest(*fields)
            if scan_ordering is not None:
                from tmol_core.kinematics.scan_ordering import validate_scan_plan

                def _val(plan, rev):
                    return validate_scan_plan(
                        indices.parent, plan.nodes, plan.scans, plan.gens, reverse=rev
                    )

                scan_ordering = ScanOrdering(
                    _val(scan_ordering.forward, False),
                    _val(scan_ordering.backward, True),
                )
        arrays = jax.device_put((*self._host_frames(indices), indices.doftype), device)
        _set_attrs(self, _FOREST_ATTRS, (indices, arrays, scan_ordering, None))

    def _cached_binding_arrays(self):
        if self._device_binding is None:
            from tmol_core.kinematics.scan_ordering import prepare_scan_ordering

            idx, dev = self._indices, self.device
            nodes = np.arange(self.n_nodes, dtype=np.int32)
            tree = np.column_stack((nodes, idx.doftype, *self._host_frames(idx)))
            ordering = self._ordering or prepare_scan_ordering(idx.parent)
            fwd, bwd = ordering.forward, ordering.backward
            tree, forward, backward = jax.device_put(
                (tree, (fwd.nodes, fwd.scans), (bwd.nodes, bwd.scans)), dev
            )
            binding = tree, (*forward, fwd.gens), (*backward, bwd.gens)
            object.__setattr__(self, "_device_binding", binding)
        return self._device_binding

    @staticmethod
    def _host_frames(idx):
        return idx.parent, idx.frame_x, idx.frame_y, idx.frame_z

    @property
    def n_nodes(self):
        return self._indices.n_nodes

    @property
    def device(self):
        return self._arrays[0].device

    def bind(self, reference_dofs):
        return KinematicCoordinates(self, reference_dofs)

    def inverse(self, coords):
        return inverse_coordinates(jnp.asarray(coords), self._arrays)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False, init=False)
class KinematicCoordinates:
    """A fixed forest and reference frame, mapping movable DOFs to coordinates."""

    initial_dofs: object
    _reference_angles: object = field(repr=False)
    _tree: object = field(repr=False)
    _forward: tuple = field(repr=False)
    _backward: tuple = field(repr=False)

    def __init__(self, forest, reference_dofs):
        is_jax = isinstance(reference_dofs, jax.Array)
        ref = reference_dofs if is_jax else np.array(reference_dofs, copy=True)
        if ref.dtype not in (np.float32, np.float64):
            raise TypeError("kinematic initialization requires float32 or float64")
        if ref.shape != (forest.n_nodes, 9):
            raise ValueError("kinematic initialization must have shape (nodes, 9)")
        ref_dev = jax.device_put(ref, forest.device)
        if not is_jax and ref_dev.dtype != ref.dtype:
            raise ValueError("enable JAX float64 before binding float64 DOFs")
        tree_dev, fwd, bwd = forest._cached_binding_arrays()
        split = n_movable_jump_dof_types
        _set_attrs(
            self,
            _COORD_ATTRS,
            (ref_dev[:, :split], ref_dev[:, split:], tree_dev, fwd, bwd),
        )

    def __call__(self, dofs):
        dofs = jnp.asarray(dofs)
        if dofs.shape != self.initial_dofs.shape:
            raise ValueError("movable DOFs must have shape (nodes, 6)")
        if dofs.dtype != self.initial_dofs.dtype:
            raise TypeError("movable DOF dtype must match the bound initialization")
        full = jnp.concatenate((dofs, self._reference_angles), axis=1)
        return forward_coordinates(full, self._tree, self._forward, self._backward)

    def tree_flatten(self):
        gens = tuple(
            tuple(map(tuple, p[2].tolist())) for p in (self._forward, self._backward)
        )
        children = (
            self.initial_dofs,
            self._reference_angles,
            self._tree,
            *self._forward[:2],
            *self._backward[:2],
        )
        return children, gens

    @classmethod
    def tree_unflatten(cls, generations, children):
        result = object.__new__(cls)
        plans = (
            (*children[3:5], np.asarray(generations[0], np.int32).reshape(-1, 2)),
            (*children[5:7], np.asarray(generations[1], np.int32).reshape(-1, 2)),
        )
        _set_attrs(result, _COORD_ATTRS, (*children[:3], *plans))
        return result


def _prepare_palette(pbt):
    from tmol_core.kinematics.chemical import prepare_packed_kinematic_stencils

    if not hasattr(pbt, "_kinematic_preparation"):
        host = getattr(pbt, "_host_data", None)
        if host is None or host.max_n_conn < pbt.max_n_conn:
            host = PackedBlockTypesData.from_restypes(
                pbt.chem_db, pbt.active_block_types, min_n_conn=pbt.max_n_conn
            )
        stencils = prepare_packed_kinematic_stencils(
            host.active_block_types,
            max_n_atoms=host.max_n_atoms,
            max_n_conn=host.max_n_conn,
            max_n_torsions=host.max_n_torsions,
        )
        pbt._kinematic_preparation = (host, stencils)
    return pbt._kinematic_preparation


def _prepare_pose(pose, fold_forest):
    from tmol_core.kinematics.pose import validate_pose_kinematics_inputs

    host, stencils = _prepare_palette(pose.packed_block_types)
    raw = (
        pose.block_coord_offset,
        pose.block_type_ind,
        pose.inter_residue_connections,
        fold_forest.edges,
    )
    offsets, kinds, conns, edges = map(np.asarray, raw)
    validate_pose_kinematics_inputs(
        kinds,
        offsets,
        conns,
        edges,
        host.n_atoms,
        host.n_conn,
        host.polymeric_conn_inds,
        pose.max_n_atoms_per_pose,
    )
    head = (pose.max_n_atoms_per_pose, offsets, kinds, conns, edges)
    host_args = tuple(getattr(host, n) for n in _HOST_ASM_FIELDS)
    sten_args = tuple(stencils[n] for n in _STENCIL_FIELDS)
    seg_out = stencils["scan_path_seg_that_builds_output_conn"]
    tail = (edges, kinds, conns, seg_out, host.polymeric_conn_inds, host.n_conn)
    values = NativePosePlanner().assemble_pose(*head, *host_args, *sten_args, *tail)
    return values, (offsets, kinds, conns)


@dataclass(frozen=True, eq=False, init=False)
class PoseStackKinematics:
    """Prepare molecular kinematics once from exact pose chemistry and topology."""

    forest: KinematicForest
    atom_ids: object
    keep_atom_fixed: object
    block_in_and_first_out: object
    atom_for_jump: object
    atom_for_root_jump: object
    _pose: object = field(repr=False)
    _host_data: tuple = field(repr=False)
    _pose_topology: tuple = field(repr=False)

    def __init__(self, pose, fold_forest=None):
        c = pose.coords
        if c.ndim != 3 or c.shape[0] != pose.n_poses or c.shape[2] != 3:
            raise ValueError("pose coordinates must have shape (poses, atoms, 3)")
        if fold_forest is None:
            fold_forest = FoldForest.reasonable_fold_forest(pose)
        values, pose_topology = _prepare_pose(pose, fold_forest)
        ids, kinds, parent, fx, fy, fz = values[:6]
        ordering = ScanOrdering(ScanPlan(*values[6:9]), ScanPlan(*values[9:12]))
        forest = KinematicForest(
            parent,
            fx,
            fy,
            fz,
            kinds,
            device=pose.device,
            scan_ordering=ordering,
            _prevalidated=True,
        )
        dev_arrays = jax.device_put((ids, *values[12:]), pose.device)
        _set_attrs(
            self,
            _POSE_KIN_ATTRS,
            (forest, pose, values, pose_topology, *dev_arrays),
        )

    def _coordinates(self, coords):
        dtype = getattr(coords, "dtype", None)
        coords = self._pose.coords if coords is None else jnp.asarray(coords)
        if dtype is not None and coords.dtype != dtype:
            raise ValueError("enable JAX float64 before using float64 coordinates")
        if coords.shape != self._pose.coords.shape:
            raise ValueError("coordinate shape must match the prepared pose")
        return jax.device_put(coords, self.forest.device)

    def inverse(self, coords=None):
        return self._inverse(self._coordinates(coords))

    def _inverse(self, coords):
        root = jnp.zeros((1, 3), dtype=coords.dtype, device=self.forest.device)
        flat = coords.reshape((-1, 3))[self.atom_ids[1:]]
        return self.forest.inverse(jnp.concatenate((root, flat), axis=0))

    def bind(self, coords=None, *, kin_dtype=None):
        coords = self._coordinates(coords)
        kin_coords = coords
        if kin_dtype is not None:
            dtype = jnp.dtype(kin_dtype)
            if dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
                raise TypeError("kin_dtype must be float32 or float64")
            if dtype == jnp.dtype("float64") and not jax.config.x64_enabled:
                raise ValueError("enable JAX float64 before using float64 kinematics")
            kin_coords = coords.astype(dtype)
        return PoseCoordinates(
            self.forest.bind(self._inverse(kin_coords)), self.atom_ids[1:], coords
        )

    def resolve_move_map(self, move_map, *, _return_host=False):
        pose = self._pose
        host, _ = _prepare_palette(pose.packed_block_types)
        mm_dims = (
            move_map.n_poses,
            move_map.max_n_blocks,
            move_map.max_n_named_torsions,
            move_map.max_n_atoms_per_block,
        )
        pose_dims = (
            pose.n_poses,
            pose.max_n_blocks,
            host.max_n_torsions,
            pose.max_n_atoms_per_block,
        )
        if mm_dims != pose_dims:
            raise ValueError("MoveMap dimensions must match the prepared pose")
        d = self._host_data
        head = (d[0], d[2], d[1], pose.max_n_atoms_per_pose, *self._pose_topology)
        tail = (d[14], d[15], d[13], *(getattr(host, n) for n in _HOST_MM_FIELDS))
        mask = NativePosePlanner().create_minimizer_map(
            *head, *tail, *move_map.native_arguments
        )
        if mask[:, 6:].any():
            raise ValueError("reference rotations cannot be movable DOFs")
        res = mask[:, :6]
        return res if _return_host else jax.device_put(res, self.forest.device)


@pytree_dataclass
class PoseCoordinates:
    """Map movable DOFs [nodes,6] to the original padded pose coordinates."""

    _mapping: object
    _atom_ids: jax.Array
    _coordinates: jax.Array

    @property
    def initial_dofs(self):
        return self._mapping.initial_dofs

    def __call__(self, dofs):
        coords, ref = self._mapping(dofs), self._coordinates
        return (
            ref.reshape((-1, 3))
            .at[self._atom_ids]
            .set(coords[1:].astype(ref.dtype))
            .reshape(ref.shape)
        )


def _node_and_atoms_resolver(pose_stack, kin):
    host, _ = _prepare_palette(pose_stack.packed_block_types)
    ids, max_at = kin._host_data[0][1:], pose_stack.max_n_pose_atoms
    kfo = np.full(pose_stack.n_poses * max_at, -1, np.int32)
    kfo[ids] = np.arange(1, len(ids) + 1)
    return partial(
        controlling_node_and_atoms,
        np.asarray(pose_stack.block_type_ind),
        host.torsion_uaids,
        np.asarray(pose_stack.block_coord_offset),
        np.asarray(pose_stack.inter_residue_connections),
        host.atom_downstream_of_conn,
        max_at,
        kfo,
        kin._host_data[2],
        kin._host_data[1],
    )


def torsion_labels(pose_stack, kin_module, pose):
    """Author residue labels and forest nodes for bonded named torsions."""
    resolve = _node_and_atoms_resolver(pose_stack, kin_module)
    labels, nodes = collect_torsion_labels(
        pose_stack,
        pose,
        lambda p, b, t: resolve(p, b, t)[0],
        kin_module.forest._indices.doftype,
    )
    return labels, jax.device_put(np.asarray(nodes, np.int32), jax.devices("cpu")[0])


def _apply_torsion_deltas(
    pose_stack, requests, deltas, fold_forest=None, *, targets=None
):
    kin = PoseStackKinematics(pose_stack, fold_forest)
    mapping = kin.bind()
    dofs, parents, doftype = mapping.initial_dofs, kin._host_data[2], kin._host_data[1]
    nodes, layers = plan_torsion_updates(
        requests, _node_and_atoms_resolver(pose_stack, kin), parents, doftype
    )
    if len(layers) > 1 and targets is None:
        raise ValueError("coupled cross-cut torsion updates require target angles")
    cur, dev = pose_stack, dofs.device
    for idx, layer in enumerate(layers or [[]]):
        if layer:
            ld = (
                [deltas[i] for i in layer]
                if idx == 0
                else layer_torsion_deltas(cur, requests, targets, layer)
            )
            n_idx, updates = jax.device_put(
                (
                    np.asarray([nodes[i] for i in layer], np.int32),
                    np.asarray(ld, dofs.dtype),
                ),
                dev,
            )
            dofs = dofs.at[n_idx, BondDOFTypes.phi_c].add(updates)
        cur = cur.replace(coords=mapping(dofs))
    return cur
