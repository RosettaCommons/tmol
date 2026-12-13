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
from tmol_core.kinematics.torsion_updates import (
    controlling_node,
    is_bonded_node,
    require_bonded_node,
    set_named_torsions_common,
)
from tmol_core.pose.query import _measure_torsions, _torsion_requests, residue_label
from tmol_jax._host import invoke
from tmol_jax.types import pytree_dataclass
from ._native import forward_coordinates, inverse_coordinates

_OPERATIONS = {
    "get_children": 2,
    "create_minimizer_map": 8,
    "assemble_pose": 10,
    "inverse_kinematics": 11,
}

_STENCIL_FIELDS = (
    "jump_atom",
    "parents",
    "dof_type",
    "n_gens",
    "scan_path_seg_that_builds_output_conn",
    "nodes_for_gen",
    "n_scan_path_segs",
    "scan_path_seg_starts",
    "scan_path_seg_is_real",
    "scan_path_seg_is_inter_block",
    "scan_path_seg_lengths",
)


class NativePosePlanner:
    """Host execution protocol consumed by shared topology preparation."""

    def __getattr__(self, name):
        try:
            operation = _OPERATIONS[name]
        except KeyError as error:
            raise AttributeError(name) from error
        return partial(invoke, operation)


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
        if _prevalidated:
            indices = KinematicForestIndices(
                *(
                    np.asarray(v, dtype=np.int32)
                    for v in (parent, frame_x, frame_y, frame_z, doftype)
                )
            )
        else:
            indices = prepare_kinematic_forest(
                parent, frame_x, frame_y, frame_z, doftype
            )
            if scan_ordering is not None:
                from tmol_core.kinematics.scan_ordering import validate_scan_plan

                scan_ordering = ScanOrdering(
                    *(
                        validate_scan_plan(
                            indices.parent,
                            plan.nodes,
                            plan.scans,
                            plan.gens,
                            reverse=rev,
                        )
                        for plan, rev in (
                            (scan_ordering.forward, False),
                            (scan_ordering.backward, True),
                        )
                    )
                )
        arrays = tuple(
            jax.device_put(getattr(indices, n), device)
            for n in ("parent", "frame_x", "frame_y", "frame_z", "doftype")
        )
        for name, val in (
            ("_indices", indices),
            ("_arrays", arrays),
            ("_ordering", scan_ordering),
            ("_device_binding", None),
        ):
            object.__setattr__(self, name, val)

    def _cached_binding_arrays(self):
        if self._device_binding is None:
            from tmol_core.kinematics.scan_ordering import prepare_scan_ordering

            idx, dev = self._indices, self.device
            tree = np.column_stack(
                (
                    np.arange(self.n_nodes, dtype=np.int32),
                    idx.doftype,
                    idx.parent,
                    idx.frame_x,
                    idx.frame_y,
                    idx.frame_z,
                )
            )
            ordering = self._ordering or prepare_scan_ordering(idx.parent)
            plans = tuple(
                (jax.device_put(p.nodes, dev), jax.device_put(p.scans, dev), p.gens)
                for p in (ordering.forward, ordering.backward)
            )
            object.__setattr__(
                self, "_device_binding", (jax.device_put(tree, dev), *plans)
            )
        return self._device_binding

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
        for name, val in (
            ("initial_dofs", ref_dev[:, :n_movable_jump_dof_types]),
            ("_reference_angles", ref_dev[:, n_movable_jump_dof_types:]),
            ("_tree", tree_dev),
            ("_forward", fwd),
            ("_backward", bwd),
        ):
            object.__setattr__(self, name, val)

    def __call__(self, dofs):
        dofs = jnp.asarray(dofs)
        if dofs.shape != self.initial_dofs.shape:
            raise ValueError("movable DOFs must have shape (nodes, 6)")
        if dofs.dtype != self.initial_dofs.dtype:
            raise TypeError("movable DOF dtype must match the bound initialization")
        return forward_coordinates(
            jnp.concatenate((dofs, self._reference_angles), axis=1),
            self._tree,
            self._forward,
            self._backward,
        )

    def tree_flatten(self):
        gens = tuple(
            tuple(map(tuple, p[2].tolist())) for p in (self._forward, self._backward)
        )
        return (
            self.initial_dofs,
            self._reference_angles,
            self._tree,
            *self._forward[:2],
            *self._backward[:2],
        ), gens

    @classmethod
    def tree_unflatten(cls, generations, children):
        result = object.__new__(cls)
        for name, val in zip(
            ("initial_dofs", "_reference_angles", "_tree"), children[:3]
        ):
            object.__setattr__(result, name, val)
        for i, name in enumerate(("_forward", "_backward")):
            object.__setattr__(
                result,
                name,
                (
                    *children[3 + 2 * i : 5 + 2 * i],
                    np.asarray(generations[i], dtype=np.int32).reshape(-1, 2),
                ),
            )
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
    offsets, kinds, conns, edges = map(
        np.asarray,
        (
            pose.block_coord_offset,
            pose.block_type_ind,
            pose.inter_residue_connections,
            fold_forest.edges,
        ),
    )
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
    values = NativePosePlanner().assemble_pose(
        pose.max_n_atoms_per_pose,
        offsets,
        kinds,
        conns,
        edges,
        host.n_atoms,
        host.atom_is_real,
        host.n_conn,
        host.conn_atom,
        host.polymeric_conn_inds,
        *(stencils[n] for n in _STENCIL_FIELDS),
        edges,
        kinds,
        conns,
        stencils["scan_path_seg_that_builds_output_conn"],
        host.polymeric_conn_inds,
        host.n_conn,
    )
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
        if (
            pose.coords.ndim != 3
            or pose.coords.shape[0] != pose.n_poses
            or pose.coords.shape[2] != 3
        ):
            raise ValueError("pose coordinates must have shape (poses, atoms, 3)")
        if fold_forest is None:
            fold_forest = FoldForest.reasonable_fold_forest(pose)
        values, pose_topology = _prepare_pose(pose, fold_forest)
        ids, kinds, parent, frame_x, frame_y, frame_z = values[:6]
        forest = KinematicForest(
            parent,
            frame_x,
            frame_y,
            frame_z,
            kinds,
            device=pose.device,
            scan_ordering=ScanOrdering(ScanPlan(*values[6:9]), ScanPlan(*values[9:12])),
            _prevalidated=True,
        )
        for name, val in (
            ("forest", forest),
            ("_pose", pose),
            ("_host_data", values),
            ("_pose_topology", pose_topology),
        ):
            object.__setattr__(self, name, val)
        for name, arr in zip(
            (
                "atom_ids",
                "block_in_and_first_out",
                "keep_atom_fixed",
                "atom_for_jump",
                "atom_for_root_jump",
            ),
            (ids, *values[12:]),
        ):
            object.__setattr__(self, name, jax.device_put(arr, pose.device))

    def _coordinates(self, coords):
        dtype = getattr(coords, "dtype", None)
        coords = self._pose.coords if coords is None else jnp.asarray(coords)
        if dtype is not None and coords.dtype != dtype:
            raise ValueError("enable JAX float64 before using float64 coordinates")
        if coords.shape != self._pose.coords.shape:
            raise ValueError("coordinate shape must match the prepared pose")
        return jax.device_put(coords, self.forest.device)

    def inverse(self, coords=None):
        coords = self._coordinates(coords)
        root = jnp.zeros((1, 3), dtype=coords.dtype, device=self.forest.device)
        return self.forest.inverse(
            jnp.concatenate((root, coords.reshape((-1, 3))[self.atom_ids[1:]]), axis=0)
        )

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
            self.forest.bind(self.inverse(kin_coords)), self.atom_ids[1:], coords
        )

    def resolve_move_map(self, move_map, *, _return_host=False):
        pose = self._pose
        host, stencils = _prepare_palette(pose.packed_block_types)
        if (
            move_map.n_poses,
            move_map.max_n_blocks,
            move_map.max_n_named_torsions,
            move_map.max_n_atoms_per_block,
        ) != (
            pose.n_poses,
            pose.max_n_blocks,
            host.max_n_torsions,
            pose.max_n_atoms_per_block,
        ):
            raise ValueError("MoveMap dimensions must match the prepared pose")
        data = self._host_data
        offsets, kinds, conns = self._pose_topology
        mask = NativePosePlanner().create_minimizer_map(
            data[0],
            pose.max_n_atoms_per_pose,
            offsets,
            kinds,
            conns,
            data[12],
            data[14],
            data[15],
            data[13],
            host.n_torsions,
            stencils["uaid_for_torsion_by_inconn"],
            host.is_torsion_mc,
            host.which_mcsc_torsions,
            host.atom_downstream_of_conn,
            *move_map.native_arguments,
        )
        if mask[:, 6:].any():
            raise ValueError("reference rotations cannot be movable DOFs")
        return (
            mask[:, :6]
            if _return_host
            else jax.device_put(mask[:, :6], self.forest.device)
        )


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
        coordinates = self._mapping(dofs)
        return (
            self._coordinates.reshape((-1, 3))
            .at[self._atom_ids]
            .set(coordinates[1:].astype(self._coordinates.dtype))
            .reshape(self._coordinates.shape)
        )


def _node_resolver(pose_stack, kin):
    host, stencils = _prepare_palette(pose_stack.packed_block_types)
    ids = kin._host_data[0][1:]
    kfo_for_atom = np.full(
        pose_stack.n_poses * pose_stack.max_n_pose_atoms, -1, np.int32
    )
    kfo_for_atom[ids] = np.arange(1, len(ids) + 1)
    metadata = (
        np.asarray(pose_stack.block_type_ind),
        kin._host_data[12],
        stencils["uaid_for_torsion_by_inconn"],
        np.asarray(pose_stack.block_coord_offset),
        np.asarray(pose_stack.inter_residue_connections),
        host.atom_downstream_of_conn,
        pose_stack.max_n_pose_atoms,
        kfo_for_atom,
    )
    return lambda pose, block, torsion: controlling_node(
        *metadata, pose, block, torsion
    )


def torsion_labels(pose_stack, kin_module, pose):
    """Author residue labels and forest nodes for bonded named torsions."""
    resolve = _node_resolver(pose_stack, kin_module)
    kinds = kin_module.forest._indices.doftype
    labels, nodes = [], []
    for _, block, torsion, name in _torsion_requests(pose_stack, pose, None, None):
        node = resolve(pose, block, torsion)
        if is_bonded_node(node, kinds):
            labels.append(f"{residue_label(pose_stack, pose, block)} {name}")
            nodes.append(node)
    return labels, jax.device_put(np.asarray(nodes, np.int32), jax.devices("cpu")[0])


def _apply_torsion_deltas(pose_stack, requests, deltas, fold_forest=None):
    kin = PoseStackKinematics(pose_stack, fold_forest)
    mapping = kin.bind()
    dofs = mapping.initial_dofs
    resolve = _node_resolver(pose_stack, kin)
    nodes, values = [], []
    doftype = kin.forest._indices.doftype
    for request, delta in zip(requests, deltas):
        node = resolve(*request[:3])
        require_bonded_node(node, doftype, request)
        nodes.append(node)
        values.append(delta)
    if nodes:
        node_arr = np.asarray(nodes, dtype=np.int32)
        delta_arr = np.asarray(values, dtype=dofs.dtype)
        uniq_nodes, inv = np.unique(node_arr, return_inverse=True)
        accum = np.zeros(uniq_nodes.shape, dtype=dofs.dtype)
        np.add.at(accum, inv, delta_arr)
        device = dofs.device
        dofs = dofs.at[jax.device_put(uniq_nodes, device), BondDOFTypes.phi_c].add(
            jax.device_put(accum, device)
        )
    return pose_stack.replace(coords=mapping(dofs))


def set_named_torsions(
    pose_stack, poses, blocks, names, values, degrees=True, fold_forest=None
):
    """Set scalar or batched named torsions, preserving chemistry and input."""
    return set_named_torsions_common(
        pose_stack,
        poses,
        blocks,
        names,
        values,
        degrees,
        fold_forest,
        requests_fn=_torsion_requests,
        measure_fn=_measure_torsions,
        apply_fn=_apply_torsion_deltas,
    )
