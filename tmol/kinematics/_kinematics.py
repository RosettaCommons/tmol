"""Torch kinematic datatypes, scan ordering, move maps, modules, and torsion updates."""

from collections.abc import Iterable

import attr
import attrs
import numpy
from numpy.typing import ArrayLike
import torch

from tmol_core.pose.pose_stack import PoseStack
from tmol.types._array import NDArray
from tmol.types._attrs import ConvertAttrs, ValidateAttrs
from tmol.types._functional import _convert_args, _validate_args
from tmol.types._tensor import TensorGroup
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol_core.kinematics import (  # noqa: F401
    BondDOFTypes,
    JumpDOFTypes,
    NodeType,
    chemical as _core_chemical_kinematics,
    n_movable_bond_dof_types,
    n_movable_jump_dof_types,
    prepare_kinematic_forest,
    scan_ordering as _core_scan_ordering,
)
from tmol_core.kinematics.fold_forest import EdgeType, FoldForest  # noqa: F401
from tmol_core.kinematics.move_map import (  # noqa: F401
    CartesianMoveMap,
    MoveMap as CoreMoveMap,
)
from tmol_core.kinematics.torsion_updates import (
    controlling_node,
    is_bonded_node,
    require_bonded_node,
    set_named_torsions_common,
)
from tmol_core.pose.query import (
    _IndexSelection,
    _measure_torsions,
    _torsion_requests,
    residue_label,
)

# Re-exported chemical/scan helpers for legacy test & internal callers.
BTGenerationalSegScanPathSegs = _core_chemical_kinematics.BTGenerationalSegScanPathSegs
ResidueKinforestData = _core_chemical_kinematics.ResidueKinforestData
_handle_case_on_primary_exit_path = (
    _core_chemical_kinematics._handle_case_on_primary_exit_path
)
_handle_case_of_no_exit_scan_path_segment = (
    _core_chemical_kinematics._handle_case_of_no_exit_scan_path_segment
)
_record_scan_path_segments = _core_chemical_kinematics._record_scan_path_segments
_annotate_block_type_for_in_and_out_pair = (
    _core_chemical_kinematics._annotate_block_type_for_in_and_out_pair
)
_mark_kin_uaids_controlling_torsions = (
    _core_chemical_kinematics._mark_kin_uaids_controlling_torsions
)
_gather_scan_path_data = _core_chemical_kinematics._gather_scan_path_data
_bond_csgraph = _core_chemical_kinematics._bond_csgraph
_tree_bond_indices = _core_chemical_kinematics._tree_bond_indices
_block_group_kinforest_data = _core_chemical_kinematics._block_group_kinforest_data
_annotate_block_type_with_residue_kinforest_data = (
    _core_chemical_kinematics._annotate_block_type_with_residue_kinforest_data
)
_annotate_block_type_with_gen_scan_path_segs = (
    _core_chemical_kinematics._annotate_block_type_with_gen_scan_path_segs
)
_get_children = _core_scan_ordering._get_children
_get_scans = _core_scan_ordering._get_scans

_FOREST_INDEX_NAMES = ("parent", "frame_x", "frame_y", "frame_z", "doftype")
CoordArray = Tensor[torch.double][:, 3]


@attrs.define(auto_attribs=True, frozen=True)
class KinForest(TensorGroup, ConvertAttrs):
    """Frozen collection of atom-level kinematic trees indexed in KFO."""

    id: Tensor[torch.int32][...]
    doftype: Tensor[torch.int32][...]
    parent: Tensor[torch.int32][...]
    frame_x: Tensor[torch.int32][...]
    frame_y: Tensor[torch.int32][...]
    frame_z: Tensor[torch.int32][...]

    def to_host_indices(self):
        """Snapshot and validate native indices outside tensor execution."""
        return prepare_kinematic_forest(
            *(getattr(self, n).detach().cpu().numpy() for n in _FOREST_INDEX_NAMES)
        )

    @classmethod
    def from_host_indices(cls, id, indices, device=None):
        """Create a Torch forest from common host metadata and target atom IDs."""
        indices = prepare_kinematic_forest(
            *(getattr(indices, n) for n in _FOREST_INDEX_NAMES)
        )
        if id.dtype != torch.int32 or id.ndim != 1 or len(id) != indices.n_nodes:
            raise ValueError("id must be an int32 vector with one entry per node")
        dev = id.device if device is None else device
        return cls(
            id=id.to(dev),
            **{
                n: torch.from_numpy(getattr(indices, n).copy()).to(dev)
                for n in _FOREST_INDEX_NAMES
            },
        )

    @classmethod
    @_convert_args
    def node(
        cls,
        id: int,
        doftype: NodeType,
        parent: int,
        frame_x: int,
        frame_y: int,
        frame_z: int,
    ):
        """Construct a single node from element values."""
        return cls(
            id=torch.Tensor([id]),
            doftype=torch.Tensor([doftype]),
            parent=torch.Tensor([parent]),
            frame_x=torch.Tensor([frame_x]),
            frame_y=torch.Tensor([frame_y]),
            frame_z=torch.Tensor([frame_z]),
        )

    @classmethod
    def root_node(cls):
        """The global/root kinematic node at KinForest[0]."""
        return cls.node(
            id=-1, doftype=NodeType.root, parent=0, frame_x=0, frame_y=0, frame_z=0
        )


@attrs.define(auto_attribs=True, frozen=True)
class KinForestScanData(TensorGroup, ConvertAttrs):
    """Node, scan-start, and generation-start tensors for a kinematic scan."""

    nodes: Tensor[torch.int]
    scans: Tensor[torch.int]
    gens: Tensor[torch.int]


@attrs.define(auto_attribs=True, frozen=True)
class KinematicModuleData:
    """Topology and traversal tensors required by a pose kinematics module."""

    forest: KinForest
    scan_data_fw: KinForestScanData
    scan_data_bw: KinForestScanData
    block_in_and_first_out: Tensor[torch.int][:, :]
    keep_atom_fixed: Tensor[torch.bool][:, :]
    pose_stack_atom_for_jump: Tensor[torch.int][:, :, 2]
    pose_stack_atom_for_root_jump: Tensor[torch.int][:, 2]


@attrs.define(auto_attribs=True, slots=True, frozen=True)
class BondDOF(TensorGroup, ConvertAttrs):
    """Bond DOF view of :class:`KinDOF`."""

    raw: Tensor[torch.double][..., 4]
    phi_p = property(lambda self: self.raw[..., BondDOFTypes.phi_p])
    theta = property(lambda self: self.raw[..., BondDOFTypes.theta])
    d = property(lambda self: self.raw[..., BondDOFTypes.d])
    phi_c = property(lambda self: self.raw[..., BondDOFTypes.phi_c])


@attrs.define(auto_attribs=True, slots=True, frozen=True)
class JumpDOF(TensorGroup, ConvertAttrs):
    """Jump DOF view of :class:`KinDOF`."""

    raw: Tensor[torch.double][..., 9]
    RBx = property(lambda self: self.raw[..., JumpDOFTypes.RBx])
    RBy = property(lambda self: self.raw[..., JumpDOFTypes.RBy])
    RBz = property(lambda self: self.raw[..., JumpDOFTypes.RBz])
    RBdel_alpha = property(lambda self: self.raw[..., JumpDOFTypes.RBdel_alpha])
    RBdel_beta = property(lambda self: self.raw[..., JumpDOFTypes.RBdel_beta])
    RBdel_gamma = property(lambda self: self.raw[..., JumpDOFTypes.RBdel_gamma])
    RBalpha = property(lambda self: self.raw[..., JumpDOFTypes.RBalpha])
    RBbeta = property(lambda self: self.raw[..., JumpDOFTypes.RBbeta])
    RBgamma = property(lambda self: self.raw[..., JumpDOFTypes.RBgamma])


@attrs.define(auto_attribs=True, slots=True, frozen=True)
class KinDOF(TensorGroup, ConvertAttrs):
    """Internal coordinate buffer ``[n, 9]`` with bond and jump views."""

    raw: Tensor[torch.double][..., 9]

    @property
    def bond(self):
        return BondDOF(raw=self.raw[..., :4])

    @property
    def jump(self):
        return JumpDOF(raw=self.raw[..., :9])

    def clone(self):
        return KinDOF(raw=self.raw.clone())


@attrs.define
class PBTGenerationalSegScanPathSegs:
    jump_atom: NDArray[numpy.int64][:]
    parents: Tensor[torch.int32][:, :, :]
    dof_type: Tensor[torch.int32][:, :, :]
    input_conn_atom: Tensor[torch.int32][:, :]
    n_gens: Tensor[torch.int32][:, :, :]
    n_nodes_for_gen: Tensor[torch.int32][:, :, :, :]
    nodes_for_gen: Tensor[torch.int32][:, :, :, :, :]
    n_scan_path_segs: Tensor[torch.int32][:, :, :, :]
    scan_path_seg_that_builds_output_conn: NDArray[numpy.int64][:, :, :, :, 2]
    scan_path_seg_starts: Tensor[torch.int32][:, :, :, :, :]
    scan_path_seg_is_real: Tensor[bool][:, :, :, :, :]
    scan_path_seg_is_inter_block: Tensor[bool][:, :, :, :, :]
    scan_path_seg_lengths: Tensor[torch.int32][:, :, :, :, :]
    uaid_for_torsion_by_inconn: NDArray[numpy.int64][:, :, :, 3]
    torsion_direction: NDArray[numpy.int64][:, :, :]

    @classmethod
    def from_numpy(cls, arrays, device):
        def convert(array):
            if array.size == 0:
                return torch.empty(
                    array.shape, dtype=torch.from_numpy(array).dtype, device=device
                )
            return torch.from_numpy(array).to(device)

        return cls(**{name: convert(array) for name, array in arrays.items()})

    @classmethod
    def empty(
        cls,
        device,
        n_bt: int,
        max_n_input_types: int,
        max_n_output_types: int,
        max_n_atoms: int,
        max_n_conn: int,
        max_n_gens: int,
        max_n_scan_path_segs_per_gen: int,
        max_n_nodes_per_gen: int,
        max_n_torsions: int,
    ):
        arrays = _core_chemical_kinematics.empty_packed_kinematic_stencils(
            n_bt,
            max_n_input_types,
            max_n_output_types,
            max_n_atoms,
            max_n_conn,
            max_n_gens,
            max_n_scan_path_segs_per_gen,
            max_n_nodes_per_gen,
            max_n_torsions,
        )
        return cls.from_numpy(arrays, device)


@attr.s(auto_attribs=True, frozen=True)
class KinForestScanOrdering(ValidateAttrs):
    """Generational segmented-scan plans for forward and backward kinematics."""

    kinforest_cache_key = "__KinForestScanOrdering_cache__"
    forward_scan_paths: KinForestScanData
    backward_scan_paths: KinForestScanData

    @classmethod
    @_validate_args
    def for_kinforest(cls, kinforest):
        """Calculate and cache refold ordering over ``kinforest``."""
        if not hasattr(kinforest, cls.kinforest_cache_key):
            object.__setattr__(
                kinforest,
                cls.kinforest_cache_key,
                cls.calculate_from_kinforest(kinforest),
            )
        return getattr(kinforest, cls.kinforest_cache_key)

    @classmethod
    @_validate_args
    def calculate_from_kinforest(cls, kinforest: KinForest):
        """Build forward and backward scan plans on ``kinforest``'s device."""
        parent = kinforest.parent.cpu().numpy()
        try:
            ordering = _core_scan_ordering._scan_ordering_for_ordered_parent(parent)
        except AssertionError:
            ordering = _core_scan_ordering.prepare_scan_ordering(parent)

        def materialize(plan):
            def tensor(array):
                return torch.from_numpy(
                    array if array.flags.writeable else array.copy()
                )

            return KinForestScanData(
                nodes=tensor(plan.nodes).to(kinforest.parent.device),
                scans=tensor(plan.scans).to(kinforest.parent.device),
                gens=tensor(plan.gens),
            )

        return cls(
            forward_scan_paths=materialize(ordering.forward),
            backward_scan_paths=materialize(ordering.backward),
        )


def _annotate_packed_block_type_with_gen_scan_path_segs(pbt):
    if hasattr(pbt, "gen_seg_scan_path_segs"):
        return
    arrays = _core_chemical_kinematics.prepare_packed_kinematic_stencils(
        pbt.active_block_types,
        max_n_atoms=pbt.max_n_atoms,
        max_n_conn=pbt.max_n_conn,
        max_n_torsions=pbt.max_n_torsions,
    )
    pbt.gen_seg_scan_path_segs = PBTGenerationalSegScanPathSegs.from_numpy(
        arrays, pbt.device
    )


@_validate_args
def _construct_kin_module_data_for_pose(
    pose_stack: PoseStack,
    fold_forest_edges: Tensor[torch.int32][:, :, 4],
):
    """Construct the indexed forest and scan order for batched poses."""
    from tmol.kinematics.compiled._compiled_ops import _assemble_pose
    from tmol_core.kinematics.pose import validate_pose_kinematics_inputs

    device = pose_stack.device
    pbt = pose_stack.packed_block_types
    _annotate_packed_block_type_with_gen_scan_path_segs(pbt)
    stencils = pbt.gen_seg_scan_path_segs
    ff_edges_cpu = fold_forest_edges.cpu()
    block_type_cpu = pose_stack.block_type_ind.cpu()
    connections_cpu = pose_stack.inter_residue_connections.cpu().to(torch.int32)
    n_conn_cpu = pbt.n_conn.cpu().to(torch.int32)
    polymeric_conn_cpu = pbt.polymeric_conn_inds.cpu().to(torch.int32)
    validate_pose_kinematics_inputs(
        block_type_cpu.numpy(),
        pose_stack.block_coord_offset.cpu().numpy(),
        connections_cpu.numpy(),
        ff_edges_cpu.numpy(),
        pbt.n_atoms.cpu().numpy(),
        n_conn_cpu.numpy(),
        polymeric_conn_cpu.numpy(),
        pose_stack.max_n_pose_atoms,
    )
    (
        ids,
        doftype,
        kfo_atom_parents,
        frame_x,
        frame_y,
        frame_z,
        nodes_fw,
        scans_fw,
        gens_fw,
        nodes_bw,
        scans_bw,
        gens_bw,
        block_in_and_first_out,
        keep_atom_fixed,
        atom_for_jump,
        atom_for_root_jump,
    ) = _assemble_pose(
        pose_stack.max_n_pose_atoms,
        pose_stack.block_coord_offset,
        pose_stack.block_type_ind,
        pose_stack.inter_residue_connections,
        fold_forest_edges.to(device),
        pbt.n_atoms,
        pbt.atom_is_real,
        pbt.n_conn,
        pbt.conn_atom,
        pbt.polymeric_conn_inds,
        stencils.jump_atom,
        stencils.parents,
        stencils.dof_type,
        stencils.n_gens,
        stencils.scan_path_seg_that_builds_output_conn,
        stencils.nodes_for_gen,
        stencils.n_scan_path_segs,
        stencils.scan_path_seg_starts,
        stencils.scan_path_seg_is_real,
        stencils.scan_path_seg_is_inter_block,
        stencils.scan_path_seg_lengths,
        ff_edges_cpu,
        block_type_cpu,
        connections_cpu,
        stencils.scan_path_seg_that_builds_output_conn.cpu(),
        polymeric_conn_cpu,
        n_conn_cpu,
    )
    return KinematicModuleData(
        forest=KinForest(
            id=ids,
            doftype=doftype,
            parent=kfo_atom_parents,
            frame_x=frame_x,
            frame_y=frame_y,
            frame_z=frame_z,
        ),
        scan_data_fw=KinForestScanData(
            nodes=nodes_fw, scans=scans_fw, gens=gens_fw.cpu()
        ),
        scan_data_bw=KinForestScanData(
            nodes=nodes_bw, scans=scans_bw, gens=gens_bw.cpu()
        ),
        block_in_and_first_out=block_in_and_first_out,
        keep_atom_fixed=keep_atom_fixed,
        pose_stack_atom_for_jump=atom_for_jump,
        pose_stack_atom_for_root_jump=atom_for_root_jump,
    )


@_validate_args
def inverseKin(
    kinforest: KinForest,
    coords: CoordArray,
    *,
    requires_grad: bool = False,
) -> KinDOF:
    """Compute internal DOFs from Cartesian coordinates (inverse kinematics)."""
    from tmol.kinematics.compiled._compiled_ops import _inverse_kin

    raw_dofs = _inverse_kin(
        coords,
        kinforest.parent,
        kinforest.frame_x,
        kinforest.frame_y,
        kinforest.frame_z,
        kinforest.doftype,
    ).requires_grad_(requires_grad)
    return KinDOF(raw=raw_dofs)


class PoseStackKinematicsModule(torch.nn.Module):
    """``torch.autograd``-compatible forward kinematic operator for a ``PoseStack``."""

    def __init__(self, pose_stack: PoseStack, fold_forest: FoldForest):
        super().__init__()
        device = pose_stack.device
        _annotate_packed_block_type_with_gen_scan_path_segs(
            pose_stack.packed_block_types
        )
        ff_edges_cpu = torch.from_numpy(fold_forest.edges).to(torch.int32)
        kmd = _construct_kin_module_data_for_pose(pose_stack, ff_edges_cpu)
        self.kmd = kmd
        self.kinforest = torch.stack(
            [
                t.to(torch.int32)
                for t in (
                    kmd.forest.id,
                    kmd.forest.doftype,
                    kmd.forest.parent,
                    kmd.forest.frame_x,
                    kmd.forest.frame_y,
                    kmd.forest.frame_z,
                )
            ],
            dim=1,
        ).to(device)
        self.nodes_f = kmd.scan_data_fw.nodes.to(device)
        self.scans_f = kmd.scan_data_fw.scans.to(device)
        self.gens_f = kmd.scan_data_fw.gens
        self.nodes_b = kmd.scan_data_bw.nodes.to(device)
        self.scans_b = kmd.scan_data_bw.scans.to(device)
        self.gens_b = kmd.scan_data_bw.gens

    def forward(self, dofs: torch.Tensor) -> torch.Tensor:
        from tmol.kinematics.compiled._compiled_ops import _forward_kin_op

        return _forward_kin_op(
            dofs,
            self.nodes_f,
            self.scans_f,
            self.gens_f,
            self.nodes_b,
            self.scans_b,
            self.gens_b,
            self.kinforest,
        )


class MoveMap(CoreMoveMap[torch.Tensor]):
    """Hierarchical internal-coordinate degrees of freedom for a pose stack."""

    __slots__ = ()

    @classmethod
    def from_pose_stack(cls, pose_stack: PoseStack) -> "MoveMap":
        """Construct a move map sized for ``pose_stack`` with all movement disabled."""
        return cls(
            pose_stack.n_poses,
            pose_stack.max_n_blocks,
            pose_stack.packed_block_types.max_n_torsions,
            pose_stack.max_n_block_atoms,
            device=pose_stack.device,
        )

    @property
    def device(self) -> torch.device:
        """Device holding every movement tensor."""
        return self.move_jumps.device

    def __init__(
        self,
        n_poses: int,
        max_n_blocks: int,
        max_n_named_torsions: int,
        max_n_atoms_per_block: int,
        *,
        device: torch.device | None = None,
    ) -> None:
        dev = resolve_device(device)
        self._initialize(
            n_poses,
            max_n_blocks,
            max_n_named_torsions,
            max_n_atoms_per_block,
            lambda shape: torch.zeros(shape, dtype=torch.bool, device=dev),
        )

    @staticmethod
    def _is_boolean_selection(value):
        return isinstance(value, torch.Tensor) and value.dtype == torch.bool

    @staticmethod
    def _is_integer_selection(value):
        return isinstance(value, torch.Tensor) and value.dtype == torch.int64


class MinimizerMap:
    """Resolved per-DOF movement mask for a pose's kinematic forest."""

    dof_mask: Tensor[torch.bool][:, :, :]

    def __init__(
        self,
        pose_stack: PoseStack,
        kmd: KinematicModuleData,
        mm: MoveMap,
    ) -> None:
        from tmol.kinematics.compiled._compiled_ops import _minimizer_map_from_movemap

        pbt = pose_stack.packed_block_types
        self.dof_mask = _minimizer_map_from_movemap(
            kmd.forest.id,
            pose_stack.max_n_pose_atoms,
            pose_stack.block_coord_offset,
            pose_stack.block_type_ind,
            pose_stack.inter_residue_connections,
            kmd.block_in_and_first_out,
            kmd.pose_stack_atom_for_jump,
            kmd.pose_stack_atom_for_root_jump,
            kmd.keep_atom_fixed,
            pbt.n_torsions,
            pbt.gen_seg_scan_path_segs.uaid_for_torsion_by_inconn,
            pbt.is_torsion_mc,
            pbt.which_mcsc_torsions,
            pbt.atom_downstream_of_conn,
            *mm.native_arguments,
        )


def _controlling_kfo_node(pose_stack, kmd, kfo_for_atom, pose, block, tor_ind):
    pbt = pose_stack.packed_block_types
    return controlling_node(
        pose_stack.block_type_ind64,
        kmd.block_in_and_first_out,
        pbt.gen_seg_scan_path_segs.uaid_for_torsion_by_inconn,
        pose_stack.block_coord_offset64,
        pose_stack.inter_residue_connections64,
        pbt.atom_downstream_of_conn,
        pose_stack.max_n_pose_atoms,
        kfo_for_atom,
        pose,
        block,
        tor_ind,
    )


def torsion_labels(
    pose_stack: PoseStack, kin_module: PoseStackKinematicsModule, pose: int
) -> tuple[list[str], torch.Tensor]:
    """Labels and kinforest nodes for the named torsions of one pose driven by a bond phi_c."""
    kmd = kin_module.kmd
    ids = kmd.forest.id[1:].to(torch.int64)
    kfo_for_atom = torch.full(
        (pose_stack.n_poses * pose_stack.max_n_pose_atoms,), -1, dtype=torch.int64
    )
    kfo_for_atom[ids.cpu()] = torch.arange(1, ids.shape[0] + 1)

    labels, nodes = [], []
    for _, block, tor_ind, name in _torsion_requests(pose_stack, pose, None, None):
        node = _controlling_kfo_node(
            pose_stack, kmd, kfo_for_atom, pose, block, tor_ind
        )
        if is_bonded_node(node, kmd.forest.doftype):
            labels.append(f"{residue_label(pose_stack, pose, block)} {name}")
            nodes.append(node)
    return labels, torch.tensor(nodes, dtype=torch.int64)


def _apply_torsion_deltas(pose_stack, requests, deltas, fold_forest=None):
    """Apply a set of torsion deltas to a PoseStack using inverse kinematics."""
    from tmol.kinematics.compiled._compiled_ops import _inverse_kin

    if fold_forest is None:
        fold_forest = FoldForest.reasonable_fold_forest(pose_stack)
    kin_module = PoseStackKinematicsModule(pose_stack, fold_forest)
    kmd = kin_module.kmd
    ids = kmd.forest.id[1:].to(torch.int64)
    kincoords = torch.zeros(
        (kmd.forest.id.shape[0], 3),
        dtype=pose_stack.coords.dtype,
        device=pose_stack.device,
    )
    kincoords[1:] = pose_stack.coords.view(-1, 3)[ids]
    dofs = _inverse_kin(
        kincoords,
        kmd.forest.parent,
        kmd.forest.frame_x,
        kmd.forest.frame_y,
        kmd.forest.frame_z,
        kmd.forest.doftype,
    )
    kfo_for_atom = torch.full(
        (pose_stack.n_poses * pose_stack.max_n_pose_atoms,),
        -1,
        dtype=torch.int64,
        device=pose_stack.device,
    )
    kfo_for_atom[ids] = torch.arange(
        1, ids.shape[0] + 1, dtype=torch.int64, device=pose_stack.device
    )
    for (pose, block, tor_ind, name), delta in zip(requests, deltas):
        node = _controlling_kfo_node(
            pose_stack, kmd, kfo_for_atom, pose, block, tor_ind
        )
        require_bonded_node(node, kmd.forest.doftype, (pose, block, tor_ind, name))
        dofs[node, BondDOFTypes.phi_c] += delta
    kin_coords = kin_module(dofs)
    flat = pose_stack.coords.reshape(-1, 3).clone()
    flat[ids] = kin_coords[1:].to(flat.dtype)
    return attr.evolve(pose_stack, coords=flat.view(pose_stack.coords.shape))


def set_named_torsions(
    pose_stack: PoseStack,
    poses: _IndexSelection,
    blocks: _IndexSelection,
    names: str | Iterable[str] | None,
    values: ArrayLike,
    fold_forest: FoldForest | None = None,
    *,
    degrees: bool = True,
) -> PoseStack:
    """Set named torsions, returning a new PoseStack."""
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
