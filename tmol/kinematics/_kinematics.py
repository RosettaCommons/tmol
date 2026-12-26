"""Torch kinematic datatypes, scan ordering, move maps, modules, and torsion updates."""

from collections import OrderedDict
import attr
import attrs
import numpy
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
    n_movable_bond_dof_types,
    n_movable_jump_dof_types,
    prepare_kinematic_forest,
    scan_ordering as _core_scan_ordering,
)
from tmol_core.kinematics.chemical import (  # noqa: F401
    _annotate_block_type_with_gen_scan_path_segs,
    empty_packed_kinematic_stencils as _empty_packed_kinematic_stencils,
    prepare_packed_kinematic_stencils as _prepare_packed_kinematic_stencils,
)
from tmol_core.kinematics.fold_forest import EdgeType, FoldForest  # noqa: F401
from tmol_core.kinematics.move_map import (  # noqa: F401
    CartesianMoveMap,
    MoveMap as CoreMoveMap,
)
from tmol_core.kinematics.pose import validate_pose_kinematics_inputs
from tmol_core.kinematics.torsion_updates import (  # noqa: F401
    collect_torsion_labels,
    controlling_node,
    controlling_node_and_atoms,
    layer_torsion_deltas,
    plan_torsion_updates,
    require_bonded_node,
    set_named_torsions,
)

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

    def inverse(self, coords: torch.Tensor) -> torch.Tensor:
        """Return nine internal coordinates per node from Cartesian positions in tree order."""
        from tmol.kinematics.compiled._compiled_ops import _inverse_kin

        return _inverse_kin(
            coords, self.parent, self.frame_x, self.frame_y, self.frame_z, self.doftype
        )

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


def _upload_packed_arrays(arrays: dict[str, numpy.ndarray], device: torch.device):
    """Move a dict of NumPy arrays to ``device`` using one CUDA allocation per dtype."""
    if device.type != "cuda":
        return {
            name: (
                torch.empty(arr.shape, dtype=torch.from_numpy(arr).dtype, device=device)
                if arr.size == 0
                else torch.from_numpy(arr).to(device)
            )
            for name, arr in arrays.items()
        }

    out: dict[str, torch.Tensor] = {}
    groups: dict[numpy.dtype, list[tuple[str, numpy.ndarray]]] = {}
    for name, arr in arrays.items():
        if arr.size == 0:
            out[name] = torch.empty(
                arr.shape, dtype=torch.from_numpy(arr).dtype, device=device
            )
        else:
            groups.setdefault(arr.dtype, []).append((name, arr))

    for _, items in groups.items():
        total = sum(arr.size for _, arr in items)
        torch_dtype = torch.from_numpy(items[0][1]).dtype
        flat_dev = torch.empty(total, dtype=torch_dtype, device=device)
        offset = 0
        for name, arr in items:
            sz = arr.size
            flat_dev[offset : offset + sz].copy_(torch.from_numpy(arr.ravel()))
            out[name] = flat_dev[offset : offset + sz].view(arr.shape)
            offset += sz
    return out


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
        return cls(**_upload_packed_arrays(arrays, torch.device(device)))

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
        arrays = _empty_packed_kinematic_stencils(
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
        dev = kinforest.parent.device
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
                nodes=tensor(plan.nodes).to(dev),
                scans=tensor(plan.scans).to(dev),
                gens=tensor(plan.gens),
            )

        return cls(
            forward_scan_paths=materialize(ordering.forward),
            backward_scan_paths=materialize(ordering.backward),
        )


_KMD_CACHE_MAX_ENTRIES = 32


def _pbt_host_int32(pbt):
    """Return ``(n_atoms, n_conn, polymeric_conn_inds)`` as CPU int32 tensors."""
    host = getattr(pbt, "_host_data", None)
    if host is not None:
        return (
            torch.from_numpy(numpy.ascontiguousarray(host.n_atoms, dtype=numpy.int32)),
            torch.from_numpy(numpy.ascontiguousarray(host.n_conn, dtype=numpy.int32)),
            torch.from_numpy(
                numpy.ascontiguousarray(host.polymeric_conn_inds, dtype=numpy.int32)
            ),
        )
    return (
        pbt.n_atoms.cpu().to(torch.int32),
        pbt.n_conn.cpu().to(torch.int32),
        pbt.polymeric_conn_inds.cpu().to(torch.int32),
    )


def _annotate_packed_block_type_with_gen_scan_path_segs(pbt):
    if hasattr(pbt, "gen_seg_scan_path_segs"):
        if not hasattr(pbt, "_kin_host_meta"):
            n_atoms_cpu, n_conn_cpu, polymeric_conn_cpu = _pbt_host_int32(pbt)
            pbt._kin_host_meta = (
                n_atoms_cpu,
                n_conn_cpu,
                polymeric_conn_cpu,
                pbt.gen_seg_scan_path_segs.scan_path_seg_that_builds_output_conn.cpu(),
            )
        return
    arrays = _prepare_packed_kinematic_stencils(
        pbt.active_block_types,
        max_n_atoms=pbt.max_n_atoms,
        max_n_conn=pbt.max_n_conn,
        max_n_torsions=pbt.max_n_torsions,
    )
    pbt.gen_seg_scan_path_segs = PBTGenerationalSegScanPathSegs.from_numpy(
        arrays, pbt.device
    )
    n_atoms_cpu, n_conn_cpu, polymeric_conn_cpu = _pbt_host_int32(pbt)
    pbt._kin_host_meta = (
        n_atoms_cpu,
        n_conn_cpu,
        polymeric_conn_cpu,
        torch.from_numpy(arrays["scan_path_seg_that_builds_output_conn"]),
    )


def _tensor_version_or_none(tensor: torch.Tensor) -> int | None:
    if not isinstance(tensor, torch.Tensor) or tensor.is_inference():
        return None
    return int(tensor._version)


def _get_or_build_kin_module_data(
    pose_stack: PoseStack,
    fold_forest_edges: Tensor[torch.int32][:, :, 4],
) -> tuple[KinematicModuleData, torch.Tensor]:
    """Construct or reuse cached kinematic forest, scan data, and stacked table."""
    device = pose_stack.device
    pbt = pose_stack.packed_block_types
    _annotate_packed_block_type_with_gen_scan_path_segs(pbt)

    ff_edges_cpu = (
        fold_forest_edges.detach()
        if fold_forest_edges.device.type == "cpu"
        and fold_forest_edges.dtype == torch.int32
        else fold_forest_edges.detach().cpu().to(torch.int32)
    )
    ff_edges_np = ff_edges_cpu.numpy()
    edges_sig = (ff_edges_np.shape, ff_edges_np.tobytes())

    bti = pose_stack.block_type_ind
    bco = pose_stack.block_coord_offset
    irc = pose_stack.inter_residue_connections
    bti_ver = _tensor_version_or_none(bti)
    bco_ver = _tensor_version_or_none(bco)
    irc_ver = _tensor_version_or_none(irc)
    can_cache = bti_ver is not None and bco_ver is not None and irc_ver is not None

    cache = getattr(pbt, "_kmd_cache", None)
    if cache is None:
        cache = OrderedDict()
        pbt._kmd_cache = cache
    layout_cache = getattr(pbt, "_kmd_by_layout", None)
    if layout_cache is None:
        layout_cache = OrderedDict()
        pbt._kmd_by_layout = layout_cache

    fast_key = None
    layout_key = None
    if can_cache:
        fast_key = (
            device,
            pose_stack.max_n_pose_atoms,
            id(bti),
            bti_ver,
            id(bco),
            bco_ver,
            id(irc),
            irc_ver,
            edges_sig,
        )
        hit = cache.get(fast_key)
        if hit is not None:
            h_bti, h_bti_v, h_bco, h_bco_v, h_irc, h_irc_v, kmd, kinforest = hit
            if (
                h_bti is bti
                and h_bti._version == h_bti_v
                and h_bco is bco
                and h_bco._version == h_bco_v
                and h_irc is irc
                and h_irc._version == h_irc_v
            ):
                cache.move_to_end(fast_key)
                return kmd, kinforest
            del cache[fast_key]

        layout_key = (
            device,
            pose_stack.max_n_pose_atoms,
            bti.shape,
            bco.shape,
            irc.shape,
            edges_sig,
        )
        layout_hit = layout_cache.get(layout_key)
        if layout_hit is not None:
            h_bti, h_bti_v, h_bco, h_bco_v, h_irc, h_irc_v, kmd, kinforest = layout_hit
            if (
                h_irc._version == h_irc_v
                and h_bti._version == h_bti_v
                and h_bco._version == h_bco_v
                and bool(
                    (h_bti == bti).all()
                    & (h_bco == bco).all()
                    & (True if h_irc is irc else (h_irc == irc).all())
                )
            ):
                layout_cache.move_to_end(layout_key)
                cache[fast_key] = (
                    bti,
                    bti_ver,
                    bco,
                    bco_ver,
                    irc,
                    irc_ver,
                    kmd,
                    kinforest,
                )
                if len(cache) > _KMD_CACHE_MAX_ENTRIES:
                    cache.popitem(last=False)
                return kmd, kinforest

    stencils = pbt.gen_seg_scan_path_segs
    n_atoms_cpu, n_conn_cpu, polymeric_conn_cpu, scan_seg_out_cpu = pbt._kin_host_meta
    block_type_cpu = bti.cpu()
    block_coord_offset_cpu = bco.cpu()
    connections_cpu = (
        irc.cpu() if irc.dtype == torch.int32 else irc.cpu().to(torch.int32)
    )
    validate_pose_kinematics_inputs(
        block_type_cpu.numpy(),
        block_coord_offset_cpu.numpy(),
        connections_cpu.numpy(),
        ff_edges_np,
        n_atoms_cpu.numpy(),
        n_conn_cpu.numpy(),
        polymeric_conn_cpu.numpy(),
        pose_stack.max_n_pose_atoms,
    )
    from tmol.kinematics.compiled._compiled_ops import _assemble_pose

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
        bco,
        bti,
        irc,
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
        scan_seg_out_cpu,
        polymeric_conn_cpu,
        n_conn_cpu,
    )
    if gens_fw.device.type == "cuda":
        n_fw = gens_fw.shape[0]
        gens_cpu = torch.cat((gens_fw, gens_bw), dim=0).cpu()
        gens_fw_cpu = gens_cpu[:n_fw]
        gens_bw_cpu = gens_cpu[n_fw:]
    else:
        gens_fw_cpu = gens_fw
        gens_bw_cpu = gens_bw

    kmd = KinematicModuleData(
        forest=KinForest(
            id=ids,
            doftype=doftype,
            parent=kfo_atom_parents,
            frame_x=frame_x,
            frame_y=frame_y,
            frame_z=frame_z,
        ),
        scan_data_fw=KinForestScanData(
            nodes=nodes_fw, scans=scans_fw, gens=gens_fw_cpu
        ),
        scan_data_bw=KinForestScanData(
            nodes=nodes_bw, scans=scans_bw, gens=gens_bw_cpu
        ),
        block_in_and_first_out=block_in_and_first_out,
        keep_atom_fixed=keep_atom_fixed,
        pose_stack_atom_for_jump=atom_for_jump,
        pose_stack_atom_for_root_jump=atom_for_root_jump,
    )
    kinforest = torch.stack(
        (ids, doftype, kfo_atom_parents, frame_x, frame_y, frame_z), dim=1
    )

    if can_cache:
        entry = (bti, bti_ver, bco, bco_ver, irc, irc_ver, kmd, kinforest)
        cache[fast_key] = entry
        if len(cache) > _KMD_CACHE_MAX_ENTRIES:
            cache.popitem(last=False)
        layout_cache[layout_key] = entry
        if len(layout_cache) > _KMD_CACHE_MAX_ENTRIES:
            layout_cache.popitem(last=False)

    return kmd, kinforest


@_validate_args
def _construct_kin_module_data_for_pose(
    pose_stack: PoseStack,
    fold_forest_edges: Tensor[torch.int32][:, :, 4],
):
    """Construct the indexed forest and scan order for batched poses."""
    kmd, _ = _get_or_build_kin_module_data(pose_stack, fold_forest_edges)
    return kmd


@_validate_args
def inverseKin(
    kinforest: KinForest,
    coords: CoordArray,
    *,
    requires_grad: bool = False,
) -> KinDOF:
    """Compute internal DOFs from Cartesian coordinates (inverse kinematics)."""
    raw_dofs = kinforest.inverse(coords).requires_grad_(requires_grad)
    return KinDOF(raw=raw_dofs)


class PoseStackKinematicsModule(torch.nn.Module):
    """``torch.autograd``-compatible forward kinematic operator for a ``PoseStack``."""

    def __init__(self, pose_stack: PoseStack, fold_forest: FoldForest):
        super().__init__()
        edges = fold_forest.edges
        ff_edges_cpu = torch.from_numpy(
            edges
            if edges.dtype == numpy.int32 and edges.flags.c_contiguous
            else numpy.ascontiguousarray(edges, dtype=numpy.int32)
        )
        kmd, kinforest = _get_or_build_kin_module_data(pose_stack, ff_edges_cpu)
        self.kmd = kmd
        self.kinforest = kinforest
        self.nodes_f = kmd.scan_data_fw.nodes
        self.scans_f = kmd.scan_data_fw.scans
        self.gens_f = kmd.scan_data_fw.gens
        self.nodes_b = kmd.scan_data_bw.nodes
        self.scans_b = kmd.scan_data_bw.scans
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
    """Select which torsions and jumps can move during minimization.

    Start with ``MoveMap.from_pose_stack(pose)``. To enable backbone
    torsions, call ``set_move_all_mc_tors_for_blocks(0, 2)`` for block 2 of
    pose 0 or pass a boolean ``[pose, block]`` mask as the only argument.
    Separate index tensors select paired entries. Pass ``value=False`` to
    fix selected entries even when a broader setting allows movement.
    """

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
            contiguous=(dev.type == "cuda"),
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
            kmd.forest.parent,
            kmd.forest.doftype,
            pose_stack.max_n_pose_atoms,
            pose_stack.block_coord_offset,
            pose_stack.block_type_ind,
            pose_stack.inter_residue_connections,
            kmd.pose_stack_atom_for_jump,
            kmd.pose_stack_atom_for_root_jump,
            kmd.keep_atom_fixed,
            pbt.n_atoms,
            pbt.n_torsions,
            pbt.torsion_uaids,
            pbt.is_torsion_mc,
            pbt.which_mcsc_torsions,
            pbt.atom_downstream_of_conn,
            *mm.native_arguments,
        )


def _download_tensors(tensors: tuple[torch.Tensor, ...]) -> list[numpy.ndarray]:
    """Copy tensors to host NumPy arrays with one sync per dtype on CUDA."""
    if not any(t.device.type == "cuda" for t in tensors):
        return [t.detach().cpu().numpy() for t in tensors]
    out: list[numpy.ndarray | None] = [None] * len(tensors)
    groups: dict[torch.dtype, list[tuple[int, torch.Tensor]]] = {}
    for idx, t in enumerate(tensors):
        if t.device.type != "cuda" or t.numel() == 0:
            out[idx] = t.detach().cpu().numpy()
        else:
            groups.setdefault(t.dtype, []).append((idx, t))
    for items in groups.values():
        if len(items) == 1:
            idx, t = items[0]
            out[idx] = t.detach().cpu().numpy()
            continue
        flat_np = torch.cat([t.detach().reshape(-1) for _, t in items]).cpu().numpy()
        offset = 0
        for idx, t in items:
            sz = t.numel()
            out[idx] = flat_np[offset : offset + sz].reshape(t.shape)
            offset += sz
    return out


def _host_torsion_resolution_views(pose_stack, kmd):
    """Materialize live host NumPy views once to avoid per-torsion device syncs."""
    pbt = pose_stack.packed_block_types
    (
        bti,
        torsion_uaids,
        offsets,
        connections,
        downstream,
        ids_np,
        parents,
        doftypes,
    ) = _download_tensors(
        (
            pose_stack.block_type_ind,
            pbt.torsion_uaids,
            pose_stack.block_coord_offset,
            pose_stack.inter_residue_connections,
            pbt.atom_downstream_of_conn,
            kmd.forest.id[1:],
            kmd.forest.parent,
            kmd.forest.doftype,
        )
    )
    kfo_for_atom = numpy.full(
        pose_stack.n_poses * pose_stack.max_n_pose_atoms, -1, dtype=numpy.int64
    )
    kfo_for_atom[ids_np] = numpy.arange(1, len(ids_np) + 1, dtype=numpy.int64)
    return (
        bti,
        torsion_uaids,
        offsets,
        connections,
        downstream,
        kfo_for_atom,
        parents,
        doftypes,
    )


def torsion_labels(
    pose_stack: PoseStack, kin_module: PoseStackKinematicsModule, pose: int
) -> tuple[list[str], torch.Tensor]:
    """Labels and kinforest nodes for the named torsions of one pose driven by a bond phi_c."""
    (
        bti,
        torsion_uaids,
        offsets,
        connections,
        downstream,
        kfo_for_atom,
        parents,
        doftypes,
    ) = _host_torsion_resolution_views(pose_stack, kin_module.kmd)
    max_atoms = pose_stack.max_n_pose_atoms

    labels, nodes = collect_torsion_labels(
        pose_stack,
        pose,
        lambda p, b, t: controlling_node_and_atoms(
            bti,
            torsion_uaids,
            offsets,
            connections,
            downstream,
            max_atoms,
            kfo_for_atom,
            parents,
            doftypes,
            p,
            b,
            t,
        )[0],
        doftypes,
    )
    return labels, torch.tensor(nodes, dtype=torch.int64)


def _apply_torsion_deltas(
    pose_stack, requests, deltas, fold_forest=None, *, targets=None
):
    """Apply a set of torsion deltas to a PoseStack using inverse kinematics."""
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
    dofs = kmd.forest.inverse(kincoords)
    (
        bti,
        torsion_uaids,
        offsets,
        connections,
        downstream,
        kfo_for_atom,
        parents,
        doftypes,
    ) = _host_torsion_resolution_views(pose_stack, kmd)
    max_atoms = pose_stack.max_n_pose_atoms
    nodes, layers = plan_torsion_updates(
        requests,
        lambda p, b, t: controlling_node_and_atoms(
            bti,
            torsion_uaids,
            offsets,
            connections,
            downstream,
            max_atoms,
            kfo_for_atom,
            parents,
            doftypes,
            p,
            b,
            t,
        ),
        parents,
        doftypes,
    )
    if len(layers) > 1 and targets is None:
        raise ValueError("coupled cross-cut torsion updates require target angles")

    current_pose = pose_stack
    for layer_idx, layer in enumerate(layers or [[]]):
        if layer_idx == 0:
            layer_deltas = [deltas[i] for i in layer]
        else:
            layer_deltas = layer_torsion_deltas(current_pose, requests, targets, layer)
        if layer:
            layer_nodes_t = torch.tensor(
                [nodes[i] for i in layer], dtype=torch.int64, device=pose_stack.device
            )
            layer_deltas_t = torch.as_tensor(
                layer_deltas, dtype=dofs.dtype, device=pose_stack.device
            )
            dofs[:, BondDOFTypes.phi_c].index_add_(0, layer_nodes_t, layer_deltas_t)
        kin_coords = kin_module(dofs)
        flat = current_pose.coords.reshape(-1, 3).clone()
        flat[ids] = kin_coords[1:].to(flat.dtype)
        current_pose = attr.evolve(
            current_pose, coords=flat.view(current_pose.coords.shape)
        )
    return current_pose
