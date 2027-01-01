"""Torch kinematic datatypes, scan ordering, move maps, modules, and torsion updates."""

from collections import OrderedDict
from functools import partial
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
from tmol.utility._device import _numpy_from_tensors, resolve_device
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
    _resolve_torsion,
    _subtree_query,
    collect_torsion_labels,
    controlling_node,
    controlling_node_and_atoms,
    layer_torsion_deltas,
    plan_torsion_updates,
    require_bonded_node,
    set_named_torsions,
)

_FOREST_FIELDS = ("parent", "frame_x", "frame_y", "frame_z", "doftype")
_PBT_ASM = tuple("n_atoms atom_is_real n_conn conn_atom polymeric_conn_inds".split())
_STENCIL_ASM = tuple(
    "jump_atom parents dof_type n_gens scan_path_seg_that_builds_output_conn "
    "nodes_for_gen n_scan_path_segs scan_path_seg_starts scan_path_seg_is_real "
    "scan_path_seg_is_inter_block scan_path_seg_lengths".split()
)
_PBT_MM = tuple(
    "n_atoms n_torsions torsion_uaids is_torsion_mc which_mcsc_torsions "
    "atom_downstream_of_conn".split()
)
_POSE_MM = tuple(
    "max_n_pose_atoms block_coord_offset block_type_ind inter_residue_connections".split()
)
_KMD_MM = tuple(
    "pose_stack_atom_for_jump pose_stack_atom_for_root_jump keep_atom_fixed".split()
)


def _attrs(obj, names):
    return tuple(getattr(obj, n) for n in names)


CoordArray = Tensor[torch.double][:, 3]


def _dof_properties(enum):
    def wrap(cls):
        for m in enum:
            setattr(cls, m.name, property(lambda self, i=int(m): self.raw[..., i]))
        return cls

    return wrap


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
            *(t.detach().cpu().numpy() for t in _attrs(self, _FOREST_FIELDS))
        )

    @classmethod
    def from_host_indices(cls, id, indices, device=None):
        """Create a Torch forest from common host metadata and target atom IDs."""
        idx = prepare_kinematic_forest(*_attrs(indices, _FOREST_FIELDS))
        if id.dtype != torch.int32 or id.ndim != 1 or len(id) != idx.n_nodes:
            raise ValueError("id must be an int32 vector with one entry per node")
        dev = id.device if device is None else device
        cols = {
            n: torch.from_numpy(getattr(idx, n).copy()).to(dev) for n in _FOREST_FIELDS
        }
        return cls(id=id.to(dev), **cols)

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
        vals = (id, doftype, parent, frame_x, frame_y, frame_z)
        return cls(*(torch.Tensor([v]) for v in vals))

    @classmethod
    def root_node(cls):
        """The global/root kinematic node at KinForest[0]."""
        return cls.node(-1, NodeType.root, 0, 0, 0, 0)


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


@_dof_properties(BondDOFTypes)
@attrs.define(auto_attribs=True, slots=True, frozen=True)
class BondDOF(TensorGroup, ConvertAttrs):
    """Bond DOF view of :class:`KinDOF`."""

    raw: Tensor[torch.double][..., 4]


@_dof_properties(JumpDOFTypes)
@attrs.define(auto_attribs=True, slots=True, frozen=True)
class JumpDOF(TensorGroup, ConvertAttrs):
    """Jump DOF view of :class:`KinDOF`."""

    raw: Tensor[torch.double][..., 9]


@attrs.define(auto_attribs=True, slots=True, frozen=True)
class KinDOF(TensorGroup, ConvertAttrs):
    """Internal coordinate buffer ``[n, 9]`` with bond and jump views."""

    raw: Tensor[torch.double][..., 9]
    bond = property(lambda self: BondDOF(raw=self.raw[..., :4]))
    jump = property(lambda self: JumpDOF(raw=self.raw[..., :9]))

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
        dev = torch.device(device)
        if dev.type != "cuda":
            return cls(
                **{
                    k: (
                        torch.empty(
                            a.shape, dtype=torch.from_numpy(a).dtype, device=dev
                        )
                        if not a.size
                        else torch.from_numpy(a).to(dev)
                    )
                    for k, a in arrays.items()
                }
            )
        out = {
            k: torch.empty(a.shape, dtype=torch.from_numpy(a).dtype, device=dev)
            for k, a in arrays.items()
            if not a.size
        }
        groups: dict[numpy.dtype, list[tuple[str, numpy.ndarray]]] = {}
        for k, a in arrays.items():
            if a.size:
                groups.setdefault(a.dtype, []).append((k, a))
        for items in groups.values():
            dt = torch.from_numpy(items[0][1]).dtype
            flat = torch.empty(sum(a.size for _, a in items), dtype=dt, device=dev)
            off = 0
            for k, a in items:
                end = off + a.size
                flat[off:end].copy_(torch.from_numpy(a.ravel()))
                out[k], off = flat[off:end].view(a.shape), end
        return cls(**out)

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
        return cls.from_numpy(
            _empty_packed_kinematic_stencils(
                n_bt,
                max_n_input_types,
                max_n_output_types,
                max_n_atoms,
                max_n_conn,
                max_n_gens,
                max_n_scan_path_segs_per_gen,
                max_n_nodes_per_gen,
                max_n_torsions,
            ),
            device,
        )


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
            val = cls.calculate_from_kinforest(kinforest)
            object.__setattr__(kinforest, cls.kinforest_cache_key, val)
        return getattr(kinforest, cls.kinforest_cache_key)

    @classmethod
    @_validate_args
    def calculate_from_kinforest(cls, kinforest: KinForest):
        """Build forward and backward scan plans on ``kinforest``'s device."""
        parent, dev = kinforest.parent.cpu().numpy(), kinforest.parent.device
        try:
            ord_ = _core_scan_ordering._scan_ordering_for_ordered_parent(parent)
        except AssertionError:
            ord_ = _core_scan_ordering.prepare_scan_ordering(parent)

        def plan(p):
            n, s, g = (
                torch.from_numpy(a if a.flags.writeable else a.copy())
                for a in (p.nodes, p.scans, p.gens)
            )
            return KinForestScanData(n.to(dev), s.to(dev), g)

        return cls(plan(ord_.forward), plan(ord_.backward))


def _pbt_host_int32(pbt):
    names = ("n_atoms", "n_conn", "polymeric_conn_inds")
    if (host := getattr(pbt, "_host_data", None)) is not None:
        return tuple(
            torch.from_numpy(numpy.ascontiguousarray(getattr(host, n), numpy.int32))
            for n in names
        )
    return tuple(getattr(pbt, n).cpu().to(torch.int32) for n in names)


def _annotate_packed_block_type_with_gen_scan_path_segs(pbt):
    if hasattr(pbt, "gen_seg_scan_path_segs"):
        if hasattr(pbt, "_kin_host_meta"):
            return
        seg_out = pbt.gen_seg_scan_path_segs.scan_path_seg_that_builds_output_conn.cpu()
    else:
        arrays = _prepare_packed_kinematic_stencils(
            pbt.active_block_types,
            max_n_atoms=pbt.max_n_atoms,
            max_n_conn=pbt.max_n_conn,
            max_n_torsions=pbt.max_n_torsions,
        )
        pbt.gen_seg_scan_path_segs = PBTGenerationalSegScanPathSegs.from_numpy(
            arrays, pbt.device
        )
        seg_out = torch.from_numpy(arrays["scan_path_seg_that_builds_output_conn"])
    pbt._kin_host_meta = (*_pbt_host_int32(pbt), seg_out)


def _tver(t: torch.Tensor) -> int | None:
    return (
        None if not isinstance(t, torch.Tensor) or t.is_inference() else int(t._version)
    )


def _remember_kmd(cache, key, entry):
    cache[key] = entry
    if len(cache) > 32:
        cache.popitem(last=False)


def _kmd_fresh(hbti, hbti_v, hbco, hbco_v, hirc, hirc_v) -> bool:
    return (
        hbti._version == hbti_v and hbco._version == hbco_v and hirc._version == hirc_v
    )


def _get_or_build_kin_module_data(
    pose_stack: PoseStack, fold_forest_edges: Tensor[torch.int32][:, :, 4]
) -> tuple[KinematicModuleData, torch.Tensor]:
    """Construct or reuse cached kinematic forest, scan data, and stacked table."""
    dev, pbt = pose_stack.device, pose_stack.packed_block_types
    _annotate_packed_block_type_with_gen_scan_path_segs(pbt)
    ff = fold_forest_edges.detach()
    if ff.device.type != "cpu" or ff.dtype != torch.int32:
        ff = ff.cpu().to(torch.int32)
    ff_np = ff.numpy()
    esig = (ff_np.shape, ff_np.tobytes())
    max_at, bco, bti, irc = _attrs(pose_stack, _POSE_MM)
    vers = (_tver(bti), _tver(bco), _tver(irc))
    can_cache = None not in vers
    for name in ("_kmd_cache", "_kmd_by_layout"):
        if not hasattr(pbt, name):
            setattr(pbt, name, OrderedDict())
    cache, lcache = pbt._kmd_cache, pbt._kmd_by_layout

    if can_cache:
        base = (dev, max_at)
        hdr = (bti, vers[0], bco, vers[1], irc, vers[2])
        fkey = (*base, id(bti), vers[0], id(bco), vers[1], id(irc), vers[2], esig)
        if (hit := cache.get(fkey)) is not None:
            if (
                isinstance(hit, tuple)
                and len(hit) == 8
                and all(x is y for x, y in zip(hit[:6:2], (bti, bco, irc)))
                and _kmd_fresh(*hit[:6])
            ):
                cache.move_to_end(fkey)
                return hit[6], hit[7]
            del cache[fkey]
        lkey = (*base, bti.shape, bco.shape, irc.shape, esig)
        if (hit := lcache.get(lkey)) is not None:
            if not (isinstance(hit, tuple) and len(hit) == 8):
                del lcache[lkey]
            elif _kmd_fresh(*hit[:6]) and bool(
                (hit[0] == bti).all()
                & (hit[2] == bco).all()
                & (True if hit[4] is irc else (hit[4] == irc).all())
            ):
                lcache.move_to_end(lkey)
                _remember_kmd(cache, fkey, (*hdr, *hit[6:]))
                return hit[6], hit[7]

    n_at_c, n_cn_c, poly_c, seg_c = pbt._kin_host_meta
    bt_c, bco_c, cn_c = bti.cpu(), bco.cpu(), irc.cpu().to(torch.int32)
    validate_pose_kinematics_inputs(
        *(t.numpy() for t in (bt_c, bco_c, cn_c)),
        ff_np,
        *(t.numpy() for t in (n_at_c, n_cn_c, poly_c)),
        max_at,
    )
    del bco_c
    from tmol.kinematics.compiled._compiled_ops import _assemble_pose

    segs = pbt.gen_seg_scan_path_segs
    p_args = (max_at, bco, bti, irc, fold_forest_edges.to(dev), *_attrs(pbt, _PBT_ASM))
    s_args = (*_attrs(segs, _STENCIL_ASM), ff, bt_c, cn_c, seg_c, poly_c)
    a = _assemble_pose(*p_args, *s_args, n_cn_c)
    gfw, gbw = a[8], a[11]
    if gfw.device.type == "cuda":
        gc = torch.cat((gfw, gbw), dim=0).cpu()
        gfw, gbw = gc[: gfw.shape[0]], gc[gfw.shape[0] :]
    kmd = KinematicModuleData(
        KinForest(*a[:6]),
        KinForestScanData(a[6], a[7], gfw),
        KinForestScanData(a[9], a[10], gbw),
        *a[12:16],
    )
    kf = torch.stack(a[:6], dim=1)
    del a
    if can_cache:
        entry = (*hdr, kmd, kf)
        _remember_kmd(cache, fkey, entry)
        _remember_kmd(lcache, lkey, entry)
    return kmd, kf


@_validate_args
def _construct_kin_module_data_for_pose(
    pose_stack: PoseStack, fold_forest_edges: Tensor[torch.int32][:, :, 4]
):
    """Construct the indexed forest and scan order for batched poses."""
    return _get_or_build_kin_module_data(pose_stack, fold_forest_edges)[0]


@_validate_args
def inverseKin(
    kinforest: KinForest, coords: CoordArray, *, requires_grad: bool = False
) -> KinDOF:
    """Compute internal DOFs from Cartesian coordinates (inverse kinematics)."""
    return KinDOF(raw=kinforest.inverse(coords).requires_grad_(requires_grad))


class PoseStackKinematicsModule(torch.nn.Module):
    """``torch.autograd``-compatible forward kinematic operator for a ``PoseStack``."""

    def __init__(self, pose_stack: PoseStack, fold_forest: FoldForest):
        super().__init__()
        edges = torch.from_numpy(
            numpy.ascontiguousarray(fold_forest.edges, numpy.int32)
        )
        kmd, kinforest = _get_or_build_kin_module_data(pose_stack, edges)
        self.kmd, self.kinforest = kmd, kinforest
        fw, bw = kmd.scan_data_fw, kmd.scan_data_bw
        self.nodes_f, self.scans_f, self.gens_f = fw.nodes, fw.scans, fw.gens
        self.nodes_b, self.scans_b, self.gens_b = bw.nodes, bw.scans, bw.gens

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
    """Select which torsions and jumps can move during minimization."""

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
        dims = (n_poses, max_n_blocks, max_n_named_torsions, max_n_atoms_per_block)
        zeros = partial(torch.zeros, dtype=torch.bool, device=dev)
        self._initialize(*dims, zeros, contiguous=(dev.type == "cuda"))

    _is_boolean_selection = staticmethod(
        lambda v: isinstance(v, torch.Tensor) and v.dtype == torch.bool
    )
    _is_integer_selection = staticmethod(
        lambda v: isinstance(v, torch.Tensor) and v.dtype == torch.int64
    )


class MinimizerMap:
    """Resolved per-DOF movement mask for a pose's kinematic forest."""

    dof_mask: Tensor[torch.bool][:, :, :]

    def __init__(
        self, pose_stack: PoseStack, kmd: KinematicModuleData, mm: MoveMap
    ) -> None:
        from tmol.kinematics.compiled._compiled_ops import _minimizer_map_from_movemap

        f, pbt = kmd.forest, pose_stack.packed_block_types
        self.dof_mask = _minimizer_map_from_movemap(
            f.id,
            f.parent,
            f.doftype,
            *_attrs(pose_stack, _POSE_MM),
            *_attrs(kmd, _KMD_MM),
            *_attrs(pbt, _PBT_MM),
            *mm.native_arguments,
        )


def _torsion_resolver(pose_stack, kmd, *, bulk):
    pbt, f = pose_stack.packed_block_types, kmd.forest
    max_at, offsets, bti, conns = _attrs(pose_stack, _POSE_MM)
    bti, uaids, offsets, conns, downstream = _numpy_from_tensors(
        bti, pbt.torsion_uaids, offsets, conns, pbt.atom_downstream_of_conn
    )
    ids_np, parents, doftypes = _numpy_from_tensors(f.id[1:], f.parent, f.doftype)
    kfo = numpy.full(pose_stack.n_poses * max_at, -1, dtype=numpy.int64)
    kfo[ids_np] = numpy.arange(1, len(ids_np) + 1, dtype=numpy.int64)
    meta = (bti, offsets, conns, downstream, max_at)
    below = _subtree_query(parents) if bulk else None
    resolve = partial(
        _resolve_torsion, uaids, meta, kfo, parents, doftypes, below=below
    )
    return resolve, parents, doftypes


def torsion_labels(
    pose_stack: PoseStack, kin_module: PoseStackKinematicsModule, pose: int
) -> tuple[list[str], torch.Tensor]:
    """Labels and kinforest nodes for the named torsions of one pose driven by a bond phi_c."""
    resolve, _, doftypes = _torsion_resolver(pose_stack, kin_module.kmd, bulk=True)
    labels, nodes = collect_torsion_labels(
        pose_stack, pose, lambda p, b, t: resolve(p, b, t)[0], doftypes
    )
    return labels, torch.tensor(nodes, dtype=torch.int64)


def _apply_torsion_deltas(
    pose_stack, requests, deltas, fold_forest=None, *, targets=None
):
    """Apply a set of torsion deltas to a PoseStack using inverse kinematics."""
    if fold_forest is None:
        fold_forest = FoldForest.reasonable_fold_forest(pose_stack)
    km = PoseStackKinematicsModule(pose_stack, fold_forest)
    kmd, dev = km.kmd, pose_stack.device
    ids = kmd.forest.id[1:].to(torch.int64)
    kc = pose_stack.coords.new_zeros((kmd.forest.id.shape[0], 3))
    kc[1:] = pose_stack.coords.view(-1, 3)[ids]
    dofs = kmd.forest.inverse(kc)
    del kc
    bulk = len(requests) >= 48
    resolve, parents, doftypes = _torsion_resolver(pose_stack, kmd, bulk=bulk)
    nodes, layers = plan_torsion_updates(requests, resolve, parents, doftypes)
    if len(layers) > 1 and targets is None:
        raise ValueError("coupled cross-cut torsion updates require target angles")
    cur = pose_stack
    for idx, layer in enumerate(layers or [[]]):
        if layer:
            ld = (
                [deltas[i] for i in layer]
                if idx == 0
                else layer_torsion_deltas(cur, requests, targets, layer)
            )
            n_idx = torch.tensor(
                [nodes[i] for i in layer], dtype=torch.int64, device=dev
            )
            upd = torch.as_tensor(ld, dtype=dofs.dtype, device=dev)
            dofs[:, BondDOFTypes.phi_c].index_add_(0, n_idx, upd)
        flat = cur.coords.reshape(-1, 3).clone()
        flat[ids] = km(dofs)[1:].to(flat.dtype)
        cur = attrs.evolve(cur, coords=flat.view(cur.coords.shape))
    return cur
