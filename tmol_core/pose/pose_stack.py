"""Unified PoseStack container shared by PyTorch and JAX frontends."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import attr
import numpy as np

from tmol_core.pose.bond_separation import (
    InterBlockBondsep,
    _take_axis0,
    compact_dense_bondsep,
)
from tmol_core.pose.constraints import ConstraintSet
from tmol_core.pose.packed_block_types import PackedBlockTypes
from tmol_core.runtime import (
    Array,
    Backend,
    Device,
    backend_for_array,
    register_pytree_class,
)

if TYPE_CHECKING:
    from tmol_core.io.pdb_info import PDBInfo
    from tmol_core.io.split_block_mapping import SplitBlockMapping

_TOPOLOGY_ARRAYS = (
    "block_coord_offset",
    "inter_residue_connections",
    "block_type_ind",
)
_CORE_ARRAYS = ("coords", *_TOPOLOGY_ARRAYS)


def _i64_prop(src_attr: str, cache_attr: str = "_i64_cache") -> property:
    key = f"{src_attr}64"

    def getter(self: PoseStack) -> Array:
        src = getattr(self, src_attr)

        def build():
            b = self._backend()
            with b.double_precision():
                return b.cast(src, b.dtype("int64"))

        return self._cached(key, build, src, cache=getattr(self, cache_attr))

    return property(getter)


def _rot_prop(key: str, fn: Any, *src_attrs: str) -> property:
    def getter(self: PoseStack) -> Array:
        b = self._backend()
        return self._cached(
            key, lambda: fn(self, b), *(getattr(self, a) for a in src_attrs)
        )

    return property(getter)


def _reset_layout(pose, field, value):
    # Replacing coordinates during minimization keeps the same flattened
    # indices. Changing the padded atom stride shifts every subsequent pose.
    if field.name != "coords" or pose.coords.shape != value.shape:
        pose._rot_cache = {}
    return value


@attr.s(auto_attribs=True)
class PoseStack:
    """Batch of molecular systems with shared residue-type definitions.

    Each row of ``coords`` stores one pose's atoms consecutively, with
    padding at the end. Use ``real_atoms`` to select its atoms, or
    ``expand_coords()`` for coordinates grouped by residue. For each block,
    ``block_coord_offset`` gives its first atom and ``block_type_ind`` indexes
    ``packed_block_types.active_block_types``. A negative type marks padding.

    The public constructor retains the positional order of the Torch arrays.
    Pass ``None`` for 64-bit index views to materialize them on first use.
    """

    packed_block_types: PackedBlockTypes = attr.ib(on_setattr=_reset_layout)
    coords: Array = attr.ib(on_setattr=_reset_layout)
    block_coord_offset: Array = attr.ib(on_setattr=_reset_layout)
    _block_coord_offset64: Array | None = attr.ib(
        alias="block_coord_offset64", repr=False
    )
    inter_residue_connections: Array = attr.ib(on_setattr=_reset_layout)
    _inter_residue_connections64: Array | None = attr.ib(
        alias="inter_residue_connections64", repr=False
    )
    inter_block_bondsep: Any = attr.ib(on_setattr=_reset_layout)
    block_type_ind: Array = attr.ib(on_setattr=_reset_layout)
    _block_type_ind64: Array | None = attr.ib(alias="block_type_ind64", repr=False)
    _chain_id: Array | None = attr.ib(alias="chain_id")
    _chain_id64: Array | None = attr.ib(alias="chain_id64", repr=False)
    pdb_info: PDBInfo | None
    constraint_set: ConstraintSet | None
    split_block_mapping: SplitBlockMapping | None = attr.ib(default=None, kw_only=True)
    device: Device | None = attr.ib(default=None, kw_only=True)
    _near_blocks_in: Any = attr.ib(
        default=None, alias="near_blocks", kw_only=True, repr=False
    )
    _bondsep_in: Any = attr.ib(default=None, alias="bondsep", kw_only=True, repr=False)

    @classmethod
    def _from_layout(cls, **fields):
        """Construct from the native indices alone, without wide copies."""
        return cls(
            block_coord_offset64=None,
            inter_residue_connections64=None,
            block_type_ind64=None,
            chain_id64=None,
            **fields,
        )

    def __attrs_post_init__(self) -> None:
        self.device = self._backend().same_device(
            ("device", self.device), ("coords", self.coords)
        )
        if self._near_blocks_in is not None or self._bondsep_in is not None:
            self.inter_block_bondsep = InterBlockBondsep(
                near_blocks=self._near_blocks_in, bondsep=self._bondsep_in
            )
            self._near_blocks_in = self._bondsep_in = None
        self._i64_cache: dict[str, Any] = {}
        self._topo_cache: dict[str, Any] = {}
        self._rot_cache: dict[str, Any] = {}
        for attr_name, src_name, cache in (
            ("_block_coord_offset64", "block_coord_offset", self._i64_cache),
            (
                "_inter_residue_connections64",
                "inter_residue_connections",
                self._topo_cache,
            ),
            ("_block_type_ind64", "block_type_ind", self._i64_cache),
            ("_chain_id64", "_chain_id", self._i64_cache),
        ):
            passed = getattr(self, attr_name)
            if passed is not None:
                self._cached(
                    attr_name[1:], lambda: passed, getattr(self, src_name), cache=cache
                )
                setattr(self, attr_name, None)

    def _backend(self) -> Backend:
        return backend_for_array(self.coords)

    block_coord_offset64 = _i64_prop("block_coord_offset")
    inter_residue_connections64 = _i64_prop("inter_residue_connections", "_topo_cache")
    block_type_ind64 = _i64_prop("block_type_ind")
    chain_id64 = _i64_prop("chain_id")

    def _cached(self, key: str, fn: Any, *sources: Array, cache=None) -> Any:
        """Reuse layout indices while their source arrays remain unchanged."""
        if cache is None:
            cache = self._rot_cache
        hit = cache.get(key)
        if hit is not None and not sources:
            return hit[2]
        b = self._backend()
        # NumPy arrays and inference tensors have no mutation counter.
        versions = tuple(map(b.array_version, sources))
        if None in versions:
            return fn()
        if hit is not None:
            previous, saved_versions, value = hit
            if saved_versions == versions and all(
                old is new for old, new in zip(previous, sources)
            ):
                return value

        val = fn()
        if isinstance(val, InterBlockBondsep):
            arrays = (val.near_blocks, val.bondsep)
        elif isinstance(val, dict):
            arrays = val.values()
        else:
            arrays = val if isinstance(val, tuple) else (val,)
        # Tracers cannot escape a JAX transformation. Torch cannot save
        # inference tensors for a later backward pass.
        if all(b.array_version(a) is not None for a in arrays if b.is_array(a)):
            cache[key] = (sources, versions, val)
        return val

    @property
    def chain_id(self) -> Array:
        if self._chain_id is not None:
            return self._chain_id

        def build() -> Array:
            from tmol_core.io.chain_deduction import chain_indices_for_pose

            b = self._backend()
            return b.from_numpy(
                chain_indices_for_pose(self).astype(np.int32),
                device=self.device,
                dtype=b.dtype("int32"),
            )

        return self._cached(
            "_derived_chain_id",
            build,
            self.block_type_ind,
            self.inter_residue_connections,
        )

    def _ensure_bondsep(self) -> InterBlockBondsep:
        ibb = self.inter_block_bondsep
        if isinstance(ibb, InterBlockBondsep):
            return ibb
        if ibb is None:
            raise ValueError("pose requires dense or sparse connection distances")

        def build():
            b = self._backend()
            near, dist = compact_dense_bondsep(b.to_numpy(ibb))
            return InterBlockBondsep(
                near_blocks=b.from_numpy(near, device=self.device),
                bondsep=b.from_numpy(dist, device=self.device),
            )

        return self._cached("_sparse_bondsep", build, ibb, cache=self._topo_cache)

    near_blocks = property(lambda self: self._ensure_bondsep().near_blocks)
    bondsep = property(lambda self: self._ensure_bondsep().bondsep)

    def _snapshot_host_topology(self, *, versioned: bool = False) -> PoseStack:
        """Copy host indices and, for reusable tasks, unversioned device arrays."""
        b = self._backend()

        def copies(obj, names):
            result = {}
            for name in names:
                value = getattr(obj, name)
                if isinstance(value, np.ndarray):
                    # A CPU transfer can share storage with its NumPy input.
                    result[name] = b.from_numpy(value.copy(), device=self.device)
                elif versioned and b.array_version(value) is None:
                    result[name] = b.clone(value)
            return result

        indices = _TOPOLOGY_ARRAYS
        if self._chain_id is not None:
            indices += ("chain_id",)
        updates = copies(self, indices)
        sep = self.inter_block_bondsep
        if isinstance(sep, np.ndarray):
            updates["inter_block_bondsep"] = self._ensure_bondsep()
        elif isinstance(sep, InterBlockBondsep):
            fields = copies(sep, ("near_blocks", "bondsep"))
            if fields:
                updates["inter_block_bondsep"] = attr.evolve(sep, **fields)
        elif versioned and sep is not None and b.array_version(sep) is None:
            updates["inter_block_bondsep"] = b.clone(sep)
        return self.replace(**updates) if updates else self

    # ---------- Lazy rotamer-view attributes ----------

    def _pose_inds(self) -> Array:
        return self._cached(
            "_pose_inds",
            lambda: self._backend().arange(
                self.n_poses, dtype=self._backend().dtype("int32"), device=self.device
            ),
        )

    block_ind_for_rot = _rot_prop(
        "block_ind_for_rot",
        lambda s, b: b.tile(
            b.arange(s.max_n_blocks, dtype=s.block_coord_offset.dtype, device=s.device),
            (s.n_poses,),
        ),
    )
    pose_ind_for_rot = _rot_prop(
        "pose_ind_for_rot",
        lambda s, b: b.broadcast_to(
            s._pose_inds()[:, None], (s.n_poses, s.max_n_blocks)
        ).reshape(-1),
    )
    block_type_ind_for_rot = property(lambda self: self.block_type_ind.reshape(-1))
    rot_offset_for_block = _rot_prop(
        "rot_offset_for_block",
        lambda s, b: b.arange(
            s.n_poses * s.max_n_blocks, dtype=b.dtype("int32"), device=s.device
        ).reshape(s.n_poses, s.max_n_blocks),
    )
    first_rot_for_block = rot_offset_for_block
    first_rot_block_type = property(lambda self: self.block_type_ind)
    n_rots_for_pose = _rot_prop(
        "n_rots_for_pose",
        lambda s, b: b.broadcast_to(
            b.full((1,), s.max_n_blocks, dtype=b.dtype("int32"), device=s.device),
            (s.n_poses,),
        ),
    )
    rot_offset_for_pose = _rot_prop(
        "rot_offset_for_pose", lambda s, _b: s.n_rots_for_pose * s._pose_inds()
    )
    n_rots_for_block = _rot_prop(
        "n_rots_for_block",
        lambda s, b: b.full(
            s.block_coord_offset.shape,
            1,
            dtype=s.block_coord_offset.dtype,
            device=s.device,
        ),
    )
    rot_coord_offset = _rot_prop(
        "rot_coord_offset",
        lambda s, _b: (
            s.block_coord_offset + (s.coords.shape[1] * s._pose_inds())[:, None]
        ).reshape(-1),
        "block_coord_offset",
    )
    pose_ind_for_atom = _rot_prop(
        "pose_ind_for_atom",
        lambda s, b: b.repeat_interleave(s._pose_inds(), s.max_n_pose_atoms),
    )

    # ---------- Dimensions & queries ----------

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    n_poses = property(
        lambda self: int(self.coords.shape[0]), doc="Poses in the batch."
    )
    max_n_blocks = property(
        lambda self: int(self.block_coord_offset.shape[1]),
        doc="Padded number of blocks per pose.",
    )
    max_n_rots_per_pose = max_n_blocks
    max_n_atoms = property(
        lambda self: int(self.packed_block_types.max_n_atoms),
        doc="Largest atom count among the packed block types.",
    )
    max_n_block_atoms = max_n_atoms
    max_n_atoms_per_block = max_n_atoms
    max_n_pose_atoms = property(
        lambda self: int(self.coords.shape[1]), doc="Padded atom count per pose."
    )
    max_n_atoms_per_pose = max_n_pose_atoms

    @property
    def n_ats_per_block(self) -> Array:
        """Atom count for each block, with zero for padding."""
        b = self._backend()
        safe = b.cast(b.clip_min(self.block_type_ind, 0), b.idx_dtype)
        counts = b.cast(self.packed_block_types.n_atoms, b.idx_dtype)
        return b.where(self.block_type_ind >= 0, counts[safe], 0)

    @property
    def real_atoms(self) -> Array:
        """Boolean mask selecting the non-padding atoms in ``coords``."""

        def build() -> Array:
            b = self._backend()
            with b.device_scope(self.device):
                inds = b.arange(
                    self.max_n_pose_atoms, dtype=b.idx_dtype, device=self.device
                )
                return inds[None, :] < b.sum(self.n_ats_per_block, axis=1)[:, None]

        return self._cached(
            "_real_atoms", build, self.block_type_ind, self.packed_block_types.n_atoms
        )

    atom_is_real = real_atoms
    n_res_per_pose = property(
        lambda self: self._backend().sum(self.block_type_ind >= 0, axis=1),
        doc="Number of non-padding residues in each pose.",
    )

    def is_real_block(self, pose_ind: int, block_ind: int) -> Array:
        """Return a scalar boolean array indicating whether a block is real."""
        return self.block_type_ind[pose_ind, block_ind] >= 0

    def block_type(self, pose_ind: int, block_ind: int) -> Any:
        """Look up the block type for a particular pose and block."""
        bti = int(self.block_type_ind[pose_ind, block_ind].item())
        if bti < 0:
            raise ValueError(
                f"pose {pose_ind} block {block_ind} is padding (no block type)"
            )
        return self.packed_block_types.active_block_types[bti]

    def get_constraint_set(self) -> ConstraintSet | None:
        """Return the optional constraint set associated with this pose stack."""
        return self.constraint_set

    def block_identity_map(self) -> Array:
        """Return each residue's padded block index for every pose."""
        b = self._backend()
        with b.device_scope(self.device):
            row = b.arange(
                self.max_n_blocks,
                dtype=self.block_coord_offset.dtype,
                device=self.device,
            )
            return (
                b.tile(row[None, :], (self.n_poses, 1))
                if b.is_mutable
                else b.broadcast_to(row, self.block_coord_offset.shape)
            )

    def expand_coords(self) -> tuple[Array, Array]:
        """Return ``[pose, residue, residue_atom, 3]`` coordinates and a real-atom mask."""
        b = self._backend()
        with b.device_scope(self.device):
            local = b.arange(
                self.max_n_block_atoms, dtype=b.idx_dtype, device=self.device
            )
            real = local < self.n_ats_per_block[..., None]
            if not self.max_n_pose_atoms:
                return (
                    b.zeros(
                        (*real.shape, 3), dtype=self.coords.dtype, device=self.device
                    ),
                    real,
                )
            flat = self.coords.reshape(-1, 3)
            offsets = b.cast(
                self.rot_coord_offset.reshape(self.n_poses, self.max_n_blocks, 1),
                b.idx_dtype,
            )
            atom_index = b.where(real, offsets + local, flat.shape[0])
            padded = b.pad(flat, ((0, 1), (0, 0)), value=0)
            return (
                _take_axis0(padded, atom_index.reshape(-1)).reshape(*real.shape, 3),
                real,
            )

    # ---------- Device transfer, cloning, indexing ----------

    def to(self, device: Device) -> PoseStack:
        """This PoseStack on ``device``, or itself if it is there already."""
        b = self._backend()
        dev = b.resolve_device(device)
        if dev == self.device:
            return self
        return attr.evolve(
            self,
            packed_block_types=self.packed_block_types.to(dev),
            inter_block_bondsep=_map_bondsep(
                self.inter_block_bondsep,
                lambda x: x.to(dev),
                lambda x: b.to_device(x, dev),
            ),
            chain_id=(
                None if self._chain_id is None else b.to_device(self._chain_id, dev)
            ),
            constraint_set=(
                None if self.constraint_set is None else self.constraint_set.to(dev)
            ),
            device=dev,
            **{k: b.to_device(getattr(self, k), dev) for k in _CORE_ARRAYS},
        )

    def _clone_fields(self, *, share_topology: bool) -> PoseStack:
        b = self._backend()
        if not b.is_mutable:
            return self

        def clone_arr(x):
            return b.clone(b.detach(x))

        keys = (
            ("coords", "block_coord_offset", "block_type_ind")
            if share_topology
            else _CORE_ARRAYS
        )
        updates: dict[str, Any] = {k: clone_arr(getattr(self, k)) for k in keys}
        updates["chain_id"] = (
            None if self._chain_id is None else clone_arr(self._chain_id)
        )
        updates["constraint_set"] = (
            None if self.constraint_set is None else self.constraint_set.clone()
        )
        if not share_topology:
            updates["inter_block_bondsep"] = _map_bondsep(
                self.inter_block_bondsep, lambda x: x.clone(), clone_arr
            )
        cloned = attr.evolve(self, **updates)
        if share_topology:
            cloned._topo_cache = self._topo_cache
        return cloned

    def clone(self) -> PoseStack:
        """Deep-copy clone of this PoseStack (no-op on immutable JAX arrays)."""
        return self._clone_fields(share_topology=False)

    def clone_sharing_topology(self) -> PoseStack:
        """Copy mutable pose state while sharing bond topology.

        Use this for coordinate updates. Treat inter-residue connections and
        bond separations as read-only in both poses. Use ``clone()`` if you
        need to edit them. Immutable JAX poses return themselves.
        """
        return self._clone_fields(share_topology=True)

    def replace(self, **updates: Any) -> PoseStack:
        """Return a copy with ``updates`` replaced."""
        return attr.evolve(self, **updates)

    def __getitem__(self, selection: Any) -> PoseStack:
        """Select a subset of poses by integer, slice, or 1-D index sequence."""
        return self._select_poses(selection, copy=True)

    def _select_poses(self, selection: Any, *, copy: bool = True) -> PoseStack:
        b = self._backend()
        indices = np.atleast_1d(np.arange(self.n_poses)[selection])
        if indices.ndim != 1:
            raise IndexError("pose selection must be one dimensional")
        is_int = isinstance(selection, (int, np.integer))
        idx: Any = (
            selection
            if isinstance(selection, slice)
            else (
                slice(int(indices[0]), int(indices[0]) + 1)
                if is_int
                else b.from_numpy(indices, device=self.device, dtype=b.idx_dtype)
            )
        )
        clone_slice = b.is_mutable and copy and isinstance(idx, slice)

        def take(a):
            taken = _take_axis0(a, idx)
            if not b.is_mutable:
                return taken
            sliced = b.detach(taken)
            return b.clone(sliced) if clone_slice else sliced

        new_ibb = _map_bondsep(
            self.inter_block_bondsep,
            lambda x: x.take_poses(idx).clone() if clone_slice else x.take_poses(idx),
            take,
        )
        constraints = (
            None
            if self.constraint_set is None
            else (
                self.constraint_set.split(int(indices[0]))
                if is_int
                else self.constraint_set._take_poses(indices)
            )
        )

        def sel_meta(obj):
            if obj is None:
                return None
            return obj.split(int(indices[0])) if is_int else obj.take(indices)

        return attr.evolve(
            self,
            **{k: take(getattr(self, k)) for k in _CORE_ARRAYS},
            inter_block_bondsep=new_ibb,
            chain_id=None if self._chain_id is None else take(self._chain_id),
            pdb_info=sel_meta(self.pdb_info),
            constraint_set=constraints,
            split_block_mapping=sel_meta(self.split_block_mapping),
        )

    def split(self, index: int) -> PoseStack:
        """Copy one pose into a new single-pose stack."""
        return self[index]

    select_poses = __getitem__


def _map_bondsep(ibb: Any, on_sparse: Any, on_dense: Any) -> Any:
    if ibb is None:
        return None
    return on_sparse(ibb) if isinstance(ibb, InterBlockBondsep) else on_dense(ibb)


def _array_snapshot(arr: Any) -> Any:
    if arr is None:
        return None
    a = np.asarray(arr)
    return (a.shape, a.dtype.str, tuple(a.flat) if a.dtype == object else a.tobytes())


class _PDBInfoAux:
    """Pytree aux wrapper that invalidates JAX caches on in-place PDBInfo edits."""

    __slots__ = ("pdb_info", "snapshot")

    def __init__(self, pdb_info: Any) -> None:
        self.pdb_info = pdb_info
        self.snapshot = (
            None
            if pdb_info is None
            else tuple(
                _array_snapshot(getattr(pdb_info, k))
                for k in ("chain_labels", "residue_labels", "residue_insertion_codes")
            )
        )

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _PDBInfoAux)
            and self.pdb_info is other.pdb_info
            and self.snapshot == other.snapshot
        )

    def __hash__(self) -> int:
        return hash((id(self.pdb_info), self.snapshot))


_PYTREE_LEAF_FIELDS = (
    ("packed_block_types", "packed_block_types"),
    ("coords", "coords"),
    ("block_coord_offset", "block_coord_offset"),
    ("inter_residue_connections", "inter_residue_connections"),
    ("inter_block_bondsep", "inter_block_bondsep"),
    ("block_type_ind", "block_type_ind"),
    ("_chain_id", "chain_id"),
    ("constraint_set", "constraint_set"),
)


def _flatten_pose_stack(p: PoseStack):
    pdb_aux = (
        getattr(p, "_lowered_pdb_info_aux", None)
        if type(p.block_type_ind).__name__ == "ArgInfo"
        else None
    )
    return (
        tuple(getattr(p, attr_name) for attr_name, _ in _PYTREE_LEAF_FIELDS),
        (
            type(p),
            pdb_aux if pdb_aux is not None else _PDBInfoAux(p.pdb_info),
            p.split_block_mapping,
        ),
    )


def _unflatten_pose_stack(aux, c):
    pose = aux[0]._from_layout(
        **{kw: val for (_, kw), val in zip(_PYTREE_LEAF_FIELDS, c)},
        pdb_info=aux[1].pdb_info,
        split_block_mapping=aux[2],
    )
    if type(c[5]).__name__ == "ArgInfo":
        pose._lowered_pdb_info_aux = aux[1]
    return pose


register_pytree_class(PoseStack, _flatten_pose_stack, _unflatten_pose_stack)
