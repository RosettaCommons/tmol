"""Unified PoseStack container shared by PyTorch and JAX frontends."""

from __future__ import annotations

from operator import attrgetter, methodcaller as _methodcaller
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

_TOPOLOGY_ARRAYS = ("block_coord_offset", "inter_residue_connections", "block_type_ind")
_CORE_ARRAYS = ("coords", *_TOPOLOGY_ARRAYS)
_WIDE_KEYS = (*_TOPOLOGY_ARRAYS, "chain_id")
_PDB_SNAP_KEYS = ("chain_labels", "residue_labels", "residue_insertion_codes")


def _cast_i64(b: Backend, src: Array) -> Array:
    with b.double_precision():
        return b.cast(src, b.dtype("int64"))


def _i64_prop(src_attr: str, cache_attr: str = "_i64_cache") -> property:
    key = f"{src_attr}64"

    def get(self: PoseStack) -> Array:
        src = getattr(self, src_attr)
        return self._cached(
            key,
            lambda: _cast_i64(self._backend(), src),
            src,
            cache=getattr(self, cache_attr),
        )

    return property(get)


def _rot_prop(key: str, fn: Any, *src_attrs: str) -> property:
    return property(
        lambda s: s._cached(
            key, lambda: fn(s, s._backend()), *(getattr(s, a) for a in src_attrs)
        )
    )


def _reset_layout(pose, field, value):
    # Replacing coordinates during minimization keeps the same flattened
    # indices. Changing the padded atom stride shifts every subsequent pose.
    if field.name != "coords" or pose.coords.shape != value.shape:
        pose._rot_cache = {}
    return value


def _opt(val: Any, fn: Any) -> Any:
    return None if val is None else fn(val)


@attr.s(auto_attribs=True)
class PoseStack:
    """Batch of molecular systems with shared residue-type definitions."""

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
        return cls(**{f"{k}64": None for k in _WIDE_KEYS}, **fields)

    def __attrs_post_init__(self) -> None:
        self.device = self._backend().same_device(
            ("device", self.device), ("coords", self.coords)
        )
        if self._near_blocks_in is not None or self._bondsep_in is not None:
            self.inter_block_bondsep = InterBlockBondsep(
                near_blocks=self._near_blocks_in, bondsep=self._bondsep_in
            )
            self._near_blocks_in = self._bondsep_in = None
        self._i64_cache, self._topo_cache, self._rot_cache = {}, {}, {}
        for k in _WIDE_KEYS:
            if (v := getattr(self, f"_{k}64")) is not None:
                c = (
                    self._topo_cache
                    if k == "inter_residue_connections"
                    else self._i64_cache
                )
                src = getattr(self, "_chain_id" if k == "chain_id" else k)
                self._cached(f"{k}64", lambda v=v: v, src, cache=c)
                setattr(self, f"_{k}64", None)

    def _backend(self) -> Backend:
        return backend_for_array(self.coords)

    def _arange(self, n: int, dtype: Any = None) -> Array:
        b = self._backend()
        dt = b.dtype("int32") if dtype is None else dtype
        return b.arange(n, dtype=dt, device=self.device)

    def _full(self, shape: tuple[int, ...], val: int, dtype: Any = None) -> Array:
        b = self._backend()
        dt = b.dtype("int32") if dtype is None else dtype
        return b.full(shape, val, dtype=dt, device=self.device)

    block_coord_offset64 = _i64_prop("block_coord_offset")
    inter_residue_connections64 = _i64_prop("inter_residue_connections", "_topo_cache")
    block_type_ind64 = _i64_prop("block_type_ind")
    chain_id64 = _i64_prop("chain_id")

    def _cached(self, key: str, fn: Any, *sources: Array, cache=None) -> Any:
        """Reuse layout indices while their source arrays remain unchanged."""
        cache = self._rot_cache if cache is None else cache
        hit = cache.get(key)
        if hit is not None and not sources:
            return hit[2]
        b = self._backend()
        vers = tuple(map(b.array_version, sources))
        if None in vers:
            return fn()
        if hit and hit[1] == vers and all(o is n for o, n in zip(hit[0], sources)):
            return hit[2]
        val = fn()
        if isinstance(val, InterBlockBondsep):
            arrs = (val.near_blocks, val.bondsep)
        elif isinstance(val, dict):
            arrs = val.values()
        else:
            arrs = val if isinstance(val, tuple) else (val,)
        if all(b.array_version(a) is not None for a in arrs if b.is_array(a)):
            cache[key] = (sources, vers, val)
        return val

    @property
    def chain_id(self) -> Array:
        if self._chain_id is not None:
            return self._chain_id

        def build() -> Array:
            from tmol_core.io.chain_deduction import chain_indices_for_pose

            b = self._backend()
            ids = chain_indices_for_pose(self).astype(np.int32)
            return b.from_numpy(ids, device=self.device, dtype=b.dtype("int32"))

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

        def copy_one(v):
            if isinstance(v, np.ndarray):
                return b.from_numpy(v.copy(), device=self.device)
            if versioned and v is not None and b.array_version(v) is None:
                return b.clone(v)
            return None

        def copies(obj, names):
            return {k: c for k in names if (c := copy_one(getattr(obj, k))) is not None}

        keys = _TOPOLOGY_ARRAYS + (("chain_id",) if self._chain_id is not None else ())
        updates = copies(self, keys)
        sep = self.inter_block_bondsep
        if isinstance(sep, np.ndarray):
            updates["inter_block_bondsep"] = self._ensure_bondsep()
        elif isinstance(sep, InterBlockBondsep):
            if flds := copies(sep, ("near_blocks", "bondsep")):
                updates["inter_block_bondsep"] = attr.evolve(sep, **flds)
        elif (c := copy_one(sep)) is not None:
            updates["inter_block_bondsep"] = c
        return self.replace(**updates) if updates else self

    # ---------- Lazy rotamer-view attributes ----------

    def _pose_inds(self) -> Array:
        return self._cached("_pose_inds", lambda: self._arange(self.n_poses))

    block_ind_for_rot = _rot_prop(
        "block_ind_for_rot",
        lambda s, b: b.tile(
            s._arange(s.max_n_blocks, s.block_coord_offset.dtype), (s.n_poses,)
        ),
    )
    pose_ind_for_rot = _rot_prop(
        "pose_ind_for_rot",
        lambda s, b: b.broadcast_to(
            s._pose_inds()[:, None], s.block_coord_offset.shape
        ).reshape(-1),
    )
    block_type_ind_for_rot = property(lambda self: self.block_type_ind.reshape(-1))
    rot_offset_for_block = _rot_prop(
        "rot_offset_for_block",
        lambda s, _: s._arange(s.n_poses * s.max_n_blocks).reshape(
            s.block_coord_offset.shape
        ),
    )
    first_rot_for_block = rot_offset_for_block
    first_rot_block_type = property(lambda self: self.block_type_ind)
    n_rots_for_pose = _rot_prop(
        "n_rots_for_pose",
        lambda s, b: b.broadcast_to(s._full((1,), s.max_n_blocks), (s.n_poses,)),
    )
    rot_offset_for_pose = _rot_prop(
        "rot_offset_for_pose", lambda s, _: s.n_rots_for_pose * s._pose_inds()
    )
    n_rots_for_block = _rot_prop(
        "n_rots_for_block",
        lambda s, _: s._full(s.block_coord_offset.shape, 1, s.block_coord_offset.dtype),
    )
    rot_coord_offset = _rot_prop(
        "rot_coord_offset",
        lambda s, _: (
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

    n_poses = property(__len__, doc="Poses in the batch.")
    max_n_blocks = property(
        lambda self: int(self.block_coord_offset.shape[1]),
        doc="Padded number of blocks per pose.",
    )
    max_n_rots_per_pose = max_n_blocks
    max_n_atoms = property(
        lambda self: int(self.packed_block_types.max_n_atoms),
        doc="Largest atom count among the packed block types.",
    )
    max_n_block_atoms = max_n_atoms_per_block = max_n_atoms
    max_n_pose_atoms = property(
        lambda self: int(self.coords.shape[1]), doc="Padded atom count per pose."
    )
    max_n_atoms_per_pose = max_n_pose_atoms

    @property
    def n_ats_per_block(self) -> Array:
        """Atom count for each block, with zero for padding."""
        b = self._backend()
        safe = b.cast(b.clip_min(self.block_type_ind, 0), b.idx_dtype)
        n_at = b.cast(self.packed_block_types.n_atoms, b.idx_dtype)[safe]
        return b.where(self.block_type_ind >= 0, n_at, 0)

    @property
    def real_atoms(self) -> Array:
        """Boolean mask selecting the non-padding atoms in ``coords``."""

        def build() -> Array:
            b = self._backend()
            with b.device_scope(self.device):
                i = self._arange(self.max_n_pose_atoms, b.idx_dtype)
                return i[None, :] < b.sum(self.n_ats_per_block, axis=1)[:, None]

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
        if (bti := int(self.block_type_ind[pose_ind, block_ind].item())) < 0:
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
            row = self._arange(self.max_n_blocks, self.block_coord_offset.dtype)
            if b.is_mutable:
                return b.tile(row[None, :], (self.n_poses, 1))
            return b.broadcast_to(row, self.block_coord_offset.shape)

    def expand_coords(self) -> tuple[Array, Array]:
        """Return ``[pose, residue, residue_atom, 3]`` coordinates and a real-atom mask."""
        b, dev = self._backend(), self.device
        with b.device_scope(dev):
            loc = self._arange(self.max_n_block_atoms, b.idx_dtype)
            real = loc < self.n_ats_per_block[..., None]
            if not self.max_n_pose_atoms:
                z = b.zeros((*real.shape, 3), dtype=self.coords.dtype, device=dev)
                return z, real
            flat = self.coords.reshape(-1, 3)
            offs = self.rot_coord_offset.reshape(self.n_poses, self.max_n_blocks, 1)
            idx = b.where(real, b.cast(offs, b.idx_dtype) + loc, flat.shape[0])
            padded = b.pad(flat, ((0, 1), (0, 0)), value=0)
            return _take_axis0(padded, idx.reshape(-1)).reshape(*real.shape, 3), real

    # ---------- Device transfer, cloning, indexing ----------

    def _evolve_arrays(
        self, arr_fn, ibb_fn, cs_fn=None, keys=_CORE_ARRAYS, include_ibb=True, **extra
    ) -> PoseStack:
        ups: dict[str, Any] = {k: arr_fn(getattr(self, k)) for k in keys}
        if include_ibb and (ibb := self.inter_block_bondsep) is not None:
            ups["inter_block_bondsep"] = (
                ibb_fn(ibb) if isinstance(ibb, InterBlockBondsep) else arr_fn(ibb)
            )
        return attr.evolve(
            self,
            chain_id=_opt(self._chain_id, arr_fn),
            constraint_set=_opt(self.constraint_set, cs_fn or ibb_fn),
            **ups,
            **extra,
        )

    def to(self, device: Device) -> PoseStack:
        """This PoseStack on ``device``, or itself if it is there already."""
        b = self._backend()
        if (dev := b.resolve_device(device)) == self.device:
            return self
        return self._evolve_arrays(
            lambda x: b.to_device(x, dev),
            _methodcaller("to", dev),
            packed_block_types=self.packed_block_types.to(dev),
            device=dev,
        )

    def _clone_fields(self, *, share_topology: bool) -> PoseStack:
        b = self._backend()
        if not b.is_mutable:
            return self
        keys = _CORE_ARRAYS[:2] + _CORE_ARRAYS[3:] if share_topology else _CORE_ARRAYS
        out = self._evolve_arrays(
            lambda x: b.clone(b.detach(x)),
            _methodcaller("clone"),
            keys=keys,
            include_ibb=not share_topology,
        )
        if share_topology:
            out._topo_cache = self._topo_cache
        return out

    def clone(self) -> PoseStack:
        """Deep-copy clone of this PoseStack (no-op on immutable JAX arrays)."""
        return self._clone_fields(share_topology=False)

    def clone_sharing_topology(self) -> PoseStack:
        """Copy mutable pose state while sharing read-only bond topology."""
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
        if is_int:
            i0 = int(indices[0])
            idx: Any = slice(i0, i0 + 1)
        elif isinstance(selection, slice):
            idx = selection
        else:
            idx = b.from_numpy(indices, device=self.device, dtype=b.idx_dtype)
        cl_sl = b.is_mutable and copy and isinstance(idx, slice)

        def take(a):
            t = _take_axis0(a, idx)
            if not b.is_mutable:
                return t
            t = b.detach(t)
            return b.clone(t) if cl_sl else t

        def sel(o, method="take"):
            return o.split(i0) if is_int else getattr(o, method)(indices)

        return self._evolve_arrays(
            take,
            lambda x: x.take_poses(idx).clone() if cl_sl else x.take_poses(idx),
            lambda x: sel(x, "_take_poses"),
            pdb_info=_opt(self.pdb_info, sel),
            split_block_mapping=_opt(self.split_block_mapping, sel),
        )

    def split(self, index: int) -> PoseStack:
        """Copy one pose into a new single-pose stack."""
        return self[index]

    select_poses = __getitem__


def _array_snapshot(arr: Any) -> Any:
    if arr is None:
        return None
    a = np.asarray(arr)
    return a.shape, a.dtype.str, tuple(a.flat) if a.dtype == object else a.tobytes()


class _PDBInfoAux:
    """Pytree aux wrapper that invalidates JAX caches on in-place PDBInfo edits."""

    __slots__ = ("pdb_info", "snapshot")

    def __init__(self, pdb_info: Any) -> None:
        self.pdb_info = pdb_info
        self.snapshot = _opt(
            pdb_info,
            lambda p: tuple(_array_snapshot(getattr(p, k)) for k in _PDB_SNAP_KEYS),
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
    "packed_block_types",
    "coords",
    *_TOPOLOGY_ARRAYS[:2],
    "inter_block_bondsep",
    "block_type_ind",
    "_chain_id",
    "constraint_set",
)
_pose_leaves = attrgetter(*_PYTREE_LEAF_FIELDS)
_layout_keys = tuple(name.lstrip("_") for name in _PYTREE_LEAF_FIELDS)


def _flatten_pose_stack(p: PoseStack):
    aux = getattr(p, "_lowered_pdb_info_aux", None)
    if aux is None or type(p.block_type_ind).__name__ != "ArgInfo":
        aux = _PDBInfoAux(p.pdb_info)
    return _pose_leaves(p), (type(p), aux, p.split_block_mapping)


def _unflatten_pose_stack(aux, c):
    pose = aux[0]._from_layout(
        **dict(zip(_layout_keys, c)),
        pdb_info=aux[1].pdb_info,
        split_block_mapping=aux[2],
    )
    if type(c[5]).__name__ == "ArgInfo":
        pose._lowered_pdb_info_aux = aux[1]
    return pose


register_pytree_class(PoseStack, _flatten_pose_stack, _unflatten_pose_stack)
