"""Constraint atom topology and batched differentiable parameter storage."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import attr
import numpy as np

from tmol_core.pose.bond_separation import _take_axis0
from tmol_core.runtime import (
    Array,
    Backend,
    Device,
    backend_for_array,
    backend_name_for_object,
    get_runtime,
    register_pytree_class,
    to_numpy,
)

MAX_N_ATOMS = 4
_INT32_MAX = np.iinfo(np.int32).max
TOPOLOGY_ARRAYS = (
    "constraint_function_inds",
    "constraint_atoms",
    "constraint_num_unique_blocks",
    "constraint_unique_blocks",
)
_ALL_ARRAYS = (*TOPOLOGY_ARRAYS, "constraint_params")
ConstraintFunction = Callable[[Array, Array], Array]


def _i32(b: Backend, arr: Any, dev: Device) -> Array:
    return b.from_numpy(arr, device=dev, dtype=b.dtype("int32"))


def _f32_empty(b: Backend, shape: tuple[int, int], dev: Device) -> Array:
    return b.empty(shape, dtype=b.dtype("float32"), device=dev)


def count_unique_blocks(atom_indices):
    """Count distinct blocks without changing physical atom order."""
    blks = np.sort(np.asarray(atom_indices)[:, :, 1], axis=1)
    return np.sum(blks[:, 1:] != blks[:, :-1], axis=1, dtype=np.int32) + 1


def replicate_constraint_atoms(n_poses, atoms):
    atoms = np.asarray(atoms, dtype=np.int32)
    out = np.tile(atoms, (n_poses, 1, 1))
    out[:, :, 0] = np.repeat(np.arange(n_poses, dtype=np.int32), len(atoms))[:, None]
    return out


@dataclass(frozen=True)
class ConstraintTopology:
    n_poses: int
    constraint_function_inds: np.ndarray
    constraint_atoms: np.ndarray
    constraint_num_unique_blocks: np.ndarray
    constraint_unique_blocks: np.ndarray

    def __post_init__(self):
        if not isinstance(self.n_poses, (int, np.integer)) or not (
            0 <= self.n_poses <= _INT32_MAX
        ):
            raise ValueError("n_poses must be a nonnegative int32 count")

    @classmethod
    def empty(cls, n_poses):
        return cls(n_poses, *(np.zeros(s, np.int32) for s in (0, (0, 4, 3), 0, (0, 3))))

    def arrays(self):
        return {k: getattr(self, k) for k in TOPOLOGY_ARRAYS}

    def add(self, atom_indices, function_index, *, replace_empty=False):
        at = np.asarray(atom_indices)
        if at.ndim != 3 or at.shape[2] not in (2, 3):
            raise ValueError("atom_indices must have shape [constraint, atom, 2 or 3]")
        if not 0 < at.shape[1] <= MAX_N_ATOMS:
            raise ValueError(
                f"constraints must contain between 1 and {MAX_N_ATOMS} atoms"
            )
        if at.dtype not in (np.int32, np.int64):
            raise TypeError("atom_indices must contain 32- or 64-bit integers")
        if np.any(at < 0) or np.any(at > _INT32_MAX):
            raise ValueError(
                "input pose/block/atom indices must be nonnegative int32 values"
            )
        if at.shape[2] == 3 and np.any(at[:, :, 0] >= self.n_poses):
            raise ValueError("constraint pose indices must be less than n_poses")
        at, reps = at.astype(np.int32, copy=False), 1
        if at.shape[2] == 2:
            at = replicate_constraint_atoms(
                self.n_poses, np.pad(at, ((0, 0), (0, 0), (1, 0)))
            )
            reps = self.n_poses
        if np.any(at[:, :, 0] != at[:, :1, 0]):
            raise ValueError(
                "One or more constraints contains atoms from multiple poses"
            )
        blks = at[:, :, 1]
        sec = blks[np.arange(len(at)), np.argmax(blks != blks[:, :1], axis=1)]
        pad = np.full((len(at), MAX_N_ATOMS, 3), -1, np.int32)
        pad[:, : at.shape[1]], pad[:, -1] = at, at[:, -1]
        new = ConstraintTopology(
            self.n_poses,
            np.full(len(at), function_index, np.int32),
            pad,
            count_unique_blocks(at),
            np.stack((at[:, 0, 0], blks[:, 0], sec), axis=1),
        )
        if replace_empty:
            return new, reps
        merged = {
            k: np.concatenate((getattr(self, k), v)) for k, v in new.arrays().items()
        }
        return ConstraintTopology(self.n_poses, **merged), reps

    def split(self, index):
        return self.take_poses([index])

    def take_poses(self, indices):
        idx = np.asarray(indices, np.int64)
        n_out, cp = len(idx), self.constraint_atoms[:, :, 0]
        if not n_out or not cp.shape[0]:
            return ConstraintTopology.empty(n_out), np.empty(0, np.int64)
        p0 = cp[:, 0]
        if bool(np.all((cp == p0[:, None]) | (cp == -1))):
            if n_out == 1:
                rows = np.flatnonzero(p0 == int(idx[0]))
                cnts = np.array([rows.size], np.int64)
            else:
                order = np.argsort(p0, kind="stable")
                sp = p0[order]
                st = np.searchsorted(sp, idx, side="left")
                cnts = np.searchsorted(sp, idx, side="right") - st
                if not (tot := int(cnts.sum())):
                    return ConstraintTopology.empty(n_out), np.empty(0, np.int64)
                shifts = st - (np.cumsum(cnts) - cnts)
                rows = order[np.arange(tot) + np.repeat(shifts, cnts)]
                del order, sp, st, shifts
        else:
            cache: dict[int, np.ndarray] = {}
            chunks = []
            for i in idx:
                if (r := cache.get(k := int(i))) is None:
                    r = cache[k] = np.flatnonzero(np.any(cp == k, axis=1))
                chunks.append(r)
            cnts = np.asarray([c.size for c in chunks], np.int64)
            rows = np.concatenate(chunks)
        if not rows.size:
            return ConstraintTopology.empty(n_out), np.empty(0, np.int64)
        arrs = {k: v[rows] for k, v in self.arrays().items()}
        np_id = np.repeat(np.arange(n_out, dtype=np.int32), cnts)
        ps = arrs["constraint_atoms"][:, :, 0]
        np.copyto(ps, np_id[:, None], where=ps != -1)
        arrs["constraint_unique_blocks"][:, 0] = np_id
        return ConstraintTopology(n_out, **arrs), rows

    @classmethod
    def concatenate(
        cls,
        topologies,
        function_remaps,
        *,
        from_multiple_pose_stacks=True,
        n_poses=None,
        ps_offset=None,
    ):
        if not (pres := [t for t in topologies if t is not None]):
            return None
        multi = from_multiple_pose_stacks
        if n_poses is None:
            n_poses = sum(t.n_poses for t in pres) if multi else pres[0].n_poses
        if ps_offset is None:
            sz = [0 if t is None else t.n_poses for t in topologies]
            ps_offset = (
                np.cumsum([0, *sz[:-1]]) if multi else np.zeros(len(sz), np.int64)
            )
        parts = []
        for t, remap, off in zip(topologies, function_remaps, ps_offset):
            if t is None:
                continue
            arrs = {k: v.copy() for k, v in t.arrays().items()}
            arrs["constraint_function_inds"] = np.asarray(remap, np.int32)[
                t.constraint_function_inds
            ]
            ps = arrs["constraint_atoms"][:, :, 0]
            ps[ps != -1] += off
            arrs["constraint_unique_blocks"][:, 0] += off
            parts.append(arrs)
        return cls(
            n_poses, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        )


def merge_constraint_functions(registries):
    """Preserve public callback equality/deduplication and source order."""
    fns, remaps = [], []
    for reg in registries:
        rm = []
        for fn in reg or ():
            if fn in fns:
                i = fns.index(fn)
            else:
                i = len(fns)
                fns.append(fn)
            rm.append(i)
        remaps.append(np.asarray(rm, np.int32))
    return tuple(fns), remaps


def _validate_rotamer_constraint_identities(
    atoms, active_indices, pose_types, rotamers, blocks
):
    """Validate that constrained atoms keep their names across candidate rotamers."""
    rt, offs, cnts = (
        to_numpy(getattr(rotamers, k))
        for k in ("block_type_ind_for_rot", "rot_offset_for_block", "n_rots_for_block")
    )

    def fallback():
        from tmol_core.pack.pose_imposition import validate_constraint_identities

        validate_constraint_identities(
            atoms, pose_types, rt, blocks, rotamer_ranges=(offs, cnts)
        )

    valid = cnts > 0
    if not rt.size or not np.any(valid):
        return
    vp, vb = np.nonzero(valid)
    st = offs[valid]
    order = np.argsort(st, kind="mergesort")
    so, se = st[order], (st + cnts[valid])[order]
    if so[0] < 0 or se[-1] > rt.size or np.any(se[:-1] > so[1:]):
        return fallback()

    # Lossless run-length compression of candidate block types per (pose, block).
    chg = np.empty(rt.size, bool)
    chg[0], chg[1:] = True, rt[1:] != rt[:-1]
    chg[so] = True
    ridx = np.flatnonzero(chg)
    slots = np.searchsorted(so, ridx, side="right") - 1
    in_r = (slots >= 0) & (ridx < se[np.maximum(slots, 0)])
    oslots = order[slots[in_r]]
    rp, rb = vp[oslots], vb[oslots]
    crt, orig = rt[ridx[in_r]], pose_types[rp, rb]
    if not np.any(diff := crt != orig):
        return
    p, b, a = active_indices
    sites = np.zeros(pose_types.shape, bool)
    sites[p, b] = True
    if not np.any(diff := diff & sites[rp, rb]):
        return
    oc, rc = orig[diff], crt[diff]
    sites.fill(False)
    sites[rp[diff], rb[diff]] = True
    ch = sites[p, b]
    co_t, ca = pose_types[p[ch], b[ch]], a[ch]
    stride, o_atoms = int(ca.max()) + 1, {}
    for key in np.unique(co_t.astype(np.int64) * stride + ca).tolist():
        oi, ai = divmod(key, stride)
        o_atoms.setdefault(oi, []).append(ai)
    n_t = len(blocks)
    if np.any((oc < 0) | (oc >= n_t) | (rc < 0) | (rc >= n_t)):
        raise IndexError("rotamer block type index out of range")
    for pk in np.unique(oc.astype(np.int64) * n_t + rc).tolist():
        oi, si = divmod(pk, n_t)
        ob, sb = blocks[oi], blocks[si]
        if any(
            ai >= sb.n_atoms or ob.atoms[ai].name != sb.atoms[ai].name
            for ai in o_atoms[oi]
        ):
            return fallback()


def prepare_geometric_constraint_groups(pose, constraints, *, rotamers=None):
    """Validate topology and group callbacks without reordering the atom table."""
    n_p, max_a = pose.coords.shape[:2]
    if constraints.n_poses != n_p:
        raise ValueError("constraint pose count does not match the molecular batch")
    at = to_numpy(constraints.constraint_atoms)
    fn_i = to_numpy(constraints.constraint_function_inds)
    reg, params = constraints.constraint_functions, constraints.constraint_params
    if at.ndim != 3 or at.shape[1:] != (MAX_N_ATOMS, 3):
        raise ValueError("constraint atoms must have shape [constraint, 4, 3]")
    if not np.issubdtype(at.dtype, np.integer):
        raise TypeError("constraint atoms must contain integer indices")
    if (
        fn_i.shape != at.shape[:1]
        or not np.issubdtype(fn_i.dtype, np.integer)
        or np.any(fn_i < 0)
        or np.any(fn_i >= len(reg))
    ):
        raise ValueError("constraint function indices do not match the registry")
    if params.ndim != 2 or params.shape[0] != len(at):
        raise ValueError("constraint parameters must have one row per constraint")
    if not backend_for_array(params).is_float_dtype(params):
        raise TypeError("constraint parameters must be floating point")
    p = at[..., 0]
    act = p >= 0
    if not np.all(act[:, 0]) or np.any(at[~act] != -1):
        raise ValueError("constraint atoms contain invalid padding")
    if np.any(act & (p != p[:, :1])):
        raise ValueError("a constraint cannot contain atoms from multiple poses")
    pa, ba, aa = active = at[act].T
    if (
        (pa >= n_p).any()
        or (ba < 0).any()
        or (ba >= pose.max_n_blocks).any()
        or (aa < 0).any()
    ):
        raise ValueError("constraint atom index is outside the pose")
    pt = to_numpy(pose.block_type_ind)
    rt = pt[pa, ba]
    if np.any(rt < 0) or np.any(aa >= to_numpy(pose.packed_block_types.n_atoms)[rt]):
        raise ValueError("constraint atom refers to molecular padding")
    if rotamers is not None and len(at):
        if np.any(to_numpy(constraints.constraint_num_unique_blocks) > 2):
            raise NotImplementedError(
                "sparse constraints spanning more than two blocks are not supported"
            )
        _validate_rotamer_constraint_identities(
            at, active, pt, rotamers, pose.packed_block_types.active_block_types
        )
    flat = np.full(at.shape[:2], -1, np.int32)
    flat[act] = pa * max_a + to_numpy(pose.block_coord_offset)[pa, ba] + aa
    groups, one = [], len(reg) == 1
    for i, fn in enumerate(reg):
        rows = np.arange(len(fn_i), dtype=np.intp) if one else np.flatnonzero(fn_i == i)
        if not rows.size:
            continue
        req = getattr(fn, "_tmol_constraint_atoms", None)
        if req is not None and not np.all(act[rows, :req]):
            raise ValueError("constraint callback is missing required atoms")
        if params.shape[1] < getattr(fn, "_tmol_constraint_parameters", 0):
            raise ValueError("constraint callback is missing required parameters")
        groups.append((fn, rows))
    return tuple(groups), flat, p[:, 0]


@attr.s(frozen=True, slots=True, auto_attribs=True)
class ConstraintSet:
    """Immutable batched coordinate constraints and their array storage."""

    MAX_N_ATOMS: ClassVar[int] = MAX_N_ATOMS
    _default_backend: ClassVar[str | None] = None

    n_poses: int
    constraint_function_inds: Array
    constraint_atoms: Array
    constraint_params: Array
    constraint_num_unique_blocks: Array
    constraint_unique_blocks: Array
    constraint_functions: tuple[ConstraintFunction, ...]
    device: Device | None = attr.ib(default=None, kw_only=True)

    def __attrs_post_init__(self) -> None:
        dev = self._backend().same_device(
            ("device", self.device), ("constraint_atoms", self.constraint_atoms)
        )
        object.__setattr__(self, "device", dev)

    def _backend(self) -> Backend:
        return self._class_backend(self.constraint_atoms)

    @classmethod
    def _class_backend(cls, hint: Any = None) -> Backend:
        return get_runtime(backend_name_for_object(hint) or cls._default_backend)

    @property
    def n_constraints(self) -> int:
        return int(self.constraint_atoms.shape[0])

    def _topology(self) -> ConstraintTopology:
        b = self._backend()
        return ConstraintTopology(
            self.n_poses, **{k: b.to_numpy(getattr(self, k)) for k in TOPOLOGY_ARRAYS}
        )

    @classmethod
    def _from_topology(
        cls,
        topology: ConstraintTopology,
        params: Array,
        functions: Sequence[ConstraintFunction],
        device: Device = None,
    ) -> ConstraintSet:
        hint = device if device is not None else getattr(params, "device", None)
        b = cls._class_backend(hint)
        dev = b.resolve_device(device)
        return cls(
            device=dev,
            n_poses=topology.n_poses,
            constraint_params=b.to_device(params, dev),
            constraint_functions=tuple(functions),
            **{k: _i32(b, v, dev) for k, v in topology.arrays().items()},
        )

    @classmethod
    def _concat_params(cls, params_list: Sequence[Array], device: Device) -> Array:
        b = cls._class_backend(device)
        # Empty sets have a placeholder column that must not widen real rows.
        if not (rows := [p for p in params_list if p.shape[0]]):
            return _f32_empty(b, (0, 0), b.resolve_device(device))
        w = max(p.shape[1] for p in rows)
        padded = [
            p if p.shape[1] == w else b.pad(p, ((0, 0), (0, w - p.shape[1])))
            for p in rows
        ]
        return b.concatenate(padded)

    @classmethod
    def create_empty(
        cls, n_poses: int = 1, *, device: Device | None = None
    ) -> ConstraintSet:
        """Create an empty constraint set on a concrete device."""
        b = cls._class_backend(device)
        dev = b.resolve_device(device)
        return cls._from_topology(
            ConstraintTopology.empty(n_poses), _f32_empty(b, (0, 1), dev), (), dev
        )

    @classmethod
    def count_unique_blocks(cls, atom_indices: Any) -> Any:
        """Count distinct blocks, including when atoms from one block are interleaved."""
        b = cls._class_backend(dev := getattr(atom_indices, "device", None))
        return _i32(b, count_unique_blocks(b.to_numpy(atom_indices)), dev)

    @classmethod
    def replicate_constraints(
        cls, n_poses: int, c_atms: Any, c_params: Any
    ) -> tuple[Any, Any]:
        """Replicate pose-independent constraints and optional parameters."""
        b = cls._class_backend(dev := getattr(c_atms, "device", None))
        atoms = _i32(b, replicate_constraint_atoms(n_poses, b.to_numpy(c_atms)), dev)
        if c_params is not None:
            c_params = backend_for_array(c_params).tile(c_params, (n_poses, 1))
        return atoms, c_params

    def _prepare_add_params(
        self, constraint_function: Any, n_rows: int, params: Any
    ) -> Array:
        b, dev = self._backend(), self.device
        if not callable(constraint_function):
            raise TypeError("constraint function must be callable")
        if params is None:
            return _f32_empty(b, (n_rows, 0), dev)
        pa = params if b.is_array(params) else b.from_numpy(params, device=dev)
        if pa.ndim != 2 or pa.shape[0] != n_rows:
            raise ValueError(
                "params must have shape [constraint, parameter] with one row per constraint"
            )
        if not b.is_float_dtype(pa):
            raise TypeError("constraint parameters must be floating point")
        out = b.to_device(pa, dev)
        return b.cast(out, b.dtype("float32")) if b.name == "torch" else out

    def add_constraints(
        self,
        constraint_function: ConstraintFunction,
        atom_indices: Array,
        params: Array | None = None,
    ) -> ConstraintSet:
        """Return a new set containing the existing and additional constraints."""
        b, fn, dev = self._backend(), constraint_function, self.device
        b.same_device(
            ("constraint_set", dev),
            ("atom_indices", atom_indices if b.is_array(atom_indices) else None),
            ("params", params if b.is_array(params) else None),
        )
        at = b.to_numpy(atom_indices)
        np_arr = self._prepare_add_params(fn, len(at), params)
        # Check before padding to four atoms and merging parameter widths.
        if at.ndim == 3 and at.shape[1] < getattr(fn, "_tmol_constraint_atoms", 0):
            raise ValueError("constraint callback is missing required atoms")
        if np_arr.shape[1] < getattr(fn, "_tmol_constraint_parameters", 0):
            raise ValueError("constraint callback is missing required parameters")
        fns, rms = merge_constraint_functions((self.constraint_functions, (fn,)))
        empty = not self.constraint_functions
        base = ConstraintTopology.empty(self.n_poses) if empty else self._topology()
        topo, reps = base.add(at, int(rms[1][0]), replace_empty=empty)
        if reps != 1:
            np_arr = b.tile(np_arr, (reps, 1))
        elif empty and b.is_mutable:
            np_arr = b.clone(np_arr)
        comb = (
            np_arr
            if empty
            else self._concat_params((self.constraint_params, np_arr), dev)
        )
        return self._from_topology(topo, comb, fns, dev)

    def add_constraints_to_all_poses(
        self,
        constraint_function: ConstraintFunction,
        atom_indices: Array,
        params: Array | None = None,
    ) -> ConstraintSet:
        """Return a new set with the constraints replicated across all poses."""
        at = atom_indices if hasattr(atom_indices, "ndim") else np.asarray(atom_indices)
        if at.ndim == 3 and at.shape[2] == 3:
            at = at[:, :, 1:3]
        return self.add_constraints(constraint_function, at, params)

    def _select_rows(
        self, topology: ConstraintTopology, rows: np.ndarray, *, keep_width: bool
    ) -> ConstraintSet:
        b, dev = self._backend(), self.device
        if rows.size or keep_width:
            idx = b.from_numpy(rows, device=dev, dtype=b.idx_dtype)
            params = _take_axis0(self.constraint_params, idx)
        else:
            params = _f32_empty(b, (0, 0), dev)
        return self._from_topology(topology, params, self.constraint_functions, dev)

    def split(self, index: int) -> ConstraintSet:
        """Split out a single pose's worth of constraints from a batch."""
        if index < 0 or index >= self.n_poses:
            raise IndexError("constraint pose index is out of range")
        return self._select_rows(*self._topology().split(index), keep_width=True)

    def _take_poses(self, indices: np.ndarray) -> ConstraintSet:
        """Select and renumber constraints for a 1-D array of pose indices."""
        if not len(indices):
            return self.create_empty(0, device=self.device)
        return self._select_rows(
            *self._topology().take_poses(indices), keep_width=False
        )

    @classmethod
    def concatenate(
        cls,
        constraint_sets: Sequence[ConstraintSet | None],
        n_poses: int | None = None,
        pose_stack_offset: Array | None = None,
        *,
        from_multiple_pose_stacks: bool = True,
    ) -> ConstraintSet | None:
        """Combine constraints and callbacks, optionally shifting pose indices."""
        if not (pres := [cs for cs in constraint_sets if cs is not None]):
            return None
        b = pres[0]._backend()
        dev = b.same_device(
            *((f"constraint_sets[{i}]", c.device) for i, c in enumerate(pres))
        )
        fns, rms = merge_constraint_functions(
            [None if c is None else c.constraint_functions for c in constraint_sets]
        )
        off = None if pose_stack_offset is None else b.to_numpy(pose_stack_offset)
        topo = ConstraintTopology.concatenate(
            [None if c is None else c._topology() for c in constraint_sets],
            rms,
            from_multiple_pose_stacks=from_multiple_pose_stacks,
            n_poses=n_poses,
            ps_offset=off,
        )
        params = cls._concat_params([c.constraint_params for c in pres], dev)
        return cls._from_topology(topo, params, fns, dev)

    def clone(self) -> ConstraintSet:
        """Return a copy with independent array storage."""
        b = self._backend()
        return attr.evolve(self, **{k: b.clone(getattr(self, k)) for k in _ALL_ARRAYS})

    def to(self, device: Device) -> ConstraintSet:
        """Return a copy whose arrays and metadata use ``device``."""
        b = self._backend()
        dev = b.resolve_device(device)
        if dev == self.device and all(
            b.device_of(getattr(self, k)) == dev for k in _ALL_ARRAYS
        ):
            return self
        moved = {k: b.to_device(getattr(self, k), dev) for k in _ALL_ARRAYS}
        return attr.evolve(self, device=dev, **moved)


register_pytree_class(
    ConstraintSet,
    lambda cs: (
        tuple(getattr(cs, k) for k in _ALL_ARRAYS),
        (type(cs), cs.n_poses, cs.constraint_functions),
    ),
    lambda aux, leaves: aux[0](
        n_poses=aux[1], constraint_functions=aux[2], **dict(zip(_ALL_ARRAYS, leaves))
    ),
)
