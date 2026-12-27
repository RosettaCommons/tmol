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
TOPOLOGY_ARRAYS = (
    "constraint_function_inds",
    "constraint_atoms",
    "constraint_num_unique_blocks",
    "constraint_unique_blocks",
)
_ALL_ARRAYS = (*TOPOLOGY_ARRAYS, "constraint_params")
ConstraintFunction = Callable[[Array, Array], Array]


def count_unique_blocks(atom_indices):
    """Count distinct blocks without changing physical atom order."""
    blocks = np.sort(np.asarray(atom_indices)[:, :, 1], axis=1)
    return np.sum(blocks[:, 1:] != blocks[:, :-1], axis=1, dtype=np.int32) + 1


def replicate_constraint_atoms(n_poses, atoms):
    atoms = np.asarray(atoms, dtype=np.int32)
    result = np.tile(atoms, (n_poses, 1, 1))
    result[:, :, 0] = np.repeat(np.arange(n_poses, dtype=np.int32), len(atoms))[:, None]
    return result


@dataclass(frozen=True)
class ConstraintTopology:
    n_poses: int
    constraint_function_inds: np.ndarray
    constraint_atoms: np.ndarray
    constraint_num_unique_blocks: np.ndarray
    constraint_unique_blocks: np.ndarray

    def __post_init__(self):
        if (
            not isinstance(self.n_poses, (int, np.integer))
            or not 0 <= self.n_poses <= np.iinfo(np.int32).max
        ):
            raise ValueError("n_poses must be a nonnegative int32 count")

    @classmethod
    def empty(cls, n_poses):
        return cls(
            n_poses,
            np.zeros(0, np.int32),
            np.zeros((0, 4, 3), np.int32),
            np.zeros(0, np.int32),
            np.zeros((0, 3), np.int32),
        )

    def arrays(self):
        return {k: getattr(self, k) for k in TOPOLOGY_ARRAYS}

    def add(self, atom_indices, function_index, *, replace_empty=False):
        atoms = np.asarray(atom_indices)
        if atoms.ndim != 3 or atoms.shape[2] not in (2, 3):
            raise ValueError("atom_indices must have shape [constraint, atom, 2 or 3]")
        if not 0 < atoms.shape[1] <= MAX_N_ATOMS:
            raise ValueError(
                f"constraints must contain between 1 and {MAX_N_ATOMS} atoms"
            )
        if atoms.dtype not in (np.int32, np.int64):
            raise TypeError("atom_indices must contain 32- or 64-bit integers")
        if np.any(atoms < 0) or np.any(atoms > np.iinfo(np.int32).max):
            raise ValueError(
                "input pose/block/atom indices must be nonnegative int32 values"
            )
        if atoms.shape[2] == 3 and np.any(atoms[:, :, 0] >= self.n_poses):
            raise ValueError("constraint pose indices must be less than n_poses")
        atoms = atoms.astype(np.int32, copy=False)
        repeats = 1
        if atoms.shape[2] == 2:
            filled = np.zeros((*atoms.shape[:2], 3), np.int32)
            filled[:, :, 1:] = atoms
            atoms = replicate_constraint_atoms(self.n_poses, filled)
            repeats = self.n_poses
        if np.any(atoms[:, :, 0] != atoms[:, :1, 0]):
            raise ValueError(
                "One or more constraints contains atoms from multiple poses"
            )
        blocks = atoms[:, :, 1]
        changed = blocks != np.roll(blocks, 1, axis=1)
        changed[:, 0] = False
        second = blocks[np.arange(len(atoms)), np.argmax(changed, axis=1)]
        unique = np.stack((atoms[:, 0, 0], blocks[:, 0], second), axis=1)
        padded = np.full((len(atoms), MAX_N_ATOMS, 3), -1, np.int32)
        padded[:, : atoms.shape[1]] = atoms
        padded[:, -1] = atoms[:, -1]
        new = ConstraintTopology(
            self.n_poses,
            np.full(len(atoms), function_index, np.int32),
            padded,
            count_unique_blocks(atoms),
            unique,
        )
        if replace_empty:
            return new, repeats
        merged = {
            k: np.concatenate((getattr(self, k), v)) for k, v in new.arrays().items()
        }
        return ConstraintTopology(self.n_poses, **merged), repeats

    def split(self, index):
        return self.take_poses([index])

    def take_poses(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        n_out = len(indices)
        c_poses = self.constraint_atoms[:, :, 0]
        if n_out == 0 or c_poses.shape[0] == 0:
            return ConstraintTopology.empty(n_out), np.empty(0, dtype=np.int64)
        p0 = c_poses[:, 0]
        single_pose = bool(np.all((c_poses == p0[:, None]) | (c_poses == -1)))
        if single_pose:
            if n_out == 1:
                all_rows = np.flatnonzero(p0 == int(indices[0]))
                counts = np.array([all_rows.size], dtype=np.int64)
            else:
                order = np.argsort(p0, kind="stable")
                sorted_p = p0[order]
                starts = np.searchsorted(sorted_p, indices, side="left")
                counts = np.searchsorted(sorted_p, indices, side="right") - starts
                total = int(counts.sum())
                if not total:
                    return ConstraintTopology.empty(n_out), np.empty(0, dtype=np.int64)
                within = np.arange(total, dtype=np.int64) - np.repeat(
                    np.cumsum(counts) - counts, counts
                )
                all_rows = order[np.repeat(starts, counts) + within]
        else:
            cache: dict[int, np.ndarray] = {}
            chunks = []
            for idx in indices:
                key = int(idx)
                if key not in cache:
                    cache[key] = np.flatnonzero(np.any(c_poses == key, axis=1))
                chunks.append(cache[key])
            counts = np.asarray([c.size for c in chunks], dtype=np.int64)
            all_rows = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
        if not all_rows.size:
            return ConstraintTopology.empty(n_out), np.empty(0, dtype=np.int64)
        arrays = {k: v[all_rows] for k, v in self.arrays().items()}
        new_pose = np.repeat(np.arange(n_out, dtype=np.int32), counts)
        poses = arrays["constraint_atoms"][:, :, 0]
        mask = poses != -1
        poses[mask] = np.broadcast_to(new_pose[:, None], poses.shape)[mask]
        arrays["constraint_unique_blocks"][:, 0] = new_pose
        return ConstraintTopology(n_out, **arrays), all_rows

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
        present = [t for t in topologies if t is not None]
        if not present:
            return None
        if n_poses is None:
            n_poses = (
                sum(t.n_poses for t in present)
                if from_multiple_pose_stacks
                else present[0].n_poses
            )
        if ps_offset is None:
            sizes = [t.n_poses if t is not None else 0 for t in topologies]
            ps_offset = (
                np.cumsum([0, *sizes[:-1]])
                if from_multiple_pose_stacks
                else np.zeros(len(topologies), np.int64)
            )
        parts = []
        for t, remap, offset in zip(topologies, function_remaps, ps_offset):
            if t is None:
                continue
            arrays = {k: v.copy() for k, v in t.arrays().items()}
            arrays["constraint_function_inds"] = np.asarray(remap, dtype=np.int32)[
                t.constraint_function_inds
            ]
            poses = arrays["constraint_atoms"][:, :, 0]
            poses[poses != -1] += offset
            arrays["constraint_unique_blocks"][:, 0] += offset
            parts.append(arrays)
        return cls(
            n_poses, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        )


def merge_constraint_functions(registries):
    """Preserve public callback equality/deduplication and source order."""
    functions, remaps = [], []
    for registry in registries:
        remap = []
        for function in registry or ():
            if function in functions:
                index = functions.index(function)
            else:
                index = len(functions)
                functions.append(function)
            remap.append(index)
        remaps.append(np.asarray(remap, dtype=np.int32))
    return tuple(functions), remaps


def _validate_rotamer_constraint_identities(
    atoms, actual, pose_types, rotamers, blocks
):
    """Validate that constrained atoms keep their names across candidate rotamers."""
    rot_types = to_numpy(rotamers.block_type_ind_for_rot)
    offs = to_numpy(rotamers.rot_offset_for_block)
    cnts = to_numpy(rotamers.n_rots_for_block)
    if not rot_types.size:
        return
    valid = cnts > 0
    if not np.any(valid):
        return
    valid_p, valid_b = np.nonzero(valid)
    valid_offs = offs[valid]
    valid_ends = valid_offs + cnts[valid]
    order = np.argsort(valid_offs, kind="mergesort")
    sorted_offs = valid_offs[order]
    sorted_ends = valid_ends[order]
    if (
        sorted_offs[0] < 0
        or sorted_ends[-1] > rot_types.size
        or (sorted_offs.size > 1 and np.any(sorted_ends[:-1] > sorted_offs[1:]))
    ):
        from tmol_core.pack.pose_imposition import validate_constraint_identities

        validate_constraint_identities(
            atoms,
            pose_types,
            rot_types,
            blocks,
            rotamer_ranges=(offs, cnts),
        )
        return

    # Lossless run-length compression of candidate block types per (pose, block).
    change = np.empty(rot_types.size, dtype=bool)
    change[0] = True
    change[1:] = rot_types[1:] != rot_types[:-1]
    change[sorted_offs] = True
    run_idx = np.flatnonzero(change)
    slots = np.searchsorted(sorted_offs, run_idx, side="right") - 1
    in_range = (slots >= 0) & (run_idx < sorted_ends[np.maximum(slots, 0)])
    if not np.any(in_range):
        return
    run_idx = run_idx[in_range]
    orig_slots = order[slots[in_range]]
    rp = valid_p[orig_slots]
    rb = valid_b[orig_slots]
    rt = rot_types[run_idx]
    orig = pose_types[rp, rb]
    diff = rt != orig
    if not np.any(diff):
        return
    rp, rb, rt, orig = rp[diff], rb[diff], rt[diff], orig[diff]

    act_atoms = atoms[actual]
    has_diff = np.zeros(pose_types.shape, dtype=bool)
    has_diff[rp, rb] = True
    c_mask = has_diff[act_atoms[:, 0], act_atoms[:, 1]]
    if not np.any(c_mask):
        return
    ca = act_atoms[c_mask]
    c_orig = pose_types[ca[:, 0], ca[:, 1]]
    c_atom = ca[:, 2]
    atom_stride = int(c_atom.max()) + 1
    orig_atoms: dict[int, list[int]] = {}
    for key in np.unique(c_orig.astype(np.int64) * atom_stride + c_atom).tolist():
        o_i, a_i = divmod(key, atom_stride)
        orig_atoms.setdefault(o_i, []).append(a_i)
    constrained_pb = np.zeros(pose_types.shape, dtype=bool)
    constrained_pb[ca[:, 0], ca[:, 1]] = True
    keep_c = constrained_pb[rp, rb]
    orig_c = orig[keep_c]
    rt_c = rt[keep_c]
    n_types = len(blocks)
    if orig_c.size and (
        np.any((orig_c < 0) | (orig_c >= n_types))
        or np.any((rt_c < 0) | (rt_c >= n_types))
    ):
        raise IndexError("rotamer block type index out of range")
    pair_keys = np.unique(orig_c.astype(np.int64) * n_types + rt_c)
    for pk in pair_keys.tolist():
        o_i, s_i = divmod(pk, n_types)
        ob, sb = blocks[o_i], blocks[s_i]
        sb_n = sb.n_atoms
        for a_i in orig_atoms[o_i]:
            if a_i >= sb_n or ob.atoms[a_i].name != sb.atoms[a_i].name:
                from tmol_core.pack.pose_imposition import (
                    validate_constraint_identities,
                )

                validate_constraint_identities(
                    atoms,
                    pose_types,
                    rot_types,
                    blocks,
                    rotamer_ranges=(offs, cnts),
                )
                return


def prepare_geometric_constraint_groups(pose, constraints, *, rotamers=None):
    """Validate topology and group callbacks without reordering the atom table."""
    n_poses, max_n_atoms = pose.coords.shape[:2]
    if constraints.n_poses != n_poses:
        raise ValueError("constraint pose count does not match the molecular batch")
    atoms = to_numpy(constraints.constraint_atoms)
    functions = to_numpy(constraints.constraint_function_inds)
    registry = constraints.constraint_functions
    params = constraints.constraint_params
    if atoms.ndim != 3 or atoms.shape[1:] != (MAX_N_ATOMS, 3):
        raise ValueError("constraint atoms must have shape [constraint, 4, 3]")
    if not np.issubdtype(atoms.dtype, np.integer):
        raise TypeError("constraint atoms must contain integer indices")
    if (
        functions.shape != atoms.shape[:1]
        or not np.issubdtype(functions.dtype, np.integer)
        or np.any(functions < 0)
        or np.any(functions >= len(registry))
    ):
        raise ValueError("constraint function indices do not match the registry")
    if params.ndim != 2 or params.shape[0] != len(atoms):
        raise ValueError("constraint parameters must have one row per constraint")
    if not backend_for_array(params).is_float_dtype(params):
        raise TypeError("constraint parameters must be floating point")
    actual = atoms[..., 0] >= 0
    if not np.all(actual[:, 0]) or np.any(atoms[~actual] != -1):
        raise ValueError("constraint atoms contain invalid padding")
    p, b, a = atoms[..., 0], atoms[..., 1], atoms[..., 2]
    if np.any(actual & (p != p[:, :1])):
        raise ValueError("a constraint cannot contain atoms from multiple poses")
    p_act, b_act, a_act = p[actual], b[actual], a[actual]
    if (
        np.any(p_act >= n_poses)
        or np.any(b_act < 0)
        or np.any(b_act >= pose.max_n_blocks)
        or np.any(a_act < 0)
    ):
        raise ValueError("constraint atom index is outside the pose")
    pose_types = to_numpy(pose.block_type_ind)
    real_types = pose_types[p_act, b_act]
    n_atoms_per_type = to_numpy(pose.packed_block_types.n_atoms)
    if np.any(real_types < 0) or np.any(a_act >= n_atoms_per_type[real_types]):
        raise ValueError("constraint atom refers to molecular padding")
    if rotamers is not None and len(atoms):
        if np.any(to_numpy(constraints.constraint_num_unique_blocks) > 2):
            raise NotImplementedError(
                "sparse constraints spanning more than two blocks are not supported"
            )
        _validate_rotamer_constraint_identities(
            atoms,
            actual,
            pose_types,
            rotamers,
            pose.packed_block_types.active_block_types,
        )
    flat_atoms = np.full(atoms.shape[:2], -1, np.int32)
    flat_atoms[actual] = (
        p_act * max_n_atoms + to_numpy(pose.block_coord_offset)[p_act, b_act] + a_act
    )
    groups = []
    single_fn = len(registry) == 1
    for index, function in enumerate(registry):
        rows = (
            np.arange(len(functions), dtype=np.intp)
            if single_fn
            else np.flatnonzero(functions == index)
        )
        if not rows.size:
            continue
        req_atoms = getattr(function, "_tmol_constraint_atoms", None)
        if req_atoms is not None and not np.all(actual[rows, :req_atoms]):
            raise ValueError("constraint callback is missing required atoms")
        if params.shape[1] < getattr(function, "_tmol_constraint_parameters", 0):
            raise ValueError("constraint callback is missing required parameters")
        groups.append((function, rows))
    return tuple(groups), flat_atoms, p[:, 0]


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
        return get_runtime(
            backend_name_for_object(self.constraint_atoms) or self._default_backend
        )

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
        b = cls._class_backend(
            device if device is not None else getattr(params, "device", None)
        )
        dev = b.resolve_device(device)
        return cls(
            device=dev,
            n_poses=topology.n_poses,
            constraint_params=b.to_device(params, dev),
            constraint_functions=tuple(functions),
            **{
                k: b.from_numpy(v, device=dev, dtype=b.dtype("int32"))
                for k, v in topology.arrays().items()
            },
        )

    @classmethod
    def _concat_params(cls, params_list: Sequence[Array], device: Device) -> Array:
        b = cls._class_backend(device)
        # Empty sets have a placeholder column that must not widen real rows.
        params_list = [p for p in params_list if p.shape[0]]
        if not params_list:
            return b.empty(
                (0, 0), dtype=b.dtype("float32"), device=b.resolve_device(device)
            )
        width = max(p.shape[1] for p in params_list)
        return b.concatenate(
            [
                (
                    p
                    if p.shape[1] == width
                    else b.pad(p, ((0, 0), (0, width - p.shape[1])))
                )
                for p in params_list
            ],
            axis=0,
        )

    @classmethod
    def create_empty(
        cls, n_poses: int = 1, *, device: Device | None = None
    ) -> ConstraintSet:
        """Create an empty constraint set on a concrete device."""
        b = cls._class_backend(device)
        dev = b.resolve_device(device)
        return cls._from_topology(
            ConstraintTopology.empty(n_poses),
            b.empty((0, 1), dtype=b.dtype("float32"), device=dev),
            (),
            dev,
        )

    @classmethod
    def count_unique_blocks(cls, atom_indices: Any) -> Any:
        """Count distinct blocks, including when atoms from one block are interleaved."""
        b = cls._class_backend(getattr(atom_indices, "device", None))
        return b.from_numpy(
            count_unique_blocks(b.to_numpy(atom_indices)),
            device=getattr(atom_indices, "device", None),
            dtype=b.dtype("int32"),
        )

    @classmethod
    def replicate_constraints(
        cls, n_poses: int, c_atms: Any, c_params: Any
    ) -> tuple[Any, Any]:
        """Replicate pose-independent constraints and optional parameters."""
        b = cls._class_backend(getattr(c_atms, "device", None))
        atoms = b.from_numpy(
            replicate_constraint_atoms(n_poses, b.to_numpy(c_atms)),
            device=getattr(c_atms, "device", None),
            dtype=b.dtype("int32"),
        )
        return atoms, (
            None
            if c_params is None
            else backend_for_array(c_params).tile(c_params, (n_poses, 1))
        )

    def _prepare_add_params(
        self, constraint_function: Any, n_rows: int, params: Any
    ) -> Array:
        b = self._backend()
        if not callable(constraint_function):
            raise TypeError("constraint function must be callable")
        if params is None:
            return b.empty((n_rows, 0), dtype=b.dtype("float32"), device=self.device)
        if not b.is_array(params):
            params = b.from_numpy(params, device=self.device)
        if params.ndim != 2 or params.shape[0] != n_rows:
            raise ValueError(
                "params must have shape [constraint, parameter] with one row per constraint"
            )
        if not b.is_float_dtype(params):
            raise TypeError("constraint parameters must be floating point")
        out = b.to_device(params, self.device)
        return b.cast(out, b.dtype("float32")) if b.name == "torch" else out

    def add_constraints(
        self,
        constraint_function: ConstraintFunction,
        atom_indices: Array,
        params: Array | None = None,
    ) -> ConstraintSet:
        """Return a new set containing the existing and additional constraints.

        For each constraint, supply one to four integer ``(pose, block, atom)``
        triples in ``atom_indices``. Use ``(block, atom)`` pairs to apply the
        same constraints to every pose. If the scoring function needs parameters,
        pass one row of floating-point values per constraint in ``params``.
        """
        b = self._backend()
        b.same_device(
            ("constraint_set", self.device),
            ("atom_indices", atom_indices if b.is_array(atom_indices) else None),
            ("params", params if b.is_array(params) else None),
        )
        atoms_np = b.to_numpy(atom_indices)
        new_params = self._prepare_add_params(
            constraint_function, len(atoms_np), params
        )
        # Check before padding to four atoms and merging parameter widths.
        if atoms_np.ndim == 3 and atoms_np.shape[1] < getattr(
            constraint_function, "_tmol_constraint_atoms", 0
        ):
            raise ValueError("constraint callback is missing required atoms")
        if new_params.shape[1] < getattr(
            constraint_function, "_tmol_constraint_parameters", 0
        ):
            raise ValueError("constraint callback is missing required parameters")
        functions, remaps = merge_constraint_functions(
            (self.constraint_functions, (constraint_function,))
        )
        empty = not self.constraint_functions
        base_topo = (
            ConstraintTopology.empty(self.n_poses) if empty else self._topology()
        )
        topology, repeats = base_topo.add(
            atoms_np, int(remaps[1][0]), replace_empty=empty
        )
        if repeats != 1:
            new_params = b.tile(new_params, (repeats, 1))
        elif empty and b.is_mutable:
            new_params = b.clone(new_params)
        combined = (
            new_params
            if empty
            else self._concat_params((self.constraint_params, new_params), self.device)
        )
        return self._from_topology(topology, combined, functions, self.device)

    def add_constraints_to_all_poses(
        self,
        constraint_function: ConstraintFunction,
        atom_indices: Array,
        params: Array | None = None,
    ) -> ConstraintSet:
        """Return a new set with the constraints replicated across all poses.

        Each atom can be a ``(block, atom)`` pair or a ``(pose, block, atom)``
        triple. This method ignores the pose column.
        """
        atoms = (
            atom_indices if hasattr(atom_indices, "ndim") else np.asarray(atom_indices)
        )
        if atoms.ndim == 3 and atoms.shape[2] == 3:
            atoms = atoms[:, :, 1:3]
        return self.add_constraints(constraint_function, atoms, params)

    def _select_rows(
        self, topology: ConstraintTopology, rows: np.ndarray, *, keep_width: bool
    ) -> ConstraintSet:
        b = self._backend()
        if rows.size or keep_width:
            params = _take_axis0(
                self.constraint_params,
                b.from_numpy(rows, device=self.device, dtype=b.idx_dtype),
            )
        else:
            params = b.empty((0, 0), dtype=b.dtype("float32"), device=self.device)
        return self._from_topology(
            topology, params, self.constraint_functions, self.device
        )

    def split(self, index: int) -> ConstraintSet:
        """Split out a single pose's worth of constraints from a batch."""
        if index < 0 or index >= self.n_poses:
            raise IndexError("constraint pose index is out of range")
        topology, rows = self._topology().split(index)
        return self._select_rows(topology, rows, keep_width=True)

    def _take_poses(self, indices: np.ndarray) -> ConstraintSet:
        """Select and renumber constraints for a 1-D array of pose indices."""
        if not len(indices):
            return self.create_empty(0, device=self.device)
        topology, rows = self._topology().take_poses(indices)
        return self._select_rows(topology, rows, keep_width=False)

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
        present = [cs for cs in constraint_sets if cs is not None]
        if not present:
            return None
        b = present[0]._backend()
        dev = b.same_device(
            *((f"constraint_sets[{i}]", cs.device) for i, cs in enumerate(present))
        )
        functions, remaps = merge_constraint_functions(
            [None if cs is None else cs.constraint_functions for cs in constraint_sets]
        )
        topology = ConstraintTopology.concatenate(
            [None if cs is None else cs._topology() for cs in constraint_sets],
            remaps,
            from_multiple_pose_stacks=from_multiple_pose_stacks,
            n_poses=n_poses,
            ps_offset=(
                None if pose_stack_offset is None else b.to_numpy(pose_stack_offset)
            ),
        )
        params = cls._concat_params(
            [cs.constraint_params for cs in present],
            dev,
        )
        return cls._from_topology(topology, params, functions, dev)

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
        return attr.evolve(
            self,
            device=dev,
            **{k: b.to_device(getattr(self, k), dev) for k in _ALL_ARRAYS},
        )


register_pytree_class(
    ConstraintSet,
    lambda cs: (
        tuple(getattr(cs, k) for k in _ALL_ARRAYS),
        (type(cs), cs.n_poses, cs.constraint_functions),
    ),
    lambda aux, leaves: aux[0](
        n_poses=aux[1],
        constraint_functions=aux[2],
        **dict(zip(_ALL_ARRAYS, leaves)),
    ),
)
