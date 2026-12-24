"""Shared differentiable constraint formulas and their public callbacks.

These formulas remain in the frontend's differentiation graph. ``norm`` takes
vectors along the last dimension and uses the zero derivative at zero length;
``torsion`` evaluates TMol's four-atom angle and plane weight. The adapter supplies
array primitives without importing a framework here.
"""

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, TypeVar

import numpy

from tmol_core.runtime import Array, backend_for_array, to_numpy

if TYPE_CHECKING:
    from tmol_core.pose.pose_stack import PoseStack

PoseT = TypeVar("PoseT", bound="PoseStack")


@dataclass(frozen=True)
class ConstraintOps:
    norm: Callable
    where: Callable
    trunc: Callable
    sign: Callable
    torsion: Callable
    cross: Callable
    atan2: Callable


def harmonic(atoms, params, ops):
    """Distance restraint; parameters are target distance and standard deviation."""
    dist = ops.norm(atoms[:, 0] - atoms[:, 1])
    return ((dist - params[:, 0]) / params[:, 1]) ** 2


def harmonic_angle(atoms, params, ops):
    """Three-atom angle at the middle atom, with target and deviation in radians."""
    u, v = atoms[:, 0] - atoms[:, 1], atoms[:, 2] - atoms[:, 1]
    y = ops.norm(ops.cross(u, v))
    x = (u * v).sum(-1)
    # A collapsed arm has no direction. Use zero angle and a finite subgradient.
    angle = ops.atan2(y, ops.where((x == 0) & (y == 0), 1, x))
    return ((angle - params[:, 0]) / params[:, 1]) ** 2


def harmonic_coordinate(atoms, params, ops):
    """Coordinate restraint; parameters are distance, target xyz, deviation."""
    dist = ops.norm(atoms[:, 0] - params[:, 1:4])
    return ((dist - params[:, 0]) / params[:, 4]) ** 2


def bounded(atoms, params, ops):
    """Bounded distance; parameters are lower, upper, deviation, tail switch.

    The legacy upper transition is upper + 0.5 * deviation, independent of the
    tail-switch parameter. Mask operands before arithmetic so inactive branches
    retain zero derivatives even when their unused deviation is zero.
    """
    lb, ub, sd, rswitch = (params[:, i] for i in range(4))
    dist = ops.norm(atoms[:, 0] - atoms[:, 1])
    lower = dist < lb
    upper = (ub < dist) & (dist <= ub + 0.5 * sd)
    tail = dist > ub + 0.5 * sd
    lower_value = (ops.where(lower, lb - dist, 0) / ops.where(lower, sd, 1)) ** 2
    upper_value = (ops.where(upper, dist - ub, 0) / ops.where(upper, sd, 1)) ** 2
    switch = ops.where(tail, rswitch, 0)
    tail_value = (
        2 * switch * (ops.where(tail, dist - ub, 0) / ops.where(tail, sd, 1))
        - switch**2
    )
    return ops.where(tail, tail_value, ops.where(upper, upper_value, lower_value))


def circularharmonic(atoms, params, ops):
    """Periodic torsion restraint; parameters are target radians, deviation, offset."""
    angle, weight = ops.torsion(atoms)
    delta = angle - params[:, 0]
    turns = delta / (2 * math.pi)
    rounded = ops.trunc(turns + ops.sign(turns) * 0.5)
    # Preserve the established subtraction order and away-from-zero tie rule.
    nearest = angle - rounded * (2 * math.pi)
    z = (nearest - params[:, 0]) / params[:, 1]
    return weight * (z * z + params[:, 2])


def coordinate_flatbottom(atoms, params, ops):
    """Flat-bottom coordinate restraint; parameters are target xyz, k, tolerance."""
    dist = ops.norm(atoms[:, 0] - params[:, :3])
    delta = ops.where(dist > params[:, 4], dist - params[:, 4], 0)
    return 0.5 * params[:, 3] * delta**2


def _callback(formula, atoms, parameters):
    """Bind the frontend primitives and declare the unpadded input widths."""

    def score(
        cls,
        atoms: Array | None = None,
        params: Array | None = None,
        *,
        xyz: Array | None = None,
    ) -> Array:
        # Preserve the original Torch (atoms) and JAX (xyz) keyword names.
        if xyz is not None:
            if atoms is not None:
                raise TypeError("supply only one of atoms and xyz")
            atoms = xyz
        return formula(atoms, params, cls._constraint_ops)

    score.__name__ = formula.__name__
    score.__doc__ = formula.__doc__
    score._tmol_constraint_atoms = atoms
    score._tmol_constraint_parameters = parameters
    return classmethod(score)


class ConstraintFunctions:
    """Built-in constraints available on either frontend's energy term."""

    _constraint_ops: ConstraintOps
    harmonic = _callback(harmonic, 2, 2)
    harmonic_angle = _callback(harmonic_angle, 3, 2)
    harmonic_coordinate = _callback(harmonic_coordinate, 1, 5)
    bounded = _callback(bounded, 2, 4)
    circularharmonic = _callback(circularharmonic, 4, 3)
    circular_harmonic = circularharmonic
    coordinate_flatbottom = _callback(coordinate_flatbottom, 1, 5)

    @classmethod
    def _append_constraints(cls, pose_stack, fn, atoms, params):
        constraints = pose_stack.constraint_set
        if constraints is None:
            constraints = cls._constraint_set_type.create_empty(
                n_poses=pose_stack.n_poses, device=pose_stack.device
            )
        return pose_stack.replace(
            constraint_set=constraints.add_constraints(fn, atoms, params)
        )

    @classmethod
    def constrain_closest_interchain_ca_pair(
        cls, pose_stack: PoseT, chain_a: str, chain_b: str, *, std_dev: float = 0.5
    ) -> PoseT:
        """Restrain the closest CA-CA pair between two chains to its current distance."""
        labels = pose_stack.pdb_info.chain_labels
        atoms, params = closest_interchain_ca_pairs(
            pose_stack.packed_block_types.active_block_types,
            pose_stack.block_type_ind,
            pose_stack.block_coord_offset,
            pose_stack.coords,
            labels == chain_a,
            labels == chain_b,
            chain_a,
            chain_b,
            std_dev=std_dev,
        )
        be = backend_for_array(pose_stack.coords)
        return cls._append_constraints(
            pose_stack,
            cls.harmonic,
            be.from_numpy(atoms, device=pose_stack.device),
            be.from_numpy(params, device=pose_stack.device),
        )

    @classmethod
    def _add_coordinate_constraints(cls, pose_stack, atom_names=None, *, std_dev=0.5):
        atoms, target = coordinate_constraint_targets(pose_stack, atom_names)
        be = backend_for_array(target)
        zero = be.zeros((len(atoms), 1), dtype=target.dtype, device=pose_stack.device)
        params = be.concatenate((zero, target, zero + std_dev), axis=1)
        return cls._append_constraints(
            pose_stack, cls.harmonic_coordinate, atoms, params
        )

    @classmethod
    def constrain_all_ca(cls, pose_stack: PoseT) -> PoseT:
        """Add coordinate constraints at every available protein CA atom."""
        return cls._add_coordinate_constraints(pose_stack, atom_names=("CA",))


def constraint_scores(constraint_function, atoms, params):
    """Evaluate one group of rows, preserving the frontend's gradient graph."""
    penalties = constraint_function(atoms, params)
    if penalties.shape != (atoms.shape[0],):
        raise ValueError("constraint callback must return one energy per constraint")
    return penalties


def mainchain_atom_indices(
    active_block_types,
    block_type_ind,
    block_coord_offset,
    atom_names=None,
):
    """Return vectorized ``(pose_inds, block_inds, local_atoms, flat_atoms)``.

    When ``atom_names`` is ``None``, uses each block type's declared
    ``properties.polymer.mainchain_atoms``; otherwise selects the listed atom
    names present on each block type in the given order.
    """
    bti = to_numpy(block_type_ind, dtype=numpy.int64)
    offsets = to_numpy(block_coord_offset, dtype=numpy.int64)
    per_type = []
    for bt in active_block_types:
        if atom_names is None:
            names = bt.properties.polymer.mainchain_atoms
            per_type.append([bt.atom_to_idx[name] for name in names])
        elif hasattr(bt, "atom_to_idx"):
            per_type.append(
                [bt.atom_to_idx[name] for name in atom_names if name in bt.atom_to_idx]
            )
        else:
            # Support sequence-of-atom-names rows from lightweight test doubles.
            wanted = []
            for name in atom_names:
                try:
                    wanted.append(bt.index(name))
                except ValueError:
                    continue
            per_type.append(wanted)
    max_width = max((len(row) for row in per_type), default=0)
    empty = numpy.empty((0,), dtype=numpy.int64)
    if max_width == 0 or bti.size == 0:
        return empty, empty, empty, empty

    table = numpy.full((len(per_type), max_width), -1, dtype=numpy.int64)
    for i, row in enumerate(per_type):
        if row:
            table[i, : len(row)] = row

    real_poses, real_blocks = numpy.nonzero(bti >= 0)
    if real_poses.size == 0:
        return empty, empty, empty, empty

    local_grid = table[bti[real_poses, real_blocks]]
    row_idx, slot_idx = numpy.nonzero(local_grid >= 0)
    pose_inds = real_poses[row_idx]
    block_inds = real_blocks[row_idx]
    local_atoms = local_grid[row_idx, slot_idx]
    flat_atoms = offsets[pose_inds, block_inds] + local_atoms
    return pose_inds, block_inds, local_atoms, flat_atoms


def coordinate_constraint_targets(pose_stack, atom_names):
    """Gather target coordinates on the pose device in constraint row order."""
    pbt = pose_stack.packed_block_types
    poses, blocks, local, flat = mainchain_atom_indices(
        getattr(pbt, "active_block_types", None) or pbt.atom_names,
        pose_stack.block_type_ind,
        pose_stack.block_coord_offset,
        atom_names=atom_names,
    )
    coords = pose_stack.coords
    be = backend_for_array(coords)
    atoms = numpy.stack((poses, blocks, local), axis=-1).astype(numpy.int32)
    atoms = be.from_numpy(atoms[:, None], device=coords.device)
    indices = be.from_numpy(flat, device=coords.device, dtype=be.idx_dtype)
    target = coords[atoms[:, 0, 0], indices]
    return atoms, be.cast(target, be.dtype("float32"))


def closest_interchain_ca_pairs(
    active_block_types,
    block_type_ind,
    block_coord_offset,
    coords,
    chain_mask_a,
    chain_mask_b,
    chain_a,
    chain_b,
    *,
    std_dev: float = 0.5,
):
    """Find the closest inter-chain CA pair per pose as constraint atoms and params."""
    bti = to_numpy(block_type_ind, dtype=numpy.int64)
    offsets = to_numpy(block_coord_offset, dtype=numpy.int64)
    coords_np = to_numpy(coords, dtype=numpy.float64)
    mask_a = to_numpy(chain_mask_a, dtype=bool)
    mask_b = to_numpy(chain_mask_b, dtype=bool)
    ca_for_bt = numpy.asarray(
        [bt.atom_to_idx.get("CA", -1) for bt in active_block_types], dtype=numpy.int64
    )
    n_poses = bti.shape[0]
    cnstr_atoms = numpy.zeros((n_poses, 2, 3), dtype=numpy.int32)
    cnstr_params = numpy.zeros((n_poses, 2), dtype=numpy.float32)

    for pose_ind in range(n_poses):
        pose_bti = bti[pose_ind]
        has_ca = (pose_bti >= 0) & (ca_for_bt[numpy.maximum(pose_bti, 0)] >= 0)
        blocks_a = numpy.flatnonzero(mask_a[pose_ind] & has_ca)
        blocks_b = numpy.flatnonzero(mask_b[pose_ind] & has_ca)
        if not blocks_a.size or not blocks_b.size:
            raise ValueError(
                f"pose {pose_ind}: chain {chain_a!r} or {chain_b!r} has no "
                "residue with a CA atom"
            )
        ca_a = ca_for_bt[pose_bti[blocks_a]]
        ca_b = ca_for_bt[pose_bti[blocks_b]]
        xyz_a = coords_np[pose_ind, offsets[pose_ind, blocks_a] + ca_a]
        xyz_b = coords_np[pose_ind, offsets[pose_ind, blocks_b] + ca_b]
        diff = xyz_a[:, None, :] - xyz_b[None, :, :]
        dist = numpy.linalg.norm(diff, axis=-1)
        ia, ib = numpy.unravel_index(int(numpy.argmin(dist)), dist.shape)
        cnstr_atoms[pose_ind, 0] = (pose_ind, int(blocks_a[ia]), int(ca_a[ia]))
        cnstr_atoms[pose_ind, 1] = (pose_ind, int(blocks_b[ib]), int(ca_b[ib]))
        cnstr_params[pose_ind, 0] = float(dist[ia, ib])
        cnstr_params[pose_ind, 1] = std_dev

    return cnstr_atoms, cnstr_params
