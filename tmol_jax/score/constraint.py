"""Coordinate restraints, geometric constraint callbacks, and mainchain builders."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.scoring import constraints as common
from tmol_core.scoring.constraints import mainchain_atom_indices
from tmol_jax.pose.constraint_set import ConstraintSet
from tmol_jax.score._native import coordinate_energy, register
from tmol_jax.score.energy_term import EnergyTerm
from tmol_jax.score.score_types import ScoreType


def _norm(value):
    sq = jnp.sum(value * value, axis=-1)
    nz = sq > 0
    return jnp.where(nz, jnp.sqrt(jnp.where(nz, sq, 1)), 0)


def torsion(atoms):
    register("tmol_constraint_torsion")
    return coordinate_energy("tmol_constraint_torsion", atoms[:, :4], ())


class ConstraintEnergyTerm(EnergyTerm, common.ConstraintFunctions):
    """Score geometric constraint callbacks per pose."""

    _term_key = "constraint"
    _is_stock = True
    _constraint_ops = common.ConstraintOps(
        norm=_norm,
        where=jnp.where,
        trunc=jnp.trunc,
        sign=jnp.sign,
        torsion=torsion,
        cross=jnp.cross,
        atan2=jnp.arctan2,
    )
    get_torsion_angle_test = staticmethod(torsion)

    def setup_for_pose_stack(
        self,
        pose_stack: Any,
        pbt: Any = None,
        constraint_set: Optional[ConstraintSet] = None,
    ) -> tuple:
        del pbt
        cs = (
            constraint_set
            if constraint_set is not None
            else getattr(pose_stack, "constraint_set", None)
        )
        if cs is None:
            return ()
        if not isinstance(cs, ConstraintSet):
            raise TypeError("coordinate constraints require a JAX ConstraintSet")
        return _prepare_geometric_constraints(pose_stack, cs)

    @classmethod
    def evaluate(
        cls, term_state: tuple, coords: jax.Array
    ) -> dict[ScoreType, jax.Array]:
        values, flat = jnp.zeros(coords.shape[0], coords.dtype), coords.reshape(-1, 3)
        for fn, atom_indices, params, pose_indices in term_state:
            penalties = common.constraint_scores(
                fn, flat[atom_indices], params.astype(coords.dtype)
            )
            values += jax.ops.segment_sum(
                penalties, pose_indices, num_segments=coords.shape[0]
            )
        return {ScoreType.constraint: values}


# Retain the module-level JAX API as aliases of the common term methods.
harmonic = ConstraintEnergyTerm.harmonic
harmonic_angle = ConstraintEnergyTerm.harmonic_angle
harmonic_coordinate = ConstraintEnergyTerm.harmonic_coordinate
bounded = ConstraintEnergyTerm.bounded
circularharmonic = ConstraintEnergyTerm.circularharmonic
coordinate_flatbottom = ConstraintEnergyTerm.coordinate_flatbottom


def _prepare_geometric_constraints(pose, constraints):
    from tmol_core.pose.constraints import prepare_geometric_constraint_groups

    params = constraints.constraint_params
    if params.ndim != 2:
        raise ValueError("constraint parameters must have one row per constraint")
    if not jnp.issubdtype(params.dtype, jnp.floating):
        raise TypeError("constraint parameters must be floating point")
    groups = prepare_geometric_constraint_groups(
        n_poses=pose.coords.shape[0],
        max_n_blocks=pose.max_n_blocks,
        max_n_atoms=pose.coords.shape[1],
        block_type_ind=pose.block_type_ind,
        block_coord_offset=pose.block_coord_offset,
        n_atoms_per_type=pose.packed_block_types.n_atoms,
        constraint_n_poses=constraints.n_poses,
        constraint_atoms=constraints.constraint_atoms,
        constraint_function_inds=constraints.constraint_function_inds,
        constraint_functions=constraints.constraint_functions,
        n_param_rows=params.shape[0],
        n_param_cols=params.shape[1],
    )
    return tuple(
        (fn, jnp.asarray(fa), params[rows], jnp.asarray(ps))
        for fn, rows, fa, ps in groups
    )


def create_mainchain_coordinate_constraints(
    ps: Any,
    k: float = 1.0,
    tol: float = 0.0,
    atom_names: Sequence[str] = ("N", "CA", "C"),
) -> ConstraintSet:
    pbt = ps.packed_block_types
    pose_inds, block_inds, local_atoms, flat_atoms = mainchain_atom_indices(
        getattr(pbt, "active_block_types", None) or pbt.atom_names,
        np.asarray(ps.block_type_ind),
        np.asarray(ps.block_coord_offset),
        atom_names=atom_names,
    )
    cs = ConstraintSet.create_empty(ps.n_poses, device=ps.coords.device)
    if not len(pose_inds):
        return cs
    atoms = np.stack((pose_inds, block_inds, local_atoms), axis=-1)[:, None, :]
    target = np.asarray(ps.coords)[pose_inds, flat_atoms].astype(np.float32, copy=False)
    params = np.column_stack(
        (
            target,
            np.full(len(pose_inds), float(k), np.float32),
            np.full(len(pose_inds), float(tol), np.float32),
        )
    )
    return cs.add_constraints(
        coordinate_flatbottom,
        jnp.asarray(atoms, jnp.int32),
        jnp.asarray(params, jnp.float32),
    )


__all__ = [
    "ConstraintSet",
    "ConstraintEnergyTerm",
    "create_mainchain_coordinate_constraints",
    "harmonic",
    "harmonic_angle",
    "harmonic_coordinate",
    "bounded",
    "circularharmonic",
    "coordinate_flatbottom",
    "torsion",
]
