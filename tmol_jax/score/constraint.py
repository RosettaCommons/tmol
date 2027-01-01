"""Coordinate restraints, geometric constraint callbacks, and mainchain builders."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional, Sequence

import jax
import jax.numpy as jnp

from tmol_core.scoring.channels import bind_score_term
from tmol_core.pose.constraints import prepare_geometric_constraint_groups
from tmol_core.scoring import constraints as common
from tmol_jax.pose.constraint_set import ConstraintSet
from tmol_jax.score._execution import zero_scores
from tmol_jax.score._native import coordinate_energy
from tmol_jax.score.energy_term import EnergyTerm
from tmol_jax.score.score_types import ScoreType


def _norm(value):
    sq = jnp.sum(value * value, axis=-1)
    nz = sq > 0
    return jnp.where(nz, jnp.sqrt(jnp.where(nz, sq, 1)), 0)


def _weighted_torsion(atoms):
    return coordinate_energy("tmol_constraint_torsion", atoms[:, :4], (), channels=2)


def torsion(atoms):
    return _weighted_torsion(atoms)[0]


@bind_score_term
class ConstraintEnergyTerm(EnergyTerm, common.ConstraintFunctions):
    """Score geometric constraint callbacks per pose."""

    _constraint_set_type = ConstraintSet
    _constraint_ops = common.ConstraintOps(
        norm=_norm,
        where=jnp.where,
        trunc=jnp.trunc,
        sign=jnp.sign,
        torsion=_weighted_torsion,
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
        groups, atoms, poses = prepare_geometric_constraint_groups(pose_stack, cs)
        return tuple(
            (
                fn,
                jnp.asarray(atoms[rows], device=pose_stack.device),
                cs.constraint_params[rows],
                jnp.asarray(poses[rows], device=pose_stack.device),
            )
            for fn, rows in groups
        )

    @classmethod
    def evaluate(
        cls, term_state: tuple, coords: jax.Array
    ) -> dict[ScoreType, jax.Array]:
        values, flat = zero_scores(coords, (coords.shape[0],)), coords.reshape(-1, 3)
        for fn, atom_indices, params, pose_indices in term_state:
            penalties = common.constraint_scores(
                fn, flat[atom_indices], params.astype(coords.dtype)
            )
            values += jax.ops.segment_sum(
                penalties, pose_indices, num_segments=coords.shape[0]
            )
        return {ScoreType.constraint: values}


# Retain the module-level JAX API as aliases of the common term methods.
constrain_all_ca = ConstraintEnergyTerm.constrain_all_ca
constrain_closest_interchain_ca_pair = (
    ConstraintEnergyTerm.constrain_closest_interchain_ca_pair
)
harmonic = ConstraintEnergyTerm.harmonic
harmonic_angle = ConstraintEnergyTerm.harmonic_angle
harmonic_coordinate = ConstraintEnergyTerm.harmonic_coordinate
bounded = ConstraintEnergyTerm.bounded
circularharmonic = ConstraintEnergyTerm.circularharmonic
coordinate_flatbottom = ConstraintEnergyTerm.coordinate_flatbottom


_EMPTY_MAINCHAIN_PROPS = SimpleNamespace(polymer=SimpleNamespace(mainchain_atoms=()))


def _mainchain_coordinate_targets(ps: Any) -> tuple[jax.Array, jax.Array]:
    """Gather declared polymer mainchain atom indices and targets safely."""
    safe = []
    changed = False
    for bt in ps.packed_block_types.active_block_types:
        if bt.properties.polymer.mainchain_atoms is None:
            safe.append(
                SimpleNamespace(
                    properties=_EMPTY_MAINCHAIN_PROPS,
                    atom_to_idx=bt.atom_to_idx,
                )
            )
            changed = True
        else:
            safe.append(bt)
    if not changed:
        return common.coordinate_constraint_targets(ps, None)
    proxy = SimpleNamespace(
        packed_block_types=SimpleNamespace(active_block_types=safe),
        block_type_ind=ps.block_type_ind,
        block_coord_offset=ps.block_coord_offset,
        coords=ps.coords,
    )
    return common.coordinate_constraint_targets(proxy, None)


def create_mainchain_coordinate_constraints(
    ps: Any,
    k: float = 1.0,
    tol: float = 0.0,
    atom_names: Optional[Sequence[str]] = ("N", "CA", "C"),
) -> ConstraintSet:
    if atom_names is None:
        atoms, target = _mainchain_coordinate_targets(ps)
    else:
        atoms, target = common.coordinate_constraint_targets(ps, atom_names)
    cs = ConstraintSet.create_empty(ps.n_poses, device=ps.coords.device)
    if not len(atoms):
        return cs
    options = jnp.broadcast_to(
        jnp.asarray([k, tol], dtype=target.dtype, device=target.device), (len(atoms), 2)
    )
    params = jnp.concatenate((target, options), axis=1)
    return cs.add_constraints(coordinate_flatbottom, atoms, params)


_NATIVE_CONSTRAINT_NAMES = (
    "harmonic",
    "harmonic_angle",
    "harmonic_coordinate",
    "bounded",
    "circularharmonic",
    "coordinate_flatbottom",
)

__all__ = [
    "ConstraintSet",
    "ConstraintEnergyTerm",
    "constrain_all_ca",
    "constrain_closest_interchain_ca_pair",
    "create_mainchain_coordinate_constraints",
    *_NATIVE_CONSTRAINT_NAMES,
    "torsion",
]
