"""Consolidated JAX sparse conformer candidate dispatch, term preparation, and RotamerScorer."""

from __future__ import annotations

from functools import cached_property, lru_cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.pack.correlation import correlation_indices
from tmol_core.pack.streaming import packing_windows
from tmol_core.scoring.channels import (
    FUSED_PAIR_CHANNEL_NAMES,
    ONE_BODY_CHANNEL_NAMES,
)
from tmol_jax.score.score_types import ScoreType
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._dlpack import (
    dlpack_all_finite,
    dlpack_call_ffi,
    dlpack_combine_channels,
    dlpack_rotamer_candidates,
)
from tmol_jax._ffi import (
    encode_i64,
    i32_shape,
    jitted_stage,
    read_i64,
    stage,
    wide_shape,
)
from tmol_jax.pose.constraint_set import ConstraintSet
from tmol_jax.score._execution import restore_pytree_operands, split_pytree_operands
from tmol_jax.score._native import hbond_neighbor_reach, workspace_sizes
from tmol_jax.score.constraint import _prepare_geometric_constraints
from tmol_jax.score.terms import (
    BackboneTorsionEnergyTerm,
    CartBondedEnergyTerm,
    DisulfideEnergyTerm,
    DunbrackEnergyTerm,
    GenBondedEnergyTerm,
    MetalCoordinationEnergyTerm,
    RefEnergyTerm,
    na_packed_state,
    prepare_hbond,
    prepare_independent_nonbonded,
    prepare_lk_ball,
    prepare_nonbonded,
)

_PRECISE_GRADIENT_TARGETS = frozenset(
    (
        "tmol_rotamer_backbone_precise",
        "tmol_rotamer_elec_precise",
        "tmol_rotamer_nonbonded_weighted_precise",
    )
)
_PAIR_TYPES = tuple(ScoreType[name] for name in FUSED_PAIR_CHANNEL_NAMES)
_ONE_BODY_TYPES = frozenset(ScoreType[name] for name in ONE_BODY_CHANNEL_NAMES)


# ---------------------------------------------------------------------------
# Candidate dispatch, VJP wrapper, and validation
# ---------------------------------------------------------------------------


def validate_rotamer_context(pose, rotamers):
    if rotamers.context is None:
        raise ValueError("sparse scoring requires conformers with pose provenance")
    rotamers.context.validate(pose)
    if rotamers.device != pose.device:
        raise ValueError("conformers and pose must be on the same device")
    sources = (
        rotamers.n_rots_for_block,
        rotamers.group_for_block,
        rotamers.correlated_groups,
    )
    prior = getattr(rotamers, "_validated_correspondence", None)
    if prior is None or any(old is not new for old, new in zip(prior, sources)):
        expected = correlation_indices(
            sources[0].shape, sources[2], np.asarray(sources[0])
        )
        if not np.array_equal(expected, sources[1]):
            raise ValueError(
                "conformer group indices disagree with declared correspondence"
            )
        object.__setattr__(rotamers, "_validated_correspondence", sources)


def precompute_rotamer_spheres(rotamers, packed_block_types, coords=None):
    if (
        rotamers.context is None
        or rotamers.context.packed_block_types is not packed_block_types
    ):
        raise ValueError("conformers belong to a different packed atom layout")
    coords = rotamers.coords if coords is None else coords
    if isinstance(coords, jax.core.Tracer):
        raise TypeError("dynamic candidate pairs must be prepared outside jit/vmap")
    return dlpack_rotamer_candidates(
        0,
        (
            coords,
            rotamers.coord_offset_for_rot,
            rotamers.block_type_ind_for_rot,
            packed_block_types.n_atoms,
            rotamers.n_rots_for_block,
            rotamers.rot_offset_for_block,
        ),
        n_outputs=2,
    )


def nonbonded_candidate_groups(
    rotamers,
    packed_block_types,
    *,
    reaches,
    coords=None,
    begin=0,
    count=None,
    spheres_cache=None,
):
    spheres, sites = (
        precompute_rotamer_spheres(rotamers, packed_block_types, coords=coords)
        if spheres_cache is None
        else spheres_cache
    )
    if isinstance(spheres, jax.core.Tracer):
        raise TypeError("dynamic candidate pairs must be prepared outside jit/vmap")
    poses, blocks = rotamers.first_rot_block_type.shape
    candidates = poses * blocks * (blocks + 1) // 2
    count = candidates - begin if count is None else count
    if not 0 <= begin <= candidates or not 0 <= count <= candidates - begin:
        raise ValueError("invalid conformer candidate window")
    reaches = tuple(float(r) for r in reaches)
    if not reaches:
        return ()
    return dlpack_rotamer_candidates(
        1,
        (
            sites,
            rotamers.first_rot_block_type,
            rotamers.n_rots_for_block,
            rotamers.rot_offset_for_block,
            spheres,
            rotamers.group_for_block,
        ),
        n_outputs=len(reaches),
        iattrs=(int(begin), int(count), len(reaches)),
        fattrs=reaches,
    )


@partial(
    jit_without_autotuning,
    static_argnames=("target", "channels", "reach", "backward", "workspace"),
)
def _evaluate(
    coords,
    parameters,
    indices,
    weights=None,
    *,
    target,
    channels,
    reach,
    backward=False,
    workspace=None,
):
    if target in _PRECISE_GRADIENT_TARGETS:
        if coords.dtype == jnp.float32:
            workspace = workspace_sizes(target, (coords.shape[0],), 32)
        else:
            target = target.removesuffix("_precise")
    operands = (coords, *parameters, indices, *((weights,) if backward else ()))
    output = jax.ShapeDtypeStruct(
        coords.shape if backward else (channels, indices.shape[1]), coords.dtype
    )
    outputs = (
        output
        if workspace is None
        else (output, jax.ShapeDtypeStruct((workspace[backward],), jnp.uint8))
    )
    result = stage(operands, target, outputs, backward, reach=np.float64(reach))
    return result if workspace is None else result[0]


def coordinate_vjp(coords, parameters, evaluate):
    parameters = tuple(
        jax.lax.stop_gradient(
            p.astype(coords.dtype) if jnp.issubdtype(p.dtype, jnp.floating) else p
        )
        for p in parameters
    )

    @jax.custom_vjp
    def value(x, *args):
        return evaluate(x, args)

    def forward(x, *args):
        return value(x, *args), (x, args)

    def backward(residual, cotangent):
        return (
            evaluate(residual[0], residual[1], cotangent, backward=True),
            *(None for _ in residual[1]),
        )

    value.defvjp(forward, backward)
    return value(coords, *parameters)


def sparse_nonbonded_values(coords, state, indices, *, workspace=None):
    target, channels, parameters, reach = state
    return coordinate_vjp(
        coords,
        (*parameters, indices),
        lambda x, args, w=None, *, backward=False: _evaluate(
            x,
            args[:-1],
            args[-1],
            w,
            target=target,
            channels=channels,
            reach=reach,
            backward=backward,
            workspace=workspace,
        ),
    )


def sparse_workspace_nonbonded_values(coords, state, indices, *, block_type_slot):
    poses, blocks = state[2][block_type_slot].shape
    ws = workspace_sizes(
        state[0], (poses, blocks, coords.shape[0]), coords.dtype.itemsize * 8
    )
    return sparse_nonbonded_values(coords, state, indices, workspace=ws)


sparse_hbond_values = partial(sparse_workspace_nonbonded_values, block_type_slot=2)
sparse_lk_ball_values = partial(sparse_workspace_nonbonded_values, block_type_slot=3)


def _rotamer_common_topology(rotamers):
    return (
        rotamers.coord_offset_for_rot,
        rotamers.block_ind_for_rot,
        rotamers.pose_for_rot,
        rotamers.block_type_ind_for_rot,
        rotamers.first_rot_block_type,
        rotamers.rot_offset_for_block,
    )


def _rot_pose_head(rotamers):
    return (
        rotamers.coord_offset_for_rot,
        rotamers.rot_offset_for_block,
        rotamers.first_rot_block_type,
    )


# ---------------------------------------------------------------------------
# Per-term rotamer preparation & evaluation
# ---------------------------------------------------------------------------


def prepare_rotamer_nonbonded(
    pose, rotamers, database, *, electrostatic=False, soft_repulsive=False, weights=None
):
    validate_rotamer_context(pose, rotamers)
    common = _rotamer_common_topology(rotamers)
    with jax.default_device(pose.device):
        if weights is not None:
            state = prepare_nonbonded(pose, database, soft_repulsive=soft_repulsive)
            target = "tmol_rotamer_nonbonded_weighted" + (
                "_precise" if pose.device.platform == "gpu" else ""
            )
            return (
                target,
                1,
                (
                    *common,
                    *state.parameters[5:],
                    jnp.asarray(weights, pose.coords.dtype),
                ),
                state.reach,
            )
        target, channels, parameters, reach, _ = prepare_independent_nonbonded(
            pose, database, electrostatic=electrostatic, soft_repulsive=soft_repulsive
        )
    target = target.replace("tmol_", "tmol_rotamer_", 1)
    if electrostatic and pose.device.platform == "gpu":
        target += "_precise"
    return (target, channels, (*common, *parameters[5:]), reach)


def prepare_rotamer_hbond(pose, rotamers, database):
    validate_rotamer_context(pose, rotamers)
    with jax.default_device(pose.device):
        params = prepare_hbond(pose, database, rotamers=rotamers)
    return "tmol_rotamer_hbond", 1, params, hbond_neighbor_reach()


def prepare_rotamer_lk_ball(pose, rotamers, database):
    validate_rotamer_context(pose, rotamers)
    with jax.default_device(pose.device):
        params, reach, _ = prepare_lk_ball(pose, database)
    return (
        "tmol_rotamer_lk_ball",
        4,
        (
            rotamers.coord_offset_for_rot,
            rotamers.pose_for_rot,
            rotamers.block_ind_for_rot,
            rotamers.first_rot_block_type,
            rotamers.rot_offset_for_block,
            *params[5:],
            rotamers.block_type_ind_for_rot,
            rotamers.group_for_block,
        ),
        reach,
    )


def prepare_rotamer_backbone(pose, rotamers, database, *, term=None):
    validate_rotamer_context(pose, rotamers)
    term = BackboneTorsionEnergyTerm(database) if term is None else term
    with jax.default_device(pose.device):
        params = term.setup_for_pose_stack(pose).parameters
        _, indices = dlpack_rotamer_candidates(
            3,
            (
                rotamers.n_rots_for_block,
                rotamers.first_rot_block_type,
                pose.inter_residue_connections,
                params[8],
                rotamers.rot_offset_for_block,
                rotamers.group_for_block,
            ),
            n_outputs=2,
        )
    params = (
        *_rot_pose_head(rotamers),
        *params[3:],
        rotamers.block_ind_for_rot,
        rotamers.block_type_ind_for_rot,
        rotamers.group_for_block,
    )
    target = "tmol_rotamer_backbone" + (
        "_precise" if pose.device.platform == "gpu" else ""
    )
    return (target, 2, params, 0.0), indices


def connected_candidates(pose, rotamers):
    validate_rotamer_context(pose, rotamers)
    if isinstance(rotamers.coords, jax.core.Tracer):
        raise TypeError("dynamic connected candidates must be prepared outside jit")
    conns = pose.inter_residue_connections
    if rotamers.n_rotamers_total * (conns.shape[2] + 1) >= np.iinfo(np.int32).max:
        raise OverflowError("connected conformer count exceeds native capacity")
    return dlpack_rotamer_candidates(
        2,
        (
            rotamers.block_ind_for_rot,
            rotamers.pose_for_rot,
            rotamers.block_type_ind_for_rot,
            rotamers.n_rots_for_block,
            rotamers.group_for_block,
            conns,
            rotamers.rot_offset_for_block,
        ),
        n_outputs=2,
    )


def prepare_rotamer_bonded(
    pose, rotamers, database, *, cartesian=False, term=None, candidates=None
):
    validate_rotamer_context(pose, rotamers)
    with jax.default_device(pose.device):
        cls = CartBondedEnergyTerm if cartesian else GenBondedEnergyTerm
        term = cls(database) if term is None else term
        params, _ = term.setup_for_pose_stack(
            pose, **({} if cartesian else {"include_empty": True})
        )
        owners, indices = (
            connected_candidates(pose, rotamers) if candidates is None else candidates
        )
    params = (
        rotamers.coord_offset_for_rot,
        rotamers.block_ind_for_rot,
        rotamers.pose_for_rot,
        *params[3:],
        rotamers.block_type_ind_for_rot,
        owners,
    )
    return (
        "tmol_rotamer_cartbonded" if cartesian else "tmol_rotamer_genbonded",
        5 if cartesian else 1,
        params,
        0.0,
    ), indices


def sparse_bonded_scores(coords, state):
    prepared, indices = state
    return sparse_nonbonded_values(coords, prepared, indices), indices


def prepare_rotamer_connection(pose, rotamers, database, *, metal=False):
    validate_rotamer_context(pose, rotamers)
    with jax.default_device(pose.device):
        cls = MetalCoordinationEnergyTerm if metal else DisulfideEnergyTerm
        params = cls(database).setup_for_pose_stack(pose, include_empty=True)
        params = (
            *_rot_pose_head(rotamers),
            *params[3:],
            rotamers.block_ind_for_rot,
            rotamers.pose_for_rot,
            rotamers.block_type_ind_for_rot,
            rotamers.n_rots_for_block,
        )
        count_params = tuple(
            (
                p.astype(rotamers.coords.dtype)
                if jnp.issubdtype(p.dtype, jnp.floating)
                else p
            )
            for p in params
        )
        family = "metal" if metal else "disulfide"
        target = f"tmol_{family}_rotamer_topology"
        counts = jitted_stage(
            (rotamers.coords, *count_params, rotamers.group_for_block),
            target=target,
            operation=0,
            outputs=wide_shape(rotamers.n_rotamers_total),
        )
        host = read_i64(counts).reshape(-1)
        total, largest = int(host.sum()), int(host.max(initial=0))
        offsets = jax.device_put(
            encode_i64(np.cumsum(host, dtype=np.int64) - host), pose.device
        )
        extent = rotamers.n_rotamers_total * largest
        if max(total, largest, extent) > np.iinfo(np.int32).max:
            raise OverflowError(
                "connection candidate dispatch exceeds native int32 capacity"
            )
        indices, identities = jitted_stage(
            (rotamers.coords, *count_params, counts, offsets, rotamers.group_for_block),
            target=target,
            operation=1,
            outputs=(i32_shape(3, total), i32_shape(3 if metal else 2, total)),
            extent=largest,
            width=extent,
        )
    return (f"tmol_rotamer_{family}", 1, (*params, identities), 0.0), indices


def sparse_connection_scores(coords, state):
    prepared, indices = state
    ws = (
        (coords.size * coords.dtype.itemsize, 0)
        if prepared[0] == "tmol_rotamer_disulfide"
        else None
    )
    return sparse_nonbonded_values(coords, prepared, indices, workspace=ws), indices


class RotamerDunbrackState(NamedTuple):
    parameters: tuple
    poses: jax.Array
    precise_gradient: bool


jax.tree_util.register_pytree_node(
    RotamerDunbrackState,
    lambda s: ((s.parameters, s.poses), s.precise_gradient),
    lambda precise, c: RotamerDunbrackState(*c, precise),
)


def prepare_rotamer_dunbrack(pose, rotamers, database, *, term=None):
    validate_rotamer_context(pose, rotamers)
    term = DunbrackEnergyTerm(database) if term is None else term
    with jax.default_device(pose.device):
        params = term.setup_for_pose_stack(
            pose, additional_block_types=(rotamers.block_type_ind_for_rot,)
        ).parameters
    if params:
        params = (
            *_rot_pose_head(rotamers),
            *params[3:],
            rotamers.pose_for_rot,
            rotamers.block_ind_for_rot,
            rotamers.block_type_ind_for_rot,
        )
    return RotamerDunbrackState(
        params, rotamers.pose_for_rot, pose.device.platform == "gpu"
    )


@partial(jit_without_autotuning, static_argnames=("workspace", "backward", "target"))
def _eval_dunbrack(
    coords, parameters, weights=None, *, workspace, target, backward=False
):
    rots = parameters[0].shape[0]
    shapes = (
        jax.ShapeDtypeStruct(
            (3, *coords.shape) if backward else (3, rots), coords.dtype
        ),
        jax.ShapeDtypeStruct((workspace[backward],), jnp.uint8),
        jax.ShapeDtypeStruct((3, 0 if backward else rots), jnp.int32),
    )
    vals, _, _ = stage(
        (coords, *parameters, *((weights,) if backward else ())),
        target,
        shapes,
        backward,
    )
    return vals.sum(axis=0) if backward else vals


def _diagonal_indices(poses):
    rot = jnp.arange(poses.shape[0], dtype=jnp.int32)
    return jnp.stack((poses, rot, rot))


def sparse_dunbrack_scores(coords, state):
    params, poses, precise = state
    indices = _diagonal_indices(poses)
    if not params:
        return jnp.zeros_like(coords, shape=(3, poses.shape[0])), indices
    target, ws_target = "tmol_rotamer_dunbrack", "tmol_dunbrack"
    dims = (params[0].size, params[24].shape[1])
    if precise and coords.dtype == jnp.float32:
        target += "_precise"
        ws_target += "_precise"
        dims += (0, coords.shape[0])
    ws = workspace_sizes(ws_target, dims, coords.dtype.itemsize * 8)
    return (
        coordinate_vjp(
            coords, params, partial(_eval_dunbrack, workspace=ws, target=target)
        ),
        indices,
    )


@jit_without_autotuning
def _na_topology(arguments):
    r, shape = arguments[0].shape[0], jax.ShapeDtypeStruct
    return stage(
        arguments,
        "tmol_na_rotamer_topology",
        (
            shape((r, 8), np.uint8),
            shape((r, 8), np.uint8),
            shape((r,), np.bool_),
            shape((r, 10, 4, 8), np.uint8),
            shape((r, 10, 4), np.bool_),
            shape((r, 10), np.bool_),
            shape((r, 5, 8), np.uint8),
            shape((r, 5), np.bool_),
        ),
        0,
    )


def prepare_rotamer_na_torsion(pose, rotamers, database):
    validate_rotamer_context(pose, rotamers)
    with jax.default_device(pose.device):
        meta, tables = na_packed_state(pose.packed_block_types, database, pose.device)
        base, prev, is_na, tors, _, tor_ok, rings, ring_ok = _na_topology(
            (
                rotamers.block_type_ind_for_rot,
                rotamers.pose_for_rot,
                rotamers.block_ind_for_rot,
                *_rot_pose_head(rotamers),
                pose.inter_residue_connections,
                *meta,
            )
        )
    return (
        (base, is_na, tors, tor_ok, rings, ring_ok, prev, *tables.parameters),
        tuple(tables.attributes.items()),
        rotamers.pose_for_rot,
    )


@partial(jit_without_autotuning, static_argnames=("attributes", "backward"))
def _eval_na(coords, parameters, weights=None, *, attributes, backward=False):
    out = jax.ShapeDtypeStruct(
        coords.shape if backward else (2, parameters[0].shape[0]), coords.dtype
    )
    return stage(
        (coords, *parameters, *((weights,) if backward else ())),
        "tmol_rotamer_na_torsion",
        out,
        backward,
        **dict(attributes),
    )


def sparse_na_torsion_scores(coords, state):
    params, attrs, poses = state
    return (
        coordinate_vjp(coords, params, partial(_eval_na, attributes=attrs)),
        _diagonal_indices(poses),
    )


def prepare_rotamer_constraints(pose, rotamers, database=None):
    del database
    validate_rotamer_context(pose, rotamers)
    with jax.default_device(pose.device):
        cs = pose.constraint_set or ConstraintSet.create_empty(
            pose.n_poses, device=pose.device
        )
        if not isinstance(cs, ConstraintSet):
            raise TypeError("sparse constraints require a JAX ConstraintSet")
        _prepare_geometric_constraints(pose, cs)
        if np.any(np.asarray(cs.constraint_num_unique_blocks) > 2):
            raise NotImplementedError(
                "sparse constraints spanning more than two blocks are not supported"
            )
        _, sources, atoms, indices = dlpack_rotamer_candidates(
            4,
            (
                cs.constraint_atoms,
                cs.constraint_num_unique_blocks,
                cs.constraint_unique_blocks,
                rotamers.coord_offset_for_rot,
                rotamers.n_rots_for_block,
                rotamers.rot_offset_for_block,
                rotamers.group_for_block,
            ),
            n_outputs=4,
        )
        fns = np.asarray(cs.constraint_function_inds)[np.asarray(sources)]
        groups = tuple(
            (fn, jnp.asarray(np.flatnonzero(fns == i), jnp.int32))
            for i, fn in enumerate(cs.constraint_functions)
            if np.any(fns == i)
        )
    return (groups, sources, atoms, cs.constraint_params), indices.T


def sparse_constraint_scores(coords, state, parameters=None):
    (groups, sources, atoms, stored), indices = state
    params = stored if parameters is None else parameters
    if params.shape != stored.shape:
        raise ValueError("constraint parameters must retain the prepared shape")
    values = jnp.zeros(sources.shape, coords.dtype)
    for fn, rows in groups:
        penalties = fn(coords[atoms[rows]], params[sources[rows]].astype(coords.dtype))
        if penalties.shape != rows.shape:
            raise ValueError(
                "constraint callback must return one energy per constraint"
            )
        values = values.at[rows].set(penalties)
    return values[None, :], indices


# ---------------------------------------------------------------------------
# RotamerScorer (zero-compile DLPack eager path + transformable JAX path)
# ---------------------------------------------------------------------------

_EXECUTION = {
    ScoreType.fa_ljatr: (prepare_rotamer_nonbonded, sparse_nonbonded_values, True),
    ScoreType.fa_elec: (
        partial(prepare_rotamer_nonbonded, electrostatic=True),
        sparse_nonbonded_values,
        True,
    ),
    ScoreType.hbond: (prepare_rotamer_hbond, sparse_hbond_values, True),
    ScoreType.lk_ball_iso: (prepare_rotamer_lk_ball, sparse_lk_ball_values, True),
    ScoreType.cart_lengths: (
        partial(prepare_rotamer_bonded, cartesian=True),
        sparse_bonded_scores,
        False,
    ),
    ScoreType.gen_torsions: (prepare_rotamer_bonded, sparse_bonded_scores, False),
    ScoreType.rama: (prepare_rotamer_backbone, sparse_bonded_scores, False),
    ScoreType.disulfide: (prepare_rotamer_connection, sparse_connection_scores, False),
    ScoreType.metal_coordination: (
        partial(prepare_rotamer_connection, metal=True),
        sparse_connection_scores,
        False,
    ),
    ScoreType.dunbrack_rot: (prepare_rotamer_dunbrack, sparse_dunbrack_scores, False),
    ScoreType.na_torsion: (prepare_rotamer_na_torsion, sparse_na_torsion_scores, False),
    ScoreType.constraint: (
        prepare_rotamer_constraints,
        sparse_constraint_scores,
        False,
    ),
}


def _reference(coords, state):
    return state[0][None, :].astype(coords.dtype), state[1]


def _prepare_ref_state(per_type, block_type_ind_for_rot, pose_for_rot):
    bti, poses = np.asarray(block_type_ind_for_rot), np.asarray(pose_for_rot)
    ids = np.arange(bti.shape[0], dtype=np.int32)
    return jax.device_put(
        (np.asarray(per_type)[bti], np.stack((poses, ids, ids))),
        block_type_ind_for_rot.device,
    )


def _cast_eager_params(params, dtype):
    return tuple(
        (
            p.astype(dtype)
            if (jnp.issubdtype(p.dtype, jnp.floating) and p.dtype != dtype)
            else p
        )
        for p in params
    )


def _eval_sparse_ffi_eager(
    coords, target, channels, params, reach, indices, *, ws_bytes=None
):
    if target in _PRECISE_GRADIENT_TARGETS:
        if coords.dtype == jnp.float32:
            ws_bytes = workspace_sizes(target, (coords.shape[0],), 32)[0]
        else:
            target = target.removesuffix("_precise")
    operands = (coords, *_cast_eager_params(params, coords.dtype), indices)
    out0 = jax.ShapeDtypeStruct((channels, indices.shape[1]), coords.dtype)
    attrs = {
        "operation": np.int64(0),
        "extent": np.int64(0),
        "width": np.int64(0),
        "reach": np.float64(reach),
    }
    if ws_bytes is None:
        return dlpack_call_ffi(target, operands, out0, attrs=attrs)
    return dlpack_call_ffi(
        target,
        operands,
        (out0, jax.ShapeDtypeStruct((int(ws_bytes),), np.uint8)),
        attrs=attrs,
        keep_outputs=(True, False),
    )[0]


def _cached_diag(poses, diag_cache):
    if diag_cache is not None and "idx" in diag_cache:
        return diag_cache["idx"]
    p_h = np.asarray(poses)
    ids = np.arange(p_h.shape[0], dtype=np.int32)
    indices = jax.device_put(np.stack((p_h, ids, ids)), poses.device)
    if diag_cache is not None:
        diag_cache["idx"] = indices
    return indices


def _eval_entry_raw_eager(coords, evaluate, state, cand_indices=None, diag_cache=None):
    if evaluate is _reference:
        vals, ids = state
        return (
            vals if vals.dtype == coords.dtype else vals.astype(coords.dtype)
        ).reshape(1, -1), ids
    if evaluate is sparse_nonbonded_values:
        target, channels, params, reach = state
        return (
            _eval_sparse_ffi_eager(
                coords, target, channels, params, reach, cand_indices
            ),
            cand_indices,
        )
    if evaluate is sparse_hbond_values or evaluate is sparse_lk_ball_values:
        target, channels, params, reach = state
        poses, blocks = params[2 if evaluate is sparse_hbond_values else 3].shape
        ws = workspace_sizes(
            target, (poses, blocks, coords.shape[0]), coords.dtype.itemsize * 8
        )[0]
        return (
            _eval_sparse_ffi_eager(
                coords, target, channels, params, reach, cand_indices, ws_bytes=ws
            ),
            cand_indices,
        )
    if evaluate is sparse_bonded_scores or evaluate is sparse_connection_scores:
        (target, channels, params, reach), indices = state
        ws = (
            coords.size * coords.dtype.itemsize
            if evaluate is sparse_connection_scores
            and target == "tmol_rotamer_disulfide"
            else None
        )
        return (
            _eval_sparse_ffi_eager(
                coords, target, channels, params, reach, indices, ws_bytes=ws
            ),
            indices,
        )
    if evaluate is sparse_dunbrack_scores:
        params, poses, precise = state
        indices = _cached_diag(poses, diag_cache)
        if not params:
            return jnp.zeros((3, poses.shape[0]), coords.dtype), indices
        target, ws_target = "tmol_rotamer_dunbrack", "tmol_dunbrack"
        dims = (params[0].size, params[24].shape[1])
        if precise and coords.dtype == jnp.float32:
            target += "_precise"
            ws_target += "_precise"
            dims += (0, coords.shape[0])
        ws = workspace_sizes(ws_target, dims, coords.dtype.itemsize * 8)[0]
        rots = params[0].shape[0]
        vals = dlpack_call_ffi(
            target,
            (coords, *_cast_eager_params(params, coords.dtype)),
            (
                jax.ShapeDtypeStruct((3, rots), coords.dtype),
                jax.ShapeDtypeStruct((int(ws),), np.uint8),
                jax.ShapeDtypeStruct((3, rots), np.int32),
            ),
            attrs={
                "operation": np.int64(0),
                "extent": np.int64(0),
                "width": np.int64(0),
            },
            keep_outputs=(True, False, False),
        )[0]
        return vals, indices
    if evaluate is sparse_na_torsion_scores:
        params, attrs_items, poses = state
        indices = _cached_diag(poses, diag_cache)
        vals = dlpack_call_ffi(
            "tmol_rotamer_na_torsion",
            (coords, *_cast_eager_params(params, coords.dtype)),
            jax.ShapeDtypeStruct((2, params[0].shape[0]), coords.dtype),
            attrs={
                "operation": np.int64(0),
                "extent": np.int64(0),
                "width": np.int64(0),
                **dict(attrs_items),
            },
        )
        return vals, indices
    return evaluate(coords, state)


@partial(jit_without_autotuning, static_argnames=("evaluate",))
def _packing_entry_indices(evaluate, coords, arrays):
    return evaluate(coords, arrays, (None,))[1]


class RotamerScorer:
    """Eager candidate selection with a separately transformable evaluator."""

    def __init__(self, score_function, pose, rotamers, sum_terms, apply_weights):
        validate_rotamer_context(pose, rotamers)
        self.rotamers, self.packed_block_types = rotamers, pose.packed_block_types
        self.score_types = tuple(score_function.all_score_types())
        self.sum_terms, self.apply_weights = sum_terms, apply_weights
        self.shape = rotamers.coords.shape
        entries, entry_w_host, bonded_candidates, fused_added = [], [], None, False
        fuse = (
            sum_terms
            and apply_weights
            and bool(score_function.get_weight(ScoreType.fa_elec))
            and any(score_function.get_weight(st) for st in _PAIR_TYPES[:3])
        )
        with jax.default_device(pose.device):
            for term in score_function.terms:
                provided = tuple(term.score_types_provided())
                weights = tuple(score_function.get_weight(st) for st in provided)
                if not any(weights):
                    continue
                first = provided[0]
                if fuse and first in (ScoreType.fa_ljatr, ScoreType.fa_elec):
                    if fused_added:
                        continue
                    fused_added = True
                    state = prepare_rotamer_nonbonded(
                        pose,
                        rotamers,
                        score_function.param_db,
                        weights=tuple(
                            score_function.get_weight(st) for st in _PAIR_TYPES
                        ),
                        soft_repulsive=score_function._options.get("soft_rep", False),
                    )
                    entries.append(
                        (
                            (ScoreType.fa_ljatr,),
                            (0,),
                            jax.device_put(
                                np.asarray([1.0], dtype=score_function.weight_dtype),
                                device=pose.device,
                            ),
                            sparse_nonbonded_values,
                            state,
                            True,
                        )
                    )
                    entry_w_host.append((1.0,))
                    continue
                selected = tuple(
                    i for i, st in enumerate(provided) if st in self.score_types
                )
                if provided == (ScoreType.ref,):
                    ref = RefEnergyTerm(score_function.param_db)
                    ref.set_options(score_function._options)
                    state = _prepare_ref_state(
                        ref.block_type_values(pose.packed_block_types),
                        rotamers.block_type_ind_for_rot,
                        rotamers.pose_for_rot,
                    )
                    evaluate, spatial = _reference, False
                else:
                    prepare, evaluate, spatial = _EXECUTION[first]
                    opts = {}
                    if first == ScoreType.fa_ljatr:
                        opts["soft_repulsive"] = score_function._options.get(
                            "soft_rep", False
                        )
                    if first in (
                        ScoreType.dunbrack_rot,
                        ScoreType.cart_lengths,
                        ScoreType.gen_torsions,
                        ScoreType.rama,
                    ):
                        opts["term"] = term
                    if first in (ScoreType.cart_lengths, ScoreType.gen_torsions):
                        if bonded_candidates is None:
                            bonded_candidates = connected_candidates(pose, rotamers)
                        opts["candidates"] = bonded_candidates
                    state = prepare(pose, rotamers, score_function.param_db, **opts)
                w_tuple = tuple(float(weights[i]) for i in selected)
                sel_w = jax.device_put(
                    np.asarray(w_tuple, dtype=score_function.weight_dtype),
                    device=pose.device,
                )
                entries.append((provided, selected, sel_w, evaluate, state, spatial))
                entry_w_host.append(w_tuple)
        self.entries = tuple(entries)
        self._entry_weights_host = tuple(entry_w_host)
        self._diag_cache = {}
        raw_reaches = tuple(dict.fromkeys(e[4][3] for e in self.entries if e[5]))
        if pose.device.platform == "gpu" and len(raw_reaches) > 1:
            self._reaches = (max(raw_reaches),)
            self._candidate_slots = tuple(0 if e[5] else None for e in self.entries)
        else:
            self._reaches = raw_reaches
            self._candidate_slots = tuple(
                self._reaches.index(e[4][3]) if e[5] else None for e in self.entries
            )
        self._evaluate, self._arrays = self._compiled_evaluator(
            self.entries, self._candidate_slots
        )

    def _validate_coordinates(self, coords):
        if isinstance(coords, jax.core.Tracer):
            raise ValueError("prepare sparse candidates outside JAX transformations")
        if coords.shape != self.shape or not dlpack_all_finite(coords):
            raise ValueError(f"expected finite coordinates with shape {self.shape}")
        if coords.device != self.rotamers.device:
            raise ValueError("coordinates and conformers must be on the same device")

    def prepare(self, coords):
        self._validate_coordinates(coords)
        cached = getattr(self, "_cached_candidates", None)
        self._cached_candidates = None
        if cached is not None and cached[0] is coords:
            candidates = cached[1]
        elif self._reaches:
            with jax.default_device(self.rotamers.device):
                candidates = tuple(
                    nonbonded_candidate_groups(
                        self.rotamers,
                        self.packed_block_types,
                        reaches=self._reaches,
                        coords=coords,
                    )
                )
        else:
            candidates = ()
        if (
            self.sum_terms
            and self.apply_weights
            and not any(e[3] is sparse_constraint_scores for e in self.entries)
        ):

            def run(x):
                if isinstance(x, jax.core.Tracer):
                    return self._evaluate(
                        x,
                        arrays=self._arrays,
                        candidates=candidates,
                        expected_shape=self.shape,
                    )
                if x.shape != self.shape or x.dtype not in (jnp.float32, jnp.float64):
                    raise ValueError(
                        f"expected float32/64 coordinates with shape {self.shape}"
                    )
                all_values, all_indices, merged_slots = [], [], {}
                for (_, selected, _, evaluate, state, _), w_host, cand_slot in zip(
                    self.entries, self._entry_weights_host, self._candidate_slots
                ):
                    cand = None if cand_slot is None else candidates[cand_slot]
                    vals, ids = _eval_entry_raw_eager(
                        x, evaluate, state, cand, diag_cache=self._diag_cache
                    )
                    slot = merged_slots.get(id(ids))
                    if slot is not None:
                        all_values[slot] = dlpack_combine_channels(
                            vals, selected, w_host, accum=all_values[slot]
                        )
                    else:
                        merged_slots[id(ids)] = len(all_values)
                        all_values.append(
                            dlpack_combine_channels(vals, selected, w_host)
                        )
                        all_indices.append(ids)
                if not all_values:
                    return jnp.zeros((0,), x.dtype), jnp.zeros((3, 0), jnp.int32)
                if len(all_values) == 1:
                    return all_values[0], all_indices[0]
                return jnp.concatenate(all_values, axis=-1), jnp.concatenate(
                    all_indices, axis=1
                )

            return run
        return partial(
            self._evaluate,
            arrays=self._arrays,
            candidates=candidates,
            expected_shape=self.shape,
        )

    def _compiled_evaluator(self, entries, candidate_slots, *, paged=False):
        arrays, tree, positions, template = split_pytree_operands(
            (tuple(e[4] for e in entries), tuple(e[2] for e in entries))
        )
        compile_fn = _compiled_page_execution if paged else _compiled_rotamer_execution
        return (
            compile_fn(
                tuple((e[0], e[1], e[3]) for e in entries),
                self.score_types,
                tree,
                template,
                positions,
                candidate_slots,
                self.sum_terms,
                self.apply_weights,
            ),
            arrays,
        )

    @cached_property
    def _packing_executions(self):
        return tuple(
            self._compiled_evaluator((e,), (0 if e[5] else None,), paged=True)
            for e in self.entries
        )

    def iter_packing_entries(
        self,
        coords,
        *,
        block_pair_window,
        score_window,
        topology_only=False,
        spheres_cache=None,
        deduplicate_topology=False,
    ):
        self._validate_coordinates(coords)
        for size in (block_pair_window, score_window):
            if (
                isinstance(size, bool)
                or not isinstance(size, (int, np.integer))
                or size < 1
            ):
                raise ValueError("packing page sizes must be positive integers")
        if self.rotamers.correlated_groups:
            raise ValueError("correlated packing requires the complete score table")
        poses, blocks = self.rotamers.n_rots_for_block.shape
        count = poses * blocks * (blocks + 1) // 2
        eager_dl = self.sum_terms and self.apply_weights
        spatial_groups, seen_topology = {}, set()
        for idx_e, (entry, slot, w_host) in enumerate(
            zip(self.entries, self._candidate_slots, self._entry_weights_host)
        ):
            if entry[5]:
                spatial_groups.setdefault(self._reaches[slot], []).append(
                    (idx_e, entry, w_host)
                )
                continue
            if topology_only:
                if entry[0][0] in _ONE_BODY_TYPES:
                    continue
                if (
                    isinstance(entry[4], tuple)
                    and len(entry[4]) == 2
                    and hasattr(entry[4][1], "shape")
                ):
                    indices = entry[4][1]
                else:
                    evaluate, arrays = self._packing_executions[idx_e]
                    indices = _packing_entry_indices(evaluate, coords, arrays)
                if deduplicate_topology and id(indices) in seen_topology:
                    continue
                seen_topology.add(id(indices))
                values = coords.reshape(-1)[:0]
            elif eager_dl and entry[3] is not sparse_constraint_scores:
                raw_vals, indices = _eval_entry_raw_eager(
                    coords, entry[3], entry[4], diag_cache=self._diag_cache
                )
                values = dlpack_combine_channels(raw_vals, entry[1], w_host)
            else:
                evaluate, arrays = self._packing_executions[idx_e]
                values, indices = evaluate(coords, arrays, (None,))
            for start, size in packing_windows(indices.shape[1], score_window):
                stop = start + size
                yield (
                    values[..., :0] if topology_only else values[..., start:stop],
                    indices[:, start:stop],
                )
            del values, indices
        if spatial_groups:
            yield from self._iter_spatial_pages(
                coords,
                spatial_groups,
                count=count,
                block_pair_window=block_pair_window,
                score_window=score_window,
                topology_only=topology_only,
                spheres_cache=spheres_cache,
                deduplicate_topology=deduplicate_topology,
            )

    def _iter_spatial_pages(
        self,
        coords,
        spatial_groups,
        *,
        count,
        block_pair_window,
        score_window,
        topology_only,
        spheres_cache,
        deduplicate_topology,
    ):
        if spheres_cache is None:
            spheres_cache = precompute_rotamer_spheres(
                self.rotamers, self.packed_block_types, coords=coords
            )
        spatial_iter = (
            ((max(spatial_groups), (None,)),)
            if topology_only and deduplicate_topology
            else spatial_groups.items()
        )
        for reach, group in spatial_iter:
            for begin, size in packing_windows(count, block_pair_window):
                indices = nonbonded_candidate_groups(
                    self.rotamers,
                    self.packed_block_types,
                    reaches=(reach,),
                    coords=coords,
                    begin=begin,
                    count=size,
                    spheres_cache=spheres_cache,
                )[0]
                for start, psize in packing_windows(indices.shape[1], score_window):
                    page = indices[:, start : start + psize]
                    if topology_only:
                        empty = coords.reshape(-1)[:0]
                        for _ in range(1 if self.sum_terms else len(group)):
                            yield empty, page
                    elif self.sum_terms and self.apply_weights:
                        total = None
                        for _, entry, w_host in group:
                            raw_vals, _ = _eval_entry_raw_eager(
                                coords, entry[3], entry[4], page
                            )
                            total = dlpack_combine_channels(
                                raw_vals, entry[1], w_host, accum=total
                            )
                        yield total, page
                        del total
                    elif self.sum_terms and len(group) > 1:
                        total = None
                        for idx_e, _, _ in group:
                            evaluate, arrays = self._packing_executions[idx_e]
                            vals, _ = evaluate(coords, arrays, (page,))
                            total = vals if total is None else total + vals
                        yield total, page
                        del total
                    else:
                        for idx_e, _, _ in group:
                            evaluate, arrays = self._packing_executions[idx_e]
                            yield evaluate(coords, arrays, (page,))
                    del page
                del indices

    def __call__(self, coords):
        return self.prepare(coords)(coords)


@lru_cache(maxsize=8)
def _compiled_rotamer_execution(
    entries,
    channels,
    tree,
    template,
    positions,
    candidate_slots,
    sum_terms,
    apply_weights,
):
    @partial(jit_without_autotuning, static_argnames=("expected_shape",))
    def score(x, arrays, candidates, expected_shape=None):
        if (
            expected_shape is not None and x.shape != expected_shape
        ) or x.dtype not in (jnp.float32, jnp.float64):
            raise ValueError(
                f"expected float32/64 coordinates with shape {expected_shape}"
            )
        states, entry_weights = restore_pytree_operands(
            tree, positions, template, arrays
        )
        all_values, all_indices, merged_slots = [], [], {}
        for (provided, selected, evaluate), state, weights, cand_slot in zip(
            entries, states, entry_weights, candidate_slots
        ):
            if cand_slot is None:
                values, ids = evaluate(x, state)
            else:
                ids = candidates[cand_slot]
                values = evaluate(x, state, ids)
            values = values[jnp.asarray(selected)]
            if apply_weights:
                values *= weights.astype(x.dtype)[:, None]
            if sum_terms:
                values = values.sum(axis=0)
                slot = merged_slots.get(id(ids))
                if slot is not None:
                    all_values[slot] = all_values[slot] + values
                    continue
                merged_slots[id(ids)] = len(all_values)
            else:
                lanes = jnp.asarray([channels.index(provided[i]) for i in selected])
                values = (
                    jnp.zeros((len(channels), values.shape[1]), x.dtype)
                    .at[lanes]
                    .set(values)
                )
            all_values.append(values)
            all_indices.append(ids)
        if not all_values:
            return (
                jnp.zeros((0,) if sum_terms else (0, 0), x.dtype),
                jnp.zeros((3, 0), jnp.int32),
            )
        return jnp.concatenate(all_values, axis=-1), jnp.concatenate(
            all_indices, axis=1
        )

    return score


_compiled_page_execution = lru_cache(maxsize=128)(
    _compiled_rotamer_execution.__wrapped__
)
