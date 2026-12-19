"""Consolidated JAX sparse conformer candidate dispatch, term preparation, and RotamerScorer."""

from __future__ import annotations

from functools import cached_property, lru_cache, partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.pack.correlation import correlation_indices
from tmol_core.pack.streaming import block_pair_count, packing_windows
from tmol_core.scoring.plan import rotamer_head
from tmol_core.scoring.constraints import constraint_scores
from tmol_core.scoring.channels import (
    FUSED_PAIR_CHANNEL_NAMES,
    ONE_BODY_CHANNEL_NAMES,
    NATIVE_SCORES,
    PAIR_LAYOUTS,
)
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._dlpack import (
    dlpack_all_finite,
    dlpack_call_ffi,
    dlpack_combine_channels,
    dlpack_rotamer_candidates,
    dlpack_stream_ig,
)
from tmol_jax._ffi import (
    encode_i64,
    i32_shape,
    read_i64,
    stage,
    wide_shape,
)
from tmol_jax.pose.constraint_set import ConstraintSet
from tmol_jax.score._execution import restore_pytree_operands, split_pytree_operands
from tmol_jax.score._native import fixed_params, hbond_neighbor_reach, workspace_sizes
from tmol_jax.score.constraint import _prepare_geometric_constraints
from tmol_jax.score.score_types import ScoreType
from tmol_jax.score.terms import (
    na_packed_state,
    prepare_hbond,
    prepare_nonbonded,
    water_inputs,
)

_S = jax.ShapeDtypeStruct
_PRECISE_TARGETS = frozenset(
    (
        "tmol_rotamer_backbone_precise",
        *(
            f"tmol_rotamer_{key}_precise"
            for key, layout in PAIR_LAYOUTS.items()
            if layout == "elec"
        ),
        "tmol_rotamer_nonbonded_weighted_precise",
    )
)
_PAIR_TYPES = tuple(ScoreType[name] for name in FUSED_PAIR_CHANNEL_NAMES)
_ONE_BODY_TYPES = frozenset(ScoreType[name] for name in ONE_BODY_CHANNEL_NAMES)


def _ffi_attrs(op=0, reach=None, extra=None):
    attrs = {"operation": np.int64(op), "extent": np.int64(0), "width": np.int64(0)}
    if reach is not None:
        attrs["reach"] = np.float64(reach)
    if extra:
        attrs.update(extra)
    return attrs


def _resolve_precise(target, coords, workspace=None):
    if target in _PRECISE_TARGETS:
        if coords.dtype == jnp.float32:
            return target, workspace_sizes(target, (coords.shape[0],), 32)
        return target.removesuffix("_precise"), workspace
    return target, workspace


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
    if prior is None or any(a is not b for a, b in zip(prior, sources)):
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
    return _rotamer_spheres(coords, rotamers, packed_block_types.n_atoms)


def _rotamer_spheres(coords, rotamers, n_atoms):
    return dlpack_rotamer_candidates(
        0,
        (
            coords,
            rotamers.coord_offset_for_rot,
            rotamers.block_type_ind_for_rot,
            n_atoms,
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
    return _candidate_groups(rotamers, reaches, spheres, sites, begin, count)


def _candidate_groups(rotamers, reaches, spheres, sites, begin=0, count=None):
    if isinstance(spheres, jax.core.Tracer):
        raise TypeError("dynamic candidate pairs must be prepared outside jit/vmap")
    candidates = block_pair_count(*rotamers.first_rot_block_type.shape)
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
    target, workspace = _resolve_precise(target, coords, workspace)
    operands = (coords, *parameters, indices, *((weights,) if backward else ()))
    out = _S(coords.shape if backward else (channels, indices.shape[1]), coords.dtype)
    outputs = out if workspace is None else (out, _S((workspace[backward],), jnp.uint8))
    res = stage(operands, target, outputs, backward, reach=np.float64(reach))
    return res if workspace is None else res[0]


def coordinate_vjp(coords, parameters, evaluate):
    @jax.custom_vjp
    def value(x, *args):
        return evaluate(x, args)

    value.defvjp(
        lambda x, *args: (value(x, *args), (x, args)),
        lambda res, g: (
            evaluate(res[0], res[1], g, backward=True),
            *(None for _ in res[1]),
        ),
    )
    return value(coords, *fixed_params(parameters, coords.dtype))


_GRADIENT_SCRATCH = frozenset(
    f"tmol_rotamer_{key}" for key, spec in NATIVE_SCORES.items() if spec.always_gradient
)


class _SparseScore(NamedTuple):
    """Native sparse call shared by spatial and connected rotamer pairs."""

    target: str
    channels: int
    parameters: tuple
    reach: float = 0.0
    block_shape: tuple | None = None
    uses_waters: bool = False

    @classmethod
    def pair(cls, term, params, reach, block_shape, gpu):
        target = term._rotamer_target
        if gpu and target + "_precise" in _PRECISE_TARGETS:
            target += "_precise"
        family = term._native.family
        return cls(
            target,
            len(term.score_types()),
            params,
            reach,
            None if family == "atom_pair" else block_shape,
            uses_waters=family == "lk_ball",
        )

    def workspace(self, coords):
        if self.block_shape is not None:
            return workspace_sizes(
                self.target,
                (*self.block_shape, coords.shape[0]),
                coords.dtype.itemsize * 8,
            )
        if self.target in _GRADIENT_SCRATCH:
            return (coords.size * coords.dtype.itemsize, 0)
        return None

    def eager(self, coords, indices, waters):
        operands = (coords, *_cast_float_params(self.parameters, coords.dtype), indices)
        if self.uses_waters and waters is not None:
            # Streaming pages can share the waters generated for all conformers.
            operands += (waters,)
            target, scratch, op = self.target, (_S((0,), np.uint8),), 3
        else:
            target, ws = _resolve_precise(self.target, coords, self.workspace(coords))
            scratch = () if ws is None else (_S((int(ws[0]),), np.uint8),)
            op = 0
        return dlpack_call_ffi(
            target,
            operands,
            _S((self.channels, indices.shape[1]), coords.dtype),
            scratch=scratch,
            attrs=_ffi_attrs(op, reach=self.reach),
        )


def _sparse_values(coords, state, indices):
    workspace = state.workspace(coords)
    return coordinate_vjp(
        coords,
        (*state.parameters, indices),
        lambda x, args, w=None, *, backward=False: _evaluate(
            x,
            args[:-1],
            args[-1],
            w,
            target=state.target,
            channels=state.channels,
            reach=state.reach,
            backward=backward,
            workspace=workspace,
        ),
    )


def _rot_common(rot):
    return (
        rot.coord_offset_for_rot,
        rot.block_ind_for_rot,
        rot.pose_for_rot,
        rot.block_type_ind_for_rot,
        rot.first_rot_block_type,
        rot.rot_offset_for_block,
    )


def _prepare_nonbonded(pose, rotamers, term, *, weights=None):
    common = _rot_common(rotamers)
    if weights is not None:
        st = prepare_nonbonded(pose, term.param_db, soft_repulsive=term.soft_repulsive)
        tgt = "tmol_rotamer_nonbonded_weighted" + (
            "_precise" if pose.device.platform == "gpu" else ""
        )
        return _SparseScore(
            tgt,
            1,
            (*common, *st.parameters[5:], jnp.asarray(weights, pose.coords.dtype)),
            st.reach,
        )
    params, reach, _ = term.setup_for_pose_stack(pose)
    return _SparseScore.pair(
        term,
        (*common, *params[5:]),
        reach,
        rotamers.first_rot_block_type.shape,
        pose.device.platform == "gpu",
    )


def _prepare_hbond(pose, rotamers, term):
    params = prepare_hbond(pose, term.param_db, rotamers=rotamers)
    return _SparseScore.pair(
        term,
        params,
        hbond_neighbor_reach(),
        rotamers.first_rot_block_type.shape,
        pose.device.platform == "gpu",
    )


def _prepare_lk_ball(pose, rotamers, term):
    params, reach, _ = term.setup_for_pose_stack(pose)
    return _SparseScore.pair(
        term,
        (
            *water_inputs(rotamers),
            *params[5:],
            rotamers.block_type_ind_for_rot,
            rotamers.group_for_block,
        ),
        reach,
        rotamers.first_rot_block_type.shape,
        pose.device.platform == "gpu",
    )


def _prepare_backbone(pose, rotamers, term, *, movable=()):
    params = term.setup_for_pose_stack(pose).parameters
    return _bind_backbone(
        rotamers, term, params[3:], pose.device.platform == "gpu", movable
    )


def _bind_backbone(rotamers, term, params, gpu, movable=()):
    _, indices = dlpack_rotamer_candidates(
        3,
        (
            rotamers.n_rots_for_block,
            rotamers.first_rot_block_type,
            params[0],
            params[5],
            rotamers.rot_offset_for_block,
            rotamers.group_for_block,
        ),
        n_outputs=2,
    )
    params = (
        *rotamer_head(rotamers),
        *params,
        rotamers.block_ind_for_rot,
        rotamers.block_type_ind_for_rot,
        rotamers.group_for_block,
        *movable,
    )
    tgt = term._rotamer_target + ("_precise" if gpu else "")
    return _SparseScore(tgt, len(term.score_types()), params), indices


def _connected_candidates(pose, rotamers):
    if isinstance(rotamers.coords, jax.core.Tracer):
        raise TypeError("dynamic connected candidates must be prepared outside jit")
    return _bonded_candidates(rotamers, pose.inter_residue_connections)


def _bonded_candidates(rotamers, conns):
    if len(rotamers.block_ind_for_rot) * (conns.shape[2] + 1) >= np.iinfo(np.int32).max:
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


def _prepare_bonded(pose, rotamers, term, *, tables, candidates, movable=()):
    params, _ = tables
    return _bind_bonded(rotamers, term, params[3:], candidates, movable)


def _bind_bonded(rotamers, term, params, candidates, movable=()):
    owners, indices = candidates
    params = (
        rotamers.coord_offset_for_rot,
        rotamers.block_ind_for_rot,
        rotamers.pose_for_rot,
        *params,
        rotamers.block_type_ind_for_rot,
        owners,
        *movable,
    )
    return _SparseScore(term._rotamer_target, len(term.score_types()), params), indices


def sparse_bonded_scores(coords, state):
    prepared, indices = state
    return _sparse_values(coords, prepared, indices), indices


def _prepare_connection(pose, rotamers, term, *, tables, movable=()):
    return _bind_connection(rotamers, term, tables[3:], rotamers.coords, movable)


def _bind_connection(rotamers, term, tables, coords, movable=()):
    params = (
        *rotamer_head(rotamers),
        *tables,
        rotamers.block_ind_for_rot,
        rotamers.pose_for_rot,
        rotamers.block_type_ind_for_rot,
        rotamers.n_rots_for_block,
    )
    groups = rotamers.group_for_block
    n_rotamers = params[0].shape[0]
    count_params = _cast_float_params(params, coords.dtype)
    target = f"tmol_{term._term_key}_rotamer_topology"
    # Rotamer counts vary with the coordinates at each packing step.
    # Run the existing handlers eagerly without compiling each new shape.
    counts = dlpack_call_ffi(
        target,
        (coords, *count_params, groups),
        wide_shape(n_rotamers),
        attrs=_ffi_attrs(),
    )
    host = read_i64(counts).reshape(-1)
    total, largest = int(host.sum()), int(host.max(initial=0))
    offsets = jax.device_put(
        encode_i64(np.cumsum(host, dtype=np.int64) - host), coords.device
    )
    extent = n_rotamers * largest
    if max(total, largest, extent) > np.iinfo(np.int32).max:
        raise OverflowError(
            "connection candidate dispatch exceeds native int32 capacity"
        )
    indices, identities = dlpack_call_ffi(
        target,
        (coords, *count_params, counts, offsets, groups),
        (i32_shape(3, total), i32_shape(term._native.identities, total)),
        attrs=_ffi_attrs(1, extra={"extent": largest, "width": extent}),
    )
    return (
        _SparseScore(
            term._rotamer_target,
            len(term.score_types()),
            (*params, identities, *movable),
        ),
        indices,
    )


class RotamerDunbrackState(NamedTuple):
    parameters: tuple
    poses: jax.Array
    precise_gradient: bool


jax.tree_util.register_pytree_node(
    RotamerDunbrackState,
    lambda s: ((s.parameters, s.poses), s.precise_gradient),
    lambda precise, c: RotamerDunbrackState(*c, precise),
)


def _prepare_dunbrack(pose, rotamers, term, *, movable=()):
    params = term.setup_for_pose_stack(
        pose, additional_block_types=(rotamers.block_type_ind_for_rot,)
    ).parameters
    return _bind_dunbrack(rotamers, params[3:], pose.device.platform == "gpu", movable)


def _bind_dunbrack(rotamers, params, gpu, movable=()):
    if params:
        params = (
            *rotamer_head(rotamers),
            *params,
            rotamers.pose_for_rot,
            rotamers.block_ind_for_rot,
            rotamers.block_type_ind_for_rot,
            *movable,
        )
    return RotamerDunbrackState(params, rotamers.pose_for_rot, gpu)


def _dunbrack_target_ws(coords, params, precise):
    target, ws_target = "tmol_rotamer_dunbrack", "tmol_dunbrack"
    dims = (params[0].size, params[24].shape[1])
    if precise and coords.dtype == jnp.float32:
        target += "_precise"
        ws_target += "_precise"
        dims += (0, coords.shape[0])
    return target, workspace_sizes(ws_target, dims, coords.dtype.itemsize * 8)


@partial(jit_without_autotuning, static_argnames=("workspace", "backward", "target"))
def _eval_dunbrack(
    coords, parameters, weights=None, *, workspace, target, backward=False
):
    rots = parameters[0].shape[0]
    shapes = (
        _S((3, *coords.shape) if backward else (3, rots), coords.dtype),
        _S((workspace[backward],), jnp.uint8),
        _S((3, 0 if backward else rots), jnp.int32),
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
    target, ws = _dunbrack_target_ws(coords, params, precise)
    return (
        coordinate_vjp(
            coords, params, partial(_eval_dunbrack, workspace=ws, target=target)
        ),
        indices,
    )


def _na_topology(arguments):
    r = arguments[0].shape[0]
    return dlpack_call_ffi(
        "tmol_na_rotamer_topology",
        arguments,
        (
            _S((r, 8), np.uint8),
            _S((r, 8), np.uint8),
            _S((r,), np.bool_),
            _S((r, 10, 4, 8), np.uint8),
            _S((r, 10, 4), np.bool_),
            _S((r, 10), np.bool_),
            _S((r, 5, 8), np.uint8),
            _S((r, 5), np.bool_),
        ),
        attrs=_ffi_attrs(),
    )


def _prepare_na_torsion(pose, rotamers, term):
    meta, tables = na_packed_state(pose.packed_block_types, term.param_db, pose.device)
    base, prev, is_na, tors, _, tor_ok, rings, ring_ok = _na_topology(
        (
            rotamers.block_type_ind_for_rot,
            rotamers.pose_for_rot,
            rotamers.block_ind_for_rot,
            *rotamer_head(rotamers),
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
    out = _S(coords.shape if backward else (2, parameters[0].shape[0]), coords.dtype)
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


def _prepare_constraints(pose, rotamers, term):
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
        penalties = constraint_scores(
            fn, coords[atoms[rows]], params[sources[rows]].astype(coords.dtype)
        )
        values = values.at[rows].set(penalties)
    return values[None, :], indices


def _prepare_residue_values(pose, rotamers, term):
    return _residue_state(
        term.block_type_values(pose.packed_block_types),
        rotamers.block_type_ind_for_rot,
        rotamers.pose_for_rot,
        pose.device,
    )


def _residue_state(values, types, poses, device):
    ids = np.arange(types.shape[0], dtype=np.int32)
    return jax.device_put(
        (values[None, np.asarray(types)], np.stack((np.asarray(poses), ids, ids))),
        device,
    )


def _residue_values(coords, state):
    return state[0].astype(coords.dtype), state[1]


# Only the adapter functions are local. Channel order and spatial eligibility
# come from the same term and plan as whole-pose scoring.
_EXECUTION = {
    "atom_pair": (_prepare_nonbonded, _sparse_values),
    "hbond": (_prepare_hbond, _sparse_values),
    "lk_ball": (_prepare_lk_ball, _sparse_values),
    "bonded": (_prepare_bonded, sparse_bonded_scores),
    "backbone_torsion": (_prepare_backbone, sparse_bonded_scores),
    "connection": (_prepare_connection, sparse_bonded_scores),
    "dunbrack": (_prepare_dunbrack, sparse_dunbrack_scores),
    "na_torsion": (_prepare_na_torsion, sparse_na_torsion_scores),
    "constraint": (_prepare_constraints, sparse_constraint_scores),
    "residue": (_prepare_residue_values, _residue_values),
}


def _cast_float_params(params, dtype):
    return tuple(
        (
            p.astype(dtype)
            if (jnp.issubdtype(p.dtype, jnp.floating) and p.dtype != dtype)
            else p
        )
        for p in params
    )


def _cached_diag(poses, diag_cache):
    if diag_cache is not None and "idx" in diag_cache:
        return diag_cache["idx"]
    p_h = np.asarray(poses)
    indices = jax.device_put(
        np.stack(
            (
                p_h,
                np.arange(p_h.shape[0], dtype=np.int32),
                np.arange(p_h.shape[0], dtype=np.int32),
            )
        ),
        poses.device,
    )
    if diag_cache is not None:
        diag_cache["idx"] = indices
    return indices


def _eval_entry_raw_eager(
    coords, evaluate, state, cand=None, diag_cache=None, lk_waters=None
):
    if evaluate is _residue_values:
        return _residue_values(coords, state)
    if evaluate is sparse_bonded_scores:
        state, cand = state
    if isinstance(state, _SparseScore):
        return state.eager(coords, cand, lk_waters), cand
    if evaluate is sparse_dunbrack_scores:
        params, poses, precise = state
        indices = _cached_diag(poses, diag_cache)
        if not params:
            return jnp.zeros((3, poses.shape[0]), coords.dtype), indices
        target, ws = _dunbrack_target_ws(coords, params, precise)
        rots = params[0].shape[0]
        vals = dlpack_call_ffi(
            target,
            (coords, *_cast_float_params(params, coords.dtype)),
            _S((3, rots), coords.dtype),
            scratch=(_S((int(ws[0]),), np.uint8), _S((3, rots), np.int32)),
            attrs=_ffi_attrs(0),
        )
        return vals, indices
    if evaluate is sparse_na_torsion_scores:
        params, attrs_items, poses = state
        vals = dlpack_call_ffi(
            "tmol_rotamer_na_torsion",
            (coords, *_cast_float_params(params, coords.dtype)),
            _S((2, params[0].shape[0]), coords.dtype),
            attrs=_ffi_attrs(0, extra=dict(attrs_items)),
        )
        return vals, _cached_diag(poses, diag_cache)
    return evaluate(coords, state)


@partial(jit_without_autotuning, static_argnames=("evaluate",))
def _packing_entry_indices(evaluate, coords, arrays):
    return evaluate(coords, arrays, (None,))[1]


class _ScoreEntry(NamedTuple):
    """One prepared term shared by complete and paged rotamer scoring."""

    channels: tuple
    weights: tuple
    evaluate: Callable
    state: Any
    candidate: int | None

    @property
    def indices(self):
        if (
            isinstance(self.state, tuple)
            and len(self.state) == 2
            and hasattr(self.state[1], "shape")
        ):
            return self.state[1]
        return None

    def combine(self, values, accum=None):
        return dlpack_combine_channels(
            values, range(len(self.channels)), self.weights, accum=accum
        )

    def execution(self, paged):
        candidate = 0 if paged and self.candidate is not None else self.candidate
        return self.channels, self.evaluate, candidate


def _bind_entries(terms, shared):
    """Use one neighbor search on GPU or for a fixed pose, one per reach otherwise."""
    entries, reaches = [], {}
    for channels, weights, evaluate, state in terms:
        slot = None
        if evaluate is _sparse_values:
            slot = reaches.setdefault(state.reach, 0 if shared else len(reaches))
        entries.append(_ScoreEntry(channels, weights, evaluate, state, slot))
    return tuple(entries), (max(reaches),) if shared and reaches else tuple(reaches)


def _weighted_entries(x, entries, candidates, diag_cache):
    all_values, all_indices, merged_slots = [], [], {}
    for entry in entries:
        cand = None if entry.candidate is None else candidates[entry.candidate]
        vals, ids = _eval_entry_raw_eager(
            x,
            entry.evaluate,
            entry.state,
            cand,
            diag_cache=diag_cache,
        )
        index = merged_slots.get(id(ids))
        if index is None:
            merged_slots[id(ids)] = len(all_values)
            all_values.append(entry.combine(vals))
            all_indices.append(ids)
        else:
            all_values[index] = entry.combine(vals, all_values[index])
    if not all_values:
        return _empty_entries(x)
    if len(all_values) == 1:
        return all_values[0], all_indices[0]
    return dlpack_stream_ig(8, (*all_values, *all_indices), n_outputs=2)


def _empty_entries(coords, channels=None):
    """Use empty input slices so JAX retains the device when there are no pairs."""
    empty = coords[:0]
    shape = (0,) if channels is None else (len(channels), 0)
    return empty.reshape(shape), empty.T.astype(jnp.int32)


class RotamerScorer:
    """Eager candidate selection with a separately transformable evaluator."""

    def __init__(
        self,
        score_function,
        pose,
        rotamers,
        sum_terms,
        apply_weights,
        *,
        fixed_pose=False,
        movable_blocks=None,
    ):
        pose = pose._snapshot_host_topology()
        validate_rotamer_context(pose, rotamers)
        self.rotamers, self.packed_block_types = rotamers, pose.packed_block_types
        self.score_types = tuple(score_function.all_score_types())
        self.sum_terms, self.apply_weights = sum_terms, apply_weights
        self.shape = rotamers.coords.shape
        self._weight_dtype = score_function.weight_dtype
        entries, bonded_candidates = [], None
        # GPU packing shares the widest neighbor search. A fixed pose already
        # has one explicit pair list for every spatial term.
        shared = fixed_pose or pose.device.platform == "gpu"
        self._merge_pairs = fixed_pose or sum_terms
        fused = (
            score_function._fused_nonbonded_terms()
            if sum_terms and apply_weights
            else ()
        )
        # Validate once above. Every preparation uses the same pose and device.
        with jax.default_device(pose.device):
            for term in score_function.configured_terms():
                if not term._is_stock:
                    raise ValueError(
                        "Block-pair and rotamer scoring require registered terms. "
                        f"Use whole-pose scoring for {type(term).__name__}."
                    )
                key = term._term_key
                if fused and key == "elec":
                    continue
                prepare, evaluate = _EXECUTION[term._execution_family]
                provided = tuple(term.score_types_provided())
                opts = {}
                if fused and key == "ljlk":
                    opts["weights"] = tuple(
                        score_function.get_weight(st) for st in _PAIR_TYPES
                    )
                    provided, weights = provided[:1], (1.0,)
                else:
                    weights = tuple(score_function.get_weight(st) for st in provided)
                    if not any(weights):
                        continue
                if movable_blocks is not None and term.takes_movable_blocks():
                    opts["movable"] = (movable_blocks,)
                if prepare in (_prepare_bonded, _prepare_connection):
                    # Only fixed block pairs use the current pose identities.
                    # Packing may introduce a different residue at any site.
                    tables = term.setup_for_pose_stack(
                        pose, include_empty=not fixed_pose
                    )
                    if not tables:
                        continue
                    opts["tables"] = tables
                if prepare is _prepare_bonded:
                    if bonded_candidates is None:
                        bonded_candidates = _connected_candidates(pose, rotamers)
                    opts["candidates"] = bonded_candidates
                state = prepare(pose, rotamers, term, **opts)
                entries.append((provided, weights, evaluate, state))
        self.entries, self._reaches = _bind_entries(entries, shared)
        self._diag_cache = {}

    @cached_property
    def _compiled_full(self):
        return self._compiled_evaluator(self.entries)

    _evaluate = property(lambda self: self._compiled_full[0])
    _arrays = property(lambda self: self._compiled_full[1])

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
            and not any(e.evaluate is sparse_constraint_scores for e in self.entries)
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
                return _weighted_entries(x, self.entries, candidates, self._diag_cache)

            return run
        return partial(
            self._evaluate,
            arrays=self._arrays,
            candidates=candidates,
            expected_shape=self.shape,
        )

    def _compiled_evaluator(self, entries, *, paged=False):
        # Eager packing consumes host weights. Only compiled weighted calls
        # need a device copy, and unweighted block pairs need none.
        weights = (None,) * len(entries)
        if self.apply_weights:
            weights = jax.device_put(
                tuple(np.asarray(e.weights, self._weight_dtype) for e in entries),
                self.rotamers.device,
            )
        arrays, tree, positions, template = split_pytree_operands(
            (tuple(e.state for e in entries), weights)
        )
        compile_fn = _compiled_page_execution if paged else _compiled_rotamer_execution
        return (
            compile_fn(
                tuple(e.execution(paged) for e in entries),
                self.score_types,
                tree,
                template,
                positions,
                self.sum_terms,
                self._merge_pairs,
            ),
            arrays,
        )

    @cached_property
    def _packing_executions(self):
        return tuple(self._compiled_evaluator((e,), paged=True) for e in self.entries)

    def _precompute_lk_waters(self, coords, spatial_groups):
        for group in spatial_groups.values():
            for _, entry in group:
                state = entry.state
                if state.uses_waters:
                    empty_cand = jax.device_put(
                        np.zeros((3, 0), dtype=np.int32), coords.device
                    )
                    return dlpack_call_ffi(
                        state.target,
                        (
                            coords,
                            *_cast_float_params(state.parameters, coords.dtype),
                            empty_cand,
                        ),
                        _S((coords.shape[0], 4, 3), coords.dtype),
                        scratch=(_S((0,), np.uint8),),
                        attrs=_ffi_attrs(2, reach=state.reach),
                    )
        return None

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
        count = block_pair_count(*self.rotamers.n_rots_for_block.shape)
        eager_dl = self.sum_terms and self.apply_weights
        spatial_groups, seen_topology = {}, set()
        for idx_e, entry in enumerate(self.entries):
            if entry.candidate is not None:
                reach = self._reaches[entry.candidate]
                spatial_groups.setdefault(reach, []).append((idx_e, entry))
                continue
            if topology_only:
                if entry.channels[0] in _ONE_BODY_TYPES:
                    continue
                indices = entry.indices
                if indices is None:
                    evaluate, arrays = self._packing_executions[idx_e]
                    indices = _packing_entry_indices(evaluate, coords, arrays)
                if deduplicate_topology and id(indices) in seen_topology:
                    continue
                seen_topology.add(id(indices))
                values = jnp.empty(0, coords.dtype, device=coords.device)
            elif eager_dl and entry.evaluate is not sparse_constraint_scores:
                raw_vals, indices = _eval_entry_raw_eager(
                    coords, entry.evaluate, entry.state, diag_cache=self._diag_cache
                )
                values = entry.combine(raw_vals)
            else:
                evaluate, arrays = self._packing_executions[idx_e]
                values, indices = evaluate(coords, arrays, (None,))
            for start, size in packing_windows(indices.shape[1], score_window):
                stop = start + size
                yield (
                    values if topology_only else values[..., start:stop],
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
        lk_waters = (
            self._precompute_lk_waters(coords, spatial_groups)
            if not topology_only and self.sum_terms and self.apply_weights
            else None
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
                    # Keep variable-size slices out of the XLA compilation cache.
                    page = indices
                    if psize < indices.shape[1]:
                        (page,) = dlpack_rotamer_candidates(
                            5, (indices,), n_outputs=1, iattrs=(start, psize)
                        )
                    if topology_only:
                        empty = jnp.empty(0, coords.dtype, device=coords.device)
                        for _ in range(1 if self.sum_terms else len(group)):
                            yield empty, page
                    elif self.sum_terms and self.apply_weights:
                        total = None
                        for _, entry in group:
                            raw_vals, _ = _eval_entry_raw_eager(
                                coords,
                                entry.evaluate,
                                entry.state,
                                page,
                                lk_waters=lk_waters,
                            )
                            total = entry.combine(raw_vals, total)
                        yield total, page
                        del total
                    elif self.sum_terms and len(group) > 1:
                        total = None
                        for idx_e, _ in group:
                            evaluate, arrays = self._packing_executions[idx_e]
                            vals, _ = evaluate(coords, arrays, (page,))
                            total = vals if total is None else total + vals
                        yield total, page
                        del total
                    else:
                        for idx_e, _ in group:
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
    sum_terms,
    merge_pairs,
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
        for (provided, evaluate, candidate), state, weights in zip(
            entries, states, entry_weights
        ):
            if candidate is None:
                values, ids = evaluate(x, state)
            else:
                ids = candidates[candidate]
                values = evaluate(x, state, ids)
            if weights is not None:
                values *= weights.astype(x.dtype)[:, None]
            # Fixed-pose terms with identical pair indices write disjoint
            # score channels. Keep a single set of rows for those pairs.
            slot = merged_slots.get(id(ids))
            if slot is None:
                slot = len(all_indices)
                if merge_pairs:
                    merged_slots[id(ids)] = slot
                all_indices.append(ids)
                all_values.append(
                    0
                    if sum_terms
                    else jnp.zeros((len(channels), values.shape[1]), x.dtype)
                )
            if sum_terms:
                all_values[slot] += values.sum(axis=0)
            else:
                lanes = jnp.asarray([channels.index(st) for st in provided])
                all_values[slot] = (
                    all_values[slot].at[lanes].set(values, unique_indices=True)
                )
        if not any(v.shape[-1] for v in all_values):
            return _empty_entries(x, None if sum_terms else channels)
        return jnp.concatenate(all_values, axis=-1), jnp.concatenate(
            all_indices, axis=1
        )

    return score


_compiled_page_execution = lru_cache(maxsize=128)(
    _compiled_rotamer_execution.__wrapped__
)
