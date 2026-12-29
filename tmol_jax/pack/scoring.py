"""Consolidated JAX sparse conformer candidate dispatch, term preparation, and RotamerScorer."""

from __future__ import annotations

from functools import cached_property, lru_cache, partial
from operator import attrgetter
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.pack.correlation import correlation_indices
from tmol_core.pack.streaming import block_pair_count, packing_windows
from tmol_core.pose.constraints import prepare_geometric_constraint_groups
from tmol_core.scoring.channels import FUSED_PAIR_CHANNEL_NAMES, ONE_BODY_CHANNEL_NAMES
from tmol_core.scoring.constraints import constraint_scores
from tmol_core.scoring.plan import rotamer_head
from tmol_jax import _dlpack as _dl, _ffi
from tmol_jax._compilation import jit_without_autotuning as _jit
from tmol_jax.pose.constraint_set import ConstraintSet
from tmol_jax.score import _native as _nat, terms as _T
from tmol_jax.score._execution import restore_pytree_operands, split_pytree_operands
from tmol_jax.score.score_types import ScoreType

_S = jax.ShapeDtypeStruct
_call, _cands = _dl.dlpack_call_ffi, _dl.dlpack_rotamer_candidates
_PAIR_TYPES = tuple(ScoreType[n] for n in FUSED_PAIR_CHANNEL_NAMES)
_ONE_BODY_TYPES = frozenset(ScoreType[n] for n in ONE_BODY_CHANNEL_NAMES)
_rot_sites = attrgetter("block_ind_for_rot", "pose_for_rot")
_rot_counts = attrgetter("n_rots_for_block", "rot_offset_for_block")
_rot_groups = attrgetter("block_type_ind_for_rot", "group_for_block")
_rot_id = attrgetter("pose_for_rot", "block_ind_for_rot", "block_type_ind_for_rot")


def _ffi_attrs(op=0, **extra):
    return {"operation": op, "extent": 0, "width": 0, **extra}


def validate_rotamer_context(pose, rotamers):
    if rotamers.context is None:
        raise ValueError("sparse scoring requires conformers with pose provenance")
    rotamers.context.validate(pose)
    if rotamers.device != pose.device:
        raise ValueError("conformers and pose must be on the same device")
    cnts, grps = rotamers.n_rots_for_block, rotamers.group_for_block
    srcs = (cnts, grps, rotamers.correlated_groups)
    prior = getattr(rotamers, "_validated_correspondence", None)
    if prior is None or any(a is not b for a, b in zip(prior, srcs)):
        exp = correlation_indices(cnts.shape, srcs[2], np.asarray(cnts))
        if not np.array_equal(exp, grps):
            raise ValueError(
                "conformer group indices disagree with declared correspondence"
            )
        object.__setattr__(rotamers, "_validated_correspondence", srcs)


def precompute_rotamer_spheres(rotamers, packed_block_types, coords=None):
    ctx = rotamers.context
    if ctx is None or ctx.packed_block_types is not packed_block_types:
        raise ValueError("conformers belong to a different packed atom layout")
    coords = rotamers.coords if coords is None else coords
    if isinstance(coords, jax.core.Tracer):
        raise TypeError("dynamic candidate pairs must be prepared outside jit/vmap")
    return _rotamer_spheres(coords, rotamers, packed_block_types.n_atoms)


def _rotamer_spheres(coords, rotamers, n_atoms):
    offs, types = rotamers.coord_offset_for_rot, rotamers.block_type_ind_for_rot
    return _cands(
        0, (coords, offs, types, n_atoms, *_rot_counts(rotamers)), n_outputs=2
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
    sp, st = (
        precompute_rotamer_spheres(rotamers, packed_block_types, coords=coords)
        if spheres_cache is None
        else spheres_cache
    )
    return _candidate_groups(rotamers, reaches, sp, st, begin, count)


def _full_candidates(scorer, coords, reaches):
    r = scorer.rotamers
    with jax.default_device(r.device):
        return nonbonded_candidate_groups(
            r, scorer.packed_block_types, reaches=reaches, coords=coords
        )


def _candidate_groups(rotamers, reaches, spheres, sites, begin=0, count=None):
    if isinstance(spheres, jax.core.Tracer):
        raise TypeError("dynamic candidate pairs must be prepared outside jit/vmap")
    n = block_pair_count(*rotamers.first_rot_block_type.shape)
    count = n - begin if count is None else count
    if not 0 <= begin <= n or not 0 <= count <= n - begin:
        raise ValueError("invalid conformer candidate window")
    reaches = tuple(float(r) for r in reaches)
    if not reaches:
        return ()
    lay = (rotamers.first_rot_block_type, *_rot_counts(rotamers))
    args = (sites, *lay, spheres, rotamers.group_for_block)
    win = (int(begin), int(count), len(reaches))
    return _cands(1, args, n_outputs=len(reaches), iattrs=win, fattrs=reaches)


def _score_ops(coords, params, weights, backward):
    return (coords, *params, *((weights,) if backward else ()))


@partial(_jit, static_argnames=("target", "channels", "reach", "backward", "workspace"))
def _evaluate(
    coords,
    parameters,
    weights=None,
    *,
    target,
    channels,
    reach,
    backward=False,
    workspace=None,
):
    ops = _score_ops(coords, parameters, weights, backward)
    out = _S(
        coords.shape if backward else (channels, parameters[-1].shape[1]), coords.dtype
    )
    outs = (
        out if workspace is None else (out, _nat._workspace_spec(workspace[backward]))
    )
    res = _ffi.stage(ops, target, outs, backward, reach=np.float64(reach))
    return res if workspace is None else res[0]


def coordinate_vjp(coords, parameters, evaluate):
    @jax.custom_vjp
    def value(x, *args):
        return evaluate(x, args)

    value.defvjp(
        lambda x, *args: (value(x, *args), (x, args)),
        lambda res, g: (evaluate(*res, g, backward=True),) + (None,) * len(res[1]),
    )
    return value(coords, *_nat.fixed_params(parameters, coords.dtype))


class _SparseScore(NamedTuple):
    """Native sparse call shared by spatial and connected rotamer pairs."""

    target: str
    channels: int
    parameters: tuple
    reach: float = 0.0
    block_shape: tuple | None = None
    uses_waters: bool = False
    precise_gradient: bool = False
    always_gradient: bool = False

    @classmethod
    def fused(cls, params, weights, reach, gpu):
        t = "tmol_rotamer_nonbonded_weighted"
        return cls(t, 1, (*params, weights), reach, precise_gradient=gpu)

    @classmethod
    def pair(cls, term, params, reach, block_shape, gpu):
        sp = term._native
        bshp = None if sp.family == "atom_pair" else block_shape
        return cls(
            term._rotamer_target,
            len(term.score_types()),
            params,
            reach,
            bshp,
            uses_waters=sp.family == "lk_ball",
            precise_gradient=gpu and sp.charged,
        )

    def target_and_workspace(self, coords):
        t, nb = self.target, coords.dtype.itemsize
        if self.precise_gradient and coords.dtype == jnp.float32:
            t += "_precise"
            return t, _nat.workspace_sizes(t, (coords.shape[0],), 32)
        if self.block_shape is not None:
            dims = (*self.block_shape, coords.shape[0])
            return t, _nat.workspace_sizes(t, dims, nb * 8)
        return t, (coords.size * nb, 0) if self.always_gradient else None

    def _operands(self, coords, indices):
        return (coords, *_nat.cast_float_params(self.parameters, coords.dtype), indices)

    def eager(self, coords, indices, waters=None):
        ops = self._operands(coords, indices)
        if self.uses_waters and waters is not None:
            # Streaming pages can share the waters generated for all conformers.
            ops += (waters,)
            t, scr, op = self.target, (_nat._workspace_spec(0),), 3
        else:
            t, ws = self.target_and_workspace(coords)
            scr, op = () if ws is None else (_nat._workspace_spec(ws[0]),), 0
        out = _S((self.channels, indices.shape[1]), coords.dtype)
        attrs = _ffi_attrs(op, reach=float(self.reach))
        return _call(t, ops, out, scratch=scr, attrs=attrs)


def _sparse_values(coords, state, indices):
    t, ws = state.target_and_workspace(coords)
    ev = partial(
        _evaluate, target=t, channels=state.channels, reach=state.reach, workspace=ws
    )
    return coordinate_vjp(coords, (*state.parameters, indices), ev)


def _conn_score(term, params, indices, **opts):
    st = _SparseScore(term._rotamer_target, len(term.score_types()), params, **opts)
    return st, indices


def _bind_connection(rot, term, tables, coords, mov=()):
    tail = (rot.block_type_ind_for_rot, rot.n_rots_for_block)
    params = (*rotamer_head(rot), *tables, *_rot_sites(rot), *tail)
    grps, n_rot = rot.group_for_block, params[0].shape[0]
    cparams = _nat.cast_float_params(params, coords.dtype)
    target = f"tmol_{term._term_key}_rotamer_topology"
    # Rotamer counts vary with the coordinates at each packing step.
    # Run the existing handlers eagerly without compiling each new shape.
    cnts = _call(
        target, (coords, *cparams, grps), _ffi.wide_shape(n_rot), attrs=_ffi_attrs()
    )
    host = _ffi.read_i64(cnts).reshape(-1)
    total, largest = int(host.sum()), int(host.max(initial=0))
    offs = jax.device_put(
        _ffi.encode_i64(np.cumsum(host, dtype=np.int64) - host), coords.device
    )
    ext = n_rot * largest
    if max(total, largest, ext) > np.iinfo(np.int32).max:
        raise OverflowError(
            "connection candidate dispatch exceeds native int32 capacity"
        )
    shapes = (_ffi.i32_shape(3, total), _ffi.i32_shape(term._native.identities, total))
    attrs = _ffi_attrs(1, extent=largest, width=ext)
    inds, ids = _call(target, (coords, *cparams, cnts, offs, grps), shapes, attrs=attrs)
    always = term._native.always_gradient
    return _conn_score(term, (*params, ids, *mov), inds, always_gradient=always)


def _bind_native_rotamer_term(
    rot, term, fam, params, gpu, coords=None, bcands=None, mov=()
):
    if fam == "dunbrack":
        if params:
            params = (*rotamer_head(rot), *params, *_rot_id(rot), *mov)
        return (
            sparse_dunbrack_scores,
            RotamerDunbrackState(params, rot.pose_for_rot, gpu),
            bcands,
        )
    if fam == "connection":
        st = _bind_connection(rot, term, params, coords, mov)
        return sparse_bonded_scores, st, bcands
    cnts, offs = _rot_counts(rot)
    types, grps = _rot_groups(rot)
    if fam == "bonded":
        if bcands is None:
            if isinstance(coords, jax.core.Tracer):
                raise TypeError(
                    "dynamic connected candidates must be prepared outside jit"
                )
            conns = params[0]
            if (
                len(rot.block_ind_for_rot) * (conns.shape[2] + 1)
                >= np.iinfo(np.int32).max
            ):
                raise OverflowError("connected conformer count exceeds native capacity")
            bcands = _cands(
                2, (*_rot_sites(rot), types, cnts, grps, conns, offs), n_outputs=2
            )
        owners, inds = bcands
        head = (rot.coord_offset_for_rot, *_rot_sites(rot))
        args, opts = (*head, *params, types, owners, *mov), {}
    else:
        lay = (cnts, rot.first_rot_block_type, params[0], params[5], offs, grps)
        _, inds = _cands(3, lay, n_outputs=2)
        args = (*rotamer_head(rot), *params, rot.block_ind_for_rot, types, grps, *mov)
        opts = {"precise_gradient": gpu}
    return sparse_bonded_scores, _conn_score(term, args, inds, **opts), bcands


def sparse_bonded_scores(coords, state):
    return _sparse_values(coords, *state), state[1]


class RotamerDunbrackState(NamedTuple):
    parameters: tuple
    poses: jax.Array
    precise_gradient: bool


jax.tree_util.register_pytree_node(
    RotamerDunbrackState,
    lambda s: ((s.parameters, s.poses), s.precise_gradient),
    lambda precise, c: RotamerDunbrackState(*c, precise),
)


def _dunbrack_target_ws(coords, params, precise):
    t, wt = _T.DunbrackEnergyTerm._rotamer_target, _T.DunbrackEnergyTerm._target
    dims = _T.dunbrack_dimensions(params)
    if precise and coords.dtype == jnp.float32:
        t, wt, dims = t + "_precise", wt + "_precise", (*dims, 0, coords.shape[0])
    return t, _nat.workspace_sizes(wt, dims, coords.dtype.itemsize * 8)


@partial(_jit, static_argnames=("workspace", "backward", "target"))
def _eval_dunbrack(
    coords, parameters, weights=None, *, workspace, target, backward=False
):
    r = parameters[0].shape[0]
    shapes = (
        _S((3, *coords.shape) if backward else (3, r), coords.dtype),
        _nat._workspace_spec(workspace[backward]),
        _S((3, 0 if backward else r), jnp.int32),
    )
    vals, _, _ = _ffi.stage(
        _score_ops(coords, parameters, weights, backward), target, shapes, backward
    )
    return vals.sum(axis=0) if backward else vals


def _diagonal_indices(poses, xp=jnp):
    rot = xp.arange(poses.shape[0], dtype=xp.int32)
    return xp.stack((poses, rot, rot))


def sparse_dunbrack_scores(coords, state):
    params, poses, precise = state
    inds = _diagonal_indices(poses)
    if not params:
        return jnp.zeros_like(coords, shape=(3, poses.shape[0])), inds
    t, ws = _dunbrack_target_ws(coords, params, precise)
    return (
        coordinate_vjp(coords, params, partial(_eval_dunbrack, workspace=ws, target=t)),
        inds,
    )


def _prepare_na_torsion(pose, rotamers, term):
    meta, tabs = _T.na_packed_state(pose.packed_block_types, term.param_db, pose.device)
    poses, blks, types = _rot_id(rotamers)
    head = (types, poses, blks, *rotamer_head(rotamers))
    args = (*head, pose.inter_residue_connections, *meta)
    r, W = types.shape[0], _ffi.wide_shape
    B = lambda *s: _S(s, np.bool_)  # noqa: E731
    shapes = (W(r), W(r), B(r), W(r, 10, 4), B(r, 10, 4), B(r, 10), W(r, 5), B(r, 5))
    b, prv, is_na, tor, _, tok, rng, rok = _call(
        "tmol_na_rotamer_topology", args, shapes, attrs=_ffi_attrs()
    )
    params = (b, is_na, tor, tok, rng, rok, prv, *tabs.parameters)
    return params, tuple(tabs.attributes.items()), poses


@partial(_jit, static_argnames=("attributes", "backward"))
def _eval_na(coords, parameters, weights=None, *, attributes, backward=False):
    out = _S(coords.shape if backward else (2, parameters[0].shape[0]), coords.dtype)
    ops = _score_ops(coords, parameters, weights, backward)
    return _ffi.stage(ops, "tmol_rotamer_na_torsion", out, backward, **dict(attributes))


def sparse_na_torsion_scores(coords, state):
    params, attrs, poses = state
    return coordinate_vjp(
        coords, params, partial(_eval_na, attributes=attrs)
    ), _diagonal_indices(poses)


def _prepare_constraints(pose, rotamers, term):
    cs = pose.constraint_set or ConstraintSet.create_empty(
        pose.n_poses, device=pose.device
    )
    if not isinstance(cs, ConstraintSet):
        raise TypeError("sparse constraints require a JAX ConstraintSet")
    prepare_geometric_constraint_groups(pose, cs, rotamers=rotamers)
    blks = (cs.constraint_num_unique_blocks, cs.constraint_unique_blocks)
    lay = (rotamers.coord_offset_for_rot, *_rot_counts(rotamers))
    _, srcs, atoms, inds = _cands(
        4, (cs.constraint_atoms, *blks, *lay, rotamers.group_for_block), n_outputs=4
    )
    fns = np.asarray(cs.constraint_function_inds)[np.asarray(srcs)]
    grps = tuple(
        (fn, jnp.asarray(np.flatnonzero(fns == i), jnp.int32, device=pose.device))
        for i, fn in enumerate(cs.constraint_functions)
        if np.any(fns == i)
    )
    return (grps, srcs, atoms, cs.constraint_params), inds.T


def sparse_constraint_scores(coords, state, parameters=None):
    (grps, srcs, atoms, stored), inds = state
    p = stored if parameters is None else parameters
    if p.shape != stored.shape:
        raise ValueError("constraint parameters must retain the prepared shape")
    vals = jnp.zeros(srcs.shape, coords.dtype)
    for fn, rows in grps:
        vals = vals.at[rows].set(
            constraint_scores(
                fn, coords[atoms[rows]], p[srcs[rows]].astype(coords.dtype)
            )
        )
    return vals[None, :], inds


def _residue_state(values, types, poses, device):
    diag = _diagonal_indices(np.asarray(poses), np)
    return jax.device_put((values[None, np.asarray(types)], diag), device)


def _residue_values(coords, state):
    return state[0].astype(coords.dtype), state[1]


# Only the adapter functions are local. Channel order and spatial eligibility
# come from the same term and plan as whole-pose scoring.
def _prepare_rotamer_term(pose, rot, term, fixed_pose, fused, w_fused, mov, bcands):
    gpu = pose.device.platform == "gpu"
    if term._native and term._native.pair_layout:
        if w_fused is not None:
            s = _T.prepare_nonbonded(pose, fused, rotamers=rot)
            st = _SparseScore.fused(
                s.parameters, jnp.asarray(w_fused, pose.coords.dtype), s.reach, gpu
            )
        else:
            p, r = term._pair_parameters(pose, rot)
            st = _SparseScore.pair(term, p, r, rot.first_rot_block_type.shape, gpu)
        return _sparse_values, st, bcands
    fam = term._execution_family
    if fam in ("bonded", "connection", "backbone_torsion", "dunbrack"):
        # Only fixed block pairs use the current pose identities.
        # Packing may introduce a different residue at any site.
        kw = {}
        if fam in ("bonded", "connection"):
            kw["include_empty"] = not fixed_pose
        elif fam == "dunbrack":
            kw["additional_block_types"] = (rot.block_type_ind_for_rot,)
        tabs = term.setup_for_pose_stack(pose, **kw)
        if not tabs:
            return None, None, bcands
        params = tabs[3:] if fam == "connection" else tabs.parameters[3:]
        return _bind_native_rotamer_term(
            rot, term, fam, params, gpu, rot.coords, bcands, mov
        )
    if fam == "na_torsion":
        return sparse_na_torsion_scores, _prepare_na_torsion(pose, rot, term), bcands
    if fam == "constraint":
        return sparse_constraint_scores, _prepare_constraints(pose, rot, term), bcands
    vals = term.block_type_values(pose.packed_block_types)
    st = _residue_state(vals, rot.block_type_ind_for_rot, rot.pose_for_rot, pose.device)
    return _residue_values, st, bcands


def _cached_diag(poses, cache):
    if cache is not None and "idx" in cache:
        return cache["idx"]
    inds = jax.device_put(_diagonal_indices(np.asarray(poses), np), poses.device)
    if cache is not None:
        cache["idx"] = inds
    return inds


def _eval_entry_raw_eager(coords, evaluate, state, cand=None, diag_cache=None):
    if evaluate is sparse_bonded_scores:
        state, cand = state
    if isinstance(state, _SparseScore):
        return state.eager(coords, cand), cand
    if evaluate is sparse_dunbrack_scores:
        params, poses, precise = state
        inds = _cached_diag(poses, diag_cache)
        if not params:
            return jnp.zeros((3, poses.shape[0]), coords.dtype), inds
        t, ws = _dunbrack_target_ws(coords, params, precise)
        scr = (_nat._workspace_spec(ws[0]), _ffi.i32_shape(3, params[0].shape[0]))
        ch, attrs = 3, _ffi_attrs()
    elif evaluate is sparse_na_torsion_scores:
        params, items, poses = state
        t, ch, scr, attrs = "tmol_rotamer_na_torsion", 2, (), _ffi_attrs(**dict(items))
        inds = _cached_diag(poses, diag_cache)
    else:
        return evaluate(coords, state)
    ops = (coords, *_nat.cast_float_params(params, coords.dtype))
    out = _S((ch, params[0].shape[0]), coords.dtype)
    return _call(t, ops, out, scratch=scr, attrs=attrs), inds


@partial(_jit, static_argnames=("evaluate",))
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
        s = self.state
        if isinstance(s, tuple) and len(s) == 2 and hasattr(s[1], "shape"):
            return s[1]
        return None

    def combine(self, values, accum=None):
        lanes = range(len(self.channels))
        return _dl.dlpack_combine_channels(values, lanes, self.weights, accum=accum)

    def execution(self, paged):
        c = 0 if paged and self.candidate is not None else self.candidate
        return self.channels, self.evaluate, c


def _bind_entries(terms, shared):
    """Use one neighbor search on GPU or for a fixed pose, one per reach otherwise."""
    entries, reaches = [], {}
    for ch, w, ev, st in terms:
        slot = None
        if ev is _sparse_values:
            slot = reaches.setdefault(st.reach, 0 if shared else len(reaches))
        entries.append(_ScoreEntry(ch, w, ev, st, slot))
    return tuple(entries), (max(reaches),) if shared and reaches else tuple(reaches)


def _weighted_entries(x, entries, candidates, diag_cache):
    vals_list, inds_list, merged = [], [], {}
    for e in entries:
        cand = None if e.candidate is None else candidates[e.candidate]
        vals, ids = _eval_entry_raw_eager(x, e.evaluate, e.state, cand, diag_cache)
        if (idx := merged.get(id(ids))) is None:
            merged[id(ids)] = len(vals_list)
            vals_list.append(e.combine(vals))
            inds_list.append(ids)
        else:
            vals_list[idx] = e.combine(vals, vals_list[idx])
        del vals  # Release the raw channels before allocating the next term.
    if not vals_list:
        return _empty_entries(x)
    if len(vals_list) == 1:
        return vals_list[0], inds_list[0]
    return _dl.dlpack_stream_ig(8, (*vals_list, *inds_list), n_outputs=2)


def _empty_entries(coords, channels=None):
    """Use empty input slices so JAX retains the device when there are no pairs."""
    e = coords[:0]
    shp = (0,) if channels is None else (len(channels), 0)
    return e.reshape(shp), e.T.astype(jnp.int32)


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
        entries, bonded_cands = [], None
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
                if fused and term is fused[1]:
                    continue
                prov, w_fused = tuple(term.score_types_provided()), None
                if fused and term is fused[0]:
                    w_fused = tuple(map(score_function.get_weight, _PAIR_TYPES))
                    prov, w = prov[:1], (1.0,)
                else:
                    w = tuple(map(score_function.get_weight, prov))
                    if not any(w):
                        continue
                has_mov = movable_blocks is not None and term.takes_movable_blocks()
                mov = (movable_blocks,) if has_mov else ()
                ev, st, bonded_cands = _prepare_rotamer_term(
                    pose, rotamers, term, fixed_pose, fused, w_fused, mov, bonded_cands
                )
                if st is not None:
                    entries.append((prov, w, ev, st))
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
        if coords.shape != self.shape or not _dl.dlpack_all_finite(coords):
            raise ValueError(f"expected finite coordinates with shape {self.shape}")
        if coords.device != self.rotamers.device:
            raise ValueError("coordinates and conformers must be on the same device")

    def prepare(self, coords):
        self._validate_coordinates(coords)
        cached = getattr(self, "_cached_candidates", None)
        self._cached_candidates = None
        if cached is not None and cached[0] is coords:
            cands = cached[1]
        else:
            cands = (
                _full_candidates(self, coords, self._reaches) if self._reaches else ()
            )
        # Keep device weights lazy for eager packing.
        opts = dict(candidates=cands, expected_shape=self.shape)
        has_c = any(e.evaluate is sparse_constraint_scores for e in self.entries)
        if self.sum_terms and self.apply_weights and not has_c:

            def run(x):
                if isinstance(x, jax.core.Tracer):
                    # A cold cached_property would retain traced device weights.
                    comp = vars(self).get("_compiled_full")
                    ev, arrs = comp or self._compiled_evaluator(self.entries)
                    return ev(x, arrays=arrs, **opts)
                _check_score_input(x, self.shape)
                return _weighted_entries(x, self.entries, cands, self._diag_cache)

            return run
        return partial(self._evaluate, arrays=self._arrays, **opts)

    def _compiled_evaluator(self, entries, *, paged=False):
        # Eager packing consumes host weights. Only compiled weighted calls
        # need a device copy, and unweighted block pairs need none.
        w = (None,) * len(entries)
        if self.apply_weights:
            host_w = tuple(np.asarray(e.weights, self._weight_dtype) for e in entries)
            w = jax.device_put(host_w, self.rotamers.device)
        arrs, tree, pos, tmpl = split_pytree_operands(
            (tuple(e.state for e in entries), w)
        )
        fn = _compiled_page_execution if paged else _compiled_rotamer_execution
        ex = tuple(e.execution(paged) for e in entries)
        lay = (self.score_types, tree, tmpl, pos)
        return fn(ex, *lay, self.sum_terms, self._merge_pairs), arrs

    @cached_property
    def _packing_executions(self):
        return tuple(self._compiled_evaluator((e,), paged=True) for e in self.entries)

    def _eval_paged(self, idx_e, coords, cand=None):
        ev, arrs = self._packing_executions[idx_e]
        return ev(coords, arrs, (cand,))

    def _precompute_lk_waters(self, coords, spatial_groups):
        states = (e.state for g in spatial_groups.values() for _, e in g)
        if (st := next((s for s in states if s.uses_waters), None)) is None:
            return None
        empty = jax.device_put(np.zeros((3, 0), np.int32), coords.device)
        out, scr = _S((coords.shape[0], 4, 3), coords.dtype), (_S((0,), np.uint8),)
        attrs = _ffi_attrs(2, reach=float(st.reach))
        return _call(
            st.target, st._operands(coords, empty), out, scratch=scr, attrs=attrs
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
        for sz in (block_pair_window, score_window):
            if isinstance(sz, bool) or not isinstance(sz, (int, np.integer)) or sz < 1:
                raise ValueError("packing page sizes must be positive integers")
        if self.rotamers.correlated_groups:
            raise ValueError("correlated packing requires the complete score table")
        count = block_pair_count(*self.rotamers.n_rots_for_block.shape)
        eager_dl, spatial, seen = self.sum_terms and self.apply_weights, {}, set()
        empty = (
            jnp.empty(0, coords.dtype, device=coords.device) if topology_only else None
        )
        for idx_e, e in enumerate(self.entries):
            if e.candidate is not None:
                spatial.setdefault(self._reaches[e.candidate], []).append((idx_e, e))
                continue
            if topology_only:
                if e.channels[0] in _ONE_BODY_TYPES:
                    continue
                if (inds := e.indices) is None:
                    ev, arrs = self._packing_executions[idx_e]
                    inds = _packing_entry_indices(ev, coords, arrs)
                if deduplicate_topology and id(inds) in seen:
                    continue
                seen.add(id(inds))
                vals = empty
            elif eager_dl and e.evaluate is not sparse_constraint_scores:
                raw, inds = _eval_entry_raw_eager(
                    coords, e.evaluate, e.state, diag_cache=self._diag_cache
                )
                vals = e.combine(raw)
                del raw
            else:
                vals, inds = self._eval_paged(idx_e, coords)
            for start, sz in packing_windows(inds.shape[1], score_window):
                sl = slice(start, start + sz)
                yield vals if topology_only else vals[..., sl], inds[:, sl]
            del vals, inds
        if spatial:
            win = count, block_pair_window, score_window
            yield from self._iter_spatial_pages(
                coords, spatial, win, spheres_cache, topology_only, deduplicate_topology
            )

    def _iter_spatial_pages(self, coords, spatial, win, spheres, topo_only, dedup):
        count, bp_win, sc_win = win
        eager_dl = self.sum_terms and self.apply_weights
        if spheres is None:
            spheres = precompute_rotamer_spheres(
                self.rotamers, self.packed_block_types, coords=coords
            )
        sp_iter = ((max(spatial), (None,)),) if topo_only and dedup else spatial.items()
        empty = jnp.empty(0, coords.dtype, device=coords.device) if topo_only else None
        waters = None
        if eager_dl and not topo_only:
            waters = self._precompute_lk_waters(coords, spatial)
        for reach, group in sp_iter:
            for begin, sz in packing_windows(count, bp_win):
                inds = _candidate_groups(
                    self.rotamers, (reach,), *spheres, begin=begin, count=sz
                )[0]
                for start, psz in packing_windows(inds.shape[1], sc_win):
                    # Keep variable-size slices out of the XLA compilation cache.
                    page = inds
                    if psz < inds.shape[1]:
                        page = _cands(5, (inds,), n_outputs=1, iattrs=(start, psz))[0]
                    if topo_only:
                        for _ in range(1 if self.sum_terms else len(group)):
                            yield empty, page
                    elif eager_dl or (self.sum_terms and len(group) > 1):
                        total = None
                        for idx_e, e in group:
                            if eager_dl:
                                vals = e.state.eager(coords, page, waters)
                                total = e.combine(vals, total)
                            else:
                                vals = self._eval_paged(idx_e, coords, page)[0]
                                total = vals if total is None else total + vals
                            del vals
                        yield total, page
                        del total
                    else:
                        for idx_e, _ in group:
                            yield self._eval_paged(idx_e, coords, page)
                    del page
                del inds

    def __call__(self, coords):
        return self.prepare(coords)(coords)


def _check_score_input(x, expected_shape):
    ok_shape = expected_shape is None or x.shape == expected_shape
    if not ok_shape or x.dtype not in (jnp.float32, jnp.float64):
        raise ValueError(f"expected float32/64 coordinates with shape {expected_shape}")


@lru_cache(maxsize=8)
def _compiled_rotamer_execution(
    entries, channels, tree, template, positions, sum_terms, merge_pairs
):
    @partial(_jit, static_argnames=("expected_shape",))
    def score(x, arrays, candidates, expected_shape=None):
        _check_score_input(x, expected_shape)
        states, e_weights = restore_pytree_operands(tree, positions, template, arrays)
        all_v, all_i, merged = [], [], {}
        for (prov, ev, cand), st, w in zip(entries, states, e_weights):
            ids = None if cand is None else candidates[cand]
            vals, ids = ev(x, st) if ids is None else (ev(x, st, ids), ids)
            if w is not None:
                vals *= w.astype(x.dtype)[:, None]
            # Fixed-pose terms with identical pair indices write disjoint
            # score channels. Keep a single set of rows for those pairs.
            if (slot := merged.get(id(ids))) is None:
                slot = len(all_i)
                if merge_pairs:
                    merged[id(ids)] = slot
                all_i.append(ids)
                init = (
                    0
                    if sum_terms
                    else jnp.zeros((len(channels), vals.shape[1]), x.dtype)
                )
                all_v.append(init)
            if sum_terms:
                all_v[slot] += vals.sum(axis=0)
            else:
                lanes = jnp.asarray([channels.index(st) for st in prov])
                all_v[slot] = all_v[slot].at[lanes].set(vals, unique_indices=True)
        if not any(v.shape[-1] for v in all_v):
            return _empty_entries(x, None if sum_terms else channels)
        return jnp.concatenate(all_v, axis=-1), jnp.concatenate(all_i, axis=1)

    return score


_compiled_page_execution = lru_cache(maxsize=128)(
    _compiled_rotamer_execution.__wrapped__
)
