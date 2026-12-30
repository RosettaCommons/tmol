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
_rot_id = attrgetter("pose_for_rot", "block_ind_for_rot", "block_type_ind_for_rot")
_NA_SPEC = ((1,), (1,), (0,), (1, 10, 4), (0, 10, 4), (0, 10), (1, 5), (0, 5))
_I32_MAX = np.iinfo(np.int32).max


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
            msg = "conformer group indices disagree with declared correspondence"
            raise ValueError(msg)
        object.__setattr__(rotamers, "_validated_correspondence", srcs)


def _rotamer_spheres(coords, rotamers, n_atoms):
    head = (coords, rotamers.coord_offset_for_rot, rotamers.block_type_ind_for_rot)
    return _cands(0, (*head, n_atoms, *_rot_counts(rotamers)), n_outputs=2)


def precompute_rotamer_spheres(rotamers, packed_block_types, coords=None):
    ctx = rotamers.context
    if ctx is None or ctx.packed_block_types is not packed_block_types:
        raise ValueError("conformers belong to a different packed atom layout")
    coords = rotamers.coords if coords is None else coords
    if isinstance(coords, jax.core.Tracer):
        raise TypeError("dynamic candidate pairs must be prepared outside jit/vmap")
    return _rotamer_spheres(coords, rotamers, packed_block_types.n_atoms)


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
    r, pbt = scorer.rotamers, scorer.packed_block_types
    with jax.default_device(r.device):
        return nonbonded_candidate_groups(r, pbt, reaches=reaches, coords=coords)


def _candidate_groups(rotamers, reaches, spheres, sites, begin=0, count=None):
    if isinstance(spheres, jax.core.Tracer):
        raise TypeError("dynamic candidate pairs must be prepared outside jit/vmap")
    n = block_pair_count(*rotamers.first_rot_block_type.shape)
    count = n - begin if count is None else count
    if not 0 <= begin <= n or not 0 <= count <= n - begin:
        raise ValueError("invalid conformer candidate window")
    if not (reaches := tuple(float(r) for r in reaches)):
        return ()
    lay = (rotamers.first_rot_block_type, *_rot_counts(rotamers))
    args = (sites, *lay, spheres, rotamers.group_for_block)
    win = (int(begin), int(count), len(reaches))
    return _cands(1, args, n_outputs=len(reaches), iattrs=win, fattrs=reaches)


@partial(_jit, static_argnames=("spec", "backward"))
def _evaluate(coords, parameters, weights=None, *, spec, backward=False):
    target, channels, attrs, workspace, mode = spec
    is_dun = mode == "dunbrack"
    ops = (coords, *parameters, *((weights,) if backward else ()))
    n = parameters[-1].shape[1] if mode == "pair" else parameters[0].shape[0]
    bshp = (3, *coords.shape) if is_dun else coords.shape
    out = _S(bshp if backward else (channels, n), coords.dtype)
    extra = () if workspace is None else (_nat._workspace_spec(workspace[backward]),)
    if is_dun:
        extra += (_S((3, 0 if backward else n), jnp.int32),)
    outs = (out, *extra) if extra else out
    res = _ffi.stage(ops, target, outs, backward, **dict(attrs))
    val = res[0] if extra else res
    return val.sum(axis=0) if backward and is_dun else val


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
        w, p = sp.family == "lk_ball", gpu and sp.charged
        t, n = term._rotamer_target, len(term.score_types())
        return cls(t, n, params, reach, bshp, w, p)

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
    spec = (t, state.channels, (("reach", np.float64(state.reach)),), ws, "pair")
    ev = partial(_evaluate, spec=spec)
    return coordinate_vjp(coords, (*state.parameters, indices), ev)


def _bind_native_rotamer_term(
    rot, term, fam, params, gpu, coords=None, bcands=None, mov=()
):
    if fam == "dunbrack":
        if params:
            params = (*rotamer_head(rot), *params, *_rot_id(rot), *mov)
        st = RotamerDunbrackState(params, rot.pose_for_rot, gpu)
        return sparse_dunbrack_scores, st, bcands
    cnts, offs = _rot_counts(rot)
    types, grps = rot.block_type_ind_for_rot, rot.group_for_block
    nch, opts = len(term.score_types()), {}
    if fam == "connection":
        par = (*rotamer_head(rot), *params, *_rot_sites(rot), types, cnts)
        cpar, n_rot = _nat.cast_float_params(par, coords.dtype), par[0].shape[0]
        tgt, wshp = f"tmol_{term._term_key}_rotamer_topology", _ffi.wide_shape(n_rot)
        cc = _call(tgt, (coords, *cpar, grps), wshp, attrs=_ffi_attrs())
        host = _ffi.read_i64(cc).reshape(-1)
        tot, big = int(host.sum()), int(host.max(initial=0))
        ext = n_rot * big
        if max(tot, big, ext) > _I32_MAX:
            msg = "connection candidate dispatch exceeds native int32 capacity"
            raise OverflowError(msg)
        c_offs = jax.device_put(
            _ffi.encode_i64(np.cumsum(host, dtype=np.int64) - host), coords.device
        )
        shps = (_ffi.i32_shape(3, tot), _ffi.i32_shape(term._native.identities, tot))
        attrs = _ffi_attrs(1, extent=big, width=ext)
        inds, ids = _call(tgt, (coords, *cpar, cc, c_offs, grps), shps, attrs=attrs)
        args = (*par, ids, *mov)
        opts = {"always_gradient": term._native.always_gradient}
    elif fam == "bonded":
        if bcands is None:
            if isinstance(coords, jax.core.Tracer):
                msg = "dynamic connected candidates must be prepared outside jit"
                raise TypeError(msg)
            conns = params[0]
            if len(rot.block_ind_for_rot) * (conns.shape[2] + 1) >= _I32_MAX:
                raise OverflowError("connected conformer count exceeds native capacity")
            c_in = (*_rot_sites(rot), types, cnts, grps, conns, offs)
            bcands = _cands(2, c_in, n_outputs=2)
        owners, inds = bcands
        head = (rot.coord_offset_for_rot, *_rot_sites(rot))
        args = (*head, *params, types, owners, *mov)
    else:
        lay = (cnts, rot.first_rot_block_type, params[0], params[5], offs, grps)
        _, inds = _cands(3, lay, n_outputs=2)
        args = (*rotamer_head(rot), *params, rot.block_ind_for_rot, types, grps, *mov)
        opts = {"precise_gradient": gpu}
    st = _SparseScore(term._rotamer_target, nch, args, **opts)
    return sparse_bonded_scores, (st, inds), bcands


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


def _diagonal_indices(poses, xp=jnp):
    rot = xp.arange(poses.shape[0], dtype=xp.int32)
    return xp.stack((poses, rot, rot))


def sparse_dunbrack_scores(coords, state):
    params, poses, precise = state
    inds = _diagonal_indices(poses)
    if not params:
        return jnp.zeros_like(coords, shape=(3, poses.shape[0])), inds
    t, ws = _dunbrack_target_ws(coords, params, precise)
    ev = partial(_evaluate, spec=(t, 3, (), ws, "dunbrack"))
    return coordinate_vjp(coords, params, ev), inds


def _prepare_na_torsion(pose, rotamers, term):
    meta, tabs = _T.na_packed_state(pose.packed_block_types, term.param_db, pose.device)
    poses, blks, types = _rot_id(rotamers)
    head = (types, poses, blks, *rotamer_head(rotamers), pose.inter_residue_connections)
    r = types.shape[0]
    shps = tuple(
        _ffi.wide_shape(r, *s) if w else _S((r, *s), np.bool_) for w, *s in _NA_SPEC
    )
    b, prv, is_na, tor, _, tok, rng, rok = _call(
        "tmol_na_rotamer_topology", (*head, *meta), shps, attrs=_ffi_attrs()
    )
    par = (b, is_na, tor, tok, rng, rok, prv, *tabs.parameters)
    return par, tuple(tabs.attributes.items()), poses


def sparse_na_torsion_scores(coords, state):
    params, attrs, poses = state
    ev = partial(_evaluate, spec=("tmol_rotamer_na_torsion", 2, attrs, None, "diag"))
    return coordinate_vjp(coords, params, ev), _diagonal_indices(poses)


def sparse_constraint_scores(coords, state, parameters=None):
    (grps, srcs, atoms, stored), inds = state
    p = stored if parameters is None else parameters
    if p.shape != stored.shape:
        raise ValueError("constraint parameters must retain the prepared shape")
    vals = jnp.zeros(srcs.shape, coords.dtype)
    for fn, rows in grps:
        scored = constraint_scores(
            fn, coords[atoms[rows]], p[srcs[rows]].astype(coords.dtype)
        )
        vals = vals.at[rows].set(scored)
    return vals[None, :], inds


def _residue_state(values, types, poses, device):
    diag = _diagonal_indices(np.asarray(poses), np)
    return jax.device_put((values[None, np.asarray(types)], diag), device)


def _residue_values(coords, state):
    return state[0].astype(coords.dtype), state[1]


def _prepare_rotamer_term(pose, rot, term, fixed_pose, fused, w_fused, mov, bcands):
    gpu = pose.device.platform == "gpu"
    if term._native and term._native.pair_layout:
        if w_fused is not None:
            s = _T.prepare_nonbonded(pose, fused, rotamers=rot)
            w = jnp.asarray(w_fused, pose.coords.dtype)
            st = _SparseScore.fused(s.parameters, w, s.reach, gpu)
        else:
            p, r = term._pair_parameters(pose, rot)
            st = _SparseScore.pair(term, p, r, rot.first_rot_block_type.shape, gpu)
        return _sparse_values, st, bcands
    fam = term._execution_family
    if fam in ("bonded", "connection", "backbone_torsion", "dunbrack"):
        kw = {}
        if fam in ("bonded", "connection"):
            kw["include_empty"] = not fixed_pose
        elif fam == "dunbrack":
            kw["additional_block_types"] = (rot.block_type_ind_for_rot,)
        if not (tabs := term.setup_for_pose_stack(pose, **kw)):
            return None, None, bcands
        par = tabs[3:] if fam == "connection" else tabs.parameters[3:]
        args = (rot, term, fam, par, gpu, rot.coords, bcands, mov)
        return _bind_native_rotamer_term(*args)
    if fam == "na_torsion":
        return sparse_na_torsion_scores, _prepare_na_torsion(pose, rot, term), bcands
    if fam == "constraint":
        cs = pose.constraint_set or ConstraintSet.create_empty(
            pose.n_poses, device=pose.device
        )
        if not isinstance(cs, ConstraintSet):
            raise TypeError("sparse constraints require a JAX ConstraintSet")
        prepare_geometric_constraint_groups(pose, cs, rotamers=rot)
        blks = (cs.constraint_num_unique_blocks, cs.constraint_unique_blocks)
        lay = (rot.coord_offset_for_rot, *_rot_counts(rot))
        args = (cs.constraint_atoms, *blks, *lay, rot.group_for_block)
        _, srcs, atoms, inds = _cands(4, args, n_outputs=4)
        fns = np.asarray(cs.constraint_function_inds)[np.asarray(srcs)]
        dev = pose.device
        grps = tuple(
            (fn, jnp.asarray(np.flatnonzero(fns == i), jnp.int32, device=dev))
            for i, fn in enumerate(cs.constraint_functions)
            if np.any(fns == i)
        )
        st = ((grps, srcs, atoms, cs.constraint_params), inds.T)
        return sparse_constraint_scores, st, bcands
    vals = term.block_type_values(pose.packed_block_types)
    st = _residue_state(vals, rot.block_type_ind_for_rot, rot.pose_for_rot, pose.device)
    return _residue_values, st, bcands


def _eval_entry_raw_eager(coords, evaluate, state, cand=None, diag_cache=None):
    if evaluate is sparse_bonded_scores:
        state, cand = state
    if isinstance(state, _SparseScore):
        return state.eager(coords, cand), cand
    if evaluate not in (sparse_dunbrack_scores, sparse_na_torsion_scores):
        return evaluate(coords, state)
    is_dun = evaluate is sparse_dunbrack_scores
    poses = state[1] if is_dun else state[2]
    inds = None if diag_cache is None else diag_cache.get("idx")
    if inds is None:
        inds = jax.device_put(_diagonal_indices(np.asarray(poses), np), poses.device)
        if diag_cache is not None:
            diag_cache["idx"] = inds
    if is_dun:
        params, _, precise = state
        if not params:
            return jnp.zeros((3, poses.shape[0]), coords.dtype), inds
        t, ws = _dunbrack_target_ws(coords, params, precise)
        scr = (_nat._workspace_spec(ws[0]), _ffi.i32_shape(3, params[0].shape[0]))
        ch, attrs = 3, _ffi_attrs()
    else:
        params, items, _ = state
        t, ch, scr, attrs = "tmol_rotamer_na_torsion", 2, (), _ffi_attrs(**dict(items))
    ops = (coords, *_nat.cast_float_params(params, coords.dtype))
    out = _S((ch, params[0].shape[0]), coords.dtype)
    return _call(t, ops, out, scratch=scr, attrs=attrs), inds


_packing_entry_indices = _jit(
    lambda ev, arrs, coords: ev(coords, arrs, (None,))[1], static_argnames=("ev",)
)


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
        ok = isinstance(s, tuple) and len(s) == 2 and hasattr(s[1], "shape")
        return s[1] if ok else None

    def combine(self, values, accum=None):
        lanes = range(len(self.channels))
        return _dl.dlpack_combine_channels(values, lanes, self.weights, accum=accum)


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
        entries, bcands = [], None
        shared = fixed_pose or pose.device.platform == "gpu"
        self._merge_pairs = fixed_pose or sum_terms
        fused = ()
        if sum_terms and apply_weights:
            fused = score_function._fused_nonbonded_terms()
        with jax.default_device(pose.device):
            for term in score_function.configured_terms():
                if not term._is_stock:
                    msg = "Block-pair and rotamer scoring require registered terms."
                    hint = f"Use whole-pose scoring for {type(term).__name__}."
                    raise ValueError(f"{msg} {hint}")
                if fused and term is fused[1]:
                    continue
                prov, w_fused = tuple(term.score_types_provided()), None
                if fused and term is fused[0]:
                    w_fused = tuple(map(score_function.get_weight, _PAIR_TYPES))
                    prov, w = prov[:1], (1.0,)
                elif not any(w := tuple(map(score_function.get_weight, prov))):
                    continue
                has_m = movable_blocks is not None and term.takes_movable_blocks()
                mov = (movable_blocks,) if has_m else ()
                args = (pose, rotamers, term, fixed_pose, fused, w_fused, mov, bcands)
                ev, st, bcands = _prepare_rotamer_term(*args)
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
        elif self._reaches:
            cands = _full_candidates(self, coords, self._reaches)
        else:
            cands = ()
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
        w = (None,) * len(entries)
        if self.apply_weights:
            host_w = tuple(np.asarray(e.weights, self._weight_dtype) for e in entries)
            w = jax.device_put(host_w, self.rotamers.device)
        states = tuple(e.state for e in entries)
        arrs, tree, pos, tmpl = split_pytree_operands((states, w))
        fn = _compiled_page_execution if paged else _compiled_rotamer_execution
        ex = tuple(
            (
                e.channels,
                e.evaluate,
                0 if paged and e.candidate is not None else e.candidate,
            )
            for e in entries
        )
        m = (self.score_types, tree, tmpl, pos, self.sum_terms, self._merge_pairs)
        return fn(ex, *m), arrs

    @cached_property
    def _packing_executions(self):
        return tuple(self._compiled_evaluator((e,), paged=True) for e in self.entries)

    def _eval_paged(self, idx_e, coords, cand=None):
        ev, arrs = self._packing_executions[idx_e]
        return ev(coords, arrs, (cand,))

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
        empty = None
        if topology_only:
            empty = jnp.empty(0, coords.dtype, device=coords.device)
        for idx_e, e in enumerate(self.entries):
            if e.candidate is not None:
                spatial.setdefault(self._reaches[e.candidate], []).append((idx_e, e))
                continue
            if topology_only:
                if e.channels[0] in _ONE_BODY_TYPES:
                    continue
                if (inds := e.indices) is None:
                    ex = self._packing_executions[idx_e]
                    inds = _packing_entry_indices(*ex, coords)
                if deduplicate_topology and id(inds) in seen:
                    continue
                seen.add(id(inds))
                vals = empty
            elif eager_dl and e.evaluate is not sparse_constraint_scores:
                args = (coords, e.evaluate, e.state, None, self._diag_cache)
                raw, inds = _eval_entry_raw_eager(*args)
                vals = e.combine(raw)
                del raw
            else:
                vals, inds = self._eval_paged(idx_e, coords)
            for start, sz in packing_windows(inds.shape[1], score_window):
                sl = slice(start, start + sz)
                yield vals if topology_only else vals[..., sl], inds[:, sl]
            del vals, inds
        if spatial:
            win = (count, block_pair_window, score_window)
            sp_args = (coords, spatial, win, spheres_cache, empty, deduplicate_topology)
            yield from self._iter_spatial_pages(*sp_args)

    def _iter_spatial_pages(self, coords, spatial, win, spheres, empty, dedup):
        count, bp_win, sc_win = win
        topo_only, eager_dl = empty is not None, self.sum_terms and self.apply_weights
        if spheres is None:
            r, pbt = self.rotamers, self.packed_block_types
            spheres = precompute_rotamer_spheres(r, pbt, coords)
        sp, st = spheres
        sp_iter = ((max(spatial), (None,)),) if topo_only and dedup else spatial.items()
        waters = None
        if eager_dl and not topo_only:
            states = (e.state for g in spatial.values() for _, e in g)
            if (wst := next((s for s in states if s.uses_waters), None)) is not None:
                z = jax.device_put(np.zeros((3, 0), np.int32), coords.device)
                out = _S((coords.shape[0], 4, 3), coords.dtype)
                scr = (_S((0,), np.uint8),)
                attrs = _ffi_attrs(2, reach=float(wst.reach))
                waters = _call(
                    wst.target,
                    wst._operands(coords, z),
                    out,
                    scratch=scr,
                    attrs=attrs,
                )
        for reach, group in sp_iter:
            for begin, sz in packing_windows(count, bp_win):
                (inds,) = _candidate_groups(self.rotamers, (reach,), sp, st, begin, sz)
                for start, psz in packing_windows(inds.shape[1], sc_win):
                    # Keep variable-size slices out of the XLA compilation cache.
                    if psz == inds.shape[1]:
                        page = inds
                    else:
                        page = _cands(5, (inds,), n_outputs=1, iattrs=(start, psz))[0]
                    if topo_only:
                        for _ in range(1 if self.sum_terms else len(group)):
                            yield empty, page
                    elif eager_dl or self.sum_terms:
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
def _compiled_rotamer_execution(entries, channels, tree, tmpl, pos, sum_terms, merge):
    @partial(_jit, static_argnames=("expected_shape",))
    def score(x, arrays, candidates, expected_shape=None):
        _check_score_input(x, expected_shape)
        states, e_weights = restore_pytree_operands(tree, pos, tmpl, arrays)
        all_v, all_i, merged = [], [], {}
        for (prov, ev, cand), st, w in zip(entries, states, e_weights):
            ids = None if cand is None else candidates[cand]
            vals, ids = ev(x, st) if ids is None else (ev(x, st, ids), ids)
            if w is not None:
                vals *= w.astype(x.dtype)[:, None]
            if (slot := merged.get(id(ids))) is None:
                slot = len(all_i)
                if merge:
                    merged[id(ids)] = slot
                all_i.append(ids)
                shp = (len(channels), vals.shape[1])
                all_v.append(0 if sum_terms else jnp.zeros(shp, x.dtype))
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
