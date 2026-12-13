"""Weighted energy terms and explicitly rendered, reusable JAX scorers."""

from __future__ import annotations

import copy
import importlib
import math

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.scoring.channels import (
    FUSED_PAIR_CHANNEL_NAMES,
    TERM_CHANNELS,
    TERM_N_BODIES,
    coerce_score_type,
)
from tmol_core.scoring.plan import (
    PLAN_BACKBONE,
    PLAN_CARTBONDED,
    PLAN_DUNBRACK,
    PLAN_GENBONDED,
    PLAN_HAS_ATOM_PATHS,
    PLAN_HAS_DOWNSTREAM,
    PLAN_HAS_MOVABLE,
    PLAN_HAS_OFFSET,
    PLAN_HAS_REF,
    PLAN_HBOND,
    PLAN_LJLK_ELEC,
    PLAN_LK_BALL,
    PLAN_SPEC_BY_KEY,
    PLAN_WEIGHT_NAMES,
)
from tmol_core.scoring.score_function import (
    ScoreTermLifecycle,
    normalized_movable_blocks,
    sorted_score_terms,
)
from tmol_jax._compilation import jit_without_autotuning
from ._execution import WholePoseScorer, render_execution
from .energy_term import EnergyTerm
from .score_types import ScoreType

_PLAN_SCORE_TYPES = tuple(ScoreType[name] for name in PLAN_WEIGHT_NAMES)
_FUSED_PAIR_TYPES = tuple(ScoreType[name] for name in FUSED_PAIR_CHANNEL_NAMES)
_NATIVE_CHANNEL_ORDER = [
    ScoreType[n] for names in TERM_CHANNELS.values() for n in names
]
_CHANNEL_BODIES = {
    ScoreType[n]: TERM_N_BODIES[g] for g, names in TERM_CHANNELS.items() for n in names
}
_STOCK_EXECUTORS: dict = {}

_TERM_FOR_TYPE = {
    ScoreType[st]: (f"tmol_jax.score.{mod}", cls)
    for key, (mod, cls) in {
        "ljlk": ("terms", "LJLKEnergyTerm"),
        "elec": ("terms", "ElecEnergyTerm"),
        "hbond": ("terms", "HBondEnergyTerm"),
        "cartbonded": ("terms", "CartBondedEnergyTerm"),
        "constraint": ("constraint", "ConstraintEnergyTerm"),
        "disulfide": ("terms", "DisulfideEnergyTerm"),
        "backbone_torsion": ("terms", "BackboneTorsionEnergyTerm"),
        "dunbrack": ("terms", "DunbrackEnergyTerm"),
        "lk_ball": ("terms", "LKBallEnergyTerm"),
        "ref": ("terms", "RefEnergyTerm"),
        "genbonded": ("terms", "GenBondedEnergyTerm"),
        "metal": ("terms", "MetalCoordinationEnergyTerm"),
        "na_torsion": ("terms", "NaTorsionEnergyTerm"),
    }.items()
    for st in TERM_CHANNELS[key]
}


@jit_without_autotuning
def _all_finite(x):
    return jnp.isfinite(x).all()


def _provided_channels(term):
    return sorted(term.score_types_provided(), key=_NATIVE_CHANNEL_ORDER.index)


def _term_bodies(term):
    return (
        term.n_bodies()
        if hasattr(term, "n_bodies")
        else _CHANNEL_BODIES[term.score_types_provided()[0]]
    )


def _normalized_movable_blocks(pose_stack, movable_blocks):
    return normalized_movable_blocks(
        pose_stack, movable_blocks, collapse_all_movable=True
    )


def _term_spec_entry(term, eval_fn):
    return (
        eval_fn,
        getattr(
            type(term) if eval_fn is type(term).evaluate else term,
            "weighted_energy",
            None,
        ),
        tuple(term.score_types_provided()),
        term._is_spatial,
        term._supports_movable_blocks,
    )


def _evaluate_whole_pose(coords, prepared, sum_terms, apply_weights, plan):
    (
        term_states,
        pair_state,
        neighbor_topo,
        pair_w,
        chan_w,
        movable_mask,
        frozen_offset,
    ) = prepared
    (
        pose_block_neighbors,
        shared_reach,
        has_fused,
        nonbonded_energy,
        term_specs,
        channels,
        channel_index,
    ) = plan
    shared_neighbors = (
        pose_block_neighbors(coords, neighbor_topo, shared_reach, movable_mask)
        if neighbor_topo is not None
        else None
    )
    energies, weighted_terms, combined = {}, [], set()
    if has_fused:
        if sum_terms and apply_weights:
            weighted_terms.append(
                nonbonded_energy(coords, pair_state, pair_w, neighbors=shared_neighbors)
            )
            combined.update(_FUSED_PAIR_TYPES)
        else:
            energies.update(
                zip(
                    _FUSED_PAIR_TYPES,
                    nonbonded_energy(coords, pair_state, neighbors=shared_neighbors),
                )
            )
    for (evaluate, weighted, provided, is_spatial, is_movable), state in zip(
        term_specs, term_states
    ):
        extra = {}
        if is_spatial and shared_neighbors is not None:
            extra["neighbors"] = shared_neighbors
        if is_movable and movable_mask is not None:
            extra["movable_blocks"] = movable_mask
        if sum_terms and weighted is not None:
            tw = (
                chan_w[np.asarray([channel_index[st] for st in provided])]
                if apply_weights
                else tuple(int(st in channel_index) for st in provided)
            )
            weighted_terms.append(weighted(state, coords, tw, **extra))
            combined.update(provided)
        else:
            energies.update(evaluate(state, coords, **extra))
    selected = tuple(st for st in channels if st not in combined)
    if not selected:
        result = sum(
            weighted_terms,
            jnp.zeros(
                (coords.shape[0],) if sum_terms else (0, coords.shape[0]), coords.dtype
            ),
        )
    else:
        values = jnp.stack([energies[st] for st in selected])
        if apply_weights:
            sel_w = chan_w[np.asarray([channel_index[st] for st in selected])].astype(
                coords.dtype
            )
            values = values * sel_w[:, None]
        result = sum(weighted_terms, values.sum(axis=0)) if sum_terms else values
    if frozen_offset is not None:
        offset = frozen_offset.astype(result.dtype)
        if apply_weights:
            offset = offset * chan_w.astype(result.dtype)[:, None]
        result = result + (offset.sum(axis=0) if sum_terms else offset)
    return result


def _prepare_shared_neighbors(pose_stack, entries, fused_state):
    from tmol_jax.score._native import register
    from tmol_jax.score.terms import _nonbonded_topology, pose_block_neighbors

    reaches = ([fused_state.reach] if fused_state is not None else []) + [
        t._reach(s) for t, s in entries if t._is_spatial
    ]
    with jax.default_device(pose_stack.coords.device):
        topo = _nonbonded_topology(pose_stack)
        n_atoms = jax.device_put(
            pose_stack.packed_block_types.n_atoms, device=pose_stack.coords.device
        )
        topology = (topo[0], topo[2], topo[3], topo[4], n_atoms)
    register("tmol_pose_block_neighbors")
    return float(max(reaches)), topology, pose_block_neighbors


_PLAN_KEYS = tuple(k for k in PLAN_SPEC_BY_KEY if k not in ("ljlk", "elec"))


def _build_whole_pose_plan(  # noqa: C901
    pose_stack, entries, fused_state, mask, device
):
    """Pack eligible stock terms into one multi-stream WholePosePlan descriptor."""
    from tmol_jax.score._native import pose_arguments, whole_pose_plan_energy
    from tmol_jax.score.terms import _nonbonded_topology

    def has_params(s):
        if s is None:
            return False
        p = getattr(s, "parameters", s)
        if p is None:
            return False
        return len(p) > 0 if isinstance(p, (tuple, list)) else True

    by_key, extra = {}, []
    for term, state in entries:
        key = getattr(term, "_term_key", None)
        if key in _PLAN_KEYS:
            by_key[key] = (term, state)
        elif has_params(state):
            extra.append((term, state))

    term_mask, reaches = 0, []
    if fused_state is not None:
        term_mask |= PLAN_LJLK_ELEC
        reaches.append(fused_state.reach)
    if "lk_ball" in by_key:
        term_mask |= PLAN_LK_BALL
        reaches.append(by_key["lk_ball"][1][1])
    if "hbond" in by_key:
        term_mask |= PLAN_HBOND
        reaches.append(by_key["hbond"][0]._reach(by_key["hbond"][1]))
    states = {k: by_key[k][1] if k in by_key else None for k in _PLAN_KEYS[2:]}
    for k, bit in (
        ("cartbonded", PLAN_CARTBONDED),
        ("dunbrack", PLAN_DUNBRACK),
        ("backbone_torsion", PLAN_BACKBONE),
        ("genbonded", PLAN_GENBONDED),
    ):
        if has_params(states[k]):
            term_mask |= bit
    ref_state = states["ref"]

    n_plan = bin(term_mask).count("1")
    ports = int(pose_stack.inter_residue_connections.shape[2])
    if (
        n_plan == 0
        or (n_plan == 1 and ref_state is None)
        or ports > 12
        or ports != int(pose_stack.packed_block_types.max_n_conn)
    ):
        return None

    with jax.default_device(device):
        if term_mask & (PLAN_LJLK_ELEC | PLAN_LK_BALL | PLAN_HBOND):
            topo = _nonbonded_topology(pose_stack)
            near_blocks, bondsep = topo[5], topo[6]
        else:
            offsets, first, bti, _ = pose_arguments(pose_stack)
            poses, blocks = bti.shape
            ports = int(pose_stack.inter_residue_connections.shape[2])
            topo = (
                offsets,
                first,
                jax.device_put(
                    np.tile(np.arange(blocks, dtype=np.int32), poses), device=device
                ),
                jax.device_put(
                    np.repeat(np.arange(poses, dtype=np.int32), blocks), device=device
                ),
                bti,
            )
            near_blocks = jax.device_put(
                np.empty((poses, blocks, 0, 2), np.int32), device=device
            )
            bondsep = jax.device_put(
                np.empty((poses, blocks, 0, ports, ports), np.int8), device=device
            )
        n_atoms = jax.device_put(pose_stack.packed_block_types.n_atoms, device=device)

    header = (
        topo[0],
        topo[1],
        topo[4],
        pose_stack.inter_residue_connections,
        topo[2],
        topo[3],
        near_blocks,
        bondsep,
        n_atoms,
    )
    flags, prefix, suffix, payload = 0, [], [], []
    if mask is not None:
        flags |= PLAN_HAS_MOVABLE
        prefix.append(mask)
    if ref_state is not None:
        flags |= PLAN_HAS_REF
        prefix.append(ref_state)
    if term_mask & (PLAN_CARTBONDED | PLAN_GENBONDED):
        flags |= PLAN_HAS_ATOM_PATHS
        suffix.append(
            (
                states["cartbonded"]
                if (term_mask & PLAN_CARTBONDED)
                else states["genbonded"]
            ).parameters[4]
        )
    if term_mask & (PLAN_DUNBRACK | PLAN_BACKBONE):
        flags |= PLAN_HAS_DOWNSTREAM
        suffix.append(
            (
                states["dunbrack"]
                if (term_mask & PLAN_DUNBRACK)
                else states["backbone_torsion"]
            ).parameters[4]
        )

    if term_mask & PLAN_LJLK_ELEC:
        payload.extend(fused_state.parameters[8:19])
    if term_mask & PLAN_LK_BALL:
        lk_p = by_key["lk_ball"][1][0]
        payload.extend((*lk_p[7:25], *lk_p[27:33]))
    if term_mask & PLAN_HBOND:
        payload.extend(by_key["hbond"][1].parameters[9:27])
    for bit, key, sl in (
        (PLAN_CARTBONDED, "cartbonded", slice(5, 20)),
        (PLAN_DUNBRACK, "dunbrack", slice(5, 35)),
        (PLAN_BACKBONE, "backbone_torsion", slice(5, 15)),
        (PLAN_GENBONDED, "genbonded", slice(5, 18)),
    ):
        if term_mask & bit:
            payload.extend(states[key].parameters[sl])

    return (
        whole_pose_plan_energy,
        header + tuple(prefix),
        tuple(suffix) + tuple(payload),
        term_mask,
        flags,
        float(max(reaches)) if reaches else 0.0,
        device.platform == "gpu",
        tuple(extra),
    )


def _evaluate_whole_pose_plan(coords, prepared, plan_meta):
    (
        plan_w,
        plan_head,
        plan_tail,
        weighted_offset,
        extra_states,
        neighbor_topo,
        chan_w,
        movable_mask,
    ) = prepared
    (
        whole_pose_plan_energy,
        term_mask,
        flags,
        shared_reach,
        precise,
        pose_block_neighbors,
        extra_specs,
        channel_index,
    ) = plan_meta
    params = (
        (*plan_head, weighted_offset, *plan_tail)
        if weighted_offset is not None
        else (*plan_head, *plan_tail)
    )
    run_flags = flags | (PLAN_HAS_OFFSET if weighted_offset is not None else 0)
    result = whole_pose_plan_energy(
        coords,
        plan_w,
        params,
        term_mask=term_mask,
        flags=run_flags,
        shared_reach=shared_reach,
        precise=precise,
    )
    if not extra_specs:
        return result
    shared_neighbors = (
        pose_block_neighbors(coords, neighbor_topo, shared_reach, movable_mask)
        if neighbor_topo is not None and any(s[3] for s in extra_specs)
        else None
    )
    for (evaluate, weighted, provided, is_spatial, is_movable), state in zip(
        extra_specs, extra_states
    ):
        extra_kw = {}
        if is_spatial and shared_neighbors is not None:
            extra_kw["neighbors"] = shared_neighbors
        if is_movable and movable_mask is not None:
            extra_kw["movable_blocks"] = movable_mask
        if weighted is not None:
            tw = chan_w[np.asarray([channel_index[st] for st in provided])]
            result = result + weighted(state, coords, tw, **extra_kw)
        else:
            energies = evaluate(state, coords, **extra_kw)
            for st in provided:
                if st in channel_index:
                    result = result + energies[st] * chan_w[channel_index[st]].astype(
                        coords.dtype
                    )
    return result


class ScoreFunction(ScoreTermLifecycle):
    """Mutable score configuration; render once for repeated coordinate scoring."""

    def __init__(self, param_db=None, *, device=None, weight_dtype=np.float32):
        del device
        if param_db is None:
            from tmol_jax.database import ParameterDatabase

            param_db = ParameterDatabase.get_default()
        self.weight_dtype = np.dtype(weight_dtype)
        if self.weight_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("score weight storage requires float32 or float64")
        if self.weight_dtype == np.dtype(np.float64) and not jax.config.x64_enabled:
            raise RuntimeError("float64 score weights require jax_enable_x64=True")
        self._param_db = param_db
        self._weights, self._options, self._executors = {}, {}, {}
        super().__init__(
            len(ScoreType), score_types=_provided_channels, n_bodies=_term_bodies
        )

    @classmethod
    def from_sfxn_file(
        cls, path, param_db=None, *, device=None, weight_dtype=np.float32
    ):
        from tmol_core.scoring.score_function import (
            apply_score_function_record,
            load_score_function_record,
        )
        from tmol_jax.database import ParameterDatabase

        score = cls(
            ParameterDatabase.get_default() if param_db is None else param_db,
            device=device,
            weight_dtype=weight_dtype,
        )
        return apply_score_function_record(
            score, load_score_function_record(path), ScoreType
        )

    param_db = property(lambda self: self._param_db)
    terms = property(lambda self: list(self.all_terms()))
    weights = property(lambda self: dict(self._weights))

    def clone(self):
        cloned = type(self)(self._param_db, weight_dtype=self.weight_dtype)
        cloned.set_options(self._options)
        for st, w in self._weights.items():
            cloned.set_weight(st, w)
        for term, other in zip(self._term_for_st, cloned._term_for_st):
            if (
                term is not None
                and type(other) is type(term)
                and hasattr(term, "_preparations")
                and hasattr(other, "_preparations")
            ):
                other._preparations._entries.update(term._preparations._entries)
        return cloned

    def set_options(self, options):
        unsupported = set(options) - {"ref_weights", "soft_rep"}
        if unsupported:
            raise NotImplementedError(
                "JAX score options are not implemented: "
                + ", ".join(sorted(unsupported))
            )
        self._options = copy.deepcopy(dict(options))

    def set_option(self, key, value):
        self.set_options({**self._options, key: value})

    def set_weight(self, score_type, weight):
        score_type = coerce_score_type(score_type, ScoreType)
        with np.errstate(over="ignore"):
            weight = np.asarray(weight, dtype=self.weight_dtype).item()
        if not math.isfinite(weight):
            raise ValueError("score weights must be finite")
        if score_type not in _TERM_FOR_TYPE:
            raise NotImplementedError(f"JAX scoring does not support {score_type.name}")
        self.update_term_membership(score_type, weight)
        self._weights[score_type] = weight

    def _create_term_for_score_type(self, score_type):
        mod, name = _TERM_FOR_TYPE[score_type]
        return getattr(importlib.import_module(mod), name)(self._param_db)

    def weights_tensor(self):
        return jnp.asarray(
            [self.get_weight(st) for st in self.all_score_types()],
            dtype=self.weight_dtype,
        )

    def get_weight(self, score_type):
        return self._weights.get(coerce_score_type(score_type, ScoreType), 0.0)

    def pre_work_initialization(self, pose_stack):
        self.render_whole_pose_scoring_module(pose_stack)

    @staticmethod
    def get_sorted_terms(term_list):
        return sorted_score_terms(term_list, len(ScoreType), _provided_channels)

    def _setup(self, pose_stack, constraint_set=None, omit=(), *, check_finite=True):
        if check_finite and not bool(_all_finite(pose_stack.coords)):
            raise ValueError("pose coordinates must be finite before scoring setup")
        states = []
        for term in self.all_terms():
            if term in omit or not any(
                self.get_weight(st) for st in term.score_types_provided()
            ):
                states.append(None)
                continue
            term.set_options(self._options)
            kw = (
                {"constraint_set": constraint_set}
                if ScoreType.constraint in term.score_types_provided()
                else {}
            )
            states.append(
                term.setup_for_pose_stack(
                    pose_stack, pose_stack.packed_block_types, **kw
                )
            )
        return tuple(states)

    def _has_fused_nonbonded(self):
        return bool(
            self.get_weight(ScoreType.fa_elec)
            and any(self.get_weight(st) for st in _FUSED_PAIR_TYPES[:3])
        )

    def render_whole_pose_scoring_module(
        self,
        pose_stack,
        *,
        sum_terms=True,
        apply_weights=True,
        constraint_set=None,
        movable_blocks=None,
        include_frozen_energy=True,
        _check_finite=True,
    ):
        """Return an unjitted coords -> scores callable with frozen configuration."""
        channels = tuple(self.all_score_types())
        weights = dict(self._weights)
        fused_terms = (
            tuple(
                dict.fromkeys(
                    self._term_for_st[st]
                    for st in (ScoreType.fa_ljatr, ScoreType.fa_elec)
                )
            )
            if self._has_fused_nonbonded()
            else ()
        )
        device, shape = pose_stack.coords.device, pose_stack.coords.shape
        with jax.default_device(device):
            states = self._setup(
                pose_stack,
                constraint_set=constraint_set,
                omit=fused_terms,
                check_finite=_check_finite,
            )
            fused_state = nonbonded_energy = None
            if fused_terms:
                from tmol_jax.score.terms import nonbonded_energy, prepare_nonbonded

                fused_state = prepare_nonbonded(
                    pose_stack,
                    self.param_db,
                    soft_repulsive=self._options.get("soft_rep", False),
                )
        entries = tuple(
            (copy.copy(t), s)
            for t, s in zip(self.all_terms(), states)
            if t not in fused_terms
            and any(weights.get(st, 0) for st in t.score_types_provided())
        )

        def put_w(sts, src):
            return jax.device_put(
                np.asarray([src.get(st, 0) for st in sts], dtype=self.weight_dtype),
                device=device,
            )

        terms = tuple(t for t, _ in entries)
        cache = self._executors if all(t._is_stock for t in terms) else None
        mask = (
            None
            if movable_blocks is None
            else _normalized_movable_blocks(pose_stack, movable_blocks)
        )
        n_spatial = int(bool(fused_terms)) + sum(t._is_spatial for t in terms)
        shared_reach = neighbor_topology = pose_block_neighbors = None
        if cache is not None and (
            (n_spatial >= 2 and pose_stack.block_type_ind.shape[1] > 1)
            or (mask is not None and n_spatial >= 1)
        ):
            shared_reach, neighbor_topology, pose_block_neighbors = (
                _prepare_shared_neighbors(pose_stack, entries, fused_state)
            )

        pure_stock = cache is not None and ScoreType.constraint not in channels
        if pure_stock:
            cache = _STOCK_EXECUTORS

        def bind(term):
            return lambda s, c, **kw: (
                term.evaluate(s, c, **kw) if kw else term(pose_stack, s, c)
            )

        def make_specs(ts):
            return tuple(
                _term_spec_entry(
                    t,
                    (
                        type(t).evaluate
                        if (
                            t._is_stock
                            and type(t).evaluate.__func__
                            is not EnergyTerm.evaluate.__func__
                        )
                        else bind(t)
                    ),
                )
                for t in ts
            )

        channel_index = {st: i for i, st in enumerate(channels)}
        plan = (
            pose_block_neighbors,
            shared_reach,
            bool(fused_terms),
            nonbonded_energy,
            make_specs(terms),
            channels,
            channel_index,
        )
        native_only = pure_stock and device.platform == "gpu"
        term_classes = tuple(type(t) for t in terms)

        whole_plan = (
            _build_whole_pose_plan(pose_stack, entries, fused_state, mask, device)
            if cache is not None
            else None
        )
        extra_plan_states, plan_meta, plan_head, plan_tail, extra_term_classes = (
            (),
            None,
            None,
            None,
            None,
        )
        if whole_plan is not None:
            (
                plan_fn,
                plan_head,
                plan_tail,
                plan_mask,
                plan_flags,
                plan_reach,
                plan_precise,
                extra_entries,
            ) = whole_plan
            extra_terms = tuple(t for t, _ in extra_entries)
            extra_plan_states = tuple(s for _, s in extra_entries)
            extra_term_classes = tuple(type(t) for t in extra_terms)
            plan_meta = (
                plan_fn,
                plan_mask,
                plan_flags,
                plan_reach if shared_reach is None else max(plan_reach, shared_reach),
                plan_precise,
                pose_block_neighbors,
                make_specs(extra_terms),
                channel_index,
            )

        def _render_for(prep, has_mask, has_offset, s_terms, a_weights, plan_w=None):
            if s_terms and a_weights and plan_meta is not None and plan_w is not None:
                w_off = (
                    (frozen_offset * prep[4].astype(frozen_offset.dtype)[:, None]).sum(
                        axis=0
                    )
                    if has_offset
                    else None
                )
                p_prep = (
                    plan_w,
                    plan_head,
                    plan_tail,
                    w_off,
                    extra_plan_states,
                    neighbor_topology,
                    prep[4],
                    mask,
                )
                cfg = (
                    "whole_pose_plan",
                    plan_meta[1],
                    plan_meta[2] | (PLAN_HAS_OFFSET if has_offset else 0),
                    plan_meta[3],
                    plan_meta[4],
                    pose_block_neighbors is not None,
                    extra_term_classes,
                    channels,
                    has_mask,
                )
                return render_execution(
                    cache,
                    cfg,
                    lambda c, p: _evaluate_whole_pose_plan(c, p, plan_meta),
                    p_prep,
                    shape,
                    native_only=native_only,
                )
            cfg = (
                term_classes,
                channels,
                s_terms,
                a_weights,
                bool(fused_terms),
                shared_reach,
                has_mask,
                has_offset,
            )
            return render_execution(
                cache,
                cfg,
                lambda c, p: _evaluate_whole_pose(c, p, s_terms, a_weights, plan),
                prep,
                shape,
                native_only=native_only,
            )

        base_head = (tuple(s for _, s in entries), fused_state, neighbor_topology)
        pair_w = put_w(_FUSED_PAIR_TYPES, weights) if fused_terms else None
        chan_w = put_w(channels, weights)
        plan_w = put_w(_PLAN_SCORE_TYPES, weights) if plan_meta is not None else None
        frozen_offset = None
        if mask is not None and include_frozen_energy and channels:
            with jax.default_device(device):
                unmasked = _render_for(
                    (*base_head, pair_w, chan_w, None, None), False, False, False, False
                )(pose_stack.coords)
                masked = _render_for(
                    (*base_head, pair_w, chan_w, mask, None), True, False, False, False
                )(pose_stack.coords)
                frozen_offset = jax.lax.stop_gradient(unmasked - masked)

        def make_scorer(pw, cw, plw, s_terms, a_weights):
            prep = (*base_head, pw, cw, mask, frozen_offset)
            if movable_blocks is None or not include_frozen_energy:
                offset = None
            elif frozen_offset is not None:
                offset = (frozen_offset * cw.astype(frozen_offset.dtype)[:, None]).sum(
                    axis=0
                )
            else:
                offset = jnp.zeros(
                    (shape[0],), dtype=pose_stack.coords.dtype, device=device
                )
            return WholePoseScorer(
                lambda st, aw: _render_for(
                    prep, mask is not None, frozen_offset is not None, st, aw, plw
                ),
                s_terms,
                a_weights,
                movable_blocks=mask,
                offset=offset,
                reweight=reweight,
            )

        options_snap = copy.deepcopy(self._options)
        param_db_snap = self._param_db
        weight_dtype_snap = self.weight_dtype

        def reweight(other_sfxn, s_terms, a_weights):
            if (
                tuple(other_sfxn.all_score_types()) != channels
                or other_sfxn._has_fused_nonbonded() != bool(fused_terms)
                or other_sfxn._options != options_snap
                or other_sfxn._param_db is not param_db_snap
                or other_sfxn.weight_dtype != weight_dtype_snap
            ):
                return other_sfxn.render_whole_pose_scoring_module(
                    pose_stack,
                    sum_terms=s_terms,
                    apply_weights=a_weights,
                    constraint_set=constraint_set,
                    movable_blocks=movable_blocks,
                    include_frozen_energy=include_frozen_energy,
                    _check_finite=False,
                )
            ow = {st: other_sfxn.get_weight(st) for st in channels}
            return make_scorer(
                put_w(_FUSED_PAIR_TYPES, ow) if fused_terms else None,
                put_w(channels, ow),
                put_w(_PLAN_SCORE_TYPES, ow) if plan_meta is not None else None,
                s_terms,
                a_weights,
            )

        return make_scorer(pair_w, chan_w, plan_w, sum_terms, apply_weights)

    def jitted(self, pose_stack):
        return self.render_whole_pose_scoring_module(pose_stack).jitted()

    def render_block_pair_scoring_module(
        self, pose_stack, *, movable_blocks=None, interaction_only=False
    ):
        from .block_pair import BlockPairScorer

        return BlockPairScorer(
            self,
            pose_stack,
            movable_blocks=movable_blocks,
            interaction_only=interaction_only,
        )

    def render_rotamer_scoring_module(
        self, pose_stack, rotamer_set, *, sum_terms=True, apply_weights=True
    ):
        from tmol_jax.pack.scoring import RotamerScorer

        return RotamerScorer(self, pose_stack, rotamer_set, sum_terms, apply_weights)

    def jitted_value_and_grad(self, pose_stack):
        return self.render_whole_pose_scoring_module(pose_stack).value_and_grad()
