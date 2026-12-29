"""Weighted energy terms and explicitly rendered, reusable JAX scorers."""

from __future__ import annotations

import copy
from functools import partial
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.scoring import channels as _ch, plan as _pl
from tmol_core.scoring.score_function import (
    ScoreTermLifecycle,
    normalized_movable_blocks,
)
from tmol_jax._compilation import jit_without_autotuning
from ._execution import WholePoseScorer, render_execution, zero_scores
from .energy_term import EnergyTerm
from .score_types import ScoreType

_PLAN_SCORE_TYPES = tuple(ScoreType[n] for n in _pl.PLAN_WEIGHT_NAMES)
_FUSED_PAIR_TYPES = tuple(ScoreType[n] for n in _ch.FUSED_PAIR_CHANNEL_NAMES)
_STOCK_EXECUTORS: dict = {}
_all_finite = jit_without_autotuning(lambda x: jnp.isfinite(x).all())


def _term_spec_entry(term, pose_stack):
    # Cached stock executors must not close over a particular pose.
    # An inherited weighted kernel would bypass a custom __call__ or evaluate.
    stock = term._is_stock
    ev = type(term).evaluate if stock else partial(term, pose_stack)
    w_fn = getattr(term, "weighted_energy", None) if stock else None
    return (
        ev,
        w_fn,
        tuple(term.score_types_provided()),
        term._is_spatial,
        term.takes_movable_blocks(),
    )


def _term_calls(specs, states, neighbors, mask):
    for (ev, w_fn, provided, spatial, movable), state in zip(specs, states):
        kw = {}
        if spatial and neighbors is not None:
            kw["neighbors"] = neighbors
        if movable and mask is not None:
            kw["movable_blocks"] = mask
        yield ev, w_fn, provided, state, kw


def _channel_weights(weights, channel_index, provided):
    return weights[np.asarray([channel_index[st] for st in provided], dtype=np.intp)]


def _neighbors(coords, topology, reach, mask):
    if topology is None:
        return None
    from tmol_jax.score.terms import pose_block_neighbors

    return pose_block_neighbors(coords, topology, reach, mask)


def _evaluate_whole_pose(coords, prepared, sum_terms, apply_weights, plan):
    states, pair_state, topo, pair_w, chan_w, mask, frozen_off = prepared
    reach, nonbonded_energy, specs, channels, c_idx = plan
    nb = _neighbors(coords, topo, reach, mask)
    energies, weighted_terms, combined = {}, [], set()
    if nonbonded_energy is not None:
        wp = sum_terms and apply_weights
        pair = nonbonded_energy(
            coords, pair_state, pair_w if wp else None, neighbors=nb
        )
        if wp:
            weighted_terms.append(pair)
            combined.update(_FUSED_PAIR_TYPES)
        else:
            energies.update(zip(_FUSED_PAIR_TYPES, pair))
    for ev, w_fn, prov, state, extra in _term_calls(specs, states, nb, mask):
        if sum_terms and w_fn is not None:
            tw = (
                _channel_weights(chan_w, c_idx, prov)
                if apply_weights
                else tuple(int(st in c_idx) for st in prov)
            )
            weighted_terms.append(w_fn(state, coords, tw, **extra))
            combined.update(prov)
        else:
            energies.update(ev(state, coords, **extra))
    selected = tuple(st for st in channels if st not in combined)
    if not selected:
        shp = (coords.shape[0],) if sum_terms else (0, coords.shape[0])
        res = sum(weighted_terms) if weighted_terms else zero_scores(coords, shp)
    else:
        vals = jnp.stack([energies[st] for st in selected])
        if apply_weights:
            cw = _channel_weights(chan_w, c_idx, selected).astype(coords.dtype)
            vals = vals * cw[:, None]
        res = sum(weighted_terms, vals.sum(axis=0)) if sum_terms else vals
    if frozen_off is not None:
        off = frozen_off.astype(res.dtype)
        if apply_weights:
            off = off * chan_w.astype(res.dtype)[:, None]
        res = res + (off.sum(axis=0) if sum_terms else off)
    return res


def _prepare_shared_neighbors(pose_stack, entries, fused_state):
    from tmol_jax.score.terms import _pose_topology

    reaches = ([fused_state.reach] if fused_state is not None else []) + [
        s.reach for t, s in entries if t._is_spatial
    ]
    with jax.default_device(pose_stack.coords.device):
        t = _pose_topology(pose_stack)
        topo = (t[0], t[4], t[5], t[2], t[8])
    return float(max(reaches)), topo


def _jax_constraint_payload(state, device):
    if not state:
        return None
    from tmol_jax.score.constraint import ConstraintEnergyTerm, _NATIVE_CONSTRAINT_NAMES

    native_fns = [
        getattr(ConstraintEnergyTerm, n).__func__ for n in _NATIVE_CONSTRAINT_NAMES
    ]
    opcodes_parts, parts = [], []
    for fn, atom_inds, params, pose_inds in state:
        op = None
        if getattr(fn, "__self__", None) is ConstraintEnergyTerm:
            fn_func = getattr(fn, "__func__", None)
            op = next((i for i, nf in enumerate(native_fns) if fn_func is nf), None)
        if (
            op is None
            or isinstance(params, jax.core.Tracer)
            or params.ndim != 2
            or params.shape[1] < getattr(fn, "_tmol_constraint_parameters", 0)
            or not jnp.issubdtype(params.dtype, jnp.floating)
        ):
            return None
        opcodes_parts.append(np.full((int(atom_inds.shape[0]),), op, dtype=np.int32))
        parts.append((pose_inds.astype(jnp.int32), atom_inds.astype(jnp.int32), params))
    opcodes = jax.device_put(np.concatenate(opcodes_parts), device=device)
    arrays = parts[0] if len(parts) == 1 else map(jnp.concatenate, zip(*parts))
    return (opcodes, *arrays)


def _build_whole_pose_plan(pose_stack, entries, fused_state, mask):
    """Pack eligible stock terms into one multi-stream WholePosePlan descriptor."""
    from tmol_jax.score._native import _jax_na_torsion_payload
    from tmol_jax.score.terms import _pose_topology

    def has_params(state):
        p = getattr(state, "parameters", state)
        return bool(p) if isinstance(p, (tuple, list)) else p is not None

    by_key, extra = {}, []
    for term, state in entries:
        key = getattr(term, "_term_key", None)
        if key in _pl.PLAN_BITS and key not in _ch.FUSED_PAIR_TERMS:
            if key in ("lk_ball", "hbond", "ref") or has_params(state):
                by_key[key] = (term, state)
        elif has_params(state):
            extra.append((term, state))
    if fused_state is not None:
        by_key.update(dict.fromkeys(_ch.FUSED_PAIR_TERMS, (None, fused_state)))

    dev, payloads = pose_stack.coords.device, {}
    for key, bit, builder in (
        ("na_torsion", _pl.PLAN_NA_TORSION, _jax_na_torsion_payload),
        ("constraint", _pl.PLAN_CONSTRAINT, _jax_constraint_payload),
    ):
        if key in by_key:
            built = builder(by_key[key][1], dev)
            if built is None:
                extra.append(by_key.pop(key))
            else:
                payloads[bit] = built

    tmask, reach, _ = _pl.compute_plan_mask_and_reach(
        by_key, lambda k: by_key[k][1].reach
    )
    ports = int(pose_stack.inter_residue_connections.shape[2])
    if (
        (tmask & ~_pl.PLAN_CONSTRAINT) == 0
        or ports > 12
        or ports != int(pose_stack.packed_block_types.max_n_conn)
    ):
        return None
    if tmask & _pl.PLAN_LJLK_ELEC:
        payloads[_pl.PLAN_LJLK_ELEC] = fused_state.parameters[8:]
    if tmask & _pl.PLAN_LK_BALL:
        p = by_key["lk_ball"][1].parameters
        payloads[_pl.PLAN_LK_BALL] = (*p[7:25], *p[27:])
    if tmask & _pl.PLAN_HBOND:
        payloads[_pl.PLAN_HBOND] = by_key["hbond"][1].parameters[9:]
    for key, bit in _pl.PLAN_BONDED_BITS.items():
        if tmask & bit:
            payloads[bit] = by_key[key][1].parameters[4:]
    if tmask & _pl.PLAN_DISULFIDE:
        p = by_key["disulfide"][1]
        payloads[_pl.PLAN_DISULFIDE] = (p[5], p[4], p[6])
    if tmask & _pl.PLAN_METAL:
        payloads[_pl.PLAN_METAL] = tuple(by_key["metal"][1][4:])
    topo = _pose_topology(pose_stack, spatial=bool(tmask & _pl.PLAN_SPATIAL))
    ref = by_key["ref"][1] if "ref" in by_key else None
    head, tail, flags = _pl.assemble_plan_operands(
        header=topo, term_mask=tmask, movable=mask, ref=ref, payloads=payloads
    )
    return head, tail, tmask, flags, reach, tuple(extra)


def _evaluate_whole_pose_plan(coords, prepared, plan_meta, precise):
    from tmol_jax.score._native import whole_pose_plan_energy

    plan_w, params, extras = prepared
    tmask, flags, reach, extra_specs, c_idx = plan_meta
    kw = dict(term_mask=tmask, flags=flags, shared_reach=reach, precise=precise)
    res = whole_pose_plan_energy(coords, plan_w, params, **kw)
    if extras is None:
        return res
    states, topo, chan_w, mask = extras
    nb = _neighbors(coords, topo, reach, mask)
    for ev, w_fn, prov, state, extra in _term_calls(extra_specs, states, nb, mask):
        if w_fn is not None:
            cw = _channel_weights(chan_w, c_idx, prov)
            res = res + w_fn(state, coords, cw, **extra)
        else:
            energies = ev(state, coords, **extra)
            for st in prov:
                if st in c_idx:
                    res = res + energies[st] * chan_w[c_idx[st]].astype(coords.dtype)
    return res


class ScoreFunction(ScoreTermLifecycle):
    """Mutable score configuration for repeated coordinate scoring."""

    _score_type = ScoreType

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
        super().__init__(param_db)
        self._weights, self._executors = {}, {}

    @classmethod
    def from_sfxn_file(
        cls, path, param_db=None, *, device=None, weight_dtype=np.float32
    ):
        sfxn = cls(param_db, device=device, weight_dtype=weight_dtype)
        return sfxn._load_weights(path)

    terms = property(lambda self: list(self.all_terms()))
    weights = property(lambda self: dict(self._weights))

    def _clone_weights(self):
        cloned = type(self)(self._param_db, weight_dtype=self.weight_dtype)
        cloned._weights = self._weights.copy()
        return cloned

    def set_options(self, options):
        if unsupported := set(options) - _ch.SCORE_OPTIONS:
            msg = ", ".join(sorted(unsupported))
            raise NotImplementedError(f"JAX score options are not implemented: {msg}")
        super().set_options(dict(options))

    def _prepare_weight(self, weight):
        with np.errstate(over="ignore"):
            v = np.asarray(weight, dtype=self.weight_dtype).item()
        return v, v

    def _store_weight(self, channel, weight):
        self._weights[channel] = weight

    def _read_weight(self, channel):
        return self._weights.get(channel, 0.0)

    def _create_term_for_score_type(self, score_type):
        cls = EnergyTerm._registered_term_class(_ch.TERM_FOR_CHANNEL[score_type.name])
        return cls(self._param_db)

    def _all_stock_terms(self):
        return all(t._is_stock for t in self.all_terms())

    def weights_tensor(self):
        vals = [self.get_weight(st) for st in self.all_score_types()]
        return jnp.asarray(vals, dtype=self.weight_dtype)

    def pre_work_initialization(self, pose_stack):
        self.render_whole_pose_scoring_module(pose_stack)

    @staticmethod
    def _term_score_types(term):
        if term._is_stock:
            return term.score_types()
        # Custom JAX terms may provide channels in a different order.
        return sorted(
            term.score_types_provided(),
            key=lambda st: _ch.NATIVE_CHANNEL_ORDER[st.name],
        )

    def _setup(self, pose_stack, constraint_set=None, omit=(), *, check_finite=True):
        if check_finite and not bool(_all_finite(pose_stack.coords)):
            raise ValueError("pose coordinates must be finite before scoring setup")
        entries, pbt = [], pose_stack.packed_block_types
        for term in self.configured_terms():
            chans = term.score_types_provided()
            if term in omit or not any(self.get_weight(st) for st in chans):
                continue
            kw = (
                {"constraint_set": constraint_set}
                if ScoreType.constraint in chans
                else {}
            )
            state = term.setup_for_pose_stack(pose_stack, pbt, **kw)
            entries.append((copy.copy(term), state))
        return tuple(entries)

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
        _precise_gradient=False,
    ):
        """Return an unjitted coords -> scores callable with frozen configuration."""
        pose_stack = pose_stack._snapshot_host_topology()
        channels = tuple(self.all_score_types())
        weights, stock = dict(self._weights), self._all_stock_terms()
        fused_terms = self._fused_nonbonded_terms() if stock else ()
        device, shape = pose_stack.coords.device, pose_stack.coords.shape
        with jax.default_device(device):
            entries = self._setup(
                pose_stack, constraint_set, fused_terms, check_finite=_check_finite
            )
            fused_state = nonbonded_energy = None
            if fused_terms:
                from tmol_jax.score.terms import nonbonded_energy, prepare_nonbonded

                fused_state = prepare_nonbonded(pose_stack, fused_terms)

        # Reweighting compares database identity without keeping the database alive.
        db_ref, w_dtype, has_fused = (
            weakref.ref(self._param_db),
            self.weight_dtype,
            bool(fused_terms),
        )

        def put_w(sts, src):
            arr = np.asarray([src.get(st, 0) for st in sts], dtype=w_dtype)
            return jax.device_put(arr, device=device)

        terms = tuple(t for t, _ in entries)
        mask = normalized_movable_blocks(
            pose_stack, movable_blocks, collapse_all_movable=True
        )
        n_spatial = int(has_fused) + sum(t._is_spatial for t in terms)
        shared_reach = nb_topo = None
        if (mask is not None and n_spatial >= 1) or (
            stock and n_spatial >= 2 and pose_stack.block_type_ind.shape[1] > 1
        ):
            shared_reach, nb_topo = _prepare_shared_neighbors(
                pose_stack, entries, fused_state
            )

        pure_stock = stock and ScoreType.constraint not in channels
        cache = _STOCK_EXECUTORS if pure_stock else (self._executors if stock else None)
        c_idx = {st: i for i, st in enumerate(channels)}
        specs = tuple(_term_spec_entry(t, pose_stack) for t in terms)
        plan = (shared_reach, nonbonded_energy, specs, channels, c_idx)
        term_classes = tuple(map(type, terms))
        native_only = pure_stock and device.platform == "gpu"
        execute = partial(render_execution, cache, shape=shape, native_only=native_only)
        whole_plan = (
            _build_whole_pose_plan(pose_stack, entries, fused_state, mask)
            if cache is not None
            else None
        )
        if whole_plan is not None:
            head, tail, plan_mask, flags, reach, ex_entries = whole_plan
            ex_terms, ex_states = zip(*ex_entries) if ex_entries else ((), ())
            ex_specs = tuple(_term_spec_entry(t, pose_stack) for t in ex_terms)
            ex_classes = tuple(map(type, ex_terms))
            ex_topo = nb_topo if any(t._is_spatial for t in ex_terms) else None
            if shared_reach is not None:
                reach = max(reach, shared_reach)

        base = (tuple(s for _, s in entries), fused_state, nb_topo)

        def render_terms(
            s_terms, a_weights, movement, offsets, pair_w=None, chan_w=None
        ):
            cfg = (
                term_classes,
                channels,
                s_terms,
                a_weights,
                has_fused,
                shared_reach,
                movement is not None,
                offsets is not None,
            )
            return execute(
                cfg,
                lambda c, p: _evaluate_whole_pose(c, p, s_terms, a_weights, plan),
                (*base, pair_w, chan_w, movement, offsets),
            )

        frozen_off = None
        if mask is not None and include_frozen_energy and channels:
            with jax.default_device(device):
                unmasked = render_terms(False, False, None, None)(pose_stack.coords)
                masked = render_terms(False, False, mask, None)(pose_stack.coords)
                frozen_off = jax.lax.stop_gradient(unmasked - masked)

        def make_scorer(weights, sum_terms, apply_weights):
            # Select one fused weight layout before any variant is traced.
            chan_w = put_w(channels, weights)
            fused_w = (
                put_w(_PLAN_SCORE_TYPES, weights)
                if whole_plan is not None
                else (put_w(_FUSED_PAIR_TYPES, weights) if has_fused else None)
            )
            if movable_blocks is None or not include_frozen_energy:
                offset = None
            elif frozen_off is not None:
                offset = (frozen_off * chan_w.astype(frozen_off.dtype)[:, None]).sum(
                    axis=0
                )
            else:
                offset = jnp.zeros(
                    (shape[0],), dtype=pose_stack.coords.dtype, device=device
                )

            def render(s_terms, a_weights):
                if not (s_terms and a_weights and whole_plan is not None):
                    pw = fused_w if s_terms and a_weights else None
                    cw = chan_w if a_weights else None
                    return render_terms(s_terms, a_weights, mask, frozen_off, pw, cw)
                args, run_flags = (
                    ((*head, *tail), flags)
                    if frozen_off is None
                    else ((*head, offset, *tail), flags | _pl.PLAN_HAS_OFFSET)
                )
                extras = (ex_states, ex_topo, chan_w, mask) if ex_specs else None
                pid = plan_mask, run_flags, reach
                meta = (*pid, ex_specs, c_idx)
                cfg = ("whole_pose_plan", _precise_gradient, *pid, ex_classes, channels)
                return execute(
                    cfg,
                    lambda c, p: _evaluate_whole_pose_plan(
                        c, p, meta, _precise_gradient
                    ),
                    (fused_w, args, extras),
                )

            return WholePoseScorer(
                render,
                sum_terms,
                apply_weights,
                movable_blocks=mask,
                offset=offset,
                reweight=reweight,
            )

        opts_snap = copy.deepcopy(self.term_options)
        rerender_kw = dict(
            constraint_set=constraint_set,
            movable_blocks=movable_blocks,
            include_frozen_energy=include_frozen_energy,
            _check_finite=False,
            _precise_gradient=_precise_gradient,
        )

        def reweight(other_sfxn, s_terms, a_weights):
            if (
                not stock
                or not other_sfxn._all_stock_terms()
                or tuple(other_sfxn.all_score_types()) != channels
                or bool(other_sfxn._fused_nonbonded_terms()) != has_fused
                or other_sfxn.term_options != opts_snap
                or other_sfxn._param_db is not db_ref()
                or other_sfxn.weight_dtype != w_dtype
            ):
                return other_sfxn.render_whole_pose_scoring_module(
                    pose_stack,
                    sum_terms=s_terms,
                    apply_weights=a_weights,
                    **rerender_kw,
                )
            new_w = {st: other_sfxn.get_weight(st) for st in channels}
            return make_scorer(new_w, s_terms, a_weights)

        return make_scorer(weights, sum_terms, apply_weights)

    def jitted(self, pose_stack):
        return self.render_whole_pose_scoring_module(pose_stack).jitted()

    def render_block_pair_scoring_module(
        self, pose_stack, *, movable_blocks=None, interaction_only=False
    ):
        from .block_pair import BlockPairScorer

        kw = dict(movable_blocks=movable_blocks, interaction_only=interaction_only)
        return BlockPairScorer(self, pose_stack, **kw)

    def render_rotamer_scoring_module(
        self, pose_stack, rotamer_set, *, sum_terms=True, apply_weights=True
    ):
        from tmol_jax.pack.scoring import RotamerScorer

        return RotamerScorer(self, pose_stack, rotamer_set, sum_terms, apply_weights)

    def jitted_value_and_grad(self, pose_stack):
        return self.render_whole_pose_scoring_module(pose_stack).value_and_grad()
