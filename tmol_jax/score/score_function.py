"""Weighted energy terms and explicitly rendered, reusable JAX scorers."""

from __future__ import annotations

import copy
from functools import partial
import math
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.scoring.channels import (
    FUSED_PAIR_CHANNEL_NAMES,
    FUSED_PAIR_TERMS,
    NATIVE_CHANNEL_ORDER,
    SCORE_OPTIONS,
    TERM_FOR_CHANNEL,
)
from tmol_core.scoring.plan import (
    PLAN_BITS,
    PLAN_BONDED_BITS,
    PLAN_CONSTRAINT,
    PLAN_DISULFIDE,
    PLAN_HAS_OFFSET,
    PLAN_HBOND,
    PLAN_LJLK_ELEC,
    PLAN_LK_BALL,
    PLAN_METAL,
    PLAN_NA_TORSION,
    PLAN_SPATIAL,
    PLAN_WEIGHT_NAMES,
    assemble_plan_operands,
    compute_plan_mask_and_reach,
)
from tmol_core.scoring.score_function import (
    ScoreTermLifecycle,
    normalized_movable_blocks,
)
from tmol_jax._compilation import jit_without_autotuning
from ._execution import WholePoseScorer, render_execution, zero_scores
from .energy_term import EnergyTerm
from .score_types import ScoreType

_PLAN_SCORE_TYPES = tuple(ScoreType[name] for name in PLAN_WEIGHT_NAMES)
_FUSED_PAIR_TYPES = tuple(ScoreType[name] for name in FUSED_PAIR_CHANNEL_NAMES)
_STOCK_EXECUTORS: dict = {}


@jit_without_autotuning
def _all_finite(x):
    return jnp.isfinite(x).all()


def _term_spec_entry(term, pose_stack):
    # Cached stock executors must not close over a particular pose.
    # An inherited weighted kernel would bypass a custom __call__ or evaluate.
    stock = term._is_stock
    return (
        type(term).evaluate if stock else partial(term, pose_stack),
        getattr(term, "weighted_energy", None) if stock else None,
        tuple(term.score_types_provided()),
        term._is_spatial,
        term.takes_movable_blocks(),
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
        shape = (coords.shape[0],) if sum_terms else (0, coords.shape[0])
        result = sum(weighted_terms) if weighted_terms else zero_scores(coords, shape)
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
    from tmol_jax.score.terms import _pose_topology, pose_block_neighbors

    reaches = ([fused_state.reach] if fused_state is not None else []) + [
        s.reach for t, s in entries if t._is_spatial
    ]
    with jax.default_device(pose_stack.coords.device):
        topo = _pose_topology(pose_stack)
        topology = (
            topo.coord_offset_for_rot,
            topo.block_ind_for_rot,
            topo.pose_for_rot,
            topo.first_rot_block_type,
            topo.n_atoms,
        )
    return float(max(reaches)), topology, pose_block_neighbors


def _jax_constraint_opcode(fn) -> int | None:
    from tmol_jax.score.constraint import ConstraintEnergyTerm

    if getattr(fn, "__self__", None) is not ConstraintEnergyTerm:
        return None
    func = getattr(fn, "__func__", None)
    if func is ConstraintEnergyTerm.harmonic.__func__:
        return 0
    if func is ConstraintEnergyTerm.harmonic_angle.__func__:
        return 1
    if func is ConstraintEnergyTerm.harmonic_coordinate.__func__:
        return 2
    if func is ConstraintEnergyTerm.bounded.__func__:
        return 3
    if func is ConstraintEnergyTerm.circularharmonic.__func__:
        return 4
    if func is ConstraintEnergyTerm.coordinate_flatbottom.__func__:
        return 5
    return None


def _jax_constraint_payload(state, device):
    if not state:
        return None
    opcodes_parts, poses_parts, atoms_parts, params_parts = [], [], [], []
    for fn, atom_indices, params, pose_indices in state:
        op = _jax_constraint_opcode(fn)
        min_params = getattr(fn, "_tmol_constraint_parameters", 0)
        if (
            op is None
            or isinstance(params, jax.core.Tracer)
            or params.ndim != 2
            or params.shape[1] < min_params
            or not jnp.issubdtype(params.dtype, jnp.floating)
        ):
            return None
        n_rows = int(atom_indices.shape[0])
        opcodes_parts.append(np.full((n_rows,), op, dtype=np.int32))
        poses_parts.append(pose_indices.astype(jnp.int32))
        atoms_parts.append(atom_indices.astype(jnp.int32))
        params_parts.append(params)
    opcodes = jax.device_put(np.concatenate(opcodes_parts), device=device)
    if len(poses_parts) == 1:
        poses, atoms, params = poses_parts[0], atoms_parts[0], params_parts[0]
    else:
        poses = jnp.concatenate(poses_parts, axis=0)
        atoms = jnp.concatenate(atoms_parts, axis=0)
        params = jnp.concatenate(params_parts, axis=0)
    return (opcodes, poses, atoms, params)


def _jax_na_torsion_payload(state, device):
    params, attrs = state.parameters, state.attributes
    if len(params) != 22:
        return None
    pucker_temp = float(attrs["pucker_temperature"])
    blend_sdev = float(attrs["bin_blend_sdev"])
    if not (
        math.isfinite(pucker_temp)
        and pucker_temp > 0.0
        and math.isfinite(blend_sdev)
        and blend_sdev > 0.0
    ):
        return None
    scalar_dtype = np.float64 if jax.config.x64_enabled else np.float32
    scalars = jax.device_put(
        np.asarray([pucker_temp, blend_sdev], dtype=scalar_dtype), device=device
    )
    return (*params, scalars)


def _collect_plan_payloads(term_mask, by_key, fused_state, pre_payloads):
    payloads = dict(pre_payloads)
    if term_mask & PLAN_LJLK_ELEC:
        payloads[PLAN_LJLK_ELEC] = fused_state.parameters[8:]
    if term_mask & PLAN_LK_BALL:
        lk_p = by_key["lk_ball"][1].parameters
        payloads[PLAN_LK_BALL] = (*lk_p[7:25], *lk_p[27:])
    if term_mask & PLAN_HBOND:
        payloads[PLAN_HBOND] = by_key["hbond"][1].parameters[9:]
    for key, bit in PLAN_BONDED_BITS.items():
        if term_mask & bit:
            payloads[bit] = by_key[key][1].parameters[4:]
    if term_mask & PLAN_DISULFIDE:
        ds_p = by_key["disulfide"][1]
        payloads[PLAN_DISULFIDE] = (ds_p[5], ds_p[4], ds_p[6])
    if term_mask & PLAN_METAL:
        payloads[PLAN_METAL] = tuple(by_key["metal"][1][4:])
    return payloads


def _build_whole_pose_plan(pose_stack, entries, fused_state, mask):
    """Pack eligible stock terms into one multi-stream WholePosePlan descriptor."""
    from tmol_jax.score.terms import _pose_topology

    def has_params(state):
        params = getattr(state, "parameters", state)
        return bool(params) if isinstance(params, (tuple, list)) else params is not None

    by_key, extra = {}, []
    for term, state in entries:
        key = getattr(term, "_term_key", None)
        if key in PLAN_BITS and key not in FUSED_PAIR_TERMS:
            if key in ("lk_ball", "hbond", "ref") or has_params(state):
                by_key[key] = (term, state)
        elif has_params(state):
            extra.append((term, state))
    if fused_state is not None:
        by_key.update(dict.fromkeys(FUSED_PAIR_TERMS, (None, fused_state)))

    device = pose_stack.coords.device
    pre_payloads = {}
    for key, bit, builder in (
        ("na_torsion", PLAN_NA_TORSION, _jax_na_torsion_payload),
        ("constraint", PLAN_CONSTRAINT, _jax_constraint_payload),
    ):
        if key not in by_key:
            continue
        term, state = by_key[key]
        built = builder(state, device)
        if built is None:
            del by_key[key]
            extra.append((term, state))
        else:
            pre_payloads[bit] = built

    term_mask, shared_reach, n_plan = compute_plan_mask_and_reach(
        by_key, lambda key: by_key[key][1].reach
    )
    ref_state = by_key["ref"][1] if "ref" in by_key else None
    ports = int(pose_stack.inter_residue_connections.shape[2])
    if (
        n_plan == 0
        or (term_mask & ~PLAN_CONSTRAINT) == 0
        or ports > 12
        or ports != int(pose_stack.packed_block_types.max_n_conn)
    ):
        return None

    topo = _pose_topology(pose_stack, spatial=bool(term_mask & PLAN_SPATIAL))
    payloads = _collect_plan_payloads(term_mask, by_key, fused_state, pre_payloads)
    head, tail, flags = assemble_plan_operands(
        header=topo,
        term_mask=term_mask,
        movable=mask,
        ref=ref_state,
        payloads=payloads,
    )
    return head, tail, term_mask, flags, shared_reach, tuple(extra)


def _evaluate_whole_pose_plan(coords, prepared, plan_meta, precise):
    from tmol_jax.score._native import whole_pose_plan_energy

    plan_w, params, extras = prepared
    term_mask, flags, shared_reach, pose_block_neighbors, extra_specs, channel_index = (
        plan_meta
    )
    result = whole_pose_plan_energy(
        coords,
        plan_w,
        params,
        term_mask=term_mask,
        flags=flags,
        shared_reach=shared_reach,
        precise=precise,
    )
    if extras is None:
        return result
    extra_states, neighbor_topo, chan_w, movable_mask = extras
    shared_neighbors = (
        pose_block_neighbors(coords, neighbor_topo, shared_reach, movable_mask)
        if neighbor_topo is not None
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
        return cls(param_db, device=device, weight_dtype=weight_dtype)._load_weights(
            path
        )

    terms = property(lambda self: list(self.all_terms()))
    weights = property(lambda self: dict(self._weights))

    def _clone_weights(self):
        cloned = type(self)(self._param_db, weight_dtype=self.weight_dtype)
        cloned._weights = self._weights.copy()
        return cloned

    def set_options(self, options):
        unsupported = set(options) - SCORE_OPTIONS
        if unsupported:
            raise NotImplementedError(
                "JAX score options are not implemented: "
                + ", ".join(sorted(unsupported))
            )
        super().set_options(dict(options))

    def _prepare_weight(self, weight):
        with np.errstate(over="ignore"):
            value = np.asarray(weight, dtype=self.weight_dtype).item()
        return value, value

    def _store_weight(self, channel, weight):
        self._weights[channel] = weight

    def _read_weight(self, channel):
        return self._weights.get(channel, 0.0)

    def _create_term_for_score_type(self, score_type):
        key = TERM_FOR_CHANNEL[score_type.name]
        return EnergyTerm._registered_term_class(key)(self._param_db)

    def _all_stock_terms(self):
        return all(t._is_stock for t in self.all_terms())

    def weights_tensor(self):
        return jnp.asarray(
            [self.get_weight(st) for st in self.all_score_types()],
            dtype=self.weight_dtype,
        )

    def pre_work_initialization(self, pose_stack):
        self.render_whole_pose_scoring_module(pose_stack)

    @staticmethod
    def _term_score_types(term):
        if term._is_stock:
            return term.score_types()
        # Custom JAX terms may provide channels in a different order.
        return sorted(
            term.score_types_provided(), key=lambda st: NATIVE_CHANNEL_ORDER[st.name]
        )

    def _setup(self, pose_stack, constraint_set=None, omit=(), *, check_finite=True):
        if check_finite and not bool(_all_finite(pose_stack.coords)):
            raise ValueError("pose coordinates must be finite before scoring setup")
        entries = []
        for term in self.configured_terms():
            if term in omit:
                continue
            channels = term.score_types_provided()
            if not any(self.get_weight(st) for st in channels):
                continue
            kw = (
                {"constraint_set": constraint_set}
                if ScoreType.constraint in channels
                else {}
            )
            state = term.setup_for_pose_stack(
                pose_stack, pose_stack.packed_block_types, **kw
            )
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
        weights = dict(self._weights)
        stock = self._all_stock_terms()
        fused_terms = self._fused_nonbonded_terms() if stock else ()
        device, shape = pose_stack.coords.device, pose_stack.coords.shape
        with jax.default_device(device):
            entries = self._setup(
                pose_stack,
                constraint_set=constraint_set,
                omit=fused_terms,
                check_finite=_check_finite,
            )
            fused_state = nonbonded_energy = None
            if fused_terms:
                from tmol_jax.score.terms import nonbonded_energy, prepare_nonbonded

                fused_state = prepare_nonbonded(pose_stack, fused_terms)

        # Reweighting compares database identity without keeping the database alive.
        param_db_ref = weakref.ref(self._param_db)
        weight_dtype_snap = self.weight_dtype
        has_fused_terms = bool(fused_terms)

        def put_w(sts, src):
            return jax.device_put(
                np.asarray([src.get(st, 0) for st in sts], dtype=weight_dtype_snap),
                device=device,
            )

        terms = tuple(t for t, _ in entries)
        cache = self._executors if stock else None
        mask = normalized_movable_blocks(
            pose_stack, movable_blocks, collapse_all_movable=True
        )
        n_spatial = int(has_fused_terms) + sum(t._is_spatial for t in terms)
        shared_reach = neighbor_topology = pose_block_neighbors = None
        if (mask is not None and n_spatial >= 1) or (
            stock and n_spatial >= 2 and pose_stack.block_type_ind.shape[1] > 1
        ):
            shared_reach, neighbor_topology, pose_block_neighbors = (
                _prepare_shared_neighbors(pose_stack, entries, fused_state)
            )

        pure_stock = cache is not None and ScoreType.constraint not in channels
        if pure_stock:
            cache = _STOCK_EXECUTORS

        channel_index = {st: i for i, st in enumerate(channels)}
        plan = (
            pose_block_neighbors,
            shared_reach,
            has_fused_terms,
            nonbonded_energy,
            tuple(_term_spec_entry(t, pose_stack) for t in terms),
            channels,
            channel_index,
        )
        native_only = pure_stock and device.platform == "gpu"
        term_classes = tuple(type(t) for t in terms)

        whole_plan = (
            _build_whole_pose_plan(pose_stack, entries, fused_state, mask)
            if cache is not None
            else None
        )
        if whole_plan is not None:
            head, tail, plan_mask, flags, reach, extra_entries = whole_plan
            extra_terms = tuple(t for t, _ in extra_entries)
            extra_states = tuple(s for _, s in extra_entries)
            extra_specs = tuple(_term_spec_entry(t, pose_stack) for t in extra_terms)
            extra_classes = tuple(type(t) for t in extra_terms)
            extra_topology = (
                neighbor_topology if any(t._is_spatial for t in extra_terms) else None
            )
            if shared_reach is not None:
                reach = max(reach, shared_reach)

        base = (tuple(s for _, s in entries), fused_state, neighbor_topology)

        def render_terms(
            s_terms, a_weights, movement, offsets, pair_w=None, chan_w=None
        ):
            cfg = (
                term_classes,
                channels,
                s_terms,
                a_weights,
                has_fused_terms,
                shared_reach,
                movement is not None,
                offsets is not None,
            )
            return render_execution(
                cache,
                cfg,
                lambda c, p: _evaluate_whole_pose(c, p, s_terms, a_weights, plan),
                (*base, pair_w, chan_w, movement, offsets),
                shape,
                native_only=native_only,
            )

        frozen_offset = None
        if mask is not None and include_frozen_energy and channels:
            with jax.default_device(device):
                unmasked = render_terms(False, False, None, None)(pose_stack.coords)
                masked = render_terms(False, False, mask, None)(pose_stack.coords)
                frozen_offset = jax.lax.stop_gradient(unmasked - masked)

        def make_scorer(weights, sum_terms, apply_weights):
            # Select one fused weight layout before any variant is traced.
            chan_w = put_w(channels, weights)
            if whole_plan is not None:
                fused_w = put_w(_PLAN_SCORE_TYPES, weights)
            else:
                fused_w = put_w(_FUSED_PAIR_TYPES, weights) if has_fused_terms else None
            if movable_blocks is None or not include_frozen_energy:
                offset = None
            elif frozen_offset is not None:
                offset = (
                    frozen_offset * chan_w.astype(frozen_offset.dtype)[:, None]
                ).sum(axis=0)
            else:
                offset = jnp.zeros(
                    (shape[0],), dtype=pose_stack.coords.dtype, device=device
                )

            def render(s_terms, a_weights):
                if not (s_terms and a_weights and whole_plan is not None):
                    return render_terms(
                        s_terms,
                        a_weights,
                        mask,
                        frozen_offset,
                        pair_w=fused_w if s_terms and a_weights else None,
                        chan_w=chan_w if a_weights else None,
                    )

                if frozen_offset is None:
                    args, run_flags = (*head, *tail), flags
                else:
                    args, run_flags = (*head, offset, *tail), flags | PLAN_HAS_OFFSET
                extras = (
                    (extra_states, extra_topology, chan_w, mask)
                    if extra_specs
                    else None
                )
                meta = (
                    plan_mask,
                    run_flags,
                    reach,
                    pose_block_neighbors,
                    extra_specs,
                    channel_index,
                )
                cfg = (
                    "whole_pose_plan",
                    _precise_gradient,
                    plan_mask,
                    run_flags,
                    reach,
                    extra_classes,
                    channels,
                )
                return render_execution(
                    cache,
                    cfg,
                    lambda c, p: _evaluate_whole_pose_plan(
                        c, p, meta, _precise_gradient
                    ),
                    (fused_w, args, extras),
                    shape,
                    native_only=native_only,
                )

            return WholePoseScorer(
                render,
                sum_terms,
                apply_weights,
                movable_blocks=mask,
                offset=offset,
                reweight=reweight,
            )

        options_snap = copy.deepcopy(self.term_options)

        def reweight(other_sfxn, s_terms, a_weights):
            if (
                not stock
                or not other_sfxn._all_stock_terms()
                or tuple(other_sfxn.all_score_types()) != channels
                or bool(other_sfxn._fused_nonbonded_terms()) != has_fused_terms
                or other_sfxn.term_options != options_snap
                or other_sfxn._param_db is not param_db_ref()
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
                    _precise_gradient=_precise_gradient,
                )
            ow = {st: other_sfxn.get_weight(st) for st in channels}
            return make_scorer(ow, s_terms, a_weights)

        return make_scorer(weights, sum_terms, apply_weights)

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
