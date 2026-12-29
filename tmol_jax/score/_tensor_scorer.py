"""Bind portable score records to JAX whole-pose and sparse rotamer kernels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.pose.bond_separation import InterBlockBondsepData
from tmol_core.scoring import plan
from tmol_core.scoring.na_torsion_params import NA_SCALAR_ATTRIBUTE_FIELDS
from tmol_core.scoring.score_record import (
    NA_PARAMETER_SLOTS,
    ScoreRecord,
    score_term_class,
    score_topology,
    term_channel_count,
)
from tmol_core.scoring.tensor_energy import validate_pose_coords
from tmol_jax._dlpack import dlpack_call_ffi
from tmol_jax._ffi import encode_i64
from tmol_jax.pack import scoring as sparse
from tmol_jax.score._execution import zero_scores
from tmol_jax.score._native import (
    PreciseTermState,
    _jax_na_torsion_payload,
    _workspace_spec,
    whole_pose_plan_energy,
    whole_pose_plan_options,
)
from tmol_jax.score.energy_term import EnergyTerm
from tmol_jax.score.terms import (
    NaTorsionTermState,
    pose_block_neighbors,
    radial_rotamer_inputs,
)

if TYPE_CHECKING:
    from tmol_jax.score.tensor_energy import ScoringTensorParameters

_S = jax.ShapeDtypeStruct


def _term_cls(term):
    return score_term_class(EnergyTerm, term["name"])


def _convert_mode(raw: np.ndarray, mode: str) -> np.ndarray:
    if mode in ("f32", "f64") and raw.dtype.kind == "f":
        return raw.astype(np.float32 if mode == "f32" else np.float64, copy=False)
    if mode == "poly":
        return np.ascontiguousarray(raw, dtype=np.float64).view(np.uint8)
    if mode == "i64_u8":
        return encode_i64(raw)
    if mode == "i32" or raw.dtype == np.int64:
        return check_int32(raw, "scoring index exceeds int32")
    if raw.dtype == np.float64 and not jax.config.x64_enabled:
        return raw.astype(np.float32, copy=False)
    return raw


def _array_bytes(*trees, shared=()):
    """Count each bound JAX array once, excluding shared parameter tables."""
    arrays = {id(a): a for a in jax.tree.leaves(trees) if isinstance(a, jax.Array)}
    for array in shared:
        arrays.pop(id(array), None)
    return sum(a.nbytes for a in arrays.values())


class _RefDecoder:
    """Resolve local and shared score tables once per device representation."""

    def __init__(self, state, parameters, *, rotamers, fmode="f32"):
        ScoreRecord.validate(state, parameters, rotamers=rotamers)
        self.rotamers, self.local_np = rotamers, state["tensors"]
        self.parameters, self.device, self.fmode = parameters, parameters.device, fmode
        self.local_arrays: dict[tuple[str, str], jax.Array] = {}
        self._borrowed = [] if self.device.platform == "gpu" else None
        self.weights = np.asarray(self.raw(state["weights"]))
        if self.weights.shape != (sum(map(term_channel_count, state["terms"])),):
            raise ValueError("Incompatible scoring weights")

    def local_gpu_bytes(self, *prepared):
        if self._borrowed is None:
            return 0
        # Direct channel closures retain their decoded operands. Fused and
        # rotamer kernels may also keep derived indices and weight rows.
        return _array_bytes(self.local_arrays, prepared, shared=self._borrowed)

    def _tables(self, kind):
        if kind == "local":
            return self.local_np, self.local_arrays
        if kind == "shared":
            return self.parameters._tables, self.parameters._derived
        raise ValueError("Invalid scoring tensor reference")

    def raw(self, ref: tuple[str, Any]) -> Any:
        kind, item = ref
        return item if kind == "scalar" else self._tables(kind)[0][item]

    def __call__(self, ref: tuple[str, Any], mode: str = "raw", *, flat=False) -> Any:
        kind, item = ref
        if kind == "scalar":
            return item
        tables, cache = self._tables(kind)
        key = (f"flat_{mode}" if flat and tables[item].ndim != 1 else mode, item)
        if key not in cache:
            array = _convert_mode(tables[item], mode)
            if flat:
                # Reshape on the host to avoid a JAX compilation per input shape.
                array = array.reshape(-1)
            cache[key] = jax.device_put(np.asarray(array, order="C"), self.device)
        result = cache[key]
        if kind == "shared" and self._borrowed is not None:
            # Only visit the tables this plan uses, even for a large store.
            self._borrowed.append(result)
        return result

    def many(self, refs: Sequence[tuple[str, Any]], idxs: Sequence[int], mode: str):
        return tuple(self(refs[i], mode) for i in idxs)

    # The archive schema is shared with Torch. Convert each term to the
    # native order for pose, rotamer and fused scoring. Both frontends
    # already pad connection tables to the packed block type width.
    def na_torsion(self, p):
        idx, slots = "i64_u8" if self.rotamers else "i32", NA_PARAMETER_SLOTS
        head = tuple(self(p[i], idx if i % 2 else "raw") for i in range(1, 8))
        attrs = {
            k: np.float64(self(r))
            for k, r in zip(NA_SCALAR_ATTRIBUTE_FIELDS, p[slots.stop :], strict=True)
        }
        return NaTorsionTermState((*head, *self.many(p, slots, self.fmode)), attrs)

    def radial(self, ref):
        return self(ref, self.fmode if self.raw(ref).dtype.kind == "f" else "i32")

    def fused_pair(self, lj, el):
        return tuple(map(self.radial, plan.ljlk_elec_payload(lj, el)))

    def index(self, ref):
        return self(ref, "i32")

    def real(self, ref):
        return self(ref, self.fmode)

    def hbond(self, p):
        return plan.hbond_payload(
            p, index=self.index, real=self.real, polynomial=lambda r: self(r, "poly")
        )

    def lk_ball(self, p, *, fused=False):
        tor = (lambda r: self(r, self.fmode, flat=True)) if fused else self.real
        sep = () if fused else (self.index(p[20]), self(p[21]))
        return plan.lk_ball_payload(
            p, index=self.index, real=self.real, torsion=tor, separation=sep
        )

    def native(self, spec, p):
        # Both exporters store the prepared tables in native order. Only
        # floating parameters follow scoring precision. Preserve masks and indices.
        if not self.rotamers and spec.movable:
            p = p[:-1]
        # Both paths use the same int32 connections. The fused header already
        # contains them, while standalone kernels take them as their first table.
        conn = spec.connection_index
        return self.index(p[conn]), *map(self.real, p[conn + 1 :])

    def radial_header(self, p):
        return self.index(p[0]), self(p[1]), self.index(p[2])

    def pair(self, layout, common, p):
        """Decode one pair term for either a pose or a rotamer set."""
        start = 10 if self.rotamers else 2
        if layout in ("hbond", "lk_ball"):
            hb = layout == "hbond"
            order = (0, start, 3, 4, 5) if hb else (0, 5, 4, 3, start)
            header = self.many(common, order, "i32") + self.many(p, (0, 1), "i32")
            payload = (
                (self(p[2]), self.index(p[3]), *self.hbond(p))
                if hb
                else self.lk_ball(p)
            )
            suffix = (
                self.many(common, (6,) if hb else (6, 11), "i32")
                if self.rotamers
                else ()
            )
            return (*header, *payload, *suffix)
        inds = (0, 4, 5, 6, 3, 10) if self.rotamers else (0, 2, 4, 5, 3)
        return (
            *self.many(common, inds, "i32"),
            *self.radial_header(p),
            *map(self.radial, p[plan.RADIAL_TABLES]),
        )


class _JaxRotamerScorer:
    """Zero-compile 1-pass eager DLPack rotamer scorer bound from plan tensors."""

    def __init__(
        self, st: dict[str, Any], parameters: ScoringTensorParameters, n_rot_atoms: int
    ) -> None:
        self.device = dev = parameters.device
        self.is_gpu = dev.platform == "gpu"
        dec = _RefDecoder(st, parameters, rotamers=True)
        by_name: dict[str, tuple[dict[str, Any], tuple[float, ...]]] = {}
        row = 0
        for term in st["terms"]:
            n_st = term_channel_count(term)
            tw = tuple(map(float, dec.weights[row : row + n_st]))
            row += n_st
            if not term.get("zero") and any(tw):
                by_name[term["name"]] = (term, tw)
        self._diag_cache: dict[str, jax.Array] = {}
        if not by_name:
            self.entries, self._reaches, self._local_gpu_bytes = (), (), 0
            return
        common = next(iter(by_name.values()))[0]["common"]
        self.rot = rot = plan.RotamerScoreInputs(*map(dec.index, common))
        self._n_atoms = None
        fuse_nb = all(name in by_name for name in plan.FUSED_PAIR_NAMES)
        entries, bonded_cand = [], None
        for cname, (term, tw) in by_name.items():
            p, cls = term["arguments"], _term_cls(term)
            family = cls._execution_family
            layout = cls._native.pair_layout if cls._native else None
            if layout and self._n_atoms is None:
                self._n_atoms = dec.index(p[{"lk_ball": 1, "hbond": 3}.get(layout, 2)])
            if fuse_nb and cname in plan.FUSED_PAIR_NAMES:
                if cname != plan.FUSED_PAIR_NAMES[0]:
                    continue
                (lj, lw), (el, ew) = (by_name[n] for n in plan.FUSED_PAIR_NAMES)
                lp, ep = lj["arguments"], el["arguments"]
                params = (
                    *radial_rotamer_inputs(rot),
                    *dec.radial_header(lp),
                    *dec.fused_pair(lp, ep),
                )
                w = jax.device_put(np.asarray([*lw, *ew], np.float32), dev)
                reach = max(float(lj["cutoff"]), float(el["cutoff"]))
                state = sparse._SparseScore.fused(params, w, reach, self.is_gpu)
                ev, tw = sparse._sparse_values, (1.0,)
            elif layout:
                ev = sparse._sparse_values
                state = sparse._SparseScore.pair(
                    cls,
                    dec.pair(layout, common, p),
                    _term_cutoff(term, dec),
                    rot.first_rot_block_type.shape,
                    self.is_gpu,
                )
            elif family in ("bonded", "backbone_torsion", "dunbrack", "connection"):
                dummy = None
                if family == "connection":
                    dummy = jax.device_put(np.zeros((n_rot_atoms, 3), np.float32), dev)
                p_nat = dec.native(cls._native, p)
                ev, state, bonded_cand = sparse._bind_native_rotamer_term(
                    rot, cls, family, p_nat, self.is_gpu, dummy, bonded_cand
                )
            elif family == "na_torsion":
                if not bool(dec.raw(p[0])):
                    continue
                params, attrs = dec.na_torsion(p)
                ev = sparse.sparse_na_torsion_scores
                state = (params, tuple(attrs.items()), rot.pose_for_rot)
            elif family == "residue":
                per_type = np.asarray(dec.raw(p[2]), np.float32)
                ev = sparse._residue_values
                state = sparse._residue_state(
                    per_type, dec.raw(common[6]), dec.raw(common[5]), dev
                )
            else:
                raise ValueError(f"Unsupported rotamer term in plan: {cname}")
            entries.append((tuple(range(len(tw))), tw, ev, state))
        self.entries, self._reaches = sparse._bind_entries(entries, self.is_gpu)
        diag_fns = (sparse.sparse_dunbrack_scores, sparse.sparse_na_torsion_scores)
        if any(e.evaluate in diag_fns for e in self.entries):
            # Use the archived pose indices before cache admission. Waiting
            # until the first score would also copy them back from the GPU.
            poses = check_int32(dec.raw(common[5]))
            self._diag_cache["idx"] = jax.device_put(
                sparse._diagonal_indices(poses, np), dev
            )
        self._local_gpu_bytes = dec.local_gpu_bytes(self.entries, self._diag_cache)

    def forward_sparse_entries(
        self, rot_coords: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        cands = ()
        if self._reaches:
            spheres, sites = sparse._rotamer_spheres(
                rot_coords, self.rot, self._n_atoms
            )
            cands = sparse._candidate_groups(self.rot, self._reaches, spheres, sites)
        values, indices = sparse._weighted_entries(
            rot_coords, self.entries, cands, self._diag_cache
        )
        return indices, values


def _term_cutoff(term, dec) -> float:
    cutoff, cls = float(term["cutoff"]), _term_cls(term)
    if cls._native is not None and cls._native.pair_layout == "hbond":
        cutoff = max(
            cutoff, abs(float(np.asarray(dec.raw(term["arguments"][20]))[0, 5]))
        )
    return cutoff


def _inactive(term, dec):
    return term["zero"] or (
        _term_cls(term)._execution_family == "na_torsion"
        and not dec.raw(term["arguments"][0])
    )


def _bind_pose_term(term, dec, inactive):
    """Bind standalone channels and return reusable nonspatial plan operands."""
    cls = _term_cls(term)
    family = cls._execution_family
    if inactive:
        width = term_channel_count(term)
        return (lambda x, _: (zero_scores(x, x.shape[:1]),) * width), None
    cp, p = term["common"], term["arguments"]
    if cls._native and cls._native.pair_layout:
        params = dec.pair(cls._native.pair_layout, cp, p)
        state = cls._bind_pair(params, dec.device, _term_cutoff(term, dec))
        return (lambda x, nb: cls.evaluate(state, x, neighbors=nb).values()), None
    if cls._native is not None:
        native = dec.native(cls._native, p)
        # The fused header already carries the connection table.
        payload, state = native[1:], (*dec.many(cp, (0, 2, 3), "i32"), *native)
        if family != "connection":
            state = PreciseTermState(state, dec.device.platform == "gpu")
    elif family == "na_torsion":
        state = payload = dec.na_torsion(p)
    elif family == "residue":
        state = payload = dec(p[1], dec.fmode, flat=True)
    else:
        raise ValueError(f"Unsupported whole-pose term {term['name']}")
    return (lambda x, _: cls.evaluate(state, x).values()), payload


def _bind_pose_neighbors(terms, dec):
    spatial = [t for t in terms if not t["zero"] and t.get("cutoff") is not None]
    if not spatial:
        return None
    a = spatial[0]
    topo = (*dec.many(a["common"], (0, 4, 5, 3), "i32"), dec.index(a["n_atoms"]))
    return topo, max(_term_cutoff(t, dec) for t in spatial)


def _build_jax_plan_operands(
    by_key: Mapping[str, dict[str, Any]],
    term_mask: int,
    dec: _RefDecoder,
    decoded: Mapping[str, Any],
) -> tuple[int, tuple[jax.Array, ...]] | None:
    anchor = next(iter(by_key.values()))
    cp = anchor["common"]
    poses, blocks = dec.raw(cp[3]).shape
    ports, conn_ref, sep = score_topology(by_key.values(), dec.raw)
    if ports > 12:
        return None
    if conn_ref is None:
        conns = jax.device_put(
            np.full((poses, blocks, ports, 2), -1, np.int32), dec.device
        )
    else:
        conns = dec.index(conn_ref)
    if term_mask & plan.PLAN_SPATIAL:
        near_b, bsep = dec.index(sep[0]), dec(sep[1])
    else:
        empty = InterBlockBondsepData.empty(poses, blocks, ports, n_slots=0)
        near_b, bsep = jax.device_put((empty.near_blocks, empty.bondsep), dec.device)
    header = plan.PairTopology(
        *dec.many(cp, (0, 2, 3), "i32"),
        conns,
        *dec.many(cp, (4, 5), "i32"),
        near_b,
        bsep,
        dec.index(anchor["n_atoms"]),
    )
    args = {k: t["arguments"] for k, t in by_key.items()}
    payloads = {plan.PLAN_BITS[k]: v for k, v in decoded.items() if k != "ref"}
    if term_mask & plan.PLAN_LJLK_ELEC:
        payloads[plan.PLAN_LJLK_ELEC] = dec.fused_pair(args["ljlk"], args["elec"])
    if term_mask & plan.PLAN_LK_BALL:
        payloads[plan.PLAN_LK_BALL] = dec.lk_ball(args["lk_ball"], fused=True)
    if term_mask & plan.PLAN_HBOND:
        payloads[plan.PLAN_HBOND] = dec.hbond(args["hbond"])
    if term_mask & plan.PLAN_DISULFIDE:
        has_d, downstream, values = payloads[plan.PLAN_DISULFIDE]
        payloads[plan.PLAN_DISULFIDE] = (downstream, has_d, values)
    head, tail, flags = plan.assemble_plan_operands(
        header=header, term_mask=term_mask, ref=decoded.get("ref"), payloads=payloads
    )
    return flags, (*head, *tail)


class _JaxWholePoseScorer:
    """Zero-sync WholePosePlan evaluator with fallback for extra/unweighted terms."""

    def __init__(
        self,
        st: dict[str, Any],
        parameters: ScoringTensorParameters,
        score_dtype: jnp.dtype,
    ) -> None:
        self.device = dev = parameters.device
        fmode = "f64" if score_dtype == jnp.dtype(jnp.float64) else "f32"
        dec = _RefDecoder(st, parameters, rotamers=False, fmode=fmode)
        self.coordinate_shape = tuple(int(d) for d in st["coordinate_shape"])
        w_np, terms = dec.weights, st["terms"]
        self._weights = jax.device_put(w_np.astype(score_dtype), dev)
        inactive = tuple(_inactive(t, dec) for t in terms)
        bound = [_bind_pose_term(t, dec, off) for t, off in zip(terms, inactive)]
        self._terms = tuple(ev for ev, _ in bound)
        self._neighbors = _bind_pose_neighbors(terms, dec)
        slots, self._extra_specs = plan.split_plan_terms(
            (
                (t["name"], None if inactive[i] else i, term_channel_count(t))
                for i, t in enumerate(terms)
            ),
            supported_keys=frozenset(plan.PLAN_BITS) - {"constraint"},
        )
        decoded = {
            k: bound[i][1] for k, (i, _) in slots.items() if bound[i][1] is not None
        }
        if "na_torsion" in slots:
            idx, row = slots["na_torsion"]
            payload = _jax_na_torsion_payload(
                decoded.pop("na_torsion"), dev, score_dtype
            )
            if payload is not None:
                decoded["na_torsion"] = payload
            else:
                del slots["na_torsion"]
                self._extra_specs.append(
                    (idx, row, row + term_channel_count(terms[idx]))
                )
        by_key = {k: terms[i] for k, (i, _) in slots.items()}
        term_mask, reach, count = plan.compute_plan_mask_and_reach(
            by_key, lambda k: _term_cutoff(by_key[k], dec)
        )
        built = None
        if count > 0:
            built = _build_jax_plan_operands(by_key, term_mask, dec, decoded)
        self._has_plan = built is not None
        self._plan_term_mask = term_mask if self._has_plan else 0
        if self._has_plan:
            flags, self._plan_params = built
            src, mask = plan.plan_weight_slots({k: r for k, (_, r) in slots.items()})
            w_plan = np.where(mask, w_np[src], 0).astype(score_dtype, copy=False)
            self._plan_weights = jax.device_put(w_plan, dev)
            self._plan_attrs, self._plan_ws = whole_pose_plan_options(
                self.coordinate_shape,
                score_dtype,
                self._plan_params,
                term_mask,
                flags,
                reach,
                precise=False,
            )
        fused = (self._plan_weights, self._plan_params) if self._has_plan else ()
        self._local_gpu_bytes = dec.local_gpu_bytes(self._weights, fused)

    @property
    def weights(self) -> jax.Array:
        return self._weights

    def _eval_extra(self, coords: jax.Array) -> jax.Array:
        tot = jnp.zeros((coords.shape[0],), coords.dtype, device=self.device)
        for i, r0, r1 in self._extra_specs:
            tw = self.weights[r0:r1]
            for idx, v_c in enumerate(self._terms[i](coords, None)):
                tot = tot + v_c * tw[idx]
        return tot

    def _evaluate_channels_jax(
        self, coords: jax.Array, *, apply_weights: bool
    ) -> jax.Array:
        nb = (
            None
            if self._neighbors is None
            else pose_block_neighbors(coords, *self._neighbors)
        )
        rows = [row for evaluate in self._terms for row in evaluate(coords, nb)]
        if not rows:
            return jnp.zeros((0, coords.shape[0]), coords.dtype, device=self.device)
        channels = jnp.stack(rows)
        return channels * self.weights[:, None] if apply_weights else channels

    def _total_traced(
        self, coords: jax.Array, *, sum_terms: bool, apply_weights: bool
    ) -> jax.Array:
        if sum_terms and apply_weights and self._has_plan:
            tot = whole_pose_plan_energy(
                coords, self._plan_weights, self._plan_params, **self._plan_attrs
            )
            return tot + self._eval_extra(coords) if self._extra_specs else tot
        ch = self._evaluate_channels_jax(coords, apply_weights=apply_weights)
        return jnp.sum(ch, axis=0) if sum_terms else ch

    def eval_eager(
        self, live: jax.Array, *, needs_grad: bool, sum_terms: bool, apply_weights: bool
    ) -> tuple[jax.Array, jax.Array | None]:
        if sum_terms and apply_weights and self._has_plan and not self._extra_specs:
            e_spec = _S((live.shape[0],), live.dtype)
            outs = (e_spec, _S(live.shape, live.dtype)) if needs_grad else e_spec
            res = dlpack_call_ffi(
                "tmol_whole_pose_plan",
                (live, self._plan_weights, *self._plan_params),
                outs,
                scratch=(_workspace_spec(self._plan_ws[int(needs_grad)]),),
                attrs=self._plan_attrs,
            )
            return res if needs_grad else (res, None)
        if needs_grad and sum_terms:
            e, g = jax.value_and_grad(
                lambda z: self._total_traced(
                    z, sum_terms=True, apply_weights=apply_weights
                ).sum()
            )(live)
            # A constant score gives an uncommitted zero gradient. Bind it
            # before the native reconstruction kernels consume its buffer.
            return e.reshape((live.shape[0],)), jax.device_put(g, self.device)
        return (
            self._total_traced(live, sum_terms=sum_terms, apply_weights=apply_weights),
            None,
        )

    def __call__(
        self, coords: jax.Array, *, sum_terms: bool = True, apply_weights: bool = True
    ) -> jax.Array:
        validate_pose_coords(
            coords,
            self.coordinate_shape,
            self.device,
            self.weights.dtype,
            tracers=jax.core.Tracer,
        )
        if isinstance(coords, jax.core.Tracer):
            return self._total_traced(
                coords, sum_terms=sum_terms, apply_weights=apply_weights
            )
        return self.eval_eager(
            coords, needs_grad=False, sum_terms=sum_terms, apply_weights=apply_weights
        )[0]
