"""Bind portable score records to JAX whole-pose and sparse rotamer kernels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.pose.bond_separation import InterBlockBondsepData
from tmol_core.scoring.channels import term_name
from tmol_core.scoring.na_torsion_params import NA_SCALAR_ATTRIBUTE_FIELDS
from tmol_core.scoring.plan import (
    FUSED_PAIR_NAMES,
    PairTopology,
    PLAN_BITS,
    PLAN_BONDED_BITS,
    PLAN_DISULFIDE,
    PLAN_SPATIAL,
    PLAN_HBOND,
    PLAN_LJLK_ELEC,
    PLAN_LK_BALL,
    PLAN_METAL,
    PLAN_NA_TORSION,
    RADIAL_TABLES,
    RotamerScoreInputs,
    assemble_plan_operands,
    compute_plan_mask_and_reach,
    hbond_payload,
    ljlk_elec_payload,
    lk_ball_payload,
    plan_weight_slots,
    split_plan_terms,
)
from tmol_core.scoring.score_record import (
    ScoreRecord,
    NA_PARAMETER_SLOTS,
    score_term_class,
    score_topology,
    term_channel_count,
)
from tmol_core.scoring.tensor_energy import validate_pose_coords
from tmol_jax._dlpack import dlpack_call_ffi
from tmol_jax._ffi import encode_i64
from tmol_jax.pack.scoring import (
    _bind_entries,
    _bind_backbone,
    _bind_bonded,
    _bind_connection,
    _bind_dunbrack,
    _bonded_candidates,
    _candidate_groups,
    _diagonal_indices,
    _rotamer_spheres,
    _weighted_entries,
    _SparseScore,
    _residue_values,
    _residue_state,
    _sparse_values,
    sparse_bonded_scores,
    sparse_dunbrack_scores,
    sparse_na_torsion_scores,
)
from tmol_jax.score._execution import zero_scores
from tmol_jax.score._native import (
    PreciseTermState,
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


def _convert_mode(raw: np.ndarray, mode: str) -> np.ndarray:
    if mode == "i32":
        return check_int32(raw, "scoring index exceeds int32")
    if mode in ("f32", "f64") and raw.dtype.kind == "f":
        return raw.astype(np.float32 if mode == "f32" else np.float64, copy=False)
    if mode == "poly":
        return np.ascontiguousarray(raw, dtype=np.float64).view(np.uint8)
    if mode == "i64_u8":
        return encode_i64(raw)
    if raw.dtype == np.int64:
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
        self.rotamers = rotamers
        self.local_np = state["tensors"]
        self.parameters = parameters
        self.device = parameters.device
        self.fmode = fmode
        self.local_arrays: dict[tuple[str, str], jax.Array] = {}
        self._borrowed = []
        self.weights = np.asarray(self.raw(state["weights"]))
        if self.weights.shape != (sum(map(term_channel_count, state["terms"])),):
            raise ValueError("Incompatible scoring weights")

    def local_gpu_bytes(self, *prepared):
        if self.device.platform != "gpu":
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
        if kind == "scalar":
            return item
        tables, _ = self._tables(kind)
        return tables[item]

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
        if kind == "shared":
            # Only visit the tables this plan uses, even for a large store.
            self._borrowed.append(result)
        return result

    def many(
        self, refs: Sequence[tuple[str, Any]], idxs: Sequence[int], mode: str
    ) -> tuple[Any, ...]:
        return tuple(self(refs[i], mode) for i in idxs)

    # The archive schema is shared with Torch. Convert each term to the
    # native order for pose, rotamer and fused scoring. Both frontends
    # already pad connection tables to the packed block type width.
    def na_torsion(self, p):
        index = "i64_u8" if self.rotamers else "i32"
        return NaTorsionTermState(
            (
                self(p[1], index),
                self(p[2]),
                self(p[3], index),
                self(p[4]),
                self(p[5], index),
                self(p[6]),
                self(p[7], index),
                *self.many(p, NA_PARAMETER_SLOTS, self.fmode),
            ),
            {
                name: np.float64(self(ref))
                for name, ref in zip(
                    NA_SCALAR_ATTRIBUTE_FIELDS,
                    p[NA_PARAMETER_SLOTS.stop :],
                    strict=True,
                )
            },
        )

    def radial(self, ref):
        return self(ref, self.fmode if self.raw(ref).dtype.kind == "f" else "i32")

    def fused_pair(self, lj, el):
        return tuple(map(self.radial, ljlk_elec_payload(lj, el)))

    def index(self, ref):
        return self(ref, "i32")

    def real(self, ref):
        return self(ref, self.fmode)

    def hbond(self, p):
        return hbond_payload(
            p, index=self.index, real=self.real, polynomial=lambda r: self(r, "poly")
        )

    def flat_float(self, ref):
        return self(ref, self.fmode, flat=True)

    def lk_ball(self, p, *, fused=False):
        return lk_ball_payload(
            p,
            index=self.index,
            real=self.real,
            torsion=self.flat_float if fused else self.real,
            separation=() if fused else (self.index(p[20]), self(p[21])),
        )

    def native(self, name, p, *, fused=False):
        # Both exporters store the prepared tables in native order. Only
        # floating parameters follow scoring precision. Preserve masks and indices.
        spec = score_term_class(EnergyTerm, name)._native
        if not self.rotamers and spec.movable:
            p = p[:-1]
        # Both paths use the same int32 connections. The fused header already
        # contains them, while standalone kernels take them as their first table.
        conn = spec.connection_index
        tables = tuple(map(self.real, p[conn + 1 :]))
        return tables if fused else (self.index(p[conn]), *tables)

    def pair(self, layout, common, p):
        """Decode one pair term for either a pose or a rotamer set."""
        start = 10 if self.rotamers else 2
        if layout == "hbond":
            return (
                *self.many(common, (0, start, 3, 4, 5), "i32"),
                *self.many(p, (0, 1), "i32"),
                self(p[2]),
                self(p[3], "i32"),
                *self.hbond(p),
                *self.many(common, (6,) if self.rotamers else (), "i32"),
            )
        if layout == "lk_ball":
            return (
                *self.many(common, (0, 5, 4, 3, start), "i32"),
                *self.many(p, (0, 1), "i32"),
                *self.lk_ball(p),
                *self.many(common, (6, 11) if self.rotamers else (), "i32"),
            )
        indices = (0, 4, 5, 6, 3, 10) if self.rotamers else (0, 2, 4, 5, 3)
        return (
            *self.many(common, indices, "i32"),
            self(p[0], "i32"),
            self(p[1]),
            self.index(p[2]),
            *map(self.radial, p[RADIAL_TABLES]),
        )


class _JaxRotamerScorer:
    """Zero-compile 1-pass eager DLPack rotamer scorer bound from plan tensors."""

    def __init__(  # noqa: C901
        self,
        st: dict[str, Any],
        parameters: ScoringTensorParameters,
        n_rot_atoms: int,
    ) -> None:
        self.device = dev = parameters.device
        self.is_gpu = dev.platform == "gpu"
        dec = _RefDecoder(st, parameters, rotamers=True)
        by_name: dict[str, tuple[dict[str, Any], tuple[float, ...]]] = {}
        row = 0
        for term in st["terms"]:
            n_st = term_channel_count(term)
            tw = tuple(float(x) for x in dec.weights[row : row + n_st])
            row += n_st
            if not term.get("zero") and any(tw):
                by_name[term["name"]] = (term, tw)

        entries = []

        def add(evaluate, state, weights):
            entries.append((tuple(range(len(weights))), weights, evaluate, state))

        self._diag_cache: dict[str, jax.Array] = {}
        if not by_name:
            self.entries, self._reaches = (), ()
            self._local_gpu_bytes = 0
            return

        common = next(iter(by_name.values()))[0]["common"]
        self.rot = rot = RotamerScoreInputs(*(dec(x, "i32") for x in common))

        self._n_atoms = None

        fuse_nb = all(name in by_name for name in FUSED_PAIR_NAMES)
        bonded_cand: tuple[jax.Array, jax.Array] | None = None

        for cname, (term, tw) in by_name.items():
            p = term["arguments"]
            cls = score_term_class(EnergyTerm, cname)
            family = cls._execution_family
            layout = cls._native.pair_layout if cls._native else None
            if layout and self._n_atoms is None:
                slot = {"lk_ball": 1, "hbond": 3}.get(layout, 2)
                self._n_atoms = dec.index(p[slot])
            if fuse_nb and cname in FUSED_PAIR_NAMES:
                if cname != FUSED_PAIR_NAMES[0]:
                    continue
                (lj, lw), (el, ew) = (by_name[name] for name in FUSED_PAIR_NAMES)
                lp, ep = lj["arguments"], el["arguments"]
                reach = max(float(lj["cutoff"]), float(el["cutoff"]))
                params = (
                    *radial_rotamer_inputs(rot),
                    dec(lp[0], "i32"),
                    dec(lp[1]),
                    dec(lp[2], "i32"),
                    *dec.fused_pair(lp, ep),
                )
                weights = jax.device_put(np.asarray([*lw, *ew], np.float32), dev)
                add(
                    _sparse_values,
                    _SparseScore.fused(params, weights, reach, self.is_gpu),
                    (1.0,),
                )
            elif layout:
                params = dec.pair(layout, common, p)
                state = _SparseScore.pair(
                    cls,
                    params,
                    _term_cutoff(term, dec),
                    rot.first_rot_block_type.shape,
                    self.is_gpu,
                )
                add(_sparse_values, state, tw)
            elif family in ("bonded", "backbone_torsion", "dunbrack"):
                params = dec.native(cname, p)
                if family == "dunbrack":
                    add(
                        sparse_dunbrack_scores,
                        _bind_dunbrack(rot, params, self.is_gpu),
                        tw,
                    )
                    continue
                if family == "bonded":
                    if bonded_cand is None:
                        bonded_cand = _bonded_candidates(rot, params[0])
                    state = _bind_bonded(rot, cls, params, bonded_cand)
                else:
                    state = _bind_backbone(rot, cls, params, self.is_gpu)
                add(sparse_bonded_scores, state, tw)
            elif family == "connection":
                params = dec.native(cname, p)
                dummy = jax.device_put(np.zeros((n_rot_atoms, 3), np.float32), dev)
                add(sparse_bonded_scores, _bind_connection(rot, cls, params, dummy), tw)
            elif family == "na_torsion":
                if not bool(dec.raw(p[0])):
                    continue
                params, attrs = dec.na_torsion(p)
                add(
                    sparse_na_torsion_scores,
                    (params, tuple(attrs.items()), rot.pose_for_rot),
                    tw,
                )
            elif family == "residue":
                per_type = np.asarray(dec.raw(p[2]), dtype=np.float32)
                state = _residue_state(
                    per_type, dec.raw(common[6]), dec.raw(common[5]), dev
                )
                add(_residue_values, state, tw)
            else:
                raise ValueError(f"Unsupported rotamer term in plan: {cname}")

        self.entries, self._reaches = _bind_entries(entries, self.is_gpu)
        if any(
            entry.evaluate in (sparse_dunbrack_scores, sparse_na_torsion_scores)
            for entry in self.entries
        ):
            # Use the archived pose indices before cache admission. Waiting
            # until the first score would also copy them back from the GPU.
            poses = check_int32(dec.raw(common[5]))
            self._diag_cache["idx"] = jax.device_put(_diagonal_indices(poses, np), dev)
        self._local_gpu_bytes = dec.local_gpu_bytes(self.entries, self._diag_cache)

    def forward_sparse_entries(
        self, rot_coords: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        candidates = ()
        if self._reaches:
            spheres, sites = _rotamer_spheres(rot_coords, self.rot, self._n_atoms)
            candidates = _candidate_groups(self.rot, self._reaches, spheres, sites)
        values, indices = _weighted_entries(
            rot_coords, self.entries, candidates, self._diag_cache
        )
        return indices, values


def _term_cutoff(term, dec) -> float:
    cutoff = float(term["cutoff"])
    cls = score_term_class(EnergyTerm, term["name"])
    if cls._native is not None and cls._native.pair_layout == "hbond":
        glob = np.asarray(dec.raw(term["arguments"][20]))
        cutoff = max(cutoff, abs(float(glob[0, 5])))
    return cutoff


def _bind_pose_term(term, dec):
    """Prepare standalone channels before a JAX transform can trace any tables."""
    cname = term["name"]
    cls = score_term_class(EnergyTerm, cname)
    family = cls._execution_family
    if term["zero"] or (family == "na_torsion" and not dec.raw(term["arguments"][0])):
        width = term_channel_count(term)
        return lambda x, _: (zero_scores(x, x.shape[:1]),) * width
    cp, p = term["common"], term["arguments"]
    if cls._native and cls._native.pair_layout:
        params = dec.pair(cls._native.pair_layout, cp, p)
        state = cls._bind_pair(params, dec.device, _term_cutoff(term, dec))
        return lambda x, nb: cls.evaluate(state, x, neighbors=nb).values()
    if cls._native is not None:
        state = (*dec.many(cp, (0, 2, 3), "i32"), *dec.native(cname, p))
        if family != "connection":
            state = PreciseTermState(state, dec.device.platform == "gpu")
    elif family == "na_torsion":
        state = dec.na_torsion(p)
    elif family == "residue":
        state = dec.flat_float(p[1])
    else:
        raise ValueError(f"Unsupported whole-pose term {cname}")
    return lambda x, _: cls.evaluate(state, x).values()


def _bind_pose_neighbors(terms, dec):
    spatial = [t for t in terms if not t["zero"] and t.get("cutoff") is not None]
    if not spatial:
        return None
    anchor = spatial[0]
    topology = (
        *dec.many(anchor["common"], (0, 4, 5, 3), "i32"),
        dec.index(anchor["n_atoms"]),
    )
    return topology, max(_term_cutoff(t, dec) for t in spatial)


def _build_jax_plan_operands(
    by_key: Mapping[str, tuple[dict[str, Any], int]],
    term_mask: int,
    dec: _RefDecoder,
    pre_payloads: Mapping[int, tuple[jax.Array, ...]],
) -> tuple[int, tuple[jax.Array, ...]] | None:
    anchor = next(iter(by_key.values()))[0]
    cp = anchor["common"]
    poses, blocks = dec.raw(cp[3]).shape
    ports, conn_ref, sep = score_topology(
        (term for term, _ in by_key.values()), dec.raw
    )
    if ports > 12:
        return None
    conns = (
        dec(conn_ref, "i32")
        if conn_ref is not None
        else jax.device_put(
            np.full((poses, blocks, ports, 2), -1, np.int32), dec.device
        )
    )
    if term_mask & PLAN_SPATIAL:
        near_b, bsep = dec(sep[0], "i32"), dec(sep[1])
    else:
        empty = InterBlockBondsepData.empty(poses, blocks, ports, n_slots=0)
        near_b, bsep = jax.device_put((empty.near_blocks, empty.bondsep), dec.device)
    header = PairTopology(
        *dec.many(cp, (0, 2, 3), "i32"),
        conns,
        *dec.many(cp, (4, 5), "i32"),
        near_b,
        bsep,
        dec(anchor["n_atoms"], "i32"),
    )
    args = {key: term["arguments"] for key, (term, _) in by_key.items()}
    payloads = dict(pre_payloads)
    if term_mask & PLAN_LJLK_ELEC:
        payloads[PLAN_LJLK_ELEC] = dec.fused_pair(args["ljlk"], args["elec"])
    if term_mask & PLAN_LK_BALL:
        payloads[PLAN_LK_BALL] = dec.lk_ball(args["lk_ball"], fused=True)
    if term_mask & PLAN_HBOND:
        payloads[PLAN_HBOND] = dec.hbond(args["hbond"])
    for key, bit in PLAN_BONDED_BITS.items():
        if term_mask & bit:
            payloads[bit] = dec.native(term_name(key), args[key], fused=True)
    if term_mask & PLAN_DISULFIDE:
        has_d, downstream, values = dec.native(
            term_name("disulfide"), args["disulfide"], fused=True
        )
        payloads[PLAN_DISULFIDE] = (downstream, has_d, values)
    if term_mask & PLAN_METAL:
        payloads[PLAN_METAL] = dec.native(term_name("metal"), args["metal"], fused=True)
    head, tail, flags = assemble_plan_operands(
        header=header,
        term_mask=term_mask,
        ref=dec.flat_float(args["ref"][1]) if "ref" in args else None,
        payloads=payloads,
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

        w_np = dec.weights
        self._weights = jax.device_put(w_np.astype(score_dtype), dev)
        terms = st["terms"]
        self._terms = tuple(_bind_pose_term(t, dec) for t in terms)
        self._neighbors = _bind_pose_neighbors(terms, dec)
        jax_plan_keys = frozenset(PLAN_BITS) - {"constraint"}

        def _is_inactive(term: dict[str, Any]) -> bool:
            if term["zero"]:
                return True
            cls = score_term_class(EnergyTerm, term["name"])
            return cls._execution_family == "na_torsion" and not bool(
                dec.raw(term["arguments"][0])
            )

        slots, self._extra_specs = split_plan_terms(
            (
                (t["name"], None if _is_inactive(t) else i, term_channel_count(t))
                for i, t in enumerate(terms)
            ),
            supported_keys=jax_plan_keys,
        )
        pre_payloads: dict[int, tuple[jax.Array, ...]] = {}
        if "na_torsion" in slots:
            idx, row = slots["na_torsion"]
            na_params, na_attrs = dec.na_torsion(terms[idx]["arguments"])
            pucker_temp, blend_sdev = (
                float(na_attrs[k]) for k in NA_SCALAR_ATTRIBUTE_FIELDS
            )
            if (
                len(na_params) == 22
                and math.isfinite(pucker_temp)
                and pucker_temp > 0.0
                and math.isfinite(blend_sdev)
                and blend_sdev > 0.0
            ):
                scalars = jax.device_put(
                    np.asarray([pucker_temp, blend_sdev], dtype=score_dtype), dev
                )
                pre_payloads[PLAN_NA_TORSION] = (*na_params, scalars)
            else:
                del slots["na_torsion"]
                self._extra_specs.append(
                    (idx, row, row + term_channel_count(terms[idx]))
                )
        by_key = {key: (terms[i], row) for key, (i, row) in slots.items()}
        term_mask, shared_reach, count = compute_plan_mask_and_reach(
            by_key, lambda key: _term_cutoff(by_key[key][0], dec)
        )
        built = (
            _build_jax_plan_operands(by_key, term_mask, dec, pre_payloads)
            if count > 0
            else None
        )
        self._has_plan = built is not None
        self._plan_term_mask = term_mask if self._has_plan else 0
        if self._has_plan:
            flags, self._plan_params = built
            src, mask = plan_weight_slots({k: r for k, (_, r) in by_key.items()})
            self._plan_weights = jax.device_put(
                np.where(mask, w_np[src], 0).astype(score_dtype), dev
            )
            self._plan_attrs, self._plan_ws = whole_pose_plan_options(
                self.coordinate_shape,
                score_dtype,
                self._plan_params,
                term_mask,
                flags,
                shared_reach,
                precise=False,
            )
        fused = (self._plan_weights, self._plan_params) if self._has_plan else ()
        self._local_gpu_bytes = dec.local_gpu_bytes(self.weights, fused)

    @property
    def weights(self) -> jax.Array:
        """Fixed export weights, also used to build the fused plan's weight rows."""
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
        shared_nb = (
            pose_block_neighbors(coords, *self._neighbors)
            if self._neighbors is not None
            else None
        )
        rows = [row for evaluate in self._terms for row in evaluate(coords, shared_nb)]
        if not rows:
            return jnp.zeros((0, coords.shape[0]), coords.dtype, device=self.device)
        channels = jnp.stack(rows)
        return channels * self.weights[:, None] if apply_weights else channels

    def _total_traced(
        self, coords: jax.Array, *, sum_terms: bool, apply_weights: bool
    ) -> jax.Array:
        if sum_terms and apply_weights and self._has_plan:
            tot = whole_pose_plan_energy(
                coords,
                self._plan_weights,
                self._plan_params,
                **self._plan_attrs,
            )
            return tot + self._eval_extra(coords) if self._extra_specs else tot
        ch = self._evaluate_channels_jax(coords, apply_weights=apply_weights)
        return jnp.sum(ch, axis=0) if sum_terms else ch

    def eval_eager(
        self,
        live: jax.Array,
        *,
        needs_grad: bool,
        sum_terms: bool,
        apply_weights: bool,
    ) -> tuple[jax.Array, jax.Array | None]:
        if sum_terms and apply_weights and self._has_plan and not self._extra_specs:
            e_spec = jax.ShapeDtypeStruct((live.shape[0],), live.dtype)
            ws_spec = jax.ShapeDtypeStruct((self._plan_ws[int(needs_grad)],), np.uint8)
            outputs = (
                (e_spec, jax.ShapeDtypeStruct(live.shape, live.dtype))
                if needs_grad
                else e_spec
            )
            result = dlpack_call_ffi(
                "tmol_whole_pose_plan",
                (live, self._plan_weights, *self._plan_params),
                outputs,
                scratch=(ws_spec,),
                attrs=self._plan_attrs,
            )
            return result if needs_grad else (result, None)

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
        self,
        coords: jax.Array,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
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
