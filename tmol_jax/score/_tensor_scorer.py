"""Bind portable score records to JAX whole-pose and sparse rotamer kernels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.io.tensor_plan import RotamerScoreInputs
from tmol_core.pose.bond_separation import InterBlockBondsepData
from tmol_core.scoring.channels import NATIVE_SCORES, term_name
from tmol_core.scoring.na_torsion_params import NA_SCALAR_ATTRIBUTE_FIELDS
from tmol_core.scoring.plan import (
    PairTopology,
    PLAN_BONDED_SPECS,
    PLAN_SPATIAL,
    PLAN_HBOND,
    PLAN_LJLK_ELEC,
    PLAN_LK_BALL,
    PLAN_SPEC_BY_CLASSNAME,
    assemble_plan_operands,
    compute_plan_mask_and_reach,
    hbond_payload,
    ljlk_elec_payload,
    lk_ball_payload,
    plan_weight_slots,
)
from tmol_core.scoring.score_record import (
    ScoreRecord,
    NA_PARAMETER_SLOTS,
    PAIR_LAYOUT,
    RESIDUE_NAMES,
    score_term_classes,
    score_topology,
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
    _rot_common,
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
from tmol_jax.score._native import (
    PreciseTermState,
    register,
    whole_pose_plan_energy,
    whole_pose_plan_options,
)
from tmol_jax.score import terms
from tmol_jax.score.terms import (
    NonbondedState,
    NaTorsionEnergyTerm,
    NaTorsionTermState,
    pose_block_neighbors,
)

if TYPE_CHECKING:
    from tmol_jax.score.tensor_energy import ScoringTensorParameters

_NATIVE_TERMS = score_term_classes(terms, NATIVE_SCORES)


def _term_lanes(term: dict[str, Any]) -> int:
    return int(term["shape"][0]) if term.get("zero") else int(term["n_score_types"])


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
        self.weights = np.asarray(self.raw(state["weights"]))
        if self.weights.shape != (sum(map(_term_lanes, state["terms"])),):
            raise ValueError("Incompatible scoring weights")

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

    def __call__(self, ref: tuple[str, Any], mode: str = "raw") -> Any:
        kind, item = ref
        if kind == "scalar":
            return item
        tables, cache = self._tables(kind)
        key = (mode, item)
        if key not in cache:
            array = _convert_mode(tables[item], mode)
            cache[key] = jax.device_put(np.asarray(array, order="C"), self.device)
        return cache[key]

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

    def nonbonded(self, p, *, elec):
        if elec:
            return (
                *self.many(p, (2, 4, 5, 8), "i32"),
                self(p[3], self.fmode),
                *self.many(p, (6, 7), "i32"),
                self(p[9], self.fmode),
            )
        return (
            *self.many(p, (2, 6, 7, 9, 5, 8), "i32"),
            *self.many(p, (10, 11), self.fmode),
        )

    def fused_pair(self, lj, el):
        return tuple(
            self(ref, self.fmode if self.raw(ref).dtype.kind == "f" else "i32")
            for ref in ljlk_elec_payload(lj, el)
        )

    def index(self, ref):
        return self(ref, "i32")

    def real(self, ref):
        return self(ref, self.fmode)

    def hbond(self, p):
        return hbond_payload(
            p, index=self.index, real=self.real, polynomial=lambda r: self(r, "poly")
        )

    def flat_float(self, ref):
        # Reshape on the host to avoid a JAX compilation per input shape.
        return jax.device_put(
            _convert_mode(self.raw(ref), self.fmode).reshape(-1), self.device
        )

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
        spec = _NATIVE_TERMS[name]._native
        if not self.rotamers and spec.movable:
            p = p[:-1]
        # The fused header already contains the connections.
        start = int(spec.block_type_prefix) + int(fused)
        return tuple(self(ref, self.fmode) for ref in p[start:])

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
            *self.nonbonded(p, elec=layout == "elec"),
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
            n_st = _term_lanes(term)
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
            return

        common = next(iter(by_name.values()))[0]["common"]
        self.rot = rot = RotamerScoreInputs(*(dec(x, "i32") for x in common))

        for name, layout in PAIR_LAYOUT.items():
            if name in by_name:
                slot = {"lk_ball": 1, "hbond": 3}.get(layout, 2)
                self._n_atoms = dec(by_name[name][0]["arguments"][slot], "i32")
                break

        fuse_nb = "LJLK" in by_name and "Elec" in by_name
        precise = "_precise" if self.is_gpu else ""
        bonded_cand: tuple[jax.Array, jax.Array] | None = None

        for cname, (term, tw) in by_name.items():
            p = term["arguments"]
            cls = _NATIVE_TERMS.get(cname)
            family = cls._native.family if cls is not None else None
            if fuse_nb and cname in ("LJLK", "Elec"):
                if cname == "Elec":
                    continue
                (lj, lw), (el, ew) = by_name["LJLK"], by_name["Elec"]
                lp, ep = lj["arguments"], el["arguments"]
                reach = max(float(lj["cutoff"]), float(el["cutoff"]))
                params = (
                    *_rot_common(rot),
                    dec(lp[0], "i32"),
                    dec(lp[1]),
                    dec(lp[2], "i32"),
                    *dec.fused_pair(lp, ep),
                    jax.device_put(np.asarray([*lw, *ew], np.float32), dev),
                )
                target = "tmol_rotamer_nonbonded_weighted" + precise
                add(
                    _sparse_values,
                    _SparseScore(target, 1, params, reach),
                    (1.0,),
                )
            elif cname in PAIR_LAYOUT:
                params = dec.pair(PAIR_LAYOUT[cname], common, p)
                state = _SparseScore.pair(
                    cls,
                    params,
                    float(term["cutoff"]),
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
            elif cname == "NaTorsion":
                if not bool(dec.raw(p[0])):
                    continue
                params, attrs = dec.na_torsion(p)
                add(
                    sparse_na_torsion_scores,
                    (params, tuple(attrs.items()), rot.pose_for_rot),
                    tw,
                )
            elif cname in RESIDUE_NAMES:
                per_type = np.asarray(dec.raw(p[2]), dtype=np.float32)
                state = _residue_state(
                    per_type, dec.raw(common[6]), dec.raw(common[5]), dev
                )
                add(_residue_values, state, tw)
            else:
                raise ValueError(f"Unsupported rotamer term in plan: {cname}")

        self.entries, self._reaches = _bind_entries(entries, self.is_gpu)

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


def _eval_single_pose_term_jax(  # noqa: C901
    term: dict[str, Any],
    coords: jax.Array,
    dec: _RefDecoder,
    *,
    is_gpu: bool,
    shared_nb: jax.Array | None = None,
) -> list[jax.Array]:
    n_st = _term_lanes(term)
    if term.get("zero"):
        z = jnp.zeros((coords.shape[0],), dtype=coords.dtype)
        return [z for _ in range(n_st)]
    cname, cp, p = term["name"], term["common"], term["arguments"]
    cls = _NATIVE_TERMS.get(cname)
    if cls is not None:
        register(cls._target)
    layout = PAIR_LAYOUT.get(cname)
    if layout:
        params = dec.pair(layout, cp, p)
        if layout == "hbond":
            state = PreciseTermState(params, is_gpu)
        else:
            state = NonbondedState(
                params, float(term["cutoff"]), is_gpu and layout != "elec"
            )
        return list(cls.evaluate(state, coords, neighbors=shared_nb).values())
    if cls is not None:
        state = (*dec.many(cp, (0, 2, 3), "i32"), *dec.native(cname, p))
        if cls._native.family != "connection":
            state = PreciseTermState(state, is_gpu)
        return list(cls.evaluate(state, coords).values())
    if cname == "NaTorsion":
        if not bool(dec.raw(p[0])):
            z = jnp.zeros((coords.shape[0],), dtype=coords.dtype)
            return [z, z]
        register("tmol_na_torsion")
        na_s = dec.na_torsion(p)
        return list(NaTorsionEnergyTerm.evaluate(na_s, coords).values())
    if cname in RESIDUE_NAMES:
        return [dec.flat_float(p[1])]
    raise ValueError(f"Unsupported whole-pose term {cname}")


def _build_jax_plan_operands(
    by_name: Mapping[str, tuple[dict[str, Any], int]],
    term_mask: int,
    dec: _RefDecoder,
) -> tuple[int, tuple[jax.Array, ...]]:
    anchor = next(iter(by_name.values()))[0]
    cp = anchor["common"]
    poses, blocks = dec.raw(cp[3]).shape
    ports, conn_ref, sep = score_topology(
        (term for term, _ in by_name.values()), dec.raw
    )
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
    args = {name: term["arguments"] for name, (term, _) in by_name.items()}
    payloads = {}
    if term_mask & PLAN_LJLK_ELEC:
        payloads[PLAN_LJLK_ELEC] = dec.fused_pair(args["LJLK"], args["Elec"])
    if term_mask & PLAN_LK_BALL:
        payloads[PLAN_LK_BALL] = dec.lk_ball(args["LKBall"], fused=True)
    if term_mask & PLAN_HBOND:
        payloads[PLAN_HBOND] = dec.hbond(args["HBond"])
    for spec in PLAN_BONDED_SPECS:
        if term_mask & spec.bit:
            name = term_name(spec.key)
            p = args[name]
            payloads[spec.bit] = dec.native(name, p, fused=True)
    head, tail, flags = assemble_plan_operands(
        header=header,
        term_mask=term_mask,
        ref=dec.flat_float(args["Ref"][1]) if "Ref" in args else None,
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
        self.is_gpu = dev.platform == "gpu"
        fmode = "f64" if score_dtype == jnp.dtype(jnp.float64) else "f32"
        self._dec = dec = _RefDecoder(st, parameters, rotamers=False, fmode=fmode)
        self.coordinate_shape = tuple(int(d) for d in st["coordinate_shape"])

        w_np = dec.weights
        self.weights = jax.device_put(w_np.astype(score_dtype), dev)
        self._raw_terms = list(st["terms"])

        by_name: dict[str, tuple[dict[str, Any], int]] = {}
        self._extra_specs: list[tuple[dict[str, Any], int, int]] = []
        row = 0
        for term in self._raw_terms:
            n_st = _term_lanes(term)
            if not term.get("zero"):
                cname = term["name"]
                if cname in PLAN_SPEC_BY_CLASSNAME and cname not in by_name:
                    by_name[cname] = (term, row)
                else:
                    self._extra_specs.append((term, row, row + n_st))
            row += n_st

        if not ("LJLK" in by_name and "Elec" in by_name):
            for solo in ("LJLK", "Elec"):
                if solo in by_name:
                    t_s, r_s = by_name.pop(solo)
                    self._extra_specs.append((t_s, r_s, r_s + _term_lanes(t_s)))

        by_key = {
            PLAN_SPEC_BY_CLASSNAME[name].key: data for name, data in by_name.items()
        }
        term_mask, shared_reach, count = compute_plan_mask_and_reach(
            by_key, lambda key: by_key[key][0]["cutoff"]
        )
        self._has_plan = count > 0
        if self._has_plan:
            src, mask = plan_weight_slots({k: r for k, (_, r) in by_key.items()})
            self._plan_weights = jax.device_put(
                np.where(mask, w_np[src], 0).astype(score_dtype), dev
            )
            flags, self._plan_params = _build_jax_plan_operands(by_name, term_mask, dec)
            self._plan_attrs, self._plan_ws = whole_pose_plan_options(
                self.coordinate_shape,
                score_dtype,
                self._plan_params,
                term_mask,
                flags,
                shared_reach,
                precise=False,
            )

    @property
    def _local_gpu_bytes(self) -> int:
        return (
            sum(int(a.nbytes) for a in self._dec.local_arrays.values())
            if self.is_gpu
            else 0
        )

    def _eval_extra(self, coords: jax.Array) -> jax.Array:
        tot = jnp.zeros((coords.shape[0],), dtype=coords.dtype)
        for term, r0, r1 in self._extra_specs:
            tw = self.weights[r0:r1]
            vals = _eval_single_pose_term_jax(
                term, coords, self._dec, is_gpu=self.is_gpu
            )
            for idx, v_c in enumerate(vals):
                tot = tot + v_c * tw[idx]
        return tot

    def _evaluate_channels_jax(
        self, coords: jax.Array, *, apply_weights: bool
    ) -> jax.Array:
        spatial = [
            t
            for t in self._raw_terms
            if not t.get("zero") and t.get("cutoff") is not None
        ]
        shared_nb: jax.Array | None = None
        if spatial:
            anc = spatial[0]
            nb_topo = (
                *self._dec.many(anc["common"], (0, 4, 5, 3), "i32"),
                self._dec(anc["n_atoms"], "i32"),
            )
            shared_nb = pose_block_neighbors(
                coords, nb_topo, max(float(t["cutoff"]) for t in spatial)
            )
        rows = []
        for term in self._raw_terms:
            rows.extend(
                _eval_single_pose_term_jax(
                    term, coords, self._dec, is_gpu=self.is_gpu, shared_nb=shared_nb
                )
            )
        if not rows:
            return jnp.zeros((0, coords.shape[0]), coords.dtype)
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
            return jnp.atleast_1d(e).reshape((live.shape[0],)), g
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
