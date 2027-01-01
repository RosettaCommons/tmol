"""Bind portable score records to JAX whole-pose and sparse rotamer kernels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence  # noqa: F401
from functools import partialmethod as _partialmethod
from typing import Any, TYPE_CHECKING  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.pose.bond_separation import InterBlockBondsepData
from tmol_core.scoring import plan
from tmol_core.scoring.na_torsion_params import NA_SCALAR_ATTRIBUTE_FIELDS
from tmol_core.scoring.score_record import NA_PARAMETER_SLOTS, ScoreRecord
from tmol_core.scoring.score_record import (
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
)
from tmol_jax.score._native import whole_pose_plan_energy, whole_pose_plan_options
from tmol_jax.score.energy_term import EnergyTerm
from tmol_jax.score.terms import (
    NaTorsionTermState,
    pose_block_neighbors,
    radial_rotamer_inputs,
)

if TYPE_CHECKING:
    from tmol_jax.score.tensor_energy import ScoringTensorParameters  # noqa: F401

_S, _put = jax.ShapeDtypeStruct, jax.device_put


def _term_cls(term):
    return score_term_class(EnergyTerm, term["name"])


def _convert_mode(raw, mode):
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
    arrs = {id(a): a for a in jax.tree.leaves(trees) if isinstance(a, jax.Array)}
    for a in shared:
        arrs.pop(id(a), None)
    return sum(a.nbytes for a in arrs.values())


class _RefDecoder:
    """Resolve local and shared score tables once per device representation."""

    def __init__(self, state, parameters, *, rotamers, fmode="f32"):
        ScoreRecord.validate(state, parameters, rotamers=rotamers)
        self.rotamers, self.local_np = rotamers, state["tensors"]
        self.parameters, self.device, self.fmode = parameters, parameters.device, fmode
        self.local_arrays = {}
        self._borrowed = [] if self.device.platform == "gpu" else None
        self.weights = np.asarray(self.raw(state["weights"]))
        if self.weights.shape != (sum(map(term_channel_count, state["terms"])),):
            raise ValueError("Incompatible scoring weights")

    def local_gpu_bytes(self, *prepared):
        if self._borrowed is None:
            return 0
        return _array_bytes(self.local_arrays, prepared, shared=self._borrowed)

    def _tables(self, kind):
        if kind == "local":
            return self.local_np, self.local_arrays
        if kind == "shared":
            return self.parameters._tables, self.parameters._derived
        raise ValueError("Invalid scoring tensor reference")

    def raw(self, ref):
        kind, item = ref
        return item if kind == "scalar" else self._tables(kind)[0][item]

    def __call__(self, ref, mode="raw", *, flat=False):
        kind, item = ref
        if kind == "scalar":
            return item
        tabs, cache = self._tables(kind)
        key = (f"flat_{mode}" if flat and tabs[item].ndim != 1 else mode, item)
        if key not in cache:
            arr = _convert_mode(tabs[item], mode)
            arr = arr.reshape(-1) if flat else arr
            cache[key] = _put(np.asarray(arr, order="C"), self.device)
        res = cache[key]
        if kind == "shared" and self._borrowed is not None:
            self._borrowed.append(res)
        return res

    index = _partialmethod(__call__, mode="i32")

    def many(self, refs, idxs, mode="i32"):
        return tuple(self(refs[i], mode) for i in idxs)

    def real(self, ref):
        return self(ref, self.fmode)

    def radial(self, ref):
        return self(ref, self.fmode if self.raw(ref).dtype.kind == "f" else "i32")

    def fused_pair(self, lj, el):
        return tuple(map(self.radial, plan.ljlk_elec_payload(lj, el)))

    def radial_header(self, p):
        return self.index(p[0]), self(p[1]), self.index(p[2])

    def na_torsion(self, p):
        idx, slots = "i64_u8" if self.rotamers else "i32", NA_PARAMETER_SLOTS
        head = tuple(self(p[i], idx if i % 2 else "raw") for i in range(1, 8))
        pairs = zip(NA_SCALAR_ATTRIBUTE_FIELDS, p[slots.stop :], strict=True)
        attrs = {k: np.float64(self(r)) for k, r in pairs}
        return NaTorsionTermState((*head, *self.many(p, slots, self.fmode)), attrs)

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
        if not self.rotamers and spec.movable:
            p = p[:-1]
        c = spec.connection_index
        return self.index(p[c]), *map(self.real, p[c + 1 :])

    def pair(self, layout, common, p):
        """Decode one pair term for either a pose or a rotamer set."""
        s = 10 if self.rotamers else 2
        if layout in ("hbond", "lk_ball"):
            hb = layout == "hbond"
            order = (0, s, 3, 4, 5) if hb else (0, 5, 4, 3, s)
            head = self.many(common, order) + self.many(p, (0, 1))
            pl = (
                (self(p[2]), self.index(p[3]), *self.hbond(p))
                if hb
                else self.lk_ball(p)
            )
            suf = self.many(common, (6,) if hb else (6, 11)) if self.rotamers else ()
            return (*head, *pl, *suf)
        inds = (0, 4, 5, 6, 3, 10) if self.rotamers else (0, 2, 4, 5, 3)
        tabs = tuple(map(self.radial, p[plan.RADIAL_TABLES]))
        return (*self.many(common, inds), *self.radial_header(p), *tabs)


class _JaxRotamerScorer:
    """Zero-compile 1-pass eager DLPack rotamer scorer bound from plan tensors."""

    def __init__(self, st, parameters, n_rot_atoms):
        self.device = dev = parameters.device
        self.is_gpu = gpu = dev.platform == "gpu"
        dec = _RefDecoder(st, parameters, rotamers=True)
        by_name, row = {}, 0
        for term in st["terms"]:
            n_st = term_channel_count(term)
            tw = tuple(map(float, dec.weights[row : row + n_st]))
            row += n_st
            if not term.get("zero") and any(tw):
                by_name[term["name"]] = (term, tw)
        self._diag_cache = {}
        if not by_name:
            self.entries, self._reaches, self._local_gpu_bytes = (), (), 0
            return
        common = next(iter(by_name.values()))[0]["common"]
        self.rot = rot = plan.RotamerScoreInputs(*map(dec.index, common))
        self._n_atoms, fuse_nb = None, all(n in by_name for n in plan.FUSED_PAIR_NAMES)
        entries, bcand, sp = [], None, sparse
        for cname, (term, tw) in by_name.items():
            p, cls = term["arguments"], _term_cls(term)
            fam = cls._execution_family
            lay = cls._native.pair_layout if cls._native else None
            if lay and self._n_atoms is None:
                self._n_atoms = dec.index(p[{"lk_ball": 1, "hbond": 3}.get(lay, 2)])
            if fuse_nb and cname in plan.FUSED_PAIR_NAMES:
                if cname != plan.FUSED_PAIR_NAMES[0]:
                    continue
                (lj, lw), (el, ew) = (by_name[n] for n in plan.FUSED_PAIR_NAMES)
                lp, ep = lj["arguments"], el["arguments"]
                hdr = (*radial_rotamer_inputs(rot), *dec.radial_header(lp))
                params = (*hdr, *dec.fused_pair(lp, ep))
                w = _put(np.asarray([*lw, *ew], np.float32), dev)
                r = max(float(lj["cutoff"]), float(el["cutoff"]))
                ev, tw = sp._sparse_values, (1.0,)
                state = sp._SparseScore.fused(params, w, r, gpu)
            elif lay:
                ev, pr = sp._sparse_values, dec.pair(lay, common, p)
                r, shp = _term_cutoff(term, dec), rot.first_rot_block_type.shape
                state = sp._SparseScore.pair(cls, pr, r, shp, gpu)
            elif fam in ("bonded", "backbone_torsion", "dunbrack", "connection"):
                z = None
                if fam == "connection":
                    z = _put(np.zeros((n_rot_atoms, 3), np.float32), dev)
                nt = dec.native(cls._native, p)
                ev, state, bcand = sp._bind_native_rotamer_term(
                    rot, cls, fam, nt, gpu, z, bcand
                )
            elif fam == "na_torsion":
                if not bool(dec.raw(p[0])):
                    continue
                params, attrs = dec.na_torsion(p)
                ev = sp.sparse_na_torsion_scores
                state = (params, tuple(attrs.items()), rot.pose_for_rot)
            elif fam == "residue":
                ev, pt = sp._residue_values, np.asarray(dec.raw(p[2]), np.float32)
                state = sp._residue_state(
                    pt, dec.raw(common[6]), dec.raw(common[5]), dev
                )
            else:
                raise ValueError(f"Unsupported rotamer term in plan: {cname}")
            entries.append((tuple(range(len(tw))), tw, ev, state))
        self.entries, self._reaches = sp._bind_entries(entries, gpu)
        dfns = (sp.sparse_dunbrack_scores, sp.sparse_na_torsion_scores)
        if any(e.evaluate in dfns for e in self.entries):
            poses = check_int32(dec.raw(common[5]))
            self._diag_cache["idx"] = _put(sp._diagonal_indices(poses, np), dev)
        self._local_gpu_bytes = dec.local_gpu_bytes(self.entries, self._diag_cache)

    def forward_sparse_entries(self, rot_coords):
        cands = ()
        if self._reaches:
            sph, sites = sparse._rotamer_spheres(rot_coords, self.rot, self._n_atoms)
            cands = sparse._candidate_groups(self.rot, self._reaches, sph, sites)
        vals, inds = sparse._weighted_entries(
            rot_coords, self.entries, cands, self._diag_cache
        )
        return inds, vals


def _term_cutoff(term, dec):
    c, nat = float(term["cutoff"]), _term_cls(term)._native
    if nat is not None and nat.pair_layout == "hbond":
        c = max(c, abs(float(np.asarray(dec.raw(term["arguments"][20]))[0, 5])))
    return c


def _inactive(term, dec):
    return term["zero"] or (
        _term_cls(term)._execution_family == "na_torsion"
        and not dec.raw(term["arguments"][0])
    )


def _bind_pose_term(term, dec, inactive):
    """Bind standalone channels and return reusable nonspatial plan operands."""
    cls = _term_cls(term)
    fam = cls._execution_family
    if inactive:
        w = term_channel_count(term)
        return (lambda x, _: (zero_scores(x, x.shape[:1]),) * w), None
    cp, p = term["common"], term["arguments"]
    if cls._native and cls._native.pair_layout:
        pr = dec.pair(cls._native.pair_layout, cp, p)
        st = cls._bind_pair(pr, dec.device, _term_cutoff(term, dec))
        return (lambda x, nb: cls.evaluate(st, x, neighbors=nb).values()), None
    if cls._native is not None:
        nt = dec.native(cls._native, p)
        pl, st = nt[1:], (*dec.many(cp, (0, 2, 3)), *nt)
        if fam != "connection":
            st = PreciseTermState(st, dec.device.platform == "gpu")
    elif fam == "na_torsion":
        st = pl = dec.na_torsion(p)
    elif fam == "residue":
        st = pl = dec(p[1], dec.fmode, flat=True)
    else:
        raise ValueError(f"Unsupported whole-pose term {term['name']}")
    return (lambda x, _: cls.evaluate(st, x).values()), pl


def _bind_pose_neighbors(terms, dec):
    sp = [t for t in terms if not t["zero"] and t.get("cutoff") is not None]
    if not sp:
        return None
    a = sp[0]
    topo = (*dec.many(a["common"], (0, 4, 5, 3)), dec.index(a["n_atoms"]))
    return topo, max(_term_cutoff(t, dec) for t in sp)


def _build_jax_plan_operands(by_key, term_mask, dec, decoded):
    anc = next(iter(by_key.values()))
    cp = anc["common"]
    poses, blocks = dec.raw(cp[3]).shape
    ports, conn_ref, sep = score_topology(by_key.values(), dec.raw)
    if ports > 12:
        return None
    if conn_ref is None:
        conns = _put(np.full((poses, blocks, ports, 2), -1, np.int32), dec.device)
    else:
        conns = dec.index(conn_ref)
    if term_mask & plan.PLAN_SPATIAL:
        near_b, bsep = dec.index(sep[0]), dec(sep[1])
    else:
        e = InterBlockBondsepData.empty(poses, blocks, ports, n_slots=0)
        near_b, bsep = _put((e.near_blocks, e.bondsep), dec.device)
    na = dec.index(anc["n_atoms"])
    h0, h1 = dec.many(cp, (0, 2, 3)), dec.many(cp, (4, 5))
    hdr = plan.PairTopology(*h0, conns, *h1, near_b, bsep, na)
    args = {k: t["arguments"] for k, t in by_key.items()}
    pls = {plan.PLAN_BITS[k]: v for k, v in decoded.items() if k != "ref"}
    if term_mask & plan.PLAN_LJLK_ELEC:
        pls[plan.PLAN_LJLK_ELEC] = dec.fused_pair(args["ljlk"], args["elec"])
    if term_mask & plan.PLAN_LK_BALL:
        pls[plan.PLAN_LK_BALL] = dec.lk_ball(args["lk_ball"], fused=True)
    if term_mask & plan.PLAN_HBOND:
        pls[plan.PLAN_HBOND] = dec.hbond(args["hbond"])
    if term_mask & plan.PLAN_DISULFIDE:
        hd, ds, vals = pls[plan.PLAN_DISULFIDE]
        pls[plan.PLAN_DISULFIDE] = (ds, hd, vals)
    head, tail, flags = plan.assemble_plan_operands(
        header=hdr, term_mask=term_mask, ref=decoded.get("ref"), payloads=pls
    )
    return flags, (*head, *tail)


class _JaxWholePoseScorer:
    """Zero-sync WholePosePlan evaluator with fallback for extra/unweighted terms."""

    def __init__(self, st, parameters, score_dtype):
        self.device = dev = parameters.device
        dt = score_dtype
        fmode = "f64" if dt == jnp.dtype(jnp.float64) else "f32"
        dec = _RefDecoder(st, parameters, rotamers=False, fmode=fmode)
        self.coordinate_shape = tuple(int(d) for d in st["coordinate_shape"])
        w_np, terms = dec.weights, st["terms"]
        self._weights = _put(w_np.astype(dt), dev)
        off_flags = tuple(_inactive(t, dec) for t in terms)
        bound = [_bind_pose_term(t, dec, off) for t, off in zip(terms, off_flags)]
        self._terms = tuple(ev for ev, _ in bound)
        self._neighbors = _bind_pose_neighbors(terms, dec)
        rows = (
            (t["name"], None if off else i, term_channel_count(t))
            for i, (t, off) in enumerate(zip(terms, off_flags))
        )
        sup = frozenset(plan.PLAN_BITS) - {"constraint"}
        slots, self._extra_specs = plan.split_plan_terms(rows, supported_keys=sup)
        dec_pl = {
            k: bound[i][1] for k, (i, _) in slots.items() if bound[i][1] is not None
        }
        if "na_torsion" in slots:
            idx, row = slots["na_torsion"]
            pl = _jax_na_torsion_payload(dec_pl.pop("na_torsion"), dev, dt)
            if pl is not None:
                dec_pl["na_torsion"] = pl
            else:
                del slots["na_torsion"]
                end = row + term_channel_count(terms[idx])
                self._extra_specs.append((idx, row, end))
        by_key = {k: terms[i] for k, (i, _) in slots.items()}
        tmask, reach, cnt = plan.compute_plan_mask_and_reach(
            by_key, lambda k: _term_cutoff(by_key[k], dec)
        )
        built = (
            _build_jax_plan_operands(by_key, tmask, dec, dec_pl) if cnt > 0 else None
        )
        self._has_plan = built is not None
        self._plan_term_mask = tmask if self._has_plan else 0
        if self._has_plan:
            flags, self._plan_params = built
            src, msk = plan.plan_weight_slots({k: r for k, (_, r) in slots.items()})
            pw = np.where(msk, w_np[src], 0).astype(dt, copy=False)
            self._plan_weights = _put(pw, dev)
            opts = (self.coordinate_shape, dt, self._plan_params, tmask, flags, reach)
            self._plan_attrs, self._plan_ws = whole_pose_plan_options(
                *opts, precise=False
            )
        fused = (self._plan_weights, self._plan_params) if self._has_plan else ()
        self._local_gpu_bytes = dec.local_gpu_bytes(self._weights, fused)

    weights = property(lambda self: self._weights)

    def _eval_extra(self, coords):
        tot = jnp.zeros((coords.shape[0],), coords.dtype, device=self.device)
        for i, r0, r1 in self._extra_specs:
            tw = self.weights[r0:r1]
            for idx, v_c in enumerate(self._terms[i](coords, None)):
                tot = tot + v_c * tw[idx]
        return tot

    def _evaluate_channels_jax(self, coords, apply_weights):
        nb = self._neighbors
        nb = None if nb is None else pose_block_neighbors(coords, *nb)
        rows = [row for ev in self._terms for row in ev(coords, nb)]
        if not rows:
            return jnp.zeros((0, coords.shape[0]), coords.dtype, device=self.device)
        ch = jnp.stack(rows)
        return ch * self.weights[:, None] if apply_weights else ch

    def _total_traced(self, coords, sum_terms, apply_weights):
        if sum_terms and apply_weights and self._has_plan:
            tot = whole_pose_plan_energy(
                coords, self._plan_weights, self._plan_params, **self._plan_attrs
            )
            return tot + self._eval_extra(coords) if self._extra_specs else tot
        ch = self._evaluate_channels_jax(coords, apply_weights)
        return jnp.sum(ch, axis=0) if sum_terms else ch

    def eval_eager(self, live, *, needs_grad, sum_terms, apply_weights):
        if sum_terms and apply_weights and self._has_plan and not self._extra_specs:
            e_spec = _S((live.shape[0],), live.dtype)
            outs = (e_spec, _S(live.shape, live.dtype)) if needs_grad else e_spec
            ws = (_workspace_spec(self._plan_ws[int(needs_grad)]),)
            ops = (live, self._plan_weights, *self._plan_params)
            res = dlpack_call_ffi(
                "tmol_whole_pose_plan", ops, outs, scratch=ws, attrs=self._plan_attrs
            )
            return res if needs_grad else (res, None)
        if needs_grad and sum_terms:
            e, g = jax.value_and_grad(
                lambda z: self._total_traced(z, True, apply_weights).sum()
            )(live)
            return e.reshape((live.shape[0],)), _put(g, self.device)
        return self._total_traced(live, sum_terms, apply_weights), None

    def __call__(self, coords, *, sum_terms=True, apply_weights=True):
        args = (self.coordinate_shape, self.device, self.weights.dtype)
        validate_pose_coords(coords, *args, tracers=jax.core.Tracer)
        if isinstance(coords, jax.core.Tracer):
            return self._total_traced(coords, sum_terms, apply_weights)
        kw = dict(needs_grad=False, sum_terms=sum_terms, apply_weights=apply_weights)
        return self.eval_eager(coords, **kw)[0]
