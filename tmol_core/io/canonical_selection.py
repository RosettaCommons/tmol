"""Pure-NumPy canonical block-type selection, termini, cycles, and connection wiring."""

from __future__ import annotations

import numpy as np

_Arr = np.ndarray


def validate_canonical_coordinate_shape(shape):
    """Distinguish empty residue selections from malformed pose coordinates."""
    if len(shape) != 4 or shape[-1] != 3 or not shape[0] or not shape[2]:
        raise ValueError("coords must have nonempty shape [poses, residues, atoms, 3]")
    if not shape[1]:
        raise ValueError(
            "pose_stack_from_canonical_form: no recognized residues found in input. "
            "Check residue names against the CanonicalOrdering. "
            "For HETATM records, read the structure with Biotite."
        )


def _bool_array(value):
    return np.asarray(value, dtype=bool)


def _rows(arr, width: int) -> np.ndarray:
    return np.asarray(() if arr is None else arr, dtype=np.int32).reshape(-1, width)


def _termini(down, up):
    return np.where(down, np.where(up, 3, 0), np.where(up, 2, 1))


def _candidate_bounds(shape, t, m, v, lo=0):
    nt, nm, nv = shape[:3]
    return (t >= 0) & (t < nt) & (m >= 0) & (m < nm) & (v >= lo) & (v < nv)


def _is_fast_int_ports(up, dn, *arrs):
    return (
        up.ndim == dn.ndim == 1
        and dn.shape == up.shape
        and all(a.dtype.kind in "iu" for a in (up, dn, *arrs))
    )


def _score_candidates(
    pres_ok, bt_ok, absent, nonterminal, nondefault, extra_w, same_atom
):
    if same_atom and bt_ok.ndim == 1 and bt_ok.shape == (pres_ok.shape[0],):
        buf = absent[bt_ok]
        buf &= pres_ok
        sc = buf.sum(axis=1, dtype=np.int64) * extra_w
        np.logical_not(pres_ok, out=buf)
        buf &= nonterminal[bt_ok]
        sc += buf.sum(axis=1, dtype=np.int64) * np.int64(2) + nondefault[bt_ok]
        return sc
    return (
        nondefault[bt_ok].astype(np.int64)
        + (pres_ok & absent[bt_ok]).sum(axis=1, dtype=np.int64) * extra_w
        + ((~pres_ok) & nonterminal[bt_ok]).sum(axis=1, dtype=np.int64) * np.int64(2)
    )


def select_canonical_candidates(
    present: np.ndarray,
    real: np.ndarray,
    io_class: np.ndarray,
    terminus: np.ndarray,
    variant: np.ndarray,
    candidates: np.ndarray,
    valid: np.ndarray,
    absent: np.ndarray,
    nonterminal: np.ndarray,
    nondefault: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select best candidate block type per residue preserving palette tie order."""
    pres, real, val, abs_, nt, nd = map(
        _bool_array, (present, real, valid, absent, nonterminal, nondefault)
    )
    ic, tm, vr, cand = map(np.asarray, (io_class, terminus, variant, candidates))
    n_p, w = real.shape
    n_a, n_bt = pres.shape[2], abs_.shape[0]
    sel = np.full((n_p, w), -1, dtype=ic.dtype)
    bsc = np.ascontiguousarray(np.where(real, np.int64(1 << 30), np.int64(0)))
    bix = np.zeros_like(sel)
    ok_b = real & _candidate_bounds(cand.shape, ic, tm, vr)
    if not np.any(ok_b) or not n_bt or not (max_k := cand.shape[3]):
        return sel, bsc, bix
    if (
        ok_b.shape == ic.shape == tm.shape == vr.shape == real.shape
        and pres.shape == (*real.shape, n_a)
        and ok_b.all()
    ):
        rows, key = None, (ic.ravel(), tm.ravel(), vr.ravel())
        pa = pres.reshape(n_p * w, n_a)
        sa, la, ia = bsc.ravel(), sel.ravel(), bix.ravel()
    else:
        rows = np.nonzero(ok_b)
        key = (ic[rows], tm[rows], vr[rows])
        pa, sa, la, ia = pres[rows], bsc[rows], sel[rows], bix[rows]
    if (
        val.shape == cand.shape
        and cand.ndim == 4
        and cand.flags.c_contiguous
        and val.flags.c_contiguous
        and all(a.dtype.kind in "iu" for a in key)
    ):
        k0, k1, k2 = (a.astype(np.intp, copy=False) for a in key)
        key = ((k0 * cand.shape[1] + k1) * cand.shape[2] + k2,)
        cand, val = cand.reshape(-1, max_k), val.reshape(-1, max_k)
    ic_int = cand.dtype.kind in "iu"
    same = (
        ic_int
        and pres.ndim == 3
        and abs_.shape == nt.shape == (n_bt, n_a)
        and nd.ndim == 1
    )
    ew, skip = np.int64(2 * (n_a + 1)), ic_int and val.shape == cand.shape
    for k in range(max_k):
        vk = val[*key, k]
        if skip and not np.any(vk):
            continue
        bt = cand[*key, k]
        if not np.any(ok := vk & (bt >= 0) & (bt < n_bt)):
            continue
        pos = (
            None
            if same and ok.shape == bt.shape == (pa.shape[0],) and ok.all()
            else np.nonzero(ok)[0]
        )
        bt_ok, p_ok = (bt, pa) if pos is None else (bt[pos], pa[pos])
        sc = _score_candidates(p_ok, bt_ok, abs_, nt, nd, ew, same)
        better = sc < (sa if pos is None else sa[pos])
        if np.any(better):
            u = better if pos is None else pos[better]
            sa[u], la[u], ia[u] = sc[better], bt_ok[better], k
    if rows is not None:
        sel[rows], bsc[rows], bix[rows] = la, sa, ia
    return sel, bsc, bix


def canonical_chain_endings(
    chains: np.ndarray,
    types: np.ndarray,
    disconnected: np.ndarray,
    real: np.ndarray,
    class_polymeric: np.ndarray,
    class_ports: np.ndarray,
    cycles: np.ndarray,
    explicit_ports: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Infer polymer flags, chain boundaries, and terminal patches."""
    ch, tp, cp = map(np.asarray, (chains, types, class_ports))
    disc, real, cpoly, exp = map(
        _bool_array, (disconnected, real, class_polymeric, explicit_ports)
    )
    cyc, (n_p, w) = np.asarray(cycles).reshape(-1, 3), ch.shape
    n_cls = cpoly.shape[0]
    if w == 0:
        z = np.empty(ch.shape, bool)
        return np.empty(ch.shape, tp.dtype), z, z.copy(), z.copy()
    if n_cls:
        ok = (tp >= 0) & (tp < n_cls)
        poly = real & ok & cpoly[np.clip(tp, 0, n_cls - 1)]
        # Padding (-1) inherits the final class's port metadata.
        pv, pt = ok | (tp == -1), np.where(ok, tp, n_cls - 1)
        dn_p, up_p = pv & (cp[pt, 0] >= 0), pv & (cp[pt, 1] >= 0)
    else:
        poly = dn_p = up_p = np.zeros(ch.shape, bool)
    first, last = real.copy(), real.copy()
    if w > 1:
        same = ch[:, :-1] == ch[:, 1:]
        brk = ~up_p[:, :-1] | ~dn_p[:, 1:] | exp[:, :-1, 1] | exp[:, 1:, 0]
        first[:, 1:] = brk | np.where(same, ~poly[:, :-1], real[:, 1:])
        last[:, :-1] = brk | np.where(same, ~poly[:, 1:], real[:, :-1])
    dn = ((first & ~disc[..., 0]) | (poly & ~dn_p)) & ~exp[..., 0]
    up = ((last & ~disc[..., 1]) | (poly & ~up_p)) & ~exp[..., 1]
    for row in cyc:
        p, r_up, r_dn = map(int, row)
        if 0 <= p < n_p:
            if 0 <= r_up < w:
                up[p, r_up] = False
            if 0 <= r_dn < w:
                dn[p, r_dn] = False
    return np.where(poly, _termini(dn, up), 1).astype(tp.dtype), first, last, poly


def _term_best_matches(pres_pr, candidates, valid, absent, t, term, v, n_atoms, fast):
    lo, hits = n_atoms + 1, []
    n_c, n_bt = candidates.shape[3], absent.shape[0]
    if not (n_c and 0 <= term < candidates.shape[1]):
        return lo, hits
    if fast:
        if not np.any(vrw := valid[t, term, v, :n_c]):
            return lo, hits
        raw = candidates[t, term, v, vrw]
        bts = (
            raw[(raw >= 0) & (raw < n_bt)]
            if candidates.dtype.kind in "iu"
            else np.fromiter((b for x in raw if 0 <= (b := int(x)) < n_bt), np.intp)
        )
        if bts.size and bts.size * max(n_atoms, absent.shape[1], pres_pr.size) <= 65536:
            cnts = (pres_pr & absent[bts]).sum(axis=1)
            cm = int(cnts.min())
            return (cm, bts[cnts == cm]) if cm <= lo else (lo, hits)
        it = bts.tolist()
    else:
        it = (
            bt
            for k in range(n_c)
            if valid[t, term, v, k]
            and 0 <= (bt := int(candidates[t, term, v, k])) < n_bt
        )
    for bt in it:
        c = int((pres_pr & absent[bt]).sum())
        if c < lo:
            lo, hits = c, [bt]
        elif c == lo:
            hits.append(bt)
    return lo, hits


def canonical_atom_termini(
    present: np.ndarray,
    types: np.ndarray,
    variants: np.ndarray,
    termini: np.ndarray,
    broken: np.ndarray,
    real: np.ndarray,
    candidates: np.ndarray,
    valid: np.ndarray,
    absent: np.ndarray,
) -> np.ndarray:
    """Allow gap termini only for fewer extraneous atoms with no atom traded away."""
    pres, brk, real, val, abs_ = map(
        _bool_array, (present, broken, real, valid, absent)
    )
    tp, vr, tm, cand = map(np.asarray, (types, variants, termini, candidates))
    out = tm.copy()
    dn, up = (tm == 0) | (tm == 3) | brk[..., 0], (tm == 2) | (tm == 3) | brk[..., 1]
    alt_tm = _termini(dn, up).astype(tm.dtype)
    n_a, n_c, _ = pres.shape[2], cand.shape[3], abs_.shape[0]
    fast = (
        pres.ndim == 3
        and cand.ndim == val.ndim == 4
        and val.shape[3] >= n_c
        and abs_.ndim == 2
    )
    for p, r in np.argwhere(real & (alt_tm != tm)):
        orig, alt = int(tm[p, r]), int(alt_tm[p, r])
        t, v = max(int(tp[p, r]), 0), max(int(vr[p, r]), 0)
        if t >= cand.shape[0] or v >= cand.shape[2]:
            continue
        pr = pres[p, r]
        (m0, b0), (m1, b1) = (
            _term_best_matches(pr, cand, val, abs_, t, m, v, n_a, fast)
            for m in (orig, alt)
        )
        if m1 < m0 and not np.any(pr & (~abs_[b0]).any(0) & abs_[b1].any(0)):
            out[p, r] = alt
    return out


def canonical_variants(
    types: np.ndarray,
    variants: np.ndarray,
    termini: np.ndarray,
    valid: np.ndarray,
    neutral_base: int,
) -> np.ndarray:
    """Fall back from neutral-terminus variants when no valid candidate exists."""
    tp, vr, tm = map(np.asarray, (types, variants, termini))
    val, out = _bool_array(valid), vr.copy()
    if val.ndim < 4:
        val.any(axis=3)
    if np.any(ok := _candidate_bounds(val.shape, tp, tm, vr, neutral_base)):
        rows = np.nonzero(ok)
        if np.any(fb := ~val.any(axis=3)[tp[rows], tm[rows], vr[rows]]):
            p, r = rows
            out[p[fb], r[fb]] -= neutral_base
    return out


def canonical_cycles(
    types: np.ndarray,
    chains: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    coordinates: np.ndarray,
    explicit_pairs: np.ndarray,
    cutoff: float = 2.0,
) -> np.ndarray:
    """Detect head-to-tail cyclic polymer closures within ``cutoff``."""
    tp, ch, up, dn, co = map(np.asarray, (types, chains, up, down, coordinates))
    ep, (n_p, w) = np.asarray(explicit_pairs).reshape(-1, 3), tp.shape
    n_cls, n_a, c2 = up.shape[0], co.shape[2], float(cutoff) * float(cutoff)
    partner = np.full((n_p, w), -1, dtype=tp.dtype)
    exp_up = {(int(p), int(la)) for p, la, _ in ep}
    exp_dn = {(int(p), int(fi)) for p, _, fi in ep}

    def close(p: int, st: int, la: int) -> None:
        if st < 0 or la <= st:
            return
        ua, da = int(up[int(tp[p, la])]), int(dn[int(tp[p, st])])
        if 0 <= ua < n_a and 0 <= da < n_a:
            d = co[p, la, ua] - co[p, st, da]
            if (
                float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) < c2
                and (p, la) not in exp_up
                and (p, st) not in exp_dn
            ):
                partner[p, la] = st

    if ch.shape == tp.shape and _is_fast_int_ports(up, dn, tp, ch):
        if w >= 2 and n_cls:
            ok = (tp >= 0) & (tp < n_cls) & (ch >= 0)
            poly = ok & ((up >= 0) | (dn >= 0))[np.where(ok, tp, tp.dtype.type(0))]
            same = poly[:, :-1] & poly[:, 1:] & (ch[:, :-1] == ch[:, 1:])
            for p in np.flatnonzero(same.any(axis=1)).tolist():
                pp, sp = poly[p], same[p]
                sts = np.flatnonzero(np.concatenate(([pp[0]], pp[1:] & ~sp)))
                eds = np.flatnonzero(np.concatenate((pp[:-1] & ~sp, [pp[-1]])))
                for st, la in zip(sts.tolist(), eds.tolist()):
                    close(p, st, la)
        return partner
    for p in range(n_p):
        fi = -1
        for r in range(w + 1):
            t = int(tp[p, r]) if r < w else -1
            poly = (
                0 <= t < n_cls
                and int(ch[p, r]) >= 0
                and (int(up[t]) >= 0 or int(dn[t]) >= 0)
            )
            if fi >= 0 and poly and int(ch[p, r]) == int(ch[p, r - 1]):
                continue
            close(p, fi, r - 1)
            fi = r if poly else -1
    return partner


def canonical_connection_errors(
    types: np.ndarray, connections: np.ndarray
) -> np.ndarray:
    """Validate endpoint bounds, non-self-connections, and reciprocity."""
    tp, cn = np.asarray(types), np.asarray(connections)
    n_p, w, n_pt, _ = cn.shape
    if not (n_p and w and n_pt):
        return np.zeros((n_p, w, n_pt), dtype=bool)
    or_, op = cn[..., 0], cn[..., 1]
    pres, (pg, rg, qg) = or_ >= 0, np.ogrid[:n_p, :w, :n_pt]
    ok = (
        pres & (or_ < w) & (op >= 0) & (op < n_pt) & (or_ != rg) & (tp[:, :, None] >= 0)
    )
    sr, sp = np.where(ok, or_, 0), np.where(ok, op, 0)
    rev = cn[pg, sr, sp]
    return pres & ~(ok & (tp[pg, sr] >= 0) & (rev[..., 0] == rg) & (rev[..., 1] == qg))


def _wire_seq_fast(conn_p, a, b, up, down, tp, max_c):
    ac, bc = up[tp[a]], down[tp[b]]
    ok = (ac >= 0) & (ac < max_c) & (bc >= 0) & (bc < max_c)
    if bad := not ok.all():
        a, b, ac, bc = a[ok], b[ok], ac[ok], bc[ok]
    if len(a):
        if not np.any(ac == down[tp[a]]):
            conn_p[a, ac, 0], conn_p[a, ac, 1] = b, bc
            conn_p[b, bc, 0], conn_p[b, bc, 1] = a, ac
        else:
            for ai, aci, bi, bci in zip(*(x.tolist() for x in (a, ac, b, bc))):
                conn_p[ai, aci], conn_p[bi, bci] = (bi, bci), (ai, aci)
    return bad


def canonical_wiring(
    types: np.ndarray,
    polymeric: np.ndarray,
    first: np.ndarray,
    last: np.ndarray,
    disconnected: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    disulfide_port: np.ndarray,
    disulfides: np.ndarray,
    cycles: np.ndarray,
    explicit_connections: np.ndarray,
    max_connections: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Wire sequential, disulfide, cyclic, and explicit inter-residue connections."""
    tp, up, dn, dp = map(np.asarray, (types, up, down, disulfide_port))
    poly, fi, la, disc = map(_bool_array, (polymeric, first, last, disconnected))
    dslf, cyc = np.asarray(disulfides).reshape(-1, 3), np.asarray(cycles).reshape(-1, 3)
    exp, (n_p, w) = np.asarray(explicit_connections).reshape(-1, 5), tp.shape
    cn = np.full((*tp.shape, max_connections, 2), -1, dtype=tp.dtype)
    mc, st = cn.shape[2], np.zeros(n_p, dtype=tp.dtype)
    real, bad = tp >= 0, np.any((tp < -1) | (tp >= up.shape[0]), axis=1)
    st[bad] = 2

    def vp(p: int, a: int, b: int) -> bool:
        return 0 <= a < w and 0 <= b < w and real[p, a] and real[p, b]

    def join(p: int, a: int, ac: int, b: int, bc: int) -> None:
        if 0 <= ac < mc and 0 <= bc < mc and vp(p, a, b):
            cn[p, a, ac], cn[p, b, bc] = (b, bc), (a, ac)
        else:
            st[p] = 2

    adj = real[:, :-1] & real[:, 1:]
    outg = adj & poly[:, :-1] & ~la[:, :-1] & ~disc[:, :-1, 1]
    inc = adj & poly[:, 1:] & ~fi[:, 1:] & ~disc[:, 1:, 0]
    if not bad.all():
        fast = _is_fast_int_ports(up, dn, tp) and (
            max(w - 1, mc - 1) <= np.iinfo(tp.dtype).max
        )
        for p in np.flatnonzero(~bad).tolist():
            src, tgt = np.flatnonzero(outg[p]), np.flatnonzero(inc[p]) + 1
            if n_pair := min(len(src), len(tgt)):
                if fast:
                    if _wire_seq_fast(
                        cn[p], src[:n_pair], tgt[:n_pair], up, dn, tp[p], mc
                    ):
                        st[p] = 2
                else:
                    for a, b in zip(src.tolist(), tgt.tolist()):
                        join(p, a, int(up[int(tp[p, a])]), b, int(dn[int(tp[p, b])]))
            if len(src) != len(tgt):
                st[p] = 1
        for rows, lt, rt in ((dslf, dp, dp), (cyc, up, dn), (exp, None, None)):
            for row in rows:
                if not 0 <= (rp := int(row[0])) < n_p:
                    st[~bad] = 2
                elif not bad[rp]:
                    if lt is None:
                        join(rp, int(row[1]), int(row[2]), int(row[3]), int(row[4]))
                    elif vp(rp, a := int(row[1]), b := int(row[2])):
                        join(rp, a, int(lt[int(tp[rp, a])]), b, int(rt[int(tp[rp, b])]))
                    else:
                        st[rp] = 2
    st[canonical_connection_errors(tp, cn).any(axis=(1, 2))] = 3
    return cn, st


def grow_variant_palette(pbt, patches, metal_classes, create):
    """Reuse the latest compatible palette and append only missing variants."""

    def covers(palette):
        return not metal_classes or set(metal_classes) <= {
            t.io_equiv_class for t in palette.active_block_types
        }

    if not patches and covers(pbt):
        return pbt
    root = getattr(pbt, "_donor_patch_root", pbt)
    newest = getattr(root, "_donor_patch_newest", root)
    if getattr(newest.n_atoms, "device", None) != getattr(pbt.n_atoms, "device", None):
        newest = pbt
    known = {patch.name for patch in newest.chem_db.variants}
    extra = tuple(p for p in patches if p.name not in known)
    if not extra and covers(newest):
        return newest
    chem = newest.chem_db.with_variants_applied(extra)
    if chem is not newest.chem_db:
        base = getattr(newest.chem_db, "_base_chem_db", newest.chem_db)
        object.__setattr__(chem, "_base_chem_db", base)
    expanded = create(newest, chem)
    object.__setattr__(expanded, "_donor_patch_root", root)
    object.__setattr__(root, "_donor_patch_newest", expanded)
    return expanded


def resolve_canonical_variants_host(
    co,
    pbt,
    types,
    coords,
    present,
    *,
    disulfides=None,
    find_additional_disulfides=True,
    explicit_protonation=None,
    declared_metal_sites=None,
    required_metal_donors=None,
    find_additional_metal_coordination=True,
    require_all_metal_donors=False,
    extra_bonds=None,
    grow_palette,
    resolve_histidine,
    on_metal_swaps=None,
    skip_single_res_disulfide=False,
):
    """Resolve disulfides, metals, His tautomers and protonation on the host."""
    from tmol_core.io import disulfides as ds, metal_detection as md, protonation as pr

    obs, cys = np.where(present[..., None], coords, np.nan), co.cys_inds
    if (
        skip_single_res_disulfide and types.shape[1] == 1 and disulfides is None
    ) or not cys.cys_co_aa_inds:
        found_dslf, vr = np.empty((0, 3), np.int32), np.zeros_like(types, np.int32)
    else:
        plan = ds.prepare_disulfide_search(
            cys.cys_co_aa_inds,
            types,
            disulfides,
            find_additional_disulfides,
            sg_atoms=cys.sg_atoms_for_co_cys,
        )
        found_dslf, vr = ds.resolve_disulfides(
            plan, obs if plan.search else None, cys.sg_atom_for_co_cys
        )
        found_dslf, vr = _rows(found_dslf, 3), np.asarray(vr, np.int32)
    exp_arr = None
    if explicit_protonation is not None:
        exp_arr = np.asarray(explicit_protonation)
        pbt = grow_palette(
            pbt, pr.neutral_terminus_patches(co, pbt.chem_db, types, exp_arr), set()
        )
    chem = co, pbt.chem_db, types
    mvr, assigns = md.find_metal_geometries(
        *chem,
        obs,
        excluded_donor_residues=vr != 0,
        declared_sites=declared_metal_sites,
        required_donors=required_metal_donors,
        find_additional=find_additional_metal_coordination,
        require_all_donors=require_all_metal_donors,
    )
    vr = np.where(mvr != 0, mvr, vr).astype(np.int32)
    swaps = md.hydrogens_facing_metals_swaps(*chem, obs, assigns) if assigns else []
    if swaps:
        obs, present = obs.copy(), present.copy()
        for p, r, a, b in swaps:
            obs[p, r, [a, b]] = obs[p, r, [b, a]]
            present[p, r, [a, b]] = present[p, r, [b, a]]
        if on_metal_swaps is not None:
            on_metal_swaps(swaps)
    r_pres = present
    if his := co.his_inds.his_co_aa_inds:
        hrows = np.nonzero(types == his[0] if len(his) == 1 else np.isin(types, his))
        if len(hrows[0]):
            vr, obs, r_pres = resolve_histidine(obs, types, vr, present, hrows)
            vr, r_pres = np.asarray(vr, np.int32), _bool_array(r_pres)
    vr = pr.select_protonation_variants_host(
        *chem, vr, r_pres, metal_assignments=assigns, extra_bonds=extra_bonds
    ).astype(np.int32)
    if exp_arr is not None:
        ovr = exp_arr.astype(np.int32, copy=True)
        if len(found_dslf):
            ovr[found_dslf[:, :1], found_dslf[:, 1:]] = -1
        vr = np.where(ovr >= 0, ovr, vr)
    patches = md._donor_patches(*chem, assigns) + pr.neutral_terminus_patches(*chem, vr)
    mcls = {co.restype_io_equiv_classes[int(types[p, r])] for (p, r), _ in assigns}
    pbt = grow_palette(pbt, patches, mcls)
    mconn = _rows(md._metal_connection_rows(assigns), 5)
    return pbt, found_dslf, vr, obs, r_pres, assigns, mconn, swaps


def select_and_wire_canonical_host(
    co,
    block_types,
    prepared,
    conjugations,
    *,
    present,
    chains,
    types,
    variants,
    disulfides,
    gaps,
    cycles,
    covalent_bonds,
    metal_rows,
    max_n_conn,
    logger=None,
    strict_error_cls=ValueError,
):
    """Select canonical block types, apply conjugation and metal patches, and wire."""
    from tmol_core.chemical import NEUTRAL_TERMINUS_VAR_BASE
    from tmol_core.io import canonical as can_io, connections as conn_io

    tp, ch, vr = (np.asarray(x, np.int32) for x in (types, chains, variants))
    pres, ps = _bool_array(present), (*tp.shape, 2)
    gaps = np.zeros(ps, bool) if gaps is None else _bool_array(gaps)
    dslf, cyc = _rows(disulfides, 3), _rows(cycles, 3)
    cov, mrows = _rows(covalent_bonds, 5), _rows(metal_rows, 5)
    pr, real, exp_p = prepared, tp >= 0, np.zeros(ps, bool)
    if len(cov):
        p = cov[:, 0]
        for col in (1, 3):
            r, a = cov[:, col : col + 2].T
            if np.any(~real[p, r]) or np.any((a < 0) | (a >= pres.shape[2])):
                raise ValueError("covalent_bonds must refer to real canonical atoms")
            rows, sides = np.nonzero(
                a[:, None] == pr.co_polymer_connection_atoms[tp[p, r]]
            )
            exp_p[p[rows], r[rows], sides] = True
    tm, fi, la, poly = canonical_chain_endings(
        ch,
        tp,
        gaps,
        real,
        pr.co_equiv_class_is_polymeric,
        pr.co_polymer_connection_atoms,
        cyc,
        exp_p,
    )
    cbt = np.asarray(pr.var_combo_candidate_bt_index, np.int32)
    cok, babs = pr.var_combo_is_real_candidate, pr.bt_canonical_atom_is_absent
    bpat, pal = pr.bt_non_term_patch_added_canonical_atom_is_present, (cbt, cok, babs)
    tm = canonical_atom_termini(pres, tp, vr, tm, gaps & poly[..., None], real, *pal)
    vr = canonical_variants(tp, vr, tm, cok, NEUTRAL_TERMINUS_VAR_BASE)
    sel, sc, _ = select_canonical_candidates(
        pres, real, tp, tm, vr, *pal, bpat, pr.bt_is_non_default_terminus
    )
    warn_th, fail_th = can_io.candidate_score_thresholds(co.max_n_canonical_atoms)
    if (bad := real & ((sel < 0) | (sc >= warn_th))).any():
        parts = []
        for i, j in np.argwhere(bad).tolist():
            rt, tv, vv = int(tp[i, j]), int(tm[i, j]), int(vr[i, j])
            eq = co.restype_io_equiv_classes[rt]
            cs, ok = cbt[rt, tv, vv], cok[rt, tv, vv]
            if not ok.any():
                tname = ("down", "neither", "up", "both")[tv]
                parts.append(
                    f"No block type candidates for pose={i} residue={j} {eq}: "
                    f"termini={tname}, variant={vv}. "
                    "Check prepared polymer connections and input chain topology.\n"
                )
                continue
            for k in np.flatnonzero(ok).tolist():
                c = block_types[wb := int(cs[k])]
                parts.append(
                    f"Failed to resolve block type for {i} {j} {eq}\n"
                    f" {i} {j} {k} {wb} {c.name} restype {rt} equiv class {eq}\n"
                )
                names = co.restypes_ordered_atom_names[c.io_equiv_class]
                for mask, msg in (
                    (pres[i, j] & babs[wb], "provided but absent from candidate"),
                    (~pres[i, j] & bpat[wb], "missing but present in candidate"),
                ):
                    parts.extend(
                        f" atom {names[a]} {msg} {c.name}\n"
                        for a in np.flatnonzero(mask).tolist()
                    )
        msg = (
            "failed to resolve a block type from the candidates available\n "
            + " ".join(parts)
        )
        if np.any(real & ((sel < 0) | (sc >= fail_th))):
            raise strict_error_cls(msg + "Best candidate exceeds failure threshold")
        if logger is not None:
            logger.warning(msg)
    ctx = co, block_types, conjugations
    c_res = conn_io.prepare_covalent_connections(*ctx, sel, cov)
    m_res = conn_io.prepare_metal_connections(*ctx, c_res.block_types, mrows)
    if logger is not None:
        for w in (*c_res.warnings, *m_res.warnings):
            logger.warning(w)
    sel = m_res.block_types.astype(np.int32)
    edges = _rows(c_res.connections + m_res.connections, 5)
    pts = (
        np.array([b.up_connection_ind for b in block_types], np.int32),
        np.array([b.down_connection_ind for b in block_types], np.int32),
        np.array([b.connection_to_cidx.get("dslf", -1) for b in block_types], np.int32),
    )
    cn, st = canonical_wiring(
        sel, poly, fi, la, gaps, *pts, dslf, cyc, edges, max_n_conn
    )
    if np.any(st):
        raise ValueError(
            f"invalid canonical connection topology (per-pose status {st.tolist()})"
        )
    return sel, cn
