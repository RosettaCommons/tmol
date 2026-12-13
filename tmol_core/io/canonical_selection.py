"""Pure-NumPy canonical block-type selection, termini, cycles, and connection wiring."""

from __future__ import annotations

import numpy as np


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
    present = np.asarray(present, dtype=bool)
    real = np.asarray(real, dtype=bool)
    io_class = np.asarray(io_class)
    terminus = np.asarray(terminus)
    variant = np.asarray(variant)
    candidates = np.asarray(candidates)
    valid = np.asarray(valid, dtype=bool)
    absent = np.asarray(absent, dtype=bool)
    nonterminal = np.asarray(nonterminal, dtype=bool)
    nondefault = np.asarray(nondefault, dtype=bool)

    n_poses, width = real.shape
    n_atoms = present.shape[2]
    n_bt = absent.shape[0]
    out_dtype = io_class.dtype

    selected = np.full((n_poses, width), -1, dtype=out_dtype)
    best_score = np.where(real, np.int64(1 << 30), np.int64(0))
    best_index = np.zeros((n_poses, width), dtype=out_dtype)

    in_bounds = (
        real
        & (io_class >= 0)
        & (io_class < candidates.shape[0])
        & (terminus >= 0)
        & (terminus < candidates.shape[1])
        & (variant >= 0)
        & (variant < candidates.shape[2])
    )
    if not np.any(in_bounds) or n_bt == 0 or candidates.shape[3] == 0:
        return selected, best_score, best_index

    p_idx, r_idx = np.nonzero(in_bounds)
    io_a = io_class[p_idx, r_idx]
    term_a = terminus[p_idx, r_idx]
    var_a = variant[p_idx, r_idx]
    pres_a = present[p_idx, r_idx]
    extra_weight = np.int64(2 * (n_atoms + 1))

    sel_a = np.full(len(p_idx), -1, dtype=out_dtype)
    score_a = np.full(len(p_idx), np.int64(1 << 30), dtype=np.int64)
    idx_a = np.zeros(len(p_idx), dtype=out_dtype)

    for k in range(candidates.shape[3]):
        bt = candidates[io_a, term_a, var_a, k]
        ok = valid[io_a, term_a, var_a, k] & (bt >= 0) & (bt < n_bt)
        if not np.any(ok):
            continue
        ok_pos = np.nonzero(ok)[0]
        bt_ok = bt[ok_pos]
        pres_ok = pres_a[ok_pos]
        sc = (
            nondefault[bt_ok].astype(np.int64)
            + (pres_ok & absent[bt_ok]).sum(axis=1, dtype=np.int64) * extra_weight
            + ((~pres_ok) & nonterminal[bt_ok]).sum(axis=1, dtype=np.int64)
            * np.int64(2)
        )
        better = sc < score_a[ok_pos]
        if np.any(better):
            upd = ok_pos[better]
            score_a[upd] = sc[better]
            sel_a[upd] = bt_ok[better]
            idx_a[upd] = k

    selected[p_idx, r_idx] = sel_a
    best_score[p_idx, r_idx] = score_a
    best_index[p_idx, r_idx] = idx_a
    return selected, best_score, best_index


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
    chains = np.asarray(chains)
    types = np.asarray(types)
    disconnected = np.asarray(disconnected, dtype=bool)
    real = np.asarray(real, dtype=bool)
    class_polymeric = np.asarray(class_polymeric, dtype=bool)
    class_ports = np.asarray(class_ports)
    cycles = np.asarray(cycles).reshape(-1, 3)
    explicit_ports = np.asarray(explicit_ports, dtype=bool)

    n_poses, width = chains.shape
    n_cls = class_polymeric.shape[0]
    if width == 0:
        empty_i = np.empty((n_poses, 0), dtype=types.dtype)
        empty_b = np.empty((n_poses, 0), dtype=bool)
        return empty_i, empty_b, empty_b.copy(), empty_b.copy()

    safe_t = np.clip(types, 0, max(n_cls - 1, 0))
    poly = (
        real & (types >= 0) & (types < n_cls) & class_polymeric[safe_t]
        if n_cls > 0
        else np.zeros((n_poses, width), dtype=bool)
    )

    # Preserve legacy padding metadata (-1 indexes the final canonical class).
    port_t = np.where(types == -1, n_cls - 1, types)
    port_valid = (port_t >= 0) & (port_t < n_cls) if n_cls > 0 else np.zeros_like(poly)
    safe_pt = np.clip(port_t, 0, max(n_cls - 1, 0))
    if n_cls > 0:
        down_port = port_valid & (class_ports[safe_pt, 0] >= 0)
        up_port = port_valid & (class_ports[safe_pt, 1] >= 0)
    else:
        down_port = np.zeros_like(poly)
        up_port = np.zeros_like(poly)

    previous = np.zeros((n_poses, width), dtype=bool)
    next_ = np.zeros((n_poses, width), dtype=bool)
    prev_poly = np.zeros((n_poses, width), dtype=bool)
    next_poly = np.zeros((n_poses, width), dtype=bool)
    if width > 1:
        same = chains[:, :-1] == chains[:, 1:]
        previous[:, 1:] = same
        next_[:, :-1] = same
        prev_poly[:, 1:] = poly[:, :-1]
        next_poly[:, :-1] = poly[:, 1:]

    first = (real & ~previous) | (previous & ~prev_poly)
    last = (real & ~next_) | (next_ & ~next_poly)
    if width > 1:
        first[:, 1:] |= (
            ~up_port[:, :-1]
            | ~down_port[:, 1:]
            | explicit_ports[:, :-1, 1]
            | explicit_ports[:, 1:, 0]
        )
        last[:, :-1] |= (
            ~up_port[:, :-1]
            | ~down_port[:, 1:]
            | explicit_ports[:, :-1, 1]
            | explicit_ports[:, 1:, 0]
        )

    down = ((first & ~disconnected[..., 0]) | (poly & ~down_port)) & ~explicit_ports[
        ..., 0
    ]
    up = ((last & ~disconnected[..., 1]) | (poly & ~up_port)) & ~explicit_ports[..., 1]

    for row in cycles:
        p, r_up, r_down = int(row[0]), int(row[1]), int(row[2])
        if 0 <= p < n_poses:
            if 0 <= r_up < width:
                up[p, r_up] = False
            if 0 <= r_down < width:
                down[p, r_down] = False

    termini = np.where(
        ~poly, 1, np.where(down, np.where(up, 3, 0), np.where(up, 2, 1))
    ).astype(types.dtype)
    return termini, first, last, poly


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
    """Allow gap termini only when strictly fewer extraneous atoms and no atom is traded away."""
    present = np.asarray(present, dtype=bool)
    types = np.asarray(types)
    variants = np.asarray(variants)
    termini = np.asarray(termini)
    broken = np.asarray(broken, dtype=bool)
    real = np.asarray(real, dtype=bool)
    candidates = np.asarray(candidates)
    valid = np.asarray(valid, dtype=bool)
    absent = np.asarray(absent, dtype=bool)

    output = termini.copy()
    down = (termini == 0) | (termini == 3) | broken[..., 0]
    up = (termini == 2) | (termini == 3) | broken[..., 1]
    alternative = np.where(down, np.where(up, 3, 0), np.where(up, 2, 1)).astype(
        termini.dtype
    )

    n_atoms = present.shape[2]
    n_candidates = candidates.shape[3]
    n_bt = absent.shape[0]
    check_rows = np.argwhere(real & (alternative != termini))
    for p, r in check_rows:
        orig = int(termini[p, r])
        alt = int(alternative[p, r])
        t = max(int(types[p, r]), 0)
        v = max(int(variants[p, r]), 0)
        if t >= candidates.shape[0] or v >= candidates.shape[2]:
            continue
        pres_pr = present[p, r]
        terms = (orig, alt)
        counts = np.full((2, n_candidates), n_atoms + 1, dtype=np.int64)
        bts = np.full((2, n_candidates), -1, dtype=np.int64)
        for side, term in enumerate(terms):
            if term < 0 or term >= candidates.shape[1]:
                continue
            for k in range(n_candidates):
                if valid[t, term, v, k]:
                    bt = int(candidates[t, term, v, k])
                    if 0 <= bt < n_bt:
                        bts[side, k] = bt
                        counts[side, k] = int((pres_pr & absent[bt]).sum())
        min0 = int(counts[0].min(initial=n_atoms + 1))
        min1 = int(counts[1].min(initial=n_atoms + 1))
        if min1 >= min0:
            continue
        orig_best = bts[0, (counts[0] == min0) & (bts[0] >= 0)]
        alt_best = bts[1, (counts[1] == min1) & (bts[1] >= 0)]
        could_keep = (
            (~absent[orig_best]).any(axis=0)
            if orig_best.size
            else np.zeros(n_atoms, dtype=bool)
        )
        could_lose = (
            absent[alt_best].any(axis=0)
            if alt_best.size
            else np.zeros(n_atoms, dtype=bool)
        )
        if not np.any(pres_pr & could_keep & could_lose):
            output[p, r] = alt
    return output


def canonical_variants(
    types: np.ndarray,
    variants: np.ndarray,
    termini: np.ndarray,
    valid: np.ndarray,
    neutral_base: int,
) -> np.ndarray:
    """Fall back from neutral-terminus variants when no valid candidate exists."""
    types = np.asarray(types)
    variants = np.asarray(variants)
    termini = np.asarray(termini)
    valid = np.asarray(valid, dtype=bool)

    output = variants.copy()
    has_any = valid.any(axis=3)
    in_bounds = (
        (variants >= neutral_base)
        & (variants < valid.shape[2])
        & (types >= 0)
        & (types < valid.shape[0])
        & (termini >= 0)
        & (termini < valid.shape[1])
    )
    if np.any(in_bounds):
        p_idx, r_idx = np.nonzero(in_bounds)
        fits = has_any[
            types[p_idx, r_idx], termini[p_idx, r_idx], variants[p_idx, r_idx]
        ]
        fallback = ~fits
        if np.any(fallback):
            output[p_idx[fallback], r_idx[fallback]] -= neutral_base
    return output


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
    types = np.asarray(types)
    chains = np.asarray(chains)
    up = np.asarray(up)
    down = np.asarray(down)
    coordinates = np.asarray(coordinates)
    explicit_pairs = np.asarray(explicit_pairs).reshape(-1, 3)

    n_poses, width = types.shape
    n_cls = up.shape[0]
    n_atoms = coordinates.shape[2]
    cutoff2 = float(cutoff) * float(cutoff)
    partner = np.full((n_poses, width), -1, dtype=types.dtype)

    explicit_by_pose: dict[int, list[tuple[int, int]]] = {}
    for row in explicit_pairs:
        p = int(row[0])
        explicit_by_pose.setdefault(p, []).append((int(row[1]), int(row[2])))

    def is_poly(p: int, r: int) -> bool:
        t = int(types[p, r])
        return (
            0 <= t < n_cls
            and int(chains[p, r]) >= 0
            and (int(up[t]) >= 0 or int(down[t]) >= 0)
        )

    def close_run(p: int, first: int, last: int) -> None:
        if first < 0 or last <= first:
            return
        ua = int(up[int(types[p, last])])
        da = int(down[int(types[p, first])])
        if ua < 0 or da < 0 or ua >= n_atoms or da >= n_atoms:
            return
        delta = coordinates[p, last, ua] - coordinates[p, first, da]
        d2 = float(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
        if not (d2 < cutoff2):
            return
        for ex_last, ex_first in explicit_by_pose.get(p, ()):
            if ex_last == last or ex_first == first:
                return
        partner[p, last] = first

    for p in range(n_poses):
        first = -1
        for r in range(width):
            poly = is_poly(p, r)
            continues = (
                first >= 0 and poly and int(chains[p, r]) == int(chains[p, r - 1])
            )
            if not continues:
                close_run(p, first, r - 1)
                first = r if poly else -1
        close_run(p, first, width - 1)
    return partner


def canonical_connection_errors(
    types: np.ndarray,
    connections: np.ndarray,
) -> np.ndarray:
    """Validate endpoint bounds, non-self-connections, and reciprocity."""
    types = np.asarray(types)
    connections = np.asarray(connections)
    n_poses, width, n_ports, _ = connections.shape
    if n_poses == 0 or width == 0 or n_ports == 0:
        return np.zeros((n_poses, width, n_ports), dtype=bool)

    other_r = connections[..., 0]
    other_p = connections[..., 1]
    present = other_r >= 0

    r_grid = np.arange(width, dtype=np.int64)[None, :, None]
    p_grid = np.arange(n_ports, dtype=np.int64)[None, None, :]
    pose_grid = np.arange(n_poses, dtype=np.int64)[:, None, None]

    in_bounds = (
        (other_r >= 0)
        & (other_r < width)
        & (other_p >= 0)
        & (other_p < n_ports)
        & (other_r != r_grid)
        & (types[:, :, None] >= 0)
    )
    safe_r = np.where(in_bounds, other_r, 0)
    safe_p = np.where(in_bounds, other_p, 0)
    other_real = types[pose_grid, safe_r] >= 0
    rev = connections[pose_grid, safe_r, safe_p]
    recip = (rev[..., 0] == r_grid) & (rev[..., 1] == p_grid)

    valid = (~present) | (in_bounds & other_real & recip)
    return ~valid


def canonical_wiring(  # noqa: C901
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
    types = np.asarray(types)
    polymeric = np.asarray(polymeric, dtype=bool)
    first = np.asarray(first, dtype=bool)
    last = np.asarray(last, dtype=bool)
    disconnected = np.asarray(disconnected, dtype=bool)
    up = np.asarray(up)
    down = np.asarray(down)
    disulfide_port = np.asarray(disulfide_port)
    disulfides = np.asarray(disulfides).reshape(-1, 3)
    cycles = np.asarray(cycles).reshape(-1, 3)
    explicit_connections = np.asarray(explicit_connections).reshape(-1, 5)

    n_poses, width = types.shape
    n_bt = up.shape[0]
    out_dtype = types.dtype
    connections = np.full((n_poses, width, max_connections, 2), -1, dtype=out_dtype)
    status = np.zeros(n_poses, dtype=out_dtype)

    def join(p: int, a: int, ac: int, b: int, bc: int) -> None:
        if (
            a < 0
            or b < 0
            or a >= width
            or b >= width
            or ac < 0
            or bc < 0
            or ac >= max_connections
            or bc >= max_connections
            or int(types[p, a]) < 0
            or int(types[p, b]) < 0
        ):
            status[p] = 2
            return
        connections[p, a, ac, 0] = b
        connections[p, a, ac, 1] = bc
        connections[p, b, bc, 0] = a
        connections[p, b, bc, 1] = ac

    def seq_endpoint(p: int, r: int, is_next: bool) -> bool:
        nb = r + (1 if is_next else -1)
        return (
            0 <= nb < width
            and int(types[p, r]) >= 0
            and int(types[p, nb]) >= 0
            and bool(polymeric[p, r])
            and not bool(last[p, r] if is_next else first[p, r])
            and not bool(disconnected[p, r, 1 if is_next else 0])
        )

    for p in range(n_poses):
        if np.any((types[p] < -1) | (types[p] >= n_bt)):
            status[p] = 2
            continue
        previous = 0
        for r in range(width):
            if not seq_endpoint(p, r, True):
                continue
            while previous < width and not seq_endpoint(p, previous, False):
                previous += 1
            if previous == width:
                status[p] = 1
                break
            join(
                p,
                r,
                int(up[int(types[p, r])]),
                previous,
                int(down[int(types[p, previous])]),
            )
            previous += 1
        while previous < width and not seq_endpoint(p, previous, False):
            previous += 1
        if previous < width:
            status[p] = 1

        for kind, rows in ((0, disulfides), (1, cycles)):
            for row in rows:
                rp = int(row[0])
                if rp < 0 or rp >= n_poses:
                    status[p] = 2
                    continue
                if rp != p:
                    continue
                a, b = int(row[1]), int(row[2])
                if (
                    a < 0
                    or b < 0
                    or a >= width
                    or b >= width
                    or int(types[p, a]) < 0
                    or int(types[p, b]) < 0
                ):
                    status[p] = 2
                    continue
                ta, tb = int(types[p, a]), int(types[p, b])
                ac = int(up[ta]) if kind else int(disulfide_port[ta])
                bc = int(down[tb]) if kind else int(disulfide_port[tb])
                join(p, a, ac, b, bc)

        for row in explicit_connections:
            rp = int(row[0])
            if rp < 0 or rp >= n_poses:
                status[p] = 2
                continue
            if rp == p:
                join(p, int(row[1]), int(row[2]), int(row[3]), int(row[4]))

    bad = canonical_connection_errors(types, connections)
    if bad.size:
        bad_poses = bad.any(axis=(1, 2))
        status[bad_poses] = 3
    return connections, status
