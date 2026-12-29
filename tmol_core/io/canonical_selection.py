"""Pure-NumPy canonical block-type selection, termini, cycles, and connection wiring."""

from __future__ import annotations

from itertools import zip_longest as _zip_longest

import numpy as np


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


def _candidate_bounds(shape, types, termini, variants, minimum=0):
    n_types, n_terms, n_variants = shape[:3]
    return (
        (types >= 0)
        & (types < n_types)
        & (termini >= 0)
        & (termini < n_terms)
        & (variants >= minimum)
        & (variants < n_variants)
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
    present, real = map(_bool_array, (present, real))
    io_class, terminus, variant, candidates = map(
        np.asarray, (io_class, terminus, variant, candidates)
    )
    valid, absent, nonterminal, nondefault = map(
        _bool_array, (valid, absent, nonterminal, nondefault)
    )

    n_poses, width = real.shape
    n_atoms, n_bt = present.shape[2], absent.shape[0]
    selected = np.full((n_poses, width), -1, dtype=io_class.dtype)
    best_score = np.where(real, np.int64(1 << 30), np.int64(0))
    best_index = np.zeros_like(selected)

    in_bounds = real & _candidate_bounds(candidates.shape, io_class, terminus, variant)
    if not np.any(in_bounds) or n_bt == 0 or candidates.shape[3] == 0:
        return selected, best_score, best_index

    rows = np.nonzero(in_bounds)
    key = io_class[rows], terminus[rows], variant[rows]
    pres_a = present[rows]
    extra_weight = np.int64(2 * (n_atoms + 1))
    score_a = best_score[rows]

    for k in range(candidates.shape[3]):
        bt = candidates[*key, k]
        ok = valid[*key, k] & (bt >= 0) & (bt < n_bt)
        if not np.any(ok):
            continue
        ok_pos = np.nonzero(ok)[0]
        bt_ok, pres_ok = bt[ok_pos], pres_a[ok_pos]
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
            target = rows[0][upd], rows[1][upd]
            selected[target], best_index[target] = bt_ok[better], k

    best_score[rows] = score_a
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
    chains, types = map(np.asarray, (chains, types))
    disconnected, real, class_polymeric = map(
        _bool_array, (disconnected, real, class_polymeric)
    )
    class_ports = np.asarray(class_ports)
    cycles = np.asarray(cycles).reshape(-1, 3)
    explicit_ports = _bool_array(explicit_ports)

    n_poses, width = chains.shape
    n_cls = class_polymeric.shape[0]
    if width == 0:
        empty = np.empty(chains.shape, dtype=bool)
        return np.empty(chains.shape, types.dtype), empty, empty.copy(), empty.copy()

    if n_cls:
        valid = (types >= 0) & (types < n_cls)
        poly = real & valid & class_polymeric[np.clip(types, 0, n_cls - 1)]
        # Padding (-1) inherits the final class's port metadata.
        port_valid = valid | (types == -1)
        port_t = np.where(valid, types, n_cls - 1)
        down_port = port_valid & (class_ports[port_t, 0] >= 0)
        up_port = port_valid & (class_ports[port_t, 1] >= 0)
    else:
        poly = down_port = up_port = np.zeros(chains.shape, dtype=bool)

    first, last = real.copy(), real.copy()
    if width > 1:
        same = chains[:, :-1] == chains[:, 1:]
        break_edge = (
            ~up_port[:, :-1]
            | ~down_port[:, 1:]
            | explicit_ports[:, :-1, 1]
            | explicit_ports[:, 1:, 0]
        )
        first[:, 1:] = break_edge | np.where(same, ~poly[:, :-1], real[:, 1:])
        last[:, :-1] = break_edge | np.where(same, ~poly[:, 1:], real[:, :-1])

    down = ((first & ~disconnected[..., 0]) | (poly & ~down_port)) & ~explicit_ports[
        ..., 0
    ]
    up = ((last & ~disconnected[..., 1]) | (poly & ~up_port)) & ~explicit_ports[..., 1]

    for row in cycles:
        p, r_up, r_down = map(int, row)
        if 0 <= p < n_poses:
            if 0 <= r_up < width:
                up[p, r_up] = False
            if 0 <= r_down < width:
                down[p, r_down] = False

    return np.where(poly, _termini(down, up), 1).astype(types.dtype), first, last, poly


def _termini(down, up):
    return np.where(down, np.where(up, 3, 0), np.where(up, 2, 1))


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
    present = _bool_array(present)
    types, variants, termini = map(np.asarray, (types, variants, termini))
    broken, real = map(_bool_array, (broken, real))
    candidates = np.asarray(candidates)
    valid, absent = map(_bool_array, (valid, absent))

    output = termini.copy()
    down = (termini == 0) | (termini == 3) | broken[..., 0]
    up = (termini == 2) | (termini == 3) | broken[..., 1]
    alternative = _termini(down, up).astype(termini.dtype)

    n_atoms, n_candidates, n_bt = (
        present.shape[2],
        candidates.shape[3],
        absent.shape[0],
    )
    for p, r in np.argwhere(real & (alternative != termini)):
        orig, alt = int(termini[p, r]), int(alternative[p, r])
        t, v = max(int(types[p, r]), 0), max(int(variants[p, r]), 0)
        if t >= candidates.shape[0] or v >= candidates.shape[2]:
            continue
        pres_pr = present[p, r]
        best = []
        for term in (orig, alt):
            minimum, matches = n_atoms + 1, []
            if 0 <= term < candidates.shape[1]:
                for k in range(n_candidates):
                    if not valid[t, term, v, k]:
                        continue
                    bt = int(candidates[t, term, v, k])
                    if 0 <= bt < n_bt:
                        count = int((pres_pr & absent[bt]).sum())
                        if count < minimum:
                            minimum, matches = count, [bt]
                        elif count == minimum:
                            matches.append(bt)
            best.append((minimum, matches))
        (min0, orig_best), (min1, alt_best) = best
        if min1 < min0 and not np.any(
            pres_pr & (~absent[orig_best]).any(axis=0) & absent[alt_best].any(axis=0)
        ):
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
    types, variants, termini = map(np.asarray, (types, variants, termini))
    valid = _bool_array(valid)

    output = variants.copy()
    has_any = valid.any(axis=3)
    in_bounds = _candidate_bounds(valid.shape, types, termini, variants, neutral_base)
    if np.any(in_bounds):
        rows = np.nonzero(in_bounds)
        fallback = ~has_any[types[rows], termini[rows], variants[rows]]
        if np.any(fallback):
            p, r = rows
            output[p[fallback], r[fallback]] -= neutral_base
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
    types, chains, up, down, coordinates = map(
        np.asarray, (types, chains, up, down, coordinates)
    )
    explicit_pairs = np.asarray(explicit_pairs).reshape(-1, 3)

    n_poses, width = types.shape
    n_cls, n_atoms = up.shape[0], coordinates.shape[2]
    cutoff2 = float(cutoff) * float(cutoff)
    partner = np.full((n_poses, width), -1, dtype=types.dtype)
    explicit_up, explicit_down = set(), set()
    for pose, last, first in explicit_pairs:
        explicit_up.add((int(pose), int(last)))
        explicit_down.add((int(pose), int(first)))

    def is_poly(p: int, r: int) -> bool:
        t = int(types[p, r])
        return (
            0 <= t < n_cls
            and int(chains[p, r]) >= 0
            and (int(up[t]) >= 0 or int(down[t]) >= 0)
        )

    for p in range(n_poses):
        first = -1
        for r in range(width + 1):
            poly = r < width and is_poly(p, r)
            if first >= 0 and poly and int(chains[p, r]) == int(chains[p, r - 1]):
                continue
            start, last = first, r - 1
            first = r if poly else -1
            if start < 0 or last <= start:
                continue
            ua, da = int(up[int(types[p, last])]), int(down[int(types[p, start])])
            if not (0 <= ua < n_atoms and 0 <= da < n_atoms):
                continue
            delta = coordinates[p, last, ua] - coordinates[p, start, da]
            d2 = float(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
            if (
                d2 < cutoff2
                and (p, last) not in explicit_up
                and (p, start) not in explicit_down
            ):
                partner[p, last] = start
    return partner


def canonical_connection_errors(
    types: np.ndarray, connections: np.ndarray
) -> np.ndarray:
    """Validate endpoint bounds, non-self-connections, and reciprocity."""
    types, connections = np.asarray(types), np.asarray(connections)
    n_poses, width, n_ports, _ = connections.shape
    if not (n_poses and width and n_ports):
        return np.zeros((n_poses, width, n_ports), dtype=bool)

    other_r, other_p = connections[..., 0], connections[..., 1]
    present = other_r >= 0
    pose_grid, r_grid, p_grid = np.ogrid[:n_poses, :width, :n_ports]
    in_bounds = (
        present
        & (other_r < width)
        & (other_p >= 0)
        & (other_p < n_ports)
        & (other_r != r_grid)
        & (types[:, :, None] >= 0)
    )
    safe_r, safe_p = np.where(in_bounds, other_r, 0), np.where(in_bounds, other_p, 0)
    other_real = types[pose_grid, safe_r] >= 0
    rev = connections[pose_grid, safe_r, safe_p]
    recip = (rev[..., 0] == r_grid) & (rev[..., 1] == p_grid)
    return present & ~(in_bounds & other_real & recip)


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
    polymeric, first, last, disconnected = map(
        _bool_array, (polymeric, first, last, disconnected)
    )
    up, down, disulfide_port = map(np.asarray, (up, down, disulfide_port))
    disulfides = np.asarray(disulfides).reshape(-1, 3)
    cycles = np.asarray(cycles).reshape(-1, 3)
    explicit_connections = np.asarray(explicit_connections).reshape(-1, 5)

    n_poses, width = types.shape
    n_bt = up.shape[0]
    connections = np.full((*types.shape, max_connections, 2), -1, dtype=types.dtype)
    status = np.zeros(n_poses, dtype=types.dtype)

    real = types >= 0

    def valid_pair(p, a, b):
        return 0 <= a < width and 0 <= b < width and real[p, a] and real[p, b]

    def pose_rows(p, rows):
        for row in rows:
            rp = int(row[0])
            if not 0 <= rp < n_poses:
                status[p] = 2
            elif rp == p:
                yield row

    def join(p: int, a: int, ac: int, b: int, bc: int) -> None:
        ports_ok = 0 <= ac < max_connections and 0 <= bc < max_connections
        if not ports_ok or not valid_pair(p, a, b):
            status[p] = 2
            return
        connections[p, a, ac] = b, bc
        connections[p, b, bc] = a, ac

    adjacent = real[:, :-1] & real[:, 1:]
    outgoing = adjacent & polymeric[:, :-1] & ~last[:, :-1] & ~disconnected[:, :-1, 1]
    incoming = adjacent & polymeric[:, 1:] & ~first[:, 1:] & ~disconnected[:, 1:, 0]

    for p in range(n_poses):
        if np.any((types[p] < -1) | (types[p] >= n_bt)):
            status[p] = 2
            continue
        sources = np.flatnonzero(outgoing[p]).tolist()
        targets = (np.flatnonzero(incoming[p]) + 1).tolist()
        for a, b in _zip_longest(sources, targets):
            if a is None or b is None:
                status[p] = 1
                break
            join(p, a, int(up[int(types[p, a])]), b, int(down[int(types[p, b])]))

        for rows, left, right in (
            (disulfides, disulfide_port, disulfide_port),
            (cycles, up, down),
        ):
            for row in pose_rows(p, rows):
                a, b = int(row[1]), int(row[2])
                if valid_pair(p, a, b):
                    ta, tb = int(types[p, a]), int(types[p, b])
                    join(p, a, int(left[ta]), b, int(right[tb]))
                else:
                    status[p] = 2

        for row in pose_rows(p, explicit_connections):
            join(p, int(row[1]), int(row[2]), int(row[3]), int(row[4]))

    bad = canonical_connection_errors(types, connections)
    status[bad.any(axis=(1, 2))] = 3
    return connections, status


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
    from tmol_core.io.disulfides import prepare_disulfide_search, resolve_disulfides
    from tmol_core.io.metal_detection import (
        _donor_patches,
        _metal_connection_rows,
        find_metal_geometries,
        hydrogens_facing_metals_swaps,
    )
    from tmol_core.io.protonation import (
        neutral_terminus_patches,
        select_protonation_variants_host,
    )

    observed = np.where(present[..., None], coords, np.nan)
    if (
        skip_single_res_disulfide and types.shape[1] == 1 and disulfides is None
    ) or not co.cys_inds.cys_co_aa_inds:
        found_dslf = np.empty((0, 3), dtype=np.int32)
        variants = np.zeros_like(types, dtype=np.int32)
    else:
        plan = prepare_disulfide_search(
            co.cys_inds.cys_co_aa_inds,
            types,
            disulfides,
            find_additional_disulfides,
            sg_atoms=co.cys_inds.sg_atoms_for_co_cys,
        )
        found_dslf, variants = resolve_disulfides(
            plan, observed if plan.search else None, co.cys_inds.sg_atom_for_co_cys
        )
        found_dslf = np.asarray(found_dslf, dtype=np.int32).reshape(-1, 3)
        variants = np.asarray(variants, dtype=np.int32)

    if explicit_protonation is not None:
        exp_arr = np.asarray(explicit_protonation)
        pbt = grow_palette(
            pbt, neutral_terminus_patches(co, pbt.chem_db, types, exp_arr), set()
        )
    else:
        exp_arr = None

    chemistry = co, pbt.chem_db, types
    metal_variants, assignments = find_metal_geometries(
        *chemistry,
        observed,
        excluded_donor_residues=variants != 0,
        declared_sites=declared_metal_sites,
        required_donors=required_metal_donors,
        find_additional=find_additional_metal_coordination,
        require_all_donors=require_all_metal_donors,
    )
    variants = np.where(metal_variants != 0, metal_variants, variants).astype(np.int32)

    swaps = (
        hydrogens_facing_metals_swaps(*chemistry, observed, assignments)
        if assignments
        else []
    )
    if swaps:
        observed, present = observed.copy(), present.copy()
        for pose, res, a, b in swaps:
            observed[pose, res, [a, b]] = observed[pose, res, [b, a]]
            present[pose, res, [a, b]] = present[pose, res, [b, a]]
        if on_metal_swaps is not None:
            on_metal_swaps(swaps)

    resolved_present = present
    his_types = co.his_inds.his_co_aa_inds
    his_rows = np.nonzero(np.isin(types, his_types)) if his_types else None
    if his_rows is not None and len(his_rows[0]):
        variants, observed, resolved_present = resolve_histidine(
            observed, types, variants, present, his_rows
        )
        variants = np.asarray(variants, dtype=np.int32)
        resolved_present = np.asarray(resolved_present, dtype=bool)

    variants = select_protonation_variants_host(
        *chemistry,
        variants,
        resolved_present,
        metal_assignments=assignments,
        extra_bonds=extra_bonds,
    ).astype(np.int32)
    if exp_arr is not None:
        override = exp_arr.astype(np.int32, copy=True)
        if len(found_dslf):
            override[found_dslf[:, 0], found_dslf[:, 1]] = -1
            override[found_dslf[:, 0], found_dslf[:, 2]] = -1
        variants = np.where(override >= 0, override, variants)

    patches = _donor_patches(*chemistry, assignments) + neutral_terminus_patches(
        *chemistry, variants
    )
    metal_classes = {
        co.restype_io_equiv_classes[int(types[p, r])] for (p, r), _ in assignments
    }
    pbt = grow_palette(pbt, patches, metal_classes)
    metal_rows = _rows(_metal_connection_rows(assignments), 5)
    resolved = pbt, found_dslf, variants, observed, resolved_present
    return *resolved, assignments, metal_rows, swaps


def _rows(arr, width: int) -> np.ndarray:
    return np.asarray(() if arr is None else arr, dtype=np.int32).reshape(-1, width)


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
    from tmol_core.io.canonical import candidate_score_thresholds
    from tmol_core.io.connections import (
        prepare_covalent_connections,
        prepare_metal_connections,
    )

    types, chains, variants = (
        np.asarray(a, dtype=np.int32) for a in (types, chains, variants)
    )
    present = _bool_array(present)
    port_shape = (*types.shape, 2)
    gaps = np.zeros(port_shape, bool) if gaps is None else _bool_array(gaps)
    disulfides, cycles = _rows(disulfides, 3), _rows(cycles, 3)
    covalent_bonds, metal_rows = _rows(covalent_bonds, 5), _rows(metal_rows, 5)

    real = types >= 0
    explicit_ports = np.zeros(port_shape, bool)
    if len(covalent_bonds):
        p = covalent_bonds[:, 0]
        for col in (1, 3):
            r, a = covalent_bonds[:, col : col + 2].T
            if np.any(~real[p, r]) or np.any((a < 0) | (a >= present.shape[2])):
                raise ValueError("covalent_bonds must refer to real canonical atoms")
            rows, sides = np.nonzero(
                a[:, None] == prepared.co_polymer_connection_atoms[types[p, r]]
            )
            explicit_ports[p[rows], r[rows], sides] = True

    classes = prepared.co_equiv_class_is_polymeric, prepared.co_polymer_connection_atoms
    termini, first, last, polymeric = canonical_chain_endings(
        chains, types, gaps, real, *classes, cycles, explicit_ports
    )
    cand_bt = prepared.var_combo_candidate_bt_index.astype(np.int32)
    cand_ok = prepared.var_combo_is_real_candidate
    bt_abs = prepared.bt_canonical_atom_is_absent
    bt_patch = prepared.bt_non_term_patch_added_canonical_atom_is_present
    palette = cand_bt, cand_ok, bt_abs
    termini = canonical_atom_termini(
        present, types, variants, termini, gaps & polymeric[..., None], real, *palette
    )
    variants = canonical_variants(
        types, variants, termini, cand_ok, NEUTRAL_TERMINUS_VAR_BASE
    )
    sel_args = present, real, types, termini, variants, *palette
    selected, scores, _ = select_canonical_candidates(
        *sel_args, bt_patch, prepared.bt_is_non_default_terminus
    )
    warn_th, fail_th = candidate_score_thresholds(co.max_n_canonical_atoms)
    bad_mask = real & ((selected < 0) | (scores >= warn_th))
    if bad_mask.any():
        err_parts = []
        for i, j in zip(*np.nonzero(bad_mask)):
            i, j = int(i), int(j)
            rt, tv, vv = int(types[i, j]), int(termini[i, j]), int(variants[i, j])
            eq = co.restype_io_equiv_classes[rt]
            cands, ok = cand_bt[rt, tv, vv], cand_ok[rt, tv, vv]
            if not ok.any():
                err_parts.append(
                    f"No block type candidates for pose={i} residue={j} {eq}: "
                    f"termini={('down', 'neither', 'up', 'both')[tv]}, variant={vv}. "
                    "Check prepared polymer connections and input chain topology.\n"
                )
                continue
            for k in np.flatnonzero(ok).tolist():
                which_bt = int(cands[k])
                cbt = block_types[which_bt]
                err_parts.append(
                    f"Failed to resolve block type for {i} {j} {eq}\n"
                    f" {i} {j} {k} {which_bt} {cbt.name} restype {rt} equiv class {eq}\n"
                )
                atom_names = co.restypes_ordered_atom_names[cbt.io_equiv_class]
                extra = present[i, j] & bt_abs[which_bt]
                missing = ~present[i, j] & bt_patch[which_bt]
                for mask, msg in (
                    (extra, "provided but absent from candidate"),
                    (missing, "missing but present in candidate"),
                ):
                    for a in np.flatnonzero(mask).tolist():
                        err_parts.append(f" atom {atom_names[a]} {msg} {cbt.name}\n")
        full_msg = (
            "failed to resolve a block type from the candidates available\n "
            + " ".join(err_parts)
        )
        if np.any(real & ((selected < 0) | (scores >= fail_th))):
            raise strict_error_cls(
                full_msg + "Best candidate exceeds failure threshold"
            )
        if logger is not None:
            logger.warning(full_msg)

    context = co, block_types, conjugations
    covalent = prepare_covalent_connections(*context, selected, covalent_bonds)
    metal = prepare_metal_connections(*context, covalent.block_types, metal_rows)
    if logger is not None:
        for message in (*covalent.warnings, *metal.warnings):
            logger.warning(message)
    selected = metal.block_types.astype(np.int32)
    edges = _rows(covalent.connections + metal.connections, 5)
    ports = (
        np.array([bt.up_connection_ind for bt in block_types], np.int32),
        np.array([bt.down_connection_ind for bt in block_types], np.int32),
        np.array(
            [bt.connection_to_cidx.get("dslf", -1) for bt in block_types], np.int32
        ),
    )
    topology = selected, polymeric, first, last, gaps
    connections, status = canonical_wiring(
        *topology, *ports, disulfides, cycles, edges, max_n_conn
    )
    if np.any(status):
        raise ValueError(
            f"invalid canonical connection topology (per-pose status {status.tolist()})"
        )
    return selected, connections
