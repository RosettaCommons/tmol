"""Private synchronous CPU beta2016 scoring for packed NumPy rotamers."""

from functools import partial
from typing import Callable, NamedTuple

import attr
import numpy as np

from tmol_core._host_ops import HostCall, bind_host
from tmol_core.array import check_int32, host_offsets
from tmol_core.pack.rotamer_set import _ROTAMER_LEAVES
from tmol_core.pack.samplers import matches_pose_chemistry
from tmol_core.pack.streaming import (
    PACK_ROTAMER_BLOCK_PAIR_WINDOW,
    block_pair_count,
    complete_table_fits_window,
    packing_windows,
    rotamer_pair_bound,
)
from tmol_core.scoring import _host, channels, hbond, plan
from tmol_core.scoring.score_function import beta2016_weights, validate_offload

# A page of three int32 rows and one float32 score occupies at most 16 MiB.
_HOST_SCORE_WINDOW = 1024 * 1024


def _spatial_windows(layout, limit):
    """Bound each upper-triangular dispatch before pruning by distance."""
    counts, offsets = layout
    begin = size = used = 0
    for pose, row in enumerate(counts):
        for i, n in enumerate(row):
            # A diagonal block emits its own rotamers, not their product.
            bounds = (np.cumsum(row[i:], dtype=np.int64) - n + 1) * n
            start = 0
            while start < len(bounds):
                offset = int(bounds[start - 1]) if start else 0
                stop = min(
                    start + PACK_ROTAMER_BLOCK_PAIR_WINDOW - size,
                    int(bounds.searchsorted(offset + limit - used, side="right")),
                )
                if stop == start:
                    if size:
                        yield begin, size, layout
                        begin, size, used = begin + size, 0, 0
                        continue
                    # Preserve left-major pair order even when one very dense
                    # pair needs multiple calls. The original spheres enclose
                    # every subrange and global rotamer IDs are unchanged.
                    j = i + start
                    page = counts.copy(), offsets.copy()
                    step = limit if i == j else max(1, limit // int(row[j]))
                    for left, height in packing_windows(int(n), step):
                        page[0][pose, i] = height
                        page[1][pose, i] = offsets[pose, i] + left
                        if i == j:
                            yield begin, 1, page
                            continue
                        for right, width in packing_windows(int(row[j]), limit):
                            page[0][pose, j] = width
                            page[1][pose, j] = offsets[pose, j] + right
                            yield begin, 1, page
                    start += 1
                    begin += 1
                    continue
                size += stop - start
                used += int(bounds[stop - 1]) - offset
                start = stop
    if size:
        yield begin, size, layout


class _PreparedScore(NamedTuple):
    pages: Callable
    stream: bool

    def __call__(self, coords):
        indices, values = zip(
            *self.pages(coords, bounded=self.stream)(topology_only=False)
        )
        return np.concatenate(values), np.concatenate(indices, axis=1)


def _diagonal(poses):
    rows = np.arange(len(poses), dtype=np.int32)
    return np.stack((poses, rows, rows))


def _spatial_inputs(pose, rot, db, host, invoke, preset):
    pbt, topo = pose.packed_block_types, pose.topology()
    radial, (tabs, *params), (pre, suf), reaches = _host._pair_tables(pbt, db, host)
    types = rot.block_type_ind_for_rot
    sep = (topo.near_blocks, topo.bondsep)
    base = (*plan.rotamer_indices(rot), topo.connections)
    bases = invoke(
        HostCall.ROTAMER_HBOND_BASES,
        len(rot.coords),
        *base,
        *hbond.hbond_base_inputs(tabs),
        types,
    )
    weights = np.asarray(
        [preset[k] for k in channels.FUSED_PAIR_CHANNEL_NAMES], np.float32
    )
    radial_args = (
        *plan.radial_rotamer_inputs(rot),
        *sep,
        pbt.n_atoms,
        *radial,
        weights,
    )
    hb_args = (*base, *sep, *tabs, *params, bases, types)
    water_args = (
        *plan.water_inputs(rot),
        topo.connections,
        *pre,
        *sep,
        *suf,
        types,
        rot.group_for_block,
    )
    return {
        plan.PLAN_LJLK_ELEC: (radial_args, max(reaches["ljlk"], reaches["elec"])),
        plan.PLAN_HBOND: (hb_args, reaches["hbond"]),
        plan.PLAN_LK_BALL: (water_args, reaches["lk_ball"]),
    }


def _fixed_inputs(pose, rot, db, host, invoke):
    pbt, conns = pose.packed_block_types, pose.inter_residue_connections
    sites = (rot.block_ind_for_rot, rot.pose_for_rot)
    types, groups = rot.block_type_ind_for_rot, rot.group_for_block
    counts, offs = rot.n_rots_for_block, rot.rot_offset_for_block
    head = (*plan.rotamer_head(rot), conns)
    result = {}
    bonded = None
    for bit, params in _host._bonded_tables(pose, db, host, sampled=True):
        if bit in (plan.PLAN_CARTBONDED, plan.PLAN_GENBONDED):
            if bonded is None:
                bonded = invoke(
                    HostCall.ROTAMER_CANDIDATES,
                    2,
                    *sites,
                    types,
                    counts,
                    groups,
                    conns,
                    offs,
                )
            owners, pairs = bonded
            args = (rot.coord_offset_for_rot, *sites, conns, *params, types, owners)
        elif bit == plan.PLAN_BACKBONE:
            _, pairs = invoke(
                HostCall.ROTAMER_CANDIDATES,
                3,
                counts,
                rot.first_rot_block_type,
                conns,
                params[4],
                offs,
                groups,
            )
            args = (*head, *params, rot.block_ind_for_rot, types, groups)
        else:
            args = (*head, *params, *sites, types, counts)
            pairs, ids = invoke(
                HostCall.ROTAMER_CONNECTIONS, bit, rot.coords, *args, groups
            )
            args = (*args, ids)
        if pairs.shape[1]:
            result[bit] = (args, pairs)
    dun = _host._dunbrack(host, pbt, pose.block_type_ind, db.scoring.dunbrack, types)
    diag = _diagonal(rot.pose_for_rot)
    args = (*head, *dun, rot.pose_for_rot, rot.block_ind_for_rot, types) if dun else ()
    result[plan.PLAN_DUNBRACK] = (args, diag)
    packed = _host.na_block_parameters(pbt)
    if np.any(packed["base"][types] >= 0):
        indices = invoke(
            HostCall.ROTAMER_NA_TOPOLOGY,
            types,
            rot.pose_for_rot,
            rot.block_ind_for_rot,
            *head,
            pbt.atom_downstream_of_conn,
            *packed.values(),
        )
        tabs, attrs = _host.na_parameter_state(db)
        result[plan.PLAN_NA_TORSION] = ((tuple(attrs.values()), *indices, *tabs), diag)
    return result


def _snapshot(pose, rotamers):
    """Validate packed row boundaries before handing offsets to native kernels."""
    fields = {}
    for key in _ROTAMER_LEAVES:
        if key == "coords":
            continue
        indices = getattr(rotamers, key)
        if not isinstance(indices, np.ndarray) or indices.dtype.kind not in "iu":
            raise TypeError("expected integer NumPy rotamer indices")
        fields[key] = check_int32(indices).copy()
    r = attr.evolve(rotamers, **fields)
    counts, types = r.n_rots_for_block, r.block_type_ind_for_rot
    shape = pose.block_type_ind.shape
    pbt = pose.packed_block_types
    if (
        not counts.size
        or counts.shape != shape
        or np.any(counts <= 0)
        or types.shape != (counts.sum(),)
        or np.any(types < 0)
        or np.any(types >= pbt.n_types)
        or r.group_for_block.shape != shape
        or np.any(r.group_for_block != -1)
    ):
        raise ValueError(
            "expected unpadded independent host rotamers matching the pose layout"
        )
    offsets = host_offsets(counts.ravel()).reshape(shape)
    rows = np.repeat(np.arange(counts.size), counts.ravel())
    atoms = pbt.n_atoms[types]
    if (
        r.coords.dtype != np.float32
        or r.coords.shape != (atoms.sum(), 3)
        or not np.array_equal(r.coord_offset_for_rot, host_offsets(atoms))
        or not np.array_equal(r.rot_offset_for_block, offsets)
        or not np.array_equal(r.first_rot_block_type, types[offsets])
        or not np.array_equal(r.block_ind_for_rot, rows % shape[1])
        or not np.array_equal(r.pose_for_rot, rows // shape[1])
    ):
        raise ValueError("invalid float32 rotamer coordinates or indices")
    return r


def _score_groups(r, preset, spatial, fixed, ref, offload):
    # Follow the public channel order. Terms sharing a candidate list also
    # share the weighted accumulator and only emit their indices once.
    groups = {}
    for key, names in channels.TERM_CHANNELS.items():
        if key == "elec" or not any(name in preset for name in names):
            continue
        bit = plan.PLAN_BITS[key]
        weights = [preset[k] for k in names]
        if key == "ref":
            groups[key] = (_diagonal(r.pose_for_rot), [(bit, None, None, ref)])
            continue
        if bit in spatial:
            params, reach = spatial[bit]
            ids = None
            if bit == plan.PLAN_LJLK_ELEC:
                weights = [1.0]
        elif bit in fixed:
            params, ids = fixed[bit]
            reach = 0.0
        else:
            continue
        attrs = np.asarray([reach], np.float64)
        if bit == plan.PLAN_NA_TORSION:
            attrs, params = np.asarray(params[0], np.float64), params[1:]
        else:
            params = tuple(check_int32(p) if p.dtype == np.int64 else p for p in params)
        if bit == plan.PLAN_LJLK_ELEC and offload is True:
            # The host ABI passes scalar options separately from array operands.
            params += (True,)
        group = ("reach", reach) if ids is None else id(ids)
        _, terms = groups.setdefault(group, (ids, []))
        terms.append((bit, attrs, np.array(weights, np.float64), params))
    return tuple(groups.values())


_DIAGONAL_TERMS = (0, plan.PLAN_DUNBRACK, plan.PLAN_NA_TORSION)
_OWNER_TERMS = (
    plan.PLAN_CARTBONDED,
    plan.PLAN_GENBONDED,
    plan.PLAN_DISULFIDE,
    plan.PLAN_METAL,
)


def _score_page(invoke, coords, ids, terms, part, waters):
    values = np.empty(0, np.float32)
    for bit, reach, weights, params in terms:
        if bit == 0:
            return params  # preweighted reference energies
        if not params:
            values = np.zeros(ids.shape[1], np.float32)
            continue
        if bit in _OWNER_TERMS:
            # Owner and connection records follow the fixed candidate columns.
            params = (*params[:-1], params[-1][..., part])
        tail = () if bit in _DIAGONAL_TERMS else (ids,)
        if bit == plan.PLAN_LK_BALL:
            tail += waters
        values = invoke(
            HostCall.ROTAMER_SCORE, bit, reach, weights, values, coords, *params, *tail
        )
    return values


def _group_waters(invoke, coords, terms):
    for bit, reach, _, params in terms:
        if bit == plan.PLAN_LK_BALL:
            return (invoke(HostCall.ROTAMER_WATERS, reach, coords, *params),)
    return ()


def prepare_rotamer_score(
    pose, rotamers, database, host, *, fa_rep_weight=None, offload=None
):
    """Prepare a fixed repacking layout and rescore live Cartesian coordinates.

    The weighted sparse table uses global rotamer IDs, including in batches.
    Rows with the same (pose, left, right) key add across distinct candidate lists.
    A supplied fa_rep_weight replaces just the preset fa_ljrep coefficient.
    """
    validate_offload(offload)
    pbt = pose.packed_block_types
    if not matches_pose_chemistry(pbt, database):
        raise ValueError("rotamer scoring requires the pose's chemical database")
    preset = dict(beta2016_weights())
    if fa_rep_weight is not None:
        if (
            not np.isfinite(fa_rep_weight)
            or abs(fa_rep_weight) > np.finfo(np.float32).max
        ):
            raise ValueError("fa_rep_weight must fit a finite float32")
        preset["fa_ljrep"] = float(fa_rep_weight)
    r = _snapshot(pose, rotamers)
    invoke = bind_host(partial(getattr, host.lib))
    spatial = _spatial_inputs(pose, r, database, host, invoke, preset)
    fixed = _fixed_inputs(pose, r, database, host, invoke)
    ref = (
        _host._reference_values(pbt, database)[r.block_type_ind_for_rot] * preset["ref"]
    )
    counts = r.n_rots_for_block
    count = block_pair_count(*counts.shape)
    groups = _score_groups(r, preset, spatial, fixed, ref, offload)
    pairs = rotamer_pair_bound(counts.sum(1))
    entries = sum(pairs if ids is None else ids.shape[1] for ids, _ in groups)
    # Joining the groups temporarily holds the original pages and their copy.
    stream = not complete_table_fits_window(count, entries, 2 * 16 * entries, 4)

    def pages(coords, *, bounded=True):
        if (
            coords.shape != r.coords.shape
            or coords.dtype != np.float32
            or not np.isfinite(coords).all()
        ):
            raise ValueError(
                f"expected finite float32 coordinates with shape {r.coords.shape}"
            )
        layout = (r.n_rots_for_block, r.rot_offset_for_block)
        limit = _HOST_SCORE_WINDOW if bounded else entries
        spheres, sites = invoke(
            HostCall.ROTAMER_CANDIDATES,
            0,
            coords,
            r.coord_offset_for_rot,
            r.block_type_ind_for_rot,
            pbt.n_atoms,
            *layout,
        )

        def candidates(ids, reach):
            if ids is not None:
                yield ids
                return
            windows = (
                _spatial_windows(layout, limit) if bounded else ((0, count, layout),)
            )
            for start, n, blocks in windows:
                (ids,) = invoke(
                    HostCall.ROTAMER_CANDIDATES,
                    1,
                    n,
                    start,
                    reach,
                    sites,
                    r.first_rot_block_type,
                    *blocks,
                    spheres,
                    r.group_for_block,
                )
                if ids.shape[1]:
                    yield ids
                del ids

        def replay(*, topology_only):
            score = partial(_score_page, invoke, coords)
            for fixed_ids, terms in groups:
                waters = ()
                if bounded and not topology_only:
                    waters = _group_waters(invoke, coords, terms)
                first, reach, _, _ = terms[0]
                diagonal = first in _DIAGONAL_TERMS
                for ids in candidates(fixed_ids, reach):
                    values = (
                        score(ids, terms, slice(None), waters)
                        if diagonal and not topology_only
                        else None
                    )
                    for start, n in packing_windows(ids.shape[1], limit):
                        part = slice(start, start + n)
                        page = np.ascontiguousarray(ids[:, part])
                        if topology_only:
                            yield page, None
                        elif diagonal:
                            yield page, values[part]
                        else:
                            yield page, score(page, terms, part, waters)
                        del page
                    del values, ids

        return replay

    return _PreparedScore(pages, stream)
