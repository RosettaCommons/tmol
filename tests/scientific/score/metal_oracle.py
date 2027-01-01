"""Independent reference for the metal_coordination kernel."""

from itertools import combinations

import numpy

from tmol_core.chemical import _ideal_distances, _metal_table
from tmol_core.runtime import to_numpy


def global_index(pose_stack, pose, block, atom):
    return int(pose_stack.block_coord_offset[pose, block]) + atom


def _donor_keys(param_db, pbt):
    radii = _metal_table()["donor_radii"]
    return {
        at.name: at.name if at.name in radii else at.element
        for db in (param_db.chemical, pbt.chem_db)
        for at in db.atom_types
    }


def restraints(param_db, pose_stack):
    """Site rows (pose, metal block, metal, virtual or -1, donor block, donor) with
    (d0, depth, radial sd, lateral sd); fan rows (pose, block, atom, atom), (l0, sd).
    """
    params = param_db.scoring.metal_coordination
    table = _metal_table()
    ion_for = {ion["atom_type"]: ion for ion in table["ions"]}
    radii = table["donor_radii"]
    verts_for = {g["name"]: g["vertices"] for g in table["geometries"]}
    pbt = pose_stack.packed_block_types
    donor_keys = _donor_keys(param_db, pbt)
    bt_inds = to_numpy(pose_stack.block_type_ind)
    irc = to_numpy(pose_stack.inter_residue_connections)
    site_rows, site_params, fan_rows, fan_params = [], [], [], []
    fan_sd = params.global_parameters.fan_sd
    for pose, block in zip(*numpy.nonzero(bt_inds >= 0)):
        bt = pbt.active_block_types[bt_inds[pose, block]]
        for site in bt.metal_sites:
            metal = bt.atom_to_idx[site.metal_atom]
            mtype = bt.atoms[metal].atom_type
            dist = _ideal_distances(ion_for[mtype], radii)
            rsd, lsd = params.widths(mtype)
            virts = [bt.atom_to_idx[v] for v in site.site_virts]
            for k, name in enumerate(site.site_connections):
                partner, pconn = irc[pose, block, bt.connection_to_cidx[name]]
                if partner < 0:
                    continue
                other = pbt.active_block_types[bt_inds[pose, partner]]
                donor = other.atom_to_idx[other.connections[pconn].atom]
                key = donor_keys[other.atoms[donor].atom_type]
                v_idx = virts[k] if virts else -1
                site_rows.append((pose, block, metal, v_idx, partner, donor))
                site_params.append((dist[key], params.well_depth(mtype, key), rsd, lsd))
            if not virts:
                continue
            if site.internal_satisfiers:
                coords = bt.compute_ideal_coords()
                anchors = [
                    metal,
                    *(bt.atom_to_idx[a] for a in site.internal_satisfiers),
                ]
                pairs = [
                    (v, o) for n, v in enumerate(virts) for o in anchors + virts[:n]
                ]
                ideal = {
                    a: coords[bt.icoors_index[bt.atoms[a].name]]
                    for p in pairs
                    for a in p
                }
            else:
                d = {ic.name: ic.d for ic in bt.icoors}
                verts = numpy.asarray(verts_for[site.geometry], dtype=numpy.float64)
                verts /= numpy.linalg.norm(verts, axis=1, keepdims=True)
                ideal = {metal: numpy.zeros(3)}
                for vertex, name in zip(verts, site.site_virts):
                    ideal[bt.atom_to_idx[name]] = vertex * d[name]
                pairs = list(combinations(list(ideal), 2))
            for a, b in pairs:
                fan_rows.append((pose, block, a, b))
                sep = numpy.linalg.norm(
                    numpy.asarray(ideal[a]) - numpy.asarray(ideal[b])
                )
                fan_params.append((sep, fan_sd))
    return site_rows, site_params, fan_rows, fan_params


def _norm(v):
    return (v * v).sum(-1) ** 0.5


def site_energies(xp, metal, donor, virt, has_virt, params):
    """Radial, lateral and well-depth energy per site."""
    d0, depth, radial_sd, lateral_sd = (params[..., i] for i in range(4))
    delta = donor - metal
    radial = ((_norm(delta) - d0) / radial_sd) ** 2
    ray = xp.where(has_virt[..., None], virt - metal, delta)
    u = ray / _norm(ray)[..., None]
    proj = (delta * u).sum(-1)
    off = delta - xp.where(proj >= 0, proj, 0.0)[..., None] * u
    lateral = (off * off).sum(-1) / lateral_sd**2
    return radial + xp.where(has_virt, lateral, 0.0) + depth


def fan_energies(a, b, params):
    """Harmonic on each metal-virtual and virtual-virtual separation."""
    return ((_norm(a - b) - params[..., 0]) / params[..., 1]) ** 2


def bridges(param_db, pose_stack):
    """Rows (pose, block, metal, block, metal) with (d1, d2, floor, width) for bridged metals."""
    params = param_db.scoring.metal_coordination
    pbt = pose_stack.packed_block_types
    donor_keys = _donor_keys(param_db, pbt)
    bt_inds = to_numpy(pose_stack.block_type_ind)
    site_rows, site_params, _, _ = restraints(param_db, pose_stack)
    metals_on = {}
    for (pose, mblock, matom, _, dblock, datom), p in zip(site_rows, site_params):
        metals_on.setdefault((pose, dblock, datom), []).append((mblock, matom, p[0]))
    for pose, dblock, datom in list(metals_on):
        bt = pbt.active_block_types[bt_inds[pose, dblock]]
        name = bt.atoms[datom].name
        coords = bt.compute_ideal_coords()
        for site in bt.metal_sites:
            if name in site.internal_satisfiers:
                metal = bt.atom_to_idx[site.metal_atom]
                d = numpy.linalg.norm(
                    coords[bt.icoors_index[site.metal_atom]]
                    - coords[bt.icoors_index[name]]
                )
                metals_on[(pose, dblock, datom)].append((dblock, metal, float(d)))
    rows, row_params = [], []
    width = numpy.radians(params.global_parameters.bridge_width)
    for (pose, dblock, datom), metals in metals_on.items():
        bt = pbt.active_block_types[bt_inds[pose, dblock]]
        floor = params.bridge_floor(donor_keys[bt.atoms[datom].atom_type])
        if not floor:
            continue
        floor_rad = numpy.radians(floor)
        for (b1, m1, d1), (b2, m2, d2) in combinations(metals, 2):
            if b1 != b2:
                rows.append((pose, b1, m1, b2, m2))
                row_params.append((d1, d2, floor_rad, width))
    return rows, row_params


def bridge_energies(xp, a, b, params):
    """One-sided wall on the separation of two bridged metals."""
    d1, d2, floor, width = (params[..., i] for i in range(4))
    wall = xp.sqrt(d1 * d1 + d2 * d2 - 2 * d1 * d2 * xp.cos(floor))
    sd = d1 * d2 * xp.sin(floor) / wall * width
    short_by = wall - _norm(a - b)
    return (xp.where(short_by >= 0, short_by, 0.0) / sd) ** 2


def block_pair_energies(xp, param_db, pose_stack, coords):
    """Differentiate the reference equations using the selected array library."""
    sites, site_params, fans, fan_params = restraints(param_db, pose_stack)
    n_poses, n_blocks = pose_stack.block_type_ind.shape
    offsets = to_numpy(pose_stack.block_coord_offset)
    opts = {"device": pose_stack.coords.device}
    out = xp.zeros((n_poses, n_blocks, n_blocks), dtype=coords.dtype, **opts)

    def atom(pose, block, at):
        return coords[pose, offsets[pose, block] + at]

    def as_params(values):
        return xp.asarray(
            numpy.asarray(values, numpy.float32), dtype=coords.dtype, **opts
        )

    def add(out, pose, a, b, values):
        idx = tuple(
            xp.asarray(i, **opts)
            for i in (pose, numpy.minimum(a, b), numpy.maximum(a, b))
        )
        if hasattr(out, "at"):
            return out.at[idx].add(values)
        return out.index_put(idx, values, accumulate=True)

    if sites:
        p, mb, ma, va, db, da = numpy.asarray(sites).T
        vals = site_energies(
            xp,
            atom(p, mb, ma),
            atom(p, db, da),
            atom(p, mb, numpy.maximum(va, 0)),
            xp.asarray(va >= 0, **opts),
            as_params(site_params),
        )
        out = add(out, p, mb, db, vals)
    if fans:
        p, block, a, b = numpy.asarray(fans).T
        vals = fan_energies(atom(p, block, a), atom(p, block, b), as_params(fan_params))
        out = add(out, p, block, block, vals)
    rows, bridge_params = bridges(param_db, pose_stack)
    if rows:
        p, b1, m1, b2, m2 = numpy.asarray(rows).T
        vals = bridge_energies(
            xp, atom(p, b1, m1), atom(p, b2, m2), as_params(bridge_params)
        )
        out = add(out, p, b1, b2, vals)
    return out
