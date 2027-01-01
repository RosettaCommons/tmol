"""Polymer gap and orientation policies using the database's connection atoms."""

import numpy


def _polymer_ports(co, restypes):
    ports = co.polymer_conn_inds
    tables = (ports.up_atom_for_co_restype, ports.down_atom_for_co_restype)
    valid = restypes >= 0
    if valid.all():
        return tuple(numpy.asarray(v)[restypes] for v in tables)
    result = []
    for values in tables:
        out = numpy.full(restypes.shape, -1, dtype=numpy.int64)
        out[valid] = numpy.asarray(values)[restypes[valid]]
        result.append(out)
    return tuple(result)


def filter_disconnected_bonds(co, types, bonds, mask, *, as_index=numpy.asarray):
    """Drop a bond only when one of its polymer connection atoms is masked."""
    if bonds is None or not len(bonds):
        return bonds
    ports = co.polymer_conn_inds
    down = as_index(ports.down_atom_for_co_restype)
    up = as_index(ports.up_atom_for_co_restype)
    pose, left, a, right, b = bonds.T

    def disconnected(residue, atom):
        kind = types[pose, residue]
        return (mask[pose, residue, 0] & (atom == down[kind])) | (
            mask[pose, residue, 1] & (atom == up[kind])
        )

    return bonds[~(disconnected(left, a) | disconnected(right, b))]


def break_polymer_gaps(
    not_connected, bonds, inferred, coords, restypes, chain_id, co, threshold
):
    """Break inferred polymer links across gaps; reject contradictory supplied bonds."""
    if threshold <= 0 or len(restypes) < 2:
        return bonds
    up, down = _polymer_ports(co, restypes)
    polymer = (up >= 0) | (down >= 0)
    if not polymer.any():
        return bonds
    pair = numpy.arange(len(restypes) - 1)

    def linked(a, b):
        dist = numpy.linalg.norm(
            coords[:, pair, a[:-1]] - coords[:, pair + 1, b[1:]], axis=-1
        )
        return (a[:-1] >= 0) & (b[1:] >= 0) & ~(dist > threshold).all(axis=0)

    gap = (chain_id[:-1] == chain_id[1:]) & polymer[:-1] & polymer[1:]
    gap &= ~linked(up, down) & ~linked(down, up)
    first, a, second, b = bonds.T
    adjacent = (
        (second == first + 1)
        & (chain_id[first] == chain_id[second])
        & (
            ((a == up[first]) & (b == down[second]))
            | ((a == down[first]) & (b == up[second]))
        )
    )
    dist = numpy.linalg.norm(coords[:, first, a] - coords[:, second, b], axis=-1)
    across = adjacent & (dist > threshold).all(axis=0)
    # Graph-specified orientation takes precedence over incidental opposite-port contacts.
    gap[first[adjacent]] = True
    gap[first[adjacent & ~across]] = False
    if numpy.any(across & ~inferred):
        row = numpy.flatnonzero(across & ~inferred)[0]
        raise ValueError(
            "Declared polymer bond crosses a geometry gap between residue indices "
            f"{first[row]} and {second[row]} (cutoff {threshold:g} Angstrom). "
            "Correct the supplied connectivity/coordinates, or set "
            "missing_density_distance_threshold=0 to retain the declared topology."
        )
    not_connected[:-1, 1] |= gap
    not_connected[1:, 0] |= gap
    return bonds[~across]


def orient_polymer_gap_flags(not_connected, chain_id, restypes, bonds, co):
    """Translate input-neighbor gap flags to chemical down/up on reversed chains."""
    if not len(bonds) or not numpy.any(not_connected):
        return
    restypes = numpy.asarray(restypes)
    first, a, second, b = bonds.T
    up, down = _polymer_ports(co, restypes)
    adj = (second == first + 1) & (chain_id[first] == chain_id[second])
    forward = adj & (a == up[first]) & (b == down[second])
    reverse = adj & (a == down[first]) & (b == up[second])
    for chain in numpy.unique(chain_id[first[reverse]]):
        if not numpy.any(forward & (chain_id[first] == chain)):
            members = (chain_id == chain) & (restypes >= 0)
            not_connected[members] = not_connected[members, ::-1]
