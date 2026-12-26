from typing import Sequence, TYPE_CHECKING

import numpy

if TYPE_CHECKING:
    from tmol_core.chemical.restypes import RefinedResidueType

_EPS32 = numpy.finfo(numpy.float32).eps


def _eye4() -> numpy.ndarray:
    """Return a single-precision homogeneous identity transform."""

    return numpy.eye(4, dtype=numpy.float32)


def _normalize(v: numpy.ndarray) -> numpy.ndarray:
    """Return ``v`` scaled to unit length."""
    return v / numpy.linalg.norm(v)


def _frame_from_coords(
    p1: numpy.ndarray,
    p2: numpy.ndarray,
    p3: numpy.ndarray,
) -> numpy.ndarray:
    """Construct a homogeneous frame from three Cartesian points."""
    ht = _eye4()
    z = _normalize(p3 - p2)
    v21 = _normalize(p1 - p2)
    y = v21 - numpy.dot(z, v21) * z
    if numpy.dot(y, y) <= numpy.finfo(y.dtype).eps:
        # Near a straight bond the projection loses precision. At exact
        # collinearity the plane is free, so pick the least aligned axis.
        normal = numpy.cross(p1 - p2, p3 - p2)
        if not normal.any():
            normal = numpy.eye(3, dtype=z.dtype)[numpy.argmin(numpy.abs(z))]
        y = numpy.cross(z, normal)
    y = _normalize(y)
    x = _normalize(numpy.cross(y, z))

    ht[0:3, 0] = x
    ht[0:3, 1] = y
    ht[0:3, 2] = z
    ht[0:3, 3] = p3
    return ht


def _rot_x(rot: float) -> numpy.ndarray:
    """Return a homogeneous rotation about the x-axis."""
    ht = _eye4()
    crot = numpy.cos(rot)
    srot = numpy.sin(rot)
    ht[1, 1] = crot
    ht[2, 1] = srot
    ht[1, 2] = -srot
    ht[2, 2] = crot
    return ht


def _rot_z(rot: float) -> numpy.ndarray:
    """Return a homogeneous rotation about the z-axis."""
    ht = _eye4()
    crot = numpy.cos(rot)
    srot = numpy.sin(rot)
    ht[0, 0] = crot
    ht[1, 0] = srot
    ht[0, 1] = -srot
    ht[1, 1] = crot
    return ht


def _trans_z(trans: float) -> numpy.ndarray:
    """Return a homogeneous translation along the z-axis."""
    ht = _eye4()
    ht[2, 3] = trans
    return ht


def _dot3(a: numpy.ndarray, b: numpy.ndarray) -> numpy.ndarray:
    """Batched 3-vector dot product using NumPy's matmul kernel to match np.dot."""
    return (a[:, None, :] @ b[:, :, None])[:, :, 0]


def _cross3(a: numpy.ndarray, b: numpy.ndarray) -> numpy.ndarray:
    """Batched 3-vector cross product without numpy.cross wrapper overhead."""
    out = numpy.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def _step_level_4x4(
    coords: numpy.ndarray,
    idx: numpy.ndarray,
    a0: numpy.ndarray,
    a1: numpy.ndarray,
    a2: numpy.ndarray,
    phis: numpy.ndarray,
    thetas: numpy.ndarray,
    ds: numpy.ndarray,
) -> None:
    p1 = coords[a2]
    p2 = coords[a1]
    p3 = coords[a0]
    d32 = p3 - p2
    d12 = p1 - p2
    z = d32 / numpy.sqrt(_dot3(d32, d32))
    v21 = d12 / numpy.sqrt(_dot3(d12, d12))
    y = v21 - _dot3(z, v21) * z
    y2 = _dot3(y, y)[:, 0]
    bad = ~(y2 > _EPS32)
    if numpy.any(bad):
        for bp in numpy.flatnonzero(bad):
            i = int(idx[bp])
            ht_i = _frame_from_coords(p1[bp], p2[bp], p3[bp])
            ht_i = ht_i @ _rot_z(phis[bp]) @ _rot_x(-thetas[bp]) @ _trans_z(ds[bp])
            coords[i] = ht_i[:3, 3]
        good = ~bad
        if not numpy.any(good):
            return
        idx = idx[good]
        p3 = p3[good]
        z = z[good]
        y = y[good]
        y2 = y2[good]
        phis = phis[good]
        thetas = thetas[good]
        ds = ds[good]

    k = len(idx)
    y = y / numpy.sqrt(y2)[:, None]
    x = _cross3(y, z)
    x = x / numpy.sqrt(_dot3(x, x))

    ht = numpy.zeros((k, 4, 4), dtype=numpy.float32)
    ht[:, :3, 0] = x
    ht[:, :3, 1] = y
    ht[:, :3, 2] = z
    ht[:, :3, 3] = p3
    ht[:, 3, 3] = 1.0

    rot_z = numpy.zeros((k, 4, 4), dtype=numpy.float32)
    cz = numpy.cos(phis)
    sz = numpy.sin(phis)
    rot_z[:, 0, 0] = cz
    rot_z[:, 1, 0] = sz
    rot_z[:, 0, 1] = -sz
    rot_z[:, 1, 1] = cz
    rot_z[:, 2, 2] = 1.0
    rot_z[:, 3, 3] = 1.0

    rot_x = numpy.zeros((k, 4, 4), dtype=numpy.float32)
    cx = numpy.cos(-thetas)
    sx = numpy.sin(-thetas)
    rot_x[:, 0, 0] = 1.0
    rot_x[:, 1, 1] = cx
    rot_x[:, 2, 1] = sx
    rot_x[:, 1, 2] = -sx
    rot_x[:, 2, 2] = cx
    rot_x[:, 3, 3] = 1.0

    trans_z = numpy.zeros((k, 4, 4), dtype=numpy.float32)
    trans_z[:, 0, 0] = 1.0
    trans_z[:, 1, 1] = 1.0
    trans_z[:, 2, 2] = 1.0
    trans_z[:, 3, 3] = 1.0
    trans_z[:, 2, 3] = ds

    res = ht @ rot_z @ rot_x @ trans_z
    coords[idx] = res[:, :3, 3]


def _build_coords_sequential(
    icoors_ancestors: numpy.ndarray,
    icoors_geom: numpy.ndarray,
) -> numpy.ndarray:
    n_atoms = icoors_ancestors.shape[0]
    coords = numpy.zeros((n_atoms, 3), dtype=numpy.float32)
    if n_atoms < 2:
        return coords
    coords[1, 0] = icoors_geom[1, 2]
    if n_atoms < 3:
        return coords
    if icoors_ancestors[2, 0] == 1:
        ht_base = _eye4()
        ht_base[:3, 3] = coords[1, :]
        rot_2 = _rot_z(icoors_geom[2, 1])
    else:
        ht_base = _eye4()
        ht_base[:3, 3] = coords[0, :]
        rot_2 = _rot_z(numpy.pi - icoors_geom[2, 1])
    trans_2 = _eye4()
    trans_2[0, 3] = icoors_geom[2, 2]
    coords[2, :] = (ht_base @ rot_2 @ trans_2)[:3, 3]
    for i in range(3, n_atoms):
        ht_i = _frame_from_coords(
            coords[icoors_ancestors[i, 2], :],
            coords[icoors_ancestors[i, 1], :],
            coords[icoors_ancestors[i, 0], :],
        )
        ht_i = (
            ht_i
            @ _rot_z(icoors_geom[i, 0])
            @ _rot_x(-icoors_geom[i, 1])
            @ _trans_z(icoors_geom[i, 2])
        )
        coords[i, :3] = ht_i[:3, 3]
    return coords


def _build_coords_from_icoors_batch(
    items: Sequence[tuple[numpy.ndarray, numpy.ndarray]],
) -> list[numpy.ndarray]:
    """Build exact float32 Cartesian coordinates for a batch of icoor trees."""
    if not items:
        return []
    offsets: list[int] = []
    total = 0
    for anc, _ in items:
        offsets.append(total)
        total += anc.shape[0]
    coords = numpy.zeros((total, 3), dtype=numpy.float32)
    geom_dtype = numpy.result_type(*(geom.dtype for _, geom in items))
    levels: list[
        tuple[list[int], list[int], list[int], list[int], list, list, list]
    ] = []
    fallback_indices: list[int] = []

    for item_idx, ((anc, geom), off) in enumerate(zip(items, offsets)):
        n = anc.shape[0]
        if n < 2:
            continue
        coords[off + 1, 0] = geom[1, 2]
        if n < 3:
            continue
        # coord 2 in the x-y plane. Atom 2 is bonded to either atom 1 or atom 0
        # (its only two possible predecessors); its parent is whichever it is
        # bonded to and the geometry (d, theta) is measured against that parent.
        #
        # parent == atom 1 (chain 0->1->2, the canonical case): walk d from atom 1,
        #   angle taken against the atom1->atom0 direction.
        # parent == atom 0 (atom 2 is a sibling of atom 1 off the root): walk d from
        #   the origin, angle taken against the atom0->atom1 direction (rotate by
        #   pi - theta so atom 2 still lands in the +y half plane).
        theta2 = geom[2, 1]
        d2 = numpy.float32(geom[2, 2])
        if anc[2, 0] == 1:
            c2 = numpy.float32(numpy.cos(theta2))
            s2 = numpy.float32(numpy.sin(theta2))
            coords[off + 2, 0] = coords[off + 1, 0] + c2 * d2
            coords[off + 2, 1] = s2 * d2
        else:
            angle = numpy.pi - theta2
            c2 = numpy.float32(numpy.cos(angle))
            s2 = numpy.float32(numpy.sin(angle))
            coords[off + 2, 0] = c2 * d2
            coords[off + 2, 1] = s2 * d2
        if n == 3:
            continue
        anc_list = anc.tolist()
        depth = [0] * n
        non_topo = False
        for i in range(3, n):
            a0, a1, a2 = anc_list[i]
            if a0 >= i or a1 >= i or a2 >= i or a0 < 0 or a1 < 0 or a2 < 0:
                non_topo = True
                break
            d = depth[a0]
            if depth[a1] > d:
                d = depth[a1]
            if depth[a2] > d:
                d = depth[a2]
            depth[i] = d + 1
        if non_topo:
            fallback_indices.append(item_idx)
            continue
        geom_list = geom.tolist()
        for i in range(3, n):
            a0, a1, a2 = anc_list[i]
            d = depth[i]
            while len(levels) < d:
                levels.append(([], [], [], [], [], [], []))
            lv = levels[d - 1]
            lv[0].append(off + i)
            lv[1].append(off + a0)
            lv[2].append(off + a1)
            lv[3].append(off + a2)
            g = geom_list[i]
            lv[4].append(g[0])
            lv[5].append(g[1])
            lv[6].append(g[2])

    for lv in levels:
        _step_level_4x4(
            coords,
            numpy.asarray(lv[0], dtype=numpy.intp),
            numpy.asarray(lv[1], dtype=numpy.intp),
            numpy.asarray(lv[2], dtype=numpy.intp),
            numpy.asarray(lv[3], dtype=numpy.intp),
            numpy.asarray(lv[4], dtype=geom_dtype),
            numpy.asarray(lv[5], dtype=geom_dtype),
            numpy.asarray(lv[6], dtype=geom_dtype),
        )

    results = [
        coords[off : off + anc.shape[0]].copy() for (anc, _), off in zip(items, offsets)
    ]
    for item_idx in fallback_indices:
        anc, geom = items[item_idx]
        results[item_idx] = _build_coords_sequential(anc, geom)
    return results


def _build_coords_from_icoors(
    icoors_ancestors: numpy.ndarray,
    icoors_geom: numpy.ndarray,
) -> numpy.ndarray:
    """Build Cartesian coordinates from ancestor indices and internal geometry."""
    # start with atom 1 at the origin
    # place atom 2 along the x axis
    # place atom 3 in the x-y plane
    # place all other atoms
    return _build_coords_from_icoors_batch(((icoors_ancestors, icoors_geom),))[0]


def _build_ideal_coords(
    restype: "RefinedResidueType",
) -> numpy.ndarray:
    """Build ideal Cartesian coordinates for a refined residue type."""
    # lets build a kinforest using not the prioritized bonds,
    # but the icoors; let's not even use the scan algorithm.
    # let's just build the coordinates directly from the
    # tree provided in the icoors.

    return _build_coords_from_icoors(restype.icoors_ancestors, restype.icoors_geom)


def full_ideal_coords(restype, *, dtype=numpy.float64) -> dict[str, numpy.ndarray]:
    """Reconstruct atom and connection coordinates in internal-coordinate order."""
    icoor_index = {icoor.name: i for i, icoor in enumerate(restype.icoors)}
    ancestors = numpy.empty((len(restype.icoors), 3), dtype=numpy.int32)
    geom = numpy.empty((len(restype.icoors), 3), dtype=numpy.float64)
    for i, icoor in enumerate(restype.icoors):
        ancestors[i] = (
            icoor_index[icoor.parent],
            icoor_index[icoor.grand_parent],
            icoor_index[icoor.great_grand_parent],
        )
        geom[i] = (icoor.phi, icoor.theta, icoor.d)
    coords = _build_coords_from_icoors(ancestors, geom).astype(dtype, copy=False)
    return {ic.name: coords[i] for i, ic in enumerate(restype.icoors)}
