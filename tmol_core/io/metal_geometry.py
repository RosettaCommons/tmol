"""Fit observed metal donor directions to coordination polyhedra, free to rotate.
Structure input drops waters, so the donor count cannot pick a geometry; directions do.
"""

from functools import lru_cache
from itertools import permutations
from typing import Optional, Sequence, Tuple

import attr
import numpy


@attr.s(auto_attribs=True, frozen=True, slots=True)
class GeometryFit:
    """How well one candidate geometry explains a set of donor directions."""

    geometry: str
    rms_angle: float
    vertex_for_donor: Tuple[int, ...]
    n_sites: int
    rotation: Optional[numpy.ndarray] = attr.ib(default=None, eq=False)

    @property
    def n_open_sites(self) -> int:
        return self.n_sites - len(self.vertex_for_donor)


def _unit(v: numpy.ndarray) -> numpy.ndarray:
    norm = numpy.linalg.norm(v, axis=-1, keepdims=True)
    return v / numpy.where(norm == 0, 1.0, norm)


def _best_rotation(donors: numpy.ndarray, targets: numpy.ndarray) -> numpy.ndarray:
    return _best_rotations(donors, targets[numpy.newaxis])[0]


_FIT_TIE_DEG = 1e-4
_GEOMETRY_TIE_DEG = 5.0


def _best_rotations(donors: numpy.ndarray, targets: numpy.ndarray) -> numpy.ndarray:
    covariance = numpy.einsum("ki,nkj->nij", donors, targets)
    u, _, vt = numpy.linalg.svd(covariance)
    correction = numpy.zeros_like(u)
    correction[:, 0, 0] = correction[:, 1, 1] = 1.0
    correction[:, 2, 2] = numpy.sign(numpy.linalg.det(u @ vt))
    return u @ correction @ vt


@lru_cache(maxsize=None)
def _assignments(vertex_key: tuple, n_donors: int) -> numpy.ndarray:
    verts = numpy.array(vertex_key, dtype=numpy.float64).reshape(-1, 3)
    n_sites = len(verts)
    group = [
        cand
        for cand in permutations(range(n_sites))
        if numpy.allclose(
            verts @ _best_rotation(verts, verts[list(cand)]),
            verts[list(cand)],
            atol=1e-6,
        )
    ]
    seen, keep = set(), []
    for candidate in permutations(range(n_sites), n_donors):
        if candidate in seen:
            continue
        keep.append(candidate)
        for symmetry in group:
            seen.add(tuple(int(symmetry[v]) for v in candidate))
    return numpy.array(keep, dtype=int)


def _fit_geometry(
    donor_directions: numpy.ndarray,
    vertices: numpy.ndarray,
) -> Optional[GeometryFit]:
    donors = _unit(numpy.asarray(donor_directions, dtype=numpy.float64))
    verts = _unit(numpy.asarray(vertices, dtype=numpy.float64))
    n_donors, n_sites = len(donors), len(verts)
    if n_donors == 0 or n_donors > n_sites:
        return None

    candidates = _assignments(tuple(verts.ravel()), n_donors)
    targets = verts[candidates]
    rotations = _best_rotations(donors, targets)
    rotated = numpy.einsum("ki,nij->nkj", donors, rotations)
    cosines = numpy.clip(numpy.sum(rotated * targets, axis=2), -1.0, 1.0)
    rms = numpy.sqrt(numpy.mean(numpy.degrees(numpy.arccos(cosines)) ** 2, axis=1))
    best = int(numpy.flatnonzero(rms <= rms.min() + _FIT_TIE_DEG)[0])
    return GeometryFit(
        geometry="",
        rms_angle=float(rms[best]),
        vertex_for_donor=tuple(int(v) for v in candidates[best]),
        n_sites=n_sites,
        rotation=rotations[best].copy(),
    )


def _choose_geometry(
    donor_directions: numpy.ndarray,
    allowed: Sequence[str],
    vertices_for: dict,
) -> Tuple[Optional[GeometryFit], str]:
    fits = []
    for name in allowed:
        verts = vertices_for[name]
        if not verts:
            return None, "untemplated"
        fit = _fit_geometry(donor_directions, numpy.asarray(verts))
        if fit is not None:
            fits.append(attr.evolve(fit, geometry=name))
    if not fits:
        if len(donor_directions) == 0:
            return None, "no donors in range"
        return None, "no candidate geometry can hold this many donors"

    best_rms = min(f.rms_angle for f in fits)
    tied = [f for f in fits if f.rms_angle <= best_rms + _GEOMETRY_TIE_DEG]
    return tied[0], "directions" if len(tied) == 1 else "preference order"
