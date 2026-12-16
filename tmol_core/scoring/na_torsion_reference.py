"""Differentiable array reference for the native nucleic-acid torsion kernel.

Use the same topology and table order as the native kernel. Atom indices
and previous-residue indices are flat, even for padded batches of poses.
"""

from math import pi

import numpy as np

from tmol_core.runtime import Array, backend_for_array
from tmol_core.scoring.na_torsion import (
    BACKBONE_TORSIONS,
    CHI,
    N_BASE_PER_POLYMER,
    N_PUCKER,
    SUGAR_TORSIONS,
    SYN_MEAN,
    SYN_RANGE,
    TORSION_IND,
)

_RAD = pi / 180.0
ALPHA, BETA, GAMMA, _, EPSILON, ZETA = map(TORSION_IND.__getitem__, BACKBONE_TORSIONS)
_SUGAR_SLOTS = tuple(TORSION_IND[name] for name in SUGAR_TORSIONS)
# Slots alternate endo/exo starting at C1'-endo. Each rotation leaves
# its fifth atom at the apex, so rotation 1 corresponds to C1'.
_PUCKER_ORDER = tuple((slot % 2, (slot + 1) % 5) for slot in range(N_PUCKER))


def _wrap_degrees(delta):
    return (delta + 180.0) % 360.0 - 180.0


def _dot(a, b):
    if isinstance(a, np.ndarray):
        # Contract the final axis without a temporary array for every ring.
        return np.einsum("...i,...i->...", a, b)
    return (a * b).sum(-1)


def _unit(v, ops):
    # Clamp before sqrt so a masked zero vector has finite higher derivatives.
    sq = _dot(v, v)
    return v / ops.sqrt(sq.clip(1e-18))[..., None]


def _dihedral(xyz, ops):
    a, b, c, d = (xyz[..., i, :] for i in range(4))
    axis = _unit(c - b, ops)
    v = a - b
    w = d - c
    v = v - _dot(v, axis)[..., None] * axis
    w = w - _dot(w, axis)[..., None] * axis
    x = _dot(v, w)
    y = _dot(ops.cross(axis, v), w)
    # A collinear or absent torsion has zero angle and zero subgradient.
    singular = (x == 0) & (y == 0)
    return ops.atan2(ops.where(singular, 0, y), ops.where(singular, 1, x)) / _RAD


def pucker_weights(ring: Array, temperature: Array | float) -> Array:
    """Weights of the ten sugar puckers for cyclic (..., 5, 3) ring coordinates.

    Each rotation measures how planar the first four atoms are and which
    side of that plane the fifth occupies. The heteroatom comes last.
    """
    if isinstance(ring, np.ndarray):
        # Host-side conformer selection avoids compiling a graph per ring count.
        from scipy.special import expit as sigmoid, softmax

        ops = np
    else:
        ops = backend_for_array(ring)
        sigmoid, softmax = ops.sigmoid, ops.softmax

    cyclic = ops.concatenate((ring, ring[..., :-1, :]), axis=-2)
    a, b, c, d, e = (cyclic[..., i : i + 5, :] for i in range(5))
    # Normalize the plane normal, edge and apex direction in one batch.
    vectors = ops.stack((ops.cross(b - a, c - b), d - c, e - 0.5 * (d + a)))
    unit = _unit(vectors, ops)
    plane, side = _dot(unit[0], unit[1:])
    # Choose the zero subgradient of abs at an exactly planar ring.
    deviation = ops.where(plane == 0, 0, abs(plane))
    deviation = deviation - ops.amin(deviation, -1)[..., None]
    rotation = softmax(-deviation / temperature, -1)
    endo = sigmoid(-2.0 * side / temperature)
    weights = (rotation * endo, rotation * (1.0 - endo))
    # Static slices avoid copying a permutation index to the device per call.
    return ops.stack([weights[face][..., rot] for face, rot in _PUCKER_ORDER], axis=-1)


def na_torsion_subterms(
    coords,
    base,
    is_na,
    torsion_indices,
    torsion_ok,
    ring_indices,
    ring_ok,
    prev,
    backbone_means,
    backbone_sdev,
    sugar_means,
    chi_means,
    sdev_sugar,
    sdev_chi,
    well_pucker,
    well_alpha_gamma,
    well_bibii_pucker,
    well_alphanext_bibii,
    well_chi_syn,
    is_north,
    pucker_temperature,
    bin_blend_sdev,
):
    """Return backbone, chi, sugar and well energies with the shape of base."""
    ops = backend_for_array(coords)
    where = ops.where
    safe_base = ops.clip_min(base, 0)
    poly = safe_base // N_BASE_PER_POLYMER
    xyz = where(torsion_ok[..., None, None], coords[torsion_indices], 0)
    tors = _dihedral(xyz, ops) % 360.0
    ring = where(ring_ok[..., None], coords[ring_indices], 0)
    pucker = pucker_weights(ring, pucker_temperature)
    pucker = where((is_na & ops.any(ring_ok, -1))[..., None], pucker, 0)

    def per_polymer(table):
        return ops.cast(table, coords.dtype)[poly]

    def binary(weight):
        return ops.stack((weight, 1.0 - weight), axis=-1)

    means = per_polymer(backbone_means)
    sdev = per_polymer(backbone_sdev)

    def deviations(tor, n_bins):
        return _wrap_degrees(tors[..., tor, None] - means[..., tor, :n_bins])

    def harmonic(tor, dev, weights, valid):
        # Mix the squared deviations to retain a minimum in each bin.
        value = (weights * dev * dev).sum(-1) / sdev[..., tor] ** 2
        return where(valid, value, 0)

    def triple_bin(tor):
        dev = deviations(tor, 3)
        weights = ops.softmax(-dev * dev / (2.0 * bin_blend_sdev**2), -1)
        return weights, harmonic(tor, dev, weights, torsion_ok[..., tor])

    alpha, e_alpha = triple_bin(ALPHA)
    gamma, e_gamma = triple_bin(GAMMA)
    both = torsion_ok[..., EPSILON] & torsion_ok[..., ZETA]
    delta = _wrap_degrees(tors[..., EPSILON] - tors[..., ZETA])
    bi = ops.sigmoid(-40.0 * ops.sin(delta * _RAD))
    bi_bii = binary(bi)
    bb = e_alpha + e_gamma
    for tor in (EPSILON, ZETA):
        bb = bb + harmonic(tor, deviations(tor, 2), bi_bii, both)

    # Beta uses the preceding nucleotide's BI/BII state, defaulting to BI.
    index = ops.clip_min(prev, 0)
    prev_ok = (prev >= 0) & both.reshape(-1)[index]
    beta = binary(where(prev_ok, bi.reshape(-1)[index], 1))
    bb = bb + harmonic(BETA, deviations(BETA, 2), beta, torsion_ok[..., BETA])

    chi = tors[..., CHI]
    low, high = SYN_RANGE
    # Wrap opposite the center so the two sigmoid tails meet at equal weight.
    offset = _wrap_degrees(chi - (low + high) / 2)
    half_width = (high - low) / 2
    syn = ops.sigmoid((half_width + offset) / 5.0) * ops.sigmoid(
        (half_width - offset) / 5.0
    )
    dev = _wrap_degrees(chi[..., None] - ops.cast(chi_means, coords.dtype)[safe_base])
    syn_dev = _wrap_degrees(chi - SYN_MEAN)[..., None]
    chi_sq = (1.0 - syn[..., None]) * dev**2 + syn[..., None] * syn_dev**2
    e_chi = (pucker * chi_sq).sum(-1) / per_polymer(sdev_chi) ** 2
    e_chi = where(torsion_ok[..., CHI], e_chi, 0)

    sugar = 0
    means_sugar = per_polymer(sugar_means)
    for slot, tor in enumerate(_SUGAR_SLOTS):
        dev = _wrap_degrees(tors[..., tor, None] - means_sugar[..., slot])
        sugar = sugar + where(torsion_ok[..., tor], (pucker * dev**2).sum(-1), 0)
    sugar = sugar / per_polymer(sdev_sugar) ** 2

    def well(left, table, right, valid):
        mixture = (left[..., None] * per_polymer(table)).sum(-2)
        return where(valid, (mixture * right).sum(-1), 0)

    north = (pucker * ops.cast(is_north, coords.dtype)).sum(-1)
    alpha_ok = torsion_ok[..., ALPHA]
    wells = (pucker * per_polymer(well_pucker)).sum(-1)
    wells = wells + well(
        alpha, well_alpha_gamma, gamma, alpha_ok & torsion_ok[..., GAMMA]
    )
    wells = wells + well(bi_bii, well_bibii_pucker, binary(north), both)
    wells = wells + well(alpha, well_alphanext_bibii, beta, alpha_ok & prev_ok)
    table = ops.cast(well_chi_syn, coords.dtype)
    anti_well, syn_well = table[0].T[safe_base], table[1].T[safe_base]
    chi_well = (1.0 - syn[..., None]) * anti_well + syn[..., None] * syn_well
    wells = wells + where(torsion_ok[..., CHI], (pucker * chi_well).sum(-1), 0)
    return bb, e_chi, sugar, wells


def na_torsion_scores(coords, base, is_na, *parameters):
    """Return both score channels per block or rotamer in native input order."""
    ops = backend_for_array(coords)
    *inputs, weight_bb, weight_chi, weight_sugar, temperature, sdev = parameters
    bb, chi, sugar, well = na_torsion_subterms(
        coords, base, is_na, *inputs, temperature, sdev
    )
    poly = ops.clip_min(base, 0) // N_BASE_PER_POLYMER
    harmonic = (
        weight_bb[poly] * bb + weight_chi[poly] * chi + weight_sugar[poly] * sugar
    )
    return ops.where(is_na[None], ops.stack((harmonic, well)), 0)
