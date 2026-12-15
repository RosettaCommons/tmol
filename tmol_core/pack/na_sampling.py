"""Nucleic-acid conformer chemistry and padded sample tables, without a framework."""

import math
import numpy
from tmol_core.pack.chi import apply_chi_sample_budget, chi_depths
from tmol_core.scoring.na_torsion import PUCKER_SLOTS, _block_type_params

# k in chi = mean + k * sdev_chi, by extra-chi sample level, mirroring Rosetta's
# expansion of its fitted chi gaussians
CHI_STEPS = {
    0: (0.0,),
    1: (0.0, 1.0, -1.0),
    2: (0.0, 0.5, -0.5),
    3: (0.0, 1.0, 2.0, -1.0, -2.0),
    4: (0.0, 0.5, 1.0, -0.5, -1.0),
}

# a syn well deeper than this is too rare to be worth a rotamer
MAX_SYN_WELL = 5.0


def annotate_na_sampler_residue(
    rt, element_for_atom_type, expanded_limit, limit, prepare_kinforest
):
    """Prepare one chemical type using shared budgets and kinematic depths.

    ``prepare_kinforest`` attaches the common residue forest through the frontend
    adapter. Protein and ligand chis never enlarge the NA Cartesian product.
    """
    p = _block_type_params(rt, element_for_atom_type)
    chi1 = rt.torsion_to_uaids.get("chi1")
    # the third atom of a torsion is the one whose dof carries it
    p["chi1_atom"] = -1 if chi1 is None else chi1[2][0]
    # one residue at a time, so the budget is per residue: no grouping, but
    #    the same limits the rest of the packer applies
    # Protein/ligand chi must not enlarge this sampler's Cartesian product
    # or padded tensors. Other samplers own those residues.
    sampled = list(rt.chi_samples) if p["base"] >= 0 else []
    if sampled:
        prepare_kinforest(rt)
        depths = chi_depths(
            rt.residue_kinforest_data,
            [rt.torsion_to_uaids[cs.chi_dihedral][2][0] for cs in sampled],
        )
        sampled = list(
            apply_chi_sample_budget(
                sampled,
                depths,
                expanded_limit,
                limit,
            )
        )
    p["proton_chi"] = [
        (
            int(samp.chi_dihedral[3:]) - 1,
            rt.torsion_to_uaids[samp.chi_dihedral][2][0],
            expanded_samples(samp),
        )
        for samp in sampled
    ]
    return p


def pack_na_sampler_params(params):
    """Build the canonical type-indexed atom and proton-product arrays."""
    n_chi = max((1 + len(p["proton_chi"]) for p in params), default=1)

    ring = (
        numpy.stack([p["ring"] for p in params])
        if params
        else numpy.empty((0, 5), dtype=numpy.int64)
    )
    base = numpy.array([p["base"] for p in params])
    chi_atom = numpy.full((len(params), n_chi), -1, dtype=numpy.int32)
    combos = [proton_combinations(p["proton_chi"]) for p in params]
    n_combos = numpy.array([len(c) for c in combos], dtype=numpy.int64)
    proton = numpy.zeros(
        (len(params), (n_combos.max() if n_combos.size else 1), n_chi - 1),
        dtype=numpy.float32,
    )
    for i, p in enumerate(params):
        if p["base"] < 0:
            continue
        chi_atom[i, 0] = p["chi1_atom"]
        for slot, (_, atom, _) in enumerate(p["proton_chi"]):
            chi_atom[i, slot + 1] = atom
        for j, combo in enumerate(combos[i]):
            proton[i, j, : len(combo)] = combo

    return dict(
        base=base.astype(numpy.int64),
        ring=ring.astype(numpy.int64),
        chi_atom=chi_atom,
        builds_bt=base >= 0,
        n_combos=n_combos,
        proton=proton,
        n_chi=n_chi,
    )


def expanded_samples(samp):
    """A proton chi's samples in radians, each with its expansions either side."""
    values = []
    for sample in samp.samples:
        values.append(sample)
        for expansion in samp.expansions:
            values.extend((sample + expansion, sample - expansion))
    return tuple(math.radians(float(v)) for v in values)


def proton_combinations(proton_chi):
    """Cross product of the proton-chi samples, or a single empty set."""
    if not proton_chi:
        return [()]
    combos = [()]
    for _, _, samples in proton_chi:
        combos = [c + (s,) for c in combos for s in samples]
    return combos


def na_sampling_pucker(coords, rings, valid, temperature):
    """Return the highest-weight sugar pucker slot per row, or -1 if incomplete."""
    coords = numpy.asarray(coords)
    rings = numpy.asarray(rings, dtype=numpy.int64)
    valid = numpy.asarray(valid, dtype=bool)
    n_rows = rings.shape[0]
    if n_rows == 0:
        return numpy.empty(0, dtype=numpy.int64)

    dtype = (
        coords.dtype
        if coords.dtype in (numpy.float32, numpy.float64)
        else numpy.float32
    )
    temp = dtype.type(temperature)
    eps = dtype.type(1e-9)
    half = dtype.type(0.5)
    neg_two = dtype.type(-2.0)
    one = dtype.type(1.0)

    safe_rings = numpy.where(valid, rings, 0)
    ring = numpy.where(
        valid[..., None], coords[safe_rings].astype(dtype, copy=False), dtype.type(0.0)
    )

    def unit(v):
        mag = numpy.sqrt((v * v).sum(axis=-1, keepdims=True))
        return v / numpy.maximum(mag, eps)

    plane = numpy.empty((n_rows, 5), dtype=dtype)
    exxo = numpy.empty((n_rows, 5), dtype=dtype)
    for rot in range(5):
        a0 = ring[:, rot]
        a1 = ring[:, (rot + 1) % 5]
        a2 = ring[:, (rot + 2) % 5]
        a3 = ring[:, (rot + 3) % 5]
        a4 = ring[:, (rot + 4) % 5]
        normal = unit(numpy.cross(a1 - a0, a2 - a1))
        plane[:, rot] = numpy.abs((normal * unit(a3 - a2)).sum(axis=-1))
        exxo[:, rot] = (normal * unit(a4 - (a3 + a0) * half)).sum(axis=-1)

    min_plane = plane.min(axis=1, keepdims=True)
    rot_w = numpy.exp(-(plane - min_plane) / temp)
    rot_w = rot_w / rot_w.sum(axis=1, keepdims=True)
    # Evaluate the sigmoid without overflowing for low temperatures.
    z = neg_two * exxo / temp
    exp = numpy.exp(-numpy.abs(z))
    endo = numpy.where(z >= 0, one, exp) / (one + exp)

    weights = numpy.empty((n_rows, 10), dtype=dtype)
    for rot in range(5):
        weights[:, PUCKER_SLOTS[rot]] = rot_w[:, rot] * endo[:, rot]
        weights[:, PUCKER_SLOTS[rot + 5]] = rot_w[:, rot] * (one - endo[:, rot])

    best = numpy.argmax(weights, axis=1).astype(numpy.int64)
    return numpy.where(valid.all(axis=1), best, numpy.int64(-1))


def na_chi_counts(
    types,
    base_for_type,
    pucker,
    n_combos,
    active,
    well_syn,
    steps,
    *,
    sample_syn,
    bases_per_polymer,
    max_syn_well,
):
    """Count nucleic-acid chi samples per considered block type."""
    types = numpy.asarray(types, dtype=numpy.int64)
    base_for_type = numpy.asarray(base_for_type, dtype=numpy.int64)
    pucker = numpy.asarray(pucker, dtype=numpy.int64)
    n_combos = numpy.asarray(n_combos, dtype=numpy.int64)
    active = numpy.asarray(active, dtype=bool)
    well_syn = numpy.asarray(well_syn, dtype=numpy.float32)
    n_steps = int(numpy.asarray(steps).shape[0])

    n = types.shape[0]
    if n == 0:
        return numpy.empty(0, dtype=numpy.int64)

    base = base_for_type[types]
    ok = active & (pucker >= 0) & (base >= 0)
    counts = numpy.zeros(n, dtype=numpy.int64)
    if not numpy.any(ok):
        return counts

    idx = numpy.nonzero(ok)[0]
    b = base[idx]
    pk = pucker[idx]
    polymer = b // bases_per_polymer
    syn = (
        bool(sample_syn)
        & (polymer == 1)
        & (well_syn[1, pk, b] <= numpy.float32(max_syn_well))
    )
    combo = numpy.clip(n_combos[types[idx]], -1, (1 << 31))
    counts[idx] = numpy.where(syn, 2, 1) * n_steps * combo
    return counts


def na_chi_fill(
    types,
    base_for_type,
    pucker,
    n_combos,
    chi_atom_for_type,
    proton,
    means,
    sdev,
    steps,
    counts,
    *,
    bases_per_polymer,
    syn_mean,
):
    """Expand nucleic-acid chi atom indices and radian angles for all samples."""
    types = numpy.asarray(types, dtype=numpy.int64)
    base_for_type = numpy.asarray(base_for_type, dtype=numpy.int64)
    pucker = numpy.asarray(pucker, dtype=numpy.int64)
    n_combos = numpy.asarray(n_combos, dtype=numpy.int64)
    chi_atom_for_type = numpy.asarray(chi_atom_for_type, dtype=numpy.int32)
    proton = numpy.asarray(proton, dtype=numpy.float32)
    means = numpy.asarray(means, dtype=numpy.float32)
    sdev = numpy.asarray(sdev, dtype=numpy.float32)
    steps = numpy.asarray(steps, dtype=numpy.float32)
    counts = numpy.asarray(counts, dtype=numpy.int64)

    offsets = numpy.cumsum(counts, dtype=numpy.int64) - counts
    total = int(counts.sum())
    n_chi = chi_atom_for_type.shape[1]
    if total == 0:
        return (
            numpy.empty(0, dtype=numpy.int32),
            numpy.empty((0, n_chi), dtype=numpy.int32),
            numpy.empty((0, n_chi), dtype=numpy.float32),
            offsets,
        )

    owners = numpy.repeat(numpy.arange(len(counts), dtype=numpy.int32), counts)
    row_types = types[owners]
    local = numpy.arange(total, dtype=numpy.int64) - offsets[owners]
    nc = n_combos[row_types]
    combo = local % nc
    slot = local // nc
    base = base_for_type[row_types]
    pk = pucker[owners]
    polymer = base // bases_per_polymer
    n_steps = steps.shape[0]
    center = numpy.where(
        (slot // n_steps) == 0,
        means[base, pk],
        numpy.float32(syn_mean),
    )
    degrees = center + steps[slot % n_steps] * sdev[polymer]
    deg2rad = numpy.float32(0.01745329251994329576923690768489)

    atoms = chi_atom_for_type[row_types].copy()
    chi = numpy.empty((total, n_chi), dtype=numpy.float32)
    chi[:, 0] = degrees * deg2rad
    if n_chi > 1:
        chi[:, 1:] = proton[row_types, combo, : n_chi - 1]
    return owners, atoms, chi, offsets
