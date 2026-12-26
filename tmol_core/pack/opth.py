"""OptH chemical preparation and sample tables independent of framework arrays."""

import math
from typing import Generic, TypeVar

import attr
import numpy
from tmol_core.chemical import _l_base_name
from tmol_core.pack.chi import (
    apply_chi_sample_budget,
    chi_depths,
    expanded_chi_samples,
    sample_rows,
)

Array = TypeVar("Array")
_HIS_FLIP_BASES = frozenset(("HIS", "HIS_D"))
_NHQ_FLIP_CHI = {"ASN": "chi2", "GLN": "chi3", "HIS": "chi2"}


@attr.s(auto_attribs=True, slots=True, frozen=True)
class OptHSamplerRTCache:
    """Per-residue-type annotation for OptHSampler (proton chi + NHQ flip)."""

    _tmol_host_only = True

    has_proton_chi: bool
    n_chi_total: int
    chi_defining_atom: numpy.ndarray
    n_proton_samples: int
    expanded_samples: numpy.ndarray
    n_samples_per_chi: numpy.ndarray

    nhq_chi_col: int  # chi index or -1
    nhq_chi_atom: int
    nhq_chi_4atoms: numpy.ndarray
    nhq_downstream_kfo: numpy.ndarray
    is_his: bool


@attr.s(auto_attribs=True, slots=True, frozen=True)
class OptHSamplerPackedBlockTypeCache(Generic[Array]):
    opth_sample_for_bt: Array
    has_proton_chi: Array
    n_chi_total: Array
    chi_defining_atom: Array
    n_proton_samples: Array
    expanded_samples: Array
    n_samples_per_chi: Array

    nhq_chi_col: Array
    nhq_chi_atom: Array
    nhq_chi_4atoms: Array
    nhq_downstream_kfo: Array
    nhq_downstream_count: Array
    is_his: Array

    # Dim 0 indexes flip_NHQ=False (0) vs flip_NHQ=True (1).
    n_samples_for_bt_by_orig_bt: Array
    n_chi_needed_for_bt: Array


def _compute_nhq_downstream_kfo(rt, nhq_rto: int) -> numpy.ndarray:
    """Return KFO indices of all atoms downstream of rt's NHQ chi-defining atom."""
    if nhq_rto < 0:
        return numpy.zeros(0, dtype=numpy.int32)
    rk = rt.rotamer_kinforest
    children = [[] for _ in range(len(rk.parent))]
    for ch, p in enumerate(rk.parent.tolist()):
        if p >= 0:
            children[p].append(ch)
    downstream, queue = [], list(children[int(rk.kinforest_idx[nhq_rto])])
    while queue:
        k = queue.pop()
        downstream.append(k)
        queue.extend(children[k])
    return numpy.array(downstream, dtype=numpy.int32)


def annotate_opth_residue(rt, expanded_limit, limit, prepare_kinforest):
    """Prepare proton/flip chemistry while preserving connected-atom ownership."""
    key = (expanded_limit, limit)
    if getattr(rt, "_opth_sampler_key", None) == key:
        return rt.opth_sampler_cache

    # D residues mirror L flip axes; use the L base name.
    base = _l_base_name(rt)
    nhq_chi_col, nhq_chi_atom = -1, -1
    nhq_chi_4atoms = numpy.zeros(4, dtype=numpy.int32)
    nhq_downstream_kfo = numpy.zeros(0, dtype=numpy.int32)
    is_his = base in _HIS_FLIP_BASES

    flip_chi = _NHQ_FLIP_CHI.get(base.split("_")[0])
    uaids = rt.torsion_to_uaids.get(flip_chi)
    if uaids is not None and all(u[0] >= 0 for u in uaids):
        # Terminal amide/ring flip cannot move an atom bonded to another block.
        nhq_chi_atom = int(uaids[2][0])
        prepare_kinforest(rt)
        nhq_downstream_kfo = _compute_nhq_downstream_kfo(rt, nhq_chi_atom)
        conn_nodes = {
            int(rt.rotamer_kinforest.kinforest_idx[rt.atom_to_idx[c.atom]])
            for c in rt.connections
        }
        if conn_nodes.intersection(nhq_downstream_kfo):
            nhq_chi_atom, is_his = -1, False
            nhq_downstream_kfo = numpy.zeros(0, dtype=numpy.int32)
        else:
            nhq_chi_col = int(flip_chi[3:]) - 1
            nhq_chi_4atoms = numpy.array([int(u[0]) for u in uaids], dtype=numpy.int32)
    else:
        is_his = False

    proton_chi = [cs for cs in rt.chi_samples if cs.is_proton]
    if proton_chi:
        prepare_kinforest(rt)
        depths = chi_depths(
            rt.residue_kinforest_data,
            [rt.torsion_to_uaids[cs.chi_dihedral][2][0] for cs in proton_chi],
        )
        proton_chi = list(
            apply_chi_sample_budget(proton_chi, depths, expanded_limit, limit)
        )

    if proton_chi:
        chi_inds = [int(cs.chi_dihedral[3:]) - 1 for cs in proton_chi]
        n_chi_total = max(chi_inds) + 1
        chi_defining_atom = numpy.full(n_chi_total, -1, dtype=numpy.int32)
        n_samples_per_chi = numpy.zeros(n_chi_total, dtype=numpy.int32)
        expanded = [expanded_chi_samples(cs) for cs in proton_chi]
        expanded_samples = numpy.zeros(
            (n_chi_total, max(map(len, expanded))), dtype=numpy.float32
        )
        for ci, cs, vals in zip(chi_inds, proton_chi, expanded, strict=True):
            chi_defining_atom[ci] = rt.torsion_to_uaids[cs.chi_dihedral][2][0]
            n_samples_per_chi[ci] = len(vals)
            expanded_samples[ci, : len(vals)] = vals
        n_proton_samples = math.prod(int(n) for n in n_samples_per_chi if n > 0)
    else:
        n_chi_total, n_proton_samples = 0, 0
        chi_defining_atom = numpy.zeros(0, dtype=numpy.int32)
        n_samples_per_chi = numpy.zeros(0, dtype=numpy.int32)
        expanded_samples = numpy.zeros((0, 0), dtype=numpy.float32)

    cache = OptHSamplerRTCache(
        has_proton_chi=bool(proton_chi),
        n_chi_total=n_chi_total,
        chi_defining_atom=chi_defining_atom,
        n_proton_samples=n_proton_samples,
        expanded_samples=expanded_samples,
        n_samples_per_chi=n_samples_per_chi,
        nhq_chi_col=nhq_chi_col,
        nhq_chi_atom=nhq_chi_atom,
        nhq_chi_4atoms=nhq_chi_4atoms,
        nhq_downstream_kfo=nhq_downstream_kfo,
        is_his=is_his,
    )
    rt.opth_sampler_cache, rt._opth_sampler_key = cache, key
    return cache


def opth_builds_residue(cache, flip_NHQ):
    return cache.has_proton_chi or (flip_NHQ and cache.nhq_chi_col >= 0)


def pack_opth_metadata(caches, max_n_atoms, flip_NHQ):
    """Pack all chemical types into the canonical proton and flip lookup axes."""
    n = len(caches)
    max_chi = max(
        (max(c.n_chi_total, c.nhq_chi_col + 1 if flip_NHQ else 0) for c in caches),
        default=0,
    )
    max_exp = max((c.expanded_samples.shape[1] for c in caches), default=0)

    chi_defining_atom = numpy.full((n, max_chi), -1, dtype=numpy.int32)
    expanded_samples = numpy.zeros((n, max_chi, max_exp), dtype=numpy.float32)
    n_samples_per_chi = numpy.zeros((n, max_chi), dtype=numpy.int32)
    nhq_chi_4atoms = (
        numpy.stack([c.nhq_chi_4atoms for c in caches])
        if n
        else numpy.zeros((0, 4), dtype=numpy.int32)
    )
    nhq_downstream_kfo = numpy.zeros((n, max_n_atoms), dtype=numpy.int32)
    n_samples_by_orig = numpy.zeros((2, n, n), dtype=numpy.int32)
    n_chi_needed = numpy.ones((2, n), dtype=numpy.int32)
    his_nhq = numpy.array([c.nhq_chi_col >= 0 and c.is_his for c in caches], dtype=bool)

    for i, c in enumerate(caches):
        if c.has_proton_chi:
            n_samples_by_orig[:, i, i] = c.n_proton_samples
            n_chi_needed[:, i] = c.n_chi_total
        elif c.nhq_chi_col >= 0:
            n_chi_needed[1, i] = c.nhq_chi_col + 1
            n_samples_by_orig[1, i, i] = 2
            if c.is_his:
                n_samples_by_orig[1, i, his_nhq] = 2
        if c.n_chi_total:
            chi_defining_atom[i, : c.n_chi_total] = c.chi_defining_atom
            expanded_samples[i, : c.n_chi_total, : c.expanded_samples.shape[1]] = (
                c.expanded_samples
            )
            n_samples_per_chi[i, : c.n_chi_total] = c.n_samples_per_chi
        nhq_downstream_kfo[i, : len(c.nhq_downstream_kfo)] = c.nhq_downstream_kfo

    return OptHSamplerPackedBlockTypeCache(
        opth_sample_for_bt=numpy.array(
            [opth_builds_residue(c, flip_NHQ) for c in caches], dtype=bool
        ),
        has_proton_chi=numpy.array([c.has_proton_chi for c in caches], dtype=bool),
        n_chi_total=numpy.array([c.n_chi_total for c in caches], dtype=numpy.int32),
        chi_defining_atom=chi_defining_atom,
        n_proton_samples=numpy.array(
            [c.n_proton_samples for c in caches], dtype=numpy.int32
        ),
        expanded_samples=expanded_samples,
        n_samples_per_chi=n_samples_per_chi,
        nhq_chi_col=numpy.array([c.nhq_chi_col for c in caches], dtype=numpy.int32),
        nhq_chi_atom=numpy.array([c.nhq_chi_atom for c in caches], dtype=numpy.int32),
        nhq_chi_4atoms=nhq_chi_4atoms,
        nhq_downstream_kfo=nhq_downstream_kfo,
        nhq_downstream_count=numpy.array(
            [len(c.nhq_downstream_kfo) for c in caches], dtype=numpy.int32
        ),
        is_his=numpy.array([c.is_his for c in caches], dtype=bool),
        n_samples_for_bt_by_orig_bt=n_samples_by_orig,
        n_chi_needed_for_bt=n_chi_needed,
    )


def opth_sampling_counts(
    types, poses, blocks, original_types, allowed, sampler_allowed, type_counts
):
    """Count allowed OptH samples per considered block type."""
    return numpy.where(
        allowed & sampler_allowed[poses, blocks],
        type_counts[original_types[poses, blocks], types],
        0,
    ).astype(numpy.int64)


def opth_sampling_proton(row_types, local, cache, width):
    """Expand a proton-chi product, with the first chi varying fastest."""
    total = len(row_types)
    atoms = numpy.full((total, width), -1, dtype=numpy.int32)
    sources = numpy.full((total, width), -1, dtype=numpy.int64)
    remaining = local.copy()
    has_proton = cache.has_proton_chi[row_types]
    _, n_chi, n_samples = cache.expanded_samples.shape
    for col in range(min(width, cache.n_samples_per_chi.shape[1])):
        n = cache.n_samples_per_chi[row_types, col]
        idx = numpy.flatnonzero(has_proton & (n > 0))
        if not len(idx):
            continue
        rt = row_types[idx]
        remaining[idx], slot = numpy.divmod(remaining[idx], n[idx])
        atoms[idx, col] = cache.chi_defining_atom[rt, col]
        sources[idx, col] = (rt * n_chi + col) * n_samples + slot
    return atoms, sources


def opth_sampling_fill(types, poses, blocks, original_types, cache, counts):
    """Index the concatenated proton and measured flip tables. -1 means padding."""
    samples = cache.expanded_samples
    width = samples.shape[1]
    owners, row_types, local = sample_rows(types, counts)
    atoms, sources = opth_sampling_proton(row_types, local, cache, width)
    p, b = poses[owners], blocks[owners]
    col = cache.nhq_chi_col[row_types]
    # Alternate original and flipped orientations across the NHQ rows.
    flipped = numpy.cumsum(col >= 0) % 2 == 0
    tautomer = cache.is_his[row_types] & (row_types != original_types[p, b])
    idx = numpy.flatnonzero((col >= 0) & (col < width) & (flipped | tautomer))
    atoms[idx, col[idx]] = cache.nhq_chi_atom[row_types[idx]]
    physical, inverse = numpy.unique(
        p[idx] * original_types.shape[1] + b[idx], return_inverse=True
    )
    sources[idx, col[idx]] = samples.size + inverse
    shifts = numpy.zeros(atoms.shape, dtype=numpy.float32)
    shifts[idx, col[idx]] = numpy.where(flipped[idx], numpy.float32(math.pi), 0)
    return owners, atoms, sources, shifts, physical
