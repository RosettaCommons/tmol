"""Regression tests for mainchain fingerprint packing and ordering."""

import numpy as np
import pytest

from tmol_core.pack.fingerprint import (
    AtomFingerprint,
    MCFingerprint,
    pack_fingerprint_rows,
)


def _reference_pack_fingerprint_rows(rows, sampler_mapping):
    """Direct reference implementation of pack_fingerprint_rows."""
    n_types = len(rows)
    n_samplers = len(rows[0]) if rows else 0
    sources = []
    for row in rows:
        source = {}
        for fp in row:
            if fp is None:
                continue
            for atom_fp, atom in fp.at_for_fingerprint.items():
                prev = source.get(atom_fp)
                if prev is not None and prev != atom:
                    raise ValueError(
                        "Sampler fingerprints disagree on an atom identity"
                    )
                source[atom_fp] = atom
        sources.append(source)
    source_fps = [tuple(sorted(source)) for source in sources]
    fp_sets = sorted({fp for fp in source_fps if fp})
    fp_to_ind = {fp: i for i, fp in enumerate(fp_sets)}
    max_n_mc_atoms = max((len(fp) for fp in fp_sets), default=0)
    source_indices = np.full((n_types, max_n_mc_atoms), -1, dtype=np.int32)
    source_fp_indices = np.full(n_types, -1, dtype=np.int32)
    for i, (source, fp) in enumerate(zip(sources, source_fps)):
        if fp:
            source_indices[i, : len(fp)] = [source[atom_fp] for atom_fp in fp]
            source_fp_indices[i] = fp_to_ind[fp]
    atom_mapping = np.full(
        (n_samplers, len(fp_sets), n_types, max_n_mc_atoms), -1, dtype=np.int32
    )
    for si in range(n_samplers):
        for fi, fp in enumerate(fp_sets):
            for ti, row in enumerate(rows):
                fingerprint = row[si]
                if fingerprint is None:
                    continue
                for ai, at in enumerate(fp):
                    atom_mapping[si, fi, ti, ai] = fingerprint.at_for_fingerprint.get(
                        at, -1
                    )
    return atom_mapping, source_indices, source_fp_indices, sampler_mapping


def _make_fp(pairs: list[tuple[AtomFingerprint, int]]) -> MCFingerprint:
    atoms = np.array([idx for _, idx in pairs], dtype=np.int32)
    at_fps = tuple(af for af, _ in pairs)
    return MCFingerprint(
        mc_ats=atoms,
        mc_at_fingerprints=at_fps,
        fingerprint=tuple(sorted(at_fps)),
        at_for_fingerprint=dict(pairs),
    )


def test_atom_fingerprint_ordering():
    a = AtomFingerprint(0, 0, 0, 6)
    b = AtomFingerprint(0, 0, 0, 7)
    c = AtomFingerprint(0, 1, 0, 1)
    assert a < b < c
    assert a <= a <= b
    assert c > b > a
    assert c >= c >= b
    assert a.__lt__((0, 0, 0, 6, 0)) is NotImplemented
    assert a.__le__((0, 0, 0, 6, 0)) is NotImplemented
    assert a.__gt__((0, 0, 0, 6, 0)) is NotImplemented
    assert a.__ge__((0, 0, 0, 6, 0)) is NotImplemented


@pytest.mark.parametrize(
    "rows, sampler_mapping",
    [
        ([], {}),
        ([[], []], {}),
        ([[None, None], [None, None]], {"s0": 0, "s1": 1}),
    ],
    ids=["empty", "zero-samplers", "all-none"],
)
def test_pack_fingerprint_rows_empty_edges(rows, sampler_mapping):
    got = pack_fingerprint_rows(rows, sampler_mapping)
    want_map, want_src, want_fp, want_smap = _reference_pack_fingerprint_rows(
        rows, sampler_mapping
    )
    assert np.array_equal(got.atom_mapping, want_map)
    assert got.atom_mapping.dtype == np.int32
    assert np.array_equal(got.source_atom_mapping, want_src)
    assert np.array_equal(got.source_fingerprint, want_fp)
    assert got.sampler_mapping == want_smap


def test_pack_fingerprint_rows_matches_reference_with_padding_and_missing():
    t = [AtomFingerprint(i // 3, i % 3, i % 2, 6 + (i % 3)) for i in range(7)]
    rows = [
        [_make_fp([(t[0], 0), (t[2], 2)]), _make_fp([(t[0], 0), (t[3], 3)])],
        [None, _make_fp([(t[1], 5), (t[4], 1), (t[5], 4), (t[6], 9)])],
        [_make_fp([(t[0], 7), (t[2], 8)]), None],
        [None, None],
    ]
    smap = {"a": 0, "b": 1}
    got = pack_fingerprint_rows(rows, smap)
    want_map, want_src, want_fp, want_smap = _reference_pack_fingerprint_rows(
        rows, smap
    )
    assert got.atom_mapping.flags.c_contiguous
    assert got.atom_mapping.dtype == np.int32
    assert np.array_equal(got.atom_mapping, want_map)
    assert np.array_equal(got.source_atom_mapping, want_src)
    assert np.array_equal(got.source_fingerprint, want_fp)
    assert got.sampler_mapping == want_smap


def test_pack_fingerprint_rows_raises_on_atom_identity_disagreement():
    token = AtomFingerprint(1, 0, 0, 6)
    rows = [[_make_fp([(token, 1)]), _make_fp([(token, 2)])]]
    with pytest.raises(ValueError, match="disagree on an atom identity"):
        pack_fingerprint_rows(rows, {"s0": 0, "s1": 1})
