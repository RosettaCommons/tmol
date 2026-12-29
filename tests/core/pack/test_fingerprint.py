"""Regression tests for mainchain fingerprint packing and ordering."""

import gc
import weakref
from types import SimpleNamespace

import attr
import numpy as np
import pytest

from tmol_core.cache import AnnotationKey
from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.restypes import ResidueTypeSet
from tmol_core.pack.fingerprint import (
    AtomFingerprint,
    MCFingerprint,
    _mc_inds_for_chiral_mc_atom,
    _packing_annotation_key,
    _scalar_dihedral_degrees,
    annotate_residue_type_with_sampler_fingerprints,
    create_non_sidechain_fingerprint,
    pack_fingerprint_rows,
    prepare_sampler_fingerprints,
)
from tmol_core.pack.kinematics import (
    annotate_residue_rotamer_kinematics,
    prepare_rotamer_kinematics,
)
from tmol_core.pack.samplers import ConjugatedChiSamplerBase


class _DummyDb:
    pass


class _CachedKeyLib:
    def __init__(self, key):
        self._key = key

    def _annotation_key(self):
        return self._key


def _contains_annotation_key(value):
    if isinstance(value, AnnotationKey):
        return True
    if isinstance(value, (tuple, list, set, frozenset)):
        return any(_contains_annotation_key(item) for item in value)
    if isinstance(value, dict):
        return any(
            _contains_annotation_key(k) or _contains_annotation_key(v)
            for k, v in value.items()
        )
    return False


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
                if fingerprint is not None:
                    for ai, at in enumerate(fp):
                        atom_mapping[si, fi, ti, ai] = (
                            fingerprint.at_for_fingerprint.get(at, -1)
                        )
    return atom_mapping, source_indices, source_fp_indices, sampler_mapping


def _make_fp(pairs: list[tuple[AtomFingerprint, int]]) -> MCFingerprint:
    at_fps = tuple(af for af, _ in pairs)
    return MCFingerprint(
        mc_ats=np.array([idx for _, idx in pairs], dtype=np.int32),
        mc_at_fingerprints=at_fps,
        fingerprint=tuple(sorted(at_fps)),
        at_for_fingerprint=dict(pairs),
    )


def _assert_pack_matches_reference(rows, smap, *, check_contiguous: bool = False):
    got = pack_fingerprint_rows(rows, smap)
    want_map, want_src, want_fp, want_smap = _reference_pack_fingerprint_rows(
        rows, smap
    )
    if check_contiguous:
        assert got.atom_mapping.flags.c_contiguous
    assert got.atom_mapping.dtype == np.int32
    assert np.array_equal(got.atom_mapping, want_map)
    assert np.array_equal(got.source_atom_mapping, want_src)
    assert np.array_equal(got.source_fingerprint, want_fp)
    assert got.sampler_mapping == want_smap


def test_atom_fingerprint_ordering():
    a, b, c = (
        AtomFingerprint(0, 0, 0, 6),
        AtomFingerprint(0, 0, 0, 7),
        AtomFingerprint(0, 1, 0, 1),
    )
    assert a < b < c and a <= a <= b and c > b > a and c >= c >= b
    for op in ("__lt__", "__le__", "__gt__", "__ge__"):
        assert getattr(a, op)((0, 0, 0, 6, 0)) is NotImplemented


@pytest.mark.parametrize(
    "rows, sampler_mapping",
    [([], {}), ([[], []], {}), ([[None, None], [None, None]], {"s0": 0, "s1": 1})],
    ids=["empty", "zero-samplers", "all-none"],
)
def test_pack_fingerprint_rows_empty_edges(rows, sampler_mapping):
    _assert_pack_matches_reference(rows, sampler_mapping)


def test_pack_fingerprint_rows_padding_missing_and_disagreement():
    t = [AtomFingerprint(i // 3, i % 3, i % 2, 6 + (i % 3)) for i in range(7)]
    rows = [
        [_make_fp([(t[0], 0), (t[2], 2)]), _make_fp([(t[0], 0), (t[3], 3)])],
        [None, _make_fp([(t[1], 5), (t[4], 1), (t[5], 4), (t[6], 9)])],
        [_make_fp([(t[0], 7), (t[2], 8)]), None],
        [None, None],
    ]
    _assert_pack_matches_reference(rows, {"a": 0, "b": 1}, check_contiguous=True)

    token = AtomFingerprint(1, 0, 0, 6)
    with pytest.raises(ValueError, match="disagree on an atom identity"):
        pack_fingerprint_rows(
            [[_make_fp([(token, 1)]), _make_fp([(token, 2)])]], {"s0": 0, "s1": 1}
        )


def test_prepare_rotamer_kinematics_single_atom_polymer():
    rkd = SimpleNamespace(
        bfto_2_orig=np.array([0], dtype=np.int32),
        preds=np.array([-9999], dtype=np.int32),
        dof_type=np.array([0], dtype=np.int32),
    )

    def inv(coords, p, fx, fy, fz, dt):
        return np.zeros((len(coords), 9), dtype=np.float32)

    coords = np.zeros((1, 3), dtype=np.float32)
    polymer = prepare_rotamer_kinematics(rkd, 1, ["CA"], ("CA",), coords, inv)
    non_polymer = prepare_rotamer_kinematics(rkd, 1, ["CA"], None, coords, inv)
    for field in (
        "id",
        "doftype",
        "parent",
        "frame_x",
        "frame_y",
        "frame_z",
        "nodes",
        "scans",
        "gens",
    ):
        assert np.array_equal(getattr(polymer, field), getattr(non_polymer, field))


def test_conjugated_sampler_annotation_key_and_weakref_expiry():
    class _KeyedLib:
        def __init__(self, source):
            self._source = source

        def _annotation_key(self):
            return AnnotationKey.from_sources(self._source, settings=("v1",))

    chem_db = _DummyDb()
    k_none = _packing_annotation_key(
        chem_db,
        (ConjugatedChiSamplerBase(include_current=True),),
        (ConjugatedChiSamplerBase,),
    )
    k_diff = _packing_annotation_key(
        chem_db,
        (ConjugatedChiSamplerBase(include_current=False),),
        (ConjugatedChiSamplerBase,),
    )
    assert k_none is not None and k_diff is not None and not k_none.matches(k_diff)

    for make_lib in (lambda s: _KeyedLib(s), lambda s: s):
        src = _DummyDb()
        src_ref = weakref.ref(src)
        sampler = ConjugatedChiSamplerBase(library_sampler=make_lib(src))
        k1 = _packing_annotation_key(chem_db, (sampler,), (ConjugatedChiSamplerBase,))
        k2 = _packing_annotation_key(chem_db, (sampler,), (ConjugatedChiSamplerBase,))
        assert k1 is not None and k1.matches(k2)
        del src, sampler
        gc.collect()
        assert src_ref() is None and not k1.matches(k2)

    # Non-weakrefable library_sampler opts out of caching safely.
    assert (
        _packing_annotation_key(
            chem_db,
            (ConjugatedChiSamplerBase(library_sampler=object()),),
            (ConjugatedChiSamplerBase,),
        )
        is None
    )


def test_conjugated_sampler_expired_nested_annotation_key_not_reused():
    chem_db = _DummyDb()
    keyed = (ConjugatedChiSamplerBase,)

    # 1. Direct expired AnnotationKey returned repeatedly must never be cacheable.
    src_direct = _DummyDb()
    s_direct = ConjugatedChiSamplerBase(
        library_sampler=_CachedKeyLib(
            AnnotationKey.from_sources(src_direct, settings=("v1",))
        )
    )
    assert _packing_annotation_key(chem_db, (s_direct,), keyed) is not None
    del src_direct
    gc.collect()
    assert _packing_annotation_key(chem_db, (s_direct,), keyed) is None

    # 2. Nested AnnotationKey inside tuple, list, or dict settings caches while live, then invalidates on expiry.
    for wrap in (
        lambda k: ("outer", ("wrapped", k)),
        lambda k: ([k],),
        lambda k: ({"nested": k},),
    ):
        outer, inner = _DummyDb(), _DummyDb()
        inner_k = AnnotationKey.from_sources(inner, settings=("inner",))
        sampler = ConjugatedChiSamplerBase(
            library_sampler=_CachedKeyLib(
                AnnotationKey.from_sources(outer, settings=wrap(inner_k))
            )
        )
        k = _packing_annotation_key(chem_db, (sampler,), keyed)
        assert (
            k is not None
            and not _contains_annotation_key(k.settings)
            and len(k.sources) == 3
        )

        sentinel = SimpleNamespace(sampler_mapping={})
        pbt = SimpleNamespace(
            active_block_types=(),
            device="cpu",
            n_atoms=np.zeros((0,), dtype=np.int32),
            rotamer_kinforest=object(),
            mc_fingerprints=sentinel,
            _rotamer_annotations=(k, sentinel, (), (None,)),
        )
        assert (
            prepare_sampler_fingerprints(pbt, (sampler,), chem_db, keyed_types=keyed)
            is sentinel
        )

        del inner
        gc.collect()
        assert _packing_annotation_key(chem_db, (sampler,), keyed) is None
        refreshed = prepare_sampler_fingerprints(
            pbt, (sampler,), chem_db, keyed_types=keyed
        )
        assert refreshed is not sentinel and pbt._rotamer_annotations is None

    # 3. AnnotationKey inside dict keys or set/frozenset opts out of caching safely.
    src_a, src_b = _DummyDb(), _DummyDb()
    ka = AnnotationKey.from_sources(src_a, settings=("same",))
    kb = AnnotationKey.from_sources(src_b, settings=("same",))
    k_zero = AnnotationKey.from_sources(settings=(["zero-source"],))
    k_unhash = AnnotationKey.from_sources(src_a, settings=(["unhashable"],))
    for bad_settings in (
        ({ka: 1, kb: 2},),
        ({k_zero: 1},),
        ({k_unhash},),
        (frozenset([k_unhash]),),
        ({k_zero},),
        (frozenset([k_zero]),),
    ):
        s_bad = ConjugatedChiSamplerBase(
            library_sampler=_CachedKeyLib(
                AnnotationKey.from_sources(src_a, settings=bad_settings)
            )
        )
        assert _packing_annotation_key(chem_db, (s_bad,), keyed) is None


def test_fingerprint_cache_shares_across_patched_dbs_and_tracks_atomic_numbers():
    class _StubSampler:
        def sampler_name(self):
            return "StubSampler"

        def defines_rotamers_for_residue_type(self, rt):
            return True

        def first_sc_atoms_for_residue_type(self, rt):
            return ("OG",)

    chem = default_patched_chemical_database()
    ser = next(
        r for r in ResidueTypeSet.from_database(chem).residue_types if r.name == "SER"
    )
    annotate_residue_rotamer_kinematics(
        ser, lambda coords, *_: np.zeros((len(coords), 9), dtype=np.float32)
    )
    samplers = [_StubSampler()]

    annotate_residue_type_with_sampler_fingerprints(ser, samplers, chem)
    slot = next(iter(ser.mc_fingerprints))
    fp1 = ser.mc_fingerprints[slot]

    # Patched DB with unchanged atomic numbers shares immutable basis without sharing mutable dicts.
    chem2 = chem.with_added_residues(
        [
            attr.evolve(
                chem.residues[0],
                name="TMPFP",
                base_name="TMPFP",
                name3="TFP",
                io_equiv_class="TFP",
            )
        ]
    )
    annotate_residue_type_with_sampler_fingerprints(ser, samplers, chem2)
    fp2 = ser.mc_fingerprints[slot]
    assert (
        fp2.fingerprint is fp1.fingerprint
        and fp2.mc_at_fingerprints is fp1.mc_at_fingerprints
    )
    assert fp2.at_for_fingerprint == fp1.at_for_fingerprint
    assert fp2.at_for_fingerprint is not fp1.at_for_fingerprint

    # Mutating a returned MCFingerprint must not corrupt subsequent calls on equal-content DBs.
    orig_mapping, orig_mc_ats = dict(fp1.at_for_fingerprint), fp1.mc_ats.copy()
    fp1.at_for_fingerprint[next(iter(fp1.at_for_fingerprint))] = -999
    fp1.mc_ats[0] = -999
    chem3 = attr.evolve(chem)
    annotate_residue_type_with_sampler_fingerprints(ser, samplers, chem3)
    fp3 = ser.mc_fingerprints[slot]
    assert fp3.at_for_fingerprint == orig_mapping
    np.testing.assert_array_equal(fp3.mc_ats, orig_mc_ats)

    # Mutated atomic number invalidates and recomputes.
    chem_mut = attr.evolve(
        chem,
        element_types=tuple(
            attr.evolve(e, atomic_number=99) if e.name == "O" else e
            for e in chem.element_types
        ),
    )
    annotate_residue_type_with_sampler_fingerprints(ser, samplers, chem_mut)
    fp_mut = ser.mc_fingerprints[slot]
    assert fp_mut is not fp1 and any(
        af.element == 99 for af in fp_mut.mc_at_fingerprints
    )

    refs = (weakref.ref(chem2), weakref.ref(chem3), weakref.ref(chem_mut))
    del chem2, chem3, chem_mut
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_scalar_dihedral_planarity_boundary_reciprocal_precision():
    pts = [
        [0.5003525570463374, 0.5957219530396693, 0.6378578786248498],
        [0.0, 0.0, 0.0],
        [-0.4283278221631072, -0.3521335504882296, 0.5323091855533487],
        [0.022960303104595903, 0.18086109918519844, 1.248029613801601],
    ]
    dihe = _scalar_dihedral_degrees(*pts)
    assert abs(dihe) >= 1.0 and dihe < 0.0

    chem = default_patched_chemical_database()
    ala = next(
        r for r in ResidueTypeSet.from_database(chem).residue_types if r.name == "ALA"
    )
    a, b = ala.atom_to_idx["CB"], ala.atom_to_idx["CA"]
    mc = [ala.atom_to_idx[n] for n in ala.properties.polymer.mainchain_atoms]
    c, d = _mc_inds_for_chiral_mc_atom(ala, mc, mc.index(b))
    ix = [ala.at_to_icoor_ind[a], ala.at_to_icoor_ind[b], c, d]
    orig_coords = ala.ideal_coords
    try:
        coords = np.array(orig_coords, dtype=np.float64)
        coords[ix] = pts
        object.__setattr__(ala, "ideal_coords", coords)
        parents = np.full(ala.n_atoms, b, dtype=np.int32)
        _, _, mapping = create_non_sidechain_fingerprint(
            ala, parents, np.zeros(ala.n_atoms, dtype=np.int32), chem
        )
        assert next(fp for fp, atom in mapping.items() if atom == a).chirality == 2
    finally:
        object.__setattr__(ala, "ideal_coords", orig_coords)
