"""Regression invariants for cold scoring setup and icoor geometry."""

from __future__ import annotations

import math

import numpy as np

from tmol_core.chemical.icoor_tree import (
    _icoor_geometry_from_coords,
    _signed_dihedral_angle,
    _vertex_angle,
)
from tmol_core.chemical.ideal_coords import _place_atom
from tmol_core.chemical.restypes import ResidueTypeSet
from tmol_core.database.mirrored_dunbrack import _PENDING_MIRRORS
from tmol_core.scoring.cartbonded import CartBondedPreparation
from tmol_core.scoring.dunbrack import (
    _libraries,
    _library_nchi,
    prepare_dunbrack_lookup,
)
from tmol_core.scoring.genbonded import GenBondedPreparation, _dunbrack_lookup_and_nchi


def _load_default_param_db():
    try:
        from tmol.database import ParameterDatabase

        return ParameterDatabase.get_default()
    except ImportError:
        from tmol_jax.database import ParameterDatabase

        return ParameterDatabase.get_default()


def test_genbonded_dunbrack_lookup_avoids_eager_mirror_materialization():
    from tmol_core.database.library_records import DunMappingParams
    from tmol_core.database.mirrored_dunbrack import _with_mirrored_libraries
    from tmol_core.database.numpy_libraries import (
        DunbrackRotamerLibrary,
        RotamericAADunbrackLibrary,
        RotamericDataForAA,
    )

    rot = np.ones((2, 3), dtype=np.int32)
    probs = np.ones((2, 2), dtype=np.float32)
    stats = np.zeros((2, 2, 3), dtype=np.float32)
    bb_start = np.array([-180.0], dtype=np.float32)
    bb_step = np.array([180.0], dtype=np.float32)
    data = RotamericDataForAA(
        rot, probs, stats, stats, np.ones(3, dtype=np.int32), bb_start, bb_step, rot[:0]
    )
    base = DunbrackRotamerLibrary(
        (DunMappingParams("a", "ALA"),),
        (RotamericAADunbrackLibrary("a", data),),
    )
    dun = _with_mirrored_libraries(base, {"ALA": "DALA"})
    assert id(dun) in _PENDING_MIRRORS

    lookup_fast, nchi_fast = _dunbrack_lookup_and_nchi(dun)
    assert id(dun) in _PENDING_MIRRORS
    lookup_ref = prepare_dunbrack_lookup(dun)
    nchi_ref = _library_nchi(_libraries(dun))
    assert lookup_fast == lookup_ref
    np.testing.assert_array_equal(nchi_fast, nchi_ref)


def test_cartbonded_and_genbonded_cold_prep_match_reference_paths():
    db = _load_default_param_db()
    all_bts = tuple(ResidueTypeSet.from_database(db.chemical).residue_types)
    bts = all_bts[:24] + all_bts[-12:]

    cprep = CartBondedPreparation(
        db.scoring.cartbonded, db.scoring.genbonded.rosetta_typed
    )
    packed_fast = cprep.prepare_packed(bts)

    class _FallbackCart(CartBondedPreparation):
        def _padded_param_key(self, key):
            return super()._padded_param_key(key)

    packed_ref = _FallbackCart(
        db.scoring.cartbonded, db.scoring.genbonded.rosetta_typed
    ).prepare_packed(bts)
    for name in (
        k
        for k in dir(packed_fast)
        if not k.startswith("_") and not callable(getattr(packed_fast, k))
    ):
        va, vb = getattr(packed_fast, name), getattr(packed_ref, name)
        if isinstance(va, np.ndarray):
            assert va.dtype == vb.dtype and va.shape == vb.shape
            np.testing.assert_array_equal(va, vb)
        else:
            assert va == vb

    gprep = GenBondedPreparation(db.chemical, db.scoring.genbonded, db.scoring.dun)
    g_fast = gprep.prepare_packed(bts, max_n_conn=4)

    class _FallbackGen(GenBondedPreparation):
        def prepare_block(self, block_type):
            return super().prepare_block(block_type)

    g_ref = _FallbackGen(
        db.chemical, db.scoring.genbonded, db.scoring.dun
    ).prepare_packed(bts, max_n_conn=4)
    for name in (
        k
        for k in dir(g_fast)
        if not k.startswith("_") and not callable(getattr(g_fast, k))
    ):
        va, vb = getattr(g_fast, name), getattr(g_ref, name)
        if isinstance(va, np.ndarray):
            assert va.dtype == vb.dtype and va.shape == vb.shape
            np.testing.assert_array_equal(va, vb)
        else:
            assert va == vb


def test_cartbonded_16bit_id_packing_falls_back_on_sparse_large_ids(monkeypatch):
    """Sparse atom IDs >= 65535 must bypass 16-bit packing so IDs never wrap/collide."""
    db = _load_default_param_db()
    bts = tuple(ResidueTypeSet.from_database(db.chemical).residue_types[:2])

    class _SparseIDCart(CartBondedPreparation):
        def _reference_params(self, packed_block_types, atom_id_index, named_params):
            atom_wildcard_ids, atom_cross_ids = super()._reference_params(
                packed_block_types, atom_id_index, named_params
            )
            # Inject a sparse ID >= 65535 that would collide with 0 mod 65536.
            first_key = next(iter(atom_id_index))
            atom_id_index[first_key] = 65536
            atom_wildcard_ids = atom_wildcard_ids.copy()
            atom_wildcard_ids[atom_wildcard_ids == 0] = 65536
            return atom_wildcard_ids, atom_cross_ids

    c_guard = _SparseIDCart(db.scoring.cartbonded, db.scoring.genbonded.rosetta_typed)
    monkeypatch.setattr(c_guard, "_uses_default_preparation", lambda: True)
    monkeypatch.setattr(
        c_guard,
        "_resolve_fast_subgraph_param_indices",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("16-bit fast path must be bypassed for ID >= 65535")
        ),
    )
    p_guard = c_guard.prepare_packed(bts)

    c_ref = _SparseIDCart(db.scoring.cartbonded, db.scoring.genbonded.rosetta_typed)
    p_ref = c_ref.prepare_packed(bts)
    np.testing.assert_array_equal(
        p_guard.cartbonded_subgraph_param_indices,
        p_ref.cartbonded_subgraph_param_indices,
    )


def test_icoor_geometry_matches_numpy_reference_including_edge_cases():
    # Coincident atoms keep the pi/2 placeholder; linear bonds yield pi.
    assert (
        _vertex_angle([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]) == math.pi / 2
    )
    assert math.isclose(
        _vertex_angle([-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        math.pi,
        abs_tol=1e-12,
    )

    # Collinear reference chain: degenerate normal must yield phi == 0.0 (never -pi from -0.0).
    collinear = np.array(
        [[0.0, -2.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0], [-1.0, -1.0, 1.0]],
        dtype=np.float64,
    )
    assert (
        _signed_dihedral_angle(collinear[3], collinear[2], collinear[1], collinear[0])
        == 0.0
    )
    geom_col = _icoor_geometry_from_coords(
        collinear,
        [0, 1, 2, 3],
        {0: 0, 1: 0, 2: 1, 3: 2},
        {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (1, 0)},
    )
    assert geom_col[3, 2] == 0.0
    # _place_atom reconstruction parity against the exact NumPy reference dihedral.
    p_rebuilt = _place_atom(
        collinear[0].astype(np.float32),
        collinear[1].astype(np.float32),
        collinear[2].astype(np.float32),
        float(geom_col[3, 2]),
        float(geom_col[3, 1]),
        float(geom_col[3, 0]),
    )
    b1, b2, b3 = (
        collinear[2] - collinear[3],
        collinear[1] - collinear[2],
        collinear[0] - collinear[1],
    )
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    n1 = n1 / (np.linalg.norm(n1) + 1e-12)
    n2 = n2 / (np.linalg.norm(n2) + 1e-12)
    m1 = np.cross(n1, b2 / (np.linalg.norm(b2) + 1e-12))
    ref_phi = -float(np.arctan2(float(np.dot(m1, n2)), float(np.dot(n1, n2))))
    p_ref = _place_atom(
        collinear[0].astype(np.float32),
        collinear[1].astype(np.float32),
        collinear[2].astype(np.float32),
        ref_phi,
        float(geom_col[3, 1]),
        float(geom_col[3, 0]),
    )
    np.testing.assert_allclose(p_rebuilt, p_ref, atol=1e-6)

    rng = np.random.default_rng(123)
    coords = rng.normal(size=(40, 3))
    order = list(range(40))
    parent = {i: max(0, i - 1) for i in range(40)}
    gp = {i: (max(0, i - 2), max(0, i - 3)) for i in range(40)}
    got = _icoor_geometry_from_coords(coords, order, parent, gp)

    for pos, idx in enumerate(order):
        a, b = coords[idx], coords[parent[idx]]
        c, d = coords[gp[idx][0]], coords[gp[idx][1]]
        if pos >= 1:
            assert math.isclose(
                got[pos, 0], float(np.linalg.norm(a - b)), abs_tol=1e-12
            )
        if pos >= 2:
            ba, bc = a - b, c - b
            ref_ang = math.atan2(
                float(np.linalg.norm(np.cross(ba, bc))), float(np.dot(ba, bc))
            )
            assert math.isclose(got[pos, 1], math.pi - ref_ang, abs_tol=1e-12)
        if pos >= 3:
            b1, b2, b3 = b - a, c - b, d - c
            n1 = np.cross(b1, b2)
            n2 = np.cross(b2, b3)
            n1 = n1 / (np.linalg.norm(n1) + 1e-12)
            n2 = n2 / (np.linalg.norm(n2) + 1e-12)
            m1 = np.cross(n1, b2 / (np.linalg.norm(b2) + 1e-12))
            ref_dih = float(np.arctan2(float(np.dot(m1, n2)), float(np.dot(n1, n2))))
            assert math.isclose(
                _signed_dihedral_angle(a, b, c, d), ref_dih, abs_tol=1e-12
            )
            assert math.isclose(got[pos, 2], -ref_dih, abs_tol=1e-12)
            rebuilt = _place_atom(
                d.astype(np.float32),
                c.astype(np.float32),
                b.astype(np.float32),
                float(got[pos, 2]),
                float(got[pos, 1]),
                float(got[pos, 0]),
            )
            np.testing.assert_allclose(rebuilt, a.astype(np.float32), atol=1e-4)
