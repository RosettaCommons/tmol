"""Regression invariants for cold scoring setup and icoor geometry."""

from __future__ import annotations

import math

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from tmol_core.chemical.icoor_tree import (
    _icoor_geometry_from_coords,
    _signed_dihedral_angle,
    _vertex_angle,
)
from tmol_core.chemical.ideal_coords import _place_atom
from tmol_core.chemical.restypes import ResidueTypeSet
from tmol_core.database.library_records import DunMappingParams
from tmol_core.database.mirrored_dunbrack import (
    _PENDING_MIRRORS,
    _with_mirrored_libraries,
)
from tmol_core.database.numpy_libraries import (
    DunbrackRotamerLibrary,
    RotamericAADunbrackLibrary,
    RotamericDataForAA,
)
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


def _assert_packed_equal(actual, expected) -> None:
    for name in dir(actual):
        if name.startswith("_") or callable(getattr(actual, name)):
            continue
        va, vb = getattr(actual, name), getattr(expected, name)
        if isinstance(va, np.ndarray):
            assert va.dtype == vb.dtype and va.shape == vb.shape
            assert_array_equal(va, vb)
        else:
            assert va == vb


def _ref_dihedral(a, b, c, d) -> float:
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    n1, n2 = n1 / (np.linalg.norm(n1) + 1e-12), n2 / (np.linalg.norm(n2) + 1e-12)
    m1 = np.cross(n1, b2 / (np.linalg.norm(b2) + 1e-12))
    return float(np.arctan2(float(np.dot(m1, n2)), float(np.dot(n1, n2))))


def _place(d, c, b, phi, theta, r):
    f32 = np.float32
    return _place_atom(
        d.astype(f32), c.astype(f32), b.astype(f32), float(phi), float(theta), float(r)
    )


def _chain_icoor(coords: np.ndarray):
    n = len(coords)
    order = list(range(n))
    parent = {i: max(0, i - 1) for i in order}
    gp = {i: (max(0, i - 2), max(0, i - 3)) for i in order}
    return order, parent, gp, _icoor_geometry_from_coords(coords, order, parent, gp)


def test_genbonded_dunbrack_lookup_avoids_eager_mirror_materialization():
    f32, i32 = np.float32, np.int32
    rot, stats = np.ones((2, 3), dtype=i32), np.zeros((2, 2, 3), dtype=f32)
    data = RotamericDataForAA(
        rot,
        np.ones((2, 2), dtype=f32),
        stats,
        stats,
        np.ones(3, dtype=i32),
        np.array([-180.0], dtype=f32),
        np.array([180.0], dtype=f32),
        rot[:0],
    )
    base = DunbrackRotamerLibrary(
        (DunMappingParams("a", "ALA"),), (RotamericAADunbrackLibrary("a", data),)
    )
    dun = _with_mirrored_libraries(base, {"ALA": "DALA"})
    assert id(dun) in _PENDING_MIRRORS
    lookup_fast, nchi_fast = _dunbrack_lookup_and_nchi(dun)
    assert id(dun) in _PENDING_MIRRORS
    assert lookup_fast == prepare_dunbrack_lookup(dun)
    assert_array_equal(nchi_fast, _library_nchi(_libraries(dun)))


def test_cartbonded_and_genbonded_cold_prep_match_reference_paths():
    db = _load_default_param_db()
    all_bts = tuple(ResidueTypeSet.from_database(db.chemical).residue_types)
    bts = all_bts[:24] + all_bts[-12:]

    class _FallbackCart(CartBondedPreparation):
        def _padded_param_key(self, key):
            return super()._padded_param_key(key)

    class _FallbackGen(GenBondedPreparation):
        def prepare_block(self, block_type):
            return super().prepare_block(block_type)

    c_args = (db.scoring.cartbonded, db.scoring.genbonded.rosetta_typed)
    _assert_packed_equal(
        CartBondedPreparation(*c_args).prepare_packed(bts),
        _FallbackCart(*c_args).prepare_packed(bts),
    )
    g_args = (db.chemical, db.scoring.genbonded, db.scoring.dun)
    _assert_packed_equal(
        GenBondedPreparation(*g_args).prepare_packed(bts, max_n_conn=4),
        _FallbackGen(*g_args).prepare_packed(bts, max_n_conn=4),
    )


def test_cartbonded_16bit_id_packing_falls_back_on_sparse_large_ids(monkeypatch):
    """Sparse atom IDs >= 65535 must bypass 16-bit packing so IDs never wrap/collide."""
    db = _load_default_param_db()
    bts = tuple(ResidueTypeSet.from_database(db.chemical).residue_types[:2])

    class _SparseIDCart(CartBondedPreparation):
        def _reference_params(self, packed_block_types, atom_id_index, named_params):
            atom_wildcard_ids, atom_cross_ids = super()._reference_params(
                packed_block_types, atom_id_index, named_params
            )
            atom_id_index[next(iter(atom_id_index))] = 65536
            atom_wildcard_ids = atom_wildcard_ids.copy()
            atom_wildcard_ids[atom_wildcard_ids == 0] = 65536
            return atom_wildcard_ids, atom_cross_ids

    def _fail(*a, **k):
        raise AssertionError("16-bit fast path must be bypassed for ID >= 65535")

    c_args = (db.scoring.cartbonded, db.scoring.genbonded.rosetta_typed)
    c_guard = _SparseIDCart(*c_args)
    monkeypatch.setattr(c_guard, "_uses_default_preparation", lambda: True)
    monkeypatch.setattr(c_guard, "_resolve_fast_subgraph_param_indices", _fail)
    p_guard = c_guard.prepare_packed(bts)
    p_ref = _SparseIDCart(*c_args).prepare_packed(bts)
    assert_array_equal(
        p_guard.cartbonded_subgraph_param_indices,
        p_ref.cartbonded_subgraph_param_indices,
    )


def test_icoor_geometry_matches_numpy_reference_including_edge_cases():
    assert _vertex_angle([0.0] * 3, [0.0] * 3, [0.0] * 3) == math.pi / 2
    assert math.isclose(
        _vertex_angle([-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        math.pi,
        abs_tol=1e-12,
    )

    col = np.array(
        [[0.0, -2.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0], [-1.0, -1.0, 1.0]],
        dtype=np.float64,
    )
    assert _signed_dihedral_angle(col[3], col[2], col[1], col[0]) == 0.0
    _, _, _, geom_col = _chain_icoor(col)
    assert geom_col[3, 2] == 0.0
    ref_phi = -_ref_dihedral(col[3], col[2], col[1], col[0])
    assert_allclose(
        _place(*col[:3], geom_col[3, 2], geom_col[3, 1], geom_col[3, 0]),
        _place(*col[:3], ref_phi, geom_col[3, 1], geom_col[3, 0]),
        atol=1e-6,
    )

    coords = np.random.default_rng(123).normal(size=(40, 3))
    order, parent, gp, got = _chain_icoor(coords)
    for pos, idx in enumerate(order):
        a, b = coords[idx], coords[parent[idx]]
        c, d = coords[gp[idx][0]], coords[gp[idx][1]]
        if pos >= 1:
            assert math.isclose(
                got[pos, 0], float(np.linalg.norm(a - b)), abs_tol=1e-12
            )
        if pos >= 2:
            ba, bc = a - b, c - b
            ang = math.atan2(
                float(np.linalg.norm(np.cross(ba, bc))), float(np.dot(ba, bc))
            )
            assert math.isclose(got[pos, 1], math.pi - ang, abs_tol=1e-12)
        if pos >= 3:
            ref_dih = _ref_dihedral(a, b, c, d)
            assert math.isclose(
                _signed_dihedral_angle(a, b, c, d), ref_dih, abs_tol=1e-12
            )
            assert math.isclose(got[pos, 2], -ref_dih, abs_tol=1e-12)
            rebuilt = _place(d, c, b, got[pos, 2], got[pos, 1], got[pos, 0])
            assert_allclose(rebuilt, a.astype(np.float32), atol=1e-4)
