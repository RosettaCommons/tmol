"""Regression invariants for cold scoring setup and icoor geometry."""

from __future__ import annotations

import math

import numpy as np

from tmol_core.chemical.icoor_tree import (
    _icoor_geometry_from_coords,
    _signed_dihedral_angle,
    _vertex_angle,
)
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
    bts = tuple(ResidueTypeSet.from_database(db.chemical).residue_types[:24])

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
    np.testing.assert_array_equal(
        packed_fast.cartbonded_subgraph_param_indices,
        packed_ref.cartbonded_subgraph_param_indices,
    )
    np.testing.assert_array_equal(
        packed_fast.cartbonded_params_hash_keys,
        packed_ref.cartbonded_params_hash_keys,
    )
    np.testing.assert_array_equal(
        packed_fast.cartbonded_params_hash_values,
        packed_ref.cartbonded_params_hash_values,
    )

    gprep = GenBondedPreparation(db.chemical, db.scoring.genbonded, db.scoring.dun)
    g_packed = gprep.prepare_packed(bts, max_n_conn=4)
    assert g_packed.atom_type_hierarchy.shape[0] == len(bts)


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
