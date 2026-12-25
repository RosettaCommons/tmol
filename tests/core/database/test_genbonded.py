"""Generic-bonded lookup, canonical ownership and ring membership."""

import time
from types import SimpleNamespace

import attr
import cattr
import numpy as np
import pytest

from tests.data import DATA, data_path
from tmol_core.chemical import Atom
from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.restypes import RefinedResidueType, refined_from_raw
from tmol_core.database.genbonded import (
    GenBondedDatabase,
    GenBondedImproperEntry,
    GenBondedTorsionEntry,
    _BOND_CHAR_COVERED_BINS,
    _bond_btidx,
)
from tmol_core.ligand import load_params_file
from tmol_core.scoring._genbonded_inter import (
    COMPACT_TABLE_MAGIC,
    MAX_COMPACT_END_TYPES,
    MAX_COMPACT_IMPROPER_NEIGHBORS,
    _build_hash_improper_tables,
    _build_hash_torsion_tables,
    build_inter_tables,
)
from tmol_core.scoring.genbonded import GenBondedPreparation, MAX_HIER_DEPTH
from tmol_core.scoring.hash_util import _hash_fun
from . import lysine


@pytest.fixture(scope="module")
def chemistry():
    return default_patched_chemical_database()


@pytest.fixture(scope="module")
def database():
    return GenBondedDatabase.from_file(
        DATA.parents[1] / "database/default/scoring/genbonded.yaml"
    )


@pytest.fixture
def term(chemistry, database):
    return GenBondedPreparation(chemistry, database)


def test_torsion_table_preserves_source_order(database):
    """Insertion order determines collision placement in shared native tables."""
    expected = {}
    for entry in database.torsions:
        expected[entry.atoms] = expected[entry.atoms[::-1]] = None
    assert list(database._torsion_index) == list(expected)
    for bucket in database._torsion_index.values():
        assert len(set(bucket)) == len(bucket)  # A symmetric entry appears once.


GLOBAL_HIERARCHY_HOPS = {
    "CH1": "CS1",
    "CH2": "CS2",
    "CH3": "CS3",
    "CObb": "CDp",
    "CNH2": "CDp",
    "COO": "CDp",
    "Nbb": "Nad",
    "NH2O": "Nad",
    "Npro": "Nad3",
    "Narg": "Ngu2",
    "NtrR": "Ngu1",
    "Oet2": "Oet",
    "Oet3": "Oet",
    "Hapo": "HC",
}

GLOBAL_HIERARCHY_IMPROPER_REACHABILITY = {
    "CH1": (("CDp", "Oal", "CH1", "HC"), ("CDp", "Oal", "CS1", "HC")),
    "CH2": (("CDp", "Oal", "CH2", "HC"), ("CDp", "Oal", "CS2", "HC")),
    "CH3": (("CDp", "Oal", "CH3", "HC"), ("CDp", "Oal", "CS3", "HC")),
    "CObb": (("CObb", "Oal", "CS", "HC"), ("CDp", "Oal", "CS", "HC")),
    "CNH2": (("CNH2", "Oal", "CS", "HC"), ("CDp", "Oal", "CS", "HC")),
    "COO": (("COO", "Oal", "CS", "HC"), ("CDp", "Oal", "CS", "HC")),
    "Nbb": (("Nbb", "CDp", "CS", "HN"), ("Nad", "CDp", "CS", "HN")),
    "NH2O": (("NH2O", "CDp", "CS", "HN"), ("Nad", "CDp", "CS", "HN")),
    "Npro": (("CDp", "Oad", "Npro", "CS"), ("CDp", "Oad", "Nad3", "CS")),
    "Narg": (
        ("CDp", "Narg", "Ngu2", "Ngu2"),
        ("CDp", "Ngu2", "Ngu2", "Ngu2"),
    ),
    "NtrR": (
        ("CDp", "NtrR", "Ngu2", "Ngu2"),
        ("CDp", "Ngu1", "Ngu2", "Ngu2"),
    ),
    "Oet2": (("CDp", "Oal", "CS", "Oet2"), ("CDp", "Oal", "CS", "Oet")),
    "Oet3": (("CDp", "Oal", "CS", "Oet3"), ("CDp", "Oal", "CS", "Oet")),
    "Hapo": (("CDp", "Oal", "CS", "Hapo"), ("CDp", "Oal", "CS", "HC")),
}


@pytest.mark.parametrize("source,target", GLOBAL_HIERARCHY_HOPS.items())
def test_global_hierarchy_hop_is_exact_and_kernel_reachable(
    database, term, source, target
):
    expected = [source, *database.hierarchy_for(target)]
    assert database.hierarchy_for(source) == expected
    assert len(expected) <= MAX_HIER_DEPTH

    indices = term.atom_hierarchy_indices(source)
    decoded = [term._all_type_names[index] if index >= 0 else None for index in indices]
    assert decoded == expected + [None] * (MAX_HIER_DEPTH - len(expected))

    query, selected = GLOBAL_HIERARCHY_IMPROPER_REACHABILITY[source]
    assert database.find_improper_params(*query).atoms == selected


def test_lookup_reference_preserves_canonical_chi_ownership(chemistry, term):
    bt = lysine(chemistry, {"CD": "CS2", "CE": "CS2", "NZ": "Nam"})
    quad = tuple(bt.atom_to_idx[name] for name in ("CG", "CD", "CE", "NZ"))
    # This axis would acquire a nonzero generic torsion if reference types
    # determined ownership, adding to the existing LYS chi4 Dunbrack term.
    entry = term.gen_database.find_torsion_params(
        *(term.get_atom_chem_type(bt, i) for i in quad), 1, False
    )
    assert entry is not None and any((entry.k1, entry.k2, entry.k3, entry.k4))
    assert term.resolve_torsion_params(bt, [quad])[0] == []


@pytest.mark.parametrize("physical_center", ["Nbb", "Nad"])
def test_intra_improper_uses_physical_center_ownership(term, physical_center):
    bt = SimpleNamespace(
        atoms=(
            Atom("N", physical_center, "Nad"),
            Atom("C", "CNH2", "CDp"),
            Atom("CA", "CH2", "CS2"),
            Atom("H", "Hpol", "HN"),
        )
    )
    kept, params = term.resolve_improper_params(bt, [(0, 1, 2, 3)])
    assert kept == ([(0, 1, 2, 3)] if physical_center == "Nad" else [])
    if kept:
        assert params.tolist() == [[80.0, 0.0]]


def test_a_connection_through_a_ring_reaches_the_ring_bond_parameters():
    """A cut through a ring leaves a ring bond, and it must bin as one.

    Generic bonded lookup bins a bond by order *and* ring membership, and the
    two sets are disjoint, so a connection whose ring membership is lost can
    never match a rule written for a ring bond -- it falls through to the
    any-bond rule, which for a CS-CS single bond is a hundredfold stiffer.
    """

    ring_bins = _BOND_CHAR_COVERED_BINS["@"]
    for bond_type in (1, 2, 3, 4):
        assert _bond_btidx(bond_type, True) in ring_bins
        assert _bond_btidx(bond_type, False) not in ring_bins


def test_connection_ring_membership_survives_the_residue_type(chemistry):
    """RefinedResidueType carries the flag the bond bins are built from."""

    base = next(r for r in chemistry.residues if r.name == "ALA")
    assert base.connections, "ALA is expected to carry polymer connections"
    ringed = attr.evolve(
        base,
        connections=tuple(
            attr.evolve(c, in_ring=(i == 0)) for i, c in enumerate(base.connections)
        ),
    )
    refined = cattr.structure(cattr.unstructure(ringed), RefinedResidueType)
    assert [bool(x) for x in refined.connection_bond_in_ring] == [
        i == 0 for i in range(len(base.connections))
    ]
    # And the flag is what the serialized form round-trips, so a prepared
    # ligand's cut through a ring survives being written and read back.
    assert cattr.unstructure(ringed)["connections"][0]["in_ring"] is True


def test_genbonded_parameter_lookups_are_reused(term, monkeypatch):
    calls = {"torsion": 0, "improper": 0}

    def count(kind):
        method = f"find_{kind}_params"
        lookup = getattr(GenBondedDatabase, method)

        def counted(database, *args):
            calls[kind] += 1
            return lookup(database, *args)

        monkeypatch.setattr(GenBondedDatabase, method, counted)

    count("torsion")
    count("improper")
    preparation = load_params_file(
        data_path("protein_ligand_test", "ace.xtal-lig.mmff94.tmol")
    )[0]
    block = refined_from_raw(preparation.residue_type)
    for kind in calls:
        subgraphs = getattr(term, f"find_{kind}_subgraphs")(block.bond_indices)
        resolve = getattr(term, f"resolve_{kind}_params")
        first, params = resolve(block, subgraphs)
        previous = calls.copy()
        again, repeated = resolve(block, subgraphs)
        assert calls[kind] > 0 and calls == previous
        assert first == again
        np.testing.assert_array_equal(params, repeated)


def _decode_compact_torsion(
    table: np.ndarray, t1: int, t2: int, t3: int, t4: int, bond_bin: int
) -> int:
    n_types, n_mid, mid_row, rules_row = (int(table[0, i]) for i in (1, 2, 3, 4))
    if (
        min(t1, t2, t3, t4) < 0
        or max(t1, t2, t3, t4) >= n_types
        or bond_bin < 1
        or bond_bin > 8
    ):
        return -1
    m2, m3 = int(table[1 + t2, 0]), int(table[1 + t3, 0])
    if m2 < 0 or m3 < 0:
        return -1
    slot = (m2 * n_mid + m3) * 8 + (bond_bin - 1)
    entry = int(table[mid_row + slot // 6, slot % 6])
    if entry == -1:
        return -1
    if entry < -1:
        return -(entry + 2)
    m1 = (int(table[1 + t1, 1]) & 0xFFFFFFFF) | (
        (int(table[1 + t1, 2]) & 0xFFFFFFFF) << 32
    )
    m4 = (int(table[1 + t4, 1]) & 0xFFFFFFFF) | (
        (int(table[1 + t4, 2]) & 0xFFFFFFFF) << 32
    )
    start = rules_row + (entry & 0xFFFF)
    n_rows = (entry >> 16) & 0x7FFF
    for r in range(n_rows):
        for c in range(6):
            rule = int(table[start + r, c])
            if rule < 0:
                return -1
            b1 = (rule >> 6) & 63
            b4 = rule & 63
            if ((m1 >> b1) & 1) and ((m4 >> b4) & 1):
                return rule >> 12
    return -1


def _decode_compact_improper(
    table: np.ndarray, tc: int, t1: int, t2: int, t3: int
) -> int:
    n_types, rules_row = int(table[0, 1]), int(table[0, 2])
    if min(tc, t1, t2, t3) < 0 or max(tc, t1, t2, t3) >= n_types:
        return -1
    entry = int(table[1 + tc, 4])
    if entry < 0:
        return -1

    def unpack(row: np.ndarray, idx: int) -> int:
        w = int(row[idx >> 3]) & 0xFFFFFFFF
        return (w >> ((idx & 7) << 2)) & 0xF

    d1, d2, d3 = table[1 + t1], table[1 + t2], table[1 + t3]
    start = rules_row + (entry & 0xFFFF)
    n_rules = (entry >> 16) & 0x7FFF
    best_val, best_key = -1, 1 << 30
    for r in range(n_rules):
        ic, u1, u2, u3, val_idx = (int(x) for x in table[start + r])
        if ic >= (best_key >> 9):
            break
        a1, b1, c1 = unpack(d1, u1), unpack(d2, u1), unpack(d3, u1)
        if (a1 & b1 & c1) == 15:
            continue
        a2, b2, c2 = unpack(d1, u2), unpack(d2, u2), unpack(d3, u2)
        if (a2 & b2 & c2) == 15:
            continue
        a3, b3, c3 = unpack(d1, u3), unpack(d2, u3), unpack(d3, u3)
        if (a3 & b3 & c3) == 15:
            continue
        for i1, i2, i3 in (
            (a1, b2, c3),
            (a1, b3, c2),
            (a2, b1, c3),
            (a2, b3, c1),
            (a3, b1, c2),
            (a3, b2, c1),
        ):
            s = i1 + i2 + i3
            if s < 15:
                key = ((ic + s) << 9) | (ic << 6) | (i1 << 3) | i2
                if key < best_key:
                    best_key = key
                    best_val = val_idx
    return best_val


def _hash_lookup(hash_keys: np.ndarray, key: tuple[int, ...]) -> int:
    size = hash_keys.shape[0]
    key_len = len(key)
    index = _hash_fun(key, size)
    while True:
        if all(int(hash_keys[index, i]) == key[i] for i in range(key_len)):
            return int(hash_keys[index, key_len])
        if int(hash_keys[index, 0]) == -1:
            return -1
        index = (index + 1) % size


def _decode_legacy_improper(
    hash_keys: np.ndarray,
    hc: list[int],
    h1: list[int],
    h2: list[int],
    h3: list[int],
) -> int:
    """Mirror native inter_block_improper_lookup depth-traversal tie-breaking."""
    best_val, best_score = -1, 1000000
    for ic, ac in enumerate(hc):
        for i1, a1 in enumerate(h1):
            for i2, a2 in enumerate(h2):
                for i3, a3 in enumerate(h3):
                    val_idx = _hash_lookup(hash_keys, (ac, a1, a2, a3))
                    score = ic + i1 + i2 + i3
                    if val_idx >= 0 and score < best_score:
                        best_score = score
                        best_val = val_idx
    return best_val


def test_compact_inter_tables_match_database_queries(database, term):
    torsion_keys, torsion_values, improper_keys, improper_values = term.inter_tables()
    assert int(torsion_keys[0, 0]) == COMPACT_TABLE_MAGIC
    assert int(improper_keys[0, 0]) == COMPACT_TABLE_MAGIC
    assert torsion_keys.shape[1] == 6 and torsion_keys.dtype == np.int32
    assert improper_keys.shape[1] == 5 and improper_keys.dtype == np.int32

    names = term._all_type_names
    type_to_idx = term._type_to_idx
    legacy_improper_keys, legacy_improper_values = _build_hash_improper_tables(
        database, type_to_idx
    )
    assert improper_keys.shape[0] <= legacy_improper_keys.shape[0]
    rng = np.random.default_rng(0)

    # Sample torsions across all bond bins (ring + non-ring) and edge cases.
    for _ in range(500):
        quad = tuple(names[int(i)] for i in rng.integers(0, len(names), size=4))
        bond_type = int(rng.integers(1, 5))
        in_ring = bool(rng.integers(0, 2))
        bond_bin = _bond_btidx(bond_type, in_ring)
        expected = database.find_torsion_params(*quad, bond_type, in_ring)
        idx = _decode_compact_torsion(
            torsion_keys, *(type_to_idx[t] for t in quad), bond_bin
        )
        if expected is None:
            assert idx == -1
        else:
            assert idx >= 0
            np.testing.assert_allclose(
                torsion_values[idx], term._torsion_row(expected), atol=1e-6
            )

    assert _decode_compact_torsion(torsion_keys, -1, 0, 0, 0, 1) == -1
    assert _decode_compact_torsion(torsion_keys, 0, 0, 0, 0, 0) == -1

    def hier_indices(atom_type: str) -> list[int]:
        return [type_to_idx[h] for h in database.hierarchy_for(atom_type)]

    # Check all improper reachability queries plus random samples against the
    # native legacy depth-traversal oracle.
    for query, _ in GLOBAL_HIERARCHY_IMPROPER_REACHABILITY.values():
        legacy_idx = _decode_legacy_improper(
            legacy_improper_keys, *(hier_indices(t) for t in query)
        )
        idx = _decode_compact_improper(improper_keys, *(type_to_idx[t] for t in query))
        assert legacy_idx >= 0 and idx >= 0
        np.testing.assert_allclose(
            improper_values[idx, :2],
            legacy_improper_values[legacy_idx, :2],
            atol=1e-6,
        )

    for _ in range(500):
        quad = tuple(names[int(i)] for i in rng.integers(0, len(names), size=4))
        legacy_idx = _decode_legacy_improper(
            legacy_improper_keys, *(hier_indices(t) for t in quad)
        )
        idx = _decode_compact_improper(improper_keys, *(type_to_idx[t] for t in quad))
        if legacy_idx == -1:
            assert idx == -1
        else:
            assert idx >= 0
            np.testing.assert_allclose(
                improper_values[idx, :2],
                legacy_improper_values[legacy_idx, :2],
                atol=1e-6,
            )

    assert _decode_compact_improper(improper_keys, -1, 0, 0, 0) == -1


def test_compact_improper_matches_native_depth_tie_breaker():
    all_names = ["A", "B", "C", "D", "X"]
    type_to_idx = {name: i for i, name in enumerate(all_names)}
    db = GenBondedDatabase(
        atom_hierarchy={
            "C": ["C"],
            "A": ["A", "X"],
            "B": ["B", "X"],
            "D": ["D"],
            "X": ["X"],
        },
        rosetta_typed=frozenset(),
        torsions=(),
        impropers=(
            GenBondedImproperEntry(atoms=("C", "X", "B", "D"), k=5.0, delta=0.0),
            GenBondedImproperEntry(atoms=("C", "A", "X", "D"), k=7.0, delta=0.0),
        ),
        coverage={"A": 1, "B": 1, "C": 1, "D": 1, "X": 3},
        multi_max=2,
    )

    # Python find_improper_params breaks equal-depth ties by source order (k=5),
    # while native legacy and compact lookups both break ties by depth traversal
    # order (ic, i1, i2, i3), selecting (C, A, X, D) -> k=7.
    assert db.find_improper_params("C", "A", "B", "D").k == 5.0

    _, _, compact_keys, compact_vals = build_inter_tables(
        db, type_to_idx, lambda e: (e.k1, e.k2, e.k3, e.k4, 1.0)
    )
    assert int(compact_keys[0, 0]) == COMPACT_TABLE_MAGIC
    legacy_keys, legacy_vals = _build_hash_improper_tables(db, type_to_idx)

    query = ("C", "A", "B", "D")
    hier = [[type_to_idx[h] for h in db.hierarchy_for(t)] for t in query]
    legacy_idx = _decode_legacy_improper(legacy_keys, *hier)
    compact_idx = _decode_compact_improper(
        compact_keys, *(type_to_idx[t] for t in query)
    )
    assert legacy_idx >= 0 and compact_idx >= 0
    assert float(legacy_vals[legacy_idx, 0]) == 7.0
    assert float(compact_vals[compact_idx, 0]) == 7.0


def test_compact_torsion_falls_back_when_max_rank_exceeds_19_bits():
    rule_a = GenBondedTorsionEntry(atoms=("A", "A", "A", "A"), bond="~", k1=1.0)
    rule_b = GenBondedTorsionEntry(atoms=("B", "B", "B", "B"), bond="~", k1=7.5)
    type_to_idx = {"A": 0, "B": 1}

    def row_fn(e):
        return (e.k1, e.k2, e.k3, e.k4, 1.0)

    db_at_limit = GenBondedDatabase(
        atom_hierarchy={"A": ["A"], "B": ["B"]},
        rosetta_typed=frozenset(),
        torsions=(rule_a,) * ((1 << 19) - 1) + (rule_b,),
        impropers=(),
        coverage={"A": 1, "B": 1},
        multi_max=1,
    )
    t_keys_ok, _, _, _ = build_inter_tables(db_at_limit, type_to_idx, row_fn)
    assert int(t_keys_ok[0, 0]) == COMPACT_TABLE_MAGIC

    db_over_limit = GenBondedDatabase(
        atom_hierarchy={"A": ["A"], "B": ["B"]},
        rosetta_typed=frozenset(),
        torsions=(rule_a,) * (1 << 19) + (rule_b,),
        impropers=(),
        coverage={"A": 1, "B": 1},
        multi_max=1,
    )
    t_keys, t_vals, _, _ = build_inter_tables(db_over_limit, type_to_idx, row_fn)
    assert int(t_keys[0, 0]) != COMPACT_TABLE_MAGIC
    idx_b = _hash_lookup(t_keys, (1, 1, 1, 1, 1))
    assert idx_b == (1 << 19)
    np.testing.assert_allclose(t_vals[idx_b], row_fn(rule_b), atol=1e-6)


def test_compact_improper_falls_back_fast_for_sparse_types():
    n_types = 8192
    names = [f"T{i}" for i in range(n_types)]
    type_to_idx = {name: i for i, name in enumerate(names)}
    db = GenBondedDatabase(
        atom_hierarchy={name: [name] for name in names},
        rosetta_typed=frozenset(),
        torsions=(),
        impropers=(
            GenBondedImproperEntry(atoms=("T0", "T1", "T2", "T3"), k=4.5, delta=0.0),
        ),
        coverage={name: 1 for name in names},
        multi_max=1,
    )

    def row_fn(e):
        return (e.k1, e.k2, e.k3, e.k4, 1.0)

    t0 = time.perf_counter()
    _, _, i_keys, i_vals = build_inter_tables(db, type_to_idx, row_fn)
    elapsed = time.perf_counter() - t0
    assert int(i_keys[0, 0]) != COMPACT_TABLE_MAGIC
    assert i_keys.shape == (12, 5)
    assert i_vals.shape == (6, 5)
    assert elapsed < 0.25


def test_compact_torsion_falls_back_fast_for_sparse_mid_pairs():
    n_mid = 512
    mid_names = [f"M{i}" for i in range(n_mid)]
    all_names = ["E", *mid_names]
    type_to_idx = {name: i for i, name in enumerate(all_names)}
    db = GenBondedDatabase(
        atom_hierarchy={name: [name] for name in all_names},
        rosetta_typed=frozenset(),
        torsions=tuple(
            GenBondedTorsionEntry(
                atoms=("E", name, name, "E"), bond="-", k1=float(i + 1)
            )
            for i, name in enumerate(mid_names)
        ),
        impropers=(),
        coverage={name: 1 for name in all_names},
        multi_max=len(all_names) // 2,
    )

    def row_fn(e):
        return (e.k1, e.k2, e.k3, e.k4, 1.0)

    t0 = time.perf_counter()
    t_keys, t_vals, _, _ = build_inter_tables(db, type_to_idx, row_fn)
    elapsed = time.perf_counter() - t0

    assert int(t_keys[0, 0]) != COMPACT_TABLE_MAGIC
    assert elapsed < 0.05

    ranked = sorted(
        {(p, e) for b in db._torsion_index.values() for p, _, e in b},
        key=lambda r: r[0],
    )
    ranks = {}
    for rank, (_, entry) in enumerate(ranked):
        ranks.setdefault(entry, rank)
    legacy_t_keys, _ = _build_hash_torsion_tables(
        db, type_to_idx, ranked, ranks, t_vals
    )
    assert t_keys.shape[0] <= legacy_t_keys.shape[0]
    m_idx = type_to_idx["M42"]
    hit = _hash_lookup(t_keys, (0, m_idx, m_idx, 0, 1))
    assert hit >= 0 and float(t_vals[hit, 0]) == 43.0


def test_compact_inter_tables_fall_back_when_limits_exceeded():
    n_tors = MAX_COMPACT_END_TYPES + 1
    n_imp = MAX_COMPACT_IMPROPER_NEIGHBORS + 1
    tors_names = [f"T{i}" for i in range(n_tors)]
    imp_names = [f"I{i}" for i in range(n_imp)]
    all_names = tors_names + imp_names
    type_to_idx = {name: i for i, name in enumerate(all_names)}
    db = GenBondedDatabase(
        atom_hierarchy={name: [name] for name in all_names},
        rosetta_typed=frozenset(),
        torsions=tuple(
            GenBondedTorsionEntry(
                atoms=(name, "T0", "T0", name),
                bond="-",
                k1=1.0,
            )
            for name in tors_names
        ),
        impropers=tuple(
            GenBondedImproperEntry(atoms=("I0", name, "I0", "I0"), k=10.0, delta=0.0)
            for name in imp_names
        ),
        coverage={name: 1 for name in all_names},
        multi_max=len(all_names) // 2,
    )

    def row_fn(e):
        return (e.k1, e.k2, e.k3, e.k4, 1.0)

    t_keys, t_vals, i_keys, i_vals = build_inter_tables(db, type_to_idx, row_fn)
    assert int(t_keys[0, 0]) != COMPACT_TABLE_MAGIC
    assert int(i_keys[0, 0]) != COMPACT_TABLE_MAGIC
    assert t_keys.shape[1] == 6 and i_keys.shape[1] == 5

    # Verify fallback matches direct hash builders identically.
    exp_i_keys, exp_i_vals = _build_hash_improper_tables(db, type_to_idx)
    np.testing.assert_array_equal(i_keys, exp_i_keys)
    np.testing.assert_array_equal(i_vals, exp_i_vals)

    ranked = sorted(
        {(p, e) for b in db._torsion_index.values() for p, _, e in b},
        key=lambda r: r[0],
    )
    ranks = {}
    for rank, (_, entry) in enumerate(ranked):
        ranks.setdefault(entry, rank)
    exp_t_keys, exp_t_vals = _build_hash_torsion_tables(
        db, type_to_idx, ranked, ranks, t_vals
    )
    np.testing.assert_array_equal(t_keys, exp_t_keys)
    np.testing.assert_array_equal(t_vals, exp_t_vals)
