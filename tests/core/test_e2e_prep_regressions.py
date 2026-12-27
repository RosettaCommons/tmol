"""Regression tests for CPU preprocessing, caching, and tensor-record edge cases."""

import copy
from dataclasses import dataclass
import gc
from types import SimpleNamespace
import weakref

import attr

import biotite.structure as struc
import numpy as np
import pytest
import zstandard

from tests.data import DATA
from tmol_core.chemical.default import (
    default_canonical_ordering,
    default_patched_chemical_database,
)
from tmol_core.chemical.restypes import refined_from_raw
from tmol_core.database.cartbonded import CartBondedDatabase
from tmol_core.chemical.icoor_tree import _build_atom_tree, _icoor_geometry_from_coords
from tmol_core.chemical.ideal_coords import _build_coords_from_icoors
from tmol_core.database.genbonded import GenBondedDatabase
from tmol_core.io import methyl_branches, protonation, structure_context
from tmol_core.scoring import cartbonded, genbonded, tensor_energy


def test_inline_plan_numpy_mutation_rejected():
    pytest.importorskip("tmol.score")
    import tmol
    from tmol.score import EnergyTensorPlan

    pose = tmol.extended_pose_stack_from_sequences("AAA", device="cpu")
    sfxn = tmol.ScoreFunction(tmol.ParameterDatabase.get_default(), device="cpu")
    sfxn.set_weight(tmol.ScoreType.ref, 1.0)
    plan = EnergyTensorPlan.from_pose(pose, scorer=sfxn, optimize_hydrogens=False)
    moved = plan.to("cpu")
    table_key = plan._state["scoring"]["weights"][1]
    plan._state["inline_tables"][table_key].detach().numpy().fill(0)

    for candidate in (plan, moved):
        with pytest.raises(ValueError, match="Corrupt shared scoring tensor"):
            candidate.bind()


@pytest.mark.parametrize(
    "xy",
    [
        [
            (0.0, 0.0),
            (1.5, 0.0),
            (2.0, 0.8660254),
            (2.5, 1.7320508),
            (3.3660254, 1.2320508),
        ],
        [(0.0, 0.0), (1.5, 0.0), (0.75, 1.375), (0.0, 2.75), (-1.375, 2.0)],
    ],
    ids=["collinear-positive-slope", "collinear-negative-slope"],
)
def test_collinear_five_atom_icoor_chain_matches_input(xy):
    order, parent, grand_parents = _build_atom_tree(
        5, [(0, 1), (1, 2), (2, 3), (3, 4)], [True] * 5, 0
    )
    ancestors = np.array([(parent[i], *grand_parents[i]) for i in order])
    ref = np.array([(x, y, 0.0) for x, y in xy], dtype=np.float32)
    geom = _icoor_geometry_from_coords(ref, order, parent, grand_parents)[:, ::-1]
    rebuilt = _build_coords_from_icoors(ancestors, geom)
    np.testing.assert_allclose(rebuilt, ref, atol=1e-6)


@pytest.mark.parametrize(
    "transform",
    [
        lambda frame, c: frame[:-1],
        lambda frame, c: frame + b"X",
        lambda frame, c: frame + c(b""),
        lambda frame, c: frame + c(b"")[:2],
    ],
    ids=["truncated", "trailing-byte", "extra-empty-frame", "partial-next-frame"],
)
def test_streaming_zstd_record_rejects_trailing_and_truncated_bytes(
    tmp_path, transform
):
    raw = tensor_energy.encode_tensor_record({"x": np.arange(10, dtype=np.int32)})
    compress = zstandard.ZstdCompressor().compress
    valid_frame = compress(raw)
    path = tmp_path / "record.bin"

    path.write_bytes(valid_frame)
    decoded, _ = tensor_energy.read_record_numpy(path)
    np.testing.assert_array_equal(decoded["x"], np.arange(10, dtype=np.int32))

    path.write_bytes(transform(valid_frame, compress))
    with pytest.raises(ValueError):
        tensor_energy.read_record_numpy(path)


def test_same_owner_database_edits_invalidate_caches():
    co = copy.copy(default_canonical_ordering())
    db = copy.copy(default_patched_chemical_database())
    ala_idx = co.restype_index("ALA")
    res_types = np.array([ala_idx])

    before_variant = protonation.variant_atoms(co, db, res_types)
    before_metals = structure_context._metal_atom_names(db)
    assert len(before_metals) > 0

    db.residues = tuple(
        r for r in db.residues if r.io_equiv_class != "ALA" and not r.metal_sites
    )
    after_variant = protonation.variant_atoms(co, db, res_types)
    after_metals = structure_context._metal_atom_names(db)
    assert after_variant != before_variant
    assert after_metals == {}

    co0 = default_canonical_ordering()
    db_fresh = default_patched_chemical_database()
    index = copy.deepcopy(co0.restypes_atom_index_mapping)
    co_mut = attr.evolve(co0, restypes_atom_index_mapping=index)
    query = np.array([co_mut.restype_index("ALA")])
    before_mut = protonation.variant_atoms(co_mut, db_fresh, query)
    ala_map = index["ALA"]
    ala_map["N"], ala_map["CA"] = ala_map["CA"], ala_map["N"]
    after_mut = protonation.variant_atoms(co_mut, db_fresh, query)
    assert after_mut[2][int(query[0])][ala_map["H"]] == ala_map["N"]
    assert after_mut[2] != before_mut[2]
    assert after_mut[3] != before_mut[3]

    # In-place RawResidueType mutations must immediately reflect in protonation
    # and metal lookup without stale caching.
    from tmol_core.chemical.patching import _validate_raw_residue
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    raws = tuple(
        copy.copy(r) for r in db_fresh.residues if r.name in ("TYR", "TYR_DEP")
    )
    tyr_db = attr.evolve(db_fresh, residues=raws)
    tyr_co = CanonicalOrdering.from_chemdb(tyr_db)

    def _choose_tyr(chemdb, ordering):
        idx_map = ordering.restypes_atom_index_mapping["TYR"]
        rt = np.array([[ordering.restype_index("TYR")]])
        present = np.zeros((1, 1, ordering.max_n_canonical_atoms), bool)
        present[0, 0, [idx_map[a.name] for a in raws[0].atoms if a.name != "HH"]] = True
        return protonation.select_protonation_variants_host(
            ordering, chemdb, rt, np.zeros_like(rt), present
        ).item()

    assert _choose_tyr(tyr_db, tyr_co) == 4
    dep = next(r for r in raws if r.name == "TYR_DEP")
    dep.io_equiv_class = dep.name3 = "TYD"
    for r in raws:
        _validate_raw_residue(r)
    fresh_tyr_db = attr.evolve(tyr_db)
    tyr_co2 = CanonicalOrdering.from_chemdb(fresh_tyr_db)
    assert _choose_tyr(tyr_db, tyr_co2) == _choose_tyr(fresh_tyr_db, tyr_co2) == 0

    metal_raw = copy.copy(next(r for r in db_fresh.residues if r.metal_sites))
    orig_cls = metal_raw.io_equiv_class
    metal_db = attr.evolve(db_fresh, residues=(metal_raw,))
    assert orig_cls in structure_context._metal_atom_names(metal_db)
    metal_raw.io_equiv_class = "ZZZ"
    renamed_metals = structure_context._metal_atom_names(metal_db)
    assert "ZZZ" in renamed_metals and orig_cls not in renamed_metals

    import attrs

    raw_gen = GenBondedDatabase.from_file(
        DATA.parents[1] / "database/default/scoring/genbonded.yaml"
    )
    gen_db = attrs.evolve(
        raw_gen,
        atom_hierarchy={k: list(v) for k, v in raw_gen.atom_hierarchy.items()},
    )
    prep = genbonded.GenBondedPreparation(db_fresh, gen_db)
    before_hier = prep.atom_hierarchy_indices("CS")
    gen_db.atom_hierarchy["CS"] = ["CS"]
    after_hier = prep.atom_hierarchy_indices("CS")
    assert after_hier != before_hier
    assert after_hier[1:] == [-1] * (len(after_hier) - 1)


def test_cartbonded_reordered_palettes_remap_cached_matches():
    db = CartBondedDatabase.from_file(
        DATA.parents[1] / "database/default/scoring/cartbonded.yaml"
    )
    prep = cartbonded.CartBondedPreparation(db, ())
    blocks = [
        refined_from_raw(r)
        for r in default_patched_chemical_database().residues
        if r.name in {"ALA", "GLY"}
    ]
    assert len(blocks) == 2
    for palette in (blocks, blocks[::-1]):
        fast = prep.prepare_packed(palette)
        reference = prep.prepare_packed(
            palette, [prep.prepare_block(bt) for bt in palette]
        )
        np.testing.assert_array_equal(
            fast.cartbonded_subgraph_param_indices,
            reference.cartbonded_subgraph_param_indices,
        )


def test_cartbonded_param_field_inspection_handles_dynamic_records():
    two_atom = SimpleNamespace(atm1="A", atm2="B", x0=1.0, K=1.0, type=0)
    three_atom = SimpleNamespace(atm1="A", atm2="B", atm3="C", x0=1.0, K=1.0, type=1)
    assert cartbonded.CartBondedPreparation.get_formatted_atoms_and_params(
        None, two_atom
    ) == (["A", "B"], [0, 1.0, 1.0])
    assert cartbonded.CartBondedPreparation.get_formatted_atoms_and_params(
        None, three_atom
    ) == (["A", "B", "C"], [1, 1.0, 1.0])

    @dataclass
    class Record:
        atm1: str = "A"
        atm2: str = "B"

    rec_a, rec_b = Record(), Record()
    rec_b.atm3 = "C"
    assert cartbonded.CartBondedPreparation.get_formatted_atoms_and_params(None, rec_a)[
        0
    ] == ["A", "B"]
    assert cartbonded.CartBondedPreparation.get_formatted_atoms_and_params(None, rec_b)[
        0
    ] == ["A", "B", "C"]

    class SlottedRecord:
        __slots__ = ("atm1", "atm2", "atm3")

        def __init__(self, atm3=None):
            self.atm1 = "A"
            self.atm2 = "B"
            if atm3 is not None:
                self.atm3 = atm3

    assert cartbonded.CartBondedPreparation.get_formatted_atoms_and_params(
        None, SlottedRecord()
    )[0] == ["A", "B"]
    assert cartbonded.CartBondedPreparation.get_formatted_atoms_and_params(
        None, SlottedRecord("C")
    )[0] == ["A", "B", "C"]

    temp_cls = type("TempLengthGroup", (), {"atm1": "A", "atm2": "B"})
    cls_ref = weakref.ref(temp_cls)
    cartbonded.CartBondedPreparation.get_formatted_atoms_and_params(None, temp_cls())
    del temp_cls
    gc.collect()
    assert cls_ref() is None


def test_methyl_source_equivalence_bonded_val_chain():
    n = 256
    arr = struc.AtomArray(7 * n)
    arr.res_name = np.full(7 * n, "VAL")
    arr.atom_name = np.tile(["N", "CA", "C", "O", "CB", "CG1", "CG2"], n)
    arr.element = np.tile(["N", "C", "C", "O", "C", "C", "C"], n)
    arr.res_id = np.repeat(np.arange(n), 7)
    edges = np.array([[0, 1], [1, 2], [2, 3], [1, 4], [4, 5], [4, 6]])
    edges = (np.arange(n)[:, None, None] * 7 + edges).reshape(-1, 2)
    peptide = np.stack((np.arange(n - 1) * 7 + 2, np.arange(1, n) * 7), axis=-1)
    edges = np.concatenate((edges, peptide))
    arr.bonds = struc.BondList(
        7 * n, np.column_stack((edges, np.ones(len(edges), int)))
    )

    out = methyl_branches.annotate_methyl_source_equivalence(arr)
    assert bool(out.get_annotation(methyl_branches._SOURCE_EQUIVALENT).all())


def test_scoring_cleanup_bit_exact_and_cache_regressions():
    import math

    from tmol_core.scoring import _cached_or_build, _cached_or_build_many, dunbrack
    from tmol_core.weak_identity_cache import WeakIdentityLRU

    # 1. Dunbrack semirot periodicity preserves exact (deg * pi) / 180 float32 ULP order.
    sample_libs = tuple(
        SimpleNamespace(non_rot_chi_start=s, non_rot_chi_step=st, non_rot_chi_period=p)
        for s, st, p in (
            (-180.0, 10.0, 360.0),
            (-120.0, 15.0, 180.0),
            (-60.0, 5.0, 120.0),
            (-90.0, 20.0, 180.0),
        )
    )
    fake_db = SimpleNamespace(semi_rotameric_libraries=sample_libs)
    bb_start = np.zeros((len(sample_libs), 2), dtype=np.float32)
    bb_step = np.full((len(sample_libs), 2), 10.0, dtype=np.float32)
    start, step, period = dunbrack._DunbrackBuilder(
        lambda x: x
    )._create_semirot_periodicity(fake_db, bb_start, bb_step)
    for got, attr_name in (
        (start, "non_rot_chi_start"),
        (step, "non_rot_chi_step"),
        (period, "non_rot_chi_period"),
    ):
        expected = (
            np.asarray([getattr(x, attr_name) for x in sample_libs], dtype=np.float32)
            * np.pi
            / 180
        ).astype(np.float32)
        np.testing.assert_array_equal(got[:, 2], expected)

    # 2. GenBonded offset preserves exact left-to-right float64 summation order.
    offset = genbonded.GenBondedPreparation._calculate_offset(-0.1, -0.1, -0.1, -0.3)
    assert offset == 0.0 and math.copysign(1.0, offset) == -1.0

    # 3a. Reject oversized and cross-block paths without truncating them. A
    # forward rule beats the opposite orientation regardless of insertion order.
    prefix = "UNIQUE_ID:ALA:"
    keys = [tuple(prefix + a for a in atoms) for atoms in ("ABCDE", "AB", "BA", "BCD")]
    params = [*keys, (prefix + "A", "CROSS_ID:B")]
    lookup = cartbonded._local_param_keys(params, prefix)
    assert lookup == {
        ("A", "B", None, None): keys[1],
        ("B", "A", None, None): keys[2],
        ("B", "C", "D", None): keys[3],
        ("D", "C", "B", None): keys[3],
    }

    # 3b. CartBondedPreparation.prepare_block works with a subclass overriding
    # _block_subgraphs_data(self, block_type) without use_default kwarg.
    class _SubclassCart(cartbonded.CartBondedPreparation):
        def __init__(self):
            self.cart_database = SimpleNamespace(residue_params={"ALA": object()})

        def _block_subgraphs_data(self, block_type):
            return (
                np.zeros((0, 4), dtype=np.int32),
                np.zeros((5,), dtype=np.int32),
                np.zeros((5,), dtype=np.int32),
            )

        def _parameter_name(self, block_type):
            return "ALA"

        def get_params_for_res(self, res):
            return {}

    ann = _SubclassCart().prepare_block(SimpleNamespace(name="ALA"))
    assert ann.cartbonded_subgraphs.shape == (0, 4)

    # 4. _cached_or_build* never retries builder() on builder TypeError or non-weakref owners.
    cache = WeakIdentityLRU(capacity=4)

    class _WeakOwner:
        pass

    calls = 0

    def _bad_builder():
        nonlocal calls
        calls += 1
        raise TypeError("builder boom")

    with pytest.raises(TypeError, match="builder boom"):
        _cached_or_build(cache, _WeakOwner(), "k", _bad_builder)
    assert calls == 1

    one_shot = iter(["only-once"])
    assert _cached_or_build(cache, {}, "k", lambda: next(one_shot)) == "only-once"
    one_shot_many = iter(["only-once-many"])
    assert (
        _cached_or_build_many(
            cache, (_WeakOwner(),), ["unhashable"], lambda: next(one_shot_many)
        )
        == "only-once-many"
    )
