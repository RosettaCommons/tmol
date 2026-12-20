"""Host contracts and framework-isolation proof for ``tmol_core``."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import subprocess
import sys
import weakref

import numpy as np
import pytest

from tests.data import DATA, tile_examples
from tmol_core import backend as backend_registry, relax
from tmol_core.cache import AnnotationKey, PreparationCache
from tmol_core.chemical import default as chem_default, packed, restypes
from tmol_core.database.scoring import load_scoring_parameters
from tmol_core.io import (
    atom37,
    atomworks_encoding,
    canonical_ordering,
    disulfides,
    metal_detection,
    protonation,
)
from tmol_core.kinematics import fold_forest, scan_ordering
from tmol_core.ligand import load_params_file
from tmol_core.optimization.armijo import armijo_linesearch_segmented
from tmol_core.pack import annealing, streaming
from tmol_core.pose.bond_separation import compact_dense_bondsep
from tmol_core.pose.sequences import (
    find_connections_in_sequences,
    resolve_connection_pairs,
)
from tmol_core.scoring import (
    atom_types,
    cartbonded,
    channels,
    count_pair,
    disulfide,
    elec,
    genbonded,
    ljlk,
    metal,
)
from tmol_core.scoring.tiling import tile_subset_indices
from tmol_core.weak_identity_cache import WeakIdentityLRU

ROOT = Path(__file__).resolve().parents[2]
BLOCKED = ("torch", "jax", "jaxlib", "tmol", "tmol_jax")


@pytest.fixture(scope="session")
def chemistry():
    return chem_default.default_patched_chemical_database()


@pytest.fixture(scope="session")
def ordering(chemistry):
    return canonical_ordering.CanonicalOrdering.from_chemdb(chemistry)


def test_entire_tmol_core_package_is_framework_free():
    """Every single module in ``tmol_core`` must import without Torch or JAX."""
    script = (
        f"import importlib, pkgutil, sys\n"
        f"BLOCKED = {BLOCKED!r}\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ModuleNotFoundError(f'blocked {name}')\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import tmol_core\n"
        "names = [m.name for m in pkgutil.walk_packages(tmol_core.__path__, 'tmol_core.')]\n"
        "assert len(names) >= 100\n"
        "for n in names: importlib.import_module(n)\n"
        "from tmol_core.chemical.default import default_patched_chemical_database\n"
        "from tmol_core.io.canonical_ordering import CanonicalOrdering\n"
        "co = CanonicalOrdering.from_chemdb(default_patched_chemical_database())\n"
        "assert len(co.restype_io_equiv_classes) > 0\n"
        "assert not any(m.split('.')[0] in BLOCKED for m in sys.modules)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_backend_registry_and_caches(monkeypatch):
    assert backend_registry.BACKENDS == ("torch", "jax")
    assert backend_registry._normalize(" JAX ") == "jax"
    with pytest.raises(ValueError, match="unknown TMol backend"):
        backend_registry._normalize("cupy")
    with pytest.raises(TypeError, match="backend name must be a string"):
        backend_registry._normalize(42)
    monkeypatch.setenv(backend_registry.ENV_VAR, "jax")
    assert backend_registry._initial_backend() == "jax"
    monkeypatch.delenv(backend_registry.ENV_VAR, raising=False)
    monkeypatch.setattr(
        backend_registry, "available_backends", lambda: ("torch", "jax")
    )
    assert backend_registry._initial_backend() == "torch"
    monkeypatch.setattr(backend_registry, "available_backends", lambda: ("jax",))
    assert backend_registry._initial_backend() == "jax"

    o1, o2 = type("O", (), {})(), type("O", (), {})()
    it = iter(range(1, 9))
    cache = PreparationCache(max_entries=2)
    k1, k1s, k1d, k2 = (
        AnnotationKey.from_sources(o1, settings=(1,)),
        AnnotationKey.from_sources(o1, settings=(1,)),
        AnnotationKey.from_sources(o1, settings=(2,)),
        AnnotationKey.from_sources(o2, settings=(1,)),
    )
    assert k1.matches(k1s) and not k1.matches(k1d) and not k1.matches(k2)
    assert cache.get_or_create("a", k1, lambda: next(it)) == 1
    assert cache.get_or_create("a", k1s, lambda: next(it)) == 1
    assert cache.get_or_create("a", k1d, lambda: next(it)) == 2
    assert cache.get_or_create("b", k2, lambda: next(it)) == 3
    copied = cache.copy()
    assert cache.get_or_create("c", k2, lambda: next(it)) == 4
    assert "a" not in cache._entries
    cache.clear()
    assert copied.get_or_create("a", k1d, lambda: next(it)) == 2
    assert copied.get_or_create("b", k2, lambda: next(it)) == 3
    with pytest.raises(TypeError):
        PreparationCache(max_entries=True)
    with pytest.raises(ValueError):
        PreparationCache(max_entries=0)

    lru, eph = WeakIdentityLRU(capacity=2), type("O", (), {})()
    ref = weakref.ref(eph)
    assert lru.get_or_create(eph, ("cfg",), lambda: "ok") == "ok"
    del eph
    gc.collect()
    assert ref() is None and len(lru) == 0


@pytest.mark.parametrize("base, prefix", [("ASP", "OD"), ("RG", "OP")])
def test_metal_donor_order_is_independent_of_palette_history(chemistry, base, prefix):
    from tmol_core.chemical.metal_donors import _metal_donor_patch

    left = _metal_donor_patch(base, prefix + "1")
    right = _metal_donor_patch(base, prefix + "2")

    def forms(db):
        return {r.name: r.connections for r in db.residues if r.base_name == base}

    together = chemistry.with_variants_applied((left, right))
    cached = chemistry.with_variants_applied((right,))
    incremental = cached.with_variants_applied((left,))
    assert f"{base}:{left.display_name}:{right.display_name}" in forms(together)
    assert forms(together) == forms(incremental)


def test_chemical_and_scoring_host_contracts(chemistry):
    scoring = load_scoring_parameters(
        str(ROOT / "tmol/database/default/scoring"),
        dun_loader=lambda _: None,
        rama_loader=lambda _: None,
        omega_loader=lambda _: None,
    )
    raw = {r.name: r for r in chemistry.residues}
    names = ("ALA", "CYD", "HIS_D", "PRO", "DALA", "DA", "RA", "ZN_tetrahedral")
    refined = tuple(restypes.refined_from_raw(raw[n]) for n in names)
    pbt = packed.PackedBlockTypesData.from_restypes(chemistry, refined)
    assert pbt.n_types == len(names)
    assert np.isfinite(pbt.ideal_coords[pbt.atom_is_real]).all()
    assert (
        sum(len(v) for k, v in channels.TERM_CHANNELS.items() if k != "constraint")
        >= 25
    )

    bts = tuple(restypes.refined_from_raw(raw[n]) for n in ("ALA", "CYD", "ASP", "HIS"))
    max_at, max_c = max(len(b.atoms) for b in bts), max(
        2, *(len(b.connections) for b in bts)
    )
    anames, flags = atom_types.atom_type_parameters(chemistry.atom_types)
    assert ljlk.ljlk_type_parameters(anames, scoring["ljlk"]).native_parameters(
        flags
    ).shape[0] == len(anames)
    assert (
        ljlk.native_ljlk_global_parameters(scoring["ljlk"].global_parameters).shape[1]
        >= 1
    )
    assert elec.prepare_electrostatic_parameters(
        bts,
        max_at,
        scoring["elec"],
        scoring["genbonded"].rosetta_typed,
        chem_db=chemistry,
    ).charges.shape == (len(bts), max_at)
    paths, generic = count_pair.packed_ljlk_distances(
        bts, max_at, scoring["genbonded"].rosetta_typed
    )
    assert paths.shape == (len(bts), max_at, max_at) and generic.shape == (len(bts),)
    cart = cartbonded.CartBondedPreparation(
        scoring["cartbonded"], scoring["genbonded"].rosetta_typed
    )
    assert cart.prepare_packed(bts).atom_unique_ids.shape[0] == len(bts)
    # Independent store writers must enumerate improper centers in atom order.
    terminal = restypes.refined_from_raw(raw["ALA:cterm:nterm"])
    impropers = cart.find_subgraphs(terminal.bond_indices, terminal)[-1]
    centers = [center for _, _, center, _ in impropers]
    assert len(set(centers)) > 1 and centers == sorted(centers)
    gen = genbonded.GenBondedPreparation(chemistry, scoring["genbonded"])
    assert (
        len(gen.prepare_packed(bts, [gen.prepare_block(b) for b in bts])) >= 7
        and len(gen.inter_tables()) > 0
    )
    dslf_c, mir = disulfide.pack_disulfide_connections(bts, max_n_conn=max_c)
    assert dslf_c.shape == (len(bts), max_c)
    assert (
        disulfide.native_disulfide_parameters(
            scoring["disulfide"].global_parameters, mir
        ).ndim
        >= 1
    )
    assert "metal_coordination_conn_metal" in metal.MetalCoordinationPreparation(
        scoring["metal_coordination"]
    ).prepare_packed(bts, chemistry.atom_types, max_n_conn=max_c)


def test_plan_rows_include_inactive_and_standalone_terms():
    from tmol_core.scoring.plan import split_plan_terms

    terms = [
        ("Dunbrack", None, 3),
        ("Elec", "charge", 1),
        ("HBond", "first", 1),
        ("HBond", "second", 1),
        (None, "custom", 2),
    ]
    native, extra = split_plan_terms(terms)
    assert native == {"hbond": ("first", 4)}
    assert extra == [("second", 5, 6), ("custom", 6, 8), ("charge", 3, 4)]
    native, extra = split_plan_terms([*terms, ("LJLK", "pair", 3)])
    assert native["elec"] == ("charge", 3)
    assert native["ljlk"] == ("pair", 8)
    assert extra == [("second", 5, 6), ("custom", 6, 8)]
    assert split_plan_terms([("LJLK", "custom", 1)]) == ({}, [("custom", 0, 1)])


def test_io_pose_kinematics_pack_opt_and_ligand_host_contracts(chemistry, ordering):
    amap = atomworks_encoding.atomworks_restype_map(ordering)
    assert (
        len(atomworks_encoding.ATOMWORKS_NAME3S) >= 20
        and amap[0] == -1
        and (amap[1:21] >= 0).all()
    )
    assert (
        atom37.atom37_slot_map_for_ordering(ordering, {"ALA": ["N", "CA", "C"]}).shape[
            1
        ]
        == 3
    )
    ala_idx = ordering.restype_io_equiv_classes.index("ALA")
    assert atom37.prepare_atom37_routing(
        np.array([[ala_idx, -1]], np.int32), None, 37, ordering
    ).canonical_shape[:2] == (1, 2)
    with pytest.raises(ValueError, match="outside the canonical slot map"):
        atom37.prepare_atom37_routing(
            np.array([[999999]], np.int32), None, 37, ordering
        )
    exp = atom37.expand_host_canonical_template(
        {
            "coords": np.zeros((1, 2, 4, 3), np.float32),
            "res_types": np.array([[ala_idx, ala_idx]], np.int32),
            "disulfides": np.array([[0, 0, 1]], np.int32),
        },
        3,
    )
    assert exp["coords"].shape == (3, 2, 4, 3) and exp["disulfides"][:, 0].tolist() == [
        0,
        1,
        2,
    ]

    ala = restypes.refined_from_raw({r.name: r for r in chemistry.residues}["ALA"])
    z, leaves = np.zeros((1, 1), np.int32), np.zeros((1, len(ala.atoms)), bool)
    leaves[0, -1] = True
    c_idx, p_idx, l_arr = atom37.build_atom37_replay_indices(
        z,
        z,
        np.array([[ala_idx]], np.int32),
        (ala,),
        len(ala.atoms),
        np.arange(len(ala.atoms), dtype=np.int32)[None],
        leaves,
    )
    assert (
        c_idx.shape == (3, len(ala.atoms))
        and p_idx.shape == (4, len(ala.atoms))
        and int(l_arr.sum()) == 1
    )
    assert atom37.build_atom37_frozen_indices(
        z, z, z, z, (ala,), (ala,), np.array([[True]])
    ).shape == (3, len(ala.atoms))

    cys_idx, sg = (
        ordering.cys_inds.cys_co_aa_inds[0],
        ordering.cys_inds.sg_atom_for_co_cys,
    )
    types = np.array([[cys_idx, cys_idx]], np.int32)
    coords = np.full((1, 2, ordering.max_n_canonical_atoms, 3), np.nan, np.float32)
    coords[0, 0, sg], coords[0, 1, sg] = [0.0, 0.0, 0.0], [2.05, 0.0, 0.0]
    plan = disulfides.prepare_disulfide_search(
        ordering.cys_inds.cys_co_aa_inds,
        types,
        None,
        True,
        sg_atoms=ordering.cys_inds.sg_atoms_for_co_cys,
    )
    dslf, variants = disulfides.resolve_disulfides(plan, coords, sg)
    assert dslf.shape == (1, 3) and bool((variants != 0).all())
    assert canonical_ordering.histidine_atom_indices(ordering.his_inds).shape[1] >= 7
    assert metal_detection.declared_metal_sites(None, None) == ({}, {})
    assert (
        metal_detection.find_metal_geometries(
            ordering, chemistry, types, coords, find_additional=False
        )[0].shape
        == types.shape
    )
    assert not protonation.neutral_terminus_patches(
        ordering, chemistry, types, np.full_like(types, -1)
    )

    dense = np.full((1, 3, 3, 2, 2), 6, np.int32)
    dense[0, 0, 1, 1, 0] = dense[0, 1, 0, 0, 1] = 1
    near, sep = compact_dense_bondsep(dense)
    assert near.shape[:2] == (1, 3) and sep.dtype == np.int8 and (sep == 1).any()
    assert (
        fold_forest.FoldForest.from_edges(
            np.array([[[0, 0, 3, -1]]], np.int32)
        ).edges.shape[0]
        == 1
    )
    order = scan_ordering.scan_ordering_from_forward(
        np.array([0, 0, 1, 2], np.int32),
        np.array([0, 1, 2, 3], np.int32),
        np.array([0], np.int32),
        np.array([[0, 0], [4, 1]], np.int32),
    )
    assert order.forward.nodes.shape == (4,) and order.backward.nodes.shape == (4,)
    assert (
        annealing.annealer_trajectory_counts(128)[0]
        >= annealing.annealer_trajectory_counts(128)[-1]
        >= 1
    )
    assert streaming.should_stream_interaction_graph(
        "cuda", (), False
    ) and not streaming.should_stream_interaction_graph("cpu", (), False)
    assert (
        callable(armijo_linesearch_segmented) and len(relax.DEFAULT_RELAX_SCHEDULE) >= 4
    )
    assert (
        load_params_file(DATA / "protein_ligand_test/hsp90.xtal-lig.mmff94.tmol")[
            0
        ].residue_type.name
        == "LG1"
    )


@pytest.mark.parametrize("count", (1, 2, 3))
def test_scan_paths(count):
    """Each ten-atom path starts at the same virtual root."""
    parents = np.arange(10 * count + 1, dtype=np.int32) - 1
    parents[0] = parents[1::10] = 0
    nodes, scans, gens = scan_ordering._get_scans(parents, np.array([0], np.int32))
    paths = [[0, *range(i, i + 10)] for i in range(1, count * 10, 10)]
    np.testing.assert_array_equal(nodes, np.ravel(paths))
    np.testing.assert_array_equal(scans, 11 * np.arange(count))
    np.testing.assert_array_equal(gens, [[0, 0], [11 * count, count]])


def test_get_scans_three_simple_branches():
    """Take each longer branch first, then return to the fork in generation two."""
    parents = [0]
    long_paths, short_paths = [], []
    for offset in (0, 10, 20):
        # Breadth-first numbering puts the children of atom 4 at 5 and 6.
        parents.extend([0, *(offset + i for i in (1, 2, 3, 4, 4, 5, 6, 8, 9))])
        long_paths.append([0, *(offset + i for i in (1, 2, 3, 4, 6, 8, 9, 10))])
        short_paths.append([offset + i for i in (4, 5, 7)])
    nodes, scans, gens = scan_ordering._get_scans(
        np.array(parents, np.int32), np.array([0], np.int32)
    )
    np.testing.assert_array_equal(nodes, np.concatenate(long_paths + short_paths))
    np.testing.assert_array_equal(scans, [0, 9, 18, 0, 3, 6])
    np.testing.assert_array_equal(gens, [[0, 0], [27, 3], [36, 6]])


def test_polymer_break_keeps_sidechain_bonds(ordering):
    from tmol_core.io.polymer_gaps import filter_disconnected_bonds

    types = np.full((1, 2), ordering.restype_io_equiv_classes.index("CYS"))
    atom = ordering.restypes_atom_index_mapping["CYS"]
    bonds = np.array(
        [[0, 0, atom["C"], 1, atom["N"]], [0, 0, atom["SG"], 1, atom["SG"]]]
    )
    mask = np.zeros((1, 2, 2), dtype=bool)
    mask[0, 1, 0] = True
    kept = filter_disconnected_bonds(ordering, types, bonds, mask)
    np.testing.assert_array_equal(kept, bonds[1:])


def test_move_map_paired_selections_and_explicit_false():
    from tmol_core.kinematics.move_map import MoveMap

    moves = MoveMap(2, 3, 4, 5)
    poses, blocks, torsions = np.array([[0, 1], [1, 2], [3, 0]], dtype=np.int64)
    moves.set_move_mc_tor_for_blocks(poses, blocks, torsions)
    moves.set_move_mc_tor_for_blocks(0, 1, 3, False)
    assert moves.move_mc_mask.sum() == 2
    assert moves.move_mc.sum() == 1 and moves.move_mc[1, 2, 0]
    assert not moves.move_sc_mask.any()
    with pytest.raises(AssertionError):
        moves.set_move_mc_tor_for_blocks(poses, blocks, torsions[:1])
    with pytest.raises(AssertionError):
        moves.set_move_all_sc_tors_for_blocks(np.ones((3, 2), dtype=bool))


def test_checked_int32_boundaries():
    from tmol_core.array import check_int32

    lo, hi = -(1 << 31), (1 << 31) - 1
    indices = np.array([lo, hi], np.int32)
    assert check_int32(indices) is indices
    np.testing.assert_array_equal(check_int32(indices.astype(np.int64)), indices)
    assert check_int32(np.empty(0, np.uint64)).dtype == np.int32
    for bad in (lo - 1, hi + 1, np.uint32(hi + 1), np.uint64(2**64 - 1)):
        with pytest.raises(OverflowError, match="indices exceed int32"):
            check_int32([bad])


def test_segment_scatter_layout():
    from tmol_core.optimization.setup import prepare_segments_host

    for ids, count, width, pad in (
        ([0, 0, 1, 1], None, 2, None),
        ([1, 0, 1, 0, 0], None, 3, [3, 0, 4, 1, 2]),
        ([0, 2, 2], 4, 2, [0, 4, 5]),
        ([], 3, 1, []),
    ):
        flat, n, size, index = prepare_segments_host(ids, count)
        assert (n, size) == (count or 2, width)
        np.testing.assert_array_equal(flat, ids)
        np.testing.assert_array_equal(index, pad)
    with pytest.raises(AssertionError, match="skip"):
        prepare_segments_host([0, 2**32])
    with pytest.raises(ValueError, match="smaller"):
        prepare_segments_host([0, 2], 2)


def test_tensor_runtime_id_tracks_data_across_install_layouts(tmp_path, monkeypatch):
    from tmol_core import data
    from tmol_core.scoring import tensor_energy

    # A checkout puts the tables in tmol, a wheel puts them in tmol_core.
    core = tmp_path / "tmol_core"
    src = tmp_path / "tmol" / "database" / "default" / "chemical"
    dst = core / "default" / "chemical"
    src.mkdir(parents=True)
    dst.parent.mkdir(parents=True)
    monkeypatch.setattr(data, "__file__", str(core / "data.py"))
    monkeypatch.setattr(
        tensor_energy, "__file__", str(core / "scoring" / "tensor_energy.py")
    )
    compute = tensor_energy.tensor_runtime_id.__wrapped__
    (src / "chemical.yaml").write_text("version: 1")
    source_id = compute()
    src.rename(dst)
    assert compute() == source_id
    (dst / "chemical.yaml").write_text("version: 2")
    assert compute() != source_id

    # Pose and rotamer argument order also determines how replay reads a record.
    (core / "io").mkdir()
    layout = core / "io" / "tensor_plan.py"
    layout.write_text("fields = ('a', 'b')")
    layout_id = compute()
    layout.write_text("fields = ('b', 'a')")
    assert compute() != layout_id


def test_empty_and_mixed_conformer_scans():
    from types import SimpleNamespace
    from tmol_core.pack.conformer_layout import construct_conformer_scans
    from tmol_core.pack.kinematics import pack_rotamer_kinematics

    empty = np.empty(0, np.int32)
    result = construct_conformer_scans(pack_rotamer_kinematics(()), empty, empty)
    assert [x.shape for x in result] == [(0,), (0,), (0, 2)]

    # The shorter tree repeats its last boundary and pads unused slots with -1.
    trees = SimpleNamespace(
        nodes=np.array([[0, 1, -1, -1], [0, 1, 1, 2]], np.int32),
        scans=np.array([[0, -1], [0, 0]], np.int32),
        gens=np.array([[[0, 0], [2, 1], [2, 1]], [[0, 0], [2, 1], [4, 2]]], np.int32),
    )
    nodes, scans, gens = construct_conformer_scans(
        trees, np.array([1, 0, 1], np.int32), np.array([0, 2, 3], np.int64)
    )
    np.testing.assert_array_equal(nodes, [0, 1, 0, 3, 0, 4, 1, 2, 4, 5])
    np.testing.assert_array_equal(scans, [0, 2, 4, 0, 2])
    np.testing.assert_array_equal(gens, [[0, 0], [6, 3], [10, 5]])


@pytest.mark.parametrize("pose_slots,type_slots", [(0, 0), (0, 1), (1, 0)])
def test_resolve_uaids_without_connection_slots(pose_slots, type_slots):
    """Compact isolated types preserve local atoms without dummy connections."""
    from tmol_core.chemical.atom_resolution import resolve_uaids

    uaids = np.broadcast_to(
        [[0, -1, 0], [2, -1, 0], [-1, 0, 0], [-1, -1, -1]], (2, 2, 1, 4, 3)
    )
    pose, atoms, valid = resolve_uaids(
        uaids,
        np.array([[0, 0], [0, -1]]),
        np.array([[0, 3], [0, -1]]),
        np.full((2, 2, pose_slots, 2), -1),
        np.full((1, type_slots, 3), -1),
    )
    np.testing.assert_array_equal(
        np.broadcast_to(pose, valid.shape)[valid], [0, 0, 0, 0, 1, 1]
    )
    np.testing.assert_array_equal(atoms[valid], [0, 2, 3, 5, 0, 2])
    assert not valid[..., 2:].any()
    assert not valid[1, 1].any()


def test_find_connections_in_sequences():
    sequences = [
        ["ALA", "ALA", "CYD--dslf-first", "ALA", "CYD--dslf-first"],
        ["ALA", "CYD--dslf-foo", "ALA", "CYD--dslf-foo"],
    ]
    trimmed, pairs = find_connections_in_sequences(sequences)
    assert trimmed == [
        ["ALA", "ALA", "CYD", "ALA", "CYD"],
        ["ALA", "CYD", "ALA", "CYD"],
    ]
    assert pairs == [[(2, "dslf", 4, "dslf")], [(1, "dslf", 3, "dslf")]]


def _resolve_pairs(chemistry, first, links):
    raw = {r.name: r for r in chemistry.residues}
    types = [restypes.refined_from_raw(raw[name]) for name in ("ALA", "CYD")]
    sequences = [first, ["ALA", "CYD", "ALA", "CYD"]]
    indices = np.full((2, len(first)), -1, np.int64)
    for i, row in enumerate(sequences):
        indices[i, : len(row)] = [int(name == "CYD") for name in row]
    return resolve_connection_pairs(
        types, sequences, indices, [links, [(1, "dslf", 3, "dslf")]]
    )


def test_find_connection_pairs_for_residue_subset(chemistry):
    pairs = _resolve_pairs(
        chemistry, ["ALA", "ALA", "CYD", "ALA", "CYD"], [(2, "dslf", 4, "dslf")]
    )
    assert pairs == [[(2, 2, 4, 2)], [(1, 2, 3, 2)]]


def test_find_connection_pairs_for_residue_subset2(chemistry):
    pairs = _resolve_pairs(
        chemistry,
        ["ALA", "ALA", "CYD", "ALA", "CYD", "ALA", "CYD", "ALA", "CYD", "ALA", "ALA"],
        [(2, "dslf", 8, "dslf"), (4, "dslf", 6, "dslf")],
    )
    assert pairs == [[(2, 2, 8, 2), (4, 2, 6, 2)], [(1, 2, 3, 2)]]


def _check_bad_port(chemistry, left, right, missing):
    with pytest.raises(ValueError) as error:
        _resolve_pairs(
            chemistry, ["ALA", "ALA", "CYD", "ALA", "CYD"], [(2, left, 4, right)]
        )
    assert str(error.value) == (
        f"Failed to find connection '{missing}' on residue type 'CYD' which "
        "is listed as forming a chemical bond to connection 'dslf' on residue type 'CYD'\n"
        "Valid connection names on 'CYD' are: 'down', 'up', 'dslf'"
    )


def test_find_connection_pairs_for_residue_subset_w_errors1(chemistry):
    _check_bad_port(chemistry, "bslf", "dslf", "bslf")


def test_find_connection_pairs_for_residue_subset_w_errors2(chemistry):
    _check_bad_port(chemistry, "dslf", "gslf", "gslf")


@tile_examples([0, 1, 2, 3])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_host_tiles(indices, return_args, limit, padded, counts, dtype):
    values, sizes = tile_subset_indices(np.array(indices, dtype), 8, return_args, limit)
    np.testing.assert_array_equal(values, np.array(padded, dtype), strict=True)
    np.testing.assert_array_equal(sizes, np.array(counts, dtype), strict=True)


def test_leaf_icoor_can_reference_any_declared_connection():
    from types import SimpleNamespace
    from tmol_core.io.missing_atoms import _uaid_for_at

    block = SimpleNamespace(
        atom_to_idx={"NZ": 7},
        connection_to_cidx={"down": 0, "conj_NZ": 1, "custom_link": 2},
    )
    assert _uaid_for_at(block, "conj_NZ") == (-1, 1, 0)
    assert _uaid_for_at(block, "custom_link") == (-1, 2, 0)
    assert _uaid_for_at(block, "NZ") == (7, -1, -1)
    assert _uaid_for_at(block, "up") == (-1, -1, 0)
    with pytest.raises(KeyError):
        _uaid_for_at(block, "undeclared_link")
