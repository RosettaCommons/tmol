import copy
import hashlib
import json

import pytest
import torch
import zstandard

from tmol import (
    ParameterDatabase,
    ScoreFunction,
    ScoreType,
    beta2016_score_function,
    pack_rotamers,
    pose_stack_from_atom_array,
    pose_stack_from_file,
)
from tmol.io.details._missing_atoms import _build_missing_leaf_atoms
from tmol.pack import PreparedOptHTask
from tmol.pack._pack_rotamers import DEFAULT_ANNEAL_TRAJECTORIES
from tmol.pack._tensor_opth import _OptHConformerPlan, _TensorOptHPlan
from tmol.pack.rotamer._build_rotamers import build_rotamers
from tmol.score import (
    EnergyTensorPlan,
    EnergyTensorStore,
    ScoringTensorParameters,
)
from tmol.score._energy_tensor_plan import (
    _bind_scorer,
    _encode_tensor_record,
    _export_scorer,
    _read_record_host,
)
from tmol.tests import requires_cuda
from tmol.tests.data import data_path
from tmol.tests.ligand.test_protein_ligand_ddg import PLI_DATA_DIR, _load_complex_cif


def _orientation_score(device: torch.device) -> ScoreFunction:
    score = beta2016_score_function(ParameterDatabase.get_default(), device=device)
    for name in ("disulfide", "omega", "rama", "ref", "na_torsion", "na_torsion_well"):
        score.set_weight(getattr(ScoreType, name), 0)
    return score


@pytest.mark.parametrize("fixture", ["ubq_pdb", "rna_pdb"])
def test_energy_plan_roundtrip_live_geometry_and_gradients(
    request, fixture, torch_device, tmp_path, monkeypatch
):
    pose = pose_stack_from_file(
        request.getfixturevalue(fixture),
        residue_end=18,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    pbt, types = pose.packed_block_types, pose.block_type_ind64
    atom = torch.arange(pbt.max_n_atoms, device=pose.device)
    real = (types >= 0)[..., None] & (atom < pbt.n_atoms[types][..., None])
    missing = pbt.atom_is_hydrogen[types].bool() & real
    hydrogen = torch.where(missing[real])[0]
    source = torch.where(~missing[real])[0].flip(0)
    scorer = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    orientation = _orientation_score(torch_device)
    params = ScoringTensorParameters("energy-plan-test")
    plan = EnergyTensorPlan.from_pose(
        pose,
        params,
        source_heavy_to_packed=source,
        scorer=scorer,
        orientation_score=orientation,
    )
    bin_path = tmp_path / "topology.bin"
    spec = plan.save(bin_path)
    params.save(tmp_path / "parameters.pt")
    params = ScoringTensorParameters.load(
        tmp_path / "parameters.pt", "energy-plan-test", device=torch_device
    )
    with pytest.raises(ValueError, match="runtime"):
        EnergyTensorPlan.load(bin_path, ScoringTensorParameters("different"))
    bound = EnergyTensorPlan._load_plan(
        tmp_path, spec, params.runtime_id, device=torch_device
    ).bind(params)
    assert bound.n_heavy == int(source.numel())
    other_head = bound.fork()
    task = PreparedOptHTask(pose, flip_NHQ=False)
    for displacement in (0.0, 0.031):
        heavy = pose.coords[0, source] + displacement * pose.coords[0, source].sin()
        packed = torch.full_like(pose.coords, float("nan"))
        packed[0, source] = heavy
        block = packed.new_zeros((*real.shape, 3))
        block[real] = packed[pose.real_atoms]
        fresh = _build_missing_leaf_atoms(
            pbt, types, real, block, missing, pose.inter_residue_connections
        )[0]
        changed = copy.copy(pose)
        changed.coords = fresh
        selected = pack_rotamers(
            changed, orientation, task, seed=73, anneal_device=torch_device
        )
        expected = fresh.clone()
        expected[0, hydrogen] = selected.coords[0, hydrogen]
        with monkeypatch.context() as patch:

            def forbidden(*args, **kwargs):
                raise AssertionError("Online preparation or artifact I/O is forbidden")

            patch.setattr(ScoreFunction, "render_whole_pose_scoring_module", forbidden)
            patch.setattr(ScoreFunction, "render_rotamer_scoring_module", forbidden)
            patch.setattr(torch, "load", forbidden)
            actual_fresh = bound.complete(heavy)
            actual = bound.optimize_hydrogens(actual_fresh, seed=73)
            torch.testing.assert_close(actual_fresh, fresh, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            live = actual.double().requires_grad_()
            want, got = scorer(live), bound.scorer(live)
            other_live = (actual + 0.01 * actual.sin()).double().requires_grad_()
            torch.autograd.grad(other_head.scorer(other_live).sum(), other_live)
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)
            torch.testing.assert_close(
                torch.autograd.grad(got.sum(), live)[0],
                torch.autograd.grad(want.sum(), live)[0],
                rtol=1e-5,
                atol=1e-8,
            )


def test_from_file_self_contained_opth_guards_and_corrupt_records(
    ubq_pdb, torch_device, tmp_path
):
    short_pdb = tmp_path / "short_ubq.pdb"
    short_pdb.write_text(
        "\n".join(
            line
            for line in ubq_pdb.splitlines()
            if not line.startswith("ATOM") or int(line[22:26]) <= 8
        )
        + "\n"
    )
    EnergyTensorPlan.from_file(short_pdb, device=torch_device).save(
        tmp_path / "1ubq.bin"
    )
    standalone = EnergyTensorPlan.load(tmp_path / "1ubq.bin", device=torch_device)
    pose = pose_stack_from_file(
        short_pdb, optimize_hydrogens=False, device=torch_device
    )
    with pytest.raises(ValueError, match="flip_NHQ=False"):
        _OptHConformerPlan.from_pose(pose, PreparedOptHTask(pose, flip_NHQ=True))

    # Conformer coordinates follow live backbone displacements without PreparedOptHTask
    prep = PreparedOptHTask(pose, flip_NHQ=False)
    cplan = _OptHConformerPlan.from_pose(pose, prep)
    moved = copy.copy(pose)
    moved.coords = pose.coords + 0.025 * pose.coords.sin()
    _, want_rots = build_rotamers(
        moved, prep.bind(moved), pose.packed_block_types.chem_db, _annotation_plan=prep
    )
    torch.testing.assert_close(
        cplan.build(moved.coords).coords, want_rots.coords, rtol=0, atol=0
    )

    # Custom score kernel rejection
    bad_scorer = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    term = next(t for t in bad_scorer.term_modules if hasattr(t, "term_score_poses"))
    orig_fn = term.term_score_poses
    term.term_score_poses = lambda *a: orig_fn(*a)
    with pytest.raises(ValueError, match="Unsupported"):
        _export_scorer(
            bad_scorer, tuple(pose.coords.shape), ScoringTensorParameters("r")
        )

    params = ScoringTensorParameters()
    EnergyTensorPlan.from_pose(pose, params).save(tmp_path / "shared.bin")
    params.save(tmp_path / "parameters.pt")
    shared_scorer = EnergyTensorPlan.load(
        tmp_path / "shared.bin",
        ScoringTensorParameters.load(tmp_path / "parameters.pt", device=torch_device),
    )
    assert standalone.n_heavy == shared_scorer.n_heavy
    direct_bound = EnergyTensorPlan.from_pose(pose).bind()
    torch.testing.assert_close(direct_bound(pose, seed=42), standalone(pose, seed=42))
    base_h = standalone.heavy_coords(pose)
    h1 = (base_h + 0.015 * base_h.sin()).detach().requires_grad_()
    h2 = h1.detach().clone().requires_grad_()
    e1, e2 = standalone(h1, seed=42), shared_scorer(h2, seed=42)
    torch.testing.assert_close(e1, e2, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(
        torch.autograd.grad(e1.sum(), h1)[0],
        torch.autograd.grad(e2.sum(), h2)[0],
        rtol=1e-5,
        atol=1e-8,
    )

    # Zero-molten PRO-GLY OptH fast path
    pro_gly = tmp_path / "pro_gly.pdb"
    pro_gly.write_text(
        "\n".join(
            f"ATOM  {i:5d}  {a:<3s} {r} A{rid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {el:>2s}"
            for i, a, r, rid, x, y, z, el in [
                (1, "N", "PRO", 1, 0.000, 0.000, 0.000, "N"),
                (2, "CA", "PRO", 1, 1.466, 0.000, 0.000, "C"),
                (3, "C", "PRO", 1, 2.018, 1.420, 0.000, "C"),
                (4, "O", "PRO", 1, 1.260, 2.390, 0.000, "O"),
                (5, "CB", "PRO", 1, 1.855, -0.840, 1.220, "C"),
                (6, "CG", "PRO", 1, 0.790, -1.910, 1.270, "C"),
                (7, "CD", "PRO", 1, -0.485, -1.150, 0.920, "C"),
                (8, "N", "GLY", 2, 3.338, 1.540, 0.000, "N"),
                (9, "CA", "GLY", 2, 3.990, 2.845, 0.000, "C"),
                (10, "C", "GLY", 2, 5.505, 2.710, 0.000, "C"),
                (11, "O", "GLY", 2, 6.050, 1.605, 0.000, "O"),
                (12, "OXT", "GLY", 2, 6.150, 3.775, 0.000, "O"),
            ]
        )
        + "\nEND\n"
    )
    pg_pose = pose_stack_from_file(
        pro_gly, optimize_hydrogens=False, device=torch_device
    )
    pg_params = ScoringTensorParameters("pg")
    pg_bound = (
        _TensorOptHPlan.from_pose(pg_pose, _orientation_score(torch_device), pg_params)
        .to(torch_device)
        .bind(pg_params.to(torch_device))
    )
    assert not pg_bound._has_molten_blocks
    torch.testing.assert_close(
        pg_bound(
            pg_pose.coords, seed=11, n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
        ),
        pg_pose.coords,
        rtol=0,
        atol=0,
    )

    # Corrupt / truncated binary record rejection before device staging
    bad_hdr = json.dumps([{"tensor": 99}, [[0, [1], "int64"]]]).encode()
    pad = (len(bad_hdr) + 8 + 63) // 64 * 64
    bad_path = tmp_path / "malformed.bin"
    bad_path.write_bytes(
        zstandard.ZstdCompressor().compress(
            len(bad_hdr).to_bytes(8, "little")
            + bad_hdr
            + bytes(pad - 8 - len(bad_hdr) + 64)
        )
    )
    with pytest.raises(ValueError):
        EnergyTensorPlan.load(bad_path, device=torch.device("cpu"))
    raw = _encode_tensor_record({"x": torch.arange(4)})
    trunc = zstandard.ZstdCompressor().compress(raw)[:-1]
    bad_path.write_bytes(trunc)
    with pytest.raises(ValueError):
        _read_record_host(
            tmp_path,
            spec={
                "file": "malformed.bin",
                "bytes": len(trunc),
                "decoded_bytes": len(raw),
                "sha256": hashlib.sha256(trunc).hexdigest(),
            },
        )


def test_energy_tensor_store_sharded_from_poses_and_from_files(
    ubq_pdb, rna_pdb, torch_device, tmp_path
):
    pose_0 = pose_stack_from_file(
        ubq_pdb,
        residue_end=8,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    pose_1 = pose_stack_from_file(
        ubq_pdb,
        residue_start=9,
        residue_end=18,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    pose_2 = pose_stack_from_file(
        rna_pdb,
        residue_end=6,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    dataset_items = [("ubq_a", pose_0), ("ubq_b", pose_1), ("rna_a", pose_2)]
    store_dir = tmp_path / "dataset_store"

    for shard_idx in (0, 1):
        with EnergyTensorStore.writer(
            store_dir, shard_index=shard_idx, shard_count=2
        ) as writer:
            for key, pose in dataset_items[shard_idx::2]:
                with writer.lock(key):
                    row = writer.add_pose(
                        key,
                        pose,
                        metadata={"tag": key},
                        optimize_hydrogens=key != "ubq_b",
                    )
                    writer.update_metadata(key, {"reentrant_lock_ok": True})
                assert row["record"]["decoded_bytes"] < 1_000_000

    manifest = EnergyTensorStore.seal(store_dir, sqlite_threshold=2)
    assert manifest["rows_sqlite"]["count"] == 3
    assert EnergyTensorStore.seal(store_dir, sqlite_threshold=2) == manifest
    with EnergyTensorStore.writer(store_dir) as writer:
        assert writer.reusable_manifest(sqlite_threshold=2) == manifest
        writer.update_metadata("ubq_a", {"revision": 2})
        assert writer.reusable_manifest(sqlite_threshold=2) is None
    with pytest.raises(ValueError, match="changed after sealing"):
        EnergyTensorStore(store_dir, device=torch_device)
    EnergyTensorStore.seal(store_dir, sqlite_threshold=2)

    with EnergyTensorStore(
        store_dir,
        max_cached_gpu_bytes=64 * 2**20,
        prefetch_workers=2,
        device=torch_device,
    ) as store:
        assert len(store) == 3 and store.metadata("ubq_a")["tag"] == "ubq_a"
        assert store.metadata("ubq_a")["revision"] == 2
        heavy_by_key = {
            k: p.coords[0, store[k].source_heavy_to_packed].detach()
            for k, p in dataset_items
        }
        # An inactive first pose must not shift the streams of the active subset.
        batches = [
            {"ids": ["ubq_a", "rna_a", "ubq_a"]},
            {"ids": ["ubq_b", "ubq_a", "ubq_a"]},
        ]
        for batch in store.prefetch_loader(batches, "ids"):
            coords = [
                (heavy_by_key[k] + (0.01 + 0.003 * j) * heavy_by_key[k].sin())
                .detach()
                .requires_grad_()
                for j, k in enumerate(batch["ids"])
            ]
            energies = store(batch["ids"], coords, seed=19)
            grads = torch.autograd.grad(energies.sum(), coords)
            for k, c, e, g in zip(batch["ids"], coords, energies, grads, strict=True):
                c_ref = c.detach().clone().requires_grad_()
                e_ref = store[k](c_ref, seed=19).squeeze(0)
                torch.testing.assert_close(e, e_ref, rtol=1e-5, atol=1e-8)
                torch.testing.assert_close(
                    g, torch.autograd.grad(e_ref.sum(), c_ref)[0], rtol=1e-5, atol=1e-8
                )
        assert store.stats()["loads"] == 3 and store.stats()["cache_hits"] >= 1

        single = store["ubq_a"]
        h1 = (heavy_by_key["ubq_a"] + 0.01).detach().requires_grad_()
        h2 = (heavy_by_key["ubq_a"] - 0.02).detach().requires_grad_()
        g1, g2 = torch.autograd.grad(
            (0.7 * single(h1, seed=19) + 1.3 * single(h2, seed=19)).sum(), (h1, h2)
        )
        h1_r, h2_r = (
            h1.detach().clone().requires_grad_(),
            h2.detach().clone().requires_grad_(),
        )
        torch.testing.assert_close(
            g1,
            torch.autograd.grad((0.7 * single(h1_r, seed=19)).sum(), h1_r)[0],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            g2,
            torch.autograd.grad((1.3 * single(h2_r, seed=19)).sum(), h2_r)[0],
            rtol=0,
            atol=0,
        )

    poses_dir = EnergyTensorStore.from_poses(
        tmp_path / "from_poses_store", {"ubq_a": pose_0, "rna_a": pose_2}
    )
    with EnergyTensorStore(
        poses_dir, prefetch_workers=0, device=torch_device
    ) as pstore:
        assert len(pstore) == 2 and pstore["ubq_a"].n_heavy > 0

    pdb_dir = tmp_path / "raw_pdbs"
    pdb_dir.mkdir()
    (pdb_dir / "short_ubq.pdb").write_text(
        "\n".join(
            line
            for line in ubq_pdb.splitlines()
            if not line.startswith("ATOM") or int(line[22:26]) <= 5
        )
        + "\n"
    )
    files_dir = EnergyTensorStore.from_files(
        tmp_path / "from_files_store", pdb_dir, device=torch_device
    )
    with EnergyTensorStore(
        files_dir, prefetch_workers=0, device=torch_device
    ) as fstore:
        sc = fstore["short_ubq"]
        real_pose = pose_stack_from_file(
            pdb_dir / "short_ubq.pdb", optimize_hydrogens=False, device=torch_device
        )
        padded = (
            torch.cat(
                [
                    real_pose.coords[0, sc.source_heavy_to_packed],
                    torch.zeros((4, 3), device=torch_device),
                ],
                dim=0,
            )
            .unsqueeze(0)
            .detach()
            .requires_grad_()
        )
        eb = fstore.score_batch(["short_ubq"], padded, seed=7)
        gb = torch.autograd.grad(eb.sum(), padded)[0]
        assert (
            gb[0, : sc.n_heavy].abs().sum() > 0 and gb[0, sc.n_heavy :].abs().max() == 0
        )
        torch.testing.assert_close(
            fstore.score("short_ubq", real_pose, seed=7).squeeze(0), eb[0]
        )
        with pytest.raises(TypeError, match="store.score"):
            fstore("short_ubq", padded)  # type: ignore[arg-type]


def test_shared_bundle_disjoint_chemistries(
    dna_pdb, torch_device, tmp_path, monkeypatch
):
    parameters = ScoringTensorParameters("mixed-chemistry-runtime")
    plans, expected = {}, []
    for name in ("dna", "disulfide", "ligand", "metal"):
        if name == "ligand":
            pose, context = pose_stack_from_atom_array(
                _load_complex_cif("cdk2"),
                ligand_params_files=[str(PLI_DATA_DIR / "cdk2.xtal-lig.mmff94.tmol")],
                prepare_ligands=True,
                optimize_hydrogens=False,
                return_context=True,
                device=torch_device,
            )
        else:
            path = {
                "dna": dna_pdb,
                "disulfide": data_path("disulfide/6dmz_3_47_ld.cif"),
                "metal": data_path("metal_fixtures/fe_rubredoxin_30oh.cif.zst"),
            }[name]
            pose, context = pose_stack_from_file(
                path,
                optimize_hydrogens=False,
                prepare_ligands=True,
                return_context=True,
                missing_density_distance_threshold=0.0,
                device=torch_device,
            )
        scorer = beta2016_score_function(
            param_db=context.parameter_database, device=torch_device
        ).render_whole_pose_scoring_module(pose)
        plans[name] = _export_scorer(scorer, tuple(pose.coords.shape), parameters)
        coords = (
            (pose.coords.double() + 0.013 * torch.sin(pose.coords.double()))
            .detach()
            .requires_grad_()
        )
        energies = scorer(coords, sum_terms=False, apply_weights=False)
        (gradient,) = torch.autograd.grad(energies.sum(), coords)
        expected.append(
            (name, coords.detach().cpu(), energies.detach().cpu(), gradient.cpu())
        )

    parameters.save(tmp_path / "parameters.pt")
    loaded = ScoringTensorParameters.load(
        tmp_path / "parameters.pt", "mixed-chemistry-runtime", device=torch_device
    )
    monkeypatch.setattr(
        ScoreFunction,
        "render_whole_pose_scoring_module",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("Online rendering forbidden")
        ),
    )
    for name, coords_cpu, energies_cpu, grad_cpu in expected:
        bound, _, _ = _bind_scorer(plans[name], loaded, torch.float64)
        live = coords_cpu.to(torch_device).requires_grad_()
        actual = bound(live, sum_terms=False, apply_weights=False)
        (grad,) = torch.autograd.grad(actual.sum(), live)
        torch.testing.assert_close(actual.cpu(), energies_cpu, rtol=1e-5, atol=1e-8)
        torch.testing.assert_close(grad.cpu(), grad_cpu, rtol=1e-5, atol=1e-8)


@requires_cuda
def test_cpu_export_matches_cuda_packing_and_backward(ubq_pdb, tmp_path):
    cpu, cuda = torch.device("cpu"), torch.device("cuda", torch.cuda.current_device())
    source = pose_stack_from_file(
        ubq_pdb, residue_end=18, optimize_hydrogens=False, device=cpu
    )
    target = pose_stack_from_file(
        ubq_pdb, residue_end=18, optimize_hydrogens=False, device=cuda
    )
    params = ScoringTensorParameters("cross-device")
    plan = _TensorOptHPlan.from_pose(source, _orientation_score(cpu), params)
    final = _export_scorer(
        beta2016_score_function(device=cpu).render_whole_pose_scoring_module(source),
        tuple(source.coords.shape),
        params,
    )
    params.save(tmp_path / "shared.pt")
    params = ScoringTensorParameters.load(
        tmp_path / "shared.pt", "cross-device", device=cuda
    )
    bound = plan.to(cuda).bind(params, max_cached_entry_bytes=32 * 2**20)
    target.coords = target.coords + 0.029 * target.coords.sin()
    expected = pack_rotamers(
        target,
        _orientation_score(cuda),
        PreparedOptHTask(target, flip_NHQ=False),
        seed=42,
        anneal_device=cuda,
    )
    result = bound(
        target.coords, seed=42, n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
    )
    torch.testing.assert_close(result, expected.coords, rtol=0, atol=0)
    live = result.double().requires_grad_()
    want = beta2016_score_function(device=cuda).render_whole_pose_scoring_module(
        target
    )(live)
    got = _bind_scorer(final, params, torch.float64)[0](live)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(
        torch.autograd.grad(got.sum(), live)[0],
        torch.autograd.grad(want.sum(), live)[0],
        rtol=1e-5,
        atol=1e-8,
    )


def test_legacy_22_arg_hbond_whole_pose_plan_bind(torch_device):
    pose = pose_stack_from_file(
        data_path("pdb/1ubq.pdb"),
        residue_start=0,
        residue_end=10,
        optimize_hydrogens=False,
        device=torch_device,
    )
    params = ScoringTensorParameters("legacy-hb")
    plan = EnergyTensorPlan.from_pose(pose, parameters=params)
    ref_bound = plan.bind(params, device=torch_device)
    for term in plan._state["scoring"]["terms"]:
        if term["name"] == "HBond":
            assert len(term["arguments"]) == 23
            term["arguments"] = term["arguments"][:22]
    legacy_bound = plan.bind(params, device=torch_device)
    heavy = ref_bound.heavy_coords(pose).detach().double().clone().requires_grad_(True)
    e_ref = ref_bound(heavy, seed=7)
    (g_ref,) = torch.autograd.grad(e_ref.sum(), heavy)
    heavy2 = heavy.detach().clone().requires_grad_(True)
    e_leg = legacy_bound(heavy2, seed=7)
    (g_leg,) = torch.autograd.grad(e_leg.sum(), heavy2)
    torch.testing.assert_close(e_leg, e_ref, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(g_leg, g_ref, rtol=1e-5, atol=1e-8)


def test_cpu_plan_export_stays_on_cpu_with_automatic_offload(ubq_pdb, monkeypatch):
    pose = pose_stack_from_file(
        ubq_pdb, residue_end=12, optimize_hydrogens=False, device=torch.device("cpu")
    )

    def unexpected_offload(*args, **kwargs):
        pytest.fail("tensor export tried to split its terms across CPU and Metal")

    monkeypatch.setattr(ScoreFunction, "_mps_offload_plan", unexpected_offload)
    plan = EnergyTensorPlan.from_pose(pose)
    assert plan._state["packing"] is not None
    assert plan.bind().source_heavy_to_packed.device.type == "cpu"


def test_batch_stream_ownership():
    from tmol.score._energy_tensor_store import _pose_streams

    keys = ["idle", "a", "b", "a", "c"]
    assert _pose_streams(keys, []) == [None] * len(keys)
    pool = [object(), object(), object()]
    streams = _pose_streams(keys, pool)
    assert streams == [pool[0], pool[1], pool[2], pool[1], pool[0]]
