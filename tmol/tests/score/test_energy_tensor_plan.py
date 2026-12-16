import copy
import hashlib
import json

import numpy as np
import pytest
import torch
import zstandard

from tmol import (
    ParameterDatabase,
    ScoreFunction,
    ScoreType,
    beta2016_score_function,
    extended_pose_stack_from_sequences,
    pack_rotamers,
    pose_stack_from_atom_array,
    pose_stack_from_file,
)
from tmol.io.details._missing_atoms import (
    _build_missing_leaf_atoms,
    _optimize_hydrogens,
)
from tmol.pack import PreparedOptHTask
from tmol.pack._pack_rotamers import DEFAULT_ANNEAL_TRAJECTORIES
from tmol.pack._tensor_opth import (
    _OptHConformerPlan,
    _BoundTensorOptH,
    _export_opth,
    _prepare_conformers,
)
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


def _assert_energy_and_grad(actual, expected, coords, reference_coords=None):
    if reference_coords is None:
        reference_coords = coords
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), coords)[0],
        torch.autograd.grad(expected.sum(), reference_coords)[0],
        rtol=1e-5,
        atol=1e-8,
    )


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
    _, real = pose.expand_coords()
    missing = pbt.atom_is_hydrogen[types].bool() & real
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
    for displacement in (0.0, 0.031):
        heavy = pose.coords[0, source] + displacement * pose.coords[0, source].sin()
        heavy.requires_grad_()
        packed = torch.full_like(pose.coords, float("nan"))
        packed[0, source] = heavy
        block = packed.new_zeros((*real.shape, 3))
        block[real] = packed[pose.real_atoms]
        fresh = _build_missing_leaf_atoms(
            pbt, types, real, block, missing, pose.inter_residue_connections
        )[0]
        changed = copy.copy(pose)
        changed.coords = fresh
        expected, _ = _optimize_hydrogens(changed, orientation, seed=73)
        with monkeypatch.context() as patch:

            def forbidden(*args, **kwargs):
                raise AssertionError("Online preparation or artifact I/O is forbidden")

            patch.setattr(ScoreFunction, "render_whole_pose_scoring_module", forbidden)
            patch.setattr(ScoreFunction, "render_rotamer_scoring_module", forbidden)
            patch.setattr(torch, "load", forbidden)
            rotamers = bound._opth.scorer
            sparse = rotamers.forward_sparse_entries

            def search(coords):
                assert not torch.is_grad_enabled()
                return sparse(coords)

            patch.setattr(rotamers, "forward_sparse_entries", search)
            actual_fresh = bound.complete(heavy)
            actual = bound.optimize_hydrogens(actual_fresh, seed=73)
            torch.testing.assert_close(actual_fresh, fresh, rtol=0, atol=0)
            torch.testing.assert_close(actual[0, source], heavy, rtol=0, atol=0)
            # The loader measures selected angles in float64 on the host.
            torch.testing.assert_close(actual, expected.coords, rtol=0, atol=1e-5)
            # Probe the complete Jacobian path independently of the scorer.
            probe = actual.detach().sin()
            torch.testing.assert_close(
                torch.autograd.grad(actual, heavy, probe)[0],
                torch.autograd.grad(expected.coords, heavy, probe)[0],
                rtol=1e-5,
                atol=1e-5,
            )
            live = actual.detach().double().requires_grad_()
            want, got = scorer(live), bound.scorer(live)
            other_live = (actual + 0.01 * actual.sin()).double().requires_grad_()
            torch.autograd.grad(other_head.scorer(other_live).sum(), other_live)
            _assert_energy_and_grad(got, want, live)


def test_reference_only_plan_has_zero_gradient(torch_device, default_database):
    pose = extended_pose_stack_from_sequences("AGA", device=torch_device)
    score = ScoreFunction(default_database, device=torch_device)
    score.set_weight(ScoreType.ref, 1.0)
    scorer = score.render_whole_pose_scoring_module(pose)
    bound = EnergyTensorPlan.from_pose(
        pose, scorer=scorer, optimize_hydrogens=False
    ).bind(dtype=pose.coords.dtype, device=torch_device)
    heavy = bound.heavy_coords(pose).detach().requires_grad_()
    energy = bound(heavy)
    torch.testing.assert_close(energy, scorer(pose.coords))
    assert torch.count_nonzero(torch.autograd.grad(energy.sum(), heavy)[0]) == 0


def _write_crop(path, pdb, end):
    lines = (
        line
        for line in pdb.splitlines()
        if not line.startswith("ATOM") or int(line[22:26]) <= end
    )
    path.write_text("\n".join(lines) + "\n")
    return path


def test_from_file_self_contained_opth_guards_and_corrupt_records(
    ubq_pdb, torch_device, tmp_path
):
    short_pdb = _write_crop(tmp_path / "short_ubq.pdb", ubq_pdb, 8)
    EnergyTensorPlan.from_file(short_pdb, device=torch_device).save(
        tmp_path / "1ubq.bin"
    )
    standalone = EnergyTensorPlan.load(tmp_path / "1ubq.bin", device=torch_device)
    pose = pose_stack_from_file(
        short_pdb, optimize_hydrogens=False, device=torch_device
    )
    with pytest.raises(ValueError, match="flip_NHQ=False"):
        _prepare_conformers(pose, PreparedOptHTask(pose, flip_NHQ=True))

    # Conformer coordinates follow live backbone displacements without PreparedOptHTask
    prep = PreparedOptHTask(pose, flip_NHQ=False)
    state, initial = _prepare_conformers(pose, prep)
    cplan = _OptHConformerPlan(state, torch_device)
    torch.testing.assert_close(cplan.build(pose.coords), initial.coords, rtol=0, atol=0)
    hbond = next(
        t for t in standalone._opth.scorer.term_modules if t.classname == "HBond"
    )
    empty = torch.empty((3, 0), dtype=torch.int32, device=torch_device)
    scores, pairs = hbond(initial.coords, empty)
    assert scores.shape == (1, 0) and pairs.shape == (3, 0)

    moved = copy.copy(pose)
    moved.coords = pose.coords + 0.025 * pose.coords.sin()
    _, want_rots = build_rotamers(
        moved, prep.bind(moved), pose.packed_block_types.chem_db, _annotation_plan=prep
    )
    torch.testing.assert_close(
        cplan.build(moved.coords), want_rots.coords, rtol=0, atol=0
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
    _assert_energy_and_grad(e1, e2, h1, h2)

    # Zero-molten PRO-GLY OptH fast path
    pg_pose = extended_pose_stack_from_sequences("PG", device=torch_device)
    pg_params = ScoringTensorParameters("pg")
    pg_bound = _BoundTensorOptH(
        _export_opth(pg_pose, _orientation_score(torch_device), pg_params),
        pg_params.to(torch_device),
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
    def load(pdb, start, end):
        return pose_stack_from_file(
            pdb,
            residue_start=start,
            residue_end=end,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
            device=torch_device,
        )

    pose_0, pose_1 = load(ubq_pdb, 0, 8), load(ubq_pdb, 9, 18)
    pose_2 = load(rna_pdb, 0, 6)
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
                    assert "metadata" not in row
                    writer.update_metadata(key, {"reentrant_lock_ok": True})
                assert row["record"]["decoded_bytes"] < 1_000_000

    manifest = EnergyTensorStore.seal(store_dir, sqlite_threshold=2)
    assert manifest["rows_sqlite"]["count"] == 3
    assert EnergyTensorStore.seal(store_dir, sqlite_threshold=2) == manifest
    with EnergyTensorStore.writer(store_dir) as writer:
        assert writer.reusable_manifest(sqlite_threshold=2) == manifest
        with pytest.raises(ValueError, match="record fields"):
            writer.update_metadata("ubq_a", {"n_heavy": -1})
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
        for n, batch in enumerate(store.prefetch_loader(batches, "ids")):
            store.cuda_streams = 4 if n else 1
            coords = [
                (heavy_by_key[k] + (0.01 + 0.003 * j) * heavy_by_key[k].sin())
                .detach()
                .requires_grad_()
                for j, k in enumerate(batch["ids"])
            ]
            seeds = [19, 19, 19] if not n else [5, 11, 17]
            padded = torch.nn.utils.rnn.pad_sequence(coords, batch_first=True)
            with pytest.raises(ValueError, match="Padded heavy_coords"):
                store(batch["ids"], padded[..., :2])
            energies = store(
                batch["ids"],
                padded if n else coords,
                seed=np.asarray(seeds) if n else 19,
            )
            weights = energies.new_tensor([0.7, -1.3, 0.2])
            grads = torch.autograd.grad(energies, coords, weights)
            for k, c, e, g, seed, w in zip(
                batch["ids"], coords, energies, grads, seeds, weights, strict=True
            ):
                c_ref = c.detach().clone().requires_grad_()
                e_ref = store[k](c_ref, seed=seed).squeeze(0)
                torch.testing.assert_close(e, e_ref, rtol=1e-5, atol=1e-8)
                torch.testing.assert_close(
                    g, torch.autograd.grad(e_ref, c_ref, w)[0], rtol=1e-5, atol=1e-8
                )
        assert store.stats()["loads"] == 3 and store.stats()["cache_hits"] >= 1

        single = store["ubq_a"]
        h1 = (heavy_by_key["ubq_a"] + 0.01).detach().requires_grad_()
        h2 = (heavy_by_key["ubq_a"] - 0.02).detach().requires_grad_()
        g1, g2 = torch.autograd.grad(
            (0.7 * single(h1, seed=19) + 1.3 * single(h2, seed=19)).sum(), (h1, h2)
        )
        for h, weight, grad in ((h1, 0.7, g1), (h2, 1.3, g2)):
            other = h.detach().clone().requires_grad_()
            reference = torch.autograd.grad(
                (weight * single(other, seed=19)).sum(), other
            )[0]
            torch.testing.assert_close(grad, reference, rtol=0, atol=0)

    poses_dir = EnergyTensorStore.from_poses(
        tmp_path / "from_poses_store", {"ubq_a": pose_0, "rna_a": pose_2}
    )
    with EnergyTensorStore(
        poses_dir, prefetch_workers=0, max_cached_gpu_bytes=0, device=torch_device
    ) as pstore:
        from tmol.io import MethylBranch, normalize_methyl_branches

        assert len(pstore) == 2 and pstore["ubq_a"].n_heavy > 0
        # Two replicas share their mapping but differ in methyl ordering.
        bound = pstore["ubq_a"]
        packed = bound.source_heavy_to_packed
        val = pose_0.packed_block_types.active_block_types[
            int(pose_0.block_type_ind[0, 4])
        ]
        offset = int(pose_0.block_coord_offset[0, 4])
        ids = tuple(
            offset + val.atom_to_idx[name] for name in ("CB", "CA", "CG1", "CG2")
        )
        plan = (MethylBranch("VAL", ids, 1),)
        a = bound.heavy_coords(pose_0)
        b = a.clone()
        i, j = [packed.tolist().index(k) for k in ids[-2:]]
        b[[i, j]] = a[[j, i]]
        xs = torch.stack((a, b)).requires_grad_()
        loads = pstore.stats()["loads"]
        actual = pstore.score_batch(["ubq_a"] * 2, xs, methyl_branches={"ubq_a": plan})
        assert pstore.stats()["loads"] == loads + 1
        expected = torch.cat(
            [bound(normalize_methyl_branches(x, packed, plan)[0]) for x in xs]
        )
        _assert_energy_and_grad(actual, expected, xs)

        # A resident plan can have multiple keys with different naming conventions.
        opposite = (MethylBranch("VAL", ids, -1),)
        with EnergyTensorStore.from_bound(
            {"a": {}, "b": {}}, {"a": bound, "b": bound}
        ) as hot:
            branches = {"a": plan, "b": opposite}
            with torch.inference_mode():
                hot.score_batch(["b"], [b], methyl_branches=branches)
            for x in (xs, xs.flip(0)):
                actual = hot.score_batch(["a", "b"], x, methyl_branches=branches)
                expected = torch.cat(
                    [
                        bound(normalize_methyl_branches(h, packed, p)[0])
                        for h, p in zip(x, (plan, opposite), strict=True)
                    ]
                )
                _assert_energy_and_grad(actual, expected, x)

    pdb_dir = tmp_path / "raw_pdbs"
    pdb_dir.mkdir()
    _write_crop(pdb_dir / "short_ubq.pdb", ubq_pdb, 5)
    files_dir = EnergyTensorStore.from_files(
        tmp_path / "from_files_store", pdb_dir, device=torch_device
    )
    with EnergyTensorStore(
        files_dir, prefetch_workers=0, device=torch_device
    ) as fstore:
        # A cold inference read must leave a versioned plan for training.
        with torch.inference_mode():
            sc = fstore["short_ubq"]
        real_pose = pose_stack_from_file(
            pdb_dir / "short_ubq.pdb", optimize_hydrogens=False, device=torch_device
        )
        heavy = sc.heavy_coords(real_pose)
        with EnergyTensorStore.from_bound({"k": {}}, {"k": sc}) as hot:
            assert hot.device == heavy.device
            hot.clear_cache()
            assert hot.acquire_batch(["k", "k"]) == {"k": sc}
            torch.testing.assert_close(hot.score("k", heavy), sc(heavy))
        other = copy.copy(sc)
        other._score_dtype = torch.float32
        with pytest.raises(ValueError, match="scoring dtype"):
            EnergyTensorStore.from_bound({"a": {}, "b": {}}, {"a": sc, "b": other})
        padded = (
            torch.nn.functional.pad(heavy, (0, 0, 0, 4))[None].detach().requires_grad_()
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
    plan = _export_opth(source, _orientation_score(cpu), params)
    final = _export_scorer(
        beta2016_score_function(device=cpu).render_whole_pose_scoring_module(source),
        tuple(source.coords.shape),
        params,
    )
    params.save(tmp_path / "shared.pt")
    params = ScoringTensorParameters.load(
        tmp_path / "shared.pt", "cross-device", device=cuda
    )
    bound = _BoundTensorOptH(plan, params)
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
    _assert_energy_and_grad(got, want, live)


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
    heavy2 = heavy.detach().clone().requires_grad_(True)
    _assert_energy_and_grad(legacy_bound(heavy2, seed=7), e_ref, heavy2, heavy)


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


@requires_cuda
@pytest.mark.parametrize("chunk", [1, 16, 48])
def test_cuda_store_opth_benchmark(benchmark, ubq_pdb, tmp_path, chunk):
    """Time 48 warm lookups with OptH, scoring and heavy-coordinate backward."""
    poses = {
        str(n): pose_stack_from_file(
            ubq_pdb, residue_end=n, optimize_hydrogens=False, device=torch.device("cpu")
        )
        for n in range(28, 76, 3)
    }
    EnergyTensorStore.from_poses(tmp_path, poses)
    with EnergyTensorStore(tmp_path, device="cuda") as store:
        keys = list(poses) * 3
        seeds = list(range(48))
        coords = [
            p.coords[0].cuda()[store[k].source_heavy_to_packed]
            for k, p in poses.items()
        ]
        x = torch.nn.utils.rnn.pad_sequence(
            coords * 3, batch_first=True
        ).requires_grad_()

        def step():
            energies = [
                store(keys[i : i + chunk], x[i : i + chunk], seed=seeds[i : i + chunk])
                for i in range(0, len(keys), chunk)
            ]
            (grad,) = torch.autograd.grad(torch.cat(energies).sum(), x)
            torch.cuda.synchronize()
            return grad

        grad = benchmark.pedantic(step, rounds=9, warmup_rounds=2)
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad)
