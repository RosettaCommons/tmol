import copy

import pytest
import torch

from tmol import (
    ScoreFunction,
    beta2016_score_function,
    pack_rotamers,
    pose_stack_from_file,
)
from tmol.io.details._build_missing_leaf_atoms import _build_missing_leaf_atoms
from tmol.pack import PreparedOptHTask
from tmol.score import (
    EnergyTensorPlan,
    EnergyTensorStore,
    ScoringTensorParameters,
)
from tmol.tests.pack.test_tensor_opth_conformers import _orientation_score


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
    pbt = pose.packed_block_types
    types = pose.block_type_ind64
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
    assert plan.to(torch_device)._state["schema"] == "tmol.energy-tensors.v1"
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
    other_head = bound.fork()
    assert other_head.scorer is not bound.scorer
    task = PreparedOptHTask(pose, flip_NHQ=False)
    for displacement in (0.0, 0.031):
        heavy = pose.coords[0, source]
        heavy = heavy + displacement * heavy.sin()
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
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = (
            torch.cuda.get_rng_state(torch_device)
            if torch_device.type == "cuda"
            else None
        )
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
            torch.testing.assert_close(actual[0, source], heavy, rtol=0, atol=0)
            assert torch.equal(torch.random.get_rng_state(), cpu_rng)
            if cuda_rng is not None:
                assert torch.equal(torch.cuda.get_rng_state(torch_device), cuda_rng)
            live = actual.double().requires_grad_()
            want = scorer(live)
            got = bound.scorer(live)
            # A second head must not overwrite saved native derivatives.
            other_live = (actual + 0.01 * actual.sin()).double().requires_grad_()
            other = other_head.scorer(other_live)
            torch.autograd.grad(other.sum(), other_live)
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)
            torch.testing.assert_close(
                torch.autograd.grad(got.sum(), live)[0],
                torch.autograd.grad(want.sum(), live)[0],
                rtol=1e-5,
                atol=1e-8,
            )
    with pytest.raises(ValueError, match="layout"):
        bound.complete(heavy[:-1])
    with pytest.raises(ValueError, match="layout"):
        bound.optimize_hydrogens(actual.double(), seed=73)


def test_minimal_single_file_and_self_contained_plan(ubq_pdb, torch_device, tmp_path):
    pose = pose_stack_from_file(
        ubq_pdb,
        residue_end=10,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    # 1. Shared-parameters 2-line pattern (automatic runtime_id, direct path load)
    params = ScoringTensorParameters()
    EnergyTensorPlan.from_pose(pose, params).save(tmp_path / "1ubq.bin")
    params.save(tmp_path / "parameters.pt")

    loaded_params = ScoringTensorParameters.load(
        tmp_path / "parameters.pt", device=torch_device
    )
    scorer = EnergyTensorPlan.load(tmp_path / "1ubq.bin", loaded_params)

    # 2. Self-contained single-file pattern (no separate parameters.pt)
    EnergyTensorPlan.from_pose(pose).save(tmp_path / "standalone.bin")
    standalone = EnergyTensorPlan.load(tmp_path / "standalone.bin", device=torch_device)

    source = scorer.source_heavy_to_packed
    heavy = (
        (pose.coords[0, source] + 0.015 * pose.coords[0, source].sin())
        .detach()
        .requires_grad_()
    )
    heavy_2 = heavy.detach().clone().requires_grad_()

    e1 = scorer(heavy, seed=42)
    e2 = standalone(heavy_2, seed=42)
    g1 = torch.autograd.grad(e1.sum(), heavy)[0]
    g2 = torch.autograd.grad(e2.sum(), heavy_2)[0]
    torch.testing.assert_close(e1, e2, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(g1, g2, rtol=1e-5, atol=1e-8)


def test_energy_tensor_store_whole_dataset_sharded_sqlite_and_prefetch(
    ubq_pdb, rna_pdb, torch_device, tmp_path
):
    # Prepare 3 distinct structures across 2 shards, seal with SQLite index,
    # stream via prefetch_loader, and backprop through score_batch.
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
                    row = writer.add_pose(key, pose, metadata={"tag": key})
                    writer.update_metadata(key, {"reentrant_lock_ok": True})
                # Canonical residue tables are shared in parameters, keeping records compact.
                assert row["record"]["decoded_bytes"] < 1_000_000

    manifest = EnergyTensorStore.seal(store_dir, sqlite_threshold=2)
    assert "rows_sqlite" in manifest and manifest["rows_sqlite"]["count"] == 3
    # Sealing again is idempotent.
    assert EnergyTensorStore.seal(store_dir, sqlite_threshold=2) == manifest

    with EnergyTensorStore(
        store_dir,
        max_cached_gpu_bytes=64 * 2**20,
        prefetch_workers=2,
        device=torch_device,
    ) as store:
        assert len(store) == 3
        assert "ubq_a" in store and store.metadata("ubq_a")["tag"] == "ubq_a"

        heavy_by_key = {}
        for key, pose in dataset_items:
            idx = store[key].source_heavy_to_packed
            heavy_by_key[key] = pose.coords[0, idx].detach()

        batches = [
            {"ids": ["ubq_a", "rna_a", "ubq_a"]},
            {"ids": ["ubq_b", "ubq_a"]},
        ]
        seen = 0
        for batch in store.prefetch_loader(batches, "ids"):
            coords = [
                (heavy_by_key[k] + (0.01 + 0.003 * j) * heavy_by_key[k].sin())
                .detach()
                .requires_grad_()
                for j, k in enumerate(batch["ids"])
            ]
            energies = store(batch["ids"], coords, seed=19)
            assert energies.shape == (len(batch["ids"]),)
            assert energies.dtype == torch.float64
            grads = torch.autograd.grad(energies.sum(), coords)
            for k, c, e, g in zip(batch["ids"], coords, energies, grads):
                c_ref = c.detach().clone().requires_grad_()
                e_ref = store[k](c_ref, seed=19).squeeze(0)
                g_ref = torch.autograd.grad(e_ref.sum(), c_ref)[0]
                torch.testing.assert_close(e, e_ref, rtol=1e-5, atol=1e-8)
                torch.testing.assert_close(g, g_ref, rtol=1e-5, atol=1e-8)
            seen += 1
        assert seen == 2
        assert store.stats()["loads"] == 3
        assert store.stats()["cache_hits"] >= 1

        # Multi-head backward on a single BoundEnergyTensors instance without .fork()
        single = store["ubq_a"]
        h1 = (heavy_by_key["ubq_a"] + 0.01).detach().requires_grad_()
        h2 = (heavy_by_key["ubq_a"] - 0.02).detach().requires_grad_()
        combined = 0.7 * single(h1, seed=19) + 1.3 * single(h2, seed=19)
        g1, g2 = torch.autograd.grad(combined.sum(), (h1, h2))
        h1_ref = h1.detach().clone().requires_grad_()
        h2_ref = h2.detach().clone().requires_grad_()
        g1_ref = torch.autograd.grad((0.7 * single(h1_ref, seed=19)).sum(), h1_ref)[0]
        g2_ref = torch.autograd.grad((1.3 * single(h2_ref, seed=19)).sum(), h2_ref)[0]
        torch.testing.assert_close(g1, g1_ref, rtol=0, atol=0)
        torch.testing.assert_close(g2, g2_ref, rtol=0, atol=0)

    # Also verify 1-line EnergyTensorStore.from_files on a directory of PDB files.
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
    files_store_dir = EnergyTensorStore.from_files(
        tmp_path / "from_files_store", pdb_dir, device=torch_device
    )
    with EnergyTensorStore(
        files_store_dir, prefetch_workers=0, device=torch_device
    ) as fstore:
        assert "short_ubq" in fstore
        sc = fstore["short_ubq"]
        n_h = sc.source_heavy_to_packed.numel()
        # Re-use real heavy coords in the leading n_h slice
        real_pose = pose_stack_from_file(
            pdb_dir / "short_ubq.pdb",
            optimize_hydrogens=False,
            device=torch_device,
        )
        padded_input = (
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
        eb = fstore.score_batch(["short_ubq"], padded_input, seed=7)
        assert eb.shape == (1,) and torch.isfinite(eb).all()
        gb = torch.autograd.grad(eb.sum(), padded_input)[0]
        assert gb[0, :n_h].abs().sum() > 0
        assert gb[0, n_h:].abs().max() == 0
