"""CPU end-to-end, gradient, caching, and corruption-detection tests for EnergyTensorStore."""

from __future__ import annotations

import json

import pytest
import torch

import tmol
from tmol.score._energy_tensor_store import EnergyTensorStore, _pose_streams
from tmol_core.scoring.tensor_store import (
    SqliteRowMap,
    discover_structure_files,
    matches_file_spec,
    verify_store_record,
)


def _extract_heavy_coords(pose, plan):
    return plan.heavy_coords(pose).detach().clone()


def test_pose_streams_groups_duplicate_keys_onto_same_stream():
    assert _pose_streams(["a", "b"], []) == [None, None]
    pool = ["s0", "s1"]
    assert _pose_streams(["a", "b", "a", "c", "b"], pool) == [
        "s0",
        "s1",
        "s0",
        "s0",
        "s1",
    ]


def test_energy_tensor_store_cpu_roundtrip_gradients_float64_and_errors(
    ubq_pdb, tmp_path
):
    device = torch.device("cpu")
    p1 = tmol.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=4, optimize_hydrogens=False
    )
    p2 = tmol.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=5, optimize_hydrogens=False
    )

    store_root = tmp_path / "store"
    EnergyTensorStore.from_poses(
        store_root,
        {"p1": p1, "p2": p2},
        optimize_hydrogens=False,
    )

    with EnergyTensorStore(
        store_root,
        dtype=torch.float64,
        device=device,
        prefetch_workers=1,
    ) as store:
        assert len(store) == 2
        assert "p1" in store and "missing" not in store
        meta = store.metadata("p1")
        assert meta["key"] == "p1"
        assert store.stats()["parameter_gpu_bytes"] == 0

        # Prefetch + acquire_batch + score_batch with gradients and term breakdown.
        store.prefetch(["p1", "p2"])
        plans = store.acquire_batch(["p1", "p2"])
        assert list(plans.keys()) == ["p1", "p2"]

        h1 = _extract_heavy_coords(p1, plans["p1"]).double().requires_grad_(True)
        h2 = _extract_heavy_coords(p2, plans["p2"]).double().requires_grad_(True)

        total = store.score_batch(["p1", "p2"], [h1, h2], sum_terms=True)
        assert total.shape == (2,)
        assert total.dtype == torch.float64
        assert torch.isfinite(total).all()
        total.sum().backward()
        assert h1.grad is not None and torch.isfinite(h1.grad).all()
        assert h2.grad is not None and torch.isfinite(h2.grad).all()

        # Single-key score matches score_batch.
        single = store.score("p1", h1.detach(), sum_terms=True)
        torch.testing.assert_close(single.reshape(()), total[0].detach())

        # Per-term weighted and unweighted outputs sum to total.
        terms_weighted = store.score_batch(
            ["p1", "p2"],
            [h1.detach(), h2.detach()],
            sum_terms=False,
            apply_weights=True,
        )
        terms_unweighted = store.score_batch(
            ["p1", "p2"],
            [h1.detach(), h2.detach()],
            sum_terms=False,
            apply_weights=False,
        )
        assert terms_weighted.ndim == 2 and terms_weighted.shape[0] == 2
        assert terms_unweighted.shape == terms_weighted.shape
        torch.testing.assert_close(terms_weighted.sum(dim=-1), total.detach())

        # Nonfinite heavy coordinates raise ValueError.
        bad = h1.detach().clone()
        bad[0, 0] = float("nan")
        with pytest.raises(
            ValueError, match="Nonfinite coordinates, energy, or gradient"
        ):
            store.score_batch(["p1"], [bad])

        # String key to acquire_batch raises TypeError; unknown key raises KeyError.
        with pytest.raises(TypeError, match="sequence of keys"):
            store.acquire_batch("p1")
        with pytest.raises(KeyError, match="not found"):
            store.acquire_batch(["does_not_exist"])

        # Re-creating via .to(cpu) preserves functionality.
        moved = store.to(device)
        try:
            assert len(moved) == 2
        finally:
            moved.close()

    # Closed store rejects further operations.
    with pytest.raises(RuntimeError, match="closed"):
        store.acquire_batch(["p1"])


def test_tensor_store_discovery_integrity_and_sqlite_index_guards(ubq_pdb, tmp_path):
    # discover_structure_files error and directory/sequence/mapping paths.
    with pytest.raises(FileNotFoundError):
        discover_structure_files(tmp_path / "missing_dir")
    with pytest.raises(TypeError, match="directory path"):
        discover_structure_files(123)  # type: ignore[arg-type]
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No structure files"):
        discover_structure_files(empty_dir)

    struct_dir = tmp_path / "structs"
    struct_dir.mkdir()
    f1 = struct_dir / "a.pdb"
    f2 = struct_dir / "b.pdb"
    lines = [ln for ln in ubq_pdb.splitlines() if ln.startswith("ATOM")][:20]
    f1.write_text("\n".join(lines) + "\nEND\n")
    f2.write_text("\n".join(lines) + "\nEND\n")
    assert [k for k, _ in discover_structure_files(struct_dir)] == ["a", "b"]
    assert [k for k, _ in discover_structure_files([f1, f2])] == ["a", "b"]
    assert [k for k, _ in discover_structure_files(f1)] == ["a"]
    assert [k for k, _ in discover_structure_files({"k1": f1})] == ["k1"]

    # matches_file_spec size / max_bytes / sha checks.
    probe = tmp_path / "probe.bin"
    probe.write_bytes(b"hello world")
    assert not matches_file_spec(probe, {"bytes": 999})
    assert not matches_file_spec(probe, {"bytes": 11}, max_bytes=5)
    assert matches_file_spec(probe, {"bytes": 11}, check_sha=False, max_bytes=16)

    # Seal with sqlite_threshold=0 to exercise SqliteRowMap and record verification.
    p1 = tmol.pose_stack_from_file(
        ubq_pdb, device=torch.device("cpu"), residue_end=3, optimize_hydrogens=False
    )
    store_root = tmp_path / "sqlite_store"
    EnergyTensorStore.from_poses(
        store_root, {"k1": p1}, optimize_hydrogens=False, seal=False
    )
    manifest = EnergyTensorStore.seal(store_root, sqlite_threshold=0)
    assert "rows_sqlite" in manifest

    with EnergyTensorStore(
        store_root, device=torch.device("cpu"), prefetch_workers=0
    ) as s:
        assert isinstance(s.rows, SqliteRowMap)
        assert list(s.rows) == ["k1"]
        row = s.rows["k1"]
        digest = row["digest"]
        rec_dir = store_root / "records"
        verify_store_record(rec_dir, row, digest, check_sha=True)

        # Tamper with record bytes -> SHA mismatch, then truncate -> missing/truncated error.
        rec_file = rec_dir / digest[:2] / row["record"]["file"]
        orig = rec_file.read_bytes()
        rec_file.write_bytes(bytes([orig[0] ^ 0xFF]) + orig[1:])
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            verify_store_record(rec_dir, row, digest, check_sha=True)
        rec_file.write_bytes(orig[:4])
        with pytest.raises(ValueError, match="Missing or truncated"):
            verify_store_record(rec_dir, row, digest, check_sha=False)
        rec_file.write_bytes(orig)

        s.rows.close()
        with pytest.raises(RuntimeError, match="SQLite store is closed"):
            list(s.rows)

    # Corrupt manifest JSON fails loudly.
    (store_root / "manifest.json").write_text("{not valid json")
    with pytest.raises(ValueError, match="Invalid EnergyTensorStore manifest JSON"):
        EnergyTensorStore(store_root, device=torch.device("cpu"), prefetch_workers=0)

    # Wrong schema fails loudly.
    (store_root / "manifest.json").write_text(json.dumps({"schema": "wrong.v0"}))
    with pytest.raises(ValueError, match="Unsupported EnergyTensorStore schema"):
        EnergyTensorStore(store_root, device=torch.device("cpu"), prefetch_workers=0)
