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

_CPU = torch.device("cpu")


def _ubq_pose(ubq_pdb, end):
    return tmol.pose_stack_from_file(
        ubq_pdb, device=_CPU, residue_end=end, optimize_hydrogens=False
    )


def test_pose_streams_groups_duplicate_keys_onto_same_stream():
    assert _pose_streams(["a", "b"], []) == [None, None]
    assert (
        _pose_streams(["a", "b", "a", "c", "b"], ["s0", "s1"])
        == "s0 s1 s0 s0 s1".split()
    )


def test_energy_tensor_store_cpu_roundtrip_gradients_float64_and_errors(
    ubq_pdb, tmp_path
):
    p1, p2 = _ubq_pose(ubq_pdb, 4), _ubq_pose(ubq_pdb, 5)
    root, keys = tmp_path / "store", ["p1", "p2"]
    EnergyTensorStore.from_poses(root, {"p1": p1, "p2": p2}, optimize_hydrogens=False)

    with EnergyTensorStore(
        root, dtype=torch.float64, device=_CPU, prefetch_workers=1
    ) as s:
        assert len(s) == 2 and "p1" in s and "missing" not in s
        assert s.metadata("p1")["key"] == "p1" and s.stats()["parameter_gpu_bytes"] == 0

        s.prefetch(keys)
        plans = s.acquire_batch(keys)
        assert list(plans.keys()) == ["p1", "p2"]

        h1, h2 = (
            plans[k].heavy_coords(p).detach().clone().double().requires_grad_(True)
            for k, p in (("p1", p1), ("p2", p2))
        )
        total = s.score_batch(keys, [h1, h2], sum_terms=True)
        assert (
            total.shape == (2,)
            and total.dtype == torch.float64
            and torch.isfinite(total).all()
        )
        total.sum().backward()
        assert h1.grad is not None and torch.isfinite(h1.grad).all()
        assert h2.grad is not None and torch.isfinite(h2.grad).all()

        torch.testing.assert_close(
            s.score("p1", h1.detach(), sum_terms=True).reshape(()), total[0].detach()
        )

        det = [h1.detach(), h2.detach()]
        tw = s.score_batch(keys, det, sum_terms=False, apply_weights=True)
        tu = s.score_batch(keys, det, sum_terms=False, apply_weights=False)
        assert tw.ndim == 2 and tw.shape[0] == 2 and tu.shape == tw.shape
        torch.testing.assert_close(tw.sum(dim=-1), total.detach())

        bad = h1.detach().clone()
        bad[0, 0] = float("nan")
        with pytest.raises(
            ValueError, match="Nonfinite coordinates, energy, or gradient"
        ):
            s.score_batch(["p1"], [bad])
        with pytest.raises(TypeError, match="sequence of keys"):
            s.acquire_batch("p1")
        with pytest.raises(KeyError, match="not found"):
            s.acquire_batch(["does_not_exist"])

        moved = s.to(_CPU)
        try:
            assert len(moved) == 2
        finally:
            moved.close()

    with pytest.raises(RuntimeError, match="closed"):
        s.acquire_batch(["p1"])


def test_tensor_store_discovery_integrity_and_sqlite_index_guards(ubq_pdb, tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    for bad_in, exc, match in (
        (tmp_path / "missing_dir", FileNotFoundError, None),
        (123, TypeError, "directory path"),
        (empty_dir, ValueError, "No structure files"),
    ):
        with pytest.raises(exc, match=match):
            discover_structure_files(bad_in)  # type: ignore[arg-type]

    struct_dir = tmp_path / "structs"
    struct_dir.mkdir()
    f1, f2 = struct_dir / "a.pdb", struct_dir / "b.pdb"
    pdb_text = (
        "\n".join([ln for ln in ubq_pdb.splitlines() if ln.startswith("ATOM")][:20])
        + "\nEND\n"
    )
    for f in (f1, f2):
        f.write_text(pdb_text)
    for src, exp in (
        (struct_dir, ["a", "b"]),
        ([f1, f2], ["a", "b"]),
        (f1, ["a"]),
        ({"k1": f1}, ["k1"]),
    ):
        assert [k for k, _ in discover_structure_files(src)] == exp

    probe = tmp_path / "probe.bin"
    probe.write_bytes(b"hello world")
    assert not matches_file_spec(probe, {"bytes": 999})
    assert not matches_file_spec(probe, {"bytes": 11}, max_bytes=5)
    assert matches_file_spec(probe, {"bytes": 11}, check_sha=False, max_bytes=16)

    root = tmp_path / "sqlite_store"
    EnergyTensorStore.from_poses(
        root, {"k1": _ubq_pose(ubq_pdb, 3)}, optimize_hydrogens=False, seal=False
    )
    assert "rows_sqlite" in EnergyTensorStore.seal(root, sqlite_threshold=0)

    with EnergyTensorStore(root, device=_CPU, prefetch_workers=0) as s:
        assert isinstance(s.rows, SqliteRowMap) and list(s.rows) == ["k1"]
        row = s.rows["k1"]
        digest, rec_dir = row["digest"], root / "records"
        verify_store_record(rec_dir, row, digest, check_sha=True)

        rec_file = rec_dir / digest[:2] / row["record"]["file"]
        orig = rec_file.read_bytes()
        for data, sha, match in (
            (bytes([orig[0] ^ 0xFF]) + orig[1:], True, "SHA-256 mismatch"),
            (orig[:4], False, "Missing or truncated"),
        ):
            rec_file.write_bytes(data)
            with pytest.raises(ValueError, match=match):
                verify_store_record(rec_dir, row, digest, check_sha=sha)
        rec_file.write_bytes(orig)

        s.rows.close()
        with pytest.raises(RuntimeError, match="SQLite store is closed"):
            list(s.rows)

    for text, match in (
        ("{not valid json", "Invalid EnergyTensorStore manifest JSON"),
        (json.dumps({"schema": "wrong.v0"}), "Unsupported EnergyTensorStore schema"),
    ):
        (root / "manifest.json").write_text(text)
        with pytest.raises(ValueError, match=match):
            EnergyTensorStore(root, device=_CPU, prefetch_workers=0)
