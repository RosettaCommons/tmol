"""Index and prefetch contracts shared by both score frontends."""

from collections import Counter
from contextlib import closing
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from tmol_core.pack.tensor_opth import opth_atom_layout, validate_seed
from tmol_core.scoring import tensor_store as ts


class _Store(ts.BaseEnergyTensorStore):
    def __init__(self, budget, cache_bytes=0):
        self.loads = Counter()
        self.rows = {k: {"record": {"decoded_bytes": 1}} for k in ("aa", "bb", "cc")}
        self.device = None
        self._init_cache(cache_bytes, budget, 1)

    def _load_plan_worker(self, key):
        self.loads[key] += 1
        return SimpleNamespace(source_heavy_to_packed=None, fork=lambda: key), None

    def _bind_plan(self, key, plan):
        return plan

    def _is_gpu_device(self):
        return False


def test_overlapping_prefetch():
    with _Store(2) as store:
        store.prefetch(["aa", "bb"])
        store.prefetch(["bb", "aa", "bb"])
        assert list(store._prefetched) == ["aa", "bb"]
        assert store._prefetched_bytes == 2
        with pytest.raises(ValueError, match="max_batch_bytes"):
            store.acquire_batch(["aa", "bb", "cc"])
        assert len(store.acquire_batch(["aa", "bb", "aa"])) == 2
        assert store.loads == {"aa": 1, "bb": 1}
        assert store._prefetched_bytes == 0


def test_eviction_during_acquisition_keeps_returned_plans_independent():
    with _Store(2, cache_bytes=1) as store:
        store.prefetch(["aa"])
        borrowed = store._acquire_batch(["aa"])["aa"]

        def load(key):
            # Another reader can evict aa while this batch waits for bb.
            store.clear_cache()
            return store._load_plan_worker(key)[0]

        store._load_sync = load
        assert store.acquire_batch(["aa", "bb"])["aa"] is not borrowed


@pytest.mark.parametrize("budget,cache", [(1, 0), (2, 2)])
def test_fast_prefetch_keeps_current_batch(budget, cache):
    # Wait for the worker so the next request can race ahead of consumption.
    with _Store(budget, cache_bytes=cache) as store:

        def loader():
            yield {"ids": ["aa"]}
            store._prefetched["aa"][1].result()
            # A cache hit for aa must not put it ahead of bb in the result.
            yield {"ids": ["bb", "aa"] if cache else ["bb"]}

        for batch in store.prefetch_loader(loader()):
            keys = batch["ids"]
            assert list(store.acquire_batch(keys)) == keys
        assert store.loads == {"aa": 1, "bb": 1}
        assert store._prefetch_hits == 2


def test_abandoned_iterator_and_invalid_batches_do_not_poison_next_read():
    with _Store(1) as store:
        it = store.prefetch_loader(["aa", "bb"], lambda key: key)
        assert next(it) == "aa"
        it.close()
        assert store._deferred_keys is None
        store.prefetch(["aa", "cc"])
        with pytest.raises(ValueError, match="max_batch_bytes"):
            store.acquire_batch(["aa", "cc"])
        with pytest.raises(KeyError, match="not found"):
            store.acquire_batch([""])
        assert list(store.acquire_batch(["aa"])) == ["aa"]
        assert store.loads == {"aa": 1}


def test_bulk_preparation_rejects_ambiguous_keys_before_writing(tmp_path):
    pdb, cif = tmp_path / "a.pdb", tmp_path / "a.cif"
    pdb.touch()
    cif.touch()
    for files in (
        tmp_path,
        [pdb, cif],
        {1: pdb, "1": cif},
        {"a": pdb, ts.storage_digest("a"): cif},
    ):
        with pytest.raises(ValueError, match="Duplicate"):
            ts.discover_structure_files(files)
    assert ts.discover_structure_files({"a": pdb, "b": cif}) == [("a", pdb), ("b", cif)]
    with pytest.raises(ValueError, match="Duplicate"):
        _Store.from_poses(tmp_path / "store", [("a", None), ("a", None)])
    assert not (tmp_path / "store").exists()


def test_bulk_preparation_uses_structure_extensions_and_relative_keys(tmp_path):
    subdir = tmp_path / "set.1"
    subdir.mkdir()
    names = ("a.ent", "b.v2.pdb.gz", "c.cif.gzip", "d.mmcif.zst", "e.bcif")
    files = [subdir / name for name in names]
    for path in [*files, subdir / "readme.gz", subdir / "extra.mol2"]:
        path.touch()
    keys = ["a", "b.v2", "c", "d", "e"]
    assert ts.discover_structure_files(tmp_path) == [
        (f"set.1/{key}", path) for key, path in zip(keys, files, strict=True)
    ]
    assert ts.discover_structure_files(files) == list(zip(keys, files, strict=True))
    assert ts.discover_structure_files(files[1]) == [("b.v2", files[1])]
    (subdir / "b.v2.pdb").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        ts.discover_structure_files(tmp_path)


@pytest.mark.parametrize(
    "field", ["schema", "runtime_id", "parameters", "rows", "rows_sqlite"]
)
def test_manifest_metadata_cannot_replace_store_fields(tmp_path, field):
    root = tmp_path / "store"
    for prepare in (_Store.writer, _Store.seal):
        with pytest.raises(ValueError, match=f"manifest_extra.*{field}"):
            prepare(root, runtime_id="test", manifest_extra={field: "custom"})
        assert not root.exists()


def test_sqlite_row_count_and_iteration(tmp_path):
    rows = {str(i): {"id": str(i)} for i in range(2050)}
    spec = ts.write_sqlite_index(tmp_path, rows.items())
    path = tmp_path / spec["file"]
    with pytest.raises(ValueError, match="count differs"):
        ts.SqliteRowMap(path, expected_count=len(rows) + 1)
    with closing(ts.SqliteRowMap(path, expected_count=len(rows))) as index:
        keys = iter(index)
        assert index[next(keys)] == {"id": "0"}
        assert set(keys) == set(rows) - {"0"}
        assert index.get("missing") is None
        assert dict(index) == rows


def test_sqlite_close_during_read(tmp_path):
    class RowMap(ts.SqliteRowMap):
        def _query_row(self, key):
            row = super()._query_row(key)
            self.close()  # After releasing the query lock, before LRU insertion.
            return row

    spec = ts.write_sqlite_index(tmp_path, [("a", {"id": "a"})])
    with closing(RowMap(tmp_path / spec["file"], expected_count=1)) as rows:
        assert rows["a"] == {"id": "a"}
        with pytest.raises(RuntimeError, match="closed"):
            _ = rows["a"]


def test_ragged_layout_cache_does_not_pin_plans():
    class Plan:
        def __init__(self, *counts):
            self._rot_np = {
                "n_rots_for_pose": np.array([sum(counts)]),
                "n_rots_for_block": np.array([counts]),
                "rot_offset_for_block": (np.cumsum(counts) - counts)[None],
                "block_ind_for_rot": np.repeat(np.arange(len(counts)), counts),
            }

    def build(data, device):
        return data

    with _Store(1, cache_bytes=1) as store:
        a, b = Plan(1, 2, 3), Plan(2, 1)
        packed = store._pack_batch(build, [a, b])
        assert store._pack_batch(build, [a, b]) is not packed
        graph, shifts = packed
        size = shifts.nbytes + sum(x.nbytes for x in graph.values())
        store.max_cached_gpu_bytes = size
        packed = store._pack_batch(build, [a, b])
        assert store.stats()["cached_gpu_bytes"] == size
        assert store._pack_batch(build, [a, b]) is packed
        assert store._pack_batch(build, [b, a]) is not packed
        assert store._pack_batch(build, [a, b]) is not packed

        # A newly acquired plan takes priority over cached batch layouts.
        store.prefetch(["aa"])
        store.acquire_batch(["aa"])
        assert store.stats()["cached_gpu_bytes"] == 1
        store._pack_batch(build, [a, b])
        assert store.stats()["cached_gpu_bytes"] == 1
        store.max_cached_gpu_bytes = size + 1
        store._pack_batch(build, [a, b])
        assert store.stats()["cached_gpu_bytes"] == size + 1
        old = ref(a)
        del a
        assert old() is None
        store.clear_cache()
        assert store.stats()["cached_gpu_bytes"] == 0

    np.testing.assert_array_equal(shifts[:, :, 0], [[0, 0, 0], [1, 6, 6]])
    np.testing.assert_array_equal(graph["n_rots_for_block"], [[1, 2, 3], [2, 1, 0]])
    np.testing.assert_array_equal(graph["rot_offset_for_block"], [[0, 1, 3], [6, 8, 0]])
    np.testing.assert_array_equal(graph["pose_for_rot"], [0] * 6 + [1] * 3)
    np.testing.assert_array_equal(
        graph["block_ind_for_rot"], [0, 1, 1, 2, 2, 2, 0, 0, 1]
    )


def test_opth_selection_in_pose_order():
    rot = {
        "n_rots_for_block": np.array([[1, 2, 3]]),
        "rot_offset_for_block": np.array([[0, 1, 3]]),
    }
    topo = {
        "block_for_atom": [0, 1, 1, 2],
        "atom_in_block": [0, 0, 1, 0],
        "destination": [1, 0, 3, 2],
    }
    base, stride, slot = opth_atom_layout(rot, [0, 1, 3, 5, 6, 7], topo)
    np.testing.assert_array_equal(base + stride * np.array([1, 2])[slot], [3, 0, 7, 4])
    with pytest.raises(ValueError, match="layout"):
        opth_atom_layout(rot, [0, 1, 4, 5, 6, 7], topo)


def test_legacy_nested_metadata_cannot_override_record():
    with _Store(1) as store:
        store.rows["aa"].update(n_heavy=4, metadata={"n_heavy": 8, "tag": "abc"})
        row = store.metadata("aa")
        assert row["n_heavy"] == 4 and row["tag"] == "abc"


def test_metadata_edits_do_not_change_cached_rows():
    with _Store(1) as store:
        store.rows["aa"]["tags"] = ["train"]
        row = store.metadata("aa")
        row["tags"].append("local")
        row["record"]["decoded_bytes"] = 2
        assert store.metadata("aa")["tags"] == ["train"]
        store.prefetch(["aa"])
        assert list(store.acquire_batch(["aa"])) == ["aa"]


def test_validate_seed_rejects_non_int_and_out_of_range():
    for good in (-(1 << 63), -1, 0, 42, (1 << 64) - 1, np.int64(7), np.uint64(9)):
        assert validate_seed(good) == int(good)
    for bad in (
        True,
        False,
        1.5,
        "42",
        b"42",
        None,
        -(1 << 63) - 1,
        1 << 64,
        1 << 100,
    ):
        with pytest.raises(ValueError, match="seed"):
            validate_seed(bad)


def test_closed_store_rejects_operations():
    store = _Store(1, cache_bytes=1)
    store.prefetch(["aa"])
    assert list(store.acquire_batch(["aa"])) == ["aa"]
    store.close()
    store.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        store.prefetch(["aa"])
    with pytest.raises(RuntimeError, match="closed"):
        store.acquire_batch(["aa"])
    with pytest.raises(RuntimeError, match="closed"):
        store.metadata("aa")
    with pytest.raises(RuntimeError, match="closed"):
        _ = store["aa"]
    with pytest.raises(RuntimeError, match="closed"):
        _ = "aa" in store


def test_close_during_load_keeps_cache_empty():
    store = _Store(1, cache_bytes=1)

    def load(key):
        # Close after decoding but before the reader takes the binding lock.
        plan, _ = store._load_plan_worker(key)
        store.close()
        return plan

    store._load_sync = load
    with pytest.raises(RuntimeError, match="closed"):
        store.acquire_batch(["aa"])
    assert store.stats()["cached_entries"] == 0


def test_sqlite_row_map_rejects_oversized_compressed_payload(tmp_path):
    spec = ts.write_sqlite_index(tmp_path, [("large", {"a": "x" * 65536})])
    db = tmp_path / spec["file"]
    with closing(ts.SqliteRowMap(db, expected_count=1, max_row_bytes=4096)) as rows:
        with pytest.raises(ValueError, match="exceeds limit"):
            _ = rows["large"]


def test_sqlite_index_rejects_unreadable_rows_before_replacement(tmp_path, monkeypatch):
    # The compact JSON {"a":"xxxxxxxx"} fits the limit exactly.
    monkeypatch.setattr(ts, "HEADER_LIMIT", 16)
    spec = ts.write_sqlite_index(tmp_path, [("ok", {"a": "x" * 8})])
    with pytest.raises(ValueError, match="large.*16 bytes"):
        ts.write_sqlite_index(tmp_path, [("large", {"a": "x" * 9})])
    assert ts.matches_file_spec(tmp_path / spec["file"], spec)


@pytest.mark.filterwarnings(
    "ignore:This process.*multi-threaded.*fork:DeprecationWarning"
)
def test_store_and_sqlite_row_map_reset_after_fork(tmp_path):
    import os
    import signal

    if not hasattr(os, "fork"):
        pytest.skip("os.fork is unavailable on this platform")

    def in_child(action):
        pid = os.fork()
        if pid == 0:
            signal.alarm(10)
            try:
                action()
            except BaseException:
                os._exit(2)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0

    class ForkStore(_Store):
        def _load_sync(self, key):
            return self._load_plan_worker(key)[0]

    with ForkStore(budget=2, cache_bytes=2) as store:
        rows = ((k, dict(v, key=k)) for k, v in store.rows.items())
        spec = ts.write_sqlite_index(tmp_path, rows)
        store.rows = ts.SqliteRowMap(tmp_path / spec["file"], expected_count=3)
        store.prefetch(["aa"])
        assert store["aa"] == "aa"
        cached = store.rows["aa"]
        store.prefetch(["bb"])

        def read():
            # A cache hit must also reset the child's SQLite connection.
            assert store.rows["aa"] is not cached
            assert store.stats()["cached_entries"] == 0
            assert sorted(store.rows) == ["aa", "bb", "cc"]
            assert store["bb"] == "bb"
            store.prefetch(["cc"])
            assert store["cc"] == "cc"
            assert store.metadata("cc")["key"] == "cc"
            store.close()

        in_child(read)
        in_child(store.close)
        assert store.rows["aa"] is cached
        assert store["bb"] == "bb"
        assert store["cc"] == "cc"


def test_sharded_file_rejects_archive_escape(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    with pytest.raises(ValueError, match="leaves its archive"):
        ts.sharded_file(records, "..", "outside.bin")
    with pytest.raises(ValueError, match="leaves its archive"):
        ts.sharded_file(records, "ab" * 32, "../outside.bin")
    with pytest.raises(ValueError, match="leaves its archive"):
        ts.sharded_file(records, "ab" * 32, "../../outside.bin")
    shard = records / "ab"
    shard.mkdir()
    link = shard / "linked.bin"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="leaves its archive"):
        ts.sharded_file(records, "ab" * 32, "linked.bin")


def test_tensor_energy_record_parsing_and_corruption_guards(tmp_path):
    """Compressed tensor records validate specs, frames, headers, and payload bounds."""
    import hashlib
    import json
    import zstandard

    from tmol_core.scoring import tensor_energy as te

    archive = tmp_path / "archive"
    archive.mkdir()
    rec = archive / "sample.bin"
    arrays = {"x": np.arange(6, dtype=np.float32).reshape(2, 3), "i": np.array([1, 2])}
    meta = te.write_tensor_record(rec, arrays)
    assert te.is_zstd_tensor_record(rec)

    def _alloc(size: int):
        buf = np.empty(size, dtype=np.uint8)
        return buf, memoryview(buf)

    # Valid roundtrips via spec, plain path with compute_sha256, and file_spec.
    decoded_spec, nbytes_spec = te.read_record_numpy(archive, spec=meta)
    np.testing.assert_array_equal(decoded_spec["x"], arrays["x"])
    np.testing.assert_array_equal(decoded_spec["i"], arrays["i"])
    assert nbytes_spec == (
        te.aligned_offset(arrays["x"].nbytes) + te.aligned_offset(arrays["i"].nbytes)
    )

    tree, checked, _buf, comp_len, digest = te.read_record_into(
        rec, _alloc, compute_sha256=True
    )
    assert tree is not None and len(checked) == 2
    assert comp_len == meta["bytes"] and digest == meta["sha256"]

    decoded_fs, _ = te.read_record_numpy(
        rec, file_spec={"bytes": meta["bytes"], "sha256": meta["sha256"]}
    )
    np.testing.assert_array_equal(decoded_fs["x"], arrays["x"])
    np.testing.assert_array_equal(decoded_fs["i"], arrays["i"])

    # Checksummed zstd frame also passes single-frame verification end to end.
    comp = rec.read_bytes()
    raw_bytes = zstandard.ZstdDecompressor().decompress(comp)
    cs_rec = archive / "checksummed.bin"
    cs_rec.write_bytes(
        zstandard.ZstdCompressor(write_checksum=True).compress(raw_bytes)
    )
    decoded_cs, _ = te.read_record_numpy(cs_rec)
    np.testing.assert_array_equal(decoded_cs["x"], arrays["x"])
    np.testing.assert_array_equal(decoded_cs["i"], arrays["i"])

    # Bad spec dicts, path escapes, budget violations, checksum mismatches.
    for bad_spec, match in [
        ({"file": "sample.bin"}, "specification"),
        ({**meta, "file": "../sample.bin"}, "specification"),
        ({**meta, "bytes": 0}, "byte budget"),
        ({**meta, "decoded_bytes": 4}, "byte budget"),
        ({**meta, "sha256": "0" * 64}, "checksum differs"),
    ]:
        with pytest.raises(ValueError, match=match):
            te.read_record_numpy(archive, spec=bad_spec)

    # Symlink escaping archive directory stays strictly inside tmp_path.
    outside = tmp_path / "outside.bin"
    outside.write_bytes(comp)
    escape = archive / "escape.bin"
    escape.symlink_to(outside)
    with pytest.raises(ValueError, match="leaves its archive"):
        te.read_record_numpy(archive, spec={**meta, "file": "escape.bin"})

    # file_spec & plain-file guards.
    with pytest.raises(ValueError, match="missing, oversized, or checksum differs"):
        te.read_record_numpy(
            rec, file_spec={"bytes": meta["bytes"] + 1, "sha256": meta["sha256"]}
        )
    with pytest.raises(ValueError, match="missing, oversized, or checksum differs"):
        te.read_record_numpy(
            rec, file_spec={"bytes": meta["bytes"], "sha256": "f" * 64}
        )
    with pytest.raises(FileNotFoundError):
        te.read_record_numpy(archive / "missing.bin")
    with pytest.raises(ValueError, match="byte budget"):
        te.read_record_numpy(rec, max_bytes=1)

    # Corrupt zstd, trailing extra frame, reserved block type, truncated frame.
    bad_frame_path = archive / "bad_frame.bin"
    for bad_frame in [
        b"not-zstd-data",
        b"bad",
        comp + comp,
        comp[:4] + b"\xff",
        comp[: zstandard.frame_header_size(comp)] + b"\x06\x00\x00",  # btype=3
        comp[:-2],
    ]:
        bad_frame_path.write_bytes(bad_frame)
        with pytest.raises(ValueError, match="Invalid compressed"):
            te.read_record_numpy(bad_frame_path)

    # Content-size mismatch (unknown content size / wrong budget).
    no_size = archive / "nosize.bin"
    cctx = zstandard.ZstdCompressor()
    with cctx.stream_writer(no_size.open("wb")) as sw:
        sw.write(raw_bytes)
    with pytest.raises(ValueError, match="decoded size or window differs"):
        te.read_record_numpy(no_size)

    # Header JSON & layout validation guards through public read_record_numpy.
    bad_hdr_path = archive / "bad_hdr.bin"
    for bad_hdr, width, match in [
        (b"{not json", 0, "Invalid tensor record header"),
        (b"[NaN, []]", 0, "Invalid tensor record header"),
        (b"{}", 0, "Invalid tensor record index"),
        (
            json.dumps([[], [[0, [2], "bad_dtype"]]]).encode(),
            8,
            "Invalid tensor record layout",
        ),
        (json.dumps([[], [[0, [10], "float32"]]]).encode(), 8, "extends beyond"),
        (json.dumps([[], [[0, [1], "float32"]]]).encode(), 128, "trailing or missing"),
    ]:
        hlen = len(bad_hdr)
        start = te.aligned_offset(hlen + 8)
        payload = (
            hlen.to_bytes(8, "little")
            + bad_hdr
            + b"\x00" * (start - 8 - hlen)
            + b"\x00" * width
        )
        bad_hdr_path.write_bytes(cctx.compress(payload))
        with pytest.raises(ValueError, match=match):
            te.read_record_numpy(bad_hdr_path)

    # Oversized header inside a valid zstd frame triggers read_record_into guard.
    bad_rec = archive / "bad_hdr_size.bin"
    bad_payload = (te.HEADER_LIMIT + 1).to_bytes(8, "little") + b"\x00" * 16
    bad_rec.write_bytes(cctx.compress(bad_payload))
    with pytest.raises(ValueError, match="header size"):
        te.read_record_numpy(bad_rec)
    assert hashlib.sha256(comp).hexdigest() == meta["sha256"]


def test_reusable_sealed_manifest_validation_and_row_layouts(tmp_path):
    """reusable_sealed_manifest rejects stale/malformed manifests and accepts valid flat/sqlite layouts."""
    import hashlib
    import json

    root = tmp_path / "store"
    root.mkdir()
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {}) is None

    mf_path = root / "manifest.json"
    mf_path.write_text("{bad json")
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {}) is None

    mf_path.write_text("[]")
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {}) is None

    mf_path.write_text(json.dumps({"parameters": "bad"}))
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {}) is None

    pfile = root / "parameters.bin"
    pbytes = b"0123456789"
    pfile.write_bytes(pbytes)
    pspec = {
        "bytes": len(pbytes),
        "sha256": hashlib.sha256(pbytes).hexdigest(),
        "file": "parameters.bin",
        "nbytes": 10,
    }
    base_mf = {
        "schema": ts.TENSOR_STORE_SCHEMA,
        "runtime_id": "rt",
        "parameters": pspec,
        "rows": {"k1": {"id": "k1"}},
    }
    mf_path.write_text(json.dumps(base_mf))
    # Missing rows/ directory returns None.
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {}) is None

    rows_dir = root / "rows"
    rows_dir.mkdir()
    # Empty rows/ returns None.
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {}) is None

    # Flat row file matches inline manifest when n_rows <= thresh.
    (rows_dir / "k1.json").write_text('{"id":"k1"}')
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {}) == base_mf
    # Extra field mismatch invalidates reuse.
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {"tag": "v2"}) is None

    # When n_rows > thresh, sqlite index is checked.
    shard = rows_dir / "ab"
    shard.mkdir()
    (shard / "k2.json").write_text('{"id":"k2"}')
    (shard / "k3.json").write_text('{"id":"k3"}')
    sq = ts.write_sqlite_index(
        root, [("k1", {"id": "k1"}), ("k2", {"id": "k2"}), ("k3", {"id": "k3"})]
    )
    sqlite_mf = {**base_mf, "rows_sqlite": sq}
    sqlite_mf.pop("rows")
    mf_path.write_text(json.dumps(sqlite_mf))
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {}) == sqlite_mf

    # .unsealed marker invalidates reuse.
    (root / ".unsealed").touch()
    assert ts.reusable_sealed_manifest(root, "rt", 10, 2, {}) is None

    # SqliteRowMap process-local reset on PID change (without requiring fork).
    row_map = ts.SqliteRowMap(root / sq["file"], expected_count=3)
    assert row_map["k1"] == {"id": "k1"}
    row_map._pid = -1
    assert row_map["k2"] == {"id": "k2"}
    row_map._pid = -1
    row_map.close()
