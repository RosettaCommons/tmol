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


def test_sqlite_row_map_rejects_oversized_compressed_payload(tmp_path):
    import sqlite3
    import zstandard

    db = tmp_path / "rows.sqlite"
    blob = zstandard.ZstdCompressor(level=3).compress(b'{"a":"' + b"x" * 65536 + b'"}')
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "CREATE TABLE rows "
            "(key TEXT PRIMARY KEY, id TEXT NOT NULL, payload BLOB NOT NULL)"
        )
        conn.execute("INSERT INTO rows VALUES (?, ?, ?)", ("bomb", "bomb", blob))
        conn.commit()
    rows = ts.SqliteRowMap(db, expected_count=1, max_row_bytes=4096)
    try:
        with pytest.raises(ValueError, match="exceeds limit"):
            _ = rows["bomb"]
    finally:
        rows.close()


@pytest.mark.filterwarnings(
    "ignore:This process.*multi-threaded.*fork:DeprecationWarning"
)
def test_store_and_sqlite_row_map_reset_after_fork(tmp_path):
    import json
    import os
    import signal
    import sqlite3
    import zstandard

    if not hasattr(os, "fork"):
        pytest.skip("os.fork is unavailable on this platform")

    db = tmp_path / "rows.sqlite"
    cctx = zstandard.ZstdCompressor(level=3)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "CREATE TABLE rows "
            "(key TEXT PRIMARY KEY, id TEXT NOT NULL, payload BLOB NOT NULL)"
        )
        for key in ("aa", "bb", "cc"):
            payload = cctx.compress(
                json.dumps({"key": key, "record": {"decoded_bytes": 1}}).encode("utf-8")
            )
            conn.execute("INSERT INTO rows VALUES (?, ?, ?)", (key, key, payload))
        conn.commit()

    class _ForkStore(_Store):
        def __init__(self):
            super().__init__(budget=2, cache_bytes=2)
            self.rows = ts.SqliteRowMap(db, expected_count=3)

        def _load_sync(self, key):
            return self._load_plan_worker(key)[0]

    store = _ForkStore()
    try:
        store.prefetch(["aa"])
        assert store["aa"] == "aa"
        # Leave an active prefetch future across fork.
        store.prefetch(["bb"])

        pid = os.fork()
        if pid == 0:
            signal.alarm(10)
            try:
                assert sorted(store.rows) == ["aa", "bb", "cc"]
                assert store["bb"] == "bb"
                store.prefetch(["cc"])
                assert store["cc"] == "cc"
                assert store.metadata("cc")["key"] == "cc"
                store.close()
                os._exit(0)
            except BaseException:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0

        # A child that closes immediately must not hang on parent worker threads.
        pid = os.fork()
        if pid == 0:
            signal.alarm(10)
            try:
                store.close()
                os._exit(0)
            except BaseException:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0

        # Parent store remains usable.
        assert store["bb"] == "bb"
        assert store["cc"] == "cc"
    finally:
        store.close()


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
