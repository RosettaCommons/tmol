"""Index and prefetch contracts shared by both score frontends."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from tmol_core.scoring.tensor_store import BaseEnergyTensorStore, opth_atom_layout


class _Store(BaseEnergyTensorStore):
    def __init__(self, budget, cache_bytes=0):
        self.loads = Counter()
        rows = {k: {"record": {"decoded_bytes": 1}} for k in ("aa", "bb", "cc")}
        self._configure_common(
            {}, "test", None, None, None, rows, (cache_bytes, budget, 0), 1, 1
        )

    def _load_plan_worker(self, key):
        self.loads[key] += 1
        return SimpleNamespace(key=key, source_heavy_to_packed=None), None

    def _bind_plan(self, key, plan):
        return plan


def test_overlapping_prefetch_preserves_resident_futures():
    with _Store(3) as store:
        store.prefetch(["aa", "bb", "cc"])
        store.prefetch(["bb", "aa", "bb"])
        assert set(store._prefetched) == {"aa", "bb", "cc"}
        assert store._prefetched_bytes == 3
        assert len(store.acquire_batch(["aa", "bb", "cc", "aa"])) == 3
        assert store.loads == {"aa": 1, "bb": 1, "cc": 1}
        assert store._prefetched_bytes == 0


def test_overlap_does_not_prefetch_a_just_loaded_key_twice():
    with _Store(2, cache_bytes=2) as store:
        for keys in store.prefetch_loader([["aa", "bb"], ["bb", "cc"]], lambda x: x):
            store.acquire_batch(keys)
        assert not store._prefetched
        assert store.loads == {"aa": 1, "bb": 1, "cc": 1}


def test_fast_worker_cannot_evict_current_batch_before_consumption():
    with _Store(1) as store:

        def loader():
            yield {"ids": ["aa"]}
            store._prefetched["aa"][1].result()
            yield {"ids": ["bb"]}

        for batch in store.prefetch_loader(loader()):
            key = batch["ids"][0]
            assert store.acquire_batch([key])[key].key == key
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


def test_warm_requests_update_recency_and_acquisition_still_checks_budget():
    with _Store(2) as store:
        store.prefetch(["aa", "bb"])
        store.prefetch(["aa", "aa"])
        store.prefetch(["cc"])
        assert list(store._prefetched) == ["aa", "cc"]
        with pytest.raises(ValueError, match="max_batch_bytes"):
            store.acquire_batch(["aa", "bb", "cc"])
        assert list(store.acquire_batch(["aa", "aa", "cc"])) == ["aa", "cc"]


def test_bulk_preparation_rejects_ambiguous_keys_before_writing(tmp_path):
    from tmol_core.scoring.tensor_store import discover_structure_files

    pdb, cif = tmp_path / "a.pdb", tmp_path / "a.cif"
    pdb.touch()
    cif.touch()
    for files in (tmp_path, [pdb, cif], {1: pdb, "1": cif}):
        with pytest.raises(ValueError, match="Duplicate"):
            discover_structure_files(files)
    assert discover_structure_files({"a": pdb, "b": cif}) == [("a", pdb), ("b", cif)]
    with pytest.raises(ValueError, match="Duplicate"):
        _Store.from_poses(tmp_path / "store", [("a", None), ("a", None)])
    assert not (tmp_path / "store").exists()


def test_indexed_rows_for_sparse_and_full_reports(tmp_path):
    from tmol_core.scoring.tensor_store import (
        BaseEnergyTensorStoreWriter,
        SqliteRowMap,
        write_sqlite_index,
    )

    rows = {f"key-{i:04d}": {"id": str(i)} for i in range(2050)}
    spec = write_sqlite_index(tmp_path, rows.items())
    writer = BaseEnergyTensorStoreWriter.__new__(BaseEnergyTensorStoreWriter)
    writer.root = tmp_path
    writer.reusable_manifest = lambda **kw: {"rows_sqlite": spec}
    pending = {"key-0002": 2, "missing": None}
    for key, row in writer.indexed_rows(pending):
        assert row["id"] == str(pending.pop(key))
    assert pending == {"missing": None}
    assert dict(writer.indexed_rows(rows)) == rows
    with pytest.raises(ValueError, match="count differs"):
        SqliteRowMap(tmp_path / spec["file"], expected_count=len(rows) + 1)
    index = SqliteRowMap(tmp_path / spec["file"], expected_count=len(rows))
    try:
        it = iter(index)
        assert index[next(it)] == {"id": "0"}
        assert list(it) == list(rows)[1:]
    finally:
        index.close()


def test_packed_batch_cache_is_local_and_does_not_pin_evicted_plans(monkeypatch):
    from weakref import ref
    from tmol_core.scoring import tensor_store

    class Plan:
        _rot_np = {}

    monkeypatch.setattr(tensor_store, "pack_rotamer_layouts", lambda *args: object())

    def build(data, device):
        return data

    with _Store(1, cache_bytes=1) as store:
        a, b = Plan(), Plan()
        packed = store._pack_batch(build, [a, b])
        assert store._pack_batch(build, [a, b]) is packed
        assert store._pack_batch(build, [b, a]) is not packed
        old = ref(a)
        del a
        assert old() is None
        store.clear_cache()
        assert store._packed_batches.cache_info().currsize == 0


def test_ragged_batch_offsets_and_padding():
    import numpy as np
    from tmol_core.scoring.tensor_store import pack_rotamer_layouts

    def row(*counts):
        return {
            "n_rots_for_pose": np.array([sum(counts)]),
            "n_rots_for_block": np.array([counts]),
            "rot_offset_for_block": (np.cumsum(counts) - counts)[None],
            "block_ind_for_rot": np.repeat(np.arange(len(counts)), counts),
        }

    graph, shifts = pack_rotamer_layouts([row(1, 2, 3), row(2, 1)])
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
        assert store.metadata("aa") == {
            "record": {"decoded_bytes": 1},
            "n_heavy": 4,
            "tag": "abc",
        }
