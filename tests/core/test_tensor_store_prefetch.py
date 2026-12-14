"""Index and prefetch contracts shared by both score frontends."""

from collections import Counter
from types import SimpleNamespace

import pytest

from tmol_core.scoring.tensor_store import BaseEnergyTensorStore


class _Store(BaseEnergyTensorStore):
    def __init__(self, budget):
        self.loads = Counter()
        rows = {k: {"record": {"decoded_bytes": 1}} for k in ("aa", "bb", "cc")}
        self._configure_common({}, "test", None, None, None, rows, (0, budget, 0), 1, 1)

    def _load_plan_worker(self, key):
        self.loads[key] += 1
        return SimpleNamespace(key=key), None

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
