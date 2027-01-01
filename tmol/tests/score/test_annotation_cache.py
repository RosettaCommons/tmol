"""Torch annotation configuration, tensor snapshots and CUDA stream readiness."""

import copy
from dataclasses import dataclass
import gc
import os
import subprocess
import sys
from types import SimpleNamespace
import weakref

import pytest
import torch
from torch.testing import assert_close

from tmol.score import ElecEnergyTerm, HBondEnergyTerm, LJLKEnergyTerm, LKBallEnergyTerm
from tmol.score._annotation_cache import (
    AnnotationKey,
    _AnnotationLRU,
    _cached_annotation,
    _store_annotation,
)
from tmol.tests._torch import requires_cuda


@pytest.mark.parametrize("term_type", [LJLKEnergyTerm, ElecEnergyTerm])
def test_pair_annotations(
    fresh_default_packed_block_types, default_database, torch_device, term_type
):
    term = term_type(param_db=default_database, device=torch_device)
    pbt = fresh_default_packed_block_types
    packed = term.setup_packed_block_types(pbt)
    assert term.setup_packed_block_types(pbt) is packed
    for name, table in packed.items():
        if not name.startswith("_"):
            assert table.device == torch_device and table.shape[0] == pbt.n_types
    for name, field in term.exports.items():
        assert getattr(pbt, field) is packed[name]


@pytest.mark.parametrize(
    "term_type, attribute, fields",
    [
        (
            HBondEnergyTerm,
            "hbpbt_params",
            tuple(
                "tile_n_donH tile_n_acc tile_donH_inds tile_acc_inds tile_donorH_type "
                "tile_acceptor_type tile_acceptor_hybridization is_hydrogen".split()
            ),
        ),
        (
            LKBallEnergyTerm,
            "lk_ball_params",
            tuple(
                "tile_n_polar_atoms tile_n_occluder_atoms tile_pol_occ_inds "
                "tile_lk_ball_params".split()
            ),
        ),
    ],
)
def test_hbond_annotation_reuse(
    fresh_default_packed_block_types,
    default_database,
    torch_device,
    term_type,
    attribute,
    fields,
):
    term = term_type(param_db=default_database, device=torch_device)
    pbt = fresh_default_packed_block_types
    first = {}
    for block in pbt.active_block_types:
        term.setup_block_type(block)
        assert hasattr(block, "hbbt_params")
        first[block.name] = block.hbbt_params
    for block in pbt.active_block_types:
        term.setup_block_type(block)
        assert block.hbbt_params is first[block.name]

    term.setup_packed_block_types(pbt)
    assert hasattr(pbt, attribute)
    params = getattr(pbt, attribute)
    term.setup_packed_block_types(pbt)
    assert getattr(pbt, attribute) is params
    for field in fields:
        assert getattr(params, field).device == torch_device


@dataclass
class Source:
    label: str = "same"

    def __eq__(self, other):
        return isinstance(other, Source)


def test_host_snapshot_rekeys_sources_restores_bindings_and_lru():
    def _key(src):
        return AnnotationKey.from_sources(src, settings=([1],))

    sources = [Source(str(i)) for i in range(3)]
    target = Source("target")
    target.published = torch.arange(3)
    cache = _AnnotationLRU(capacity=2)
    for src in sources:
        cache.store(
            _key(src),
            target.published,
            (("published", target.published),),
            ((weakref.ref(target), "published", target.published),),
        )
    cache.get(_key(sources[1]))
    new_sources, new_target, snapshot = copy.deepcopy(
        (sources, target, cache.snapshot_host())
    )
    restored = _AnnotationLRU(capacity=2)
    restored.restore_host(snapshot)
    assert len(restored) == 2 and restored.get(_key(sources[1])) is None
    new_target.published = None
    owner = SimpleNamespace()
    value = restored.get(_key(new_sources[1]), restore_owner=owner)
    assert value is new_target.published is owner.published
    assert_close(value, torch.arange(3))
    restored.store(AnnotationKey.from_sources(new_sources[0]), "new", (), ())
    assert restored.get(_key(new_sources[2])) is None
    refs = [weakref.ref(src) for src in new_sources]
    del snapshot, new_sources
    gc.collect()
    assert all(ref() is None for ref in refs)


@requires_cuda
@pytest.mark.parametrize("location", ["value", "attribute", "binding"])
def test_host_snapshot_and_restore_reject_cuda_values(location):
    source, tensor = Source(), torch.ones(1, device="cuda")
    value = tensor if location == "value" else 1
    attrs_ = (("published", tensor),) if location == "attribute" else ()
    binds = (
        ((weakref.ref(source), "published", tensor),) if location == "binding" else ()
    )
    cache = _AnnotationLRU()
    cache.store(AnnotationKey.from_sources(source), value, attrs_, binds)
    with pytest.raises(ValueError, match="Only host"):
        cache.snapshot_host()
    resolved = tuple((ref(), name, v) for ref, name, v in binds)
    host_snapshot = (((source,), (), value, attrs_, resolved),)
    restored = _AnnotationLRU()
    with pytest.raises(ValueError, match="Only host"):
        restored.restore_host(host_snapshot)


def test_equivalent_device_settings_match(torch_device):
    source = Source()
    alias = torch.device("cuda" if torch_device.type == "cuda" else "cpu:0")
    assert AnnotationKey.from_sources(source, settings=(torch_device,)).matches(
        AnnotationKey.from_sources(source, settings=(alias,))
    )


@requires_cuda
def test_alternating_cuda_and_cpu_devices_retain_both_bounded_entries():
    owner, source = SimpleNamespace(), Source()
    pairs = [
        (AnnotationKey.from_sources(source, settings=(torch.device(d),)), object())
        for d in ("cpu", "cuda")
    ]
    for key, value in pairs:
        _store_annotation(owner, "annotation", key, value)
    for _ in range(3):
        for key, value in pairs:
            assert _cached_annotation(owner, "annotation", key) is value
    assert len(owner.annotation) == 2


@dataclass(frozen=True)
class NestedTensor:
    values: tuple


@requires_cuda
def test_cuda_hit_waits_for_nested_annotation_producer_stream():
    owner, source = SimpleNamespace(), Source()
    key = AnnotationKey.from_sources(source, settings=(torch.device("cuda"),))
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        tensor = torch.zeros(1, device="cuda")
        torch.cuda._sleep(200_000_000)
        tensor.fill_(17)
        value = NestedTensor((tensor,))
        _store_annotation(owner, "annotation", key, value)
    with torch.cuda.stream(consumer):
        cached = _cached_annotation(owner, "annotation", key)
        observed = cached.values[0].clone()
        consumed = torch.cuda.Event()
        consumed.record(consumer)
    assert cached is value and not consumed.query()
    consumed.synchronize()
    assert observed.item() == 17


def test_invalid_cache_size_does_not_break_import():
    cmd = (
        "from tmol.score._annotation_cache import _ANNOTATION_CACHE_SIZE; "
        "assert _ANNOTATION_CACHE_SIZE == 2"
    )
    res = subprocess.run(
        [sys.executable, "-c", cmd],
        env={**os.environ, "TMOL_ANNOTATION_CACHE_SIZE": "invalid"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr
    assert "expected a positive integer; using 2" in res.stderr
