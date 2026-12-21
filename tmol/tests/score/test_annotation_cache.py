"""Torch annotation configuration, tensor snapshots and CUDA stream readiness."""

from dataclasses import dataclass
import gc
import os
import subprocess
import sys
import weakref
from types import SimpleNamespace

import torch
import pytest

from tmol.score import ElecEnergyTerm, HBondEnergyTerm, LJLKEnergyTerm, LKBallEnergyTerm
from tmol.score._annotation_cache import (
    AnnotationKey,
    _AnnotationLRU,
    _cached_annotation,
    _store_annotation,
)
from tmol.tests._torch import requires_cuda


@pytest.mark.parametrize(
    "term_type, fields",
    [
        (LJLKEnergyTerm, ("atom_types",)),
        (
            ElecEnergyTerm,
            (
                "elec_partial_charge",
                "elec_inter_repr_path_distance",
                "elec_intra_repr_path_distance",
            ),
        ),
    ],
)
def test_pair_annotations(
    fresh_default_packed_block_types, default_database, torch_device, term_type, fields
):
    term = term_type(param_db=default_database, device=torch_device)
    pbt = fresh_default_packed_block_types
    for block in pbt.active_block_types:
        term.setup_block_type(block)
        for field in fields:
            assert hasattr(block, field), field
    packed = term.setup_packed_block_types(pbt)
    if term_type is LJLKEnergyTerm:
        atom_types, paths, ligand_typed = packed
        assert atom_types is pbt.atom_types
        assert paths.shape == (pbt.n_types, pbt.max_n_atoms, pbt.max_n_atoms)
        assert ligand_typed.shape == (pbt.n_types,)
    for field in fields:
        assert hasattr(pbt, field), field
        assert getattr(pbt, field).device == torch_device


@pytest.mark.parametrize(
    "term_type, attribute, fields",
    [
        (
            HBondEnergyTerm,
            "hbpbt_params",
            (
                "tile_n_donH",
                "tile_n_acc",
                "tile_donH_inds",
                "tile_acc_inds",
                "tile_donorH_type",
                "tile_acceptor_type",
                "tile_acceptor_hybridization",
                "is_hydrogen",
            ),
        ),
        (
            LKBallEnergyTerm,
            "lk_ball_params",
            (
                "tile_n_polar_atoms",
                "tile_n_occluder_atoms",
                "tile_pol_occ_inds",
                "tile_lk_ball_params",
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
    import copy

    sources = [Source(str(i)) for i in range(3)]
    target = Source("target")
    target.published = torch.arange(3)
    cache = _AnnotationLRU(capacity=2)
    for source in sources:
        cache.store(
            AnnotationKey.from_sources(source, settings=([1],)),
            target.published,
            (("published", target.published),),
            ((weakref.ref(target), "published", target.published),),
        )
    cache.get(AnnotationKey.from_sources(sources[1], settings=([1],)))
    new_sources, new_target, snapshot = copy.deepcopy(
        (sources, target, cache.snapshot_host())
    )
    restored = _AnnotationLRU(capacity=2)
    restored.restore_host(snapshot)
    assert len(restored) == 2
    assert restored.get(AnnotationKey.from_sources(sources[1], settings=([1],))) is None
    new_target.published = None
    owner = SimpleNamespace()
    value = restored.get(
        AnnotationKey.from_sources(new_sources[1], settings=([1],)), restore_owner=owner
    )
    assert value is new_target.published is owner.published
    torch.testing.assert_close(value, torch.arange(3))
    restored.store(AnnotationKey.from_sources(new_sources[0]), "new", (), ())
    assert (
        restored.get(AnnotationKey.from_sources(new_sources[2], settings=([1],)))
        is None
    )
    refs = [weakref.ref(source) for source in new_sources]
    del snapshot, new_sources
    gc.collect()
    assert all(ref() is None for ref in refs)


@requires_cuda
@pytest.mark.parametrize("location", ["value", "attribute", "binding"])
def test_host_snapshot_and_restore_reject_cuda_values(location):
    source = Source()
    tensor = torch.ones(1, device="cuda")
    value = tensor if location == "value" else 1
    attributes = (("published", tensor),) if location == "attribute" else ()
    bindings = (
        ((weakref.ref(source), "published", tensor),) if location == "binding" else ()
    )
    cache = _AnnotationLRU()
    cache.store(AnnotationKey.from_sources(source), value, attributes, bindings)
    with pytest.raises(ValueError, match="Only host"):
        cache.snapshot_host()
    with pytest.raises(ValueError, match="Only host"):
        _AnnotationLRU().restore_host(
            (
                (
                    (source,),
                    (),
                    value,
                    attributes,
                    tuple((ref(), name, v) for ref, name, v in bindings),
                ),
            )
        )


def test_equivalent_device_settings_match(torch_device):
    source = Source()
    alias = torch.device("cuda" if torch_device.type == "cuda" else "cpu:0")
    first = AnnotationKey.from_sources(source, settings=(torch_device,))
    second = AnnotationKey.from_sources(source, settings=(alias,))
    assert first.matches(second)


@requires_cuda
def test_alternating_cuda_and_cpu_devices_retain_both_bounded_entries():
    owner = SimpleNamespace()
    source = Source()
    keys = [
        AnnotationKey.from_sources(source, settings=(torch.device(device),))
        for device in ("cpu", "cuda")
    ]
    values = [object(), object()]
    for key, value in zip(keys, values):
        _store_annotation(owner, "annotation", key, value)

    for _ in range(3):
        assert _cached_annotation(owner, "annotation", keys[0]) is values[0]
        assert _cached_annotation(owner, "annotation", keys[1]) is values[1]
    assert len(owner.annotation) == 2


@dataclass(frozen=True)
class NestedTensor:
    values: tuple


@requires_cuda
def test_cuda_hit_waits_for_nested_annotation_producer_stream():
    owner = SimpleNamespace()
    source = Source()
    key = AnnotationKey.from_sources(source, settings=(torch.device("cuda"),))
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()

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

    assert cached is value
    assert not consumed.query()
    consumed.synchronize()
    assert observed.item() == 17


def test_invalid_cache_size_does_not_break_import():
    env = {**os.environ, "TMOL_ANNOTATION_CACHE_SIZE": "invalid"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tmol.score._annotation_cache import _ANNOTATION_CACHE_SIZE; "
            "assert _ANNOTATION_CACHE_SIZE == 2",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "expected a positive integer; using 2" in result.stderr
