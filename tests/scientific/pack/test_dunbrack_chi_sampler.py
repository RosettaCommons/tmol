"""Dunbrack annotations and samples must follow the active library mapping."""

import attr
import numpy as np
import pytest

from tests.scientific.score.dunbrack import (
    changed_database,
    fresh_sampler_pose,
    sampler_ubiquitin,
    table_indices,
)
from . import residue_types
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy


@pytest.fixture
def sampler(default_database, device):
    return get_runtime().dunbrack_sampler(default_database, device=device)


def test_library_metadata_stays_on_host(
    sampler, backend, default_database, monkeypatch
):
    resolver = backend.dunbrack_tables(default_database)
    names = ("ILE", "LEU", "DAL", "not-a-library")

    def device_lookup(*args, **kwargs):
        raise AssertionError("Host library lookup must not create a device tensor")

    if backend.framework == "torch":
        expected = table_indices(resolver, names, backend.device)
        monkeypatch.setattr(type(resolver), "_indices_from_names", device_lookup)
    else:
        expected = [resolver.all_table_indices.get(name, -1) for name in names]
        monkeypatch.setattr(backend.module, "device_put", device_lookup)
    assert [sampler.metadata.library_index(name) for name in names] == expected


def test_annotate_residue_type(sampler, api, default_database, backend):
    (tyr,) = residue_types(api, default_database.chemical, {"TYR"})
    cache = sampler.annotate_residue_type(tyr)
    if backend.framework == "torch":
        assert tyr.dun_sampler_cache is cache

    assert isinstance(cache.bbdihe_uaids, np.ndarray)
    assert cache.bbdihe_uaids.shape == (2, 4, 3)
    assert cache.bbdihe_uaids[0, 0].tolist() == [-1, 0, 0]
    assert cache.bbdihe_uaids[1, 3].tolist() == [-1, 1, 0]
    assert isinstance(cache.chi_defining_atom, np.ndarray)
    assert cache.chi_defining_atom.shape == (3,)
    assert cache.chi_defining_atom.tolist() == [
        tyr.atom_to_idx[a] for a in ("CB", "CG", "OH")
    ]


def annotate(sampler, pbt):
    for rt in pbt.active_block_types:
        sampler.annotate_residue_type(rt)
    return sampler.annotate_packed_block_types(pbt)


def test_annotate_packed_block_types(sampler, api, default_database, device, backend):
    chemical = default_database.chemical
    names = {"ALA", "CYS", "ASP", "GLU", "PHE", "HIS", "ARG", "SER", "TYR"}
    types = residue_types(api, chemical, names)
    assert len(types) == len(names)
    restype_set = api.chemical.ResidueTypeSet.from_restype_list(chemical, types)
    for rt in types:
        sampler.annotate_residue_type(rt)
    pbt = api.PackedBlockTypes.from_restype_list(
        chemical, restype_set, types, device=device
    )
    cache = sampler.annotate_packed_block_types(pbt)
    assert sampler.annotate_packed_block_types(packed_block_types=pbt) is cache
    assert cache.bbdihe_uaids.shape == (pbt.n_types, 2, 4, 3)
    assert cache.chi_defining_atom.shape == (pbt.n_types, 4)
    for field in (cache.bbdihe_uaids, cache.chi_defining_atom):
        if backend.framework == "torch":
            assert pbt.dun_sampler_cache is cache
            assert isinstance(field, backend.xp.Tensor)
            assert field.device == device
        else:
            assert isinstance(field, np.ndarray)


def samples(sampler, pose, *, prepare=False):
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(sampler)
    concrete = SetPackerTask.from_packer_task(task)
    if prepare:
        annotate(sampler, pose.packed_block_types)
    return sampler.sample_chi_for_poses(pose, concrete)


def test_chi_sampler_smoke(sampler, api, ubiquitin, device):
    poses = api.PoseStackBuilder.from_poses([ubiquitin(5), ubiquitin(7)], device=device)
    counts, owners, atoms, angles = samples(sampler, poses, prepare=True)
    assert int(counts.sum()) == len(owners) == len(atoms) == len(angles) > 0


def test_chi_sampler_build_lots_of_rotamers(sampler, api, ubiquitin, device):
    poses = api.PoseStackBuilder.from_poses([ubiquitin(10)] * 10, device=device)
    counts, owners, atoms, angles = samples(sampler, poses, prepare=True)
    assert counts.shape[0] == 2100
    assert int(counts.sum()) == len(owners) == len(atoms) == len(angles) > 0
    assert len(atoms) % 10 == 0


def remapped_samplers(backend, database):
    if backend.framework == "jax":
        return tuple(
            get_runtime().dunbrack_sampler(db, device=backend.device)
            for db in (database, changed_database(database, "remap"))
        )
    # Change only the resolver, sharing every underlying Torch table.
    first = backend.dunbrack_tables(database)
    mapping = first.all_table_indices.copy()
    mapping.loc["ILE", "dun_table_name"] = mapping.loc["LEU", "dun_table_name"]
    second = attr.evolve(first, all_table_indices=mapping)
    return tuple(backend.api().pack.DunbrackChiSampler(r) for r in (first, second))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("explicit_annotation", [False, True])
def test_shared_annotations_follow_resolver_identity(
    reverse, explicit_annotation, ubq_pdb, default_database, backend
):
    pose = sampler_ubiquitin(ubq_pdb, backend.device)
    pair = remapped_samplers(backend, default_database)
    if reverse:
        pair = pair[::-1]
    expected = []
    for sampler in pair:
        clean = fresh_sampler_pose(pose)
        cache = annotate(sampler, clean.packed_block_types)
        expected.append((cache, samples(sampler, clean)))

    def different(a, b):
        return not np.array_equal(to_numpy(a), to_numpy(b))

    assert different(
        expected[0][0].rottable_set_for_bt, expected[1][0].rottable_set_for_bt
    )
    assert any(
        different(a, b) for a, b in zip(expected[0][1], expected[1][1], strict=True)
    )
    pbt = pose.packed_block_types
    for index in (0, 1, 0, 1):
        sampler = pair[index]
        if explicit_annotation:
            annotate(sampler, pbt)
        actual_samples = samples(sampler, pose)
        actual = (
            pbt.dun_sampler_cache
            if backend.framework == "torch"
            else sampler.annotate_packed_block_types(pbt)
        )
        cache, reference = expected[index]
        for field in attr.fields(type(actual)):
            got, want = getattr(actual, field.name), getattr(cache, field.name)
            if backend.framework == "jax" and isinstance(want, tuple):
                assert got == want
            else:
                backend.assert_close(got, want)
        for got, want in zip(actual_samples, reference, strict=True):
            backend.assert_close(got, want)
