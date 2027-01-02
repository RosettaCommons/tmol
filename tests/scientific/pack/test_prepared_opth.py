"""Reusable hydrogen optimization must track changing coordinates on both APIs."""

import numpy as np
import pytest

from tmol_core.pack.task import PackerTask
from tmol_core.runtime import backend_for_pose, to_numpy


def _fresh_task(pose, sampler):
    task = PackerTask(pose)
    task.restrict_to_repacking()
    types = backend_for_pose(pose).clip_min(task.per_block_orig_block_type, 0)
    mask = task.is_real_block & sampler.defines_rotamers_for_block_types(
        task.pbt, types
    )
    task.add_conformer_sampler_by_block_mask(sampler, mask)
    task.disable_packing_by_block_mask(task.is_real_block & ~mask)
    return task


@pytest.mark.parametrize("flip", [True, False])
def test_prepared_opth_replay(api, backend, device, flip):
    pose = api.extended_pose_stack_from_sequences("LSNQA", device=device)
    score = api.beta2016_score_function(device=device)
    prepare = api.pack.PreparedOptHTask
    prepared = prepare(pose, flip_NHQ=flip)
    assert prepared.enabled
    task = prepared.bind(pose)
    restored = prepare(pose, state=prepared.snapshot(), flip_NHQ=flip)
    for delta in (0.0, 0.01):
        x = to_numpy(pose.coords).copy()
        x[:, :, 0] += delta * np.sin(np.arange(x.shape[1]))
        live = pose.replace(coords=backend.array(x.copy()))
        fresh = _fresh_task(live, api.pack.OptHSampler(flip_NHQ=flip))
        expected = api.pack_rotamers(live, score, fresh, seed=42)
        # Another task may have replaced the shared sampler annotations.
        prepare(live, flip_NHQ=not flip)
        assert prepared.bind(live) is task
        for candidate in (prepared, restored):
            packed = api.pack_rotamers(live, score, candidate, seed=42)
            np.testing.assert_array_equal(
                to_numpy(packed.coords), to_numpy(expected.coords), strict=True
            )
        np.testing.assert_array_equal(to_numpy(live.coords), x, strict=True)


def test_prepared_opth_chunk_fallback(api, device, monkeypatch):
    pose = api.extended_pose_stack_from_sequences(["ASL", "ASA"], device=device)
    score = api.beta2016_score_function(device=device)
    monkeypatch.setenv("TMOL_PACK_MAX_POSES_PER_CHUNK", "1")
    fresh = _fresh_task(pose, api.pack.OptHSampler())
    expected = api.pack_rotamers(pose, score, fresh, seed=42)
    actual = api.pack_rotamers(pose, score, api.pack.PreparedOptHTask(pose), seed=42)
    np.testing.assert_array_equal(
        to_numpy(actual.coords), to_numpy(expected.coords), strict=True
    )


def test_prepared_opth_topology_guards(api, backend, device):
    pose = api.extended_pose_stack_from_sequences("AAA", device=device)
    prepare = api.pack.PreparedOptHTask
    prepared = prepare(pose)
    assert not prepared.enabled
    changed = pose.replace(
        block_type_ind=backend.array(to_numpy(pose.block_type_ind).copy())
    )
    with pytest.raises(ValueError, match="topology changed"):
        prepared.bind(changed)
    state = prepared.snapshot()
    with pytest.raises(ValueError, match="settings"):
        prepare(pose, state, flip_NHQ=False)
    state["topology"]["block_type_ind"] += 1
    with pytest.raises(ValueError, match="topology differs"):
        prepare(pose, state)


@pytest.mark.jax_only
def test_prepared_opth_requires_concrete_jax_arrays(api, backend, device):
    pose = api.extended_pose_stack_from_sequences("ASL", device=device)
    with pytest.raises(ValueError, match="eager JAX arrays for block_type_ind"):
        api.pack.PreparedOptHTask(
            pose.replace(block_type_ind=to_numpy(pose.block_type_ind))
        )
    prepared = api.pack.PreparedOptHTask(pose)
    with pytest.raises(TypeError, match="eager coordinates"):
        backend.module.make_jaxpr(lambda x: prepared.bind(pose.replace(coords=x)))(
            pose.coords
        )
