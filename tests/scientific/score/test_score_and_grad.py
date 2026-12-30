"""One whole-pose calling convention across the two public frontends."""

import numpy as np
import pytest

from . import pdb_pose, single_term


def test_score_and_grad(api, backend, ubq_pdb):
    pose = pdb_pose(backend, ubq_pdb)
    batch = api.PoseStackBuilder.from_poses([pose, pose], device=backend.device)
    scorer = api.beta2016_score_function(
        device=backend.device
    ).render_whole_pose_scoring_module(batch)
    x = batch.coords
    delta = np.zeros(x.shape, dtype=np.float32)
    delta[1, 0, 0] = 0.04
    moved = x + backend.array(delta)

    original = api.score_and_grad(scorer, x)
    saved = [backend.numpy(v).copy() for v in original]
    for coords in (x, moved):
        # A plain callable forces an independent autograd/VJP reference.
        expected = backend.scorer_value_and_grad(lambda c: scorer(c), coords)
        energy, grad = api.score_and_grad(scorer, coords)
        assert energy.shape == (2,) and grad.shape == coords.shape
        assert energy.device == grad.device == coords.device
        assert energy.dtype == grad.dtype == coords.dtype
        for output, ref, atol in zip((energy, grad), expected, (0.005, 0.05)):
            np.testing.assert_allclose(
                backend.numpy(output), ref, atol=atol, equal_nan=False
            )
    assert not np.array_equal(saved[0], backend.numpy(energy))
    for value, snapshot in zip(original, saved):
        np.testing.assert_array_equal(backend.numpy(value), snapshot)
    with pytest.raises(ValueError, match="shape"):
        api.score_and_grad(scorer, x[:, :-1])


def test_constant_score(api, backend, ubq_pdb, default_database):
    pose = pdb_pose(backend, ubq_pdb)
    score = single_term(api, default_database, backend.device, "ref")
    scorer = score.render_whole_pose_scoring_module(pose)
    energy, grad = api.score_and_grad(scorer, pose.coords)
    backend.assert_close(energy, scorer(pose.coords), atol=0.005)
    np.testing.assert_array_equal(backend.numpy(grad), 0)


@pytest.mark.jax_only
def test_jit_score_and_grad(api, backend, ubq_pdb):
    pose = pdb_pose(backend, ubq_pdb, (0, 5))
    score = api.beta2016_score_function(device=backend.device)
    scorer = score.render_whole_pose_scoring_module(pose)
    evaluate = backend.module.jit(lambda x: api.score_and_grad(scorer, x))
    for value, ref in zip(evaluate(pose.coords), scorer.value_and_grad()(pose.coords)):
        backend.assert_close(value, ref, atol=0.005)
