"""CPU arrays stay in their frontend when native Metal work is enabled."""

import sys

import numpy as np
import pytest

from tmol_core._native import library
from tmol_core.runtime import to_numpy


@pytest.mark.parametrize("offload", [None, False, True])
def test_offload_survives_score_function_clone(api, device, offload):
    sf = api.beta2016_score_function(device=device, offload=offload)
    assert sf.clone().offload is offload
    with pytest.raises(TypeError, match="offload"):
        api.beta2016_score_function(device=device, offload=1)


@pytest.fixture
def metal_submissions(backend, monkeypatch):
    if sys.platform != "darwin" or backend.requested_device != "cpu":
        pytest.skip("requires CPU buffers on Apple silicon")
    pytest.importorskip("tmol_native")
    runtime = library()
    if not runtime.tmol_plan_metal_available():
        pytest.skip("needs Metal 3.2 and unified memory")
    count = runtime.tmol_plan_metal_submissions
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "1")
    return count


@pytest.mark.parametrize(
    "term, batch",
    [("beta2016", 1), ("lk_ball", 1), ("hbond", 1), ("hbond", 24), ("beta2016", 24)],
)
def test_native_metal_plan(
    api, backend, device, ubiquitin, monkeypatch, metal_submissions, term, batch
):
    count = metal_submissions
    pose = ubiquitin()
    if batch > 1:
        # Exercise device-built neighbors with padding and unequal pose sizes.
        pose = api.PoseStackBuilder.from_poses(
            [pose] * (batch - 1) + [ubiquitin(12)], device=device
        )

    def evaluate(offload, expect_gpu):
        sf = api.beta2016_score_function(device=device, offload=offload)
        if term != "beta2016":
            # A radial pair kernel must not mask missing water or hbond dispatch.
            sf = api.ScoreFunction(sf.param_db, device=device, offload=offload)
            sf.set_weight(api.ScoreType[term], 0.75)
            if term == "lk_ball":
                sf.set_weight(api.ScoreType.lk_ball_iso, -0.25)
                sf.set_weight(api.ScoreType.lk_bridge, 0.125)
                sf.set_weight(api.ScoreType.lk_bridge_uncpl, -0.125)
        score = sf.clone().render_whole_pose_scoring_module(pose)
        if backend.framework == "jax":
            import jax

            run = jax.jit(lambda x: api.score_and_grad(score, x))
        else:
            from tmol._cpp_lib import _native

            if not getattr(_native, "has_native_metal", False):
                pytest.skip("needs linked Torch adapter")

            def run(x):
                return api.score_and_grad(score, x)

        before = count()
        result = tuple(map(to_numpy, run(pose.coords)))
        assert count() - before == int(expect_gpu)
        before = count()
        np.testing.assert_allclose(to_numpy(score(pose.coords)), result[0], atol=0.005)
        assert count() - before == int(expect_gpu)
        return result

    ref = evaluate(False, False)
    metal = evaluate(True, True)
    np.testing.assert_allclose(metal[0], ref[0], atol=0.005)
    np.testing.assert_allclose(metal[1], ref[1], atol=0.05)
    if batch > 1:
        native = True
        if backend.framework == "torch":
            import torch

            native = torch.get_num_threads() == 1
        automatic = evaluate(None, native)
        np.testing.assert_allclose(automatic[0], ref[0], atol=0.005)
        np.testing.assert_allclose(automatic[1], ref[1], atol=0.05)
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    disabled = evaluate(True, False)
    np.testing.assert_allclose(disabled[0], ref[0], atol=0.005)
    np.testing.assert_allclose(disabled[1], ref[1], atol=0.05)


@pytest.mark.jax_only
def test_native_metal_grid(api, backend, device, metal_submissions):
    import jax
    from tmol_jax.score.gridscore import GridScorer
    from tests.scientific.score.test_gridscore import _grids

    grids = _grids(backend)
    xyz = backend.array([[[0.12, 0.41, 0.01], [0.72, 0.31, 0.52]]], np.float32)

    def evaluate(enabled):
        score = GridScorer(
            grids,
            ("b", "a"),
            [0.3, -0.5],
            device=device,
            score_function=api.beta2016_score_function(device=device, offload=enabled),
        )
        before = metal_submissions()
        energy, grads = jax.jit(jax.value_and_grad(lambda x: score(x).sum()))(xyz)
        result = np.asarray(energy), np.asarray(grads)
        assert (metal_submissions() > before) == enabled
        return result

    reference = evaluate(False)
    for actual, expected in zip(evaluate(True), reference):
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.jax_only
def test_native_metal_sparse(
    api, device, backend, host, monkeypatch, metal_submissions
):
    import jax
    from tests.scientific.pack.test_host_sparse import _prepare
    from tmol_core.pack._host_scoring import prepare_rotamer_score

    db, pose, rot, front, expected_rot = _prepare(api, device, host, "1ubq")
    x = backend.array(rot.coords)

    def evaluate(offload, expect_gpu):
        run = prepare_rotamer_score(pose, rot, db, host, offload=offload)
        sf = api.beta2016_score_function(device=device, offload=offload)
        score = sf.render_rotamer_scoring_module(front, expected_rot)
        before = metal_submissions()
        values, ids = run(rot.coords)
        assert metal_submissions() - before == int(expect_gpu)
        before = metal_submissions()
        ev, ei = backend.sparse_scores(score, x)
        assert metal_submissions() - before == int(expect_gpu)
        np.testing.assert_array_equal(ei, ids)
        np.testing.assert_array_equal(ev, values)
        if expect_gpu:
            prepared = score.prepare(x)
            derivative = jax.jit(jax.grad(lambda y: prepared(y)[0].sum()))
            before = metal_submissions()
            assert np.isfinite(np.asarray(derivative(x))).all()
            assert metal_submissions() == before
        return values, ids

    reference, indices = evaluate(False, False)
    np.testing.assert_array_equal(evaluate(None, False)[0], reference)
    values, ids = evaluate(True, True)
    np.testing.assert_array_equal(ids, indices)
    np.testing.assert_allclose(values, reference, rtol=2e-5, atol=2e-4)
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    np.testing.assert_array_equal(evaluate(True, False)[0], reference)


def test_native_metal_annealing(backend, device, metal_submissions):
    from tests.scientific.pack.test_interaction_graph import _annealer_tables

    tables = _annealer_tables([4, 3, 5], 2)
    if backend.framework == "torch":
        from tmol._cpp_lib import _native
        from tmol.pack._pack_rotamers import _anneal_on, PackerEnergyTables

        if not getattr(_native, "has_native_metal", False):
            pytest.skip("needs linked Torch adapter")
        graph = PackerEnergyTables(12, 2, *map(backend.array, tables))

        def run(offload):
            return _anneal_on(graph, None, device, 16, offload=offload)

    else:
        from tmol_jax._ffi import encode_i64
        from tmol_jax.pack.packing import anneal_cpu

        buffers = tuple(
            backend.array(encode_i64(a) if a.dtype == np.int64 else a) for a in tables
        )

        def run(offload):
            return anneal_cpu(
                *buffers, chunk_size=2, seed=42, n_trajectories=16, offload=offload
            )

    before = metal_submissions()
    run(False)
    assert metal_submissions() == before
    score, assignments = map(to_numpy, run(True))
    assert metal_submissions() >= before + 3
    # A ragged graph with one empty pose. All-zero choices are the unique optimum.
    np.testing.assert_array_equal(score[:, 0], 0)
    np.testing.assert_array_equal(assignments[:, 0], 0)
