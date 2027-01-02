"""CPU arrays stay in their frontend when native Metal work is enabled."""

import ctypes
from pathlib import Path
import sys

import numpy as np
import pytest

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
    package = pytest.importorskip("tmol_native")
    library = Path(next(iter(package.__path__))) / "libtmol_plan.dylib"
    runtime = ctypes.CDLL(str(library))
    if not runtime.tmol_plan_metal_available():
        pytest.skip("needs Metal 3.2 and unified memory")
    count = runtime.tmol_plan_metal_submissions
    count.restype = ctypes.c_uint64
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "1")
    return count


def test_native_metal_plan(
    api, backend, device, ubiquitin, monkeypatch, metal_submissions
):
    count = metal_submissions
    pose = ubiquitin()

    def evaluate(offload, expect_gpu):
        sf = api.beta2016_score_function(device=device, offload=offload)
        before = count()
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

        result = tuple(map(to_numpy, run(pose.coords)))
        assert (count() > before) == expect_gpu
        return result

    ref = evaluate(False, False)
    metal = evaluate(True, True)
    np.testing.assert_allclose(metal[0], ref[0], atol=0.005)
    np.testing.assert_allclose(metal[1], ref[1], atol=0.05)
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
