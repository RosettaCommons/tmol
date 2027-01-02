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


@pytest.mark.skipif(sys.platform != "darwin", reason="requires Metal")
def test_native_metal_plan(api, backend, device, ubiquitin, monkeypatch):
    if backend.requested_device != "cpu":
        pytest.skip("needs CPU buffers")
    package = pytest.importorskip("tmol_native")
    library = Path(next(iter(package.__path__))) / "libtmol_plan.dylib"
    runtime = ctypes.CDLL(str(library))
    if not runtime.tmol_plan_metal_available():
        pytest.skip("needs Metal 3.2 and unified memory")
    count = runtime.tmol_plan_metal_submissions
    count.restype = ctypes.c_uint64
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

    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "1")
    ref = evaluate(False, False)
    metal = evaluate(True, True)
    np.testing.assert_allclose(metal[0], ref[0], atol=0.005)
    np.testing.assert_allclose(metal[1], ref[1], atol=0.05)
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    disabled = evaluate(True, False)
    np.testing.assert_allclose(disabled[0], ref[0], atol=0.005)
    np.testing.assert_allclose(disabled[1], ref[1], atol=0.05)
