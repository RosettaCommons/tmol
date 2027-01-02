"""Reproduce the private native plan with both public molecular APIs."""

import os

import numpy as np
import pytest

from tests.data import DATA
from tmol_core._native import CpuPlan, Host
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.optimization._host import minimize_cartesian
from tmol_core.runtime import to_numpy
from tmol_core.scoring._host import prepare_score


@pytest.fixture(scope="module")
def host():
    path = os.getenv("TMOL_PLAN_CPU_LIBRARY")
    if not path:
        pytest.importorskip("tmol_native")
    return Host(path)


@pytest.mark.parametrize("name", ["1ubq", "1bna", "bysize_015_res_1lu6"])
def test_host_plan_matches_frontend(backend, api, device, host, name):
    default_database = ParameterDatabase.get_default()
    source = DATA / "pdb" / f"{name}.pdb"
    pose = prepare_pose(source, default_database, host)
    front = api.pose_stack_from_file(source, device=device, optimize_hydrogens=False)
    np.testing.assert_allclose(pose.coords, to_numpy(front.coords), atol=1e-4)
    sf = api.beta2016_score_function(device=device)
    scorer = sf.render_whole_pose_scoring_module(front)
    prepared = prepare_score(pose, default_database, host, offload=False)
    with CpuPlan(host, prepared) as score:
        with pytest.raises(ValueError, match="shape"):
            score.value_and_grad(pose.coords[:, :-1])
        for delta in (0, 0.04):
            x = pose.coords.copy()
            x[0, 0, 0] += delta
            ref, grad = api.score_and_grad(scorer, backend.array(x))
            y, dy = score.value_and_grad(x)
            np.testing.assert_allclose(y, to_numpy(ref), atol=0.005, rtol=1e-6)
            np.testing.assert_allclose(dy, to_numpy(grad), atol=0.05, rtol=1e-6)
    score.close()
    with pytest.raises(RuntimeError, match="closed"):
        score.value_and_grad(pose.coords)


def test_host_checks_spline_inputs(host):
    with pytest.raises(ValueError, match="rank"):
        host.spline(np.zeros(4, np.float32))
    with pytest.raises(ValueError, match="float32 or float64"):
        host.spline(np.zeros((4, 4), np.int32))


def test_host_cartesian_minimization(host):
    database = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", database, host)
    initial = pose.coords.copy()
    movable = np.zeros(initial.shape[:2], dtype=bool)
    movable[:, :20] = True
    with CpuPlan(host, prepare_score(pose, database, host)) as score:
        before, _ = score.value_and_grad(initial)
        with pytest.raises(ValueError, match="atom mask"):
            minimize_cartesian(score, initial, max_iter=5, movable=movable[0])
        res = minimize_cartesian(score, pose.coords, max_iter=5, movable=movable)
        after, grad = score.value_and_grad(res["x"])
    assert res["fun"] == after.item() < before.item()
    np.testing.assert_array_equal(initial, pose.coords)
    np.testing.assert_array_equal(initial[~movable], res["x"][~movable])
    np.testing.assert_array_equal(grad[movable], res["grad"][movable])
    np.testing.assert_array_equal(0, res["grad"][~movable])
