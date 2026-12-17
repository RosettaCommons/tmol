"""Score and differentiate the same batches with either frontend."""

import numpy as np
import pytest

from tmol_core.runtime import to_numpy
from tmol_core.scoring.channels import TERM_CHANNELS
from . import pdb_pose, single_term

_TERM_IDS = [
    "cartbonded",
    "disulfide",
    "dunbrack",
    "elec",
    "hbond",
    "ljlk",
    "lk_ball",
    "backbone_torsion",
    "ref",
]
_SIZES = pytest.mark.parametrize("system_size", [40, 75, 150, 300, 600])
_BATCHES = pytest.mark.parametrize("n_poses", ["001", "003", "010", "030", "100"])
_PASSES = pytest.mark.parametrize("benchmark_pass", ["forward", "full", "backward"])


def _benchmark_score(benchmark, backend, mode, score, pose):
    scorer = score.render_whole_pose_scoring_module(pose)
    run = backend.score_pass(scorer, pose.coords, mode)
    result = benchmark(run)
    if result[-1] is None:
        # Ubiquitin has no disulfides. Torch can omit the zero coordinate
        # gradient for this empty term and the sequence-only reference term.
        assert {st.name for st in score.all_score_types()} <= {"ref", "disulfide"}
        result = result[:-1]
    elif mode != "forward":
        assert result[-1].shape == pose.coords.shape
    for value in result:
        assert np.isfinite(to_numpy(value)).all()


def _batch(backend, pdb, n_poses):
    pose = pdb_pose(backend, pdb)
    return backend.api().PoseStackBuilder.from_poses(
        [pose] * int(n_poses), device=backend.device
    )


@pytest.fixture
def scoring_batch(backend, ubq_pdb, n_poses):
    return _batch(backend, ubq_pdb, n_poses)


@_BATCHES
@_PASSES
@pytest.mark.parametrize("energy_term", _TERM_IDS)
@pytest.mark.benchmark(group="res_centric_score_components")
def test_res_centric_score_benchmark(
    benchmark, benchmark_pass, energy_term, scoring_batch, default_database, backend
):
    score = single_term(backend.api(), default_database, backend.device, energy_term)
    _benchmark_score(benchmark, backend, benchmark_pass, score, scoring_batch)


@_BATCHES
@_PASSES
@pytest.mark.parametrize(
    "energy_terms",
    [_TERM_IDS],
    ids=["cartbonded_disulfide_dunbrack_elec_hbond_ljlk_lkb_bbtorsion_ref"],
)
@pytest.mark.benchmark(group="res_centric_combined_score_components")
def test_combined_res_centric_score_benchmark(
    benchmark,
    benchmark_pass,
    energy_terms,
    scoring_batch,
    default_database,
    api,
    backend,
):
    score = api.ScoreFunction(default_database, device=backend.device)
    for term in energy_terms:
        for channel in TERM_CHANNELS[term]:
            score.set_weight(api.ScoreType[channel], 1.0)
    _benchmark_score(benchmark, backend, benchmark_pass, score, scoring_batch)


@_BATCHES
@pytest.mark.parametrize("benchmark_pass", ["forward", "full"])
@pytest.mark.parametrize("variant", ["na_torsion", "beta2016_no_na", "beta2016"])
@pytest.mark.benchmark(group="na_torsion_score")
def test_na_torsion_benchmark(
    benchmark, benchmark_pass, variant, n_poses, dna_pdb, default_database, api, backend
):
    pose = _batch(backend, dna_pdb, n_poses)
    device = backend.device
    if variant == "na_torsion":
        score = single_term(api, default_database, device, variant)
    else:
        score = api.beta2016_score_function(device=device, param_db=default_database)
        if variant == "beta2016_no_na":
            # Build without the term so neither frontend times an inactive kernel.
            beta = score
            score = api.ScoreFunction(default_database, device=device)
            for st in beta.all_score_types():
                weight = float(beta.get_weight(st))
                if st.name not in TERM_CHANNELS["na_torsion"] and weight:
                    score.set_weight(st, weight)
    _benchmark_score(benchmark, backend, benchmark_pass, score, pose)


@pytest.mark.benchmark(group="res_centric_build_posestack")
@_SIZES
def test_build_posestack(benchmark, systems_bysize, system_size, backend):
    pose = benchmark(backend.canonical_pdb_pose, systems_bysize[system_size])
    assert pose.n_poses == 1


@pytest.mark.benchmark(group="res_centric_render_module")
@_SIZES
def test_render_module(benchmark, systems_bysize, system_size, api, backend):
    pose = backend.canonical_pdb_pose(systems_bysize[system_size])

    def setup():
        score = api.beta2016_score_function(device=backend.device)
        return score.render_whole_pose_scoring_module(pose)

    assert callable(benchmark(setup))


@pytest.mark.benchmark(group="total_score_onepass")
@_SIZES
def test_full(benchmark, systems_bysize, system_size, api, backend):
    pose = backend.canonical_pdb_pose(systems_bysize[system_size])
    score = api.beta2016_score_function(device=backend.device)
    _benchmark_score(benchmark, backend, "full", score, pose)
