import pytest
from tmol.tests import zero_padded_counts

from tmol import ScoreFunction, beta2016_score_function

from tmol import PoseStackBuilder, pose_stack_from_file
from tmol.io._canonical_ordering import (
    _default_canonical_ordering,
    _default_packed_block_types,
    _canonical_form_from_pdb,
)
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form

from tmol.score import (
    CartBondedEnergyTerm,
    DisulfideEnergyTerm,
    DunbrackEnergyTerm,
    ElecEnergyTerm,
    HBondEnergyTerm,
    LJLKEnergyTerm,
    LKBallEnergyTerm,
    BackboneTorsionEnergyTerm,
    RefEnergyTerm,
)

_TERMS = [
    CartBondedEnergyTerm,
    DisulfideEnergyTerm,
    DunbrackEnergyTerm,
    ElecEnergyTerm,
    HBondEnergyTerm,
    LJLKEnergyTerm,
    LKBallEnergyTerm,
    BackboneTorsionEnergyTerm,
    RefEnergyTerm,
]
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
_BATCHES = pytest.mark.parametrize("n_poses", zero_padded_counts([1, 3, 10, 30, 100]))
_PASSES = pytest.mark.parametrize("benchmark_pass", ["forward", "full", "backward"])


def _benchmark_score(benchmark, benchmark_pass, scorer, coords):
    coords.requires_grad_(benchmark_pass != "forward")
    backward_only = benchmark_pass == "backward"
    cached = scorer(coords).sum() if backward_only else None

    def score_pass():
        scores = cached if backward_only else scorer(coords).sum()
        if coords.requires_grad:
            coords.grad = None
            scores.backward(retain_graph=backward_only)
        return scores.cpu()

    benchmark(score_pass)


@pytest.fixture
def scoring_batch(ubq_pdb, torch_device, n_poses):
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    return PoseStackBuilder.from_poses([pose] * int(n_poses), device=torch_device)


def _render(terms, batch, database):
    sfxn = ScoreFunction(database, device=batch.coords.device)
    for term in terms:
        for st in term.score_types():
            sfxn.set_weight(st, 1.0)
    return sfxn.render_whole_pose_scoring_module(batch)


@_BATCHES
@_PASSES
@pytest.mark.parametrize("energy_term", _TERMS, ids=_TERM_IDS)
@pytest.mark.benchmark(group="res_centric_score_components")
def test_res_centric_score_benchmark(
    benchmark, benchmark_pass, energy_term, scoring_batch, default_database
):
    scorer = _render([energy_term], scoring_batch, default_database)
    _benchmark_score(benchmark, benchmark_pass, scorer, scoring_batch.coords)


@_BATCHES
@_PASSES
@pytest.mark.parametrize(
    "energy_terms",
    [_TERMS],
    ids=["cartbonded_disulfide_dunbrack_elec_hbond_ljlk_lkb_bbtorsion_ref"],
)
@pytest.mark.benchmark(group="res_centric_combined_score_components")
def test_combined_res_centric_score_benchmark(
    benchmark, benchmark_pass, energy_terms, scoring_batch, default_database
):
    scorer = _render(energy_terms, scoring_batch, default_database)
    _benchmark_score(benchmark, benchmark_pass, scorer, scoring_batch.coords)


@pytest.mark.benchmark(group="res_centric_build_posestack")
@pytest.mark.parametrize("system_size", [40, 75, 150, 300, 600])
def test_build_posestack(
    benchmark, systems_bysize, system_size, default_database, torch_device
):
    @benchmark
    def setup():
        co = _default_canonical_ordering()
        pbt = _default_packed_block_types(torch_device)
        canonical_form = _canonical_form_from_pdb(
            co, systems_bysize[system_size], torch_device
        )
        _ = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    setup


@pytest.mark.benchmark(group="res_centric_render_module")
@pytest.mark.parametrize("system_size", [40, 75, 150, 300, 600])
def test_render_module(
    benchmark, systems_bysize, system_size, default_database, torch_device
):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(
        co, systems_bysize[system_size], torch_device
    )
    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    @benchmark
    def setup():
        sfxn = beta2016_score_function(device=torch_device)
        _ = sfxn.render_whole_pose_scoring_module(pose_stack)

    setup


@pytest.mark.benchmark(group="total_score_onepass")
@pytest.mark.parametrize("system_size", [40, 75, 150, 300, 600])
def test_full(benchmark, systems_bysize, system_size, torch_device):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(
        co, systems_bysize[system_size], torch_device
    )
    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    sfxn = beta2016_score_function(device=torch_device)
    scorer = sfxn.render_whole_pose_scoring_module(pose_stack)

    _benchmark_score(benchmark, "full", scorer, pose_stack.coords)
