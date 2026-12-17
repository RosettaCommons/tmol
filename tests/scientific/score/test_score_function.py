"""Score-function configuration and upstream gradients for both frontends."""

import numpy as np
import pytest

from tmol_core.runtime import to_numpy
from tmol_core.scoring.channels import TERM_CLASSES
from . import INFERENCE_TERMS, inference_pose


@pytest.fixture
def score_function(api, default_database, device):
    return api.ScoreFunction(default_database, device=device)


@pytest.fixture
def short_pose(api, device, ubq_pdb):
    return api.pose_stack_from_file(
        ubq_pdb,
        device=device,
        residue_end=4,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


def test_whole_pose_gradients_respect_per_pose_upstream_weights(
    api, backend, device, short_pose, score_function
):
    stack = api.PoseStackBuilder.from_poses([short_pose] * 3, device=device)
    score_function.set_weight(api.ScoreType.fa_ljatr, 1.0)
    score_function.set_weight(api.ScoreType.fa_ljrep, 0.55)
    score_function.set_weight(api.ScoreType.fa_lk, 0.8)

    _, single_grad = backend.score_and_grad(short_pose, score_function)
    upstream = np.array([0.25, -1.5, 2.0], dtype=np.float32)
    scorer = score_function.render_whole_pose_scoring_module(stack)
    _, stack_grad = backend.scorer_value_and_grad(
        scorer, stack.coords, weights=backend.array(upstream)
    )
    np.testing.assert_allclose(
        stack_grad,
        single_grad * upstream[:, None, None],
        atol=1e-5,
        rtol=1e-5,
        equal_nan=False,
        strict=True,
    )


def test_zero_weight_does_not_construct_energy_term(api, score_function):
    constraint = api.ScoreType.constraint
    score_function.set_weight(constraint, 0.0)
    assert score_function.all_terms() == []
    assert score_function.get_weight(constraint) == 0

    score_function.set_weight(constraint, 1.0)
    assert len(score_function.all_terms()) == 1
    score_function.set_weight(constraint, 0.0)
    assert score_function.all_terms() == []


def test_zero_weight_removes_term_only_after_last_subterm(api, score_function):
    st = api.ScoreType
    score_function.set_weight(st.fa_ljatr, 1.0)
    score_function.set_weight(st.fa_ljrep, 1.0)
    score_function.set_weight(st.fa_ljrep, 0.0)
    assert len(score_function.all_terms()) == 1
    score_function.set_weight(st.fa_ljatr, 0.0)
    assert score_function.all_terms() == []


@pytest.mark.parametrize(
    "channel", ["ref", "fa_ljrep"], ids=lambda name: f"ScoreType.{name}"
)
def test_replacing_options_restores_default_scores(
    api, short_pose, score_function, default_database, channel
):
    score_function.set_weight(api.ScoreType[channel], 1.0)

    def score():
        scorer = score_function.render_whole_pose_scoring_module(short_pose)
        return to_numpy(scorer(short_pose.coords)).copy()

    original = score()
    override = {
        name: weight + 123.0
        for name, weight in default_database.scoring.ref.weights.items()
    }
    score_function.set_options({"ref_weights": override, "soft_rep": True})
    assert not np.allclose(score(), original, rtol=1e-5, atol=1e-8)

    # Replacing options must also reset previously configured terms and annotations.
    score_function.set_options({})
    np.testing.assert_allclose(
        score(), original, rtol=1.3e-6, atol=1e-5, equal_nan=False, strict=True
    )


# Unweighted whole-pose values, independent of the channel registry.
_UBQ = {
    "cart_lengths": 38.056973,
    "cart_angles": 183.9738,
    "cart_torsions": 27.477377,
    "cart_impropers": 15.025976,
    "cart_hxltorsions": 47.41971,
    "disulfide": 0.0,
    "metal_coordination": 0.0,
    "fa_ljatr": -417.02362,
    "fa_ljrep": 240.7147,
    "fa_lk": 301.93347,
    "fa_elec": -134.03497,
    "hbond": -55.675613,
    "lk_ball_iso": 422.03955,
    "lk_ball": 172.19647,
    "lk_bridge": 1.5817453,
    "lk_bridge_uncpl": 11.031567,
    "rama": -4.582839,
    "omega": 4.100171,
    "ref": -41.275,
    "dunbrack_rot": 70.64968,
    "dunbrack_rotdev": 240.31009,
    "dunbrack_semirot": 99.660904,
    "gen_torsions": 0.0,
    "na_torsion": 0.0,
    "na_torsion_well": 0.0,
}

_PROTEIN_DNA = {
    "cart_lengths": 157.134415,
    "cart_angles": 963.831909,
    "cart_torsions": 24.962364,
    "cart_impropers": 17.351271,
    "cart_hxltorsions": 26.123291,
    "disulfide": 0.0,
    "metal_coordination": 0.0,
    "fa_ljatr": -1210.854248,
    "fa_ljrep": 805.99408,
    "fa_lk": 809.681763,
    "fa_elec": -337.304199,
    "hbond": -173.997391,
    "lk_ball_iso": 1093.317017,
    "lk_ball": 401.814789,
    "lk_bridge": 2.490202,
    "lk_bridge_uncpl": 23.22233,
    "rama": 97.412605,
    "omega": 133.222443,
    "ref": -55.255344,
    "dunbrack_rot": 198.613831,
    "dunbrack_rotdev": 553.206238,
    "dunbrack_semirot": 175.140625,
    "gen_torsions": 0.0,
    "na_torsion": 367.353271,
    "na_torsion_well": 57.982567,
}


def _pose(api, device, pdb):
    return api.pose_stack_from_file(
        pdb,
        device=device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


def _assert_channels(score, values, expected, tolerance):
    channels = [st.name for st in score.all_score_types()]
    assert set(channels) == expected.keys()
    values = to_numpy(values)
    assert values.shape == (len(expected), 1)
    for name, row in zip(channels, values):
        np.testing.assert_allclose(
            row,
            [expected[name]],
            rtol=tolerance,
            atol=tolerance,
            equal_nan=False,
            err_msg=name,
        )


@pytest.mark.parametrize("weights", ["beta2016", "beta_soft"])
def test_hydroxyl_torsion_weight(
    ubq_pdb, default_database, api, backend, device, weights
):
    pose = _pose(api, device, ubq_pdb)
    score = backend.score_from_file(weights, default_database)
    scorer = score.render_whole_pose_scoring_module(pose)
    lane = score.all_score_types().index(api.ScoreType.cart_hxltorsions)

    def evaluate(weighted):
        def torsion(coords):
            return scorer(coords, sum_terms=False, apply_weights=weighted)[lane]

        return backend.scorer_value_and_grad(torsion, pose.coords)

    raw, grad = evaluate(False)
    weighted, weighted_grad = evaluate(True)
    assert np.isfinite(raw).all() and (raw > 0).all()
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0
    for actual, expected in ((weighted, raw), (weighted_grad, grad)):
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1.3e-6,
            atol=1e-5,
            equal_nan=False,
            strict=True,
        )


def test_soft_score_function_all_score_types(
    ubq_pdb, default_database, api, backend, device
):
    pose = _pose(api, device, ubq_pdb)
    score = backend.score_from_file("beta_soft", default_database)
    scorer = score.render_whole_pose_scoring_module(pose)
    values = scorer(pose.coords, sum_terms=False, apply_weights=False)
    # Only the repulsive shoulder and reference energies differ for this input.
    expected = dict(_UBQ, fa_ljrep=39.92654, ref=18.7695)
    _assert_channels(score, values, expected, 1e-3)


def _assert_beta2016(api, device, pdb, expected, tolerance):
    pose = _pose(api, device, pdb)
    score = api.beta2016_score_function(device=device)
    scorer = score.render_whole_pose_scoring_module(pose)
    _assert_channels(score, scorer.unweighted_scores(pose.coords), expected, tolerance)


def test_score_function_all_score_types(api, device, ubq_pdb):
    _assert_beta2016(api, device, ubq_pdb, _UBQ, 1e-3)


def test_score_function_all_score_types_protein_dna(api, device, protein_dna_pdb):
    _assert_beta2016(api, device, protein_dna_pdb, _PROTEIN_DNA, 1e-4)


def test_beta2016_terms_by_body_count(api, backend, device, default_database):
    score = backend.term_classes()
    sfxn = api.beta2016_score_function(device=device, param_db=default_database)
    expected = {
        score.LJLKEnergyTerm: 2,
        score.ElecEnergyTerm: 2,
        score.HBondEnergyTerm: 2,
        score.CartBondedEnergyTerm: 2,
        score.DisulfideEnergyTerm: 2,
        score.BackboneTorsionEnergyTerm: 2,
        score.DunbrackEnergyTerm: 1,
        score.LKBallEnergyTerm: 2,
        score.RefEnergyTerm: 1,
        score.GenBondedEnergyTerm: 2,
        score.NaTorsionEnergyTerm: 2,
        score.MetalCoordinationEnergyTerm: 2,
    }
    assert [type(term) for term in sfxn.all_terms()] == list(expected)
    for count, terms in ((1, sfxn.one_body_terms()), (2, sfxn.two_body_terms())):
        assert [type(term) for term in terms] == [
            cls for cls, n in expected.items() if n == count
        ]
    assert sfxn.multi_body_terms() == []


@pytest.mark.parametrize("term_class", INFERENCE_TERMS, ids=TERM_CLASSES.__getitem__)
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["dtype0", "dtype1"])
@pytest.mark.parametrize("inference", [False, True])
def test_direct_inference_preserves_values_and_later_gradients(
    term_class,
    dtype,
    inference,
    ubq_pdb,
    disulfide_pdb,
    default_database,
    backend,
    api,
    device,
):
    pose = inference_pose(api, device, ubq_pdb, disulfide_pdb)
    scorer = backend.term_renderer(term_class, default_database, pose)()
    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), dtype)
        expected, expected_grad = backend.scorer_value_and_grad(scorer, coords)
        actual = backend.inference(scorer, coords, inference)
        assert actual.device == device
        after, after_grad = backend.scorer_value_and_grad(scorer, coords)

    # Keep the original dtype tolerances on CUDA and for Dunbrack. Other CPU
    # paths are exact except for rounding in the ARM64 energy-only HBond kernel.
    exact = backend.requested_device != "cuda" and term_class != "dunbrack"
    rtol, atol = (1e-7, 1e-7) if dtype == np.float64 else (1.3e-6, 1e-5)
    if exact:
        rtol = atol = 0
    energy_rtol, energy_atol = rtol, atol
    if exact and term_class == "hbond":
        energy_rtol, energy_atol = (
            (1e-13, 1e-12) if dtype == np.float64 else (1e-6, 1e-5)
        )
    np.testing.assert_allclose(
        to_numpy(actual),
        expected,
        rtol=energy_rtol,
        atol=energy_atol,
        strict=True,
        equal_nan=False,
    )
    for got, want in ((after, expected), (after_grad, expected_grad)):
        np.testing.assert_allclose(
            got, want, rtol=rtol, atol=atol, strict=True, equal_nan=False
        )
