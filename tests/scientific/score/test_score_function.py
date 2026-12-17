"""Score-function configuration and upstream gradients for both frontends."""

import numpy as np
import pytest

from tmol_core.runtime import to_numpy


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
