"""Score-function configuration and upstream gradients for both frontends."""

from contextlib import nullcontext

import numpy as np
import pytest

from tests.scientific.pose import distinct_proteins
from tmol_core.runtime import get_runtime, to_numpy
from tmol_core.scoring.channels import TERM_CLASSES
from . import INFERENCE_TERMS, inference_pose


@pytest.fixture
def score_function(api, default_database, device):
    return api.ScoreFunction(default_database, device=device)


@pytest.fixture
def short_pose(ubiquitin):
    return ubiquitin(4)


@pytest.fixture
def ljlk(api, score_function):
    score_function.set_weight(api.ScoreType.fa_ljatr, 1.0)
    score_function.set_weight(api.ScoreType.fa_ljrep, 0.55)
    score_function.set_weight(api.ScoreType.fa_lk, 0.8)

    return score_function


def test_pose_score_smoke(api, device, short_pose, ljlk):
    batch = api.PoseStackBuilder.from_poses([short_pose] * 100, device=device)
    scores = ljlk.render_whole_pose_scoring_module(batch)(batch.coords)
    assert scores.shape == (100,)
    assert np.isfinite(to_numpy(scores)).all()


def test_dense_and_sparse_connection_scores_agree(api, backend, short_pose, ljlk):
    for channel in ("fa_elec", "hbond", "lk_ball"):
        ljlk.set_weight(api.ScoreType[channel], 1.0)
    dense = short_pose.inter_block_bondsep.to_dense()
    pose = short_pose.replace(inter_block_bondsep=dense)
    for render in (
        ljlk.render_whole_pose_scoring_module,
        ljlk.render_block_pair_scoring_module,
    ):
        expected = backend.scorer_value_and_grad(render(short_pose), short_pose.coords)
        actual = backend.scorer_value_and_grad(render(pose), pose.coords)
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_allclose(got, want, rtol=3e-5, atol=1e-4)
    assert pose.inter_block_bondsep is dense


def test_whole_pose_gradients_respect_per_pose_upstream_weights(
    api, backend, device, short_pose, ljlk
):
    stack = api.PoseStackBuilder.from_poses([short_pose] * 3, device=device)
    _, single_grad = backend.score_and_grad(short_pose, ljlk)
    upstream = np.array([0.25, -1.5, 2.0], dtype=np.float32)
    scorer = ljlk.render_whole_pose_scoring_module(stack)
    scores, stack_grad = backend.scorer_value_and_grad(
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

    # A wider atom stride changes flattened offsets after the first pose.
    original = stack.coords
    stack.coords = backend.array(np.pad(to_numpy(original), ((0, 0), (0, 1), (0, 0))))
    padded_scores, padded_grad = backend.scorer_value_and_grad(
        ljlk.render_whole_pose_scoring_module(stack),
        stack.coords,
        weights=backend.array(upstream),
    )
    close = dict(atol=1e-5, rtol=1e-5, strict=True, equal_nan=False)
    np.testing.assert_allclose(padded_scores, scores, **close)
    np.testing.assert_allclose(padded_grad[:, :-1], stack_grad, **close)
    np.testing.assert_array_equal(padded_grad[:, -1], 0)
    np.testing.assert_allclose(to_numpy(scorer(original)), scores, **close)


def test_zero_weight_does_not_construct_energy_term(api, score_function):
    with pytest.raises(NotImplementedError, match="sentinel"):
        score_function.get_weight(api.ScoreType.n_score_types)
    with pytest.raises(NotImplementedError, match="sentinel"):
        score_function.set_weight(api.ScoreType.n_score_types, 0.0)

    constraint = api.ScoreType.constraint
    for invalid in (np.nan, np.inf, 1e100):
        with pytest.raises(ValueError, match="finite"):
            score_function.set_weight(constraint, invalid)
        assert score_function.all_terms() == []
        assert score_function.get_weight(constraint) == 0

    for zero in (0.0, 1e-50):  # Both are zero in the default FP32 storage.
        score_function.set_weight(constraint, zero)
        assert score_function.all_terms() == []
        assert score_function.get_weight(constraint) == 0

    score_function.set_weight(constraint, 1.0)
    assert len(score_function.all_terms()) == 1
    score_function.set_weight(constraint, 0.0)
    assert score_function.all_terms() == []


def test_clone_has_independent_weights_and_term_membership(api, score_function):
    channel = api.ScoreType.constraint
    score_function.set_weight(channel, 1.0)
    clone = score_function.clone()
    clone.set_weight(channel, 0.0)
    assert clone.all_terms() == []
    assert len(score_function.all_terms()) == 1
    assert score_function.get_weight(channel) == 1


def test_zero_weight_removes_term_only_after_last_subterm(api, score_function):
    st = api.ScoreType
    score_function.set_weight(st.fa_ljatr, 1.0)
    score_function.set_weight(st.fa_ljrep, np.float32(1.0))
    with pytest.raises(ValueError, match="finite"):
        score_function.set_weight(st.fa_ljrep, -np.inf)
    assert score_function.get_weight(st.fa_ljrep) == 1
    score_function.set_weight(st.fa_ljrep, 0.0)
    assert len(score_function.all_terms()) == 1
    score_function.set_weight(st.fa_ljatr, 0.0)
    assert score_function.all_terms() == []


def test_removing_last_term_leaves_a_zero_score(
    api, backend, short_pose, score_function
):
    score_function.set_weight(api.ScoreType.fa_lk, 0.8)
    score_function.set_weight(api.ScoreType.fa_lk, 0.0)
    blocks = short_pose.max_n_blocks
    for render, shape in (
        (score_function.render_whole_pose_scoring_module, (1,)),
        (score_function.render_block_pair_scoring_module, (1, blocks, blocks)),
    ):
        scorer = render(short_pose)
        total, grad = backend.scorer_value_and_grad(scorer, short_pose.coords)
        assert total.shape == shape
        np.testing.assert_array_equal(total, 0)
        np.testing.assert_array_equal(grad, 0)
        assert scorer(short_pose.coords, sum_terms=False).shape == (0, *shape)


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
    updated = score()
    assert not np.allclose(updated, original, rtol=1e-5, atol=1e-8)

    if channel == "ref":
        previous = score_function.render_whole_pose_scoring_module(short_pose)
        changed = override.copy()
        override.update(default_database.scoring.ref.weights)
        np.testing.assert_array_equal(score(), original)
        pairs = score_function.render_block_pair_scoring_module(short_pose)
        np.testing.assert_allclose(
            to_numpy(pairs(short_pose.coords)).sum(axis=(1, 2)), original, atol=1e-5
        )
        np.testing.assert_array_equal(to_numpy(previous(short_pose.coords)), updated)
        override.update(changed)
        np.testing.assert_array_equal(score(), updated)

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
    "cart_impropers": 15.986567,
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
    "cart_impropers": 23.081558,
    "cart_hxltorsions": 26.123291,
    "disulfide": 0.0,
    "metal_coordination": 0.0,
    "fa_ljatr": -1210.854248,
    "fa_ljrep": 805.99408,
    "fa_lk": 809.681763,
    "fa_elec": -337.304199,
    "hbond": -175.331802,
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
    "na_torsion": 367.264343,
    "na_torsion_well": 57.905022,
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


def test_block_pair_scoring_matches_whole_pose(
    api, backend, device, default_database, ubiquitin
):
    score = api.beta2016_score_function(device=device, param_db=default_database)
    score.set_weight(api.ScoreType.fa_ljrep, 3)
    pose = api.PoseStackBuilder.from_poses(
        [ubiquitin(n) for n in (10, 20, 30)], device=device
    )
    whole = score.render_whole_pose_scoring_module(pose)
    pairs = score.render_block_pair_scoring_module(pose)
    for summed in (False, True):
        total = whole(pose.coords, sum_terms=summed)
        matrix = pairs(pose.coords, sum_terms=summed)
        if backend.framework == "torch":
            assert not matrix.requires_grad
        backend.assert_close(total, matrix.sum(axis=(-2, -1)), atol=1e-3, rtol=1e-3)
    if backend.framework == "torch" and device.type == "cpu":
        with backend.module.no_grad():
            parallel = pairs(pose.coords)
            pairs._cpu_term_workers = 0
            assert backend.module.equal(parallel, pairs(pose.coords))


def test_interaction_only_block_pair_scoring_skips_diagonal_terms(
    api, backend, ubiquitin, device, default_database
):
    pose = ubiquitin(10)
    score = api.beta2016_score_function(device=device, param_db=default_database)
    full = score.render_block_pair_scoring_module(pose)
    interaction = score.render_block_pair_scoring_module(pose, interaction_only=True)
    mask = ~np.eye(pose.max_n_blocks, dtype=bool)
    indices = backend.array(mask)
    expected = full(pose.coords, sum_terms=False)[..., indices]
    actual = interaction(pose.coords, sum_terms=False)[..., indices]
    close = dict(rtol=1.3e-6, atol=1e-5)
    backend.assert_close(actual, expected, **close)
    with backend.double_precision():
        selected = interaction.score_interactions(
            pose.coords, backend.array(np.argwhere(mask)), sum_terms=False
        )
    backend.assert_close(selected, expected.sum(axis=-1), **close)

    # Repeated and negative indices must follow ordinary matrix indexing.
    pairs = backend.array([[0, -1], [0, -1], [3, 1]], np.int32)
    for weighted in (False, True):

        def select(coords):
            return interaction.score_interactions(
                coords, pairs, sum_terms=False, apply_weights=weighted
            )

        def reference(coords):
            matrix = interaction(coords, sum_terms=False, apply_weights=weighted)
            return matrix[..., pairs[:, 0], pairs[:, 1]].sum(axis=-1)

        actual, gradient = backend.scorer_value_and_grad(select, pose.coords)
        expected, expected_gradient = backend.scorer_value_and_grad(
            reference, pose.coords
        )
        forward = backend.inference(select, pose.coords, optimized=False)
        assert forward.device == device
        for result in (to_numpy(forward), actual):
            np.testing.assert_allclose(
                result, expected, equal_nan=False, strict=True, **close
            )
        np.testing.assert_allclose(
            gradient,
            expected_gradient,
            rtol=1e-4,
            atol=1e-4,
            equal_nan=False,
            strict=True,
        )
    if backend.framework == "torch":
        assert len(interaction._active_term_modules) < len(full._active_term_modules)


def test_score_interactions_validates_block_pairs(api, backend, device, ubiquitin):
    pose = ubiquitin(2)
    scorer = api.beta2016_score_function(
        device=device
    ).render_block_pair_scoring_module(pose, interaction_only=True)
    with pytest.raises(ValueError, match="shape"):
        scorer.score_interactions(pose.coords, backend.array([0, 0], np.int64))
    with pytest.raises(TypeError, match="integer"):
        scorer.score_interactions(pose.coords, backend.array([[0, 0]], np.float32))


def test_block_pair_gradients_respect_sparse_upstream_weights(
    api, backend, device, default_database, ubiquitin
):
    pose = ubiquitin(10)
    score = api.beta2016_score_function(device=device, param_db=default_database)
    scorer = score.render_block_pair_scoring_module(pose)
    half = np.arange(pose.max_n_blocks) < pose.max_n_blocks // 2
    cross = (half[:, None] != half[None, :])[None]

    def gradient(weights):
        return backend.scorer_value_and_grad(
            scorer, pose.coords, weights=backend.array(weights, np.float32)
        )[1]

    reference = gradient(np.ones_like(cross)) - gradient(~cross)
    np.testing.assert_allclose(
        gradient(cross), reference, atol=2e-3, rtol=2e-3, equal_nan=False, strict=True
    )


def virtual_pose(backend, ubq_pdb, count, include_virtual):
    records = [
        line
        for line in ubq_pdb.splitlines()
        if line.startswith("ATOM") and int(line[22:26]) <= count
    ]
    if include_virtual:
        # Put the virtual frame in the middle of Ile3 on a separate chain.
        for i, (x, y) in enumerate(
            ((26.849, 29.656), (27.849, 29.656), (26.849, 30.656)), 1
        ):
            records.append(
                f"ATOM  {len(records) + 1:5d}  A{i}  VRT V{count + 1:4d}"
                f"    {x:8.3f}{y:8.3f}   6.217  1.00 30.00           C  "
            )
    pose = backend.canonical_pdb_pose("\n".join([*records, "END", ""]))
    assert pose.max_n_blocks == count + int(include_virtual)
    if include_virtual:
        assert pose.block_type(0, count).name == "VRT"
    return pose


def test_virtual_residue_scoring(api, backend, device, ubq_pdb):
    score = api.beta2016_score_function(device=device)

    def evaluate(include_virtual):
        poses = [virtual_pose(backend, ubq_pdb, n, include_virtual) for n in (4, 6, 5)]
        batch = api.PoseStackBuilder.from_poses(poses, device=device)
        scorer = score.render_whole_pose_scoring_module(batch)
        return scorer(batch.coords), scorer.unweighted_scores(batch.coords)

    for original, with_virtual in zip(evaluate(False), evaluate(True), strict=True):
        backend.assert_close(original, with_virtual, rtol=1.3e-6, atol=1e-5)


# Rosetta beta_nov16 weighted energy at table grid nodes:
# 0.5 * RamaPrePro::eval_rpp_rama_score + 0.61 * P_AA::P_AA_pp_energy
# (residue, next residue, phi, psi) -> energy
ROSETTA_RAMA = {
    ("ALA", "PRO", -60, -40): 3.0667,
    ("ALA", "PRO", -60, 140): 1.9601,
    ("ALA", "PRO", -140, 130): 3.7606,
    ("ALA", "PRO", 60, 40): 4.5246,
    ("ALA", "ALA", -60, -40): -0.4532,
    ("ALA", "ALA", -60, 140): -0.7805,
    ("ALA", "ALA", -140, 130): 0.7868,
    ("ALA", "ALA", 60, 40): 1.0350,
    ("GLY", "PRO", -60, -40): 5.0688,
    ("GLY", "PRO", -60, 140): 4.7291,
    ("GLY", "PRO", -140, 130): 7.2943,
    ("GLY", "PRO", 60, 40): 4.2070,
    ("GLY", "ALA", -60, -40): 1.3911,
    ("GLY", "ALA", -60, 140): 1.3025,
    ("GLY", "ALA", -140, 130): 4.0461,
    ("GLY", "ALA", 60, 40): -0.2152,
    ("TYR", "PRO", -60, -40): 3.7810,
    ("TYR", "PRO", -60, 140): 2.3449,
    ("TYR", "PRO", -140, 130): 2.7143,
    ("TYR", "PRO", 60, 40): 4.2182,
    ("TYR", "ALA", -60, -40): 0.2349,
    ("TYR", "ALA", -60, 140): -0.2129,
    ("TYR", "ALA", -140, 130): 0.2471,
    ("TYR", "ALA", 60, 40): 0.9181,
}


@pytest.mark.parametrize("sfxn_file", ["beta2016.sfxn", "beta_soft.sfxn"])
def test_weighted_rama_matches_rosetta(default_database, sfxn_file, backend, api):
    """Weighted rama at grid nodes equals Rosetta's, before proline and elsewhere.

    Guards two bugs: support/scoring/_rewrite_rama_binary.py renormalized each
    prepro table, but Rosetta's prepro probabilities are normalized jointly over
    all amino acids, which shifted every *_prepro table by a constant; and
    beta2016.sfxn / beta_soft.sfxn weighted rama by 0.5 although the tables
    already carry the 0.5 rama_prepro and 0.61 p_aa_pp weights.
    """
    sfxn = backend.score_from_file(sfxn_file.removesuffix(".sfxn"), default_database)
    weight = float(sfxn.get_weight(api.ScoreType.rama))
    tables = {t.table_id: t.table for t in default_database.scoring.rama.rama_tables}

    for (res, next_res, phi, psi), expected in ROSETTA_RAMA.items():
        table = tables[res + ("_prepro" if next_res == "PRO" else "")]
        value = weight * float(table[(phi + 180) // 10, (psi + 180) // 10])
        assert value == pytest.approx(expected, abs=1e-3), (res, next_res, phi, psi)


def test_rerender_after_host_topology_edit(api, device, score_function, backend):
    left, right = (
        api.extended_pose_stack_from_sequences(seq, device=device)
        for seq in ("LAA", "IAA")
    )
    assert left.coords.shape == right.coords.shape
    score_function.set_weight(api.ScoreType.fa_elec, 1.0)
    score_function.set_weight(api.ScoreType.cart_lengths, 1.0)
    for render in (
        score_function.render_whole_pose_scoring_module,
        score_function.render_block_pair_scoring_module,
    ):
        types = to_numpy(left.block_type_ind).copy()
        pose = left.replace(block_type_ind=types)
        original = render(pose)
        types[...] = to_numpy(right.block_type_ind)
        updated = render(pose)
        for actual, expected in ((original, render(left)), (updated, render(right))):
            got = backend.scorer_value_and_grad(actual, left.coords)
            want = backend.scorer_value_and_grad(expected, left.coords)
            for value, ref in zip(got, want, strict=True):
                np.testing.assert_allclose(value, ref, rtol=3e-5, atol=3e-4)


@pytest.mark.jax_only
@pytest.mark.parametrize(
    "name, channel, partner",
    [
        ("ref", "ref", "hbond"),
        ("elec", "fa_elec", "fa_ljatr"),
        ("lk_ball", "lk_bridge", "hbond"),
    ],
)
def test_jax_overrides_survive_fusion_and_reweighting(
    api, backend, short_pose, score_function, name, channel, partner
):
    base = getattr(backend.term_classes(), TERM_CLASSES[name])
    key = api.ScoreType[channel]

    class Custom(base):
        @classmethod
        def evaluate(cls, state, coords, **kwargs):
            scores = super().evaluate(state, coords, **kwargs)
            scores[key] = scores[key] + 7
            return scores

        def __call__(self, pose, state, coords, **kwargs):
            scores = super().__call__(pose, state, coords, **kwargs)
            scores[key] = scores[key] + coords[:, 0, 0]
            return scores

    class CustomScore(api.ScoreFunction):
        def _create_term_for_score_type(self, st):
            if st == key:
                return Custom(self.param_db)
            return super()._create_term_for_score_type(st)

    custom = CustomScore(score_function.param_db)
    for score in (score_function, custom):
        score.set_weight(key, 0.75)
        score.set_weight(api.ScoreType[partner], 0.5)
    x = short_pose.coords
    for mask in (None, np.array([[True, False, False, False]])):
        original, changed = (
            score.render_whole_pose_scoring_module(short_pose, movable_blocks=mask)
            for score in (score_function, custom)
        )
        expected = backend.scorer_value_and_grad(
            lambda c: original(c) + 0.75 * (7 + c[:, 0, 0]), x
        )
        cloned = custom.clone().render_whole_pose_scoring_module(
            short_pose, movable_blocks=mask
        )
        for scorer in (changed, original.with_weights(custom), cloned):
            energy, grad = backend.scorer_value_and_grad(scorer, x)
            np.testing.assert_allclose(energy, expected[0], rtol=3e-5, atol=3e-4)
            np.testing.assert_allclose(grad, expected[1], rtol=3e-5, atol=3e-4)
    with pytest.raises(ValueError, match="Custom"):
        custom.render_block_pair_scoring_module(short_pose)


@pytest.mark.parametrize("channel", ["fa_ljrep", "omega"])
def test_score_term_factory_smoke(api, score_function, channel):
    score_type = api.ScoreType[channel]
    term = score_function._create_term_for_score_type(score_type)
    assert term
    assert score_type in term.score_types()


@pytest.mark.parametrize(
    "name",
    [
        "backbone_torsion",
        "cartbonded",
        "disulfide",
        "dunbrack",
        "elec",
        "genbonded",
        "hbond",
        "ljlk",
        "lk_ball",
        "na_torsion",
        "ref",
    ],
)
def test_score_term_device(backend, default_database, short_pose, device, name):
    """Torch places tables at construction. JAX uses the input pose's device."""
    cls = getattr(backend.term_classes(), TERM_CLASSES[name])
    if backend.framework == "torch":
        from tests.scientific.execution import prepare_torch_term

        term = cls(param_db=default_database, device=device)
        if name == "ljlk":
            assert term.type_params.lj_radius.device == device
            assert term.global_params.max_dis.device == device
        else:
            assert term.device == device
        if name == "disulfide":
            assert term.global_params.a_mu.device == device
        elif name == "elec":
            assert term.global_params.elec_max_dis.device == device
        elif name == "hbond":
            assert term.hb_param_db.global_param_table.device == device
            assert term.hb_param_db.pair_param_table.device == device
            assert term.hb_param_db.pair_poly_table.device == device
        prepare_torch_term(term, short_pose)
        values = term.render_whole_pose_scoring_module(short_pose)(short_pose.coords)
    else:
        term = cls(param_db=default_database)
        state = term.setup_for_pose_stack(short_pose)
        values = term(short_pose, state).values()
    assert len(values) == len(term.score_types()) > 0
    assert all(value.device == device for value in values)


def test_weight_tensor_refresh_preserves_score_type_order(api, backend, score_function):
    st = api.ScoreType
    score_function.set_weight(st.fa_ljatr, 1.0)
    score_function.set_weight(st.fa_ljrep, 2.0)
    score_function.set_weight(st.fa_lk, 3.0)

    def check(rep):
        backend.assert_close(
            score_function.weights_tensor(),
            backend.array([1.0, rep, 3.0], np.float32),
            rtol=1.3e-6,
            atol=1e-5,
        )

    check(2.0)
    channels = score_function.all_score_types()
    if backend.framework == "torch":
        indices = score_function._weight_indices_tensor
    score_function.set_weight(st.fa_ljrep, 4.0)
    check(4.0)
    assert score_function.all_score_types() is channels
    if backend.framework == "torch":
        assert score_function._weight_indices_tensor is indices
        weight = backend.module.tensor(
            2.0, device=score_function.device, requires_grad=True
        )
        score_function.set_weight(st.fa_ljrep, weight)
        score_function.weights_tensor().sum().backward()
        assert weight.grad.item() == 1


def _fused_scorer(backend, score, pose):
    assert len(score._fused_nonbonded_terms()) == 2
    scorer = score.render_whole_pose_scoring_module(pose)
    if backend.framework == "torch":
        module = scorer.gpu if backend.requested_device == "mps" else scorer
        assert module._execution_modules[0].classname == "LJLK+Elec"
    return scorer


def test_fused_scoring_releases_database(
    api, backend, device, short_pose, default_database
):
    import copy
    import gc
    import weakref

    score = api.ScoreFunction(copy.copy(default_database), device=device)
    owner = weakref.ref(score.param_db)
    score.set_weight(api.ScoreType.fa_ljrep, 1.0)
    score.set_weight(api.ScoreType.fa_elec, 1.0)
    _fused_scorer(backend, score, short_pose)
    del score
    gc.collect()
    assert owner() is None


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_fused_pose_accumulation_stability(
    api, backend, device, systems_bysize, score_function, weighted, batched
):
    proteins = distinct_proteins(api, systems_bysize, device)
    pose = (
        api.PoseStackBuilder.from_poses(proteins, device=device)
        if batched
        else proteins[-1]
    )
    st = api.ScoreType
    for term, weight in (
        (st.fa_ljatr, 1.0),
        (st.fa_ljrep, 0.55),
        (st.fa_lk, 1.0),
        (st.fa_elec, 1.0),
    ):
        score_function.set_weight(term, weight)
    scorer = _fused_scorer(backend, score_function, pose)
    torch = backend.framework == "torch"
    if torch and backend.requested_device == "cuda":
        scorer._force_weighted_fusion_for_cuda_graph = weighted
    with (
        backend.double_precision(),
        backend.module.no_grad() if torch else nullcontext(),
    ):
        be = get_runtime()
        reference = scorer(be.cast(pose.coords, backend.xp.float64), sum_terms=weighted)
        repeated = be.stack(
            [scorer(pose.coords, sum_terms=weighted) for _ in range(32)]
        )
        assert repeated.dtype == backend.xp.float32
        assert reference.dtype == backend.xp.float64
        backend.assert_close(
            be.cast(repeated, reference.dtype),
            be.broadcast_to(reference, repeated.shape),
            rtol=1e-4,
            atol=1e-3,
        )
        # Workgroup order must not move any result by more than FP32 rounding.
        backend.assert_close(
            repeated,
            be.broadcast_to(repeated[0], repeated.shape),
            rtol=np.finfo(np.float32).eps,
            atol=0,
        )


def test_fused_ljlk_elec_weighted_gradient_finite_difference(
    backend, api, score_function, ubiquitin
):
    pose = ubiquitin(2)
    st = api.ScoreType
    for term, weight in (
        (st.fa_ljatr, 0.7),
        (st.fa_ljrep, -0.3),
        (st.fa_lk, 1.1),
        (st.fa_elec, 0.4),
    ):
        score_function.set_weight(term, weight)
    scorer = _fused_scorer(backend, score_function, pose)

    def total(coords):
        return scorer(coords).sum()

    options = dict(eps=1e-6, atol=2e-5, rtol=2e-3)
    if backend.framework == "torch":
        coords = pose.coords.double().requires_grad_(True)
        backend.module.autograd.gradcheck(total, (coords,), fast_mode=True, **options)
    else:
        backend.gradcheck(total, pose.coords, **options)


def test_fused_ljlk_elec_backward_respects_lane_and_pose_weights(
    api, backend, device, default_database, short_pose, monkeypatch
):
    pose = api.PoseStackBuilder.from_poses([short_pose, short_pose], device=device)
    torch = backend.framework == "torch"
    if torch and device.type == "cpu":
        monkeypatch.setattr(backend.module, "get_num_threads", lambda: 1)
    score = api.beta2016_score_function(device=device, param_db=default_database)
    scorer = _fused_scorer(backend, score, pose)
    if torch:

        def raw(module, coords):
            return backend.module.cat([term(coords) for term in module.term_modules])

        def separate(coords):
            if backend.requested_device == "mps":
                return scorer.plan.unsplit_lanes(*scorer._run(coords, raw))
            return raw(scorer, coords)

    else:
        terms = score._setup(pose)

        def separate(coords):
            values = {}
            for term, state in terms:
                values.update(term.evaluate(state, coords))
            return backend.xp.stack(
                [values[channel] for channel in score.all_score_types()]
            )

    def fused(coords):
        return scorer(coords, sum_terms=False, apply_weights=False)

    shape = (len(score.all_score_types()), pose.n_poses)
    weights = backend.xp.linspace(
        -1.25, 1.75, int(np.prod(shape)), device=device, dtype=pose.coords.dtype
    ).reshape(shape)
    expected, expected_grad = backend.scorer_value_and_grad(
        separate, pose.coords, weights=weights
    )
    actual, grad = backend.scorer_value_and_grad(fused, pose.coords, weights=weights)
    np.testing.assert_allclose(
        actual, expected, atol=2e-4, rtol=3e-5, strict=True, equal_nan=False
    )
    np.testing.assert_allclose(
        grad, expected_grad, atol=5e-5, rtol=5e-5, strict=True, equal_nan=False
    )
