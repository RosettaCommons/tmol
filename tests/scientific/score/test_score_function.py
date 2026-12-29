"""Score-function configuration and upstream gradients for both frontends."""

from contextlib import nullcontext
import copy
import gc
import weakref

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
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
    for name, w in (("fa_ljatr", 1.0), ("fa_ljrep", 0.55), ("fa_lk", 0.8)):
        score_function.set_weight(api.ScoreType[name], w)
    return score_function


_DEFAULT = object()


def _set_weights(api, sfxn, *weights):
    for name, w in weights:
        sfxn.set_weight(api.ScoreType[name], w)


def _whole(sfxn, pose, **kw):
    return sfxn.render_whole_pose_scoring_module(pose, **kw)


def _pairs(sfxn, pose, **kw):
    return sfxn.render_block_pair_scoring_module(pose, **kw)


def _beta(api, device, db=_DEFAULT):
    kw = {"device": device}
    if db is not _DEFAULT:
        kw["param_db"] = db
    return api.beta2016_score_function(**kw)


def _stack(api, poses, device):
    return api.PoseStackBuilder.from_poses(poses, device=device)


def _assert_strict_close(actual, expected, *, rtol=1.3e-6, atol=1e-5):
    assert_allclose(
        actual, expected, rtol=rtol, atol=atol, strict=True, equal_nan=False
    )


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
    arr = to_numpy(values)
    assert arr.shape == (len(expected), 1)
    for name, row in zip(channels, arr):
        assert_allclose(
            row,
            [expected[name]],
            rtol=tolerance,
            atol=tolerance,
            equal_nan=False,
            err_msg=name,
        )


def test_pose_score_smoke(api, device, short_pose, ljlk):
    batch = _stack(api, [short_pose] * 100, device)
    scores = _whole(ljlk, batch)(batch.coords)
    assert scores.shape == (100,) and np.isfinite(to_numpy(scores)).all()


def test_dense_bondsep_matches_sparse(api, backend, short_pose, ljlk):
    _set_weights(api, ljlk, ("fa_elec", 1.0), ("hbond", 1.0), ("lk_ball", 1.0))
    dense = short_pose.inter_block_bondsep.to_dense()
    pose = short_pose.replace(inter_block_bondsep=dense)
    for render in (_whole, _pairs):
        expected = backend.scorer_value_and_grad(
            render(ljlk, short_pose), short_pose.coords
        )
        actual = backend.scorer_value_and_grad(render(ljlk, pose), pose.coords)
        for got, want in zip(actual, expected, strict=True):
            assert_allclose(got, want, rtol=3e-5, atol=1e-4)
    assert pose.inter_block_bondsep is dense


def test_whole_pose_gradients_respect_per_pose_upstream_weights(
    api, backend, device, short_pose, ljlk
):
    stack = _stack(api, [short_pose] * 3, device)
    _, single_grad = backend.score_and_grad(short_pose, ljlk)
    upstream = np.array([0.25, -1.5, 2.0], dtype=np.float32)
    scorer = _whole(ljlk, stack)
    scores, stack_grad = backend.scorer_value_and_grad(
        scorer, stack.coords, weights=backend.array(upstream)
    )
    _assert_strict_close(
        stack_grad, single_grad * upstream[:, None, None], atol=1e-5, rtol=1e-5
    )

    # A wider atom stride changes flattened offsets after the first pose.
    original = stack.coords
    stack.coords = backend.array(np.pad(to_numpy(original), ((0, 0), (0, 1), (0, 0))))
    padded_scores, padded_grad = backend.scorer_value_and_grad(
        _whole(ljlk, stack), stack.coords, weights=backend.array(upstream)
    )
    _assert_strict_close(padded_scores, scores, atol=1e-5, rtol=1e-5)
    _assert_strict_close(padded_grad[:, :-1], stack_grad, atol=1e-5, rtol=1e-5)
    assert_array_equal(padded_grad[:, -1], 0)
    _assert_strict_close(to_numpy(scorer(original)), scores, atol=1e-5, rtol=1e-5)


def test_zero_weight_does_not_construct_energy_term(api, score_function):
    st = api.ScoreType
    with pytest.raises(NotImplementedError, match="sentinel"):
        score_function.get_weight(st.n_score_types)
    with pytest.raises(NotImplementedError, match="sentinel"):
        score_function.set_weight(st.n_score_types, 0.0)

    for invalid in (np.nan, np.inf, 1e100):
        with pytest.raises(ValueError, match="finite"):
            score_function.set_weight(st.constraint, invalid)
        assert (
            score_function.all_terms() == []
            and score_function.get_weight(st.constraint) == 0
        )

    for zero in (0.0, 1e-50):  # Both are zero in the default FP32 storage.
        score_function.set_weight(st.constraint, zero)
        assert (
            score_function.all_terms() == []
            and score_function.get_weight(st.constraint) == 0
        )

    score_function.set_weight(st.constraint, 1.0)
    assert len(score_function.all_terms()) == 1
    score_function.set_weight(st.constraint, 0.0)
    assert score_function.all_terms() == []


def test_clone_has_independent_weights_and_term_membership(api, score_function):
    channel = api.ScoreType.constraint
    score_function.set_weight(channel, 1.0)
    clone = score_function.clone()
    clone.set_weight(channel, 0.0)
    assert clone.all_terms() == [] and len(score_function.all_terms()) == 1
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


def test_zero_weight_score_function_returns_zero(
    api, backend, short_pose, score_function
):
    score_function.set_weight(api.ScoreType.fa_lk, 0.8)
    score_function.set_weight(api.ScoreType.fa_lk, 0.0)
    blocks = short_pose.max_n_blocks
    for render, shape in ((_whole, (1,)), (_pairs, (1, blocks, blocks))):
        scorer = render(score_function, short_pose)
        total, grad = backend.scorer_value_and_grad(scorer, short_pose.coords)
        assert total.shape == shape
        assert_array_equal(total, 0)
        assert_array_equal(grad, 0)
        assert scorer(short_pose.coords, sum_terms=False).shape == (0, *shape)


@pytest.mark.parametrize(
    "channel", ["ref", "fa_ljrep"], ids=lambda name: f"ScoreType.{name}"
)
def test_replacing_options_restores_default_scores(
    api, short_pose, score_function, default_database, channel
):
    score_function.set_weight(api.ScoreType[channel], 1.0)

    def score():
        return to_numpy(_whole(score_function, short_pose)(short_pose.coords)).copy()

    original = score()
    ref_w = default_database.scoring.ref.weights
    override = {name: w + 123.0 for name, w in ref_w.items()}
    score_function.set_options({"ref_weights": override, "soft_rep": True})
    updated = score()
    assert not np.allclose(updated, original, rtol=1e-5, atol=1e-8)

    if channel == "ref":
        previous = _whole(score_function, short_pose)
        changed = override.copy()
        override.update(ref_w)
        assert_array_equal(score(), original)
        pairs = _pairs(score_function, short_pose)
        assert_allclose(
            to_numpy(pairs(short_pose.coords)).sum(axis=(1, 2)), original, atol=1e-5
        )
        assert_array_equal(to_numpy(previous(short_pose.coords)), updated)
        override.update(changed)
        assert_array_equal(score(), updated)

    score_function.set_options({})
    _assert_strict_close(score(), original)


_GOLDENS = (
    ("cart_lengths", 38.056973, 157.134415),
    ("cart_angles", 183.9738, 963.831909),
    ("cart_torsions", 27.477377, 24.962364),
    ("cart_impropers", 15.986567, 23.081558),
    ("cart_hxltorsions", 47.41971, 26.123291),
    ("disulfide", 0.0, 0.0),
    ("metal_coordination", 0.0, 0.0),
    ("fa_ljatr", -417.02362, -1210.854248),
    ("fa_ljrep", 240.7147, 805.99408),
    ("fa_lk", 301.93347, 809.681763),
    ("fa_elec", -134.03497, -337.304199),
    ("hbond", -55.675613, -175.331802),
    ("lk_ball_iso", 422.03955, 1093.317017),
    ("lk_ball", 172.19647, 401.814789),
    ("lk_bridge", 1.5817453, 2.490202),
    ("lk_bridge_uncpl", 11.031567, 23.22233),
    ("rama", -4.582839, 97.412605),
    ("omega", 4.100171, 133.222443),
    ("ref", -41.275, -55.255344),
    ("dunbrack_rot", 70.64968, 198.613831),
    ("dunbrack_rotdev", 240.31009, 553.206238),
    ("dunbrack_semirot", 99.660904, 175.140625),
    ("gen_torsions", 0.0, 0.0),
    ("na_torsion", 0.0, 367.264343),
    ("na_torsion_well", 0.0, 57.905022),
)
_UBQ = {k: u for k, u, _ in _GOLDENS}
_PROTEIN_DNA = {k: d for k, _, d in _GOLDENS}


@pytest.mark.parametrize("weights", ["beta2016", "beta_soft"])
def test_hydroxyl_torsion_weight(
    ubq_pdb, default_database, api, backend, device, weights
):
    pose = _pose(api, device, ubq_pdb)
    score = backend.score_from_file(weights, default_database)
    scorer = _whole(score, pose)
    lane = score.all_score_types().index(api.ScoreType.cart_hxltorsions)

    def evaluate(weighted):
        return backend.scorer_value_and_grad(
            lambda c: scorer(c, sum_terms=False, apply_weights=weighted)[lane],
            pose.coords,
        )

    raw, grad = evaluate(False)
    weighted, weighted_grad = evaluate(True)
    assert np.isfinite(raw).all() and (raw > 0).all()
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0
    _assert_strict_close(weighted, raw)
    _assert_strict_close(weighted_grad, grad)


@pytest.mark.parametrize(
    "mode, pdb_fixture, expected, tolerance",
    [
        ("beta2016", "ubq_pdb", _UBQ, 1e-3),
        ("beta2016", "protein_dna_pdb", _PROTEIN_DNA, 1e-4),
        ("beta_soft", "ubq_pdb", dict(_UBQ, fa_ljrep=39.92654, ref=18.7695), 1e-3),
    ],
    ids=["beta2016_ubq", "beta2016_protein_dna", "beta_soft_ubq"],
)
def test_score_function_all_score_types(
    request,
    default_database,
    api,
    backend,
    device,
    mode,
    pdb_fixture,
    expected,
    tolerance,
):
    pose = _pose(api, device, request.getfixturevalue(pdb_fixture))
    if mode == "beta2016":
        score = _beta(api, device)
        values = _whole(score, pose).unweighted_scores(pose.coords)
    else:
        score = backend.score_from_file(mode, default_database)
        values = _whole(score, pose)(pose.coords, sum_terms=False, apply_weights=False)
    _assert_channels(score, values, expected, tolerance)


def test_beta2016_terms_by_body_count(api, backend, device, default_database):
    score = backend.term_classes()
    sfxn = _beta(api, device, default_database)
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
    assert [type(t) for t in sfxn.all_terms()] == list(expected)
    for count, terms in ((1, sfxn.one_body_terms()), (2, sfxn.two_body_terms())):
        assert [type(t) for t in terms] == [
            c for c, n in expected.items() if n == count
        ]
    assert sfxn.multi_body_terms() == []


@pytest.mark.parametrize("channel", ["fa_ljrep", "omega"])
def test_score_term_factory_smoke(api, score_function, channel):
    st = api.ScoreType[channel]
    term = score_function._create_term_for_score_type(st)
    assert term and st in term.score_types()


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

    exact = backend.requested_device != "cuda" and term_class != "dunbrack"
    rtol, atol = (
        (0, 0) if exact else ((1e-7, 1e-7) if dtype == np.float64 else (1.3e-6, 1e-5))
    )
    e_rtol, e_atol = (
        ((1e-13, 1e-12) if dtype == np.float64 else (1e-6, 1e-5))
        if (exact and term_class == "hbond")
        else (rtol, atol)
    )
    _assert_strict_close(to_numpy(actual), expected, rtol=e_rtol, atol=e_atol)
    _assert_strict_close(after, expected, rtol=rtol, atol=atol)
    _assert_strict_close(after_grad, expected_grad, rtol=rtol, atol=atol)


def test_block_pair_scoring_matches_whole_pose(
    api, backend, device, default_database, ubiquitin
):
    score = _beta(api, device, default_database)
    score.set_weight(api.ScoreType.fa_ljrep, 3)
    pose = _stack(api, [ubiquitin(n) for n in (10, 20, 30)], device)
    whole, pairs = _whole(score, pose), _pairs(score, pose)
    for summed in (False, True):
        total, matrix = whole(pose.coords, sum_terms=summed), pairs(
            pose.coords, sum_terms=summed
        )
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
    pose, score = ubiquitin(10), _beta(api, device, default_database)
    full, inter = _pairs(score, pose), _pairs(score, pose, interaction_only=True)
    mask = ~np.eye(pose.max_n_blocks, dtype=bool)
    indices = backend.array(mask)
    expected = full(pose.coords, sum_terms=False)[..., indices]
    close = dict(rtol=1.3e-6, atol=1e-5)
    backend.assert_close(
        inter(pose.coords, sum_terms=False)[..., indices], expected, **close
    )
    with backend.double_precision():
        selected = inter.score_interactions(
            pose.coords, backend.array(np.argwhere(mask)), sum_terms=False
        )
    backend.assert_close(selected, expected.sum(axis=-1), **close)

    pairs = backend.array([[0, -1], [0, -1], [3, 1]], np.int32)
    for w in (False, True):

        def select(c, w=w):
            return inter.score_interactions(c, pairs, sum_terms=False, apply_weights=w)

        def ref(c, w=w):
            return inter(c, sum_terms=False, apply_weights=w)[
                ..., pairs[:, 0], pairs[:, 1]
            ].sum(axis=-1)

        actual, grad = backend.scorer_value_and_grad(select, pose.coords)
        exp, exp_grad = backend.scorer_value_and_grad(ref, pose.coords)
        fwd = backend.inference(select, pose.coords, optimized=False)
        assert fwd.device == device
        _assert_strict_close(to_numpy(fwd), exp, **close)
        _assert_strict_close(actual, exp, **close)
        _assert_strict_close(grad, exp_grad, rtol=1e-4, atol=1e-4)
    if backend.framework == "torch":
        assert len(inter._active_term_modules) < len(full._active_term_modules)


def test_score_interactions_validates_block_pairs(
    api, backend, ubiquitin, device, default_database
):
    pose = ubiquitin(10)
    score = _beta(api, device, default_database)
    inter = _pairs(score, pose, interaction_only=True)
    with pytest.raises(ValueError, match="shape"):
        inter.score_interactions(pose.coords, backend.array([0, 0], np.int64))
    with pytest.raises(TypeError, match="integer"):
        inter.score_interactions(pose.coords, backend.array([[0, 0]], np.float32))


def test_block_pair_gradients_respect_sparse_upstream_weights(
    api, backend, device, default_database, ubiquitin
):
    pose = ubiquitin(10)
    scorer = _pairs(_beta(api, device, default_database), pose)
    half = np.arange(pose.max_n_blocks) < pose.max_n_blocks // 2
    cross = (half[:, None] != half[None, :])[None]

    def grad(w):
        return backend.scorer_value_and_grad(
            scorer, pose.coords, weights=backend.array(w, np.float32)
        )[1]

    _assert_strict_close(
        grad(cross), grad(np.ones_like(cross)) - grad(~cross), atol=2e-3, rtol=2e-3
    )


def virtual_pose(backend, ubq_pdb, count, include_virtual):
    records = [
        line
        for line in ubq_pdb.splitlines()
        if line.startswith("ATOM") and int(line[22:26]) <= count
    ]
    if include_virtual:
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
    score = _beta(api, device)

    def evaluate(include_virtual):
        batch = _stack(
            api,
            [virtual_pose(backend, ubq_pdb, n, include_virtual) for n in (4, 6, 5)],
            device,
        )
        scorer = _whole(score, batch)
        return scorer(batch.coords), scorer.unweighted_scores(batch.coords)

    for original, with_virtual in zip(evaluate(False), evaluate(True), strict=True):
        backend.assert_close(original, with_virtual, rtol=1.3e-6, atol=1e-5)


_RAMA_ANGLES = ((-60, -40), (-60, 140), (-140, 130), (60, 40))
ROSETTA_RAMA = {
    (res, next_res, phi, psi): val
    for (res, next_res), vals in (
        (("ALA", "PRO"), (3.0667, 1.9601, 3.7606, 4.5246)),
        (("ALA", "ALA"), (-0.4532, -0.7805, 0.7868, 1.0350)),
        (("GLY", "PRO"), (5.0688, 4.7291, 7.2943, 4.2070)),
        (("GLY", "ALA"), (1.3911, 1.3025, 4.0461, -0.2152)),
        (("TYR", "PRO"), (3.7810, 2.3449, 2.7143, 4.2182)),
        (("TYR", "ALA"), (0.2349, -0.2129, 0.2471, 0.9181)),
    )
    for (phi, psi), val in zip(_RAMA_ANGLES, vals, strict=True)
}


@pytest.mark.parametrize("sfxn_file", ["beta2016.sfxn", "beta_soft.sfxn"])
def test_weighted_rama_matches_rosetta(default_database, sfxn_file, backend, api):
    sfxn = backend.score_from_file(sfxn_file.removesuffix(".sfxn"), default_database)
    weight = float(sfxn.get_weight(api.ScoreType.rama))
    tables = {t.table_id: t.table for t in default_database.scoring.rama.rama_tables}
    for (res, next_res, phi, psi), expected in ROSETTA_RAMA.items():
        table = tables[res + ("_prepro" if next_res == "PRO" else "")]
        value = weight * float(table[(phi + 180) // 10, (psi + 180) // 10])
        assert value == pytest.approx(expected, abs=1e-3), (res, next_res, phi, psi)


def test_rerender_after_host_topology_edit(api, device, score_function, backend):
    left, right = (
        api.extended_pose_stack_from_sequences(s, device=device) for s in ("LAA", "IAA")
    )
    assert left.coords.shape == right.coords.shape
    _set_weights(api, score_function, ("fa_elec", 1.0), ("cart_lengths", 1.0))
    for render in (_whole, _pairs):
        types = to_numpy(left.block_type_ind).copy()
        pose = left.replace(block_type_ind=types)
        original = render(score_function, pose)
        types[...] = to_numpy(right.block_type_ind)
        updated = render(score_function, pose)
        for actual, expected in (
            (original, render(score_function, left)),
            (updated, render(score_function, right)),
        ):
            for val, ref in zip(
                backend.scorer_value_and_grad(actual, left.coords),
                backend.scorer_value_and_grad(expected, left.coords),
                strict=True,
            ):
                assert_allclose(val, ref, rtol=3e-5, atol=3e-4)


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
    base, key = (
        getattr(backend.term_classes(), TERM_CLASSES[name]),
        api.ScoreType[channel],
    )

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
            return (
                Custom(self.param_db)
                if st == key
                else super()._create_term_for_score_type(st)
            )

    custom = CustomScore(score_function.param_db)
    for score in (score_function, custom):
        _set_weights(api, score, (channel, 0.75), (partner, 0.5))
    x = short_pose.coords
    for mask in (None, np.array([[True, False, False, False]])):
        original, changed = (
            _whole(s, short_pose, movable_blocks=mask) for s in (score_function, custom)
        )
        expected = backend.scorer_value_and_grad(
            lambda c, o=original: o(c) + 0.75 * (7 + c[:, 0, 0]), x
        )
        cloned = _whole(custom.clone(), short_pose, movable_blocks=mask)
        for scorer in (changed, original.with_weights(custom), cloned):
            energy, grad = backend.scorer_value_and_grad(scorer, x)
            assert_allclose(energy, expected[0], rtol=3e-5, atol=3e-4)
            assert_allclose(grad, expected[1], rtol=3e-5, atol=3e-4)
    with pytest.raises(ValueError, match="Custom"):
        _pairs(custom, short_pose)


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
            assert (
                term.type_params.lj_radius.device
                == term.global_params.max_dis.device
                == device
            )
        else:
            assert term.device == device
        if name == "disulfide":
            assert term.global_params.a_mu.device == device
        elif name == "elec":
            assert term.global_params.elec_max_dis.device == device
        elif name == "hbond":
            db = term.hb_param_db
            assert (
                db.global_param_table.device
                == db.pair_param_table.device
                == db.pair_poly_table.device
                == device
            )
        prepare_torch_term(term, short_pose)
        values = _whole(term, short_pose)(short_pose.coords)
    else:
        term = cls(param_db=default_database)
        values = term(short_pose, term.setup_for_pose_stack(short_pose)).values()
    assert len(values) == len(term.score_types()) > 0
    assert all(v.device == device for v in values)


def test_weight_tensor_refresh_preserves_score_type_order(api, backend, score_function):
    st = api.ScoreType
    _set_weights(
        api, score_function, ("fa_ljatr", 1.0), ("fa_ljrep", 2.0), ("fa_lk", 3.0)
    )

    def check(rep):
        backend.assert_close(
            score_function.weights_tensor(),
            backend.array([1.0, rep, 3.0], np.float32),
            rtol=1.3e-6,
            atol=1e-5,
        )

    check(2.0)
    channels = score_function.all_score_types()
    indices = (
        score_function._weight_indices_tensor if backend.framework == "torch" else None
    )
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
    scorer = _whole(score, pose)
    if backend.framework == "torch":
        mod = scorer.gpu if backend.requested_device == "mps" else scorer
        assert mod._execution_modules[0].classname == "LJLK+Elec"
    return scorer


def test_fused_scoring_releases_database(
    api, backend, device, short_pose, default_database
):
    score = api.ScoreFunction(copy.copy(default_database), device=device)
    owner = weakref.ref(score.param_db)
    _set_weights(api, score, ("fa_ljrep", 1.0), ("fa_elec", 1.0))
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
    pose = _stack(api, proteins, device) if batched else proteins[-1]
    _set_weights(
        api,
        score_function,
        ("fa_ljatr", 1.0),
        ("fa_ljrep", 0.55),
        ("fa_lk", 1.0),
        ("fa_elec", 1.0),
    )
    scorer = _fused_scorer(backend, score_function, pose)
    is_torch = backend.framework == "torch"
    if is_torch and backend.requested_device == "cuda":
        scorer._force_weighted_fusion_for_cuda_graph = weighted
    with (
        backend.double_precision(),
        backend.module.no_grad() if is_torch else nullcontext(),
    ):
        be = get_runtime()
        reference = scorer(be.cast(pose.coords, backend.xp.float64), sum_terms=weighted)
        repeated = be.stack(
            [scorer(pose.coords, sum_terms=weighted) for _ in range(32)]
        )
        assert (
            repeated.dtype == backend.xp.float32
            and reference.dtype == backend.xp.float64
        )
        backend.assert_close(
            be.cast(repeated, reference.dtype),
            be.broadcast_to(reference, repeated.shape),
            rtol=1e-4,
            atol=1e-3,
        )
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
    _set_weights(
        api,
        score_function,
        ("fa_ljatr", 0.7),
        ("fa_ljrep", -0.3),
        ("fa_lk", 1.1),
        ("fa_elec", 0.4),
    )
    scorer = _fused_scorer(backend, score_function, pose)

    def total(coords):
        return scorer(coords).sum()

    opts = dict(eps=1e-6, atol=2e-5, rtol=2e-3)
    if backend.framework == "torch":
        backend.module.autograd.gradcheck(
            total, (pose.coords.double().requires_grad_(True),), fast_mode=True, **opts
        )
    else:
        backend.gradcheck(total, pose.coords, **opts)


def test_fused_ljlk_elec_backward_respects_lane_and_pose_weights(
    api, backend, device, default_database, short_pose, monkeypatch
):
    pose = _stack(api, [short_pose, short_pose], device)
    is_torch = backend.framework == "torch"
    if is_torch and device.type == "cpu":
        monkeypatch.setattr(backend.module, "get_num_threads", lambda: 1)
    score = _beta(api, device, default_database)
    scorer = _fused_scorer(backend, score, pose)
    if is_torch:

        def raw(mod, c):
            return backend.module.cat([t(c) for t in mod.term_modules])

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
            return backend.xp.stack([values[ch] for ch in score.all_score_types()])

    def fused(c):
        return scorer(c, sum_terms=False, apply_weights=False)

    shape = (len(score.all_score_types()), pose.n_poses)
    weights = backend.xp.linspace(
        -1.25, 1.75, int(np.prod(shape)), device=device, dtype=pose.coords.dtype
    ).reshape(shape)
    exp, exp_grad = backend.scorer_value_and_grad(
        separate, pose.coords, weights=weights
    )
    actual, grad = backend.scorer_value_and_grad(fused, pose.coords, weights=weights)
    _assert_strict_close(actual, exp, atol=2e-4, rtol=3e-5)
    _assert_strict_close(grad, exp_grad, atol=5e-5, rtol=5e-5)
