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

_CLOSE = dict(rtol=1.3e-6, atol=1e-5)


def _set_weights(api, sf, **weights):
    for name, w in weights.items():
        sf.set_weight(api.ScoreType[name], w)


@pytest.fixture
def score_function(api, default_database, device):
    return api.ScoreFunction(default_database, device=device)


@pytest.fixture
def short_pose(ubiquitin):
    return ubiquitin(4)


@pytest.fixture
def ljlk(api, score_function):
    _set_weights(api, score_function, fa_ljatr=1.0, fa_ljrep=0.55, fa_lk=0.8)
    return score_function


def _whole(sf, pose, **kw):
    return sf.render_whole_pose_scoring_module(pose, **kw)


def _pairs(sf, pose, **kw):
    return sf.render_block_pair_scoring_module(pose, **kw)


def _beta(api, dev, db=None):
    return api.beta2016_score_function(
        device=dev, **({} if db is None else {"param_db": db})
    )


def _stack(api, poses, dev):
    return api.PoseStackBuilder.from_poses(poses, device=dev)


def _strict(a, b, *, rtol=1.3e-6, atol=1e-5):
    assert_allclose(a, b, rtol=rtol, atol=atol, strict=True, equal_nan=False)


def _val_grad_close(be, act, exp, coords, *, rtol=3e-5, atol=3e-4):
    got = be.scorer_value_and_grad(act, coords)
    want = exp if isinstance(exp, tuple) else be.scorer_value_and_grad(exp, coords)
    for g, r in zip(got, want, strict=True):
        assert_allclose(g, r, rtol=rtol, atol=atol)


def _pose(api, dev, pdb):
    return api.pose_stack_from_file(
        pdb,
        device=dev,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


def test_pose_score_smoke(api, device, short_pose, ljlk):
    batch = _stack(api, [short_pose] * 100, device)
    scores = _whole(ljlk, batch)(batch.coords)
    assert scores.shape == (100,) and np.isfinite(to_numpy(scores)).all()


def test_dense_bondsep_matches_sparse(api, backend, short_pose, ljlk):
    _set_weights(api, ljlk, fa_elec=1.0, hbond=1.0, lk_ball=1.0)
    dense = short_pose.inter_block_bondsep.to_dense()
    pose = short_pose.replace(inter_block_bondsep=dense)
    for r in (_whole, _pairs):
        sparse_vg = backend.scorer_value_and_grad(
            r(ljlk, short_pose), short_pose.coords
        )
        dense_mod = r(ljlk, pose)
        _val_grad_close(
            backend,
            dense_mod,
            sparse_vg,
            pose.coords,
            atol=1e-4,
        )
    assert pose.inter_block_bondsep is dense


def test_whole_pose_gradients_respect_per_pose_upstream_weights(
    api, backend, device, short_pose, ljlk
):
    stack = _stack(api, [short_pose] * 3, device)
    _, sg = backend.score_and_grad(short_pose, ljlk)
    up = np.array([0.25, -1.5, 2.0], dtype=np.float32)
    tol = dict(atol=1e-5, rtol=1e-5)
    sc = _whole(ljlk, stack)
    scores, grad = backend.scorer_value_and_grad(
        sc, stack.coords, weights=backend.array(up)
    )
    _strict(grad, sg * up[:, None, None], **tol)

    # A wider atom stride changes flattened offsets after the first pose.
    orig = stack.coords
    stack.coords = backend.array(np.pad(to_numpy(orig), ((0, 0), (0, 1), (0, 0))))
    ps, pg = backend.scorer_value_and_grad(
        _whole(ljlk, stack), stack.coords, weights=backend.array(up)
    )
    _strict(ps, scores, **tol)
    _strict(pg[:, :-1], grad, **tol)
    assert_array_equal(pg[:, -1], 0)
    _strict(to_numpy(sc(orig)), scores, **tol)


def test_zero_weight_does_not_construct_energy_term(api, score_function):
    sf, st = score_function, api.ScoreType
    with pytest.raises(NotImplementedError, match="sentinel"):
        sf.get_weight(st.n_score_types)
    with pytest.raises(NotImplementedError, match="sentinel"):
        sf.set_weight(st.n_score_types, 0.0)
    for bad in (np.nan, np.inf, 1e100):
        with pytest.raises(ValueError, match="finite"):
            sf.set_weight(st.constraint, bad)
        assert sf.all_terms() == [] and sf.get_weight(st.constraint) == 0
    for z in (0.0, 1e-50):  # Both are zero in the default FP32 storage.
        sf.set_weight(st.constraint, z)
        assert sf.all_terms() == [] and sf.get_weight(st.constraint) == 0
    sf.set_weight(st.constraint, 1.0)
    assert len(sf.all_terms()) == 1
    sf.set_weight(st.constraint, 0.0)
    assert sf.all_terms() == []


def test_clone_has_independent_weights_and_term_membership(api, score_function):
    sf, ch = score_function, api.ScoreType.constraint
    sf.set_weight(ch, 1.0)
    cl = sf.clone()
    cl.set_weight(ch, 0.0)
    assert cl.all_terms() == [] and len(sf.all_terms()) == 1 and sf.get_weight(ch) == 1


def test_zero_weight_removes_term_only_after_last_subterm(api, score_function):
    sf, st = score_function, api.ScoreType
    sf.set_weight(st.fa_ljatr, 1.0)
    sf.set_weight(st.fa_ljrep, np.float32(1.0))
    with pytest.raises(ValueError, match="finite"):
        sf.set_weight(st.fa_ljrep, -np.inf)
    assert sf.get_weight(st.fa_ljrep) == 1
    sf.set_weight(st.fa_ljrep, 0.0)
    assert len(sf.all_terms()) == 1
    sf.set_weight(st.fa_ljatr, 0.0)
    assert sf.all_terms() == []


def test_zero_weight_score_function_returns_zero(
    api, backend, short_pose, score_function
):
    sf, p = score_function, short_pose
    sf.set_weight(api.ScoreType.fa_lk, 0.8)
    sf.set_weight(api.ScoreType.fa_lk, 0.0)
    b = p.max_n_blocks
    for r, sh in ((_whole, (1,)), (_pairs, (1, b, b))):
        sc = r(sf, p)
        tot, grad = backend.scorer_value_and_grad(sc, p.coords)
        assert tot.shape == sh and sc(p.coords, sum_terms=False).shape == (0, *sh)
        assert_array_equal(tot, 0)
        assert_array_equal(grad, 0)


@pytest.mark.parametrize(
    "channel", ["ref", "fa_ljrep"], ids=lambda name: f"ScoreType.{name}"
)
def test_replacing_options_restores_default_scores(
    api, short_pose, score_function, default_database, channel
):
    sf, p = score_function, short_pose
    sf.set_weight(api.ScoreType[channel], 1.0)

    def score():
        return to_numpy(_whole(sf, p)(p.coords)).copy()

    orig = score()
    ref_w = default_database.scoring.ref.weights
    ov = {k: w + 123.0 for k, w in ref_w.items()}
    sf.set_options({"ref_weights": ov, "soft_rep": True})
    upd = score()
    assert not np.allclose(upd, orig, rtol=1e-5, atol=1e-8)
    if channel == "ref":
        prev, chg = _whole(sf, p), ov.copy()
        ov.update(ref_w)
        assert_array_equal(score(), orig)
        assert_allclose(
            to_numpy(_pairs(sf, p)(p.coords)).sum(axis=(1, 2)), orig, atol=1e-5
        )
        assert_array_equal(to_numpy(prev(p.coords)), upd)
        ov.update(chg)
        assert_array_equal(score(), upd)
    sf.set_options({})
    _strict(score(), orig)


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
    sf = backend.score_from_file(weights, default_database)
    sc, lane = _whole(sf, pose), sf.all_score_types().index(
        api.ScoreType.cart_hxltorsions
    )

    def ev(w):
        return backend.scorer_value_and_grad(
            lambda c: sc(c, sum_terms=False, apply_weights=w)[lane], pose.coords
        )

    raw, grad = ev(False)
    w_val, w_grad = ev(True)
    assert np.isfinite(raw).all() and (raw > 0).all()
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0
    _strict(w_val, raw)
    _strict(w_grad, grad)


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
        sf = _beta(api, device)
        vals = _whole(sf, pose).unweighted_scores(pose.coords)
    else:
        sf = backend.score_from_file(mode, default_database)
        vals = _whole(sf, pose)(pose.coords, sum_terms=False, apply_weights=False)
    chs, arr = [st.name for st in sf.all_score_types()], to_numpy(vals)
    assert set(chs) == expected.keys() and arr.shape == (len(expected), 1)
    for k, row in zip(chs, arr, strict=True):
        assert_allclose(
            row,
            [expected[k]],
            rtol=tolerance,
            atol=tolerance,
            equal_nan=False,
            err_msg=k,
        )


def test_beta2016_terms_by_body_count(api, backend, device, default_database):
    cls = backend.term_classes()
    sf = _beta(api, device, default_database)
    order = (
        "LJLK Elec HBond CartBonded Disulfide BackboneTorsion Dunbrack "
        "LKBall Ref GenBonded NaTorsion MetalCoordination"
    ).split()
    exp = [getattr(cls, f"{n}EnergyTerm") for n in order]
    one = {cls.DunbrackEnergyTerm, cls.RefEnergyTerm}
    assert [type(t) for t in sf.all_terms()] == exp
    assert [type(t) for t in sf.one_body_terms()] == [c for c in exp if c in one]
    assert [type(t) for t in sf.two_body_terms()] == [c for c in exp if c not in one]
    assert sf.multi_body_terms() == []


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
    sc = backend.term_renderer(term_class, default_database, pose)()
    with backend.double_precision():
        x = backend.array(to_numpy(pose.coords), dtype)
        exp, exp_g = backend.scorer_value_and_grad(sc, x)
        act = backend.inference(sc, x, inference)
        assert act.device == device
        aft, aft_g = backend.scorer_value_and_grad(sc, x)
    exact = backend.requested_device != "cuda" and term_class != "dunbrack"
    rt, at = (
        (0, 0) if exact else ((1e-7, 1e-7) if dtype == np.float64 else (1.3e-6, 1e-5))
    )
    ert, eat = (
        ((1e-13, 1e-12) if dtype == np.float64 else (1e-6, 1e-5))
        if (exact and term_class == "hbond")
        else (rt, at)
    )
    _strict(to_numpy(act), exp, rtol=ert, atol=eat)
    _strict(aft, exp, rtol=rt, atol=at)
    _strict(aft_g, exp_g, rtol=rt, atol=at)


def test_block_pair_scoring_matches_whole_pose(
    api, backend, device, default_database, ubiquitin
):
    sf = _beta(api, device, default_database)
    sf.set_weight(api.ScoreType.fa_ljrep, 3)
    pose = _stack(api, [ubiquitin(n) for n in (10, 20, 30)], device)
    whole, pairs = _whole(sf, pose), _pairs(sf, pose)
    for summed in (False, True):
        tot, mat = whole(pose.coords, sum_terms=summed), pairs(
            pose.coords, sum_terms=summed
        )
        if backend.framework == "torch":
            assert not mat.requires_grad
        backend.assert_close(tot, mat.sum(axis=(-2, -1)), atol=1e-3, rtol=1e-3)
    if backend.framework == "torch" and device.type == "cpu":
        with backend.module.no_grad():
            par = pairs(pose.coords)
            pairs._cpu_term_workers = 0
            assert backend.module.equal(par, pairs(pose.coords))


def test_interaction_only_block_pair_scoring_skips_diagonal_terms(
    api, backend, ubiquitin, device, default_database
):
    pose, sf = ubiquitin(10), _beta(api, device, default_database)
    full, inter = _pairs(sf, pose), _pairs(sf, pose, interaction_only=True)
    mask = ~np.eye(pose.max_n_blocks, dtype=bool)
    idx = backend.array(mask)
    exp = full(pose.coords, sum_terms=False)[..., idx]
    backend.assert_close(inter(pose.coords, sum_terms=False)[..., idx], exp, **_CLOSE)
    with backend.double_precision():
        sel = inter.score_interactions(
            pose.coords, backend.array(np.argwhere(mask)), sum_terms=False
        )
    backend.assert_close(sel, exp.sum(axis=-1), **_CLOSE)

    pairs = backend.array([[0, -1], [0, -1], [3, 1]], np.int32)
    for w in (False, True):

        def select(c, w=w):
            return inter.score_interactions(c, pairs, sum_terms=False, apply_weights=w)

        def ref(c, w=w):
            return inter(c, sum_terms=False, apply_weights=w)[
                ..., pairs[:, 0], pairs[:, 1]
            ].sum(axis=-1)

        act, grad = backend.scorer_value_and_grad(select, pose.coords)
        ev, eg = backend.scorer_value_and_grad(ref, pose.coords)
        fwd = backend.inference(select, pose.coords, optimized=False)
        assert fwd.device == device
        _strict(to_numpy(fwd), ev)
        _strict(act, ev)
        _strict(grad, eg, rtol=1e-4, atol=1e-4)
    if backend.framework == "torch":
        assert len(inter._active_term_modules) < len(full._active_term_modules)


def test_score_interactions_validates_block_pairs(
    api, backend, ubiquitin, device, default_database
):
    pose = ubiquitin(10)
    inter = _pairs(_beta(api, device, default_database), pose, interaction_only=True)
    with pytest.raises(ValueError, match="shape"):
        inter.score_interactions(pose.coords, backend.array([0, 0], np.int64))
    with pytest.raises(TypeError, match="integer"):
        inter.score_interactions(pose.coords, backend.array([[0, 0]], np.float32))


def test_block_pair_gradients_respect_sparse_upstream_weights(
    api, backend, device, default_database, ubiquitin
):
    pose = ubiquitin(10)
    sc = _pairs(_beta(api, device, default_database), pose)
    half = np.arange(pose.max_n_blocks) < pose.max_n_blocks // 2
    cross = (half[:, None] != half[None, :])[None]

    def grad(w):
        return backend.scorer_value_and_grad(
            sc, pose.coords, weights=backend.array(w, np.float32)
        )[1]

    _strict(grad(cross), grad(np.ones_like(cross)) - grad(~cross), atol=2e-3, rtol=2e-3)


def virtual_pose(backend, ubq_pdb, count, include_virtual):
    recs = [
        s
        for s in ubq_pdb.splitlines()
        if s.startswith("ATOM") and int(s[22:26]) <= count
    ]
    if include_virtual:
        for i, (x, y) in enumerate(
            ((26.849, 29.656), (27.849, 29.656), (26.849, 30.656)), 1
        ):
            recs.append(
                f"ATOM  {len(recs) + 1:5d}  A{i}  VRT V{count + 1:4d}"
                f"    {x:8.3f}{y:8.3f}   6.217  1.00 30.00           C  "
            )
    pose = backend.canonical_pdb_pose("\n".join([*recs, "END", ""]))
    assert pose.max_n_blocks == count + int(include_virtual)
    if include_virtual:
        assert pose.block_type(0, count).name == "VRT"
    return pose


def test_virtual_residue_scoring(api, backend, device, ubq_pdb):
    sf = _beta(api, device)

    def ev(inc):
        b = _stack(
            api, [virtual_pose(backend, ubq_pdb, n, inc) for n in (4, 6, 5)], device
        )
        sc = _whole(sf, b)
        return sc(b.coords), sc.unweighted_scores(b.coords)

    for a, b in zip(ev(False), ev(True), strict=True):
        backend.assert_close(a, b, **_CLOSE)


_RAMA_ANGLES = ((-60, -40), (-60, 140), (-140, 130), (60, 40))
ROSETTA_RAMA = {
    (res, nxt, phi, psi): val
    for (res, nxt), vals in (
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
    sf = backend.score_from_file(sfxn_file.removesuffix(".sfxn"), default_database)
    w = float(sf.get_weight(api.ScoreType.rama))
    tbls = {t.table_id: t.table for t in default_database.scoring.rama.rama_tables}
    for (res, nxt, phi, psi), exp in ROSETTA_RAMA.items():
        tbl = tbls[res + ("_prepro" if nxt == "PRO" else "")]
        val = w * float(tbl[(phi + 180) // 10, (psi + 180) // 10])
        assert val == pytest.approx(exp, abs=1e-3), (res, nxt, phi, psi)


def test_rerender_after_host_topology_edit(api, device, score_function, backend):
    left, right = (
        api.extended_pose_stack_from_sequences(s, device=device) for s in ("LAA", "IAA")
    )
    assert left.coords.shape == right.coords.shape
    _set_weights(api, score_function, fa_elec=1.0, cart_lengths=1.0)
    for r in (_whole, _pairs):
        tys = to_numpy(left.block_type_ind).copy()
        pose = left.replace(block_type_ind=tys)
        orig = r(score_function, pose)
        tys[...] = to_numpy(right.block_type_ind)
        upd = r(score_function, pose)
        for act, exp in (
            (orig, r(score_function, left)),
            (upd, r(score_function, right)),
        ):
            _val_grad_close(backend, act, exp, left.coords)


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
        def evaluate(cls, state, coords, **kw):
            s = super().evaluate(state, coords, **kw)
            s[key] = s[key] + 7
            return s

        def __call__(self, pose, state, coords, **kw):
            s = super().__call__(pose, state, coords, **kw)
            s[key] = s[key] + coords[:, 0, 0]
            return s

    class CustomScore(api.ScoreFunction):
        def _create_term_for_score_type(self, st):
            return (
                Custom(self.param_db)
                if st == key
                else super()._create_term_for_score_type(st)
            )

    custom = CustomScore(score_function.param_db)
    for sf in (score_function, custom):
        _set_weights(api, sf, **{channel: 0.75, partner: 0.5})
    x = short_pose.coords
    for mask in (None, np.array([[True, False, False, False]])):
        orig, chg = (
            _whole(s, short_pose, movable_blocks=mask) for s in (score_function, custom)
        )
        exp = backend.scorer_value_and_grad(
            lambda c, o=orig: o(c) + 0.75 * (7 + c[:, 0, 0]), x
        )
        for sc in (
            chg,
            orig.with_weights(custom),
            _whole(custom.clone(), short_pose, movable_blocks=mask),
        ):
            _val_grad_close(backend, sc, exp, x)
    with pytest.raises(ValueError, match="Custom"):
        _pairs(custom, short_pose)


_DEVICE_TERMS = (
    "backbone_torsion cartbonded disulfide dunbrack elec genbonded hbond ljlk lk_ball na_torsion ref"
).split()


@pytest.mark.parametrize("name", _DEVICE_TERMS)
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
        extra = {
            "disulfide": lambda t: (t.global_params.a_mu,),
            "elec": lambda t: (t.global_params.elec_max_dis,),
            "hbond": lambda t: (
                t.hb_param_db.global_param_table,
                t.hb_param_db.pair_param_table,
                t.hb_param_db.pair_poly_table,
            ),
        }
        assert all(x.device == device for x in extra.get(name, lambda _: ())(term))
        prepare_torch_term(term, short_pose)
        vals = _whole(term, short_pose)(short_pose.coords)
    else:
        term = cls(param_db=default_database)
        vals = term(short_pose, term.setup_for_pose_stack(short_pose)).values()
    assert len(vals) == len(term.score_types()) > 0 and all(
        v.device == device for v in vals
    )


def test_weight_tensor_refresh_preserves_score_type_order(api, backend, score_function):
    sf, st = score_function, api.ScoreType
    _set_weights(api, sf, fa_ljatr=1.0, fa_ljrep=2.0, fa_lk=3.0)

    def check(rep):
        backend.assert_close(
            sf.weights_tensor(), backend.array([1.0, rep, 3.0], np.float32), **_CLOSE
        )

    check(2.0)
    chs = sf.all_score_types()
    idx = sf._weight_indices_tensor if backend.framework == "torch" else None
    sf.set_weight(st.fa_ljrep, 4.0)
    check(4.0)
    assert sf.all_score_types() is chs
    if backend.framework == "torch":
        assert sf._weight_indices_tensor is idx
        w = backend.module.tensor(2.0, device=sf.device, requires_grad=True)
        sf.set_weight(st.fa_ljrep, w)
        sf.weights_tensor().sum().backward()
        assert w.grad.item() == 1


def _fused_scorer(be, sf, pose):
    assert len(sf._fused_nonbonded_terms()) == 2
    sc = _whole(sf, pose)
    if be.framework == "torch":
        assert (sc.gpu if be.requested_device == "mps" else sc)._execution_modules[
            0
        ].classname == "LJLK+Elec"
    return sc


def test_fused_scoring_releases_database(
    api, backend, device, short_pose, default_database
):
    sf = api.ScoreFunction(copy.copy(default_database), device=device)
    owner = weakref.ref(sf.param_db)
    _set_weights(api, sf, fa_ljrep=1.0, fa_elec=1.0)
    _fused_scorer(backend, sf, short_pose)
    del sf
    gc.collect()
    assert owner() is None


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_fused_pose_accumulation_stability(
    api, backend, device, systems_bysize, score_function, weighted, batched
):
    prots = distinct_proteins(api, systems_bysize, device)
    pose = _stack(api, prots, device) if batched else prots[-1]
    _set_weights(
        api, score_function, fa_ljatr=1.0, fa_ljrep=0.55, fa_lk=1.0, fa_elec=1.0
    )
    sc, is_torch = (
        _fused_scorer(backend, score_function, pose),
        backend.framework == "torch",
    )
    if is_torch and backend.requested_device == "cuda":
        sc._force_weighted_fusion_for_cuda_graph = weighted
    with (
        backend.double_precision(),
        backend.module.no_grad() if is_torch else nullcontext(),
    ):
        be = get_runtime()
        ref = sc(be.cast(pose.coords, backend.xp.float64), sum_terms=weighted)
        rep = be.stack([sc(pose.coords, sum_terms=weighted) for _ in range(32)])
        assert rep.dtype == backend.xp.float32 and ref.dtype == backend.xp.float64
        backend.assert_close(
            be.cast(rep, ref.dtype),
            be.broadcast_to(ref, rep.shape),
            rtol=1e-4,
            atol=1e-3,
        )
        backend.assert_close(
            rep,
            be.broadcast_to(rep[0], rep.shape),
            rtol=np.finfo(np.float32).eps,
            atol=0,
        )


def test_fused_ljlk_elec_weighted_gradient_finite_difference(
    backend, api, score_function, ubiquitin
):
    pose = ubiquitin(2)
    _set_weights(
        api, score_function, fa_ljatr=0.7, fa_ljrep=-0.3, fa_lk=1.1, fa_elec=0.4
    )
    sc = _fused_scorer(backend, score_function, pose)
    opts = dict(eps=1e-6, atol=2e-5, rtol=2e-3)
    if backend.framework == "torch":
        backend.module.autograd.gradcheck(
            lambda c: sc(c).sum(),
            (pose.coords.double().requires_grad_(True),),
            fast_mode=True,
            **opts,
        )
    else:
        backend.gradcheck(lambda c: sc(c).sum(), pose.coords, **opts)


def test_fused_ljlk_elec_backward_respects_lane_and_pose_weights(
    api, backend, device, default_database, short_pose, monkeypatch
):
    pose = _stack(api, [short_pose, short_pose], device)
    is_torch = backend.framework == "torch"
    if is_torch and device.type == "cpu":
        monkeypatch.setattr(backend.module, "get_num_threads", lambda: 1)
    sf = _beta(api, device, default_database)
    sc = _fused_scorer(backend, sf, pose)
    if is_torch:

        def raw(mod, c):
            return backend.module.cat([t(c) for t in mod.term_modules])

        def separate(c):
            return (
                sc.plan.unsplit_lanes(*sc._run(c, raw))
                if backend.requested_device == "mps"
                else raw(sc, c)
            )

    else:
        terms = sf._setup(pose)

        def separate(c):
            vals = {}
            for term, state in terms:
                vals.update(term.evaluate(state, c))
            return backend.xp.stack([vals[ch] for ch in sf.all_score_types()])

    sh = (len(sf.all_score_types()), pose.n_poses)
    w = backend.xp.linspace(
        -1.25, 1.75, int(np.prod(sh)), device=device, dtype=pose.coords.dtype
    ).reshape(sh)
    exp, exp_g = backend.scorer_value_and_grad(separate, pose.coords, weights=w)
    act, grad = backend.scorer_value_and_grad(
        lambda c: sc(c, sum_terms=False, apply_weights=False), pose.coords, weights=w
    )
    _strict(act, exp, atol=2e-4, rtol=3e-5)
    _strict(grad, exp_g, atol=5e-5, rtol=5e-5)
