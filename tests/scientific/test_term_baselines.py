"""Whole-pose and per-block regression scores against the original term baselines."""

from functools import partial

from biotite.structure.io.pdb import PDBFile

import numpy as np
import pytest

from tests.data import DATA, term_baseline
from tests.scientific.score import pdb_pose, single_term
from tests.scientific.score.constraints import constrained_pose, jagged_constraints
from tmol_core.runtime import to_numpy
from tmol_core.scoring.channels import TERM_CLASSES

_BASELINE_RANGES = {
    "disulfide": ((2, 4), (21, 23)),
    "hbond": ((6, 8), (10, 12)),
    "constraint": ((0, 6),),
}
_BLOCK_RANGES = {**_BASELINE_RANGES, "backbone_torsion": ((6, 12),)}
_GRAD_RANGES = {**_BLOCK_RANGES, "elec": ((0, 5),), "disulfide": (), "ref": ()}


@pytest.fixture(
    params=[
        "ljlk",
        "elec",
        "hbond",
        "cartbonded",
        "disulfide",
        "backbone_torsion",
        "dunbrack",
        "lk_ball",
        "ref",
        "constraint",
    ]
)
def term(request):
    return request.param


@pytest.fixture
def score(api, default_database, device, term):
    return single_term(api, default_database, device, term)


@pytest.fixture
def build_pose(backend, term):
    path = DATA / "pdb" / ("3plc.pdb" if term == "disulfide" else "1ubq.pdb")
    return partial(pdb_pose, backend, path)


def _prepare(backend, pose, term, score):
    return constrained_pose(backend, pose, score) if term == "constraint" else pose


def _whole(score, pose, backend):
    scorer = score.render_whole_pose_scoring_module(pose)
    return backend.numpy(scorer(pose.coords, sum_terms=False, apply_weights=False))


def _blocks(score, pose, backend):
    scorer = score.render_block_pair_scoring_module(pose)
    return backend.numpy(scorer(pose.coords, sum_terms=False, apply_weights=False))


def test_whole_pose_scoring_10(api, backend, term, build_pose, score):
    batch = api.PoseStackBuilder.from_poses([build_pose()] * 10, device=backend.device)
    np.testing.assert_allclose(
        term_baseline(TERM_CLASSES[term], "test_whole_pose_scoring_10"),
        _whole(score, _prepare(backend, batch, term, score), backend),
        atol=1e-5,
        rtol=1e-3,
    )


def test_whole_pose_scoring_jagged(api, backend, term, build_pose, score):
    batch = api.PoseStackBuilder.from_poses(
        [build_pose(), build_pose((0, 50)), build_pose((20, 50))], device=backend.device
    )
    np.testing.assert_allclose(
        term_baseline(TERM_CLASSES[term], "test_whole_pose_scoring_jagged"),
        _whole(score, _prepare(backend, batch, term, score), backend),
        atol=1e-5,
        rtol=1e-3,
    )


def test_block_scoring_matches_whole_pose_scoring(backend, term, build_pose, score):
    pose = _prepare(backend, build_pose(), term, score)
    np.testing.assert_allclose(
        _whole(score, pose, backend),
        _blocks(score, pose, backend).sum((2, 3)),
        atol=1e-5,
        rtol=1e-3,
    )


def test_block_scoring(backend, term, build_pose, score):
    pose = _prepare(
        backend, build_pose(*_BASELINE_RANGES.get(term, ((0, 4),))), term, score
    )
    np.testing.assert_allclose(
        term_baseline(TERM_CLASSES[term], "test_block_scoring"),
        _blocks(score, pose, backend),
        atol=1e-5,
        rtol=1e-3,
    )


def _gradcheck(backend, build_pose, term, score, default_database, *, block_pairs):
    ranges = _BLOCK_RANGES if block_pairs else _GRAD_RANGES
    pose = _prepare(backend, build_pose(*ranges.get(term, ((0, 4),))), term, score)
    scorer = backend.term_renderer(
        term, default_database, pose, block_pairs=block_pairs
    )()
    # Give each lane its own reproducible weight on both frontends.
    shape = scorer(pose.coords).shape
    if block_pairs:
        weights = 0.01 * np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    else:
        weights = np.random.default_rng(0).random(shape, dtype=np.float32)
    weights = backend.array(weights)

    def weighted(coords):
        return (scorer(coords) * weights).sum()

    if term == "constraint":
        backend.gradcheck(weighted, pose.coords, eps=1e-3, atol=5e-4, rtol=5e-4)
    else:
        tolerance = {"lk_ball": 1e-6}
        if block_pairs:
            tolerance.update(elec=1e-6, ljlk=1e-6, cartbonded=1e-5)
        backend.gradcheck(weighted, pose.coords, nondet_tol=tolerance.get(term, 0.0))


def test_whole_pose_scoring_gradcheck(
    backend, build_pose, term, score, default_database
):
    _gradcheck(backend, build_pose, term, score, default_database, block_pairs=False)


def test_block_scoring_reweighted_gradcheck(
    backend, build_pose, term, score, default_database
):
    _gradcheck(backend, build_pose, term, score, default_database, block_pairs=True)


def test_disulfide_scoring(api, default_database, backend, device):
    pose = pdb_pose(backend, DATA / "pdb/6DMZ_A.pdb")
    score = single_term(api, default_database, device, "cartbonded")
    np.testing.assert_allclose(
        term_baseline("CartBondedEnergyTerm", "test_disulfide_scoring"),
        _blocks(score, pose, backend),
        atol=5e-5,
        rtol=1e-3,
    )


def test_ensure_fail_add_cross_pose_constraint(
    api, default_database, backend, device, ubq_pdb
):
    pose = pdb_pose(backend, ubq_pdb)
    stack = api.PoseStackBuilder.from_poses([pose] * 10, device=device)
    cs = api.ConstraintSet.create_empty(n_poses=stack.n_poses, device=device)
    (term,) = single_term(api, default_database, device, "constraint").all_terms()
    atoms = [
        [p, p, stack.block_type(p, p).atom_to_idx[name]]
        for p, name in enumerate(("C", "N"))
    ]
    with pytest.raises(ValueError, match="atoms from multiple poses"):
        cs.add_constraints(
            term.harmonic,
            backend.array([atoms], np.int32),
            backend.array([[1.47, 0.1]], np.float32),
        )


def test_constraint_distance_range_score(api, default_database, backend, device):
    pose = pdb_pose(backend, DATA / "pdb/1ubq.pdb", (0, 10))
    score = single_term(api, default_database, device, "constraint")
    (term,) = score.all_terms()
    cs = api.ConstraintSet.create_empty(n_poses=1, device=device)
    coords = to_numpy(pose.coords).copy()
    coords[0, to_numpy(pose.block_coord_offset)[0]] = [[0, 0, r] for r in range(10)]
    cs = cs.add_constraints(
        term.bounded,
        backend.array([[[0, 0, 0], [0, r, 0]] for r in range(10)], np.int32),
        backend.array([[1, 3, 1, 1]] * 10, np.float32),
    )
    pose = pose.replace(coords=backend.array(coords), constraint_set=cs)
    np.testing.assert_allclose(
        term_baseline("ConstraintEnergyTerm", "test_constraint_distance_range_score"),
        _blocks(score, pose, backend),
        atol=1e-5,
        rtol=1e-3,
    )


def test_whole_pose_constraints_match_block_pair_sums(
    api, backend, default_database, device, ubq_pdb
):
    score = single_term(api, default_database, device, "constraint")
    stack = jagged_constraints(api, ubq_pdb, device, score)
    total, grad = backend.score_and_grad(stack, score)
    block = score.render_block_pair_scoring_module(stack)(stack.coords)
    np.testing.assert_allclose(
        total.reshape(-1),
        to_numpy(block).sum((-2, -1)).reshape(-1),
        rtol=1e-5,
        atol=1e-4,
    )
    assert float(total[2]) == 0.0
    assert np.isfinite(grad[~np.isnan(to_numpy(stack.coords))]).all()


def test_energy_term_base_write_baseline_smoke(
    api, backend, device, default_database, tmp_path, monkeypatch
):
    pose = pdb_pose(backend, DATA / "pdb/1ubq.pdb")
    batch = api.PoseStackBuilder.from_poses([pose] * 10, device=device)
    score = single_term(api, default_database, device, "ref")
    values = _whole(score, batch, backend)
    monkeypatch.setattr("tests.data.DATA", tmp_path)
    stored = term_baseline(
        "DummyEnergyTerm", "test_whole_pose_scoring_10", update=values
    )
    np.testing.assert_array_equal(stored, values)


def test_energy_term_fail(api, backend, device, default_database):
    """The dummy term's jagged baseline is deliberately incorrect."""
    build = partial(pdb_pose, backend, DATA / "pdb/1ubq.pdb")
    batch = api.PoseStackBuilder.from_poses(
        [build(), build((0, 50)), build((20, 50))], device=device
    )
    actual = _whole(single_term(api, default_database, device, "ref"), batch, backend)
    expected = term_baseline("DummyEnergyTerm", "test_whole_pose_scoring_jagged")
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(expected, actual, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize(
    "term_key, gold",
    [
        ("ljlk", [[-12.7234735], [1.9350461], [18.1323757]]),
        ("elec", [[-4.9202342]]),
    ],
    ids=["LJLKEnergyTerm-gold0", "ElecEnergyTerm-gold1"],
)
def test_water_box_nonbonded_score(backend, api, default_database, pbt, term_key, gold):
    # Structure readers normally discard waters. Use all 31 explicit HOH blocks.
    atoms = PDBFile.read(DATA / "pdb/water_box.pdb").get_structure(model=1)
    pose = api.PoseStackBuilder.from_block_type_names(pbt, [["HOH"] * 31], [[1] * 31])
    names = [a.name for a in pose.block_type(0, 0).atoms]
    np.testing.assert_array_equal(atoms.atom_name, names * 31)
    pose = pose.replace(coords=backend.array(atoms.coord[None]))
    scorer = backend.term_renderer(term_key, default_database, pose)()
    np.testing.assert_allclose(
        to_numpy(scorer(pose.coords)), gold, rtol=2e-5, atol=2e-5
    )


@pytest.mark.parametrize(
    "name,expected,atol,rtol",
    [
        ("backbone_torsion", [-4.582839, 4.100153], 1e-3, 0),
        ("elec", [-0.419618], 1e-5, 1e-5),
        ("hbond", [-55.6756], 1e-5, 1e-5),
        ("lk_ball", [422.0388, 172.1965, 1.581745, 11.031567], 1e-3, 1e-3),
    ],
    ids=["backbone_torsion", "elec", "hbond", "lk_ball"],
)
def test_whole_pose_scoring_module_smoke(
    api,
    backend,
    default_database,
    ubq_pdb,
    ubiquitin,
    device,
    name,
    expected,
    atol,
    rtol,
):
    pose = pdb_pose(backend, ubq_pdb, (0, 3)) if name == "elec" else ubiquitin()
    if name == "lk_ball" and backend.requested_device == "cuda":
        pose = api.PoseStackBuilder.from_poses([pose] * 30, device=device)
    module = backend.term_renderer(name, default_database, pose)()
    values, grad = backend.scorer_value_and_grad(module, pose.coords)
    assert np.isfinite(grad).all()
    gold = np.repeat(
        np.array(expected, dtype=np.float32)[:, None], pose.n_poses, axis=1
    )
    np.testing.assert_allclose(gold, values, atol=atol, rtol=rtol, strict=True)


def test_pose_without_disulfides_uses_zero_term(ubiquitin, backend, default_database):
    pose = ubiquitin(10)
    if backend.framework == "torch":
        from tests.scientific.execution import setup_torch_term
        from tmol.score.common._scoring_module import ZeroTermPoseScoringModule

        term = setup_torch_term("DisulfideEnergyTerm", default_database, pose)
        whole = term.render_whole_pose_scoring_module(pose)
        pairs = term.render_block_pair_scoring_module(pose)
        assert isinstance(whole, ZeroTermPoseScoringModule)
        assert isinstance(pairs, ZeroTermPoseScoringModule)
    else:
        assert backend.prepare_term("disulfide", default_database)(pose) == ()
        whole = backend.term_renderer("disulfide", default_database, pose)()
        pairs = backend.term_renderer(
            "disulfide", default_database, pose, block_pairs=True
        )()
    backend.assert_close(
        whole(pose.coords), backend.array(np.zeros((1, 1), np.float32))
    )
    backend.assert_close(
        pairs(pose.coords), backend.array(np.zeros((1, 1, 10, 10), np.float32))
    )
    # A coordinate-independent term still supports backward on its scalar output.
    if backend.framework == "torch":
        coords = pose.coords.detach().clone().requires_grad_(True)
        whole(coords).sum().backward()
    else:
        _, gradient = backend.scorer_value_and_grad(whole, pose.coords)
        assert not np.count_nonzero(gradient)
