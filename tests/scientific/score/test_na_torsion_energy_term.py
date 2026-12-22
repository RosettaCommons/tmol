"""Native nucleotide torsion energies and derivatives against the array reference."""

import attr
import numpy as np
import pytest

from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import to_numpy
from tmol_core.scoring.na_torsion import CHI, N_BASE_PER_POLYMER
from tmol_core.scoring.na_torsion_reference import (
    _wrap_degrees,
    na_torsion_scores,
    na_torsion_subterms,
    pucker_weights,
)
from . import pdb_pose, single_term, sugar_pucker_cycle


@pytest.fixture
def score(api, default_database, device):
    return single_term(api, default_database, device, "na_torsion")


def _scorer(score, pose, per_block):
    render = (
        score.render_block_pair_scoring_module
        if per_block
        else score.render_whole_pose_scoring_module
    )
    return render(pose).unweighted_scores


@pytest.mark.parametrize("amplitude", [0.15, 0.35])
@pytest.mark.parametrize("temperature", [0.05, 0.001])
def test_pucker_slots_in_scoring_and_sampling(backend, amplitude, temperature):
    from tmol_core.pack.na_sampling import na_sampling_pucker

    xyz, expected = sugar_pucker_cycle(amplitude)
    rings = np.arange(xyz.size // 3).reshape(-1, 5)
    # At low temperature some rotations have numerically zero weight.
    with np.errstate(over="raise", invalid="raise"):
        sampled = na_sampling_pucker(xyz.reshape(-1, 3), rings, rings >= 0, temperature)
    np.testing.assert_array_equal(sampled, expected)
    weights = to_numpy(pucker_weights(backend.array(xyz, np.float32), temperature))
    np.testing.assert_allclose(weights.sum(-1), 1, atol=2e-6)
    np.testing.assert_array_equal(weights.argmax(-1), expected)


@pytest.mark.parametrize(
    "fixture,names,n_scored",
    [
        ("dna_pdb", ("DA", "DC", "DG", "DT"), 24),  # 1BNA is 2 x 12 nt
        ("rna_pdb", ("RA", "RC", "RG", "RU"), 42),  # 3ZP8 chain A
    ],
)
def test_all_na_block_types_are_scoreable(
    fixture, names, n_scored, request, backend, score
):
    """Loss of P at the 5' terminus removes alpha and beta only."""
    pose = pdb_pose(backend, request.getfixturevalue(fixture))
    score.render_whole_pose_scoring_module(pose)
    bases, _ = backend.na_torsion_inputs(score, pose)
    scoreable = {
        bt.name
        for bt, base in zip(
            pose.packed_block_types.active_block_types, bases, strict=True
        )
        if base >= 0
    }
    for base in names:
        for suffix in ("", ":na5prime", ":na3prime", ":na5prime:na3prime"):
            assert base + suffix in scoreable
    types = to_numpy(pose.block_type_ind)[0]
    assert (bases[types[types >= 0]] >= 0).sum() == n_scored


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_scores_na_and_ignores_protein(fixture, request, ubq_pdb, backend, score):
    def values(pdb):
        pose = pdb_pose(backend, pdb)
        return to_numpy(
            score.render_whole_pose_scoring_module(pose).unweighted_scores(pose.coords)
        )

    na = values(request.getfixturevalue(fixture))
    assert na.shape == (2, 1)
    assert np.isfinite(na).all() and (na > 0).all()
    assert values(ubq_pdb).sum() == 0.0


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
@pytest.mark.parametrize("n_poses", [1, 3, 7])
def test_stacked_poses_scale_linearly(n_poses, fixture, request, backend, api, score):
    """The pose and block axes must stay separate when resolving atom indices."""
    pose = pdb_pose(backend, request.getfixturevalue(fixture))
    one = score.render_whole_pose_scoring_module(pose).unweighted_scores(pose.coords)
    batch = api.PoseStackBuilder.from_poses([pose] * n_poses, device=backend.device)
    scores = score.render_whole_pose_scoring_module(batch).unweighted_scores(
        batch.coords
    )
    assert scores.shape == (2, n_poses)
    np.testing.assert_allclose(
        to_numpy(scores),
        to_numpy(one).repeat(n_poses, axis=1),
        rtol=1e-5,
        equal_nan=False,
    )


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb", "protein_dna_pdb"])
@pytest.mark.parametrize("n_poses", [1, 3])
@pytest.mark.parametrize("per_block", [False, True])
def test_native_scores_and_gradients_match_reference(
    n_poses, fixture, per_block, request, backend, api, score
):
    """Use distinct upstream weights to check cross-block and cross-pose indexing."""
    one = pdb_pose(backend, request.getfixturevalue(fixture))
    pose = api.PoseStackBuilder.from_poses([one] * n_poses, device=backend.device)
    _assert_native_gradients(backend, score, pose, per_block)


@pytest.mark.parametrize("per_block", [False, True])
@pytest.mark.parametrize(
    "settings", [{"pucker_temperature": 0.001}, {"bin_blend_sdev": 1.0}]
)
def test_narrow_bins_match_reference(
    dna_pdb, api, backend, default_database, settings, per_block
):
    scoring = default_database.scoring
    na = scoring.na_torsion
    globals_ = {
        key: attr.evolve(params, **settings)
        for key, params in na.global_parameters.items()
    }
    na = attr.evolve(na, global_parameters=globals_)
    db = attr.evolve(default_database, scoring=attr.evolve(scoring, na_torsion=na))
    score = single_term(api, db, backend.device, "na_torsion")
    _assert_native_gradients(backend, score, pdb_pose(backend, dna_pdb), per_block)


def _assert_native_gradients(backend, score, pose, per_block):
    n_poses = pose.n_poses
    native = _scorer(score, pose, per_block)
    _, parameters = backend.na_torsion_inputs(score, pose)

    calculate = backend.compile_reference(na_torsion_scores)

    def reference(coords):
        values = calculate(coords.reshape(-1, 3), *parameters)
        return values if per_block else values.sum(-1)

    n = pose.max_n_blocks
    shape = (2, n_poses, n) if per_block else (2, n_poses)
    xp = backend.xp
    weights = xp.linspace(
        -1.2, 0.7, int(np.prod(shape)), device=backend.device, dtype=pose.coords.dtype
    ).reshape(shape)
    expected, ref_grad = backend.scorer_value_and_grad(
        reference, pose.coords, weights=weights
    )
    if per_block:
        weights = weights[..., None] * xp.eye(
            n, device=backend.device, dtype=weights.dtype
        )
    actual, grad = backend.scorer_value_and_grad(native, pose.coords, weights=weights)
    if per_block:
        diagonal = np.diagonal(actual, axis1=-2, axis2=-1)
        np.testing.assert_allclose(
            actual,
            diagonal[..., None] * np.eye(n),
            rtol=1.3e-6,
            atol=1e-5,
            equal_nan=False,
        )
        actual = diagonal
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-3, equal_nan=False)
    np.testing.assert_allclose(grad, ref_grad, rtol=5e-4, atol=5e-2, equal_nan=False)


def test_chi_gradient_across_zero(dna_pdb, backend, score):
    """Move the base through zero degrees without moving the sugar ring."""
    pose = pdb_pose(backend, dna_pdb)
    native = _scorer(score, pose, False)
    _, params = backend.na_torsion_inputs(score, pose)
    _, _, indices, valid, *_ = params
    assert valid[0, 0, CHI]
    atoms = to_numpy(indices)[0, 0, CHI]
    xyz = to_numpy(pose.coords).astype(np.float64)
    a, b, c, _ = xyz[0, atoms]
    xyz[0, atoms[3]] = c + (a - b)
    normal = np.cross(c - b, a - b)
    direction = np.zeros_like(xyz)
    direction[0, atoms[3]] = normal / np.linalg.norm(normal)

    with backend.double_precision():
        coords, delta = backend.array(xyz), backend.array(direction)
        calculate = backend.compile_reference(na_torsion_scores)

        def reference(x):
            return calculate(x.reshape(-1, 3), *params).sum(-1)

        np.testing.assert_allclose(
            to_numpy(native(coords)),
            to_numpy(reference(coords)),
            rtol=2e-5,
            atol=2e-3,
            equal_nan=False,
        )
        # Check each score channel separately so errors cannot cancel.
        for scorer in (native, reference):
            for channel in range(2):

                def energy(step):
                    return scorer(coords + step * delta)[channel, 0]

                backend.gradcheck(energy, 0.0, eps=1e-5, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("per_block", [False, True])
def test_native_degenerate_dihedral_has_finite_subgradient(
    dna_pdb, backend, score, per_block
):
    pose = pdb_pose(backend, dna_pdb)
    scorer = _scorer(score, pose, per_block)
    _, (_, _, indices, valid, *_) = backend.na_torsion_inputs(score, pose)
    atoms = to_numpy(indices)[to_numpy(valid)][0]
    coords = to_numpy(pose.coords).copy()
    coords.reshape(-1, 3)[atoms] = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]
    values, grad = backend.scorer_value_and_grad(scorer, backend.array(coords))
    assert np.isfinite(values).all() and np.isfinite(grad).all()


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_subterms_sum_to_the_totals(fixture, request, backend, score):
    pose = pdb_pose(backend, request.getfixturevalue(fixture))
    scorer = score.render_whole_pose_scoring_module(pose)
    _, params = backend.na_torsion_inputs(score, pose)
    base, mask, *tables, w_bb, w_chi, w_sugar, temperature, sdev = params
    bb, chi, sugar, well = backend.compile_reference(na_torsion_subterms)(
        pose.coords.reshape(-1, 3), base, mask, *tables, temperature, sdev
    )
    poly = to_numpy(base).clip(min=0) // N_BASE_PER_POLYMER
    harmonic = w_bb[poly] * bb + w_chi[poly] * chi + w_sugar[poly] * sugar
    total = to_numpy(scorer.unweighted_scores(pose.coords))
    for row, combined in enumerate((harmonic, well)):
        np.testing.assert_allclose(
            to_numpy(combined)[to_numpy(mask)].sum(),
            total[row, 0],
            rtol=1e-5,
            equal_nan=False,
        )
    for sub in (bb, chi, sugar, well):
        assert (to_numpy(sub) > 0).any()


def test_rotamer_energies_match_the_pose_energies(protein_dna_pdb, backend, api, score):
    """Include-current rotamers retain torsions reaching into neighboring blocks."""
    pose = pdb_pose(backend, protein_dna_pdb)
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(api.pack.IncludeCurrentSampler())
    pose, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), pose.packed_block_types.chem_db
    )
    scorer = score.render_rotamer_scoring_module(pose, rotamers)
    values, (p, i, j) = backend.sparse_scores(scorer, rotamers.coords)
    per_block = to_numpy(score.render_block_pair_scoring_module(pose)(pose.coords))
    poses = to_numpy(rotamers.pose_for_rot)
    blocks = to_numpy(rotamers.block_ind_for_rot)
    per_rot = np.zeros(len(poses), dtype=values.dtype)
    diagonal = (i == j) & (p == poses[i])
    np.add.at(per_rot, i[diagonal], values[diagonal])
    expected = per_block[poses, blocks, blocks]
    dna = expected > 0
    assert dna.any()
    np.testing.assert_allclose(
        per_rot[dna], expected[dna], rtol=1e-3, atol=1e-3, equal_nan=False
    )


@pytest.mark.parametrize("delta", [-180.0, -179.9, 0.0, 179.9, 180.0, 360.0])
def test_wrap_degrees_range(backend, delta):
    angle = _wrap_degrees(backend.array(delta, np.float32))
    assert -180.0 <= float(angle) < 180.0


def test_interaction_only_omits_diagonal_na_torsions(
    dna_pdb, backend, default_database, score
):
    pose = pdb_pose(backend, dna_pdb)
    if backend.framework == "torch":
        from tests.scientific.execution import setup_torch_term
        from tmol.score.common._scoring_module import ZeroTermPoseScoringModule

        term = setup_torch_term("NaTorsionEnergyTerm", default_database, pose)
        module = term.render_block_pair_scoring_module(pose, interaction_only=True)
        assert isinstance(module, ZeroTermPoseScoringModule)
        values = module(pose.coords)
    else:
        module = score.render_block_pair_scoring_module(pose, interaction_only=True)
        values = module.unweighted_scores(pose.coords)
    assert values.shape == (2, pose.n_poses, pose.max_n_blocks, pose.max_n_blocks)
    assert not np.count_nonzero(to_numpy(values))


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_gradcheck(fixture, request, backend, default_database):
    pose = pdb_pose(backend, request.getfixturevalue(fixture))
    module = backend.term_renderer("na_torsion", default_database, pose)()
    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)

        def score_head(head):
            return module(backend.xp.concatenate((head, coords[:, 40:]), axis=1)).sum()

        # High curvature requires a small step. Check all 120 components.
        backend.gradcheck(score_head, coords[:, :40], eps=1e-6, atol=1e-4, rtol=1e-3)
