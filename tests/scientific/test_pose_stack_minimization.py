"""Scoring and minimization of heterogeneous stacks versus individual poses."""

from unittest.mock import patch

import attr
import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.pose import distinct_proteins
from tests.scientific.score import pdb_pose, relax_protein, relax_score
import tmol_core.relax as shared_relax
from tmol_core.io import atom_array_from_file
from tmol_core.runtime import get_runtime, to_numpy


@pytest.fixture
def proteins(api, systems_bysize, device):
    return distinct_proteins(api, systems_bysize, device)


@pytest.fixture
def stack(api, device, proteins):
    return api.PoseStackBuilder.from_poses(proteins, device=device)


@pytest.fixture
def sfxn(api, device):
    return api.beta2016_score_function(device=device)


def _energies(pose, sfxn):
    return to_numpy(sfxn.render_whole_pose_scoring_module(pose)(pose.coords))


def _compare(backend, poses, stack, sfxn, *, kinematic=False):
    api = backend.api()

    def minimize(pose, **options):
        if kinematic:
            forest = api.FoldForest.reasonable_fold_forest(pose)
            moves = api.MoveMap.from_pose_stack(pose)
            moves.move_all_jumps = moves.move_all_named_torsions = True
            return api.run_kin_min(pose, sfxn, forest, moves, **options)
        return api.run_cart_min(pose, sfxn)

    def run(inputs, batch, **options):
        start = _energies(batch, sfxn)
        individual = np.concatenate(
            [_energies(minimize(p, **options), sfxn) for p in inputs]
        )
        batched = _energies(minimize(batch, **options), sfxn)
        for final in (individual, batched):
            assert np.isfinite(final).all() and np.all(final < start), (start, final)
        assert np.all(np.abs(batched - individual) < 5.0), (individual, batched)

    run(poses, stack)
    if kinematic and backend.name == "torch-cuda":
        # Also exercise double coordinates and internal degrees of freedom.

        def as_double(pose):
            return pose.replace(coords=pose.coords.double())

        run(
            [as_double(p) for p in poses],
            as_double(stack),
            kin_dtype=backend.xp.float64,
        )


def test_score_stack_of_distinct_poses_matches_individual(proteins, stack, sfxn):
    individual = np.concatenate([_energies(p, sfxn) for p in proteins])
    np.testing.assert_allclose(
        _energies(stack, sfxn), individual, rtol=1e-4, atol=5e-3, equal_nan=False
    )


def test_cart_min_stack_of_distinct_poses(backend, proteins, stack, sfxn):
    _compare(backend, proteins, stack, sfxn)


def test_kin_min_stack_of_distinct_poses(backend, proteins, stack, sfxn):
    _compare(backend, proteins, stack, sfxn, kinematic=True)


def test_cart_min_stack_of_identical_poses(api, backend, device, proteins, sfxn):
    poses = [proteins[0]] * 3
    _compare(
        backend, poses, api.PoseStackBuilder.from_poses(poses, device=device), sfxn
    )


def _sweep_regression_poses(api, device):
    """Use one database for 2LNY (HIS_POS), 1MBO (heme) and 1COI (capped peptide)."""
    database = None
    poses = []
    for name in (
        "his_pos_nmr_2lny.cif.zst",
        "oxygen_acceptor_1mbo.cif.zst",
        "capped_peptide_1coi.pdb.zst",
    ):
        pose, context = api.pose_stack_from_atom_array(
            atom_array_from_file(data_path("sweep_regressions", name)),
            device=device,
            prepare_ligands=True,
            ligand_seed=0,
            param_db=database,
            return_context=True,
            optimize_hydrogens=False,
        )
        database = context.parameter_database
        # metal donor forms extend the database per pose
        if pose.packed_block_types.chem_db is not database.chemical:
            database = attr.evolve(database, chemical=pose.packed_block_types.chem_db)
        poses.append(pose)
    return poses, api.beta2016_score_function(device=device, param_db=database)


def test_stack_of_sweep_regressions_matches_individual(api, backend, device):
    """Check lk_ball gradients at acceptors without a base and across metal links."""
    poses, sfxn = _sweep_regression_poses(api, device)
    stack = api.PoseStackBuilder.from_poses(poses, device=device)
    energies, grads = backend.score_and_grad(stack, sfxn)
    for i, pose in enumerate(poses):
        energy, grad = backend.score_and_grad(pose, sfxn)
        actual = grads[i, : pose.coords.shape[1]]
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(
            energies[i],
            energy[0],
            rtol=1e-4,
            atol=1e-3,
            equal_nan=False,
            err_msg=f"pose {i}",
        )
        np.testing.assert_allclose(
            actual, grad[0], rtol=1e-4, atol=1e-3, equal_nan=False, err_msg=f"pose {i}"
        )
    _compare(backend, poses, stack, sfxn)


@pytest.mark.parametrize("grow", [False, True])
def test_accept_best_with_different_atom_counts(
    api, backend, default_database, device, monkeypatch, grow
):
    """Packing can change atom counts without changing every pose's winner."""

    small = api.extended_pose_stack_from_sequences(["AGA", "AGA"], device=device)
    large = api.extended_pose_stack_from_sequences(["AKA", "AKA"], device=device)
    small_width = small.coords.shape[1]
    # Both alternatives must use one catalog, as they do after packing.
    combined = api.PoseStackBuilder.from_poses([small, large], device=device)
    small, large = (
        api.PoseStackBuilder.from_poses(
            [combined.split(i), combined.split(i + 1)], device=device
        )
        for i in (0, 2)
    )

    small = attr.evolve(
        small,
        coords=small.coords[:, :small_width],
        pdb_info=attr.evolve(
            small.pdb_info,
            atom_occupancy=small.pdb_info.atom_occupancy[:, :small_width],
            atom_b_factor=small.pdb_info.atom_b_factor[:, :small_width],
        ),
    )
    assert small.coords.shape[1] < large.coords.shape[1]
    assert small.packed_block_types is large.packed_block_types
    best, candidate = (small, large) if grow else (large, small)
    # distinct b-factors show which pose each row's pdb_info came from
    best, candidate = (
        attr.evolve(
            pose,
            pdb_info=attr.evolve(
                pose.pdb_info,
                atom_b_factor=np.full_like(pose.pdb_info.atom_b_factor, b_factor),
            ),
        )
        for pose, b_factor in ((best, 1.0), (candidate, 2.0))
    )
    original_best = to_numpy(best.coords).copy()
    original_candidate = to_numpy(candidate.coords).copy()
    sfxn = api.ScoreFunction(default_database, device=device)
    monkeypatch.setattr(
        sfxn,
        "render_whole_pose_scoring_module",
        lambda pose: lambda coords: backend.array([1.0, 3.0], np.float32),
    )
    result, scores = shared_relax.accept_best(
        sfxn, best, backend.array([2.0, 2.0], np.float32), candidate
    )
    np.testing.assert_array_equal(
        to_numpy(scores), np.array([1, 2], np.float32), strict=True
    )
    for row, expected in ((0, candidate), (1, best)):
        for name in (
            "block_type_ind",
            "block_type_ind64",
            "block_coord_offset",
            "block_coord_offset64",
        ):
            np.testing.assert_array_equal(
                to_numpy(getattr(result, name)[row]),
                to_numpy(getattr(expected, name)[row]),
                strict=True,
            )
        width = expected.coords.shape[1]
        np.testing.assert_array_equal(
            to_numpy(result.coords[row, :width]),
            to_numpy(expected.coords[row]),
            strict=True,
        )
        assert not to_numpy(result.coords[row, width:]).any()
        for name in ("atom_occupancy", "atom_b_factor"):
            merged = getattr(result.pdb_info, name)
            expected_info = getattr(expected.pdb_info, name)[row]
            assert merged.shape[1] == result.coords.shape[1]
            np.testing.assert_equal(merged[row, : len(expected_info)], expected_info)
            assert not merged[row, len(expected_info) :].any()
    np.testing.assert_array_equal(to_numpy(best.coords), original_best, strict=True)
    np.testing.assert_array_equal(
        to_numpy(candidate.coords), original_candidate, strict=True
    )


@pytest.fixture
def ubiquitin(backend, ubq_pdb):
    return pdb_pose(backend, ubq_pdb)


@pytest.fixture
def relax_sfxn(api, default_database, device):
    return relax_score(api, default_database, device)


def test_fast_relax_keeps_stage_weights_private(api, ubiquitin, relax_sfxn):
    channel = api.ScoreType.fa_ljrep
    original = float(relax_sfxn.get_weight(channel))
    observed = []

    def minimize(pose, stage, **kwargs):
        observed.append(float(stage.get_weight(channel)))
        assert float(relax_sfxn.get_weight(channel)) == original
        return pose

    relax_protein(
        api, ubiquitin, relax_sfxn, minimizer=minimize, schedule=[0.2, 1.0], seed=0
    )
    assert observed == pytest.approx([0.2 * original, original])


def test_fast_relax_defaults_to_cartesian(api, ubiquitin, relax_sfxn):
    class Selected(Exception):
        pass

    with patch.object(
        api.CartesianRelaxMinimizer, "__init__", side_effect=Selected
    ) as make:
        with pytest.raises(Selected):
            api.fast_relax(ubiquitin, relax_sfxn)
    make.assert_called_once_with()


def test_relax_minimizers_reject_the_other_move_map(api, ubiquitin):
    with pytest.raises(TypeError, match="needs a CartesianMoveMap"):
        api.CartesianRelaxMinimizer(api.MoveMap.from_pose_stack(ubiquitin))
    with pytest.raises(TypeError, match="needs a MoveMap"):
        api.KinematicRelaxMinimizer(move_map=api.CartesianMoveMap())


def test_kinematic_relax_default_move_map(api, ubiquitin):
    settings = {"rtol": 0.02, "patience": 3}
    minimizer = api.KinematicRelaxMinimizer(max_iter=7, optimizer_kwargs=settings)
    with patch.object(get_runtime(), "run_relax_min") as run:
        minimizer(ubiquitin, None, rtol=0.005)
    run.assert_called_once()
    move_map = run.call_args.args[-1]
    options = run.call_args.kwargs["optimizer_kwargs"]
    assert run.call_args.kwargs["max_iter"] == 7
    assert options["patience"] == 3
    assert options["rtol"] == 0.005
    assert settings == {"rtol": 0.02, "patience": 3}
    assert move_map.move_all_mc and move_map.move_all_sc and move_map.move_all_jumps


def test_relax_minimizer_graph_mode(backend, ubiquitin):
    graph_mode = shared_relax._resolve_graph_mode
    assert graph_mode(None, ubiquitin) == (backend.requested_device == "cuda")
    assert graph_mode(True, ubiquitin)
    assert not graph_mode(False, ubiquitin)


@pytest.mark.parametrize("n_poses", [1])
def test_fast_relax_ubq(api, ubiquitin, relax_sfxn, n_poses):
    stack = api.PoseStackBuilder.from_poses(
        [ubiquitin] * n_poses, device=ubiquitin.device
    )
    relax_protein(api, stack, relax_sfxn, verbose=True, seed=11)


@pytest.mark.parametrize("n_poses", [1])
def test_kin_fast_relax_ubq(api, device, ubq_pdb, relax_sfxn, n_poses):
    pose = api.pose_stack_from_file(
        ubq_pdb,
        device=device,
        residue_start=0,
        residue_end=76,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        ligand_hydrogens="input",
    )
    pose = api.PoseStackBuilder.from_poses([pose] * n_poses, device=device)
    moves = api.MoveMap.from_pose_stack(pose)
    moves.move_all_jumps = moves.move_all_named_torsions = True
    minimizer = api.KinematicRelaxMinimizer(
        fold_forest=api.FoldForest.reasonable_fold_forest(pose), move_map=moves
    )
    relax_protein(
        api,
        pose,
        relax_sfxn,
        verbose=True,
        seed=11,
        minimizer=minimizer,
        packer_palette=api.PackerPalette(),
    )


def test_constraint_ramp_uses_original_weight(
    api, ubq_pdb, device, relax_sfxn, monkeypatch
):
    pose = api.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=5, optimize_hydrogens=False
    )
    sfxn = relax_sfxn
    sfxn.set_weight(api.ScoreType.constraint, 2.0)
    rep_start = float(sfxn.get_weight(api.ScoreType.fa_ljrep))
    seen = []

    def step(pose_stack, sfxn, cst_weight, fa_rep_min_weight, **kwargs):
        seen.append(cst_weight)
        sfxn.set_weight(api.ScoreType.constraint, cst_weight)
        sfxn.set_weight(api.ScoreType.fa_ljrep, fa_rep_min_weight)
        return pose_stack

    def accept(sfxn, best_pose, best_score, candidate, verbose):
        assert float(sfxn.get_weight(api.ScoreType.constraint)) == 2.0
        assert float(sfxn.get_weight(api.ScoreType.fa_ljrep)) == rep_start
        return best_pose, best_score

    monkeypatch.setattr(shared_relax, "accept_best", accept)
    monkeypatch.setattr(shared_relax, "relax_pack_min_step", step)
    schedule = [
        {"fa_rep_pack_frac": 0.5, "fa_rep_min_frac": 0.5, "cst_frac": frac}
        for frac in (0.5, 0.25, 0.0)
    ]
    with pytest.warns(UserWarning, match="Final schedule step"):
        api.fast_relax(pose, sfxn, schedule=schedule, num_repeats=1)
    assert seen == [1.0, 0.5, 0.0]
    assert float(sfxn.get_weight(api.ScoreType.constraint)) == 2.0

    def fail(pose_stack, sfxn, **kwargs):
        sfxn.set_weight(api.ScoreType.fa_ljrep, 0.25)
        sfxn.set_weight(api.ScoreType.constraint, 0.25)
        raise RuntimeError("interrupted minimization")

    monkeypatch.setattr(shared_relax, "relax_pack_min_step", fail)
    with pytest.raises(RuntimeError, match="interrupted minimization"):
        api.fast_relax(pose, sfxn, schedule=[1.0], num_repeats=1)
    assert float(sfxn.get_weight(api.ScoreType.fa_ljrep)) == rep_start
    assert float(sfxn.get_weight(api.ScoreType.constraint)) == 2.0
