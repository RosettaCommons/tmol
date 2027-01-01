"""Scoring and minimization of heterogeneous stacks versus individual poses."""

from unittest.mock import patch

import attr
import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.pose import distinct_proteins
from tests.scientific.score import pdb_pose, relax_protein, relax_score
from tmol_core.io import atom_array_from_file
import tmol_core.relax as shared_relax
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


@pytest.fixture
def ubiquitin(backend, ubq_pdb):
    return pdb_pose(backend, ubq_pdb)


@pytest.fixture
def relax_sfxn(api, default_database, device):
    return relax_score(api, default_database, device)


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
        run(
            [p.replace(coords=p.coords.double()) for p in poses],
            stack.replace(coords=stack.coords.double()),
            kin_dtype=backend.xp.float64,
        )


def test_score_stack_of_distinct_poses_matches_individual(proteins, stack, sfxn):
    individual = np.concatenate([_energies(p, sfxn) for p in proteins])
    np.testing.assert_allclose(
        _energies(stack, sfxn), individual, rtol=1e-4, atol=5e-3, equal_nan=False
    )


@pytest.mark.parametrize(
    "identical, kinematic",
    [(False, False), (False, True), (True, False)],
    ids=["distinct_cart", "distinct_kin", "identical_cart"],
)
def test_stack_minimization_matches_individual(
    api, backend, device, proteins, stack, sfxn, identical, kinematic
):
    poses = [proteins[0]] * 3 if identical else proteins
    batch = (
        api.PoseStackBuilder.from_poses(poses, device=device) if identical else stack
    )
    _compare(backend, poses, batch, sfxn, kinematic=kinematic)


def test_stack_of_sweep_regressions_matches_individual(api, backend, device):
    """Check lk_ball gradients at acceptors without a base and across metal links."""
    database, poses = None, []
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
        if pose.packed_block_types.chem_db is not database.chemical:
            database = attr.evolve(database, chemical=pose.packed_block_types.chem_db)
        poses.append(pose)
    sfxn = api.beta2016_score_function(device=device, param_db=database)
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
    small = api.extended_pose_stack_from_sequences(["AGA", "AGA"], device=device)
    large = api.extended_pose_stack_from_sequences(["AKA", "AKA"], device=device)
    small_width = small.coords.shape[1]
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
    best, candidate = (
        attr.evolve(
            pose,
            pdb_info=attr.evolve(
                pose.pdb_info,
                atom_b_factor=np.full_like(pose.pdb_info.atom_b_factor, bf),
            ),
        )
        for pose, bf in (
            ((small, 1.0), (large, 2.0)) if grow else ((large, 1.0), (small, 2.0))
        )
    )
    original_best, original_candidate = (
        to_numpy(best.coords).copy(),
        to_numpy(candidate.coords).copy(),
    )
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
    assert options["patience"] == 3 and options["rtol"] == 0.005
    assert settings == {"rtol": 0.02, "patience": 3}
    assert move_map.move_all_mc and move_map.move_all_sc and move_map.move_all_jumps


def test_relax_minimizer_graph_mode(backend, ubiquitin):
    graph_mode = shared_relax._resolve_graph_mode
    assert graph_mode(None, ubiquitin) == (backend.requested_device == "cuda")
    assert graph_mode(True, ubiquitin) and not graph_mode(False, ubiquitin)


def test_fast_relax_constraint_ramp_uses_original_weight(
    api, relax_sfxn, ubq_pdb, device, monkeypatch
):
    pose = api.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=5, optimize_hydrogens=False
    )
    relax_sfxn.set_weight(api.ScoreType.constraint, 2.0)
    rep_start = float(relax_sfxn.get_weight(api.ScoreType.fa_ljrep))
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
        api.fast_relax(pose, relax_sfxn, schedule=schedule, num_repeats=1)
    assert seen == [1.0, 0.5, 0.0]
    assert float(relax_sfxn.get_weight(api.ScoreType.constraint)) == 2.0

    def fail(pose_stack, sfxn, **kwargs):
        sfxn.set_weight(api.ScoreType.fa_ljrep, 0.25)
        sfxn.set_weight(api.ScoreType.constraint, 0.25)
        raise RuntimeError("interrupted minimization")

    monkeypatch.setattr(shared_relax, "relax_pack_min_step", fail)
    with pytest.raises(RuntimeError, match="interrupted minimization"):
        api.fast_relax(pose, relax_sfxn, schedule=[1.0], num_repeats=1)
    assert float(relax_sfxn.get_weight(api.ScoreType.fa_ljrep)) == rep_start
    assert float(relax_sfxn.get_weight(api.ScoreType.constraint)) == 2.0


@pytest.mark.parametrize("kinematic", [False, True], ids=["cart", "kin"])
def test_fast_relax_ubq(api, device, ubq_pdb, ubiquitin, relax_sfxn, kinematic):
    if kinematic:
        pose = api.pose_stack_from_file(
            ubq_pdb,
            device=device,
            residue_start=0,
            residue_end=76,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
            ligand_hydrogens="input",
        )
        stack = api.PoseStackBuilder.from_poses([pose], device=device)
        moves = api.MoveMap.from_pose_stack(stack)
        moves.move_all_jumps = moves.move_all_named_torsions = True
        relax_protein(
            api,
            stack,
            relax_sfxn,
            verbose=True,
            seed=11,
            minimizer=api.KinematicRelaxMinimizer(
                fold_forest=api.FoldForest.reasonable_fold_forest(stack), move_map=moves
            ),
            packer_palette=api.PackerPalette(),
        )
    else:
        stack = api.PoseStackBuilder.from_poses([ubiquitin], device=ubiquitin.device)
        relax_protein(api, stack, relax_sfxn, verbose=True, seed=11)
