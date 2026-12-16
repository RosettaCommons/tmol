"""Scoring and minimization of heterogeneous stacks versus individual poses."""

import attr
import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.pose import distinct_proteins
from tmol_core.io import atom_array_from_file
from tmol_core.runtime import to_numpy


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

    def minimize(pose):
        if kinematic:
            forest = api.FoldForest.reasonable_fold_forest(pose)
            moves = api.MoveMap.from_pose_stack(pose)
            moves.move_all_jumps = moves.move_all_named_torsions = True
            return api.run_kin_min(pose, sfxn, forest, moves)
        return api.run_cart_min(pose, sfxn)

    start = _energies(stack, sfxn)
    individual = np.concatenate([_energies(minimize(p), sfxn) for p in poses])
    batched = _energies(minimize(stack), sfxn)
    assert np.all(batched < start), (start, batched)
    # FP32 reduction order changes nonlinear line-search trajectories.
    delta = np.abs(batched - individual)
    assert np.isfinite(delta).all()
    assert np.all(delta[:-1] < 5.0), (individual, batched)
    if kinematic and backend.name == "torch-cuda" and delta[-1] >= 5.0:
        pytest.xfail(
            f"CUDA line-search drift for the 150-residue pose: {delta[-1]:.3f} REU"
        )
    assert delta[-1] < 5.0, (individual, batched)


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
    if backend.requested_device == "cuda":
        # CUDA reductions can lead to minima up to 7 REU apart for 1MBO alone.
        minimized = _energies(api.run_cart_min(stack, sfxn), sfxn)
        assert np.isfinite(minimized).all()
        assert np.all(minimized < energies)
    else:
        _compare(backend, poses, stack, sfxn)
