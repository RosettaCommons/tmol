"""Constraint topology, function remapping and scoring after pose splits."""

import numpy as np
import pytest

from tmol_core.runtime import get_runtime, to_numpy
from tests.scientific.score import single_term
from . import pdb_fragment


def _zero_constraint(atoms, params):
    assert params.shape[1] == 0
    return atoms[:, 0, 0] * 0


def _one_constraint(atoms, params):
    return _zero_constraint(atoms, params) + 1


def test_constraint_set_empty_initialization(api, device):
    requested_device = get_runtime().device_kind(device)
    created = api.ConstraintSet.create_empty(n_poses=1, device=requested_device)
    assert created.device == device
    cs = created.to(requested_device)
    assert cs.device == device
    assert cs.n_poses == 1
    assert cs.constraint_function_inds.shape == (0,)
    assert cs.constraint_atoms.shape == (0, 4, 3)
    assert cs.constraint_params.shape == (0, 1)
    assert cs.constraint_num_unique_blocks.shape == (0,)
    assert cs.constraint_unique_blocks.shape == (0, 3)
    assert len(cs.constraint_functions) == 0


def test_constraint_set_replicates_parameterless_constraints(api, backend, device):
    cs = api.ConstraintSet.create_empty(n_poses=2, device=device)
    indices = backend.array([[[0, 1], [1, 2]]], np.int64)
    result = cs.add_constraints_to_all_poses(_zero_constraint, indices)
    assert result.constraint_atoms.device == device
    assert result.constraint_params.shape == (2, 0)
    np.testing.assert_array_equal(
        to_numpy(result.constraint_atoms[:, :2]),
        np.array([[[0, 0, 1], [0, 1, 2]], [[1, 0, 1], [1, 1, 2]]], np.int32),
        strict=True,
    )
    np.testing.assert_array_equal(
        to_numpy(result.constraint_num_unique_blocks),
        np.array([2, 2], np.int32),
        strict=True,
    )
    np.testing.assert_array_equal(
        to_numpy(result.constraint_unique_blocks),
        np.array([[0, 0, 1], [1, 0, 1]], np.int32),
        strict=True,
    )


def test_constraint_set_concatenation_remaps_functions_on_device(api, backend, device):
    indices = backend.array([[[0, 0, 0]]], np.int32)
    empty = api.ConstraintSet.create_empty(n_poses=1, device=device)
    first = empty.add_constraints(_zero_constraint, indices).add_constraints(
        _one_constraint, indices
    )
    second = empty.add_constraints(_one_constraint, indices).add_constraints(
        _zero_constraint, indices
    )
    combined = api.ConstraintSet.concatenate(
        [first, second], from_multiple_pose_stacks=False
    )
    assert combined is not None
    assert combined.constraint_functions == (_zero_constraint, _one_constraint)
    assert combined.constraint_params.shape == (4, 0)
    assert combined.constraint_function_inds.device == device
    np.testing.assert_array_equal(
        to_numpy(combined.constraint_function_inds),
        np.array([0, 1, 1, 0], np.int32),
        strict=True,
    )


def test_constraint_set_validates_inputs(api, backend, device):
    cs = api.ConstraintSet.create_empty(n_poses=1, device=device)

    def zeros(shape, dtype=np.int32):
        return backend.array(np.zeros(shape, dtype))

    with pytest.raises(ValueError, match="atom_indices must have shape"):
        cs.add_constraints(_zero_constraint, zeros((1, 2)))
    with pytest.raises(ValueError, match="between 1 and 4 atoms"):
        cs.add_constraints(_zero_constraint, zeros((1, 0, 3)))
    with pytest.raises(TypeError, match="must contain 32- or 64-bit integers"):
        cs.add_constraints(_zero_constraint, zeros((1, 2, 3), np.float32))
    with pytest.raises(ValueError, match="params must have shape"):
        cs.add_constraints(
            _zero_constraint, zeros((1, 2, 3)), zeros((2, 0), np.float32)
        )


@pytest.fixture
def score(api, default_database, device):
    return single_term(api, default_database, device, "constraint")


@pytest.fixture
def fragments(api, ubq_pdb, device):
    return [pdb_fragment(api, ubq_pdb, device, end) for end in range(20, 24)]


def _adjacent(backend, pose, score, row, blocks, distance=1.47):
    atoms = np.array(
        [
            [
                [row, j, pose.block_type(row, j).atom_to_idx["C"]],
                [row, j + 1, pose.block_type(row, j + 1).atom_to_idx["N"]],
            ]
            for j in blocks
        ],
        np.int32,
    )
    params = np.tile(np.array([distance, 0.1], np.float32), (len(atoms), 1))
    (term,) = score.all_terms()
    cs = backend.api().ConstraintSet.create_empty(
        n_poses=pose.n_poses, device=pose.device
    )
    return (
        cs.add_constraints(term.harmonic, backend.array(atoms), backend.array(params)),
        atoms,
    )


def _check_topology(cs, device, n_poses, expected):
    n = len(expected)
    assert cs.device == device
    assert cs.n_poses == n_poses
    assert cs.constraint_function_inds.shape == (n,)
    assert cs.constraint_atoms.shape == (n, cs.MAX_N_ATOMS, 3)
    np.testing.assert_array_equal(
        to_numpy(cs.constraint_atoms[:, :2]), expected, strict=True
    )
    assert cs.constraint_params.shape == (n, 2)
    assert cs.constraint_num_unique_blocks.shape == (n,)
    assert cs.constraint_unique_blocks.shape == (n, 3)
    assert len(cs.constraint_functions) == 1


def test_constraint_set_add_constraints(api, backend, fragments, score, device):
    pose = api.PoseStackBuilder.from_poses(fragments[:2], device=device)
    cs, atoms = _adjacent(backend, pose, score, 0, [3])
    _check_topology(cs, device, 2, atoms)


def test_constraint_set_concatenate_constraints(api, backend, fragments, score, device):
    pose = api.PoseStackBuilder.from_poses(fragments[:2], device=device)
    first, a = _adjacent(backend, pose, score, 0, [3])
    second, b = _adjacent(backend, pose, score, 0, [6])
    cs = api.ConstraintSet.concatenate([first, second], from_multiple_pose_stacks=False)
    _check_topology(cs, device, 2, np.concatenate([a, b]))


def test_constraint_set_concatenate_constraints_2(
    api, backend, fragments, score, device
):
    poses = [
        api.PoseStackBuilder.from_poses(fragments[:n], device=device) for n in (2, 3)
    ]
    first, a = _adjacent(backend, poses[0], score, 0, [3])
    second, b = _adjacent(backend, poses[1], score, 2, [6])
    cs = api.ConstraintSet.concatenate([first, second], from_multiple_pose_stacks=True)
    expected = np.concatenate([a, b])
    expected[1, :, 0] = 4
    _check_topology(cs, device, 5, expected)


def test_split_constraint_set(api, backend, fragments, score, device):
    def energies(pose):
        scorer = score.render_whole_pose_scoring_module(pose)
        return to_numpy(scorer(pose.coords))

    poses = []
    for pose in fragments:
        blocks = range(pose.max_n_blocks - 1)
        cs, _ = _adjacent(backend, pose, score, 0, blocks, distance=1.6)
        poses.append(pose.replace(constraint_set=cs))
    expected = [energies(pose) for pose in poses]
    batch = api.PoseStackBuilder.from_poses(poses, device=device)
    np.testing.assert_allclose(
        energies(batch), np.concatenate(expected), rtol=1.3e-6, atol=1e-5
    )
    for i, original in enumerate(expected):
        np.testing.assert_allclose(
            energies(batch.split(i)), original, rtol=1.3e-6, atol=1e-5
        )
