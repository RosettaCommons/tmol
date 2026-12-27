"""Constraint topology, function remapping and scoring after pose splits."""

from dataclasses import replace

import numpy as np
import pytest

from tmol_core.runtime import get_runtime, to_numpy
from tests.data import data_path
from tests.scientific.score import pdb_pose, repack_rotamers, single_term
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
def repacked_valines(api, device, default_database):
    pose = api.extended_pose_stack_from_sequences("VVVV", device=device)
    return repack_rotamers(api, pose, default_database)


def test_empty_constraint_gradients(backend, default_database, repacked_valines, score):
    pose, rots = repacked_valines
    for render in (
        score.render_whole_pose_scoring_module,
        score.render_block_pair_scoring_module,
    ):
        values, grad = backend.scorer_value_and_grad(render(pose), pose.coords)
        np.testing.assert_array_equal(values, 0)
        np.testing.assert_array_equal(grad, 0)
    module = backend.term_renderer(
        "constraint", default_database, pose, rotamers=rots
    )()
    values, _, grad, _ = backend.rotamer_value_and_grad(module, rots.coords)
    assert values.size == 0
    np.testing.assert_array_equal(grad, 0)


def test_interaction_only_keeps_cross_block_restraints(
    backend, repacked_valines, score
):
    pose, _ = repacked_valines
    cs, _ = _adjacent(backend, pose, score, 0, [0], distance=0.0)
    pose = pose.replace(constraint_set=cs)
    expected, grad = backend.score_and_grad(pose, score)
    assert expected[0] > 0
    pairs = backend.array([[0, 1], [1, 0]], np.int32)
    scorer = score.render_block_pair_scoring_module(pose, interaction_only=True)
    actual, pair_grad = backend.scorer_value_and_grad(
        lambda x: scorer.score_interactions(x, pairs), pose.coords
    )
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(pair_grad, grad, rtol=1e-5, atol=1e-5)


def test_single_coordinate_constraint_scores_each_rotamer(
    api, backend, device, repacked_valines, score
):
    pose, rots = repacked_valines
    (term,) = score.all_terms()
    atom = pose.block_type(0, 0).atom_to_idx["CG1"]
    cs = api.ConstraintSet.create_empty(device=device).add_constraints(
        term.harmonic_coordinate,
        backend.array([[[0, 0, atom]]], np.int32),
        backend.array([[0, 0, 0, 0, 1]], np.float32),
    )
    module = score.render_rotamer_scoring_module(pose.replace(constraint_set=cs), rots)
    values, (_, i, j) = backend.sparse_scores(module, rots.coords)
    n = int(rots.n_rots_for_block[0, 0])
    assert n > 1
    np.testing.assert_array_equal(i, np.arange(n))
    np.testing.assert_array_equal(j, i)
    xyz = to_numpy(rots.coords)[to_numpy(rots.coord_offset_for_rot)[:n] + atom]
    np.testing.assert_allclose(values, (xyz**2).sum(-1), rtol=2e-6)


def test_constraint_preserves_interleaved_atom_order(
    api, backend, device, repacked_valines, score
):
    pose, rots = repacked_valines
    (term,) = score.all_terms()
    # The angle spans two blocks, with its vertex on the second block.
    atoms = [[0, 0, 0], [0, 1, 0], [0, 0, 1]]
    cs = api.ConstraintSet.create_empty(device=device).add_constraints(
        term.harmonic_angle,
        backend.array([atoms], np.int32),
        backend.array([[0, 1]], np.float32),
    )
    module = score.render_rotamer_scoring_module(pose.replace(constraint_set=cs), rots)
    values, (_, i, j) = backend.sparse_scores(module, rots.coords)
    assert len(values) == np.prod(to_numpy(rots.n_rots_for_block)[0, :2])
    xyz, start = to_numpy(rots.coords), to_numpy(rots.coord_offset_for_rot)
    u = xyz[start[i]] - xyz[start[j]]
    v = xyz[start[i] + 1] - xyz[start[j]]
    angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), (u * v).sum(-1))
    np.testing.assert_allclose(values, angle**2, rtol=2e-5, atol=1e-6)


def test_constraint_render_checks_atoms_and_sparse_block_count(
    api, backend, device, repacked_valines, score
):
    pose, rots = repacked_valines
    cs = api.ConstraintSet.create_empty(device=device)
    # This index would silently borrow the first atom of the next residue.
    padding = pose.block_type(0, 0).n_atoms
    invalid = cs.add_constraints(_one_constraint, backend.array([[[0, 0, padding]]]))
    bad_pose = pose.replace(constraint_set=invalid)
    with pytest.raises(ValueError, match="molecular padding"):
        score.render_whole_pose_scoring_module(bad_pose)
    with pytest.raises(ValueError, match="molecular padding"):
        score.render_rotamer_scoring_module(bad_pose, rots)
    three = cs.add_constraints(
        _one_constraint, backend.array([[[0, i, 0] for i in range(3)]])
    )
    pose = pose.replace(constraint_set=three)
    np.testing.assert_allclose(
        to_numpy(score.render_whole_pose_scoring_module(pose)(pose.coords)), [1]
    )
    with pytest.raises(NotImplementedError, match="more than two blocks"):
        score.render_rotamer_scoring_module(pose, rots)


def test_sparse_constraints_check_each_candidate_atom(
    api, backend, device, default_database, score
):
    pose = api.extended_pose_stack_from_sequences("VVVV", device=device)
    task = api.PackerTask(pose)
    task.restrict_absent_name3s({"ALA", "VAL"})
    task.add_conformer_sampler(api.pack.FixedAAChiSampler())
    task.add_conformer_sampler(
        get_runtime().dunbrack_sampler(default_database, device=device)
    )
    pose, rots = api.pack.build_rotamers(
        pose, api.pack.SetPackerTask.from_packer_task(task), default_database.chemical
    )

    def render(name):
        atom = pose.block_type(0, 1).atom_to_idx[name]
        cs = api.ConstraintSet.create_empty(device=device).add_constraints(
            _one_constraint, backend.array([[[0, 1, atom]]], np.int32)
        )
        return score.render_rotamer_scoring_module(
            pose.replace(constraint_set=cs), rots
        )

    values, _ = backend.sparse_scores(render("CA"), rots.coords)
    assert values.size == int(rots.n_rots_for_block[0, 1]) > 1
    # In alanine the first slot belongs to a different atom and the second
    # would read coordinates in the next rotamer.
    for name in ("CG1", "HG23"):
        with pytest.raises(NotImplementedError, match="constraint atom"):
            render(name)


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


def test_get_torsion_angle(backend, score):
    (term,) = score.all_terms()
    atoms = np.zeros((2, 4, 3), np.float32)
    atoms[:, :, 1] = [1, 1, -1, -1]
    atoms[:, 0, 2] = 1
    atoms[:, 3, 2] = [-1, 1]
    angles = term.get_torsion_angle_test(backend.array(atoms))
    np.testing.assert_allclose(to_numpy(angles), [-np.pi, 0], atol=1e-5, rtol=1e-5)


def _check_periodic(backend, score, monkeypatch, angles, x0, energy, derivative):
    # Inject angles outside the torsion function's principal interval.
    (term,) = score.all_terms()
    ops = replace(term._constraint_ops, torsion=lambda atoms: (atoms[:, 0, 0], 1))
    monkeypatch.setattr(type(term), "_constraint_ops", ops)
    atoms = np.zeros((len(angles), 4, 3))
    atoms[:, 0, 0] = angles
    with backend.double_precision():
        params = backend.array(np.tile([x0, 0.5, 1.25], (len(angles), 1)))
        values, grad = backend.scorer_value_and_grad(
            lambda x: term.circularharmonic(x, params), backend.array(atoms)
        )
    np.testing.assert_allclose(values, energy)
    np.testing.assert_allclose(grad[:, 0, 0], derivative)


def test_circularharmonic_periodic_values_and_derivatives(backend, score, monkeypatch):
    x = 0.7
    _check_periodic(
        backend, score, monkeypatch, [x - 2 * np.pi, x, x + 2 * np.pi], 0.2, 2.25, 4.0
    )


def test_circularharmonic_minus_pi_plus_pi_branch_equivalence(
    backend, score, monkeypatch
):
    _check_periodic(
        backend, score, monkeypatch, [-np.pi, np.pi], np.pi - 0.4, 1.89, 3.2
    )


def test_bounded_matches_piecewise_definition(backend, score):
    (term,) = score.all_terms()
    # Below, inside, quadratic above, and linear tail.
    atoms = np.zeros((4, 2, 3))
    atoms[:, 1, 0] = [1, 2.5, 3.1, 4]
    with backend.double_precision():
        params = backend.array(np.tile([2.0, 3.0, 0.5, 1.5], (4, 1)))
        values, grad = backend.scorer_value_and_grad(
            lambda x: term.bounded(x, params), backend.array(atoms)
        )
    np.testing.assert_allclose(values, [4, 0, 0.04, 3.75])
    np.testing.assert_allclose(grad[:, 1, 0], [-8, 0, 0.8, 6])
    np.testing.assert_array_equal(grad[:, 0, 0], -grad[:, 1, 0])


def test_create_coordinate_constraints(api, backend, device, score, ubq_pdb):
    pose = pdb_pose(backend, ubq_pdb)
    pbt = pose.packed_block_types
    types = to_numpy(pose.block_type_ind)
    heavy = to_numpy(pbt.atom_is_real).astype(bool) & ~to_numpy(
        pbt.atom_is_hydrogen
    ).astype(bool)
    mask = (types >= 0)[..., None] & heavy[types]
    targets = to_numpy(pose.expand_coords()[0])[mask]
    params = np.zeros((len(targets), 5), np.float32)
    params[:, 1:4] = targets
    params[:, 4] = 1
    (term,) = score.all_terms()
    cs = api.ConstraintSet.create_empty(device=device, n_poses=pose.n_poses)
    cs = cs.add_constraints(
        term.harmonic_coordinate,
        backend.array(np.argwhere(mask)[:, None]),
        backend.array(params),
    )

    def energy(stack):
        scorer = score.render_whole_pose_scoring_module(
            stack.replace(constraint_set=cs)
        )
        return to_numpy(scorer(stack.coords))

    np.testing.assert_allclose(energy(pose), [0], atol=1e-5)
    minimized = pdb_pose(backend, data_path("pdb", "kin_minimized_1ubq.pdb"))
    np.testing.assert_allclose(energy(minimized), [4554.6299], atol=1e-3, rtol=1e-3)


def test_create_mainchain_coordinate_constraints(ubq_pdb, api, backend, device):
    pose = pdb_pose(backend, ubq_pdb)
    batch = api.PoseStackBuilder.from_poses([pose] * 10, device=device)
    if backend.framework == "torch":
        from tmol.score import create_mainchain_coordinate_constraints

        batch = create_mainchain_coordinate_constraints(batch)
        constraints, start = batch.constraint_set, 1
    else:
        from tmol_jax.score.constraint import create_mainchain_coordinate_constraints

        constraints, start = create_mainchain_coordinate_constraints(batch), 0
    assert constraints is not None
    backend.assert_close(
        constraints.constraint_params[:3, start : start + 3], batch.coords[0, :3]
    )


def test_constrain_all_ca(ubq_pdb, api, backend):
    pose = pdb_pose(backend, ubq_pdb)
    constraints = api.score.constrain_all_ca(pose).constraint_set
    assert constraints is not None
    assert constraints.constraint_params.shape[1] == 5
    assert bool((constraints.constraint_params[:, 4] == 0.5).all())


@pytest.fixture
def antibody(backend, pertuzumab_pdb):
    return pdb_pose(backend, pertuzumab_pdb)


def _brute_force_closest_ca_pair(backend, pose, chain_a, chain_b):
    """Scan all cross-chain CA distances independently of production selection."""
    labels = pose.pdb_info.chain_labels[0]
    real = to_numpy(pose.block_type_ind[0]) >= 0
    coords = pose.coords[0]

    def ca_coords(chain):
        atoms = []
        for b in np.flatnonzero(real & (labels == chain)):
            bt = pose.block_type(0, b)
            if "CA" in bt.atom_to_idx:
                atoms.append(int(pose.block_coord_offset[0, b]) + bt.atom_to_idx["CA"])
        return coords[backend.array(atoms, np.int32)]

    a, b = ca_coords(chain_a), ca_coords(chain_b)
    if backend.framework == "torch":
        return float(
            backend.module.cdist(
                a, b, compute_mode="donot_use_mm_for_euclid_dist"
            ).min()
        )
    return float(backend.xp.linalg.norm(a[:, None] - b[None, :], axis=2).min())


def test_constrain_closest_interchain_ca_pair_finds_true_minimum(
    api, backend, antibody
):
    expected = _brute_force_closest_ca_pair(backend, antibody, "C", "D")
    pose = api.score.constrain_closest_interchain_ca_pair(antibody, "C", "D")
    cs = pose.constraint_set
    assert cs is not None
    assert cs.constraint_atoms.shape[0] == 1
    assert float(cs.constraint_params[0, 0]) == pytest.approx(expected, abs=1e-4)
    for (p, b, atom), chain in zip(
        cs.constraint_atoms[0, :2].tolist(), ("C", "D"), strict=True
    ):
        assert atom == antibody.block_type(p, b).atom_to_idx["CA"]
        assert antibody.pdb_info.chain_labels[p, b] == chain


def test_constrain_closest_interchain_ca_pair_custom_std_dev(api, antibody):
    pose = api.score.constrain_closest_interchain_ca_pair(
        antibody, "C", "D", std_dev=0.25
    )
    assert float(pose.constraint_set.constraint_params[0, 1]) == pytest.approx(0.25)


def test_constrain_closest_interchain_ca_pair_merges_with_existing_constraints(
    api, antibody
):
    constrain = api.score.constrain_closest_interchain_ca_pair
    once = constrain(antibody, "C", "D")
    twice = constrain(once, "C", "D")
    assert once.constraint_set.constraint_atoms.shape[0] == 1
    assert twice.constraint_set.constraint_atoms.shape[0] == 2


def test_constrain_closest_interchain_ca_pair_raises_when_chain_missing(api, antibody):
    with pytest.raises(ValueError, match="no residue with a CA atom"):
        api.score.constrain_closest_interchain_ca_pair(antibody, "C", "Z")
