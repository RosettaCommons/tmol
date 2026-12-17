import attrs
import torch
import math
import pytest

from tmol import ConstraintSet, pose_stack_from_file, ScoreFunction, ScoreType
from tmol.score import ConstraintEnergyTerm
from tmol.tests.score.common import EnergyTermTestBase


def add_test_constraints_to_pose_stack(pose_stack):
    torch_device = pose_stack.device

    constraints = pose_stack.get_constraint_set()
    if constraints is None:
        constraints = ConstraintSet.create_empty(
            device=torch_device, n_poses=pose_stack.n_poses
        )

    # a distance constraint
    cnstr_atoms = torch.full((1, 2, 3), 0, dtype=torch.int32, device=torch_device)
    cnstr_params = torch.full((1, 2), 0, dtype=torch.float32, device=torch_device)

    res1_type = pose_stack.block_type(0, 3)
    res2_type = pose_stack.block_type(0, 4)
    cnstr_atoms[0, 0] = torch.tensor([0, 3, res1_type.atom_to_idx["C"]])
    cnstr_atoms[0, 1] = torch.tensor([0, 4, res2_type.atom_to_idx["N"]])
    cnstr_params[0, 0] = 1.47
    cnstr_params[0, 1] = 0.1

    constraints = constraints.add_constraints(
        ConstraintEnergyTerm.harmonic, cnstr_atoms, cnstr_params
    )

    # repeat to test function caching
    cnstr_atoms = torch.full((1, 2, 3), 0, dtype=torch.int32, device=torch_device)
    cnstr_params = torch.full((1, 2), 0, dtype=torch.float32, device=torch_device)

    res1_type = pose_stack.block_type(0, 4)
    res2_type = pose_stack.block_type(0, 5)
    cnstr_atoms[0, 0] = torch.tensor([0, 4, res1_type.atom_to_idx["C"]])
    cnstr_atoms[0, 1] = torch.tensor([0, 5, res2_type.atom_to_idx["N"]])
    cnstr_params[0, 0] = 1.47
    cnstr_params[0, 1] = 0.1

    constraints = constraints.add_constraints(
        ConstraintEnergyTerm.harmonic, cnstr_atoms, cnstr_params
    )

    # double the previous constraints, but this time batch them
    cnstr_atoms = torch.full((2, 2, 3), 0, dtype=torch.int32, device=torch_device)
    cnstr_params = torch.full((2, 2), 0, dtype=torch.float32, device=torch_device)

    res1_type = pose_stack.block_type(0, 3)
    res2_type = pose_stack.block_type(0, 4)
    cnstr_atoms[0, 0] = torch.tensor([0, 3, res1_type.atom_to_idx["C"]])
    cnstr_atoms[0, 1] = torch.tensor([0, 4, res2_type.atom_to_idx["N"]])
    cnstr_params[0, 0] = 1.47
    cnstr_params[0, 1] = 0.1
    res1_type = pose_stack.block_type(0, 4)
    res2_type = pose_stack.block_type(0, 5)
    cnstr_atoms[1, 0] = torch.tensor([0, 4, res1_type.atom_to_idx["C"]])
    cnstr_atoms[1, 1] = torch.tensor([0, 5, res2_type.atom_to_idx["N"]])
    cnstr_params[1, 0] = 1.47
    cnstr_params[1, 1] = 0.1

    constraints = constraints.add_constraints(
        ConstraintEnergyTerm.harmonic, cnstr_atoms, cnstr_params
    )

    # a circular harmonic constraint
    cnstr_atoms = torch.full((1, 4, 3), 0, dtype=torch.int32, device=torch_device)
    cnstr_params = torch.full((1, 3), 0, dtype=torch.float32, device=torch_device)

    # get the omega between res1 and res2
    res1_type = pose_stack.block_type(0, 0)
    res2_type = pose_stack.block_type(0, 1)
    cnstr_atoms[0, 0] = torch.tensor([0, 0, res1_type.atom_to_idx["CA"]])
    cnstr_atoms[0, 1] = torch.tensor([0, 0, res1_type.atom_to_idx["C"]])
    cnstr_atoms[0, 2] = torch.tensor([0, 1, res2_type.atom_to_idx["N"]])
    cnstr_atoms[0, 3] = torch.tensor([0, 1, res2_type.atom_to_idx["CA"]])
    cnstr_params[0, 0] = math.pi
    cnstr_params[0, 1] = 0.1
    cnstr_params[0, 2] = 0.0

    constraints = constraints.add_constraints(
        ConstraintEnergyTerm.circularharmonic, cnstr_atoms, cnstr_params
    )
    return attrs.evolve(
        pose_stack,
        constraint_set=constraints,
    )


# This should fail since the atoms are from different poses
def check_fail_add_cross_pose_constraint(pose_stack):
    torch_device = pose_stack.device

    constraints = pose_stack.get_constraint_set()
    if constraints is None:
        constraints = ConstraintSet.create_empty(
            device=torch_device, n_poses=pose_stack.n_poses
        )

    # a distance constraint
    cnstr_atoms = torch.full((1, 2, 3), 0, dtype=torch.int32, device=torch_device)
    cnstr_params = torch.full((1, 2), 0, dtype=torch.float32, device=torch_device)

    res1_type = pose_stack.block_type(0, 0)
    res2_type = pose_stack.block_type(1, 1)
    cnstr_atoms[0, 0] = torch.tensor([0, 0, res1_type.atom_to_idx["C"]])
    cnstr_atoms[0, 1] = torch.tensor([1, 1, res2_type.atom_to_idx["N"]])
    cnstr_params[0, 0] = 1.47
    cnstr_params[0, 1] = 0.1

    constraints = constraints.add_constraints(
        ConstraintEnergyTerm.harmonic, cnstr_atoms, cnstr_params
    )


def add_constraints_to_all_poses(pose_stack):
    torch_device = pose_stack.device
    constraints = pose_stack.get_constraint_set()
    if constraints is None:
        constraints = ConstraintSet.create_empty(
            device=torch_device, n_poses=pose_stack.n_poses
        )

    # a distance constraint
    cnstr_atoms = torch.full((1, 2, 2), 0, dtype=torch.int32, device=torch_device)
    cnstr_params = torch.full((1, 2), 0, dtype=torch.float32, device=torch_device)

    res1_type = pose_stack.block_type(0, 0)
    res2_type = pose_stack.block_type(0, 1)
    cnstr_atoms[0, 0] = torch.tensor([0, res1_type.atom_to_idx["C"]])
    cnstr_atoms[0, 1] = torch.tensor([1, res2_type.atom_to_idx["N"]])
    cnstr_params[0, 0] = 1.47
    cnstr_params[0, 1] = 0.1

    constraints = constraints.add_constraints_to_all_poses(
        ConstraintEnergyTerm.harmonic, cnstr_atoms, cnstr_params
    )
    return attrs.evolve(
        pose_stack,
        constraint_set=constraints,
    )


def modify_distances_and_check_constraints(pose_stack):
    torch_device = pose_stack.device
    constraints = pose_stack.get_constraint_set()
    if constraints is None:
        constraints = ConstraintSet.create_empty(
            device=torch_device, n_poses=pose_stack.n_poses
        )

    num_cnstrs = 10

    # a distance constraint
    cnstr_atoms = torch.full(
        (num_cnstrs, 2, 3), 0, dtype=torch.int32, device=torch_device
    )
    cnstr_params = torch.full(
        (num_cnstrs, 4), 0, dtype=torch.float32, device=torch_device
    )

    for res in range(10):
        pose_stack.coords[0, pose_stack.block_coord_offset[0, res]] = torch.tensor(
            [0, 0, res]
        )

        cnstr_atoms[res, 0] = torch.tensor([0, 0, 0])
        cnstr_atoms[res, 1] = torch.tensor([0, res, 0])
        cnstr_params[res, 0] = 1.0  # lb
        cnstr_params[res, 1] = 3.0  # ub
        cnstr_params[res, 2] = 1.0  # sd
        cnstr_params[res, 3] = 1.0  # rswitch

    constraints = constraints.add_constraints(
        ConstraintEnergyTerm.bounded, cnstr_atoms, cnstr_params
    )
    return attrs.evolve(
        pose_stack,
        constraint_set=constraints,
    )


class TestConstraintEnergyTerm(EnergyTermTestBase):
    energy_term_class = ConstraintEnergyTerm

    @classmethod
    def test_constraint_distance_range_score(
        cls, ubq_pdb, default_database, torch_device
    ):
        resnums = [(0, 10)]
        return super().check_block_scoring(
            ubq_pdb,
            default_database,
            torch_device,
            resnums=resnums,
            edit_pose_stack_fn=modify_distances_and_check_constraints,
            override_baseline_name=cls.test_constraint_distance_range_score.__name__,
            update_baseline=False,
        )

    @classmethod
    def test_ensure_fail_add_cross_pose_constraint(
        cls, ubq_pdb, default_database, torch_device
    ):
        with pytest.raises(Exception):
            super().check_whole_pose_scoring_10(
                ubq_pdb,
                default_database,
                torch_device,
                edit_pose_stack_fn=check_fail_add_cross_pose_constraint,
                update_baseline=False,
            )

    @classmethod
    def test_whole_pose_scoring_10(cls, ubq_pdb, default_database, torch_device):
        return super().check_whole_pose_scoring_10(
            ubq_pdb,
            default_database,
            torch_device,
            edit_pose_stack_fn=add_constraints_to_all_poses,
            update_baseline=False,
        )

    @classmethod
    def test_whole_pose_scoring_jagged(
        cls, ubq_pdb, default_database, torch_device: torch.device
    ):
        return super().check_whole_pose_scoring_jagged(
            ubq_pdb,
            default_database,
            torch_device,
            edit_pose_stack_fn=add_constraints_to_all_poses,
            update_baseline=False,
        )

    @classmethod
    def test_whole_pose_scoring_gradcheck(cls, ubq_pdb, default_database, torch_device):
        resnums = [(0, 6)]
        return super().test_whole_pose_scoring_gradcheck(
            ubq_pdb,
            default_database,
            torch_device,
            resnums=resnums,
            edit_pose_stack_fn=add_test_constraints_to_pose_stack,
            eps=1e-3,
            atol=5e-4,
            rtol=5e-4,
        )

    @classmethod
    def test_block_scoring_matches_whole_pose_scoring(
        cls, ubq_pdb, default_database, torch_device
    ):
        return super().check_block_scoring_matches_whole_pose_scoring(
            ubq_pdb,
            default_database,
            torch_device,
            edit_pose_stack_fn=add_test_constraints_to_pose_stack,
        )

    @classmethod
    def test_block_scoring(cls, ubq_pdb, default_database, torch_device):
        resnums = [(0, 6)]
        return super().check_block_scoring(
            ubq_pdb,
            default_database,
            torch_device,
            resnums=resnums,
            edit_pose_stack_fn=add_test_constraints_to_pose_stack,
            update_baseline=False,
        )

    @classmethod
    def test_block_scoring_reweighted_gradcheck(
        cls, ubq_pdb, default_database, torch_device
    ):
        resnums = [(0, 6)]
        return super().test_block_scoring_reweighted_gradcheck(
            ubq_pdb,
            default_database,
            torch_device,
            resnums,
            edit_pose_stack_fn=add_test_constraints_to_pose_stack,
            eps=1e-3,
            atol=5e-4,
            rtol=5e-4,
        )


def _jagged_stack_with_every_constraint_type(ubq_pdb, torch_device):
    from tmol import PoseStackBuilder

    poses = [
        pose_stack_from_file(
            ubq_pdb, device=torch_device, residue_start=0, residue_end=n
        )
        for n in (12, 20, 16)
    ]
    stack = PoseStackBuilder.from_poses(poses, device=torch_device)

    def atom(p, b, name):
        return [p, b, stack.block_type(p, b).atom_to_idx[name]]

    def add(cs, fn, atoms, params):
        return cs.add_constraints(
            fn,
            torch.tensor(atoms, dtype=torch.int32, device=torch_device),
            torch.tensor(params, dtype=torch.float32, device=torch_device),
        )

    cs = ConstraintSet.create_empty(device=torch_device, n_poses=stack.n_poses)
    # Uneven counts per pose; pose 2 has none.
    for p, blocks in ((0, [2, 5]), (1, [1, 4, 8, 11, 15])):
        for b in blocks:
            ca, ca1 = atom(p, b, "CA"), atom(p, b + 1, "CA")
            cs = add(cs, ConstraintEnergyTerm.harmonic, [[ca, ca1]], [[3.2, 0.3]])
            cs = add(
                cs,
                ConstraintEnergyTerm.bounded,
                [[atom(p, b, "N"), atom(p, b + 1, "O")]],
                [[1.0 + 0.4 * b % 4, 3.0, 0.4, 1.0]],
            )
            cs = add(
                cs,
                ConstraintEnergyTerm.harmonic_coordinate,
                [[ca]],
                [[0.5, float(b), 1.0, -2.0, 0.7]],
            )
            cs = add(
                cs,
                ConstraintEnergyTerm.circularharmonic,
                [[ca, atom(p, b, "C"), atom(p, b + 1, "N"), ca1]],
                [[math.pi, 0.2, 0.1]],
            )
    return attrs.evolve(stack, constraint_set=cs)


def test_whole_pose_constraints_match_block_pair_sums(
    ubq_pdb, default_database, torch_device
):
    stack = _jagged_stack_with_every_constraint_type(ubq_pdb, torch_device)
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)

    coords = stack.coords.detach().clone().requires_grad_(True)
    total = sfxn.render_whole_pose_scoring_module(stack)(coords)
    (grad,) = torch.autograd.grad(total.sum(), coords)
    block = sfxn.render_block_pair_scoring_module(stack)(stack.coords)

    pose_sums = block.sum(dim=(-2, -1)).reshape(-1)
    torch.testing.assert_close(total.reshape(-1), pose_sums, rtol=1e-5, atol=1e-4)
    assert float(total[2]) == 0.0
    assert torch.isfinite(grad[~torch.isnan(stack.coords)]).all()


def test_cuda_graphed_constraint_score_matches_eager(
    ubq_pdb, default_database, torch_device
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")
    stack = _jagged_stack_with_every_constraint_type(ubq_pdb, torch_device)
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)

    eager_coords = stack.coords.detach().clone().requires_grad_(True)
    expected = sfxn.render_whole_pose_scoring_module(stack)(eager_coords)
    (expected_grad,) = torch.autograd.grad(expected.sum(), eager_coords)

    graphed = sfxn.render_whole_pose_scoring_module(stack, cuda_graph=True)
    for _ in range(2):  # capture, then replay
        coords = stack.coords.detach().clone().requires_grad_(True)
        score = graphed(coords)
        (grad,) = torch.autograd.grad(score.sum(), coords)
        torch.testing.assert_close(score, expected, rtol=1e-5, atol=1e-3)
        torch.testing.assert_close(grad, expected_grad, rtol=1e-4, atol=1e-3)
