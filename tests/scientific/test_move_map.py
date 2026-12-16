"""Movement flags and their explicit override masks on both frontends."""

from functools import cache

import numpy as np
import pytest

from tests.data import data_path
from tmol_core.kinematics import n_movable_bond_dof_types, n_movable_jump_dof_types
from tmol_core.runtime import get_runtime, to_numpy


@pytest.fixture(scope="module")
def poses():
    """Reuse the read-only batch geometry while each test gets a fresh map."""

    @cache
    def batch(api, device, *, jagged=False):
        def fragment(start, end, **options):
            return api.pose_stack_from_file(
                data_path("pdb", "1ubq.pdb"),
                residue_start=start,
                residue_end=end,
                device=device,
                optimize_hydrogens=False,
                **options,
            )

        if jagged:
            parts = [fragment(0, length) for length in (4, 6, 5)]
        else:
            # Both copies are internal fragments with no terminus patches.
            gaps = np.zeros((1, 6, 2), dtype=bool)
            gaps[0, 0, 0] = gaps[0, -1, 1] = True
            breaks = get_runtime().from_numpy(gaps, device=device)
            parts = [fragment(1, 7, res_not_connected=breaks)] * 2
        return api.PoseStackBuilder.from_poses(parts, device=device)

    return batch


@pytest.fixture
def pose(poses, api, device):
    return poses(api, device)


@pytest.fixture
def mm(api, pose):
    return api.MoveMap.from_pose_stack(pose)


@pytest.fixture
def jagged_mm(poses, api, device):
    return api.MoveMap.from_pose_stack(poses(api, device, jagged=True))


def _assert_layout(mm, pose):
    blocks = (pose.n_poses, pose.max_n_blocks)
    torsions = (*blocks, pose.packed_block_types.max_n_torsions)
    assert mm.move_all_jumps is False
    assert mm.move_all_mc is False
    assert mm.move_all_sc is False
    assert mm.move_all_named_torsions is False

    for name, shape in (
        ("jumps", blocks),
        ("mcs", blocks),
        ("scs", blocks),
        ("named_torsions", blocks),
        ("mc", torsions),
        ("sc", torsions),
        ("named_torsion", torsions),
        ("jump_dof", (*blocks, n_movable_jump_dof_types)),
        ("atom_dof", (*blocks, pose.max_n_block_atoms, n_movable_bond_dof_types)),
    ):
        assert getattr(mm, f"move_{name}").shape == shape
        assert getattr(mm, f"move_{name}_mask").shape == shape


def test_movemap_construction_from_init(api, pose):
    mm = api.MoveMap(
        pose.n_poses,
        pose.max_n_blocks,
        pose.packed_block_types.max_n_torsions,
        pose.max_n_block_atoms,
        device=pose.device,
    )
    _assert_layout(mm, pose)


def test_movemap_construction_from_helper(mm, pose):
    _assert_layout(mm, pose)


@pytest.fixture(params=["mc", "sc", "named_torsion"])
def doftype(request):
    return request.param


def _check_selection(mm, field, setter, expected, *indices):
    """Check all entries of the original arrays, including unselected positions."""
    values = getattr(mm, "move_" + field)
    mask = getattr(mm, "move_" + field + "_mask")
    assert not to_numpy(values).any()
    assert not to_numpy(mask).any()
    # Use the same host indices for NumPy maps and device-backed tensor maps.
    if not isinstance(values, np.ndarray):
        runtime = get_runtime()
        indices = tuple(
            runtime.from_numpy(i, device="cpu") if isinstance(i, np.ndarray) else i
            for i in indices
        )
    setter(*indices)
    np.testing.assert_array_equal(to_numpy(values), expected, strict=True)
    np.testing.assert_array_equal(to_numpy(mask), expected, strict=True)


def _check_blocks(mm, doftype, expected, *indices):
    name = "named_torsions" if doftype == "named_torsion" else doftype + "_tors"
    setter = getattr(mm, f"set_move_all_{name}_for_blocks")
    _check_selection(mm, doftype + "s", setter, expected, *indices)


def _check_torsions(mm, doftype, expected, *indices):
    name = "named_torsion" if doftype == "named_torsion" else doftype + "_tor"
    setter = getattr(mm, f"set_move_{name}_for_blocks")
    _check_selection(mm, doftype, setter, expected, *indices)


def test_set_move_all_doftypes_for_block_by_integer(mm, doftype):
    expected = np.zeros((2, 6), bool)
    expected[1, 4] = True
    _check_blocks(mm, doftype, expected, 1, 4)


def test_set_move_all_doftypes_for_block_by_boolean_mask(mm, doftype):
    mask = np.zeros((2, 6), bool)
    mask[1, 4] = True
    _check_blocks(mm, doftype, mask, mask)


def test_set_move_all_doftypes_for_block_by_boolean_mask2(mm, doftype):
    mask = np.zeros((2, 6), bool)
    mask[0, 1:3] = mask[1, 2:4] = True
    _check_blocks(mm, doftype, mask, mask)


def test_set_move_all_doftypes_for_block_by_boolean_masks(mm, doftype):
    poses = np.array([False, True])
    blocks = np.array([False, True, True, True, False, False])
    _check_blocks(mm, doftype, poses[:, None] & blocks, poses, blocks)


def test_set_move_all_doftypes_for_block_by_index_tensors(mm, doftype):
    expected = np.zeros((2, 6), bool)
    expected[0, :4] = expected[1, 1:5] = True
    _check_blocks(mm, doftype, expected, *np.nonzero(expected))


def _single_torsion(mm, doftype):
    expected = np.zeros(mm.move_mc.shape, bool)
    expected[1, 4, 1] = True
    _check_torsions(mm, doftype, expected, 1, 4, 1)


def test_set_move_particular_doftypes_for_block_by_integer(mm, doftype):
    _single_torsion(mm, doftype)


def test_set_move_particular_doftypes_for_block_by_integer_jagged(jagged_mm, doftype):
    _single_torsion(jagged_mm, doftype)


def _masked_torsion(mm, doftype):
    mask = np.zeros(mm.move_mc.shape, bool)
    mask[1, 4, 3] = True
    _check_torsions(mm, doftype, mask, mask)


def test_set_move_particular_doftypes_for_block_by_boolean_mask(mm, doftype):
    _masked_torsion(mm, doftype)


def test_set_move_particular_doftypes_for_block_by_boolean_mask_jagged(
    jagged_mm, doftype
):
    _masked_torsion(jagged_mm, doftype)


def test_set_move_particular_doftypes_for_block_by_boolean_mask2(mm, doftype):
    mask = np.zeros(mm.move_mc.shape, bool)
    mask[0, 1:3, 4] = mask[1, 2:4, 2] = True
    _check_torsions(mm, doftype, mask, mask)


def test_set_move_particular_doftypes_for_block_by_index_tensors(mm, doftype):
    expected = np.zeros(mm.move_mc.shape, bool)
    expected[0, :4, 3] = expected[1, 1:5, 2] = True
    _check_torsions(mm, doftype, expected, *np.nonzero(expected))


def test_set_move_all_jump_dofs_for_jump_by_index(mm):
    expected = np.zeros((2, 6), bool)
    expected[1, 0] = True
    _check_selection(mm, "jumps", mm.set_move_all_jump_dofs_for_jump, expected, 1, 0)
    mm.set_move_all_jump_dofs_for_jump(1, 0, False)
    assert not mm.move_jumps[1, 0]
    assert mm.move_jumps_mask[1, 0]


def test_set_move_all_jump_dofs_for_root_jump_by_index(mm):
    expected = np.zeros((2, 6), bool)
    expected[0, 4] = True
    _check_selection(
        mm, "root_jumps", mm.set_move_all_jump_dofs_for_root_jump, expected, 0, 4
    )


def test_set_move_particular_jump_dofs_for_jump_by_index(mm):
    expected = np.zeros(mm.move_jump_dof.shape, bool)
    expected[1, 0, 0] = True
    _check_selection(mm, "jump_dof", mm.set_move_jump_dof_for_jumps, expected, 1, 0, 0)


def test_set_move_particular_jump_dofs_for_root_jump_by_index(mm):
    expected = np.zeros(mm.move_root_jump_dof.shape, bool)
    expected[1, 0, 0] = True
    _check_selection(
        mm, "root_jump_dof", mm.set_move_jump_dof_for_root_jumps, expected, 1, 0, 0
    )


def test_set_move_particular_atom_dofs(mm):
    expected = np.zeros(mm.move_atom_dof.shape, bool)
    expected[1, 0, 2, 3] = True
    _check_selection(
        mm, "atom_dof", mm.set_move_atom_dof_for_blocks, expected, 1, 0, 2, 3
    )


def test_set_move_particular_atom_dofs2(mm):
    mask = np.zeros((2, 6, mm.max_n_atoms_per_block, 4), bool)
    mask[1, 0, 2, 3] = True
    _check_selection(mm, "atom_dof", mm.set_move_atom_dof_for_blocks, mask, mask)
