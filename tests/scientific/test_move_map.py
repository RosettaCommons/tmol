"""Movement flags and their explicit override masks on both frontends."""

from functools import cache

import numpy as np
import pytest

from tests.data import data_path
from tmol_core.kinematics import (
    BondDOFTypes,
    n_movable_bond_dof_types,
    n_movable_jump_dof_types,
)
from tmol_core.runtime import get_runtime, to_numpy

# Chi torsions for the internal QIFVKT fragment.
_QIFVKT = ["CB CG CD", "CB CG1", "CB CG", "CB", "CB CG CD CE", "CB OG1"]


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
def jagged_pose(poses, api, device):
    return poses(api, device, jagged=True)


@pytest.fixture
def jagged_mm(api, jagged_pose):
    return api.MoveMap.from_pose_stack(jagged_pose)


@pytest.fixture(params=["mc", "sc", "named_torsion"])
def doftype(request):
    return request.param


@pytest.mark.parametrize("via_helper", [False, True])
def test_movemap_construction_layout(api, pose, via_helper):
    mm = (
        api.MoveMap.from_pose_stack(pose)
        if via_helper
        else api.MoveMap(
            pose.n_poses,
            pose.max_n_blocks,
            pose.packed_block_types.max_n_torsions,
            pose.max_n_block_atoms,
            device=pose.device,
        )
    )
    blocks = (pose.n_poses, pose.max_n_blocks)
    torsions = (*blocks, pose.packed_block_types.max_n_torsions)
    assert mm.max_n_atoms_per_block == pose.max_n_block_atoms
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


@pytest.mark.parametrize(
    "mode", ["int", "mask_single", "mask_ranges", "outer_masks", "indices"]
)
def test_set_move_all_doftypes_for_block(mm, doftype, mode):
    expected = np.zeros((2, 6), bool)
    if mode == "int":
        expected[1, 4] = True
        args = (1, 4)
    elif mode == "mask_single":
        expected[1, 4] = True
        args = (expected,)
    elif mode == "mask_ranges":
        expected[0, 1:3] = expected[1, 2:4] = True
        args = (expected,)
    elif mode == "outer_masks":
        poses_mask = np.array([False, True])
        blocks_mask = np.array([False, True, True, True, False, False])
        expected = poses_mask[:, None] & blocks_mask
        args = (poses_mask, blocks_mask)
    else:
        expected[0, :4] = expected[1, 1:5] = True
        args = tuple(np.nonzero(expected))
    name = "named_torsions" if doftype == "named_torsion" else doftype + "_tors"
    _check_selection(
        mm,
        doftype + "s",
        getattr(mm, f"set_move_all_{name}_for_blocks"),
        expected,
        *args,
    )


@pytest.mark.parametrize(
    ("jagged", "mode"),
    [
        (False, "int"),
        (True, "int"),
        (False, "mask_single"),
        (True, "mask_single"),
        (False, "mask_ranges"),
        (False, "indices"),
    ],
)
def test_set_move_particular_doftypes_for_block(
    api, poses, device, doftype, jagged, mode
):
    target_pose = poses(api, device, jagged=jagged)
    target_mm = api.MoveMap.from_pose_stack(target_pose)
    expected = np.zeros(
        (
            target_pose.n_poses,
            target_pose.max_n_blocks,
            target_pose.packed_block_types.max_n_torsions,
        ),
        bool,
    )
    if mode == "int":
        expected[1, 4, 1] = True
        args = (1, 4, 1)
    elif mode == "mask_single":
        expected[1, 4, 3] = True
        args = (expected,)
    elif mode == "mask_ranges":
        expected[0, 1:3, 4] = expected[1, 2:4, 2] = True
        args = (expected,)
    else:
        expected[0, :4, 3] = expected[1, 1:5, 2] = True
        args = tuple(np.nonzero(expected))
    name = "named_torsion" if doftype == "named_torsion" else doftype + "_tor"
    _check_selection(
        target_mm,
        doftype,
        getattr(target_mm, f"set_move_{name}_for_blocks"),
        expected,
        *args,
    )


@pytest.mark.parametrize(
    ("field", "setter_name", "shape_kind", "idx", "as_mask"),
    [
        ("jumps", "set_move_all_jump_dofs_for_jump", "blocks", (1, 0), False),
        ("root_jumps", "set_move_all_jump_dofs_for_root_jump", "blocks", (0, 4), False),
        ("jump_dof", "set_move_jump_dof_for_jumps", "jump_dof", (1, 0, 0), False),
        (
            "root_jump_dof",
            "set_move_jump_dof_for_root_jumps",
            "jump_dof",
            (1, 0, 0),
            False,
        ),
        (
            "atom_dof",
            "set_move_atom_dof_for_blocks",
            "atom_dof",
            (1, 0, 2, 3),
            False,
        ),
        (
            "atom_dof",
            "set_move_atom_dof_for_blocks",
            "atom_dof",
            (1, 0, 2, 3),
            True,
        ),
    ],
)
def test_set_move_jump_and_atom_dofs(
    pose, mm, field, setter_name, shape_kind, idx, as_mask
):
    shapes = {
        "blocks": (2, 6),
        "jump_dof": (2, 6, n_movable_jump_dof_types),
        "atom_dof": (2, 6, pose.max_n_block_atoms, n_movable_bond_dof_types),
    }
    expected = np.zeros(shapes[shape_kind], bool)
    expected[idx] = True
    setter = getattr(mm, setter_name)
    _check_selection(mm, field, setter, expected, *((expected,) if as_mask else idx))
    if field == "jumps":
        setter(*idx, False)
        assert not mm.move_jumps[idx]
        assert mm.move_jumps_mask[idx]


def _check_torsions_by_atom(backend, pose, edges, moves, count, expected):
    mask, atoms, _, _ = backend.minimizer_map(pose, edges, moves)
    assert mask.sum() == count
    offsets = to_numpy(pose.block_coord_offset)
    types = to_numpy(pose.block_type_ind)
    lengths = to_numpy(pose.n_res_per_pose)
    names = [[[] for _ in row] for row in types]
    for index in atoms[mask[:, BondDOFTypes.phi_c]]:
        i, atom = divmod(index, pose.max_n_pose_atoms)
        j = np.searchsorted(offsets[i, : lengths[i]], atom, side="right") - 1
        block = pose.packed_block_types.active_block_types[types[i, j]]
        names[i][j].append(block.atoms[atom - offsets[i, j]].name)
    assert [[" ".join(block) for block in row] for row in names] == expected


@pytest.mark.parametrize(
    ("flag", "count", "expected"),
    [
        ("move_all_sc", 28, [_QIFVKT] * 2),
        # Of 18 torsions per copy, lose the last omega, two jumps and the cutpoint.
        ("move_all_mc", 28, [["N CA C", "C", "N CA C"] * 2] * 2),
    ],
)
def test_minimizermap_2_sixres_ubq_torsions(
    backend, pose, mm, ff_2ubq_6res_H, flag, count, expected
):
    setattr(mm, flag, True)
    _check_torsions_by_atom(backend, pose, ff_2ubq_6res_H, mm, count, expected)


@pytest.mark.parametrize("move_root_jumps", [False, True])
def test_minimizermap_2_sixres_ubq_jumps(
    backend, pose, mm, ff_2ubq_6res_H, move_root_jumps
):
    mm.move_all_jumps = mm.move_all_named_torsions = True
    mm.move_all_root_jumps = move_root_jumps
    mask, atoms, jumps, roots = backend.minimizer_map(pose, ff_2ubq_6res_H, mm)
    expected = np.full((2, 6, 2), -1)
    expected[:, 0] = [(4, 1), (1, 1)]
    np.testing.assert_array_equal(jumps, expected)
    np.testing.assert_array_equal(
        roots, [[-1, 1, -1, -1, -1, -1], [-1, -1, -1, -1, 1, -1]]
    )
    # Each pose has 14 chi, 14 backbone and six DOFs per movable jump.
    assert mask.sum() == 2 * (14 + 14 + 6 + 6 * move_root_jumps)
    offsets = to_numpy(pose.block_coord_offset)
    types = to_numpy(pose.block_type_ind)
    for i, (jump, root) in enumerate(((4, 1), (1, 4))):
        for j, enabled in ((jump, True), (root, move_root_jumps)):
            block = pose.packed_block_types.active_block_types[types[i, j]]
            ca = i * pose.max_n_pose_atoms + offsets[i, j] + block.atom_to_idx["CA"]
            (node,) = np.flatnonzero(atoms == ca)
            np.testing.assert_array_equal(mask[node, :6], enabled)


@pytest.mark.parametrize(
    ("flags", "count", "expected"),
    [
        (("move_all_jumps", "move_all_named_torsions"), 27 + 36 + 6 * 3, None),
        (("move_all_named_torsions",), 27 + 36, None),
        (
            ("move_all_sc",),
            36,
            [["CB CG SD", *_QIFVKT[:5]][:n] + [""] * (6 - n) for n in (4, 6, 5)],
        ),
        (
            ("move_all_mc",),
            27,
            [
                ["CA C", "C", "N CA C", "", "", ""],
                ["CA C", "C", "N CA C", "N CA C", "C", "N CA"],
                ["CA C", "C", "N CA C", "N CA C", "", ""],
            ],
        ),
    ],
)
def test_minimizermap_jagged_465_ubq(
    backend, jagged_pose, jagged_mm, ff_3_jagged_ubq_465res_H, flags, count, expected
):
    for flag in flags:
        setattr(jagged_mm, flag, True)
    if expected is None:
        mask, *_ = backend.minimizer_map(
            jagged_pose, ff_3_jagged_ubq_465res_H, jagged_mm
        )
        assert mask.sum() == count
    else:
        _check_torsions_by_atom(
            backend, jagged_pose, ff_3_jagged_ubq_465res_H, jagged_mm, count, expected
        )


def test_minimizermap_named_torsions_for_blocks(backend, api, pose, mm, ff_2ubq_6res_H):
    mm.set_move_all_named_torsions_for_blocks(0, 2, True)
    mask_named, *_ = backend.minimizer_map(pose, ff_2ubq_6res_H, mm)
    assert mask_named.sum() > 0

    mm_mc_sc = api.MoveMap.from_pose_stack(pose)
    mm_mc_sc.set_move_all_mc_tors_for_blocks(0, 2, True)
    mm_mc_sc.set_move_all_sc_tors_for_blocks(0, 2, True)
    mask_mc_sc, *_ = backend.minimizer_map(pose, ff_2ubq_6res_H, mm_mc_sc)
    np.testing.assert_array_equal(mask_named, mask_mc_sc)


def test_minimizermap_atom_dof_slice_respects_block_atom_count(
    backend, api, device, ff_2ubq_6res_H
):
    pose = api.pose_stack_from_file(
        data_path("pdb", "1ubq.pdb"),
        residue_start=0,
        residue_end=6,
        device=device,
        optimize_hydrogens=False,
    )
    edges = ff_2ubq_6res_H[:1]
    mm = api.MoveMap.from_pose_stack(pose)
    mm.set_move_atom_dof_for_blocks(0, 2, slice(None), BondDOFTypes.phi_c, True)
    mask, atoms, _, _ = backend.minimizer_map(pose, edges, mm)

    offsets = to_numpy(pose.block_coord_offset)
    types = to_numpy(pose.block_type_ind)
    block2 = pose.packed_block_types.active_block_types[types[0, 2]]
    block3 = pose.packed_block_types.active_block_types[types[0, 3]]
    b2_start = int(offsets[0, 2])
    b2_stop = b2_start + len(block2.atoms)
    b3_start = int(offsets[0, 3])
    b3_stop = b3_start + len(block3.atoms)
    assert len(block2.atoms) == 19
    assert pose.max_n_block_atoms > len(block2.atoms)

    enabled = np.sort(atoms[mask[:, BondDOFTypes.phi_c]])
    np.testing.assert_array_equal(enabled, np.arange(b2_start, b2_stop))
    assert mask.sum() == len(block2.atoms)
    b3_nodes = (atoms >= b3_start) & (atoms < b3_stop)
    assert b3_nodes.sum() == len(block3.atoms)
    assert not mask[b3_nodes].any()
