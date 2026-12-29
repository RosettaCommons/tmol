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
_eq = np.testing.assert_array_equal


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
    p = pose
    b, nt = (p.n_poses, p.max_n_blocks), p.packed_block_types.max_n_torsions
    t = (*b, nt)
    mm = (
        api.MoveMap.from_pose_stack(p)
        if via_helper
        else api.MoveMap(*b, nt, p.max_n_block_atoms, device=p.device)
    )
    assert mm.max_n_atoms_per_block == p.max_n_block_atoms
    for f in ("jumps", "mc", "sc", "named_torsions"):
        assert getattr(mm, f"move_all_{f}") is False
    for name, shape in (
        *((k, b) for k in ("jumps", "mcs", "scs", "named_torsions")),
        *((k, t) for k in ("mc", "sc", "named_torsion")),
        ("jump_dof", (*b, n_movable_jump_dof_types)),
        ("atom_dof", (*b, p.max_n_block_atoms, n_movable_bond_dof_types)),
    ):
        assert getattr(mm, f"move_{name}").shape == shape
        assert getattr(mm, f"move_{name}_mask").shape == shape


def _check_selection(mm, field, setter, expected, *indices):
    """Check all entries of the original arrays, including unselected positions."""
    vals, mask = getattr(mm, "move_" + field), getattr(mm, "move_" + field + "_mask")
    assert not to_numpy(vals).any() and not to_numpy(mask).any()
    if not isinstance(vals, np.ndarray):
        rt = get_runtime()
        indices = tuple(
            rt.from_numpy(i, device="cpu") if isinstance(i, np.ndarray) else i
            for i in indices
        )
    setter(*indices)
    _eq(to_numpy(vals), expected, strict=True)
    _eq(to_numpy(mask), expected, strict=True)


def _check_block_mode(mm, field, setter_name, shape, mode):
    exp, z = np.zeros(shape, bool), len(shape) == 3
    if mode == "outer_masks":
        pm = np.array([False, True])
        bm = np.array([False, True, True, True, False, False])
        exp, args = pm[:, None] & bm, (pm, bm)
    elif mode == "int":
        idx = (1, 4, 1) if z else (1, 4)
        exp[idx], args = True, idx
    elif mode == "mask_single":
        exp[(1, 4, 3) if z else (1, 4)], args = True, (exp,)
    else:
        s0, s1 = (
            ((slice(1, 3), 4), (slice(2, 4), 2))
            if mode == "mask_ranges"
            else ((slice(None, 4), 3), (slice(1, 5), 2))
        )
        exp[(0, *s0) if z else (0, s0[0])] = True
        exp[(1, *s1) if z else (1, s1[0])] = True
        args = (exp,) if mode == "mask_ranges" else tuple(np.nonzero(exp))
    _check_selection(mm, field, getattr(mm, setter_name), exp, *args)


@pytest.mark.parametrize(
    "mode", ["int", "mask_single", "mask_ranges", "outer_masks", "indices"]
)
def test_set_move_all_doftypes_for_block(mm, doftype, mode):
    name = "named_torsions" if doftype == "named_torsion" else doftype + "_tors"
    fn = f"set_move_all_{name}_for_blocks"
    _check_block_mode(mm, doftype + "s", fn, (2, 6), mode)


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
    p = poses(api, device, jagged=jagged)
    shape = (p.n_poses, p.max_n_blocks, p.packed_block_types.max_n_torsions)
    name = "named_torsion" if doftype == "named_torsion" else doftype + "_tor"
    fn = f"set_move_{name}_for_blocks"
    _check_block_mode(api.MoveMap.from_pose_stack(p), doftype, fn, shape, mode)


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
        ("atom_dof", "set_move_atom_dof_for_blocks", "atom_dof", (1, 0, 2, 3), False),
        ("atom_dof", "set_move_atom_dof_for_blocks", "atom_dof", (1, 0, 2, 3), True),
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
    exp = np.zeros(shapes[shape_kind], bool)
    exp[idx] = True
    setter = getattr(mm, setter_name)
    _check_selection(mm, field, setter, exp, *((exp,) if as_mask else idx))
    if field == "jumps":
        setter(*idx, False)
        assert not mm.move_jumps[idx] and mm.move_jumps_mask[idx]


def _check_torsions_by_atom(backend, pose, edges, moves, count, expected):
    mask, atoms, _, _ = backend.minimizer_map(pose, edges, moves)
    assert mask.sum() == count
    offsets, types = to_numpy(pose.block_coord_offset), to_numpy(pose.block_type_ind)
    lengths = to_numpy(pose.n_res_per_pose)
    names = [[[] for _ in row] for row in types]
    for index in atoms[mask[:, BondDOFTypes.phi_c]]:
        i, atom = divmod(index, pose.max_n_pose_atoms)
        j = np.searchsorted(offsets[i, : lengths[i]], atom, side="right") - 1
        bt = pose.packed_block_types.active_block_types[types[i, j]]
        names[i][j].append(bt.atoms[atom - offsets[i, j]].name)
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
    exp = np.full((2, 6, 2), -1)
    exp[:, 0] = [(4, 1), (1, 1)]
    _eq(jumps, exp)
    _eq(roots, [[-1, 1, -1, -1, -1, -1], [-1, -1, -1, -1, 1, -1]])
    # Each pose has 14 chi, 14 backbone and six DOFs per movable jump.
    assert mask.sum() == 2 * (14 + 14 + 6 + 6 * move_root_jumps)
    off, types = to_numpy(pose.block_coord_offset), to_numpy(pose.block_type_ind)
    bts, stride = pose.packed_block_types.active_block_types, pose.max_n_pose_atoms
    for i, (jump, root) in enumerate(((4, 1), (1, 4))):
        for j, enabled in ((jump, True), (root, move_root_jumps)):
            ca = i * stride + off[i, j] + bts[types[i, j]].atom_to_idx["CA"]
            (node,) = np.flatnonzero(atoms == ca)
            _eq(mask[node, :6], enabled)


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
    ff = ff_3_jagged_ubq_465res_H
    for flag in flags:
        setattr(jagged_mm, flag, True)
    if expected is None:
        assert backend.minimizer_map(jagged_pose, ff, jagged_mm)[0].sum() == count
    else:
        _check_torsions_by_atom(backend, jagged_pose, ff, jagged_mm, count, expected)


def test_minimizermap_named_torsions_for_blocks(backend, api, pose, mm, ff_2ubq_6res_H):
    mm.set_move_all_named_torsions_for_blocks(0, 2, True)
    mask_named, *_ = backend.minimizer_map(pose, ff_2ubq_6res_H, mm)
    assert mask_named.sum() > 0
    mm_mc_sc = api.MoveMap.from_pose_stack(pose)
    mm_mc_sc.set_move_all_mc_tors_for_blocks(0, 2, True)
    mm_mc_sc.set_move_all_sc_tors_for_blocks(0, 2, True)
    _eq(mask_named, backend.minimizer_map(pose, ff_2ubq_6res_H, mm_mc_sc)[0])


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
    mm = api.MoveMap.from_pose_stack(pose)
    mm.set_move_atom_dof_for_blocks(0, 2, slice(None), BondDOFTypes.phi_c, True)
    mask, atoms, _, _ = backend.minimizer_map(pose, ff_2ubq_6res_H[:1], mm)
    off, types = to_numpy(pose.block_coord_offset)[0], to_numpy(pose.block_type_ind)[0]
    b2, b3 = (pose.packed_block_types.active_block_types[types[j]] for j in (2, 3))
    s2, s3, n2, n3 = int(off[2]), int(off[3]), len(b2.atoms), len(b3.atoms)
    assert n2 == 19 and pose.max_n_block_atoms > n2 and mask.sum() == n2
    _eq(np.sort(atoms[mask[:, BondDOFTypes.phi_c]]), np.arange(s2, s2 + n2))
    b3_nodes = (atoms >= s3) & (atoms < s3 + n3)
    assert b3_nodes.sum() == n3 and not mask[b3_nodes].any()
