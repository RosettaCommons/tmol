import torch

from tmol import MoveMap, PoseStack
from tmol.kinematics._move_map import MinimizerMap
from tmol.kinematics._datatypes import KinematicModuleData
from tmol.kinematics._scan_ordering import _construct_kin_module_data_for_pose


def kinatom_to_atom_name(
    pose_stack: PoseStack, kmd: KinematicModuleData, kin_atom: int
):
    pose_atom = kmd.forest.id[kin_atom]

    pose = pose_atom // pose_stack.max_n_pose_atoms
    pose_atom = pose_atom % pose_stack.max_n_pose_atoms

    nz_lt_offset = torch.nonzero(pose_stack.block_coord_offset[pose] > pose_atom)
    block = (
        nz_lt_offset[0].item() - 1
        if nz_lt_offset.shape[0] > 0
        else pose_stack.n_res_per_pose[pose] - 1
    )

    block_type = pose_stack.block_type_ind[pose, block]
    block_name = pose_stack.packed_block_types.active_block_types[block_type].name
    atom_name = (
        pose_stack.packed_block_types.active_block_types[block_type]
        .atoms[pose_atom - pose_stack.block_coord_offset[pose, block]]
        .name
    )
    return pose, block, block_name, atom_name


def enabled_phi_dof_atoms_from_minimizer_map(pose_stack, kmd, minmap):
    n_poses = pose_stack.n_poses
    max_n_blocks = pose_stack.max_n_blocks
    enabled_dof_atoms = [
        [list() for _2 in range(max_n_blocks)] for _1 in range(n_poses)
    ]
    for i in range(minmap.dof_mask.shape[0]):
        if minmap.dof_mask[i, 3]:
            pose, block, _, atom_name = kinatom_to_atom_name(pose_stack, kmd, i)
            enabled_dof_atoms[pose][block].append(atom_name)
    return enabled_dof_atoms


def test_minimizermap_construction_2_sixres_ubq_just_sc(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_H
):
    pose_stack = stack_of_two_six_res_ubqs_no_term
    ff_edges_cpu = torch.tensor(ff_2ubq_6res_H)

    kmd = _construct_kin_module_data_for_pose(pose_stack, ff_edges_cpu)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_sc = True
    minmap = MinimizerMap(pose_stack, kmd, mm)
    assert minmap is not None

    # 14 chi, 3Q+2I+2F+1V+4K+2T
    assert torch.sum(minmap.dof_mask) == 28

    enabled_dof_atoms = enabled_phi_dof_atoms_from_minimizer_map(
        pose_stack, kmd, minmap
    )

    dof_atoms_gold = [
        [
            ["CB", "CG", "CD"],
            ["CB", "CG1"],
            ["CB", "CG"],
            ["CB"],
            ["CB", "CG", "CD", "CE"],
            ["CB", "OG1"],
        ],
        [
            ["CB", "CG", "CD"],
            ["CB", "CG1"],
            ["CB", "CG"],
            ["CB"],
            ["CB", "CG", "CD", "CE"],
            ["CB", "OG1"],
        ],
    ]

    assert enabled_dof_atoms == dof_atoms_gold


def test_minimizermap_construction_2_sixres_ubq_just_bb(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_H
):
    pose_stack = stack_of_two_six_res_ubqs_no_term
    ff_edges_cpu = torch.tensor(ff_2ubq_6res_H)

    kmd = _construct_kin_module_data_for_pose(pose_stack, ff_edges_cpu)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_mc = True
    minmap = MinimizerMap(pose_stack, kmd, mm)
    assert minmap is not None

    # 3*6 backbone torsions, including the n- and c-term phi and psi dihedrals that extend
    # to the next (but absent) residues, since we have the no-termini versions here,
    # but not the omega dihedral on the c-term that would live on the N atom of i+1,
    # but also discounting the jump from the root to the first residue that disables
    # one backbone dihedral and the non-root jump also disables a second backbone
    # dihedral, but also discounting the backbone dihedral between residue 2 and 3
    # that is "destroyed" by the cutpoint (because residue 2 is N->C and residue 3
    # is C->N, and so the phi_c on residue 3's N atom looks like residue 2's omega
    # in the N->C direction and it looks like residue 3's phi in the C->N direction)
    # therefore 2*(3*6 - 1 - 2 - 1) == 28
    assert torch.sum(minmap.dof_mask) == 28

    enabled_dof_atoms = [[list() for _2 in range(6)] for _1 in range(2)]
    for i in range(minmap.dof_mask.shape[0]):
        if minmap.dof_mask[i, 3]:
            pose, block, _, atom_name = kinatom_to_atom_name(pose_stack, kmd, i)
            enabled_dof_atoms[pose][block].append(atom_name)

    dof_atoms_gold = [
        [
            ["N", "CA", "C"],
            ["C"],
            ["N", "CA", "C"],
            ["N", "CA", "C"],
            ["C"],
            ["N", "CA", "C"],
        ],
        [
            ["N", "CA", "C"],
            ["C"],
            ["N", "CA", "C"],
            ["N", "CA", "C"],
            ["C"],
            ["N", "CA", "C"],
        ],
    ]

    assert enabled_dof_atoms == dof_atoms_gold


def test_minimizermap_construction_2_sixres_ubq(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_H
):
    pose_stack = stack_of_two_six_res_ubqs_no_term
    ff_edges_cpu = torch.tensor(ff_2ubq_6res_H)

    kmd = _construct_kin_module_data_for_pose(pose_stack, ff_edges_cpu)
    gold_pose_stack_atom_for_jump = torch.tensor(
        [
            [[4, 1], [-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]],
            [[1, 1], [-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]],
        ],
        dtype=torch.int32,
        device=pose_stack.device,
    )
    gold_pose_stack_atom_for_root_jump = torch.tensor(
        [[-1, 1, -1, -1, -1, -1], [-1, -1, -1, -1, 1, -1]],
        dtype=torch.int32,
        device=pose_stack.device,
    )
    assert torch.all(kmd.pose_stack_atom_for_jump == gold_pose_stack_atom_for_jump)
    assert torch.all(
        kmd.pose_stack_atom_for_root_jump == gold_pose_stack_atom_for_root_jump
    )

    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True
    minmap = MinimizerMap(pose_stack, kmd, mm)
    assert minmap is not None

    # 14 chi, 3Q+2I+2F+1V+4K+2T
    # 14 bb = 6*3 - 4
    # where the -4 is because two jumps will disable two phi_c dofs
    # 6 jump DOFs
    # enabled_dof_atoms = enabled_phi_dof_atoms_from_minimizer_map(pose_stack, kmd, minmap)
    # for i in range(2):
    #     for j in range(6):
    #         print(f"enabled_dof_atoms[{i}][{j}]", enabled_dof_atoms[i][j])

    pbt = pose_stack.packed_block_types
    jump_0_atom = (
        pose_stack.block_coord_offset[0, 4]
        + pbt.active_block_types[pose_stack.block_type_ind64[0, 4]].atom_to_idx["CA"]
    )
    root_jump_1_atom = (
        pose_stack.block_coord_offset[0, 1]
        + pbt.active_block_types[pose_stack.block_type_ind64[0, 1]].atom_to_idx["CA"]
    )
    jump_0_kinatom = torch.nonzero(kmd.forest.id == jump_0_atom)
    root_jump_1_kinatom = torch.nonzero(kmd.forest.id == root_jump_1_atom)
    assert torch.sum(minmap.dof_mask[jump_0_kinatom, :6]) == 6
    assert torch.sum(minmap.dof_mask[root_jump_1_kinatom, :6]) == 0

    assert torch.sum(minmap.dof_mask) == 2 * (14 + 14 + 6)


def test_minimizermap_construction_2_sixres_ubq_root_jump_min(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_H
):
    pose_stack = stack_of_two_six_res_ubqs_no_term
    ff_edges_cpu = torch.from_numpy(ff_2ubq_6res_H).to(torch.int32)

    kmd = _construct_kin_module_data_for_pose(pose_stack, ff_edges_cpu)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_root_jumps = True
    mm.move_all_named_torsions = True
    minmap = MinimizerMap(pose_stack, kmd, mm)
    assert minmap is not None

    # 14 chi, 3Q+2I+2F+1V+4K+2T
    # 14 bb = 6*3 - 4
    # where the -4 is because two jumps will disable two phi_c dofs
    # 6 jump DOFs
    # 6 root jump DOFs
    assert torch.sum(minmap.dof_mask) == 2 * (14 + 14 + 6 + 6)

    pbt = pose_stack.packed_block_types
    jump_0_atom = (
        pose_stack.block_coord_offset[0, 4]
        + pbt.active_block_types[pose_stack.block_type_ind64[0, 4]].atom_to_idx["CA"]
    )
    root_jump_1_atom = (
        pose_stack.block_coord_offset[0, 1]
        + pbt.active_block_types[pose_stack.block_type_ind64[0, 1]].atom_to_idx["CA"]
    )
    jump_0_kinatom = torch.nonzero(kmd.forest.id == jump_0_atom)
    root_jump_1_kinatom = torch.nonzero(kmd.forest.id == root_jump_1_atom)
    assert torch.sum(minmap.dof_mask[jump_0_kinatom, :6]) == 6
    assert torch.sum(minmap.dof_mask[root_jump_1_kinatom, :6]) == 6


def test_minimizermap_construction_jagged_465_ubq(
    jagged_stack_of_465_res_ubqs, ff_3_jagged_ubq_465res_H
):
    pose_stack = jagged_stack_of_465_res_ubqs
    ff_edges_cpu = torch.tensor(ff_3_jagged_ubq_465res_H)

    kmd = _construct_kin_module_data_for_pose(pose_stack, ff_edges_cpu)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True
    minmap = MinimizerMap(pose_stack, kmd, mm)
    assert minmap is not None
    assert torch.sum(minmap.dof_mask) == 27 + 36 + 6 * 3


def test_minimizermap_construction_jagged_465_ubq_just_sc(
    jagged_stack_of_465_res_ubqs, ff_3_jagged_ubq_465res_H
):
    pose_stack = jagged_stack_of_465_res_ubqs
    ff_edges_cpu = torch.tensor(ff_3_jagged_ubq_465res_H)

    kmd = _construct_kin_module_data_for_pose(pose_stack, ff_edges_cpu)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_sc = True
    minmap = MinimizerMap(pose_stack, kmd, mm)
    assert minmap is not None
    assert torch.sum(minmap.dof_mask) == 36

    enabled_dof_atoms = [[list() for _2 in range(6)] for _1 in range(3)]
    for i in range(minmap.dof_mask.shape[0]):
        if minmap.dof_mask[i, 3]:
            pose, block, _, atom_name = kinatom_to_atom_name(pose_stack, kmd, i)
            enabled_dof_atoms[pose][block].append(atom_name)

    dof_atoms_gold = [
        [
            ["CB", "CG", "SD"],
            ["CB", "CG", "CD"],
            ["CB", "CG1"],
            ["CB", "CG"],
            [],
            [],
        ],
        [
            ["CB", "CG", "SD"],
            ["CB", "CG", "CD"],
            ["CB", "CG1"],
            ["CB", "CG"],
            ["CB"],
            ["CB", "CG", "CD", "CE"],
        ],
        [
            ["CB", "CG", "SD"],
            ["CB", "CG", "CD"],
            ["CB", "CG1"],
            ["CB", "CG"],
            ["CB"],
            [],
        ],
    ]

    assert enabled_dof_atoms == dof_atoms_gold


def test_minimizermap_construction_jagged_465_ubq_just_mc(
    jagged_stack_of_465_res_ubqs, ff_3_jagged_ubq_465res_H
):
    pose_stack = jagged_stack_of_465_res_ubqs
    ff_edges_cpu = torch.tensor(ff_3_jagged_ubq_465res_H)

    kmd = _construct_kin_module_data_for_pose(pose_stack, ff_edges_cpu)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_mc = True
    minmap = MinimizerMap(pose_stack, kmd, mm)
    assert minmap is not None
    assert torch.sum(minmap.dof_mask) == 27

    enabled_dof_atoms = [[list() for _2 in range(6)] for _1 in range(3)]
    for i in range(minmap.dof_mask.shape[0]):
        if minmap.dof_mask[i, 3]:
            pose, block, _, atom_name = kinatom_to_atom_name(pose_stack, kmd, i)
            enabled_dof_atoms[pose][block].append(atom_name)

    dof_atoms_gold = [
        [  # 6
            ["CA", "C"],
            ["C"],
            ["N", "CA", "C"],
            [],
            [],
            [],
        ],
        [  # 12
            ["CA", "C"],
            ["C"],
            ["N", "CA", "C"],
            ["N", "CA", "C"],
            ["C"],
            ["N", "CA"],
        ],
        [  # 9
            ["CA", "C"],
            ["C"],
            ["N", "CA", "C"],
            ["N", "CA", "C"],
            [],
            [],
        ],
    ]

    assert enabled_dof_atoms == dof_atoms_gold


def test_minimizermap_construction_jagged_465_ubq_named_dofs(
    jagged_stack_of_465_res_ubqs, ff_3_jagged_ubq_465res_H
):
    pose_stack = jagged_stack_of_465_res_ubqs
    ff_edges_cpu = torch.tensor(ff_3_jagged_ubq_465res_H)

    kmd = _construct_kin_module_data_for_pose(pose_stack, ff_edges_cpu)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_named_torsions = True
    minmap = MinimizerMap(pose_stack, kmd, mm)
    assert minmap is not None
    assert torch.sum(minmap.dof_mask) == 27 + 36
