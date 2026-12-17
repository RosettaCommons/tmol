"""Torch bindings for native scan planning and incomplete jump frames."""

import pytest
import torch

from tmol import EdgeType
from tmol.kinematics import NodeType
from tmol.kinematics._scan_ordering import (
    _annotate_block_type_with_gen_scan_path_segs,
    _annotate_packed_block_type_with_gen_scan_path_segs,
)
from tmol.kinematics.compiled._compiled_ops import (
    _calculate_ff_edge_delays,
    _forward_kin_op,
)
from tmol.tests.pose import internal_ubiquitin


def test_gen_seg_scan_paths_block_type_annotation_smoke(fresh_default_restype_set):
    bt_list = [bt for bt in fresh_default_restype_set.residue_types if bt.name == "LEU"]
    for bt in bt_list:
        _annotate_block_type_with_gen_scan_path_segs(bt)
        assert hasattr(bt, "gen_seg_scan_path_segs")


def _edge_delays(pose_stack, ff_edges):
    pbt = pose_stack.packed_block_types
    _annotate_packed_block_type_with_gen_scan_path_segs(pbt)
    pbt_gssps = pbt.gen_seg_scan_path_segs
    return _calculate_ff_edge_delays(
        pose_stack.block_coord_offset,
        pose_stack.block_type_ind,
        ff_edges,
        pbt_gssps.scan_path_seg_that_builds_output_conn,
        pbt_gssps.nodes_for_gen,
        pbt_gssps.scan_path_seg_starts,
        pose_stack.block_type_ind.cpu(),
        pose_stack.inter_residue_connections.to("cpu", torch.int32),
        pbt_gssps.scan_path_seg_that_builds_output_conn.cpu(),
        pbt.polymeric_conn_inds.to("cpu", torch.int32),
        pbt.n_conn.to("cpu", torch.int32),
    )


def test_calculate_ff_edge_delays_for_two_res_ubq(ubq_pdb, torch_device):
    pose = internal_ubiquitin(ubq_pdb, torch_device, 2)
    edges = torch.tensor(
        [[[EdgeType.polymer, 0, 1, 0], [EdgeType.root_jump, -1, 0, 0]]],
        dtype=torch.int32,
        device="cpu",
    )
    assert _edge_delays(pose, edges) is not None


def test_calculate_ff_edge_delays_for_6_res_ubq(ubq_pdb, ff_2ubq_6res_H):
    pose = internal_ubiquitin(ubq_pdb, torch.device("cpu"), 6)
    result = _edge_delays(pose, torch.from_numpy(ff_2ubq_6res_H[:1]))
    assert len(result) == 9 and all(item is not None for item in result)


def _check_edge_delays(pose, edges, **expected):
    result = _edge_delays(pose, torch.from_numpy(edges))
    for (name, values), actual in zip(expected.items(), result, strict=True):
        torch.testing.assert_close(
            torch.tensor(values, dtype=torch.int32, device="cpu"), actual, msg=name
        )


def test_calculate_ff_edge_delays_for_two_copies_of_6_res_ubq_H(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_H
):
    _check_edge_delays(
        stack_of_two_six_res_ubqs_no_term,
        ff_2ubq_6res_H,
        dfs_order_of_ff_edges=[[5, 2, 4, 3, 1, 0], [5, 4, 3, 2, 1, 0]],
        n_ff_edges=[6, 6],
        ff_edge_parent=[[5, 5, 5, 2, 2, -1], [2, 2, 5, 5, 5, -1]],
        first_ff_edge_for_block_cpu=[[0, 5, 1, 3, 2, 4], [0, 2, 1, 3, 5, 4]],
        pose_stack_ff_parent=[[1, -1, 1, 4, 1, 4], [1, 4, 1, 4, -1, 4]],
        max_gen_depth_of_ff_edge=[[4, 4, 5, 4, 4, 5], [4, 4, 5, 4, 4, 5]],
        first_child_of_ff_edge=[[-1, -1, 3, -1, -1, 2], [-1, -1, 0, -1, -1, 2]],
        delay_for_edge=[[1, 1, 0, 0, 1, 0], [0, 1, 0, 1, 1, 0]],
        toposort_index_for_edge=[6, 7, 1, 2, 8, 0, 5, 11, 4, 9, 10, 3],
    )


def test_calculate_ff_edge_delays_for_two_copies_of_6_res_ubq_U(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_U
):
    _check_edge_delays(
        stack_of_two_six_res_ubqs_no_term,
        ff_2ubq_6res_U,
        dfs_order_of_ff_edges=[[3, 1, 2, 0], [3, 2, 1, 0]],
        n_ff_edges=[4, 4],
        ff_edge_parent=[[3, 3, 1, -1], [1, 3, 3, -1]],
        first_ff_edge_for_block_cpu=[[0, 0, 3, 2, 2, 1], [0, 0, 1, 2, 2, 3]],
        pose_stack_ff_parent=[[1, 2, -1, 4, 5, 2], [1, 2, 5, 4, 5, -1]],
        max_gen_depth_of_ff_edge=[[4, 4, 4, 5], [4, 4, 4, 5]],
        first_child_of_ff_edge=[[-1, 2, -1, 0], [-1, 0, -1, 1]],
        delay_for_edge=[[0, 1, 1, 0], [0, 0, 1, 0]],
        toposort_index_for_edge=[1, 5, 6, 0, 4, 3, 7, 2],
    )


def test_calculate_ff_edge_delays_for_two_copies_of_6_res_ubq_K(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_K
):
    _check_edge_delays(
        stack_of_two_six_res_ubqs_no_term,
        ff_2ubq_6res_K,
        dfs_order_of_ff_edges=[[5, 3, 4, 2, 1, 0], [5, 3, 4, 2, 1, 0]],
        n_ff_edges=[6, 6],
        ff_edge_parent=[[5, 5, 5, 5, 3, -1], [5, 5, 5, 5, 3, -1]],
        first_ff_edge_for_block_cpu=[[0, 5, 1, 2, 3, 4], [4, 3, 2, 0, 5, 1]],
        pose_stack_ff_parent=[[1, -1, 1, 1, 1, 4], [1, 4, 4, 4, -1, 4]],
        max_gen_depth_of_ff_edge=[[4, 4, 4, 4, 4, 5], [4, 4, 4, 4, 4, 5]],
        first_child_of_ff_edge=[[-1, -1, -1, 4, -1, 0], [-1, -1, -1, 4, -1, 0]],
        delay_for_edge=[[0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0]],
        toposort_index_for_edge=[1, 4, 5, 6, 7, 0, 3, 8, 9, 10, 11, 2],
    )


def test_calculate_parent_block_conn_in_and_out_for_two_copies_of_6_res_ubq(
    stack_of_two_six_res_ubqs_no_term, torch_device, ff_2ubq_6res_H
):
    from tmol.kinematics.compiled._compiled_ops import (
        _get_block_parent_connectivity_from_toposort,
    )

    pose_stack = stack_of_two_six_res_ubqs_no_term
    pbt = pose_stack.packed_block_types
    ff_2ubq_6res_H = torch.from_numpy(ff_2ubq_6res_H)
    result = _edge_delays(pose_stack, ff_2ubq_6res_H)
    (
        dfs_order_of_ff_edges,
        n_ff_edges,
        ff_edge_parent,
        first_ff_edge_for_block,
        pose_stack_ff_parent,
        max_gen_depth_of_ff_edge,
        first_child_of_ff_edge,
        delay_for_edge,
        toposort_index_for_edge,
    ) = tuple(x.to(device=torch_device) for x in result)
    pose_stack_block_in_and_first_out = _get_block_parent_connectivity_from_toposort(
        pose_stack.block_type_ind,
        pose_stack.inter_residue_connections,
        pose_stack_ff_parent,
        dfs_order_of_ff_edges,
        n_ff_edges,
        ff_2ubq_6res_H.to(device=torch_device),
        first_ff_edge_for_block,
        first_child_of_ff_edge,
        delay_for_edge,
        toposort_index_for_edge,
        pbt.n_conn,
        pbt.polymeric_conn_inds,
    )
    gold_pose_stack_block_in_and_first_out = torch.tensor(
        [
            [[1, 3], [3, 2], [0, 3], [1, 3], [2, 0], [0, 3]],
            [[1, 3], [2, 0], [0, 3], [1, 3], [3, 2], [0, 3]],
        ],
        dtype=torch.int32,
    )
    torch.testing.assert_close(
        gold_pose_stack_block_in_and_first_out, pose_stack_block_in_and_first_out.cpu()
    )


def test_get_kfo_indices_for_atoms(ubq_pdb):
    from tmol.kinematics.compiled._compiled_ops import (
        _get_kfo_indices_for_atoms,
        _get_kfo_atom_parents,
        _get_children_op,
        _get_id_and_frame_xyz,
    )

    pose_stack = internal_ubiquitin(ubq_pdb, torch.device("cpu"), 2)
    pbt = pose_stack.packed_block_types
    _annotate_packed_block_type_with_gen_scan_path_segs(pbt)
    pbt_gssps = pbt.gen_seg_scan_path_segs
    block_kfo_offset, kfo_2_orig_mapping, atom_kfo_index = _get_kfo_indices_for_atoms(
        pose_stack.block_coord_offset,
        pose_stack.block_type_ind,
        pbt.n_atoms,
        pbt.atom_is_real,
    )
    fold_forest_parent = torch.tensor([[-1, 0]], dtype=torch.int32)
    # First block receives the root jump. Both exit through the upper connection.
    block_in_out = torch.tensor([[[3, 1], [0, 1]]], dtype=torch.int32)
    kfo_atom_parents, kfo_atom_grandparents = _get_kfo_atom_parents(
        pose_stack.block_type_ind,
        pose_stack.inter_residue_connections,
        fold_forest_parent,
        block_in_out,
        pbt_gssps.parents,
        kfo_2_orig_mapping,
        atom_kfo_index,
        pbt_gssps.jump_atom,
        pbt.n_conn,
        pbt.conn_atom,
    )

    n_children, child_list_span, child_list, is_atom_jump = _get_children_op(
        pose_stack.block_type_ind,
        block_in_out,
        kfo_2_orig_mapping,
        kfo_atom_parents,
        pbt.n_conn,
    )

    id, frame_x, frame_y, frame_z, keep_atom_fixed = _get_id_and_frame_xyz(
        pose_stack.coords.shape[1],
        pose_stack.block_coord_offset,
        kfo_2_orig_mapping,
        kfo_atom_parents,
        child_list_span,
        child_list,
        is_atom_jump,
    )


def _refold(kmd, kincoords):
    """Coordinates after inverse then forward kinematics over kmd's forest."""
    forest = kmd.forest
    raw_dofs = forest.inverse(kincoords)
    kinforest = torch.nn.Parameter(
        torch.stack(
            [
                t.to(torch.int32)
                for t in (
                    forest.id,
                    forest.doftype,
                    forest.parent,
                    forest.frame_x,
                    forest.frame_y,
                    forest.frame_z,
                )
            ],
            dim=1,
        ),
        requires_grad=False,
    )
    return _forward_kin_op(
        raw_dofs,
        kmd.scan_data_fw.nodes,
        kmd.scan_data_fw.scans,
        kmd.scan_data_fw.gens,
        kmd.scan_data_bw.nodes,
        kmd.scan_data_bw.scans,
        kmd.scan_data_bw.gens,
        kinforest,
    )


@pytest.mark.parametrize(
    "parent_list, jump_list",
    [
        ([0], [True]),
        ([0, 0], [True, True]),
        ([0, 0, 1], [True, True, False]),
        ([0, 0, 1], [True, True, True]),
        ([0, 0, 1, 2], [True, True, True, False]),
    ],
    ids=["root", "lone-atom", "two-atoms", "nested-jumps", "nested-two-atoms"],
)
def test_roundtrip_without_jump_stub(parent_list, jump_list, torch_device):
    """Jump stubs with fewer than three atoms still preserve all coordinates."""
    from types import SimpleNamespace

    from tmol.kinematics._datatypes import KinForest
    from tmol.kinematics._scan_ordering import KinForestScanOrdering
    from tmol.kinematics.compiled._compiled_ops import _get_id_and_frame_xyz

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device=torch_device)

    parents = ints(parent_list)
    jumps = torch.tensor(jump_list, dtype=torch.bool, device=torch_device)
    n_atoms = len(parent_list)
    children = [[] for _ in parent_list]
    for child, parent in enumerate(parent_list[1:], 1):
        children[parent].append(child)
    child_span = ints([0] + [len(row) for row in children]).cumsum(0).int()
    mapping = ints([[0, 0, atom - 1] for atom in range(n_atoms)])
    ids, x, y, z, _ = _get_id_and_frame_xyz(
        n_atoms - 1,
        ints([[0]]),
        mapping,
        parents,
        child_span,
        ints([child for row in children for child in row]),
        jumps,
    )
    doftype = torch.where(jumps, NodeType.jump, NodeType.bond).int()
    doftype[0] = NodeType.root
    forest = KinForest(
        id=ids, doftype=doftype, parent=parents, frame_x=x, frame_y=y, frame_z=z
    )
    scans = KinForestScanOrdering.for_kinforest(forest)
    kmd = SimpleNamespace(
        forest=forest,
        scan_data_fw=scans.forward_scan_paths,
        scan_data_bw=scans.backward_scan_paths,
    )
    coords = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 1.0, 2.0], [4.0, 2.0, 1.0], [5.0, 1.0, 3.0]],
        dtype=torch.float64,
        device=torch_device,
    )[:n_atoms]
    torch.testing.assert_close(_refold(kmd, coords), coords)
