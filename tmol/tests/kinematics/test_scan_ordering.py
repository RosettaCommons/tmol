"""Torch bindings for native scan planning and incomplete jump frames."""

import pytest
import torch

from tmol import EdgeType
from tmol.kinematics import NodeType
from tmol.kinematics._kinematics import (
    _annotate_block_type_with_gen_scan_path_segs,
    _annotate_packed_block_type_with_gen_scan_path_segs,
)
from tmol.kinematics.compiled._compiled_ops import (
    _calculate_ff_edge_delays,
    _forward_kin_op,
)
from tmol.tests.pose import internal_ubiquitin

_DELAY_FIELDS = (
    "dfs_order_of_ff_edges n_ff_edges ff_edge_parent first_ff_edge_for_block_cpu "
    "pose_stack_ff_parent max_gen_depth_of_ff_edge first_child_of_ff_edge "
    "delay_for_edge toposort_index_for_edge"
).split()


def test_gen_seg_scan_paths_block_type_annotation_smoke(fresh_default_restype_set):
    for bt in fresh_default_restype_set.residue_types:
        if bt.name == "LEU":
            _annotate_block_type_with_gen_scan_path_segs(bt)
            assert hasattr(bt, "gen_seg_scan_path_segs")


def _edge_delays(p, ff_edges):
    pbt = p.packed_block_types
    _annotate_packed_block_type_with_gen_scan_path_segs(pbt)
    g = pbt.gen_seg_scan_path_segs
    seg = g.scan_path_seg_that_builds_output_conn
    ic, pc, nc = (
        t.to("cpu", torch.int32)
        for t in (p.inter_residue_connections, pbt.polymeric_conn_inds, pbt.n_conn)
    )
    args = (
        p.block_coord_offset,
        p.block_type_ind,
        ff_edges,
        seg,
        g.nodes_for_gen,
        g.scan_path_seg_starts,
        p.block_type_ind.cpu(),
        ic,
        seg.cpu(),
        pc,
        nc,
    )
    return _calculate_ff_edge_delays(*args)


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
    res = _edge_delays(pose, torch.from_numpy(ff_2ubq_6res_H[:1]))
    assert len(res) == 9 and all(item is not None for item in res)


def _check_edge_delays(pose, edges, *expected):
    res = _edge_delays(pose, torch.from_numpy(edges))
    for name, vals, act in zip(_DELAY_FIELDS, expected, res, strict=True):
        torch.testing.assert_close(
            torch.tensor(vals, dtype=torch.int32, device="cpu"), act, msg=name
        )


def test_calculate_ff_edge_delays_for_two_copies_of_6_res_ubq_H(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_H
):
    _check_edge_delays(
        stack_of_two_six_res_ubqs_no_term,
        ff_2ubq_6res_H,
        [[5, 2, 4, 3, 1, 0], [5, 4, 3, 2, 1, 0]],
        [6, 6],
        [[5, 5, 5, 2, 2, -1], [2, 2, 5, 5, 5, -1]],
        [[0, 5, 1, 3, 2, 4], [0, 2, 1, 3, 5, 4]],
        [[1, -1, 1, 4, 1, 4], [1, 4, 1, 4, -1, 4]],
        [[4, 4, 5, 4, 4, 5], [4, 4, 5, 4, 4, 5]],
        [[-1, -1, 3, -1, -1, 2], [-1, -1, 0, -1, -1, 2]],
        [[1, 1, 0, 0, 1, 0], [0, 1, 0, 1, 1, 0]],
        [6, 7, 1, 2, 8, 0, 5, 11, 4, 9, 10, 3],
    )


def test_calculate_ff_edge_delays_for_two_copies_of_6_res_ubq_U(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_U
):
    _check_edge_delays(
        stack_of_two_six_res_ubqs_no_term,
        ff_2ubq_6res_U,
        [[3, 1, 2, 0], [3, 2, 1, 0]],
        [4, 4],
        [[3, 3, 1, -1], [1, 3, 3, -1]],
        [[0, 0, 3, 2, 2, 1], [0, 0, 1, 2, 2, 3]],
        [[1, 2, -1, 4, 5, 2], [1, 2, 5, 4, 5, -1]],
        [[4, 4, 4, 5], [4, 4, 4, 5]],
        [[-1, 2, -1, 0], [-1, 0, -1, 1]],
        [[0, 1, 1, 0], [0, 0, 1, 0]],
        [1, 5, 6, 0, 4, 3, 7, 2],
    )


def test_calculate_ff_edge_delays_for_two_copies_of_6_res_ubq_K(
    stack_of_two_six_res_ubqs_no_term, ff_2ubq_6res_K
):
    _check_edge_delays(
        stack_of_two_six_res_ubqs_no_term,
        ff_2ubq_6res_K,
        [[5, 3, 4, 2, 1, 0], [5, 3, 4, 2, 1, 0]],
        [6, 6],
        [[5, 5, 5, 5, 3, -1], [5, 5, 5, 5, 3, -1]],
        [[0, 5, 1, 2, 3, 4], [4, 3, 2, 0, 5, 1]],
        [[1, -1, 1, 1, 1, 4], [1, 4, 4, 4, -1, 4]],
        [[4, 4, 4, 4, 4, 5], [4, 4, 4, 4, 4, 5]],
        [[-1, -1, -1, 4, -1, 0], [-1, -1, -1, 4, -1, 0]],
        [[0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0]],
        [1, 4, 5, 6, 7, 0, 3, 8, 9, 10, 11, 2],
    )


def test_calculate_parent_block_conn_in_and_out_for_two_copies_of_6_res_ubq(
    stack_of_two_six_res_ubqs_no_term, torch_device, ff_2ubq_6res_H
):
    from tmol.kinematics.compiled._compiled_ops import (
        _get_block_parent_connectivity_from_toposort as get_conn,
    )

    p, dev = stack_of_two_six_res_ubqs_no_term, torch_device
    pbt, edges = p.packed_block_types, torch.from_numpy(ff_2ubq_6res_H)
    dfs, n_ff, _, first_b, ff_par, _, first_c, delay, topo = (
        x.to(device=dev) for x in _edge_delays(p, edges)
    )
    act = get_conn(
        p.block_type_ind,
        p.inter_residue_connections,
        ff_par,
        dfs,
        n_ff,
        edges.to(device=dev),
        first_b,
        first_c,
        delay,
        topo,
        pbt.n_conn,
        pbt.polymeric_conn_inds,
    )
    gold = torch.tensor(
        [
            [[1, 3], [3, 2], [0, 3], [1, 3], [2, 0], [0, 3]],
            [[1, 3], [2, 0], [0, 3], [1, 3], [3, 2], [0, 3]],
        ],
        dtype=torch.int32,
    )
    torch.testing.assert_close(gold, act.cpu())


def test_get_kfo_indices_for_atoms(ubq_pdb):
    from tmol.kinematics.compiled import _compiled_ops as ops

    p = internal_ubiquitin(ubq_pdb, torch.device("cpu"), 2)
    pbt = p.packed_block_types
    _annotate_packed_block_type_with_gen_scan_path_segs(pbt)
    g = pbt.gen_seg_scan_path_segs
    _, kfo_map, atom_kfo = ops._get_kfo_indices_for_atoms(
        p.block_coord_offset, p.block_type_ind, pbt.n_atoms, pbt.atom_is_real
    )
    # First block receives the root jump. Both exit through the upper connection.
    ff_par = torch.tensor([[-1, 0]], dtype=torch.int32)
    in_out = torch.tensor([[[3, 1], [0, 1]]], dtype=torch.int32)
    pars, _ = ops._get_kfo_atom_parents(
        *(
            p.block_type_ind,
            p.inter_residue_connections,
            ff_par,
            in_out,
            g.parents,
            kfo_map,
            atom_kfo,
            g.jump_atom,
            pbt.n_conn,
            pbt.conn_atom,
        )
    )
    _, span, ch, is_j = ops._get_children_op(
        p.block_type_ind, in_out, kfo_map, pars, pbt.n_conn
    )
    _, _, _, _, _ = ops._get_id_and_frame_xyz(
        p.coords.shape[1], p.block_coord_offset, kfo_map, pars, span, ch, is_j
    )


def _refold(kmd, kincoords):
    """Coordinates after inverse then forward kinematics over kmd's forest."""
    f = kmd.forest
    fields = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")
    kf = torch.nn.Parameter(
        torch.stack([getattr(f, k).to(torch.int32) for k in fields], dim=1),
        requires_grad=False,
    )
    scans = (
        getattr(s, k)
        for s in (kmd.scan_data_fw, kmd.scan_data_bw)
        for k in ("nodes", "scans", "gens")
    )
    return _forward_kin_op(f.inverse(kincoords), *scans, kf)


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

    from tmol.kinematics._kinematics import KinForest, KinForestScanOrdering
    from tmol.kinematics.compiled._compiled_ops import _get_id_and_frame_xyz

    def ints(v):
        return torch.tensor(v, dtype=torch.int32, device=torch_device)

    pars, n = ints(parent_list), len(parent_list)
    jumps = torch.tensor(jump_list, dtype=torch.bool, device=torch_device)
    ch = [[] for _ in parent_list]
    for child, par in enumerate(parent_list[1:], 1):
        ch[par].append(child)
    span = ints([0, *(len(r) for r in ch)]).cumsum(0).int()
    mapping = ints([[0, 0, a - 1] for a in range(n)])
    flat_ch = ints([c for r in ch for c in r])
    ids, x, y, z, _ = _get_id_and_frame_xyz(
        n - 1, ints([[0]]), mapping, pars, span, flat_ch, jumps
    )
    dt = torch.where(jumps, NodeType.jump, NodeType.bond).int()
    dt[0] = NodeType.root
    forest = KinForest(id=ids, doftype=dt, parent=pars, frame_x=x, frame_y=y, frame_z=z)
    sc = KinForestScanOrdering.for_kinforest(forest)
    kmd = SimpleNamespace(
        forest=forest,
        scan_data_fw=sc.forward_scan_paths,
        scan_data_bw=sc.backward_scan_paths,
    )
    pts = [[0.0, 0.0, 0.0], [3.0, 1.0, 2.0], [4.0, 2.0, 1.0], [5.0, 1.0, 3.0]]
    coords = torch.tensor(pts[:n], dtype=torch.float64, device=torch_device)
    torch.testing.assert_close(_refold(kmd, coords), coords)
