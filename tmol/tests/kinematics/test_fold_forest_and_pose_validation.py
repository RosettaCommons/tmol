"""Validation contracts for fold forests and pose kinematic inputs."""

from __future__ import annotations

import numpy as np
import pytest

from tmol_core.kinematics import NodeType, prepare_kinematic_forest
from tmol_core.kinematics.check_fold_forest import validate_fold_forest
from tmol_core.kinematics.fold_forest import EdgeType
from tmol_core.kinematics.pose import validate_pose_kinematics_inputs


def _edges(*rows):
    return np.asarray([list(rows)], dtype=np.int64)


def test_validate_fold_forest_accepts_empty_and_valid_multi_edge_forest():
    validate_fold_forest(
        np.zeros((0,), dtype=np.int64), np.zeros((0, 0, 4), dtype=np.int64)
    )
    # Two chains linked by a jump and a chemical crosslink on a 5-block pose.
    edges = _edges(
        [EdgeType.root_jump, -1, 0, 0],
        [EdgeType.polymer, 0, 2, 0],
        [EdgeType.jump, 2, 3, 0],
        [EdgeType.chemical, 3, 4, 0],
        [-1, -1, -1, -1],
    )
    validate_fold_forest(np.array([5], dtype=np.int64), edges)


@pytest.mark.parametrize(
    ("n_blocks", "edges", "match"),
    [
        (
            [3],
            _edges([EdgeType.root_jump, -1, 0, 0], [EdgeType.polymer, 0, 4, 0]),
            "end index 4 out of range",
        ),
        (
            [3],
            _edges([EdgeType.root_jump, -1, 0, 0], [EdgeType.jump, 5, 1, 0]),
            "start index 5 out of range",
        ),
        (
            [3],
            _edges(
                [EdgeType.root_jump, -1, 0, 0],
                [EdgeType.polymer, 0, 2, 0],
                [EdgeType.jump, 2, 0, 0],
            ),
            "Cycle detected in pose 0",
        ),
        (
            [3],
            _edges(
                [EdgeType.root_jump, -1, 0, 0],
                [EdgeType.jump, 0, 1, 0],
                [EdgeType.jump, 0, 1, 1],
            ),
            "Cycle detected in pose 0",
        ),
        (
            [4],
            _edges([EdgeType.root_jump, -1, 0, 0], [EdgeType.polymer, 0, 2, 0]),
            "Block 3 unreachable in pose 0",
        ),
        (
            [3],
            _edges(
                [EdgeType.root_jump, -1, 0, 0],
                [EdgeType.jump, 0, 1, -1],
                [EdgeType.jump, 1, 2, 0],
            ),
            "has negative jump index",
        ),
        (
            [3],
            _edges(
                [EdgeType.root_jump, -1, 0, 0],
                [EdgeType.jump, 0, 1, 0],
                [EdgeType.jump, 1, 2, 0],
            ),
            "repeated jump index",
        ),
        (
            [3],
            _edges(
                [EdgeType.root_jump, -1, 0, 0],
                [EdgeType.jump, 0, 1, 1],
                [EdgeType.jump, 1, 2, 2],
            ),
            "non-contiguous-starting-at-0 jump index",
        ),
        (
            [4],
            _edges(
                [EdgeType.root_jump, -1, 0, 0],
                [EdgeType.polymer, 0, 2, 0],
                [EdgeType.jump, 1, 3, 0],
            ),
            "starts at block 1, which no edge builds",
        ),
    ],
)
def test_validate_fold_forest_rejects_malformed_topologies(n_blocks, edges, match):
    with pytest.raises(ValueError, match=match):
        validate_fold_forest(np.asarray(n_blocks, dtype=np.int64), edges)


def _valid_pose_kin_inputs():
    # Single 2-block polymeric pose: block 0 (3 atoms, down=-1, up=1) -> block 1 (3 atoms, down=0, up=-1).
    block_type = np.array([[0, 1]], dtype=np.int32)
    block_coord_offset = np.array([[0, 3]], dtype=np.int32)
    inter_res = np.full((1, 2, 2, 2), -1, dtype=np.int32)
    inter_res[0, 0, 1] = [1, 0]
    inter_res[0, 1, 0] = [0, 1]
    ff_edges = np.array(
        [[[EdgeType.root_jump, -1, 0, 0], [EdgeType.polymer, 0, 1, 0]]],
        dtype=np.int32,
    )
    n_atoms = np.array([3, 3], dtype=np.int32)
    n_conn = np.array([2, 2], dtype=np.int32)
    polymeric_conn = np.array([[0, 1], [0, 1]], dtype=np.int32)
    return dict(
        block_type=block_type,
        block_coord_offset=block_coord_offset,
        inter_residue_connections=inter_res,
        ff_edges=ff_edges,
        n_atoms=n_atoms,
        n_conn=n_conn,
        polymeric_conn=polymeric_conn,
        max_n_pose_atoms=6,
    )


def test_validate_pose_kinematics_inputs_accepts_valid_polymer_and_chemical():
    args = _valid_pose_kin_inputs()
    validate_pose_kinematics_inputs(**args)

    # Reverse polymer direction also validates.
    rev = _valid_pose_kin_inputs()
    rev["ff_edges"] = np.array(
        [[[EdgeType.root_jump, -1, 1, 0], [EdgeType.polymer, 1, 0, 0]]],
        dtype=np.int32,
    )
    validate_pose_kinematics_inputs(**rev)

    # Chemical edge matching the reciprocal connection also validates.
    chem = _valid_pose_kin_inputs()
    chem["ff_edges"] = np.array(
        [[[EdgeType.root_jump, -1, 0, 0], [EdgeType.chemical, 0, 1, 1]]],
        dtype=np.int32,
    )
    validate_pose_kinematics_inputs(**chem)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda d: d.update(block_type=d["block_type"].astype(np.float32)),
            "rank-2 integer array",
        ),
        (
            lambda d: d.update(
                block_coord_offset=np.array([[0, 2**32]], dtype=np.int64)
            ),
            "exceeds native int32 indexing",
        ),
        (
            lambda d: d.update(block_coord_offset=np.array([[0]], dtype=np.int32)),
            "Incompatible pose kinematic metadata shapes",
        ),
        (
            lambda d: d.update(max_n_pose_atoms=-1),
            "nonnegative int32 extent",
        ),
        (
            lambda d: d.update(block_type=np.array([[-1, -1]], dtype=np.int32)),
            "at least one block per pose",
        ),
        (
            lambda d: d.update(block_type=np.array([[0, 5]], dtype=np.int32)),
            "outside the prepared palette",
        ),
        (
            lambda d: d.update(n_conn=np.array([2, 5], dtype=np.int32)),
            "exceed pose capacities",
        ),
        (
            lambda d: d.update(block_type=np.array([[-1, 0]], dtype=np.int32)),
            "Real blocks must precede padded blocks",
        ),
        (
            lambda d: d.update(max_n_pose_atoms=5),
            "exceeds pose coordinate capacity",
        ),
        (
            lambda d: d.update(block_coord_offset=np.array([[0, 2]], dtype=np.int32)),
            "atom ranges overlap",
        ),
        (
            lambda d: d["inter_residue_connections"].__setitem__((0, 0, 1), [1, -1]),
            "nonnegative endpoint ports",
        ),
        (
            lambda d: d["inter_residue_connections"].__setitem__((0, 0, 1), [5, 0]),
            "outside physical blocks",
        ),
        (
            lambda d: d["inter_residue_connections"].__setitem__((0, 1, 0), [-1, -1]),
            "must be reciprocal",
        ),
        (
            lambda d: d.update(
                ff_edges=np.array(
                    [[[EdgeType.root_jump, -1, 0, 0], [EdgeType.chemical, 0, 1, 9]]],
                    dtype=np.int32,
                )
            ),
            "invalid source port",
        ),
        (
            lambda d: d.update(
                ff_edges=np.array(
                    [[[EdgeType.root_jump, -1, 0, 0], [EdgeType.chemical, 0, 1, 0]]],
                    dtype=np.int32,
                )
            ),
            "disagrees with connectivity",
        ),
        (
            lambda d: d.update(
                polymeric_conn=np.array([[-1, -1], [0, 1]], dtype=np.int32)
            ),
            "requires polymeric ports",
        ),
        (
            lambda d: (
                d["inter_residue_connections"].__setitem__((0, 0, 1), [-1, -1]),
                d["inter_residue_connections"].__setitem__((0, 1, 0), [-1, -1]),
            ),
            "crosses a chemical chain break",
        ),
    ],
)
def test_validate_pose_kinematics_inputs_rejects_invalid_cases(mutator, match):
    args = _valid_pose_kin_inputs()
    mutator(args)
    with pytest.raises(ValueError, match=match):
        validate_pose_kinematics_inputs(**args)


def test_prepare_kinematic_forest_accepts_empty_and_out_of_order_acyclic_trees():
    empty_i32 = np.empty(0, dtype=np.int32)
    empty = prepare_kinematic_forest(
        empty_i32, empty_i32, empty_i32, empty_i32, empty_i32
    )
    assert empty.n_nodes == 0

    # Parent need not precede child in storage order (node 1 has parent 2 -> 0).
    kf = prepare_kinematic_forest(
        parent=[0, 2, 0],
        frame_x=[0, 2, 0],
        frame_y=[0, 1, 2],
        frame_z=[0, 0, 1],
        doftype=[NodeType.root, NodeType.bond, NodeType.jump],
    )
    assert kf.n_nodes == 3
    assert not kf.parent.flags.writeable
    np.testing.assert_array_equal(kf.parent, np.array([0, 2, 0], dtype=np.int32))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            dict(parent=[0.0], frame_x=[0], frame_y=[0], frame_z=[0], doftype=[0]),
            "rank-1 integer array",
        ),
        (
            dict(
                parent=[0, 2**32],
                frame_x=[0, 0],
                frame_y=[0, 0],
                frame_z=[0, 0],
                doftype=[0, 2],
            ),
            "does not fit native int32",
        ),
        (
            dict(
                parent=[0, 0],
                frame_x=[0],
                frame_y=[0, 0],
                frame_z=[0, 0],
                doftype=[0, 2],
            ),
            "must have the same length",
        ),
        (
            dict(
                parent=[0, 0],
                frame_x=[0, 5],
                frame_y=[0, 0],
                frame_z=[0, 0],
                doftype=[0, 2],
            ),
            "frame_x contains an index outside",
        ),
        (
            dict(
                parent=[0, 0],
                frame_x=[0, 0],
                frame_y=[0, 0],
                frame_z=[0, 0],
                doftype=[0, 9],
            ),
            "doftype must be root",
        ),
        (
            dict(
                parent=[0, 0],
                frame_x=[1, 0],
                frame_y=[0, 0],
                frame_z=[0, 0],
                doftype=[0, 2],
            ),
            "node zero must be the virtual root",
        ),
        (
            dict(
                parent=[0, 0],
                frame_x=[0, 0],
                frame_y=[0, 0],
                frame_z=[0, 0],
                doftype=[0, 0],
            ),
            "only node zero may have root doftype",
        ),
        (
            dict(
                parent=[0, 2, 1],
                frame_x=[0, 0, 0],
                frame_y=[0, 0, 0],
                frame_z=[0, 0, 0],
                doftype=[0, 2, 2],
            ),
            "kinematic parent cycle",
        ),
    ],
)
def test_prepare_kinematic_forest_rejects_malformed_indices(kwargs, match):
    with pytest.raises(ValueError, match=match):
        prepare_kinematic_forest(**kwargs)


def test_fold_forest_honors_live_kinematic_conn_mutation(
    fresh_default_restype_set, torch_device
):
    """Mutating ``pbt.kinematic_conn`` in place updates reasonable_fold_forest."""
    import torch

    from tmol import FoldForest, PackedBlockTypes, PoseStack

    cyd = next(bt for bt in fresh_default_restype_set.residue_types if bt.name == "CYD")
    pbt = PackedBlockTypes.from_restype_list(
        fresh_default_restype_set.chem_db,
        fresh_default_restype_set,
        [cyd],
        device=torch_device,
    )
    dslf_slot = cyd.connection_to_cidx["dslf"]
    irc = torch.full(
        (1, 2, pbt.max_n_conn, 2), -1, dtype=torch.int32, device=torch_device
    )
    irc[0, 0, dslf_slot] = torch.tensor(
        [1, dslf_slot], dtype=torch.int32, device=torch_device
    )
    irc[0, 1, dslf_slot] = torch.tensor(
        [0, dslf_slot], dtype=torch.int32, device=torch_device
    )
    pose = PoseStack._from_layout(
        packed_block_types=pbt,
        coords=torch.zeros(
            (1, 2 * cyd.n_atoms, 3), dtype=torch.float32, device=torch_device
        ),
        block_coord_offset=torch.tensor(
            [[0, cyd.n_atoms]], dtype=torch.int32, device=torch_device
        ),
        inter_residue_connections=irc,
        inter_block_bondsep=torch.zeros(
            (1, 2, 2, pbt.max_n_conn, pbt.max_n_conn),
            dtype=torch.int32,
            device=torch_device,
        ),
        block_type_ind=torch.tensor([[0, 0]], dtype=torch.int32, device=torch_device),
        chain_id=torch.tensor([[0, 1]], dtype=torch.int32, device=torch_device),
        pdb_info=None,
        constraint_set=None,
        device=torch_device,
    )

    ff_before = FoldForest.reasonable_fold_forest(pose)
    types_before = [EdgeType(e[0]) for e in ff_before.edges[0] if e[0] != -1]
    assert types_before == [EdgeType.root_jump, EdgeType.root_jump]

    pbt.kinematic_conn[0, dslf_slot] = True
    ff_after = FoldForest.reasonable_fold_forest(pose)
    types_after = [EdgeType(e[0]) for e in ff_after.edges[0] if e[0] != -1]
    assert EdgeType.chemical in types_after
    assert types_after.count(EdgeType.root_jump) == 1


def test_scan_ordering_rejects_unreachable_self_loop_parent():
    """Cyclic/self-loop non-root parents must raise instead of returning an empty plan."""
    import torch

    from tmol.kinematics._kinematics import KinForest, KinForestScanOrdering
    from tmol_core.kinematics.scan_ordering import _get_scans

    with pytest.raises(ValueError, match="unreachable"):
        _get_scans(np.array([0, 1], dtype=np.int32), np.array([0], dtype=np.int32))

    kf = KinForest(
        id=torch.tensor([-1, 0], dtype=torch.int32),
        doftype=torch.tensor([NodeType.root, NodeType.bond], dtype=torch.int32),
        parent=torch.tensor([0, 1], dtype=torch.int32),
        frame_x=torch.tensor([0, 0], dtype=torch.int32),
        frame_y=torch.tensor([0, 0], dtype=torch.int32),
        frame_z=torch.tensor([0, 0], dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="unreachable"):
        KinForestScanOrdering.for_kinforest(kf)
    assert not hasattr(kf, KinForestScanOrdering.kinforest_cache_key)


def test_torsion_labels_observes_live_device_uaid_mutation(ubq_pdb, torch_device):
    """In-place edits to ``uaid_for_torsion_by_inconn`` must be observed live."""
    from tmol import FoldForest
    from tmol.kinematics import PoseStackKinematicsModule, torsion_labels
    from tmol.tests.pose import internal_ubiquitin

    pose = internal_ubiquitin(ubq_pdb, torch_device, 5)
    ff = FoldForest.reasonable_fold_forest(pose)
    kin_mod = PoseStackKinematicsModule(pose, ff)

    labels_before, nodes_before = torsion_labels(pose, kin_mod, 0)
    assert len(labels_before) > 0 and len(nodes_before) == len(labels_before)

    uaid = pose.packed_block_types.gen_seg_scan_path_segs.uaid_for_torsion_by_inconn
    saved = uaid.clone()
    try:
        uaid.fill_(-1)
        labels_after, nodes_after = torsion_labels(pose, kin_mod, 0)
        assert labels_after == []
        assert len(nodes_after) == 0
    finally:
        uaid.copy_(saved)


def test_movemap_import_does_not_require_compiled_kinematics():
    """Importing ``MoveMap`` must not eagerly import compiled native ops."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "sys.modules['tmol.kinematics.compiled._compiled_ops'] = None\n"
        "sys.modules['tmol._C'] = None\n"
        "from tmol import MoveMap\n"
        "assert MoveMap is not None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_fold_forest_and_kin_module_inference_mode_and_save(
    ubq_pdb, fresh_default_restype_set, torch_device
):
    """FoldForest works under torch.inference_mode() and PoseStackKinematicsModule is saveable."""
    import io
    import torch

    from tmol import FoldForest, PackedBlockTypes, PoseStack
    from tmol.kinematics import PoseStackKinematicsModule
    from tmol.tests.pose import internal_ubiquitin

    with torch.inference_mode():
        ala = next(
            bt for bt in fresh_default_restype_set.residue_types if bt.name == "ALA"
        )
        pbt = PackedBlockTypes.from_restype_list(
            fresh_default_restype_set.chem_db,
            fresh_default_restype_set,
            [ala],
            device=torch_device,
        )
        pose_inf = PoseStack._from_layout(
            packed_block_types=pbt,
            coords=torch.zeros(
                (1, ala.n_atoms, 3), dtype=torch.float32, device=torch_device
            ),
            block_coord_offset=torch.tensor(
                [[0]], dtype=torch.int32, device=torch_device
            ),
            inter_residue_connections=torch.full(
                (1, 1, pbt.max_n_conn, 2), -1, dtype=torch.int32, device=torch_device
            ),
            inter_block_bondsep=torch.zeros(
                (1, 1, 1, pbt.max_n_conn, pbt.max_n_conn),
                dtype=torch.int32,
                device=torch_device,
            ),
            block_type_ind=torch.tensor([[0]], dtype=torch.int32, device=torch_device),
            chain_id=torch.tensor([[0]], dtype=torch.int32, device=torch_device),
            pdb_info=None,
            constraint_set=None,
            device=torch_device,
        )
        ff_inf = FoldForest.reasonable_fold_forest(pose_inf)
        assert ff_inf.edges.shape[0] == 1

    pose = internal_ubiquitin(ubq_pdb, torch_device, 5)
    ff = FoldForest.reasonable_fold_forest(pose)
    kin_mod = PoseStackKinematicsModule(pose, ff)
    buf = io.BytesIO()
    torch.save(kin_mod, buf)
    assert buf.tell() > 0
