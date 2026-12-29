"""Validation contracts for fold forests and pose kinematic inputs."""

from __future__ import annotations

import io
import subprocess
import sys

import numpy as np
import pytest
import torch

from tmol import FoldForest, PackedBlockTypes, PoseStack
from tmol.kinematics import PoseStackKinematicsModule, torsion_labels
from tmol.kinematics._kinematics import KinForest, KinForestScanOrdering
from tmol.tests.pose import internal_ubiquitin
from tmol_core.kinematics import NodeType, prepare_kinematic_forest
from tmol_core.kinematics.check_fold_forest import validate_fold_forest
from tmol_core.kinematics.fold_forest import EdgeType
from tmol_core.kinematics.pose import validate_pose_kinematics_inputs
from tmol_core.kinematics.scan_ordering import _get_scans


def _edges(*rows, dtype=np.int64):
    return np.asarray([list(rows)], dtype=dtype)


def _kf_kwargs(**overrides):
    base = dict(
        parent=[0, 0], frame_x=[0, 0], frame_y=[0, 0], frame_z=[0, 0], doftype=[0, 2]
    )
    base.update(overrides)
    return base


def _single_restype_pose_stack(
    restype_set, name: str, n_blocks: int, device: torch.device, *, dslf: bool = False
):
    bt = next(rt for rt in restype_set.residue_types if rt.name == name)
    pbt = PackedBlockTypes.from_restype_list(
        restype_set.chem_db, restype_set, [bt], device=device
    )
    irc = torch.full(
        (1, n_blocks, pbt.max_n_conn, 2), -1, dtype=torch.int32, device=device
    )
    if dslf:
        slot = bt.connection_to_cidx["dslf"]
        irc[0, 0, slot] = torch.tensor([1, slot], dtype=torch.int32, device=device)
        irc[0, 1, slot] = torch.tensor([0, slot], dtype=torch.int32, device=device)
    pose = PoseStack._from_layout(
        packed_block_types=pbt,
        coords=torch.zeros(
            (1, n_blocks * bt.n_atoms, 3), dtype=torch.float32, device=device
        ),
        block_coord_offset=torch.arange(
            0, n_blocks * bt.n_atoms, bt.n_atoms, dtype=torch.int32, device=device
        ).unsqueeze(0),
        inter_residue_connections=irc,
        inter_block_bondsep=torch.zeros(
            (1, n_blocks, n_blocks, pbt.max_n_conn, pbt.max_n_conn),
            dtype=torch.int32,
            device=device,
        ),
        block_type_ind=torch.zeros((1, n_blocks), dtype=torch.int32, device=device),
        chain_id=torch.arange(n_blocks, dtype=torch.int32, device=device).unsqueeze(0),
        pdb_info=None,
        constraint_set=None,
        device=device,
    )
    return bt, pbt, pose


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
    inter_res = np.full((1, 2, 2, 2), -1, dtype=np.int32)
    inter_res[0, 0, 1] = [1, 0]
    inter_res[0, 1, 0] = [0, 1]
    return dict(
        block_type=np.array([[0, 1]], dtype=np.int32),
        block_coord_offset=np.array([[0, 3]], dtype=np.int32),
        inter_residue_connections=inter_res,
        ff_edges=_edges(
            [EdgeType.root_jump, -1, 0, 0], [EdgeType.polymer, 0, 1, 0], dtype=np.int32
        ),
        n_atoms=np.array([3, 3], dtype=np.int32),
        n_conn=np.array([2, 2], dtype=np.int32),
        polymeric_conn=np.array([[0, 1], [0, 1]], dtype=np.int32),
        max_n_pose_atoms=6,
    )


def test_validate_pose_kinematics_inputs_accepts_valid_polymer_and_chemical():
    for ff_edges in (
        None,
        _edges(
            [EdgeType.root_jump, -1, 1, 0], [EdgeType.polymer, 1, 0, 0], dtype=np.int32
        ),
        _edges(
            [EdgeType.root_jump, -1, 0, 0], [EdgeType.chemical, 0, 1, 1], dtype=np.int32
        ),
    ):
        args = _valid_pose_kin_inputs()
        if ff_edges is not None:
            args["ff_edges"] = ff_edges
        validate_pose_kinematics_inputs(**args)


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
        (lambda d: d.update(max_n_pose_atoms=-1), "nonnegative int32 extent"),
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
        (lambda d: d.update(max_n_pose_atoms=5), "exceeds pose coordinate capacity"),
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
                ff_edges=_edges(
                    [EdgeType.root_jump, -1, 0, 0],
                    [EdgeType.chemical, 0, 1, 9],
                    dtype=np.int32,
                )
            ),
            "invalid source port",
        ),
        (
            lambda d: d.update(
                ff_edges=_edges(
                    [EdgeType.root_jump, -1, 0, 0],
                    [EdgeType.chemical, 0, 1, 0],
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
    assert prepare_kinematic_forest(*(empty_i32,) * 5).n_nodes == 0

    # Parent need not precede child in storage order (node 1 has parent 2 -> 0).
    kf = prepare_kinematic_forest(
        parent=[0, 2, 0],
        frame_x=[0, 2, 0],
        frame_y=[0, 1, 2],
        frame_z=[0, 0, 1],
        doftype=[NodeType.root, NodeType.bond, NodeType.jump],
    )
    assert kf.n_nodes == 3 and not kf.parent.flags.writeable
    np.testing.assert_array_equal(kf.parent, np.array([0, 2, 0], dtype=np.int32))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            dict(parent=[0.0], frame_x=[0], frame_y=[0], frame_z=[0], doftype=[0]),
            "rank-1 integer array",
        ),
        (_kf_kwargs(parent=[0, 2**32]), "does not fit native int32"),
        (_kf_kwargs(frame_x=[0]), "must have the same length"),
        (_kf_kwargs(frame_x=[0, 5]), "frame_x contains an index outside"),
        (_kf_kwargs(doftype=[0, 9]), "doftype must be root"),
        (_kf_kwargs(frame_x=[1, 0]), "node zero must be the virtual root"),
        (_kf_kwargs(doftype=[0, 0]), "only node zero may have root doftype"),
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
    cyd, pbt, pose = _single_restype_pose_stack(
        fresh_default_restype_set, "CYD", 2, torch_device, dslf=True
    )
    dslf_slot = cyd.connection_to_cidx["dslf"]

    ff_before = FoldForest.reasonable_fold_forest(pose)
    types_before = [EdgeType(e[0]) for e in ff_before.edges[0] if e[0] != -1]
    assert types_before == [EdgeType.root_jump, EdgeType.root_jump]

    pbt.kinematic_conn[0, dslf_slot] = True
    ff_after = FoldForest.reasonable_fold_forest(pose)
    types_after = [EdgeType(e[0]) for e in ff_after.edges[0] if e[0] != -1]
    assert (
        EdgeType.chemical in types_after and types_after.count(EdgeType.root_jump) == 1
    )


def test_scan_ordering_rejects_unreachable_self_loop_parent():
    """Cyclic/self-loop non-root parents must raise instead of returning an empty plan."""
    with pytest.raises(ValueError, match="unreachable"):
        _get_scans(np.array([0, 1], dtype=np.int32), np.array([0], dtype=np.int32))

    zeros = torch.tensor([0, 0], dtype=torch.int32)
    kf = KinForest(
        id=torch.tensor([-1, 0], dtype=torch.int32),
        doftype=torch.tensor([NodeType.root, NodeType.bond], dtype=torch.int32),
        parent=torch.tensor([0, 1], dtype=torch.int32),
        frame_x=zeros,
        frame_y=zeros,
        frame_z=zeros,
    )
    with pytest.raises(ValueError, match="unreachable"):
        KinForestScanOrdering.for_kinforest(kf)
    assert not hasattr(kf, KinForestScanOrdering.kinforest_cache_key)


def test_torsion_labels_observes_live_device_uaid_mutation(ubq_pdb, torch_device):
    """In-place edits to ``torsion_uaids`` must be observed live."""
    pose = internal_ubiquitin(ubq_pdb, torch_device, 5)
    kin_mod = PoseStackKinematicsModule(pose, FoldForest.reasonable_fold_forest(pose))

    labels_before, nodes_before = torsion_labels(pose, kin_mod, 0)
    assert len(labels_before) > 0 and len(nodes_before) == len(labels_before)

    uaid = pose.packed_block_types.torsion_uaids
    saved = uaid.clone()
    try:
        uaid.fill_(-1)
        labels_after, nodes_after = torsion_labels(pose, kin_mod, 0)
        assert labels_after == [] and len(nodes_after) == 0
    finally:
        uaid.copy_(saved)


def test_movemap_import_does_not_require_compiled_kinematics():
    """Importing ``MoveMap`` must not eagerly import compiled native ops."""
    code = (
        "import sys\n"
        "sys.modules['tmol.kinematics.compiled._compiled_ops'] = None\n"
        "sys.modules['tmol._C'] = None\n"
        "from tmol import MoveMap\n"
        "assert MoveMap is not None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_fold_forest_and_kin_module_inference_mode_and_save(
    ubq_pdb, fresh_default_restype_set, torch_device
):
    """FoldForest works under torch.inference_mode() and PoseStackKinematicsModule is saveable."""
    with torch.inference_mode():
        _, _, pose_inf = _single_restype_pose_stack(
            fresh_default_restype_set, "ALA", 1, torch_device
        )
        assert FoldForest.reasonable_fold_forest(pose_inf).edges.shape[0] == 1

    pose = internal_ubiquitin(ubq_pdb, torch_device, 5)
    kin_mod = PoseStackKinematicsModule(pose, FoldForest.reasonable_fold_forest(pose))
    buf = io.BytesIO()
    torch.save(kin_mod, buf)
    assert buf.tell() > 0
