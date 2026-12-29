import numpy as np
import pytest
import torch
from torch.testing import assert_close

from tmol import (
    PDBInfo,
    PoseStackBuilder,
    block_for_residue_label,
    blocks_for_residue_labels,
    extended_pose_stack_from_sequences,
    pose_stack_from_file,
)


def test_pose_indices_work_in_training_after_inference(torch_device):
    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()

    def select(coords):
        return (
            coords[pose.real_atoms].sum()
            + coords[0, pose.block_coord_offset64].sum()
            + coords[pose.pose_ind_for_rot, pose.rot_coord_offset].sum()
        )

    with torch.inference_mode():
        expected = select(pose.coords)
    coords = pose.coords.detach().requires_grad_()
    value = select(coords)
    assert_close(value, expected)
    value.backward()
    assert torch.all(coords.grad[pose.real_atoms] >= 1)


def test_clone_sharing_topology_aliases_only_immutable_tensors(
    default_database, ubq_pdb, torch_device
):
    """Coordinates are independently owned; bond topology is shared."""
    ps = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=0,
        residue_end=20,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    shared = ps.clone_sharing_topology()

    assert shared.inter_block_bondsep is ps.inter_block_bondsep
    for name in ("inter_residue_connections", "inter_residue_connections64"):
        assert getattr(shared, name).data_ptr() == getattr(ps, name).data_ptr(), name
    owned = (
        "coords block_coord_offset block_coord_offset64 "
        "block_type_ind block_type_ind64 chain_id chain_id64".split()
    )
    for name in owned:
        assert getattr(shared, name).data_ptr() != getattr(ps, name).data_ptr(), name

    assert_close(shared.coords, ps.coords)
    orig = ps.coords.detach().clone()
    shared.coords[:] += 1.0
    assert_close(ps.coords, orig)

    deep = ps.clone()
    for name in ("near_blocks", "bondsep"):
        copied = getattr(deep.inter_block_bondsep, name)
        original = getattr(ps.inter_block_bondsep, name)
        assert copied.data_ptr() != original.data_ptr(), name
        assert_close(copied, original)


def test_padding_block_type_and_residue_label_queries(torch_device):
    def _q(pose, pidx, chain, values, dtype=None):
        kw = (
            {"device": torch_device}
            if dtype is None
            else {"dtype": dtype, "device": torch_device}
        )
        return blocks_for_residue_labels(pose, pidx, chain, torch.tensor(values, **kw))

    pm = PoseStackBuilder.from_poses(
        [
            extended_pose_stack_from_sequences([s], device=torch_device)
            for s in ("ACDE", "AG")
        ],
        device=torch_device,
    )
    with pytest.raises(ValueError, match="padding"):
        pm.block_type(1, 2)

    ch, res = pm.pdb_info.chain_labels, pm.pdb_info.residue_labels
    pad_ch, pad_res = str(ch[1, 2]), int(res[1, 2])
    pad_id = f"{pad_res}{pm.pdb_info.residue_insertion_codes[1, 2]}"
    with pytest.raises(ValueError, match="no block found"):
        block_for_residue_label(pm, 1, pad_ch, pad_id)
    assert int(_q(pm, 1, pad_ch, [pad_res], torch.int64)[0].item()) == -1

    val_ch, val_res = str(ch[1, 1]), int(res[1, 1])
    assert block_for_residue_label(pm, 1, val_ch, str(val_res)) == 1
    assert int(_q(pm, 1, val_ch, [val_res])[0].item()) == 1

    big_pose = extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    big_pose.pdb_info.residue_labels = big_pose.pdb_info.residue_labels.astype(np.int64)
    big_pose.pdb_info.residue_labels[0, 0] = 4294967297
    for vals, dt, exp in (
        ([1], torch.int32, [-1]),
        ([1, 4294967297], torch.int64, [-1, 0]),
        ([1.0], torch.float32, [-1]),
        ([True], torch.bool, [-1]),
    ):
        assert _q(big_pose, 0, "A", vals, dt).tolist() == exp
    big_pose.pdb_info.residue_labels[0, 0] = 1
    for vals, dt in (([1.0], torch.float32), ([True], torch.bool)):
        assert _q(big_pose, 0, "A", vals, dt).tolist() == [0]

    ch[1, 0], res[1, 0], ch[1, 2], res[1, 2] = "", 0, "B", 7
    assert block_for_residue_label(pm, 1, "", "0") == 0
    with pytest.raises(ValueError, match="no block found"):
        block_for_residue_label(pm, 1, "B", "7")

    for np_dt, t_dt in ((np.float32, torch.float32), (np.float64, torch.float64)):
        sub = float(np.nextafter(np_dt(0), np_dt(1)))
        assert _q(pm, 1, "", [sub, -sub, 0.0, -0.0], t_dt).tolist() == [-1, -1, 0, 0]


def test_pdb_info_select_poses_from_promotes_string_width():
    def _info(
        labels,
        dtype=np.int32,
        chains=(("A", "A"), ("A", "A")),
        ins=(("", ""), ("", "")),
        sdt="<U1",
    ):
        ones = np.ones((2, 4), dtype=np.float32)
        return PDBInfo(
            residue_labels=np.array(labels, dtype=dtype),
            residue_insertion_codes=np.array(ins, dtype=sdt),
            chain_labels=np.array(chains, dtype=sdt),
            atom_occupancy=ones,
            atom_b_factor=ones.copy(),
        )

    info1 = _info([[1, 2], [1, 2]])
    info2 = _info(
        [[1, 2], [1, 2]],
        chains=(("AA", "AA"), ("BB", "BB")),
        ins=(("", ""), ("AB", "")),
        sdt="<U2",
    )
    merged = info1.select_poses_from(info2, [False, True])
    assert (
        merged.chain_labels[0, 0],
        merged.chain_labels[1, 0],
        merged.residue_insertion_codes[1, 0],
    ) == (
        "A",
        "BB",
        "AB",
    )

    big = 9007199254740993
    int_info = _info([[big, 2], [1, 2]], np.int64)
    uint_info = _info([[1, 2], [big, 4]], np.uint64)
    merged_int = int_info.select_poses_from(uint_info, [False, True])
    assert merged_int.residue_labels.dtype == np.int64
    assert (
        int(merged_int.residue_labels[0, 0]),
        int(merged_int.residue_labels[1, 0]),
    ) == (big, big)

    overflow_info = _info([[1, 2], [9223372036854775809, 4]], np.uint64)
    with pytest.raises(OverflowError, match="residue_labels"):
        int_info.select_poses_from(overflow_info, [False, True])
