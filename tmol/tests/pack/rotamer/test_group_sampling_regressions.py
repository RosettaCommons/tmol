"""Regressions for pose-local and residue-local group sampling identities."""

from types import SimpleNamespace

import torch

from tmol.pack.rotamer._conjugated_chi_sampler import ConjugatedChiSampler
from tmol.pose._conjugated_groups import ConjugatedGroup


def test_kinforest_cache_is_scoped_to_packed_block_types(monkeypatch):
    import tmol.pack.rotamer._single_residue_kinforest as kin
    import tmol.pack.rotamer._conjugated_chi_sampler as conjugated

    calls = []

    def construct(types, links, anchor, kinforest_data=None):
        result = (object(), object())
        calls.append(result)
        return result

    monkeypatch.setattr(kin, "_construct_block_group_kinforest", construct)
    monkeypatch.setattr(
        conjugated,
        "cached_group_sampling_topology",
        lambda pbt, group, types: SimpleNamespace(
            block_types=pbt.active_block_types,
            kinforest=object(),
            offsets=object(),
        ),
    )
    sampler = ConjugatedChiSampler()
    group = ConjugatedGroup(0, (0, 1), ((0, 0, 1, 0),))
    poses = [
        SimpleNamespace(
            packed_block_types=SimpleNamespace(active_block_types=[object(), object()]),
            block_type_ind=torch.tensor([[0, 1]]),
        )
        for _ in range(2)
    ]
    first = sampler._group_kinforest(poses[0], group)
    assert sampler._group_kinforest(poses[0], group) is first
    assert sampler._group_kinforest(poses[1], group) is not first
    assert len(calls) == 2
    for conn in range(33):
        other = ConjugatedGroup(0, (0, 1), ((0, conn, 1, 0),))
        sampler._group_kinforest(poses[0], other)
    assert len(poses[0].packed_block_types.conjugated_kinforest_cache) == 32
    assert sampler._group_kinforest(poses[0], group) is not first


def test_group_collapse_accepts_exclusive_end_offset(torch_device):
    from tmol.pack.rotamer._conjugated_groups import _collapse_group_rotamers

    def tensor(values):
        return torch.tensor(values, dtype=torch.int32, device=torch_device)

    rots = SimpleNamespace(
        coords=torch.zeros((4, 3), device=torch_device),
        block_ind_for_rot=tensor([0, 0, 1, 1]),
        n_rots_for_block=tensor([[2, 2, 0]]),
        rot_offset_for_block=tensor([[0, 2, 4]]),
        rot_offset_for_pose=tensor([0]),
        n_rots_for_pose=tensor([4]),
        pose_for_rot=tensor([0, 0, 0, 0]),
        block_type_ind_for_rot=tensor([0, 0, 1, 1]),
    )
    group = ConjugatedGroup(0, (0, 1), ((0, 0, 1, 0),))
    collapse, _, _ = _collapse_group_rotamers(None, rots, [group])
    torch.testing.assert_close(
        collapse.compact_rot_offset_for_block, tensor([[0, 2, 3]])
    )
    torch.testing.assert_close(collapse.compact_n_rots_for_block, tensor([[2, 1, 0]]))
    torch.testing.assert_close(collapse.compact_n_rots_for_pose, tensor([3]))
