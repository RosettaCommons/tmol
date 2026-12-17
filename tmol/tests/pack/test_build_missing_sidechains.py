import torch

import tmol
import tmol.pack._build_missing_sidechains as build_missing_sidechains_module

from tmol.pack._build_missing_sidechains import _build_missing_sidechains
from tmol import beta2016_score_function, PoseStackBuilder
from tests.scientific.score import pdb_pose_on_device


def _jagged_input(pdb, device):
    poses = [
        pdb_pose_on_device(tmol, device, pdb, *ranges)
        for ranges in ((), ((0, 50),), ((20, 50),))
    ]
    stack = PoseStackBuilder.from_poses(poses, device=device)
    missing = torch.zeros_like(stack.block_type_ind, dtype=torch.bool)
    missing[0, 40:60] = True
    missing[2, 10:20] = True
    return stack, missing


def test_build_missing_sidechains_jagged_pose_stack(ubq_pdb, torch_device, dun_sampler):
    pn, block_has_missing_atoms = _jagged_input(ubq_pdb, torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    _build_missing_sidechains(
        pose_stack=pn,
        sfxn=sfxn,
        dunbrack_sampler=dun_sampler,
        optimize_hydrogens=True,
        block_has_missing_atoms=block_has_missing_atoms,
        flip_NHQ=False,
    )


def test_build_missing_sidechains_without_optimize_hydrogens(
    ubq_pdb, torch_device, dun_sampler
):
    pn, block_has_missing_atoms = _jagged_input(ubq_pdb, torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    # A fully frozen middle pose must remain safe across repeated anneals.
    for _ in range(2):
        _build_missing_sidechains(
            pose_stack=pn,
            sfxn=sfxn,
            dunbrack_sampler=dun_sampler,
            optimize_hydrogens=False,
            block_has_missing_atoms=block_has_missing_atoms,
        )


def test_build_missing_sidechains_skips_na_sampler_for_complete_pose(
    ubq_pdb, torch_device, dun_sampler, monkeypatch
):
    pose_stack = pdb_pose_on_device(tmol, torch_device, ubq_pdb)
    block_has_missing_atoms = torch.zeros(
        (pose_stack.n_poses, pose_stack.max_n_blocks),
        dtype=torch.bool,
        device=torch_device,
    )

    class UnexpectedNASampler:
        def defines_rotamers_for_block_types(self, *_args, **_kwargs):
            raise AssertionError(
                "NA sampler should not run for a complete protein pose"
            )

    monkeypatch.setattr(
        build_missing_sidechains_module,
        "pack_rotamers",
        lambda pose_stack, *_args, **_kwargs: pose_stack,
    )
    result = _build_missing_sidechains(
        pose_stack=pose_stack,
        sfxn=beta2016_score_function(device=torch_device),
        dunbrack_sampler=dun_sampler,
        optimize_hydrogens=False,
        block_has_missing_atoms=block_has_missing_atoms,
        na_sampler=UnexpectedNASampler(),
    )

    assert result is pose_stack


def test_build_missing_sidechains_freezes_complete_non_opth_blocks(
    ubq_pdb, torch_device, dun_sampler, monkeypatch
):
    """Do not send chemically immutable blocks through one-rotamer packing."""
    from tmol.pack import FixedAAChiSampler, OptHSampler

    pose_stack = pdb_pose_on_device(tmol, torch_device, ubq_pdb)
    missing = torch.zeros(
        (pose_stack.n_poses, pose_stack.max_n_blocks),
        dtype=torch.bool,
        device=torch_device,
    )
    captured = {}

    def capture_task(pose_stack, _sfxn, task, **_kwargs):
        captured["task"] = task
        return pose_stack

    monkeypatch.setattr(build_missing_sidechains_module, "pack_rotamers", capture_task)
    _build_missing_sidechains(
        pose_stack=pose_stack,
        sfxn=beta2016_score_function(device=torch_device),
        dunbrack_sampler=dun_sampler,
        optimize_hydrogens=True,
        block_has_missing_atoms=missing,
        flip_NHQ=False,
    )

    real = pose_stack.block_type_ind64 >= 0
    supported = real & OptHSampler(flip_NHQ=False).defines_rotamers_for_block_types(
        pose_stack.packed_block_types,
        pose_stack.block_type_ind64.clamp_min(0),
    )
    task = captured["task"]
    assert dun_sampler not in task.conformer_samplers
    assert not any(
        isinstance(sampler, FixedAAChiSampler) for sampler in task.conformer_samplers
    )
    packable = task.per_block_is_block_type_allowed.any(dim=2) & real
    torch.testing.assert_close(packable, supported)
