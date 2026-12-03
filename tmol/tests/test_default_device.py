"""Tensor options default as in PyTorch (API004).

``device=None`` follows the device of a function's tensor inputs when it has
any, and otherwise PyTorch's default device.
"""

import torch

from tmol import (
    MoveMap,
    PackedBlockTypes,
    PoseStackBuilder,
    beta2016_score_function,
    pose_stack_from_file,
)
from tmol.score import HBondEnergyTerm
from tmol.utility import resolve_device


def test_score_function_without_device_uses_default_device():
    sfxn = beta2016_score_function()
    assert sfxn._device == resolve_device(None)
    # The memoized score function is keyed on the resolved device, so None
    # and the explicit default device share one cache entry.
    assert sfxn is beta2016_score_function(device=resolve_device(None))


def test_energy_term_without_device_uses_default_device(default_database):
    term = HBondEnergyTerm(default_database)
    assert term.device == resolve_device(None)


def test_pose_stack_from_file_without_device_uses_default_device(ubq_pdb):
    pose_stack = pose_stack_from_file(ubq_pdb, residue_end=4, no_optH=True)
    assert pose_stack.device == resolve_device(None)
    assert pose_stack.coords.device == resolve_device(None)


def test_move_map_without_device_uses_default_device():
    move_map = MoveMap(1, 2, 3, 4)
    assert move_map.move_mc.device == resolve_device(None)


def test_from_poses_without_device_follows_input(ubq_pdb, torch_device):
    pose_stack = pose_stack_from_file(
        ubq_pdb, residue_end=4, no_optH=True, device=torch_device
    )
    combined = PoseStackBuilder.from_poses([pose_stack, pose_stack])
    assert combined.device == pose_stack.device
    assert combined.coords.device == pose_stack.coords.device


def test_tensor_input_device_wins_over_default_device():
    # A "meta" tensor input is distinguishable from the default device even on
    # CPU-only machines: device=None must follow the input, not the default.
    n_atoms = torch.tensor([2, 3], dtype=torch.int32, device="meta")
    real = PackedBlockTypes.determine_real_atoms(4, n_atoms)
    assert real.device == torch.device("meta")
