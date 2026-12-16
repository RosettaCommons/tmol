"""Torch's private sidechain rebuild path with the cached context."""

import torch

from tmol import pose_stack_from_atom_array, ScoreType
from tmol.io import build_context_from_atom_array
from tmol.pack._pack_rotamers import _build_missing_sidechains


def test_context_opth_score_function_omits_invariant_terms(biotite_1ubq, torch_device):
    """The lighter OptH scorer preserves its rotamer assignment exactly."""
    context = build_context_from_atom_array(biotite_1ubq, device=torch_device)
    score_function = context._opth_score_function
    for score_type in (
        ScoreType.disulfide,
        ScoreType.omega,
        ScoreType.rama,
        ScoreType.ref,
        ScoreType.na_torsion,
        ScoreType.na_torsion_well,
    ):
        assert score_function.get_weight(score_type) == 0
    assert score_function.get_weight(ScoreType.hbond) != 0

    pose = pose_stack_from_atom_array(
        biotite_1ubq, device=torch_device, context=context, optimize_hydrogens=False
    )
    missing = torch.zeros_like(pose.block_type_ind, dtype=torch.bool)
    expected = _build_missing_sidechains(
        pose,
        context._packing_score_function,
        context._dunbrack_sampler,
        missing,
        flip_NHQ=False,
    )
    actual = _build_missing_sidechains(
        pose, score_function, context._dunbrack_sampler, missing, flip_NHQ=False
    )
    torch.testing.assert_close(actual.block_type_ind, expected.block_type_ind)
    torch.testing.assert_close(actual.coords, expected.coords)
