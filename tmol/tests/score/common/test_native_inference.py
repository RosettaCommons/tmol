"""Torch CUDA allocator checks for inference on tracked coordinates."""

import pytest
import torch

import tmol
from tests.scientific.execution import setup_torch_term
from tests.scientific.score import INFERENCE_TERMS, inference_pose
from tmol_core.scoring.channels import TERM_CLASSES
from . import cuda_score_peaks


@pytest.mark.parametrize("term_class", INFERENCE_TERMS, ids=TERM_CLASSES.__getitem__)
@pytest.mark.parametrize("inference", [False, True])
def test_tracked_inference_allocates_no_derivative_scratch(
    term_class, inference, ubq_pdb, disulfide_pdb, default_database, torch_device
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA allocator statistics required")
    pose = inference_pose(tmol, torch_device, ubq_pdb, disulfide_pdb)
    term = setup_torch_term(TERM_CLASSES[term_class], default_database, pose)
    scorer = term.render_whole_pose_scoring_module(pose)
    tracked = pose.coords.detach().requires_grad_(True)
    with torch.inference_mode() if inference else torch.no_grad():
        (expected, detached_peak), (actual, tracked_peak) = cuda_score_peaks(
            scorer, tracked
        )
    torch.testing.assert_close(actual, expected)
    assert tracked_peak <= detached_peak
    assert tracked.requires_grad
