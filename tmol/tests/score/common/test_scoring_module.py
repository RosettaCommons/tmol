"""Tests for shared rendered-scoring module behavior."""

import torch

from tmol import pose_stack_from_file
from tmol.score.common._scoring_module import (
    TermScoringModule,
    TermWholePoseScoringModule,
)


def test_float64_static_parameters_are_built_lazily() -> None:
    module = TermScoringModule(
        "test",
        [torch.tensor([1.0], dtype=torch.float32)],
        lambda *args: args,
    )
    module.common_parameters = []
    module._build_static_tails(False)

    assert module._static_tail_f64 is None

    tail_f32 = module._static_tail_for_coords(torch.zeros(1))
    assert tail_f32[0].dtype == torch.float32
    assert module._static_tail_f64 is None

    coords = torch.zeros(1, dtype=torch.float64)
    with torch.inference_mode():
        tail_f64 = module._static_tail_for_coords(coords)
    assert tail_f64[0].dtype == torch.float64
    assert not tail_f64[0].is_inference()
    assert module._static_tail_for_coords(coords) is tail_f64

    weight = module.term_parameters[0].requires_grad_()
    for value in (1, 2):
        scale = module._static_tail_for_coords(coords)[0]
        assert scale.item() == value
        assert torch.autograd.grad(scale.sum(), weight)[0].item() == 1
        with torch.no_grad():
            weight.add_(1)
    weight.requires_grad_(False)
    assert module._static_tail_for_coords(coords)[0].item() == 3
    weight.add_(1)
    assert module._static_tail_for_coords(coords)[0].item() == 4


def test_render_keeps_trainable_tensor_connected():
    scale = torch.tensor([2.0], requires_grad=True)
    module = TermScoringModule("test", [3 * scale], lambda *args: args)
    module.common_parameters = []
    module._build_static_tails(False)
    value = module._static_tail_for_coords(torch.zeros(1, dtype=torch.float64))[0]
    (grad,) = torch.autograd.grad(value.sum(), scale)
    torch.testing.assert_close(grad, torch.full_like(scale, 3.0))


def test_custom_scorer_can_enable_grad_in_no_grad(ubq_pdb, torch_device):
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=2,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )

    def custom_score(coords, *args):
        with torch.enable_grad():
            score = coords.square().sum()
            (derivative,) = torch.autograd.grad(score, coords)
        return derivative.sum(), None

    module = TermWholePoseScoringModule("custom", pose, [], custom_score)
    coords = pose.coords.reshape(-1, 3).detach().requires_grad_(True)
    with torch.no_grad():
        actual = module(coords)
    torch.testing.assert_close(actual, 2 * coords.detach().sum())
    assert coords.requires_grad


def test_rotamer_scoring_module_returns_tuple() -> None:
    from tmol.score.common._scoring_module import (
        TermRotamerScoringModule,
        _RotamerInputs,
    )

    dummy = torch.zeros((1,), dtype=torch.int32)
    common = (dummy,) * 8
    rot_inputs = _RotamerInputs(common=common, dispatch=())
    for accepts_shared in (False, True):
        module = TermRotamerScoringModule(
            "test",
            rot_inputs,
            [],
            lambda *args: [torch.zeros((1, 1)), torch.zeros((3, 1), dtype=torch.int64)],
            None,
            accepts_shared_dispatch=accepts_shared,
        )
        out = module(torch.zeros((1, 1, 3)))
        assert isinstance(out, tuple) and len(out) == 2
