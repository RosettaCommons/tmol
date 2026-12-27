"""Torch module, higher-order autograd, and CUDA graph contracts."""

import attr
import numpy as np
import pytest
import torch

from tests.scientific.execution import setup_torch_term
from tests.scientific.score import sugar_pucker_cycle
from tmol import ParameterDatabase, pose_stack_from_file
from tmol.score import NaTorsionEnergyTerm


def _term_and_pose(pdb, torch_device):
    ps = pose_stack_from_file(
        pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    return (
        setup_torch_term("NaTorsionEnergyTerm", ParameterDatabase.get_default(), ps),
        ps,
    )


@pytest.mark.parametrize("amplitude", [0.15, 0.35])
def test_pucker_slots_match_parameter_import(amplitude, torch_device):
    from tmol.score.na_torsion import pucker_weights
    from tmol.support.scoring._na_torsion_param_import import (
        PUCKER_TEMPERATURE,
        RING,
        _sugar_pucker,
    )

    xyz, expected = sugar_pucker_cycle(amplitude)
    imported = [_sugar_pucker(dict(zip(RING, ring))) for ring in xyz]
    assert set(expected) == set(range(10))
    np.testing.assert_array_equal(imported, expected)

    for temperature in (PUCKER_TEMPERATURE, 0.001):
        weights = pucker_weights(torch.tensor(xyz, device=torch_device), temperature)
        np.testing.assert_array_equal(weights.argmax(-1).cpu().numpy(), expected)


def test_block_pair_higher_derivatives(dna_pdb, torch_device):
    """Check a Hessian-vector product against differences of native gradients."""
    term, ps = _term_and_pose(dna_pdb, torch_device)
    score = term.render_block_pair_scoring_module(ps)
    coords = ps.coords.double().requires_grad_()
    direction = torch.sin(
        torch.arange(coords.numel(), device=torch_device, dtype=coords.dtype)
    ).reshape_as(coords)
    direction = direction / direction.norm()

    def gradient(x, create_graph=False):
        return torch.autograd.grad(score(x).sum(), x, create_graph=create_graph)[0]

    (second,) = torch.autograd.grad(gradient(coords, True), coords, direction)
    step = 1e-5
    finite_diff = (
        gradient(coords + step * direction) - gradient(coords - step * direction)
    ) / (2 * step)
    torch.testing.assert_close(second, finite_diff, rtol=1e-4, atol=1e-5)
    assert second.abs().max() > 0


def test_trainable_table_gradient(dna_pdb, torch_device):
    """Whole-pose and per-block reductions must both differentiate the tables."""
    term, ps = _term_and_pose(dna_pdb, torch_device)

    def gradient(render):
        scorer = render(ps)
        means = next(
            p
            for p in scorer.term_parameters
            if isinstance(p, torch.Tensor) and p.is_floating_point()
        )
        means.requires_grad_(True)
        return torch.autograd.grad(scorer(ps.coords).sum(), means)[0]

    whole = gradient(term.render_whole_pose_scoring_module)
    blocks = gradient(term.render_block_pair_scoring_module)
    assert whole.abs().max() > 0
    torch.testing.assert_close(whole, blocks)


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb", "protein_dna_pdb"])
def test_native_cuda_pose_scoring_is_graph_capture_safe(
    fixture, request, default_database, torch_device
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph capture requires CUDA")

    from tmol import PoseStackBuilder
    from tmol import ScoreFunction

    ps1 = pose_stack_from_file(
        request.getfixturevalue(fixture),
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    ps = PoseStackBuilder.from_poses([ps1] * 3, device=torch_device)
    sfxn = ScoreFunction(default_database, device=torch_device)
    for score_type in NaTorsionEnergyTerm.score_types():
        sfxn.set_weight(score_type, 1.0)

    eager = sfxn.render_whole_pose_scoring_module(ps)
    graphed = sfxn.render_whole_pose_scoring_module(ps, cuda_graph="both")
    eager_coords = ps.coords.detach().clone().requires_grad_(True)
    graph_coords = ps.coords.detach().clone().requires_grad_(True)
    eager_score = eager(eager_coords)
    graph_score = graphed(graph_coords)
    (eager_grad,) = torch.autograd.grad(eager_score.sum(), eager_coords)
    (graph_grad,) = torch.autograd.grad(graph_score.sum(), graph_coords)

    torch.testing.assert_close(graph_score, eager_score)
    torch.testing.assert_close(graph_grad, eager_grad)


@pytest.mark.parametrize("pose_slots,type_slots", [(0, 0), (0, 1), (1, 0)])
def test_pose_and_rotamer_indices_without_connections(
    torch_device, pose_slots, type_slots
):
    from tmol.score.na_torsion._na_torsion_energy_term import (
        _pose_indices,
        _rotamer_indices,
    )

    def ints(value):
        return torch.tensor(value, dtype=torch.int32, device=torch_device)

    base, types, offsets = ints([0]), ints([[0]]), ints([[0]])
    uaids = ints(
        [
            [
                [[0, -1, 0], [1, -1, 0], [2, -1, 0], [0, -1, 0]],
                [[0, -1, 0], [-1, 0, 0], [1, -1, 0], [2, -1, 0]],
            ]
        ]
    )
    ring, down = ints([[0, 1, 2, 0, 1]]), ints([-1])

    def indices(n_pose_slots, n_type_slots):
        connections = torch.full(
            (1, 1, n_pose_slots, 2), -1, dtype=torch.int32, device=torch_device
        )
        downstream = torch.full(
            (1, n_type_slots, 3), -1, dtype=torch.int32, device=torch_device
        )
        pose = _pose_indices(
            types.flatten(),
            base,
            uaids,
            ring,
            down,
            downstream,
            offsets,
            connections,
            3,
        )
        rot = _rotamer_indices(
            types.flatten(),
            ints([0]),
            ints([0]),
            ints([0]),
            ints([[0]]),
            types,
            connections,
            downstream,
            base,
            uaids,
            ring,
            down,
        )
        return pose, rot

    actual = indices(pose_slots, type_slots)
    expected = indices(1, 1)
    for a, e in zip(actual, expected):
        for tensor, reference in zip(a, e):
            torch.testing.assert_close(tensor, reference, rtol=0, atol=0)
        assert bool((a[-1] == -1).all())
    assert actual[0][3].tolist() == [[[True, False]]]
    assert actual[1][4].tolist() == [[True, False]]


def test_native_torsion_periodic_means_and_strided_coords(dna_pdb, torch_device):
    """Shifting a bin mean by whole turns preserves its energy and gradient."""
    term, pose = _term_and_pose(dna_pdb, torch_device)
    means = term.params.backbone_means.round()
    term.params = attr.evolve(term.params, backbone_means=means)
    scorer = term.render_block_pair_scoring_module(pose)
    coords = pose.coords.double().transpose(-1, -2).contiguous().transpose(-1, -2)
    coords.requires_grad_(True)
    assert not coords.is_contiguous()

    def evaluate(module):
        values = module(coords)
        return values, torch.autograd.grad(values.sum(), coords)[0]

    expected = evaluate(scorer)
    # Integer means stay exactly representable in both float32 parameter tables.
    term.params = attr.evolve(term.params, backbone_means=means + 1440.0)
    actual = evaluate(term.render_block_pair_scoring_module(pose))
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, rtol=1e-12, atol=1e-12)
