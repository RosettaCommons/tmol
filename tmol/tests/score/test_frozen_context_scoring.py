"""Torch inference, CUDA graph and optimizer reuse with frozen blocks."""

import pytest
import torch

from tests.scientific.score.masks import atom_mask, block_mask
from tmol import pose_stack_from_file
from tmol.score import beta2016_score_function


@pytest.fixture
def pose(ubq_pdb, default_database, torch_device):
    return pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=0,
        residue_end=20,
        optimize_hydrogens=False,
    )


@pytest.mark.parametrize("offload", ["0", "1"])
def test_inference_weights_can_change(pose, default_database, monkeypatch, offload):
    from tmol.score._mps_offload import mps_offload_enabled

    monkeypatch.setenv("TMOL_MPS_OFFLOAD", offload)
    if offload == "1" and (pose.device.type != "cpu" or not mps_offload_enabled()):
        pytest.skip("requires Metal offload")
    with torch.inference_mode():
        sfxn = beta2016_score_function(param_db=default_database, device=pose.device)
        scorer = sfxn.render_whole_pose_scoring_module(
            pose, movable_blocks=block_mask(pose, [5])
        )
        original = sfxn.weights_tensor().clone()
        before = scorer(pose.coords)
        assert before.isfinite().all() and before.abs().sum() > 0
        scorer.weights.zero_()
        torch.testing.assert_close(scorer(pose.coords), torch.zeros_like(before))
        torch.testing.assert_close(sfxn.weights_tensor(), original)
        # A tensor created here has no version counter for cache invalidation.
        scorer.weights = original.reshape_as(scorer.weights) * 0.5
        torch.testing.assert_close(scorer(pose.coords), before * 0.5)
        scorer.weights.zero_()
        torch.testing.assert_close(scorer(pose.coords), torch.zeros_like(before))
    coords = pose.coords.detach().requires_grad_()
    (grad,) = torch.autograd.grad(scorer(coords, sum_terms=False).sum(), coords)
    torch.testing.assert_close(grad, torch.zeros_like(coords))

    # Shared setup from the inference call must remain usable by autograd.
    twin = sfxn.render_whole_pose_scoring_module(pose)
    coords = pose.coords.detach().clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(twin(coords).sum(), coords)
    assert gradient.isfinite().all() and gradient.abs().sum() > 0


@pytest.mark.parametrize("kinematic", [False, True])
def test_masked_network_reuse_checks_frozen_coordinates(
    pose, default_database, kinematic
):
    import attr
    from tmol_core.kinematics.fold_forest import FoldForest
    from tmol.kinematics._kinematics import MoveMap
    from tmol.optimization._minimizers import (
        _build_kinforest_network,
        CartesianSfxnNetwork,
    )
    from tmol.score._score_types import ScoreType

    sfxn = beta2016_score_function(device=pose.device, param_db=default_database)
    mask = atom_mask(pose, [5])
    if kinematic:
        forest = FoldForest.reasonable_fold_forest(pose)
        moves = MoveMap.from_pose_stack(pose)
        network = _build_kinforest_network(
            pose, sfxn, forest, moves, movable_blocks=mask
        )
        reset_args = (forest, moves)
        reset_kwargs = {"movable_blocks": mask}
    else:
        network = CartesianSfxnNetwork(sfxn, pose, mask)
        reset_args = (mask,)
        reset_kwargs = {}
    sfxn.set_weight(
        ScoreType.fa_ljrep, float(sfxn.get_weight(ScoreType.fa_ljrep)) * 0.1
    )
    assert network._reset(sfxn, pose, *reset_args, **reset_kwargs)
    full = sfxn.render_whole_pose_scoring_module(pose)
    torch.testing.assert_close(
        network(), full(network.full_coords), rtol=1e-5, atol=1e-3
    )

    moved = pose.coords.clone()
    moved[mask] += 0.2
    assert network._reset(
        sfxn, attr.evolve(pose, coords=moved), *reset_args, **reset_kwargs
    )
    moved[:, 0, 0] += 0.3
    assert not network._reset(
        sfxn, attr.evolve(pose, coords=moved), *reset_args, **reset_kwargs
    )


def test_graph_module_restores_frozen_energy(pose, torch_device, monkeypatch):
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "0")
    sfxn = beta2016_score_function(device=torch_device)
    full = sfxn.render_whole_pose_scoring_module(pose)
    masked = sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=block_mask(pose, [5])
    )
    with torch.no_grad():
        torch.testing.assert_close(
            masked._graph_capturable_module(pose.coords)(pose.coords),
            full(pose.coords),
            rtol=1e-5,
            atol=1e-3,
        )
    weights = masked.weights.requires_grad_()
    captured = masked._graph_capturable_module(pose.coords)
    (grad,) = torch.autograd.grad(captured(pose.coords).sum(), weights)
    torch.testing.assert_close(grad, masked.unweighted_scores(pose.coords))


def test_replacing_weights_updates_the_movable_and_frozen_scores(
    pose, torch_device, default_database
):
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    scorer = sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=block_mask(pose, [5])
    )
    lanes = scorer.unweighted_scores(pose.coords)
    scorer.weights = torch.nn.Parameter(0.5 * scorer.weights)
    energy = scorer(pose.coords)
    (grad,) = torch.autograd.grad(energy.sum(), scorer.weights)
    torch.testing.assert_close(
        energy, (lanes * scorer.weights).sum(0), atol=1e-3, rtol=1e-5
    )
    torch.testing.assert_close(grad, lanes.sum(1, keepdim=True), atol=1e-3, rtol=1e-5)


def test_frozen_scores_restore_term_lanes_after_reweighting(
    pose, torch_device, default_database
):
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    mask = block_mask(pose, [5])
    full = sfxn.render_whole_pose_scoring_module(pose)
    masked = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mask)
    with torch.no_grad():
        original = masked.weights[0].clone()
        full.weights[0].fill_(0.37)
        torch.testing.assert_close(masked.weights[0], original)
        masked.weights[0].fill_(0.37)
        for sum_terms in (True, False):
            for apply_weights in (True, False):
                torch.testing.assert_close(
                    masked(pose.coords, sum_terms, apply_weights),
                    full(pose.coords, sum_terms, apply_weights),
                    rtol=1e-5,
                    atol=1e-3,
                )
        torch.testing.assert_close(
            masked.unweighted_scores(pose.coords),
            full.unweighted_scores(pose.coords),
            rtol=1e-5,
            atol=1e-3,
        )


def test_frozen_cartesian_reset_rejects_changed_context(pose, torch_device):
    import attrs
    from tmol.optimization._minimizers import CartesianSfxnNetwork

    sfxn = beta2016_score_function(device=torch_device)
    mask = atom_mask(pose, [5])
    network = CartesianSfxnNetwork(sfxn, pose, coord_mask=mask)
    moved = pose.coords.clone()
    moved[mask] += 0.1
    assert network._reset(sfxn, attrs.evolve(pose, coords=moved), mask)
    moved[atom_mask(pose, [17])] += 0.7
    assert not network._reset(sfxn, attrs.evolve(pose, coords=moved), mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
def test_masked_cuda_graph_agrees_with_eager(ubq_pdb):
    device = torch.device("cuda")
    pose = pose_stack_from_file(
        ubq_pdb, device=device, residue_end=20, optimize_hydrogens=False
    )
    mask = block_mask(pose, [5])
    sfxn = beta2016_score_function(device=device)
    eager = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mask)
    graph = sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=mask, cuda_graph="both"
    )
    x = pose.coords.detach().requires_grad_(True)
    with torch.no_grad():
        torch.testing.assert_close(graph(x), eager(x), rtol=1e-5, atol=1e-3)
    assert graph.enable_cuda_graphs(x) is graph
    expected, actual = eager(x), graph(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-3)
    (actual_grad,) = torch.autograd.grad(actual.sum(), x)
    (expected_grad,) = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-3)

    # A new buffer invalidates both captures. A later explicit capture may
    # bind the new weights and must still see in-place edits.
    graph.weights = torch.nn.Parameter(graph.weights * 0.5, requires_grad=False)
    with torch.no_grad():
        torch.testing.assert_close(graph(x), expected * 0.5, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(graph(x), expected * 0.5, rtol=1e-5, atol=1e-3)
    graph.enable_cuda_graphs(x)
    graph.weights.mul_(0.5)
    (grad,) = torch.autograd.grad(graph(x).sum(), x)
    torch.testing.assert_close(grad, expected_grad * 0.25, rtol=1e-4, atol=1e-3)


def test_kinematic_reset_checks_declared_mask_and_frozen_coordinates(
    pose, torch_device
):
    import attrs
    from tmol_core.kinematics.fold_forest import FoldForest
    from tmol.kinematics._kinematics import MoveMap
    from tmol.optimization._minimizers import _build_kinforest_network

    sfxn = beta2016_score_function(device=torch_device)
    ff = FoldForest.reasonable_fold_forest(pose)
    mm = MoveMap.from_pose_stack(pose)
    mask = block_mask(pose, [5])
    mm.set_move_all_sc_tors_for_blocks(mask.bool())
    net = _build_kinforest_network(pose, sfxn, ff, mm, movable_blocks=mask)
    assert net._reset(sfxn, pose, ff, mm, movable_blocks=mask)
    assert not net._reset(sfxn, pose, ff, mm, movable_blocks=block_mask(pose, [6]))
    coords = pose.coords.clone()
    coords[atom_mask(pose, [17])] += 0.7
    assert not net._reset(
        sfxn, attrs.evolve(pose, coords=coords), ff, mm, movable_blocks=mask
    )


def test_frozen_context_offset_under_inference_mode(pose, torch_device):
    mask = block_mask(pose, [5])
    with torch.inference_mode():
        sfxn_inf = beta2016_score_function(device=torch_device)
        scorer_inf = sfxn_inf.render_whole_pose_scoring_module(
            pose, movable_blocks=mask
        )
        energy_inf = scorer_inf(pose.coords)
    assert torch.isfinite(energy_inf).all()

    # Calling a normal scorer inside inference_mode must not cache an inference offset.
    sfxn = beta2016_score_function(device=torch_device)
    scorer = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mask)
    with torch.inference_mode():
        in_inf = scorer(pose.coords)
    assert scorer._cached_offset is None
    outside_inf = scorer(pose.coords)
    assert (
        scorer._cached_offset is not None and not scorer._cached_offset.is_inference()
    )
    torch.testing.assert_close(in_inf, outside_inf, atol=0.0, rtol=0.0)
    torch.testing.assert_close(energy_inf, outside_inf, atol=1e-5, rtol=1e-5)
