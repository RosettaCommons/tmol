"""Tests for on-device RefEnergyTerm attributes and whole-pose render caching."""

import torch

import tmol
from tmol import (
    PoseStackBuilder,
    ScoreFunction,
    ScoreType,
    beta2016_score_function,
)
from tmol.score import RefEnergyTerm
from tmol.score._score_function import _WHOLE_POSE_CACHE_MAXSIZE
from tmol_core.scoring.ref import reference_energies


def test_ref_energy_on_device_matches_host_reference_energies(
    default_database, torch_device
):
    poses = [
        tmol.extended_pose_stack_from_sequences("LSVA", device=torch_device),
        tmol.extended_pose_stack_from_sequences("ACDEFGH", device=torch_device),
    ]
    pose_stack = PoseStackBuilder.from_poses(poses, device=torch_device)
    assert (pose_stack.block_type_ind < 0).any()

    term = RefEnergyTerm(default_database, device=torch_device)
    term.setup_packed_block_types(pose_stack.packed_block_types)
    block_values, pose_values, values = term.get_score_term_attributes(pose_stack)

    expected_blocks, expected_poses = reference_energies(
        pose_stack.block_type_ind.detach().cpu().numpy(),
        values.detach().cpu().numpy(),
    )
    assert block_values.device == torch_device
    assert pose_values.device == torch_device
    torch.testing.assert_close(
        block_values,
        torch.as_tensor(expected_blocks, device=torch_device),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        pose_values,
        torch.as_tensor(expected_poses, device=torch_device).unsqueeze(0),
        atol=0.0,
        rtol=0.0,
    )


def test_whole_pose_render_cache_isolation_and_invalidation(
    default_database, torch_device
):
    pose_a = tmol.extended_pose_stack_from_sequences("LSVA", device=torch_device)
    pose_b = tmol.extended_pose_stack_from_sequences("ISVA", device=torch_device)
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)

    scorer1 = sfxn.render_whole_pose_scoring_module(pose_a)
    scorer2 = sfxn.render_whole_pose_scoring_module(pose_a)
    assert len(sfxn._whole_pose_cache) == 1
    assert scorer1 is not scorer2
    torch.testing.assert_close(
        scorer1(pose_a.coords), scorer2(pose_a.coords), atol=0.0, rtol=0.0
    )

    # Coordinate-only replacement still hits the topology cache.
    shifted = pose_a.replace(coords=pose_a.coords + 0.1)
    scorer_shifted = sfxn.render_whole_pose_scoring_module(shifted)
    assert len(sfxn._whole_pose_cache) == 1
    torch.testing.assert_close(
        scorer_shifted(shifted.coords), scorer1(shifted.coords), atol=0.0, rtol=0.0
    )

    # Distinct same-shape poses coexist in the LRU without thrashing.
    scorer_b = sfxn.render_whole_pose_scoring_module(pose_b)
    assert len(sfxn._whole_pose_cache) == 2
    assert not torch.allclose(scorer_b(pose_b.coords), scorer1(pose_a.coords))

    # Hooks and Ref parameter mutations on one clone must not leak to siblings or future renders.
    hook_calls = 0

    def bump(module, inputs, output):
        nonlocal hook_calls
        hook_calls += 1
        return output + 3.0

    ref1 = next(t for t in scorer1.term_modules if t.classname == "Ref")
    with ref1.register_forward_hook(bump):
        base = scorer2(pose_a.coords)
        assert hook_calls == 0
        hooked = scorer1(pose_a.coords)
        assert hook_calls == 1
        torch.testing.assert_close(hooked, base + 3.0 * sfxn.get_weight(ScoreType.ref))

    with torch.no_grad():
        ref1.term_parameters[1].add_(5.0)
    scorer3 = sfxn.render_whole_pose_scoring_module(pose_a)
    torch.testing.assert_close(
        scorer3(pose_a.coords), scorer2(pose_a.coords), atol=0.0, rtol=0.0
    )

    # Weight changes update new renders without mutating previously rendered scorers.
    before_weight_change = scorer3(pose_a.coords)
    old_ref_w = float(sfxn.get_weight(ScoreType.ref))
    sfxn.set_weight(ScoreType.ref, old_ref_w + 1.0)
    scorer_reweighted = sfxn.render_whole_pose_scoring_module(pose_a)
    torch.testing.assert_close(
        scorer3(pose_a.coords), before_weight_change, atol=0.0, rtol=0.0
    )
    assert not torch.allclose(scorer_reweighted(pose_a.coords), before_weight_change)

    # In-place topology edits invalidate the cached entry.
    mutated = pose_a.clone()
    before_mut = sfxn.render_whole_pose_scoring_module(mutated)(mutated.coords)
    mutated.block_type_ind.copy_(pose_b.block_type_ind)
    after_mut = sfxn.render_whole_pose_scoring_module(mutated)(mutated.coords)
    assert not torch.allclose(before_mut, after_mut)


def test_whole_pose_render_cache_respects_option_and_ref_override_edits(
    default_database, torch_device
):
    pose = tmol.extended_pose_stack_from_sequences("LSVA", device=torch_device)
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.ref, 1.0)

    override = {"LEU": 10.0}
    sfxn.set_options({"ref_weights": override})
    first = sfxn.render_whole_pose_scoring_module(pose)(pose.coords)

    override["LEU"] = 25.0
    second = sfxn.render_whole_pose_scoring_module(pose)(pose.coords)
    torch.testing.assert_close(second, first + 15.0)


def test_whole_pose_render_cache_is_bounded(default_database, torch_device):
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.ref, 1.0)
    base = tmol.extended_pose_stack_from_sequences("LSVA", device=torch_device)
    for _ in range(_WHOLE_POSE_CACHE_MAXSIZE + 4):
        sfxn.render_whole_pose_scoring_module(base.clone())
    assert len(sfxn._whole_pose_cache) == _WHOLE_POSE_CACHE_MAXSIZE
