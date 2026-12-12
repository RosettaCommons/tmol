"""Exact owners/settings are required before bypassing packed-table setup."""

import copy

import pytest
import torch

from tmol import ScoreFunction, ScoreType, pose_stack_from_file
from tmol.score._annotation_cache import _AnnotationLRU
from tmol.score._prepared_tables import restore_scoring_tables, snapshot_scoring_tables
from tmol.tests._torch import requires_cuda


def score_function(database, device):
    score = ScoreFunction(database, device=device)
    for term, weight in (
        (ScoreType.fa_ljatr, 1.0),
        (ScoreType.fa_ljrep, 0.55),
        (ScoreType.fa_lk, 0.8),
    ):
        score.set_weight(term, weight)
    return score


def test_restore_skips_static_setup_and_keeps_independent_gradients(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    pose = pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=4, optimize_hydrogens=False
    )
    original = score_function(default_database, torch_device)
    snapshot = snapshot_scoring_tables(original, pose)
    baseline = original.render_whole_pose_scoring_module(pose)
    restored = score_function(default_database, torch_device)
    restore_scoring_tables(restored, pose, snapshot)
    caches = {
        id(value)
        for value in vars(pose.packed_block_types).values()
        if isinstance(value, _AnnotationLRU)
    }
    publish = _AnnotationLRU._publish

    def reject_packed_rebuild(cache, *args, **kwargs):
        assert (
            id(cache) not in caches
        ), "Rebuilt packed tables instead of hitting restored annotations"
        return publish(cache, *args, **kwargs)

    monkeypatch.setattr(_AnnotationLRU, "_publish", reject_packed_rebuild)
    for term in restored.all_terms():
        monkeypatch.setattr(
            term, "setup_block_type", lambda *a: pytest.fail("Rebuilt residue tables")
        )
    candidate = restored.render_whole_pose_scoring_module(pose)
    assert candidate is not baseline
    x = pose.coords.detach().double().requires_grad_()
    y = x.detach().clone().requires_grad_()
    first, second = baseline(x), candidate(y)
    (ga,) = torch.autograd.grad(first.sum(), x)
    (gb,) = torch.autograd.grad(second.sum(), y)
    torch.testing.assert_close(first, second, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(ga, gb, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize(
    "change", ["weights", "options", "database", "topology", "names"]
)
def test_restore_rejects_changed_owners_or_settings(
    ubq_pdb, default_database, torch_device, change
):
    pose = pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=4, optimize_hydrogens=False
    )
    score = score_function(default_database, torch_device)
    snapshot = snapshot_scoring_tables(score, pose)
    fresh = score_function(default_database, torch_device)
    if change == "weights":
        fresh.set_weight(ScoreType.fa_ljrep, 0.56)
    elif change == "options":
        fresh.set_option("test", True)
    elif change == "database":
        snapshot = {**snapshot, "parameter_database": copy.copy(default_database)}
    elif change == "topology":
        snapshot = {**snapshot, "block_types": tuple(reversed(snapshot["block_types"]))}
    else:
        snapshot = {**snapshot, "annotations": (("device", torch.device("cpu")),)}
    with pytest.raises(ValueError, match="Packed scoring|Invalid packed"):
        restore_scoring_tables(fresh, pose, snapshot)


@requires_cuda
def test_snapshot_waits_for_its_producer_stream(ubq_pdb, default_database):
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.stream(producer):
        pose = pose_stack_from_file(
            ubq_pdb, device=device, residue_end=4, optimize_hydrogens=False
        )
        snapshot = snapshot_scoring_tables(
            score_function(default_database, device), pose
        )
    with torch.cuda.stream(consumer):
        score = score_function(default_database, device)
        restore_scoring_tables(score, pose, snapshot)
        result = score.render_whole_pose_scoring_module(pose)(pose.coords)
    consumer.synchronize()
    expected = score_function(
        default_database, device
    ).render_whole_pose_scoring_module(pose)(pose.coords)
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-8)
