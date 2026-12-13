"""Coordinate and gradient invariants for topology-only naming preparation."""

import pytest
import torch

from tmol.io._methyl_branches import (
    MethylBranch,
    normalize_methyl_branches,
    normalize_methyl_branches_batch,
    prepare_methyl_branch_indices,
)


@pytest.mark.parametrize("swapped", [False, True])
def test_reused_indices_keep_coordinate_decisions_and_gradients(swapped):
    plan = (MethylBranch("VAL", (0, 1, 2, 3), 1),)
    mapping = torch.arange(4)
    prepared = prepare_methyl_branch_indices(mapping, plan)
    xyz = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    if swapped:
        xyz = xyz[[0, 1, 3, 2]]
    weight = torch.arange(12).reshape(4, 3)
    outputs, gradients = [], []
    for indices in (None, prepared):
        live = xyz.clone().requires_grad_()
        out, permutation = normalize_methyl_branches(
            live, mapping, plan, prepared=indices
        )
        outputs.append((out.detach(), permutation))
        gradients.append(torch.autograd.grad((out * weight).sum(), live)[0])
    for a, b in zip(outputs[0], outputs[1], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(*gradients, rtol=0, atol=0)
    # Reusing the same plan on the opposite geometry must make a fresh decision.
    opposite = xyz[[0, 1, 3, 2]]
    a = normalize_methyl_branches(opposite, mapping, plan, prepared=prepared)[0]
    torch.testing.assert_close(a, outputs[0][0], rtol=0, atol=0)


def test_preparation_preserves_mapping_and_geometry_failures():
    plan = (MethylBranch("VAL", (0, 1, 2, 3), 1),)
    for mapping in (torch.tensor([0, 1, 2, 2]), torch.tensor([0, 1, 2, -1])):
        with pytest.raises(ValueError):
            prepare_methyl_branch_indices(mapping, plan)
    with pytest.raises(ValueError, match="Overlapping"):
        prepare_methyl_branch_indices(torch.arange(4), plan + plan)
    prepared = prepare_methyl_branch_indices(torch.arange(4), plan)
    with pytest.raises(ValueError, match="coincident"):
        normalize_methyl_branches(
            torch.zeros(4, 3), torch.arange(4), plan, prepared=prepared
        )
    with pytest.raises(ValueError, match="mapping"):
        normalize_methyl_branches(
            torch.zeros(3, 3), torch.arange(4), plan, prepared=prepared
        )


def test_stale_prepared_indices_are_rejected():
    plan = (MethylBranch("VAL", (0, 1, 2, 3), 1),)
    mapping = torch.arange(4)
    prepared = prepare_methyl_branch_indices(mapping, plan)
    xyz = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    # Identical cloned mapping still succeeds cleanly.
    out, _ = normalize_methyl_branches(xyz, mapping.clone(), plan, prepared=prepared)
    torch.testing.assert_close(out, xyz, rtol=0, atol=0)
    # Different plan (sign, packed indices, or empty) rejects stale prepared indices.
    for other_plan in (
        (MethylBranch("VAL", (0, 1, 2, 3), -1),),
        (MethylBranch("VAL", (0, 1, 3, 2), 1),),
        (),
    ):
        with pytest.raises(ValueError, match="plan"):
            normalize_methyl_branches(xyz, mapping, other_plan, prepared=prepared)
    # Reordered same-length mapping rejects stale prepared indices.
    with pytest.raises(ValueError, match="mapping"):
        normalize_methyl_branches(
            xyz, torch.tensor([0, 1, 3, 2]), plan, prepared=prepared
        )
    # In-place mutation of the original mapping tensor invalidates prepared indices.
    mutated = mapping.clone()
    prepared_mut = prepare_methyl_branch_indices(mutated, plan)
    mutated[2], mutated[3] = 3, 2
    with pytest.raises(ValueError, match="mapping"):
        normalize_methyl_branches(xyz, mutated, plan, prepared=prepared_mut)
    # Manually constructed PreparedMethylBranchIndices still validates against plan/mapping.
    from tmol.io._methyl_branches import PreparedMethylBranchIndices

    manual = PreparedMethylBranchIndices(
        torch.tensor([[0, 1, 2, 3]]), torch.tensor([1]), 4
    )
    with pytest.raises(ValueError, match="mapping"):
        normalize_methyl_branches(
            xyz, torch.tensor([0, 1, 3, 2]), plan, prepared=manual
        )
    with pytest.raises(ValueError, match="plan"):
        normalize_methyl_branches(
            xyz, mapping, (MethylBranch("VAL", (0, 1, 2, 3), -1),), prepared=manual
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_uncached_naming_accepts_host_mapping_for_cuda_coordinates():
    mapping = torch.arange(4)
    plan = (MethylBranch("VAL", (0, 1, 2, 3), 1),)
    xyz = torch.eye(4, 3, device="cuda")
    expected = normalize_methyl_branches(xyz.cpu(), mapping, plan)
    actual = normalize_methyl_branches(xyz, mapping, plan)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)


def test_batched_methyl_normalization_matches_per_pose_values_and_gradients():
    plan_a = (MethylBranch("VAL", (0, 1, 2, 3), 1),)
    plan_b = ()
    plan_c = (
        MethylBranch("VAL", (0, 1, 2, 3), -1),
        MethylBranch("LEU", (4, 5, 6, 7), 1),
    )
    map_a = torch.arange(5)
    map_b = torch.arange(3)
    map_c = torch.arange(8)
    prep_a = prepare_methyl_branch_indices(map_a, plan_a)
    prep_b = prepare_methyl_branch_indices(map_b, plan_b)
    prep_c = prepare_methyl_branch_indices(map_c, plan_c)

    xyz_a = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [2.0, 2.0, 2.0],
        ]
    )
    xyz_b = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    xyz_c = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 0.0, 1.0],
            [5.0, 1.0, 0.0],
        ]
    )

    live_single = [t.clone().requires_grad_(True) for t in (xyz_a, xyz_b, xyz_c)]
    live_batch = [t.clone().requires_grad_(True) for t in (xyz_a, xyz_b, xyz_c)]
    plans = (plan_a, plan_b, plan_c)
    maps = (map_a, map_b, map_c)
    preps = (prep_a, prep_b, prep_c)

    single_outs, single_perms = [], []
    for h, m, p, pr in zip(live_single, maps, plans, preps, strict=True):
        out, perm = normalize_methyl_branches(h, m, p, prepared=pr)
        single_outs.append(out)
        single_perms.append(perm)

    batch_outs, batch_perms = normalize_methyl_branches_batch(
        live_batch, maps, plans, prepared=preps, return_permutations=True
    )
    assert batch_perms is not None
    for so, bo, sp, bp in zip(
        single_outs, batch_outs, single_perms, batch_perms, strict=True
    ):
        torch.testing.assert_close(bo, so, rtol=0, atol=0)
        torch.testing.assert_close(bp, sp, rtol=0, atol=0)

    weights = [torch.randn_like(o) for o in single_outs]
    loss_single = sum((o * w).sum() for o, w in zip(single_outs, weights, strict=True))
    loss_batch = sum((o * w).sum() for o, w in zip(batch_outs, weights, strict=True))
    grads_single = torch.autograd.grad(loss_single, live_single)
    grads_batch = torch.autograd.grad(loss_batch, live_batch)
    for gs, gb in zip(grads_single, grads_batch, strict=True):
        torch.testing.assert_close(gb, gs, rtol=0, atol=0)

    no_perms_outs, no_perms = normalize_methyl_branches_batch(
        [xyz_a, xyz_b, xyz_c], maps, plans, prepared=preps, return_permutations=False
    )
    assert no_perms is None
    for bo, npo in zip(batch_outs, no_perms_outs, strict=True):
        torch.testing.assert_close(npo, bo.detach(), rtol=0, atol=0)

    with pytest.raises(ValueError, match="coincident"):
        normalize_methyl_branches_batch(
            [torch.zeros_like(xyz_a), xyz_b],
            (map_a, map_b),
            (plan_a, plan_b),
            prepared=(prep_a, prep_b),
        )
