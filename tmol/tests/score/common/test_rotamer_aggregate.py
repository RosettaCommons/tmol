"""Aggregate scores must not share output slots across CPU workers."""

import pytest
import torch

from tmol import pose_stack_from_file, PackerPalette, PackerTask, PoseStackBuilder
from tmol.pack import (
    SetPackerTask,
    FixedAAChiSampler,
    IncludeCurrentSampler,
    build_rotamers,
    create_dunbrack_sampler_from_database,
)
from tmol.score import (
    BackboneTorsionEnergyTerm,
    CartBondedEnergyTerm,
    GenBondedEnergyTerm,
)


@pytest.mark.parametrize(
    "term_class", [CartBondedEnergyTerm, GenBondedEnergyTerm, BackboneTorsionEnergyTerm]
)
def test_cpu_aggregate_rotamer_scores_match_serial(
    ubq_pdb, default_database, term_class
):
    device = torch.device("cpu")
    poses = [
        pose_stack_from_file(
            ubq_pdb,
            device=device,
            residue_end=n,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
        for n in (12, 17, 25)
    ]
    pose = PoseStackBuilder.from_poses(poses, device=device)
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(
        create_dunbrack_sampler_from_database(default_database, device=device)
    )
    task = SetPackerTask.from_packer_task(task)
    pose, rotamers = build_rotamers(pose, task, pose.packed_block_types.chem_db)
    term = term_class(param_db=default_database, device=device)
    for block in pose.packed_block_types.active_block_types:
        term.setup_block_type(block)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    scorer = term.render_rotamer_scoring_module(pose, rotamers)
    coords = rotamers.coords.detach().double()
    tail = scorer._static_tail_for_coords(coords)
    assert tail[-1] is True
    tail = (*tail[:-1], False)
    score = term.get_rotamer_score_term_function()
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        expected, indices = score(coords, *tail)
        assert indices.shape[1] >= 256  # Exercise parallel-dispatch eligibility.
        torch.set_num_threads(4)
        for _ in range(4):
            actual, _ = score(coords, *tail)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        torch.set_num_threads(previous_threads)

    # Detached inference, aggregate autograd and sparse backward use different
    # storage. All three must yield the same energy and the same atom weights.
    coords.requires_grad_()
    total, _ = score(coords, *tail)
    pairs, pair_indices = scorer(coords)
    torch.testing.assert_close(total, expected)
    torch.testing.assert_close(pair_indices, indices)
    torch.testing.assert_close(pairs.sum(1), total.sum(1))
    torch.testing.assert_close(
        torch.autograd.grad(pairs.sum(), coords)[0],
        torch.autograd.grad(total.sum(), coords)[0],
    )
