"""Sampling and packing covalently linked groups as a single unit."""

import numpy as np
import pytest

from tmol_core.pack.task import SetPackerTask
from .groups import (
    FIXTURES,
    find_groups,
    group_counts,
    group_pose,
    group_task,
    linkage_lengths,
)


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_every_member_of_a_group_gets_the_same_rotamers(fixture, api, device):
    """Rotamer k of each member is group conformer k, so the counts must agree.

    If they diverge the correspondence is silently broken and the packer can
    pair one member's conformer with another's.
    """
    pose_stack, ctx = group_pose(FIXTURES[fixture], device)
    param_db = ctx.parameter_database
    task, _ = group_task(pose_stack, param_db)

    pose_stack, rotamer_set = api.pack.build_rotamers(
        pose_stack, SetPackerTask.from_packer_task(task), param_db.chemical
    )
    groups = find_groups(pose_stack)
    assert groups, "the fixture is supposed to have a conjugated group"

    for group in groups:
        counts = set(group_counts(rotamer_set, group))
        assert len(counts) == 1, (
            f"members of the group at anchor {group.anchor} disagree on how "
            f"many rotamers they have: {counts}"
        )
        assert counts.pop() > 1, "the group should be sampled, not frozen"


def test_a_group_is_sampled_as_the_product_of_its_parts(api, device):
    """The count is the anchor's library rotamers times the tree's conformers."""
    pose_stack, ctx = group_pose(FIXTURES["biotin"], device)
    param_db = ctx.parameter_database
    task, sampler = group_task(pose_stack, param_db)
    set_task = SetPackerTask.from_packer_task(task)

    # the library sampler annotates the block types when the packer runs it;
    #    asking it for chi directly means doing that first, and the per-type
    #    annotation has to precede the packed one
    pbt = pose_stack.packed_block_types
    for rt in pbt.active_block_types:
        sampler.library_sampler.annotate_residue_type(rt)
    sampler.library_sampler.annotate_packed_block_types(pbt)
    groups = find_groups(pose_stack)
    anchor_chi = sampler.anchor_library_chi(pose_stack, set_task, groups)
    enumerated = sampler.group_conformers(pose_stack, anchor_chi)
    assert enumerated, "the fixture is supposed to have a sampled group"

    for group, columns, conformers in enumerated:
        anchor_cols = [c for c in columns if c[0] == 0]
        assert anchor_cols, "the anchor's own chi belong in the product"
        n_tree = 1
        grid = conformers[:-1]
        for column, (owner, _name, _b, _c) in enumerate(columns):
            if owner != 0:
                # Budgeting may remove expansions from the residue type's
                # declared samples before constructing the retained product.
                n_tree *= np.unique(grid[:, column]).size
        # the grid is a product of the per-chi sample counts, plus the one
        #    conformer the group came in with
        assert grid.shape[0] % n_tree == 0
        assert conformers.shape[1] == len(columns)
        assert conformers.shape[0] * len(group.blocks) <= max(
            sampler.chi_sample_expanded_limit, sampler.chi_sample_limit
        )
        # An explicit task budget must survive conversion without changing
        # the sampler the caller may reuse for another pose/task.
        task.set_chi_sample_budget(1, 1)
        restricted = SetPackerTask.from_packer_task(task)
        assert restricted.chi_sample_budget == (1, 1)
        with pytest.raises(ValueError, match="Sampling budget"):
            sampler.group_conformers(
                pose_stack, anchor_chi, restricted.chi_sample_budget
            )
        assert sampler.chi_sample_limit == 1000


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_the_bond_survives_packing(fixture, api, device):
    """Every bond joining a group's blocks keeps its length through a pack."""
    pose_stack, ctx = group_pose(FIXTURES[fixture], device)
    param_db = ctx.parameter_database
    sfxn = api.beta2016_score_function(device=device, param_db=param_db)

    groups = find_groups(pose_stack)
    before = linkage_lengths(pose_stack, groups)

    task, _ = group_task(pose_stack, param_db)
    packed = api.pack_rotamers(pose_stack, sfxn, task, verbose=False)
    after = linkage_lengths(packed, groups)

    for key, length in before.items():
        assert after[key] == pytest.approx(length, abs=1e-2), (
            f"the bond between blocks {key} went from {length:.3f} to "
            f"{after[key]:.3f} A during packing"
        )
