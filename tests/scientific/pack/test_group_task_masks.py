"""Task masks constrain coupled geometry before rotamers are enumerated."""

import numpy as np
import pytest

from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy
from .groups import (
    assert_geometry,
    assert_preserved,
    block_atoms,
    conformer_coords,
    find_groups,
    group_counts,
    group_task,
    linked_pose,
    masked_task,
)


@pytest.fixture(params=["free", "cycle", "external"])
def group_pose(request, device):
    return linked_pose(request.param, device)


@pytest.mark.parametrize("mode", ["packing", "sampler"])
@pytest.mark.parametrize("fixed_owners", [(0,), (1,), (2,), (0, 2), (0, 1, 2)])
def test_masks_preserve_frozen_members_and_group_geometry(
    api, group_pose, mode, fixed_owners
):
    pose, context = group_pose
    task, sampler, group = masked_task(pose, context, mode, fixed_owners)
    concrete = SetPackerTask.from_packer_task(task)
    pose, rotamers = api.pack.build_rotamers(
        pose, concrete, context.parameter_database.chemical
    )
    counts = group_counts(rotamers, group)
    for owner in fixed_owners:
        assert counts[owner] == 1
    active_counts = [n for o, n in enumerate(counts) if o not in fixed_owners]
    assert len(set(active_counts)) <= 1
    coordinates = conformer_coords(pose, rotamers, group, counts)
    for owner in fixed_owners:
        atoms = block_atoms(pose, group.blocks[owner])
        assert_preserved(coordinates[0, atoms], to_numpy(pose.coords)[0, atoms])
    assert_geometry(pose, coordinates, group.blocks)
    if fixed_owners == (0, 1, 2):
        counts, mapping, samples = sampler.create_samples_for_poses(pose, concrete)
        assert not counts.any()
        assert to_numpy(mapping).size == 0
        if "conformer_coordinates" in samples:
            assert set(samples) == {"conformer_coordinates", "correlated_gbts"}
            assert to_numpy(samples["conformer_coordinates"]).size == 0
            assert samples["correlated_gbts"] == ()
        else:
            assert samples == dict(groups=[], plan=[], correlated_gbts=())


@pytest.mark.parametrize("fixed_owners", [(2,), (0, 2)])
def test_masked_group_budget_counts_active_and_background_rotamers(
    api, group_pose, fixed_owners
):
    pose, context = group_pose
    task, _, group = masked_task(pose, context, "packing", fixed_owners)
    # Two pendant three-state torsions + input = 10 conformers. The frozen
    # members cost one rotamer each, not ten copies of the same geometry.
    budget = (len(group) - len(fixed_owners)) * 10 + len(fixed_owners)
    task.set_chi_sample_budget(budget, budget)
    _, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), context.parameter_database.chemical
    )
    counts = group_counts(rotamers, group)
    assert counts == [1 if o in fixed_owners else 10 for o in range(len(group))]
    assert sum(counts) == budget


def test_reused_sampler_and_batched_masks_are_pose_local(api, group_pose):
    pose, context = group_pose
    _, sampler = group_task(pose, context.parameter_database)
    group = find_groups(pose)[0]

    def build(stack, fixed_by_pose):
        task = PackerTask(stack, PackerPalette())
        task.add_conformer_sampler(sampler.library_sampler)
        get_runtime().add_conjugated_group_sampler(task, stack, sampler=sampler)
        task.restrict_to_repacking()
        mask = np.zeros(stack.block_type_ind.shape, dtype=bool)
        for p, owners in enumerate(fixed_by_pose):
            mask[p, [group.blocks[o] for o in owners]] = True
        task.disable_packing_by_block_mask(
            get_runtime().from_numpy(mask, device=stack.device)
        )
        return api.pack.build_rotamers(
            stack,
            SetPackerTask.from_packer_task(task),
            context.parameter_database.chemical,
        )[1]

    masks = [(2,), (0, 1, 2), (0, 2)]
    references = [build(pose, [owners]) for owners in masks]
    # Reusing the same PBT after all atoms were fixed must restore its earlier
    # movable axes, without relying on the order tasks were constructed.
    repeated = build(pose, [masks[0]])
    np.testing.assert_allclose(
        to_numpy(repeated.coords),
        to_numpy(references[0].coords),
        atol=2e-5,
        rtol=2e-5,
        equal_nan=False,
    )
    stack = api.PoseStackBuilder.from_poses([pose] * len(masks), device=pose.device)
    batched = build(stack, masks)
    for p, reference in enumerate(references):
        np.testing.assert_array_equal(
            to_numpy(batched.n_rots_for_block)[p],
            to_numpy(reference.n_rots_for_block)[0],
        )
        np.testing.assert_allclose(
            to_numpy(batched.coords)[to_numpy(batched.pose_ind_for_atom) == p],
            to_numpy(reference.coords),
            atol=2e-5,
            rtol=2e-5,
            equal_nan=False,
        )


def test_member_without_its_own_chi_does_not_add_independent_fallback(api, group_pose):
    import attr

    pose, context = group_pose
    group = find_groups(pose)[0]
    source = pose.packed_block_types
    # Make a private sampling definition with a rigid linker. Its atoms still
    # move with upstream axes and must participate in every group conformer.
    linker = int(pose.block_type_ind[0, group.blocks[1]])
    types = [
        attr.evolve(rt, chi_samples=()) if i == linker else rt
        for i, rt in enumerate(source.active_block_types)
    ]
    restypes = api.chemical.ResidueTypeSet.from_restype_list(source.chem_db, types)
    pbt = api.PackedBlockTypes.from_restype_list(
        source.chem_db, restypes, types, device=pose.device
    )
    pose = attr.evolve(pose, packed_block_types=pbt)
    task, sampler = group_task(pose, context.parameter_database)
    assert sampler.defines_rotamers_for_residue_type(types[linker])
    _, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), context.parameter_database.chemical
    )
    counts = group_counts(rotamers, group)
    assert len(set(counts)) == 1


def test_library_free_group_preserves_entire_anchor(api, group_pose):
    pose, context = group_pose
    group = find_groups(pose)[0]
    task = PackerTask(pose, PackerPalette())
    get_runtime().add_conjugated_group_sampler(task, pose)
    task.restrict_to_repacking()
    _, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), context.parameter_database.chemical
    )
    counts = group_counts(rotamers, group)
    assert counts[0] == 1
    assert len(set(counts[1:])) == 1
    assert counts[1] > 1
    coordinates = conformer_coords(pose, rotamers, group, counts)
    atoms = block_atoms(pose, group.anchor)
    assert_preserved(coordinates[:, atoms], to_numpy(pose.coords)[0, atoms])
    assert_geometry(pose, coordinates, group.blocks)
