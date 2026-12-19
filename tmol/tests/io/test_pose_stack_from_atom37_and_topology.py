from operator import attrgetter

import numpy as np
import torch

from tmol.io import (
    prepare_atom37_pose_builder,
    build_context_from_atom_array,
    pose_stack_from_atom37_and_topology,
)
from tests.scientific.io.atom37 import atomized_atom37, first_residues


def test_prepared_atom37_builder_is_reusable_and_differentiable(
    biotite_1ubq, torch_device
):
    structure, atom37 = atomized_atom37(first_residues(biotite_1ubq, 2), torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)
    builder = prepare_atom37_pose_builder(structure, context)

    first_coords = atom37.detach().clone().requires_grad_(True)
    first_pose = builder(first_coords, optimize_hydrogens=False)
    cached_pose = next(iter(builder._pose_topologies.values())).pose_stack
    assert cached_pose.coords.grad_fn is None
    assert first_pose.packed_block_types is context.packed_block_types
    assert cached_pose.packed_block_types is context.packed_block_types
    structural_tensors = (
        "coords",
        "block_coord_offset",
        "block_coord_offset64",
        "inter_residue_connections",
        "inter_residue_connections64",
        "inter_block_bondsep.near_blocks",
        "inter_block_bondsep.bondsep",
        "block_type_ind",
        "block_type_ind64",
        "chain_id",
        "chain_id64",
    )
    for name in structural_tensors:
        tensor = attrgetter(name)
        assert tensor(first_pose).data_ptr() != tensor(cached_pose).data_ptr()
    assert not np.shares_memory(
        first_pose.pdb_info.residue_labels, cached_pose.pdb_info.residue_labels
    )
    assert not np.shares_memory(
        first_pose.pdb_info.atom_occupancy, cached_pose.pdb_info.atom_occupancy
    )
    first_snapshot = first_pose.coords.detach().clone()
    first_pose.coords[first_pose.real_atoms].sum().backward()
    assert torch.count_nonzero(first_coords.grad) > 0

    first_pose.block_type_ind.fill_(-1)
    first_pose.block_coord_offset.add_(100)
    first_pose.inter_residue_connections.fill_(42)
    first_pose.pdb_info.residue_labels.fill(-100)
    first_pose.pdb_info.residue_insertion_codes.fill("X")
    first_pose.pdb_info.chain_labels.fill("Z")
    first_pose.pdb_info.atom_occupancy.fill(-1)
    first_pose.pdb_info.atom_b_factor.fill(-1)

    second_coords = atom37.detach().clone()
    second_coords[:, :, 1] += 1
    second_coords.requires_grad_(True)
    second_pose = builder(second_coords, optimize_hydrogens=False)
    expected_second = pose_stack_from_atom37_and_topology(
        second_coords, structure, context, optimize_hydrogens=False
    )
    assert second_pose.packed_block_types is context.packed_block_types
    torch.testing.assert_close(first_pose.coords, first_snapshot)
    for name in structural_tensors:
        tensor = attrgetter(name)
        torch.testing.assert_close(tensor(second_pose), tensor(expected_second))
        assert tensor(second_pose).data_ptr() != tensor(cached_pose).data_ptr()
        assert tensor(second_pose).data_ptr() != tensor(first_pose).data_ptr()
    for name in (
        "residue_labels",
        "residue_insertion_codes",
        "chain_labels",
        "atom_occupancy",
        "atom_b_factor",
    ):
        actual_metadata = getattr(second_pose.pdb_info, name)
        np.testing.assert_array_equal(
            actual_metadata, getattr(expected_second.pdb_info, name)
        )
        assert not np.shares_memory(
            actual_metadata, getattr(cached_pose.pdb_info, name)
        )
        assert not np.shares_memory(actual_metadata, getattr(first_pose.pdb_info, name))
    second_pose.coords[second_pose.real_atoms].sum().backward()
    assert torch.count_nonzero(second_coords.grad) > 0

    batched_coords = second_coords.detach().expand(2, -1, -1, -1).clone()
    batched_pose = builder(batched_coords, optimize_hydrogens=False)
    expected_batched = pose_stack_from_atom37_and_topology(
        batched_coords, structure, context, optimize_hydrogens=False
    )
    torch.testing.assert_close(batched_pose.coords, expected_batched.coords)
    assert set(builder._pose_topologies) == {1, 2}

    oxygen = int(np.flatnonzero(structure.atom_name == "O")[0])
    nonfinite_coords = second_coords.detach().clone()
    nonfinite_coords[:, oxygen, 1] = torch.nan
    actual_nonfinite = builder(nonfinite_coords, optimize_hydrogens=False)
    expected_nonfinite = pose_stack_from_atom37_and_topology(
        nonfinite_coords, structure, context, optimize_hydrogens=False
    )
    torch.testing.assert_close(actual_nonfinite.coords, expected_nonfinite.coords)

    for batch_size in (3, 4, 5):
        builder(
            second_coords.detach().expand(batch_size, -1, -1, -1),
            optimize_hydrogens=False,
        )
    assert set(builder._pose_topologies) == {1, 3, 4, 5}


def test_prepared_atom37_builder_falls_back_for_ambiguous_histidine_hydrogen(
    biotite_1ubq, torch_device
):
    structure = biotite_1ubq[biotite_1ubq.res_name == "HIS"].copy()
    structure.atom_name[structure.atom_name == "HE2"] = "HN"
    structure, _ = atomized_atom37(structure, torch_device)
    context = build_context_from_atom_array(structure, device=torch_device)

    builder = prepare_atom37_pose_builder(structure, context)

    assert not builder._topology_cache_safe
