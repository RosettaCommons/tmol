"""Conjugated groups with chemical cycles and multiple polymer anchors.

Synthetic propylsuccinyl-linked lysines exercise topology independently of a PDB
fixture. Coordinates are embedded once from the assembled covalent molecule;
these examples are geometry/packing regressions, not fitted parameter data.
"""

import numpy as np
import pytest

from tmol_core.pack.task import SetPackerTask
from tmol_core.pose.query import _resolve_uaid
from tmol_core.runtime import get_runtime, to_numpy
from .groups import (
    FIXTURES,
    assert_geometry,
    assert_preserved,
    block_atoms,
    conformer_coords,
    find_groups,
    group_counts,
    group_pose,
    group_task,
    linked_pose,
    pose_bonds,
)


def _assert_chi(backend, pose, group, coordinates, columns, targets):
    # Resolve through the pose's UAIDs independently of the sampler's kinforest.
    bonds = pose_bonds(pose)
    for col, (owner, name, _b, _c) in enumerate(columns):
        block = group.blocks[owner]
        bt = pose.block_type(0, block)
        atoms = [_resolve_uaid(pose, 0, block, u) for u in bt.torsion_to_uaids[name]]
        assert all(tuple(sorted(edge)) in bonds for edge in zip(atoms, atoms[1:])), name
        actual = get_runtime().coord_dihedrals(
            *(backend.array(coordinates[:, a]) for a in atoms)
        )
        difference = (to_numpy(actual) - targets[:, col] + np.pi) % (2 * np.pi) - np.pi
        assert np.abs(difference).max() < 2e-4, (owner, name)


@pytest.mark.parametrize("topology", ["free", "cycle", "external"])
def test_constrained_group_builds_rotamers(api, backend, topology, device):
    pose, context = linked_pose(topology, device)
    groups = find_groups(pose)
    assert len(groups) == 1
    group = groups[0]
    assert len(group.blocks) == 3
    if topology == "cycle":
        assert len(group.links) == 3
    if topology == "external":
        assert len(group.external_links) == 2
    task, sampler = group_task(pose, context.parameter_database)
    concrete = SetPackerTask.from_packer_task(task)
    pose, rotamers = api.pack.build_rotamers(
        pose, concrete, context.parameter_database.chemical
    )
    counts = group_counts(rotamers, group)
    assert len(set(counts)) == 1
    assert (
        counts[0] > 1
    ), "The pendant branch must still sample when the core is constrained"
    assert np.isfinite(to_numpy(rotamers.coords)).all()
    all_coords = conformer_coords(pose, rotamers, group, counts)
    assert_geometry(pose, all_coords)
    library = sampler.anchor_library_chi(pose, concrete, groups)
    _, columns, targets = sampler.group_conformers(pose, library)[0]
    assert len(columns) == len({frozenset(c[2:]) for c in columns})
    _assert_chi(backend, pose, group, all_coords, columns, targets)
    if topology != "free":
        # Linker-only motions remain; neither polymer member may leave the
        # closure or its external backbone attachment to sample independently.
        for block in (0, 1) if topology == "cycle" else (1, 3):
            atoms = block_atoms(pose, block)
            assert_preserved(all_coords[:, atoms], to_numpy(pose.coords)[0, atoms])
    assert np.abs(all_coords - to_numpy(pose.coords)).max() > 0.1
    if topology != "free":
        task.set_chi_sample_budget(len(group.blocks), len(group.blocks))
        one_state = SetPackerTask.from_packer_task(task)
        _, minimal = api.pack.build_rotamers(
            pose, one_state, context.parameter_database.chemical
        )
        counts = group_counts(minimal, group)
        assert counts == [1] * len(group.blocks)
        minimal_coords = conformer_coords(pose, minimal, group, counts)
        assert_preserved(minimal_coords, to_numpy(pose.coords))


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_group_conformers_preserve_all_bonds_angles_and_chirality(
    api, backend, fixture, device
):
    pose, context = group_pose(FIXTURES[fixture], device)
    task, sampler = group_task(pose, context.parameter_database)
    concrete = SetPackerTask.from_packer_task(task)
    pose, rotamers = api.pack.build_rotamers(
        pose, concrete, context.parameter_database.chemical
    )
    groups = find_groups(pose)
    anchor_chi = sampler.anchor_library_chi(pose, concrete, groups)
    for group, columns, targets in sampler.group_conformers(pose, anchor_chi):
        counts = group_counts(rotamers, group)
        assert all(n in (1, len(targets)) for n in counts)
        coords = conformer_coords(pose, rotamers, group, counts)
        assert_geometry(pose, coords, group.blocks)
        _assert_chi(backend, pose, group, coords, columns, targets)
