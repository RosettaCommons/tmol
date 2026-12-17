"""Matched L and D peptide fixtures for scoring, sampling and packing."""

import numpy as np

from tests.data import data_path
from tmol_core.backend import get_backend
from tmol_core.pack.samplers import FixedAAChiSampler, IncludeCurrentSampler
from tmol_core.pack.task import PackerTask, SetPackerTask
from tmol_core.runtime import backend_for_device, to_numpy


def mirror_atoms(api, side):
    return api.atom_array_from_file(data_path("ncaa_fixtures", f"6dmz_mod_{side}.cif"))


def mirror_pose(side, database, device, hydrogen_policy="preserve"):
    api = get_backend(backend_for_device(device).name)
    array = mirror_atoms(api, side)
    if hydrogen_policy == "rebuild":
        array = array[~np.isin(array.element, ["H", "D"])]
    return api.pose_stack_from_atom_array(
        array,
        device=device,
        param_db=database,
        optimize_hydrogens=False,
        ligand_hydrogens="input" if hydrogen_policy == "preserve" else "names",
    )


def mirror_pair(database, device):
    poses = [mirror_pose(side, database, device) for side in ("l", "d")]
    # Preparation may reorder atoms even when input order matches.
    left, right = poses
    assert left.max_n_blocks == right.max_n_blocks
    for b in range(left.max_n_blocks):
        assert [a.name for a in left.block_type(0, b).atoms] == [
            a.name for a in right.block_type(0, b).atoms
        ]
    np.testing.assert_array_equal(to_numpy(left.coords), -to_numpy(right.coords))
    return poses


def mirror_task(pose, database, *, expanded=False):
    task = PackerTask(pose)
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(
        backend_for_device(pose.device).dunbrack_sampler(database, device=pose.device)
    )
    if expanded:
        task.or_expand_chi(0)
        task.or_expand_chi(1)
    return task


def build_mirror_rotamers(api, database, device, side, *, expanded=False):
    pose = mirror_pose(side, database, device)
    task = mirror_task(pose, database, expanded=expanded)
    return api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), database.chemical
    )
