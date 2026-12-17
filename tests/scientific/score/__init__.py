"""Reusable score-term and PDB range inputs for both frontends."""

import copy

import biotite.structure as struc
import numpy as np

from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime
from tmol_core.scoring.channels import TERM_CHANNELS


def single_term(api, database, device, term):
    score = api.ScoreFunction(database, device=device)
    for channel in TERM_CHANNELS[term]:
        score.set_weight(api.ScoreType[channel], 1.0)
    return score


def pdb_pose(backend, path, *ranges):
    """Build selected residue ranges with chemical gaps at peptide cuts."""
    api, device = backend.api(), backend.device
    if not ranges:
        return api.pose_stack_from_file(
            path,
            device=device,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
    atoms = api.atom_array_from_file(path)
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    parts = [atoms[starts[i] : starts[j]] for i, j in ranges]
    # A cut in a peptide exposes a gap, not a new chemical terminus.
    gaps = np.zeros((1, sum(j - i for i, j in ranges), 2), dtype=bool)
    offset = 0
    for i, j in ranges:
        gaps[0, offset, 0] = i > 0
        offset += j - i
        gaps[0, offset - 1, 1] = True
    return api.pose_stack_from_atom_array(
        struc.concatenate(parts),
        device=device,
        res_not_connected=backend.array(gaps),
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


def repack_rotamers(api, pose, default_database):
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.set_chi_sample_budget(128, 64)
    task.add_conformer_sampler(
        get_runtime().dunbrack_sampler(default_database, device=pose.device)
    )
    return api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), default_database.chemical
    )


def fresh_pose(pose, prefixes):
    """Copy the block types without the requested scoring or sampler annotations."""
    old = pose.packed_block_types
    blocks = [copy.copy(bt) for bt in old.active_block_types]
    for bt in blocks:
        for name in tuple(vars(bt)):
            if name.startswith(prefixes):
                delattr(bt, name)
    packed = type(old).from_restype_list(
        old.chem_db, old.restype_set, blocks, device=pose.device
    )
    return pose.replace(packed_block_types=packed)


def switched_modules(setup, changed_first):
    """Render the first term again after a second database touched the same pose."""
    first, second = (1, 0) if changed_first else (0, 1)
    render = setup(first)
    original = render()
    other = setup(second)()
    again = render()
    return (original, first), (other, second), (again, first)
