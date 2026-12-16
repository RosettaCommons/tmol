"""Reusable score-term and PDB range inputs for both frontends."""

import biotite.structure as struc
import numpy as np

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
