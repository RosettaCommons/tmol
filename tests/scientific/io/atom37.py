"""AtomWorks inputs shared by Atom37 routing and methyl-label tests."""

import biotite.structure as struc
import numpy as np

from tests.data import data_path
from tmol_core.io.atomworks_encoding import ATOMWORKS_ATOM37_NAMES, ATOMWORKS_NAME3S
from tmol_core.runtime import backend_for_device


def first_residues(structure, count):
    starts = struc.get_residue_starts(structure, add_exclusive_stop=True)
    return structure[: starts[min(count, len(starts) - 1)]].copy()


def atomized_atom37(structure, device=None, n_poses=1):
    """Give each atom its own token. Leave coordinates on the host for input edits."""
    structure = structure.copy()
    n = structure.array_length()
    structure.set_annotation("token_id", np.arange(n, dtype=np.int64))
    structure.set_annotation("atom37_slot", np.ones(n, dtype=np.int64))
    xyz = np.full((n_poses, n, 37, 3), np.nan, np.float32)
    xyz[:, :, 1] = structure.coord
    xyz[1:, :, 1] += np.arange(1, n_poses, dtype=np.float32)[:, None, None]
    if device is not None:
        xyz = backend_for_device(device).from_numpy(xyz, device=device)
    return structure, xyz


def ubiquitin_atomworks():
    """The original AtomWorks tensors, stored without a framework dependency."""
    with np.load(data_path("atomworks", "ubq_atomworks.npz")) as data:
        return data["coords"], data["residue_type"], data["chain_iid"]


def protein_atom37_slots(types):
    """The protein-only loader rebuilds terminal-only atoms, including OXT."""
    names = [ATOMWORKS_ATOM37_NAMES[ATOMWORKS_NAME3S[t]] for t in types[0]]
    return ~np.isin(names, ["", "OXT"])
