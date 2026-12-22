"""Regenerate the AtomWorks fixture from the bundled ubiquitin structure."""

from pathlib import Path

import numpy as np
import tmol

if __name__ == "__main__":
    root = Path(__file__).parent
    pose = tmol.pose_stack_from_file(
        root.parent / "pdb/1ubq.pdb",
        device="cpu",
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    coords, types, chains = tmol.io.atomworks_from_pose_stack(pose)
    np.savez_compressed(
        root / "ubq_atomworks.npz",
        coords=coords.numpy(),
        residue_type=types.numpy(),
        chain_iid=chains.numpy(),
    )
