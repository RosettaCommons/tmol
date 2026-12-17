"""Constraint fixtures for scoring, packing and CUDA graph checks."""

import math
import numpy as np

from tmol_core.runtime import backend_for_device


def constrained_pose(backend, pose, score, *, packing=False):
    """Use pose 0 for packing and replicate a distance for batched scoring."""
    (term,) = score.all_terms()
    cs = backend.api().ConstraintSet.create_empty(
        device=pose.device, n_poses=pose.n_poses
    )

    def atom(b, name):
        return [0, b, pose.block_type(0, b).atom_to_idx[name]]

    def peptide(b):
        return [atom(b, "C"), atom(b + 1, "N")]

    distance = backend.array([[1.47, 0.1]], np.float32)
    if pose.n_poses > 1 and not packing:
        atoms = backend.array([peptide(0)], np.int32)
        cs = cs.add_constraints_to_all_poses(term.harmonic, atoms[:, :, 1:], distance)
    else:
        bonds = (3, 5) if packing else (3, 4)
        atoms = backend.array([peptide(b) for b in bonds], np.int32)
        for i in range(2):
            cs = cs.add_constraints(term.harmonic, atoms[i : i + 1], distance)
        if not packing:
            cs = cs.add_constraints(
                term.harmonic, atoms, backend.array([[1.47, 0.1]] * 2, np.float32)
            )
        omega = [atom(0, "CA"), *peptide(0), atom(1, "CA")]
        cs = cs.add_constraints(
            term.circularharmonic,
            backend.array([omega], np.int32),
            backend.array([[math.pi, 0.1, 0.0]], np.float32),
        )
    return pose.replace(constraint_set=cs)


def jagged_constraints(api, ubq_pdb, device, score):
    """Uneven counts of all four constraint types, with no constraints on pose 2."""
    runtime = backend_for_device(device)
    (term,) = score.all_terms()

    poses = [
        api.pose_stack_from_file(ubq_pdb, device=device, residue_start=0, residue_end=n)
        for n in (12, 20, 16)
    ]
    stack = api.PoseStackBuilder.from_poses(poses, device=device)

    def atom(p, b, name):
        return [p, b, stack.block_type(p, b).atom_to_idx[name]]

    def add(cs, fn, atoms, params):
        return cs.add_constraints(
            fn,
            runtime.from_numpy(np.array(atoms, np.int32), device=device),
            runtime.from_numpy(np.array(params, np.float32), device=device),
        )

    cs = api.ConstraintSet.create_empty(device=device, n_poses=stack.n_poses)
    for p, blocks in ((0, [2, 5]), (1, [1, 4, 8, 11, 15])):
        for b in blocks:
            ca, ca1 = atom(p, b, "CA"), atom(p, b + 1, "CA")
            cs = add(cs, term.harmonic, [[ca, ca1]], [[3.2, 0.3]])
            cs = add(
                cs,
                term.bounded,
                [[atom(p, b, "N"), atom(p, b + 1, "O")]],
                [[1.0 + 0.4 * b % 4, 3.0, 0.4, 1.0]],
            )
            cs = add(
                cs,
                term.harmonic_coordinate,
                [[ca]],
                [[0.5, float(b), 1.0, -2.0, 0.7]],
            )
            cs = add(
                cs,
                term.circularharmonic,
                [[ca, atom(p, b, "C"), atom(p, b + 1, "N"), ca1]],
                [[math.pi, 0.2, 0.1]],
            )
    return stack.replace(constraint_set=cs)
