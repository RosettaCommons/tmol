"""Declared disulfides and the mature residue-ordered greedy SG matching rule."""

from collections import Counter

import attr
import numpy as np


@attr.s(auto_attribs=True, frozen=True)
class DisulfideSearchPlan:
    variants: np.ndarray
    declared: np.ndarray
    cys_pose: np.ndarray
    cys_residue: np.ndarray
    search: bool
    sg_atoms: np.ndarray | None = None


def prepare_disulfide_search(
    cys_classes, residue_types, declared=None, find_additional=True, sg_atoms=None
):
    """Prepare metadata without inspecting or transferring coordinates."""
    variants = np.zeros(np.shape(residue_types), dtype=np.int32)
    empty = np.empty((0, 3), dtype=np.int64)
    if not cys_classes:
        return DisulfideSearchPlan(
            variants, empty, np.empty(0, np.int64), np.empty(0, np.int64), False
        )
    present = np.zeros(np.shape(residue_types), dtype=bool)
    for cys_class in cys_classes:
        present |= residue_types == cys_class
    if declared is None:
        rows = empty
    else:
        rows = np.asarray(declared, dtype=np.int64).reshape(-1, 3).copy()
        endpoints = Counter(
            (pose, res)
            for pose, first, second in rows.tolist()
            for res in (first, second)
        )
        repeated = [list(p) for p in sorted(endpoints) if endpoints[p] > 1]
        if repeated:
            raise ValueError(
                "Each cysteine may occur in only one declared disulfide; "
                f"repeated (pose, residue) endpoints: {repeated}"
            )
        variants[rows[:, 0], rows[:, 1]] = 1
        variants[rows[:, 0], rows[:, 2]] = 1
    pose, residue = np.nonzero(present)
    search = bool(
        find_additional
        and pose.size
        and (declared is None or np.any(variants[pose, residue] != 1))
    )
    selected_sg = None
    if sg_atoms is not None:
        if len(sg_atoms) != len(cys_classes):
            raise ValueError("Provide one SG slot per cysteine class")
        if any(atom != sg_atoms[0] for atom in sg_atoms):
            selected_sg = np.empty(len(pose), dtype=np.int64)
            for cls, atom in zip(cys_classes, sg_atoms):
                selected_sg[residue_types[pose, residue] == cls] = atom
    return DisulfideSearchPlan(variants, rows, pose, residue, search, selected_sg)


def resolve_disulfides(plan, coords, sg_atom, cutoff=2.5):
    """Resolve a reusable metadata plan; coordinate and metadata inputs stay intact."""
    if not plan.search:
        return plan.declared, plan.variants
    found = np.zeros((len(plan.cys_pose), 3), dtype=np.int64)
    found[: len(plan.declared)] = plan.declared
    variants = plan.variants.copy()
    result = find_disulfide_pairs(
        coords,
        len(plan.declared),
        found,
        plan.cys_pose,
        plan.cys_residue,
        sg_atom if plan.sg_atoms is None else plan.sg_atoms,
        cutoff,
        variants,
    )
    return result, variants


def find_disulfide_pairs(
    coords,
    n_input_dslf,
    found_dslf,
    cys_pose_ind,
    cys_res_ind,
    sg_atom_for_co_cys,
    cutoff_dis,
    restype_variants,
):
    """Greedy N->C matching of unpaired cysteines whose SG atoms are within cutoff."""
    n_cys = cys_pose_ind.shape[0]
    if not n_cys:
        return found_dslf[:n_input_dslf]
    scalar_sg = isinstance(sg_atom_for_co_cys, (int, np.integer))
    paired = np.zeros(n_cys, dtype=np.int32)
    for i in range(n_cys):
        paired[i] = restype_variants[cys_pose_ind[i], cys_res_ind[i]]
    n_found, cutoff_dis2 = n_input_dslf, cutoff_dis * cutoff_dis
    min_dis2 = 0.5 * 0.5
    for i in range(n_cys):
        if paired[i]:
            continue
        i_pose, i_res = cys_pose_ind[i], cys_res_ind[i]
        i_coord = coords[
            i_pose, i_res, sg_atom_for_co_cys if scalar_sg else sg_atom_for_co_cys[i]
        ]
        best_j, best_dis2 = -1, -1.0
        for j in range(i + 1, n_cys):
            if cys_pose_ind[j] != i_pose:
                break
            if paired[j]:
                continue
            j_res = cys_res_ind[j]
            dis2 = np.sum(
                np.square(
                    i_coord
                    - coords[
                        i_pose,
                        j_res,
                        sg_atom_for_co_cys if scalar_sg else sg_atom_for_co_cys[j],
                    ]
                )
            )
            if min_dis2 <= dis2 < cutoff_dis2 and (best_dis2 < 0 or dis2 < best_dis2):
                best_j, best_dis2 = j, dis2
        if best_j >= 0:
            j_res = cys_res_ind[best_j]
            paired[i] = paired[best_j] = 1
            found_dslf[n_found, 0] = i_pose
            found_dslf[n_found, 1] = i_res
            found_dslf[n_found, 2] = j_res
            restype_variants[i_pose, i_res] = restype_variants[i_pose, j_res] = 1
            n_found += 1
    return found_dslf[:n_found]
