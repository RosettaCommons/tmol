"""Structure conversion between external formats and TMol poses."""

from tmol_core.io.build_context import PoseBuildContext
from ._extern import fetch_cif  # noqa: F401
from ._methyl_branches import (
    METHYL_NAMING_PROTOCOL,
    MethylBranch,
    PreparedMethylBranchIndices,
    build_methyl_branch_plan,
    normalize_methyl_branches,
    normalize_methyl_branches_batch,
    prepare_methyl_branch_indices,
)
from ._pose_stack_from_biotite import (  # noqa: F401
    ATOMWORKS_ATOM37_NAMES,
    atom37_slot_map_for_ordering,
    atomworks_from_pose_stack,
    build_context_from_atom_array,
    canonical_form_from_biotite,
    pose_stack_from_atom37,
    pose_stack_from_atom37_and_topology,
    pose_stack_from_canonical_aa_atom37,
    prepare_atom37_pose_builder,
)
from ._rebuild_missing_atoms import rebuild_missing_atoms

__all__ = [
    "METHYL_NAMING_PROTOCOL",
    "MethylBranch",
    "PoseBuildContext",
    "PreparedMethylBranchIndices",
    "build_methyl_branch_plan",
    "normalize_methyl_branches",
    "normalize_methyl_branches_batch",
    "prepare_methyl_branch_indices",
    "ATOMWORKS_ATOM37_NAMES",
    "atom37_slot_map_for_ordering",
    "atomworks_from_pose_stack",
    "build_context_from_atom_array",
    "canonical_form_from_biotite",
    "fetch_cif",
    "pose_stack_from_atom37",
    "pose_stack_from_atom37_and_topology",
    "pose_stack_from_canonical_aa_atom37",
    "prepare_atom37_pose_builder",
    "rebuild_missing_atoms",
]
