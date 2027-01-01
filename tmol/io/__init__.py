"""Structure conversion between external formats and TMol poses."""

from tmol_core._exports import lazy_exports as _lazy_exports

__all__ = [
    "pose_stack_from_atom_array",
    "atom_array_from_file",
    "pose_stack_from_file",
    "METHYL_NAMING_PROTOCOL",
    "MethylBranch",
    "PoseBuildContext",
    "PreparedMethylBranchIndices",
    "build_methyl_branch_plan",
    "normalize_methyl_branches",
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
]

_LAZY_ATTRS = {
    "pose_stack_from_atom_array": "tmol.io._pose_stack_from_biotite",
    "atom_array_from_file": "tmol.io._pose_stack_from_biotite",
    "pose_stack_from_file": "tmol.io._pose_stack_from_biotite",
    "METHYL_NAMING_PROTOCOL": "tmol_core.io.methyl_branches",
    "MethylBranch": "tmol_core.io.methyl_branches",
    "PoseBuildContext": "tmol_core.io.build_context",
    "PreparedMethylBranchIndices": "tmol_core.io.methyl_branches",
    "build_methyl_branch_plan": "tmol_core.io.methyl_branches",
    "normalize_methyl_branches": "tmol_core.io.methyl_branches",
    "prepare_methyl_branch_indices": "tmol_core.io.methyl_branches",
    "ATOMWORKS_ATOM37_NAMES": "tmol.io._pose_stack_from_biotite",
    "atom37_slot_map_for_ordering": "tmol.io._pose_stack_from_biotite",
    "atomworks_from_pose_stack": "tmol.io._pose_stack_from_biotite",
    "build_context_from_atom_array": "tmol.io._pose_stack_from_biotite",
    "canonical_form_from_biotite": "tmol.io._pose_stack_from_biotite",
    "fetch_cif": "tmol.io._extern",
    "pose_stack_from_atom37": "tmol.io._pose_stack_from_biotite",
    "pose_stack_from_atom37_and_topology": "tmol.io._pose_stack_from_biotite",
    "pose_stack_from_canonical_aa_atom37": "tmol.io._pose_stack_from_biotite",
    "prepare_atom37_pose_builder": "tmol.io._pose_stack_from_biotite",
}

__getattr__, __dir__ = _lazy_exports(globals(), _LAZY_ATTRS)
