"""Molecular structure loading and writing."""

from tmol_core._compat import (
    lazy_exports as _lazy_exports,
    register_lazy_aliases as _register_lazy_aliases,
)

_register_lazy_aliases(
    {
        "tmol_jax.io.canonical_ordering": "tmol_jax.io.structure",
        "tmol_jax.io.pose_stack_from_biotite": "tmol_jax.io.structure",
    }
)

# Shared I/O helpers can be imported without initializing the JAX runtime.
_SHARED = {
    **dict.fromkeys(
        (
            "METHYL_NAMING_PROTOCOL",
            "MethylBranch",
            "PreparedMethylBranchIndices",
            "build_methyl_branch_plan",
            "normalize_methyl_branches",
            "prepare_methyl_branch_indices",
        ),
        "tmol_core.io.methyl_branches",
    ),
    **dict.fromkeys(
        ("atom_array_from_file", "file_from_atom_array", "file_from_pose_stack"),
        "tmol_core.io.structure_io",
    ),
    **dict.fromkeys(
        ("overlay_view", "selection_gallery", "switchable_view", "view"),
        "tmol_core.io.visualize",
    ),
}

_EXPORTS = {
    **_SHARED,
    "pose_stack_from_canonical_form": ".pose_stack_construction",
    **dict.fromkeys(
        (
            "CanonicalOrdering",
            "PoseBuildContext",
            "ResidueBlock",
            "atom_array_from_pose_stack",
            "atom_records_from_pose_stack",
            "build_context_from_atom_array",
            "canonical_form_from_biotite",
            "canonical_form_from_pdb",
            "default_canonical_ordering",
            "default_packed_block_types",
            "extended_pose_stack_from_sequences",
            "parse_pdb",
            "pose_stack_from_atom_array",
            "pose_stack_from_biotite",
            "pose_stack_from_file",
            "pose_stack_from_pdb",
            "pose_stack_from_residue_blocks",
            "redetect_metal_coordination",
            "write_pose_stack_pdb",
        ),
        ".structure",
    ),
    **dict.fromkeys(
        (
            "PreparedAtom37PoseBuilder",
            "atom37_slot_map_for_ordering",
            "atomworks_from_pose_stack",
            "pose_stack_from_atom37",
            "pose_stack_from_atom37_and_topology",
            "pose_stack_from_canonical_aa_atom37",
            "prepare_atom37_pose_builder",
            "prepare_atom37_tensor_builder",
            "prepare_canonical_aa_atom37_builder",
        ),
        ".atom37",
    ),
}
__all__ = sorted(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
