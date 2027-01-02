"""JAX scoring frontend for TMol; no PyTorch runtime dependency."""

from importlib.metadata import PackageNotFoundError, version

from tmol_core._exports import lazy_exports as _lazy_exports
from tmol_core.backend import (
    active_backend,
    available_backends,
    get_backend,
    set_backend,
    use_backend,
)

try:
    __version__ = version("tmol-jax")
except PackageNotFoundError:
    __version__ = "0+source"


def has_cuda():
    """Whether the native adapter includes CUDA, independently of JAX devices."""
    from .score._native import libraries

    return "cuda" in libraries()


_LAZY_ATTRS = {
    name: mod
    for mod, names in (
        (
            ".io",
            "ResidueBlock pose_stack_from_pdb pose_stack_from_residue_blocks "
            "extended_pose_stack_from_sequences atom_array_from_pose_stack "
            "build_context_from_atom_array pose_stack_from_atom_array "
            "pose_stack_from_file atom_array_from_file file_from_atom_array "
            "file_from_pose_stack redetect_metal_coordination "
            "PreparedAtom37PoseBuilder atom37_slot_map_for_ordering "
            "pose_stack_from_atom37 pose_stack_from_atom37_and_topology "
            "prepare_atom37_pose_builder prepare_atom37_tensor_builder "
            "atomworks_from_pose_stack pose_stack_from_canonical_aa_atom37 "
            "prepare_canonical_aa_atom37_builder",
        ),
        (".optimization", "run_cart_min run_cart_relax run_kin_min"),
        (".score._execution", "score_and_grad"),
        (
            ".kinematics",
            "CartesianMoveMap EdgeType FoldForest MoveMap PoseStackKinematics "
            "set_named_torsions",
        ),
        (".database", "ParameterDatabase"),
        (".chemical.patched_chemdb", "PatchedChemicalDatabase"),
        (".io", "CanonicalOrdering"),
        (
            ".pack",
            "PackerPalette PackerTask pack_rotamers mutate_residue mutate_to_sequence",
        ),
        (
            ".pose",
            "ConstraintSet PoseStack PoseStackBuilder PackedBlockTypes PDBInfo "
            "get_named_torsions get_torsion_names get_sequence get_ligand_mask "
            "get_polymer_type_mask metal_blocks residue_label atom_label "
            "block_for_residue_label blocks_for_residue_labels "
            "atom_for_residue_label constraint_atoms_for_labels",
        ),
        (
            ".score",
            "BoundEnergyTensors EnergyTensorPlan EnergyTensorStore "
            "ScoringTensorParameters ScoreFunction ScoreType beta2016_score_function",
        ),
        (
            ".relax",
            "fast_relax CartesianRelaxMinimizer KinematicRelaxMinimizer RelaxMinimizer",
        ),
        (
            ".score.fragment_interactions",
            "calculate_fragment_interactions render_fragment_interactions",
        ),
        (".io", "overlay_view selection_gallery switchable_view view"),
        ("tmol_core.ligand._fragmentation", "LigandFragmentDefinition"),
        (".ligand", "recombine_fragmented_ligands"),
    )
    for name in names.split()
}

__all__ = [
    "active_backend",
    "available_backends",
    "get_backend",
    "has_cuda",
    "set_backend",
    "use_backend",
    *_LAZY_ATTRS,
]
_SUBMODULES = set(
    "chemical database dock io kinematics ligand optimization pack pose relax score".split()
)

__getattr__, __dir__ = _lazy_exports(globals(), _LAZY_ATTRS, submodules=_SUBMODULES)
