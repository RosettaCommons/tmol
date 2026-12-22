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
    "ResidueBlock": ".io",
    "pose_stack_from_pdb": ".io",
    "pose_stack_from_residue_blocks": ".io",
    "extended_pose_stack_from_sequences": ".io",
    "atom_array_from_pose_stack": ".io",
    "build_context_from_atom_array": ".io",
    "pose_stack_from_atom_array": ".io",
    "pose_stack_from_file": ".io",
    "atom_array_from_file": ".io",
    "file_from_atom_array": ".io",
    "file_from_pose_stack": ".io",
    "redetect_metal_coordination": ".io",
    "PreparedAtom37PoseBuilder": ".io",
    "atom37_slot_map_for_ordering": ".io",
    "pose_stack_from_atom37": ".io",
    "pose_stack_from_atom37_and_topology": ".io",
    "prepare_atom37_pose_builder": ".io",
    "prepare_atom37_tensor_builder": ".io",
    "atomworks_from_pose_stack": ".io",
    "pose_stack_from_canonical_aa_atom37": ".io",
    "prepare_canonical_aa_atom37_builder": ".io",
    "run_cart_min": ".optimization",
    "run_cart_relax": ".optimization",
    "run_kin_min": ".optimization",
    "CartesianMoveMap": ".kinematics",
    "EdgeType": ".kinematics",
    "FoldForest": ".kinematics",
    "MoveMap": ".kinematics",
    "PoseStackKinematics": ".kinematics",
    "set_named_torsions": ".kinematics",
    "ParameterDatabase": ".database",
    "PatchedChemicalDatabase": ".chemical.patched_chemdb",
    "CanonicalOrdering": ".io",
    "PackerPalette": ".pack",
    "PackerTask": ".pack",
    "pack_rotamers": ".pack",
    "mutate_residue": ".pack",
    "mutate_to_sequence": ".pack",
    "ConstraintSet": ".pose",
    "PoseStack": ".pose",
    "PoseStackBuilder": ".pose",
    "PackedBlockTypes": ".pose",
    "PDBInfo": ".pose",
    "get_named_torsions": ".pose",
    "get_torsion_names": ".pose",
    "get_sequence": ".pose",
    "get_ligand_mask": ".pose",
    "get_polymer_type_mask": ".pose",
    "metal_blocks": ".pose",
    "residue_label": ".pose",
    "atom_label": ".pose",
    "block_for_residue_label": ".pose",
    "blocks_for_residue_labels": ".pose",
    "atom_for_residue_label": ".pose",
    "constraint_atoms_for_labels": ".pose",
    "BoundEnergyTensors": ".score",
    "EnergyTensorPlan": ".score",
    "EnergyTensorStore": ".score",
    "ScoringTensorParameters": ".score",
    "ScoreFunction": ".score",
    "ScoreType": ".score",
    "beta2016_score_function": ".score",
    "fast_relax": ".relax",
    "CartesianRelaxMinimizer": ".relax",
    "KinematicRelaxMinimizer": ".relax",
    "RelaxMinimizer": ".relax",
    "calculate_fragment_interactions": ".score.fragment_interactions",
    "render_fragment_interactions": ".score.fragment_interactions",
    "overlay_view": ".io",
    "selection_gallery": ".io",
    "switchable_view": ".io",
    "view": ".io",
    "LigandFragmentDefinition": "tmol_core.ligand._fragmentation",
    "recombine_fragmented_ligands": ".ligand",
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
_SUBMODULES = {
    "chemical",
    "database",
    "io",
    "kinematics",
    "ligand",
    "optimization",
    "pack",
    "pose",
    "relax",
    "score",
}

__getattr__, __dir__ = _lazy_exports(globals(), _LAZY_ATTRS, submodules=_SUBMODULES)
