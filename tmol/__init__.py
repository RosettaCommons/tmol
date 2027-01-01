"""TMol: GPU-accelerated molecular modeling with PyTorch and optional JAX."""

import contextlib
from functools import cache as _cache
from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError, version

from tmol_core.backend import (
    active_backend,
    available_backends,
    get_backend,
    set_backend,
    use_backend,
)


def _include_paths():
    """C++/CUDA include paths for tmol components.

    Defined before other imports because JIT extension loading
    (tmol.utility._cpp_extension) imports this during module init.
    """

    import os.path

    return [os.path.abspath(os.path.dirname(__file__) + "/..")]


@_cache
def _ensure_torch_initialized():
    """Load precompiled native PyTorch operators once when Torch is active."""
    from tmol._load_ext import _ensure_compiled_or_jit

    # Extensions may not be built yet (e.g. during sdist creation).
    # Individual compiled.py modules will raise a clear error if needed.
    with contextlib.suppress(Exception):
        _ensure_compiled_or_jit()


# Native PyTorch extensions load lazily on first backend/operator access so
# ``import tmol`` stays fast and ``TMOL_BACKEND=jax`` stays Torch-free.

try:
    __version__ = version("tmol")
except PackageNotFoundError:
    __version__ = "unknown version"

__all__ = [
    "BoundEnergyTensors",
    "CanonicalOrdering",
    "CartesianMoveMap",
    "CartesianRelaxMinimizer",
    "ConstraintSet",
    "EdgeType",
    "EnergyTensorPlan",
    "EnergyTensorStore",
    "FoldForest",
    "KinematicRelaxMinimizer",
    "LigandFragmentDefinition",
    "MoveMap",
    "PDBInfo",
    "PackedBlockTypes",
    "PackerPalette",
    "PackerTask",
    "ParameterDatabase",
    "PatchedChemicalDatabase",
    "PoseStack",
    "PoseStackBuilder",
    "RelaxMinimizer",
    "ScoreFunction",
    "ScoreType",
    "ScoringTensorParameters",
    "active_backend",
    "atom37_slot_map_for_ordering",
    "atom_array_from_file",
    "atom_array_from_pose_stack",
    "atom_for_residue_label",
    "atom_label",
    "atomworks_from_pose_stack",
    "available_backends",
    "beta2016_score_function",
    "score_and_grad",
    "block_for_residue_label",
    "blocks_for_residue_labels",
    "build_context_from_atom_array",
    "calculate_fragment_interactions",
    "constraint_atoms_for_labels",
    "extended_pose_stack_from_sequences",
    "fast_relax",
    "file_from_atom_array",
    "file_from_pose_stack",
    "get_backend",
    "get_ligand_mask",
    "get_named_torsions",
    "get_polymer_type_mask",
    "get_sequence",
    "get_torsion_names",
    "has_cuda",
    "metal_blocks",
    "mutate_residue",
    "mutate_to_sequence",
    "overlay_view",
    "pack_rotamers",
    "pose_stack_from_atom37",
    "pose_stack_from_atom37_and_topology",
    "pose_stack_from_atom_array",
    "pose_stack_from_canonical_aa_atom37",
    "pose_stack_from_file",
    "prepare_atom37_pose_builder",
    "recombine_fragmented_ligands",
    "redetect_metal_coordination",
    "residue_label",
    "run_cart_min",
    "run_kin_min",
    "selection_gallery",
    "set_backend",
    "set_named_torsions",
    "switchable_view",
    "use_backend",
    "view",
]


_LAZY_ATTRS = {
    "BoundEnergyTensors": "tmol.score._energy_tensor_plan",
    "CanonicalOrdering": "tmol.io._canonical",
    "CartesianMoveMap": "tmol.kinematics._kinematics",
    "CartesianRelaxMinimizer": "tmol.relax._fast_relax",
    "ConstraintSet": "tmol.pose._constraint_set",
    "EdgeType": "tmol_core.kinematics.fold_forest",
    "EnergyTensorPlan": "tmol.score._energy_tensor_plan",
    "EnergyTensorStore": "tmol.score._energy_tensor_store",
    "FoldForest": "tmol_core.kinematics.fold_forest",
    "KinematicRelaxMinimizer": "tmol.relax._fast_relax",
    "LigandFragmentDefinition": "tmol.ligand._fragmentation",
    "MoveMap": "tmol.kinematics._kinematics",
    "PDBInfo": "tmol_core.io.pdb_info",
    "PackedBlockTypes": "tmol.pose._packed_block_types",
    "PackerPalette": "tmol_core.pack.task",
    "PackerTask": "tmol_core.pack.task",
    "ParameterDatabase": "tmol.database",
    "PatchedChemicalDatabase": "tmol_core.chemical.patching",
    "PoseStack": "tmol_core.pose.pose_stack",
    "PoseStackBuilder": "tmol_core.pose.builder",
    "RelaxMinimizer": "tmol.relax._fast_relax",
    "ScoreFunction": "tmol.score._score_function",
    "ScoreType": "tmol.score._score_types",
    "ScoringTensorParameters": "tmol.score._energy_tensor_plan",
    "atom37_slot_map_for_ordering": "tmol.io._pose_stack_from_biotite",
    "atom_array_from_file": "tmol.io._pose_stack_from_biotite",
    "atom_array_from_pose_stack": "tmol.io._pose_stack_from_biotite",
    "atom_for_residue_label": "tmol_core.pose.query",
    "atom_label": "tmol_core.pose.query",
    "atomworks_from_pose_stack": "tmol.io._pose_stack_from_biotite",
    "beta2016_score_function": "tmol.score",
    "score_and_grad": "tmol.score._score_function",
    "block_for_residue_label": "tmol_core.pose.query",
    "blocks_for_residue_labels": "tmol_core.pose.query",
    "build_context_from_atom_array": "tmol.io._pose_stack_from_biotite",
    "calculate_fragment_interactions": "tmol.score._fragment_interactions",
    "constraint_atoms_for_labels": "tmol_core.pose.query",
    "extended_pose_stack_from_sequences": "tmol.io._pose_stack_from_biotite",
    "fast_relax": "tmol.relax._fast_relax",
    "file_from_atom_array": "tmol.io._pose_stack_from_biotite",
    "file_from_pose_stack": "tmol.io._pose_stack_from_biotite",
    "get_ligand_mask": "tmol_core.pose.query",
    "get_named_torsions": "tmol_core.pose.query",
    "get_polymer_type_mask": "tmol_core.pose.query",
    "get_sequence": "tmol_core.pose.query",
    "get_torsion_names": "tmol_core.pose.query",
    "has_cuda": "tmol._cpp_lib",
    "metal_blocks": "tmol_core.pose.query",
    "mutate_residue": "tmol_core.pack.mutation",
    "mutate_to_sequence": "tmol_core.pack.mutation",
    "overlay_view": "tmol_core.io.visualize",
    "pack_rotamers": "tmol.pack._pack_rotamers",
    "pose_stack_from_atom37": "tmol.io._pose_stack_from_biotite",
    "pose_stack_from_atom37_and_topology": "tmol.io._pose_stack_from_biotite",
    "pose_stack_from_atom_array": "tmol.io._pose_stack_from_biotite",
    "pose_stack_from_canonical_aa_atom37": "tmol.io._pose_stack_from_biotite",
    "pose_stack_from_file": "tmol.io._pose_stack_from_biotite",
    "prepare_atom37_pose_builder": "tmol.io._pose_stack_from_biotite",
    "recombine_fragmented_ligands": "tmol.ligand._fragmentation",
    "redetect_metal_coordination": "tmol.io._pose_stack_construction",
    "residue_label": "tmol_core.pose.query",
    "run_cart_min": "tmol.optimization._minimizers",
    "run_kin_min": "tmol.optimization._minimizers",
    "selection_gallery": "tmol_core.io.visualize",
    "set_named_torsions": "tmol.kinematics._kinematics",
    "switchable_view": "tmol_core.io.visualize",
    "view": "tmol_core.io.visualize",
}


class _TorchBackendView:
    """Explicit view of the PyTorch frontend even while another backend is active."""

    __name__ = "tmol"

    def __getattr__(self, name):
        module_name = _LAZY_ATTRS.get(name)
        if module_name is not None:
            value = getattr(_import_module(module_name), name)
            setattr(self, name, value)
            return value
        if name in globals():
            return globals()[name]
        try:
            return _import_module(f"tmol.{name}")
        except ModuleNotFoundError as exc:
            if exc.name == f"tmol.{name}":
                raise AttributeError(
                    f"module 'tmol' has no attribute {name!r}"
                ) from None
            raise

    def __dir__(self):
        return sorted(__all__)


_TORCH_VIEW = _TorchBackendView()


def _torch_backend_view():
    _ensure_torch_initialized()
    return _TORCH_VIEW


def __getattr__(name):
    # Cache exports on each frontend, never on this context-dependent module.
    if active_backend() == "jax":
        return getattr(_import_module("tmol_jax"), name)
    if name in _LAZY_ATTRS:
        return getattr(_TORCH_VIEW, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
