"""TMol: GPU-accelerated molecular modeling with PyTorch and optional JAX."""

# flake8: noqa

import contextlib
from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError, version

from tmol_core.backend import (
    active_backend,
    available_backends,
    get_backend,
    register_switch_listener as _register_switch_listener,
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


_TORCH_INITIALIZED = False


def _ensure_torch_initialized():
    """Load precompiled native PyTorch operators once when Torch is active."""
    global _TORCH_INITIALIZED
    if _TORCH_INITIALIZED:
        return
    _TORCH_INITIALIZED = True
    from tmol._load_ext import _ensure_compiled_or_jit

    # Extensions may not be built yet (e.g. during sdist creation).
    # Individual compiled.py modules will raise a clear error if needed.
    with contextlib.suppress(Exception):
        _ensure_compiled_or_jit()


# Initialize PyTorch extensions eagerly only when Torch is the active backend
# so ``TMOL_BACKEND=jax`` stays Torch-free.
if active_backend() == "torch":
    _ensure_torch_initialized()

try:
    __version__ = version("tmol")
except PackageNotFoundError:
    __version__ = "unknown version"

__all__ = [
    "CanonicalOrdering",
    "CartesianMoveMap",
    "CartesianRelaxMinimizer",
    "ConstraintSet",
    "EdgeType",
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
    "ScoreFunction",
    "ScoreType",
    "active_backend",
    "atom_array_from_file",
    "atom_array_from_pose_stack",
    "atom_for_residue_label",
    "available_backends",
    "beta2016_score_function",
    "block_for_residue_label",
    "blocks_for_residue_labels",
    "calculate_fragment_interactions",
    "constraint_atoms_for_labels",
    "extended_pose_stack_from_sequences",
    "fast_relax",
    "file_from_atom_array",
    "file_from_pose_stack",
    "get_backend",
    "get_ligand_mask",
    "get_sequence",
    "get_torsion_names",
    "has_cuda",
    "mutate_residue",
    "mutate_to_sequence",
    "overlay_view",
    "pack_rotamers",
    "pose_stack_from_atom_array",
    "pose_stack_from_file",
    "redetect_metal_coordination",
    "recombine_fragmented_ligands",
    "run_cart_min",
    "run_kin_min",
    "selection_gallery",
    "set_backend",
    "switchable_view",
    "use_backend",
    "view",
]


_LAZY_ATTRS = {}
for _module, _names in (
    ("tmol._cpp_lib", ("has_cuda",)),
    ("tmol.database", ("ParameterDatabase",)),
    ("tmol_core.chemical.patching", ("PatchedChemicalDatabase",)),
    ("tmol.io._canonical", ("CanonicalOrdering",)),
    (
        "tmol.io._pose_stack_from_biotite",
        (
            "atom_array_from_file",
            "atom_array_from_pose_stack",
            "extended_pose_stack_from_sequences",
            "file_from_atom_array",
            "file_from_pose_stack",
            "pose_stack_from_atom_array",
            "pose_stack_from_file",
        ),
    ),
    ("tmol.io._pose_stack_construction", ("redetect_metal_coordination",)),
    (
        "tmol_core.io.visualize",
        (
            "overlay_view",
            "selection_gallery",
            "switchable_view",
            "view",
        ),
    ),
    ("tmol_core.kinematics.fold_forest", ("EdgeType", "FoldForest")),
    ("tmol.kinematics._kinematics", ("CartesianMoveMap", "MoveMap")),
    (
        "tmol.ligand._fragmentation",
        (
            "LigandFragmentDefinition",
            "recombine_fragmented_ligands",
        ),
    ),
    ("tmol.optimization._minimizers", ("run_cart_min", "run_kin_min")),
    ("tmol_core.pack.mutation", ("mutate_residue", "mutate_to_sequence")),
    ("tmol.pack._pack_rotamers", ("pack_rotamers",)),
    ("tmol_core.pack.task", ("PackerPalette", "PackerTask")),
    ("tmol.pose._constraint_set", ("ConstraintSet",)),
    ("tmol.pose._packed_block_types", ("PackedBlockTypes",)),
    ("tmol_core.io.pdb_info", ("PDBInfo",)),
    ("tmol_core.pose.pose_stack", ("PoseStack",)),
    ("tmol_core.pose.builder", ("PoseStackBuilder",)),
    (
        "tmol_core.pose.query",
        (
            "atom_for_residue_label",
            "block_for_residue_label",
            "blocks_for_residue_labels",
            "constraint_atoms_for_labels",
            "get_ligand_mask",
            "get_sequence",
            "get_torsion_names",
        ),
    ),
    (
        "tmol.relax._fast_relax",
        ("CartesianRelaxMinimizer", "KinematicRelaxMinimizer", "fast_relax"),
    ),
    ("tmol.score", ("beta2016_score_function",)),
    ("tmol.score._fragment_interactions", ("calculate_fragment_interactions",)),
    ("tmol.score._score_function", ("ScoreFunction",)),
    ("tmol.score._score_types", ("ScoreType",)),
):
    _LAZY_ATTRS.update(dict.fromkeys(_names, _module))
del _module, _names

_CACHED_BACKEND_ATTRS: set[str] = set()


def _on_backend_switch(target: str) -> None:
    ns = globals()
    for attr in tuple(_CACHED_BACKEND_ATTRS):
        ns.pop(attr, None)
    _CACHED_BACKEND_ATTRS.clear()
    if target == "torch":
        _ensure_torch_initialized()


_register_switch_listener(_on_backend_switch)


class _TorchBackendView:
    """Explicit view of the PyTorch frontend even while another backend is active."""

    __name__ = "tmol"

    def __getattr__(self, name):
        module_name = _LAZY_ATTRS.get(name)
        if module_name is not None:
            _ensure_torch_initialized()
            return getattr(_import_module(module_name), name)
        ns = globals()
        if name in ns and name not in _CACHED_BACKEND_ATTRS:
            return ns[name]
        try:
            _ensure_torch_initialized()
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
    from tmol_core.backend import has_context_override

    cacheable = not has_context_override()
    if active_backend() == "jax" and name in _LAZY_ATTRS:
        value = getattr(_import_module("tmol_jax"), name)
        if cacheable:
            globals()[name] = value
            _CACHED_BACKEND_ATTRS.add(name)
        return value
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        if active_backend() == "jax":
            jax_mod = _import_module("tmol_jax")
            if hasattr(jax_mod, name):
                value = getattr(jax_mod, name)
                if cacheable:
                    globals()[name] = value
                    _CACHED_BACKEND_ATTRS.add(name)
                return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    _ensure_torch_initialized()
    value = getattr(_import_module(module_name), name)
    if cacheable:
        globals()[name] = value
        _CACHED_BACKEND_ATTRS.add(name)
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
