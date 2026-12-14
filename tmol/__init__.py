"""TMol: GPU-accelerated molecular modeling with PyTorch and optional JAX."""

# flake8: noqa

import contextlib
from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError, version

from tmol_core._compat import register_lazy_aliases as _register_lazy_aliases
from tmol_core.backend import (
    active_backend,
    available_backends,
    get_backend,
    register_switch_listener as _register_switch_listener,
    set_backend,
    use_backend,
)

for _pkg, _src, _names in (
    (
        "tmol.chemical",
        "tmol_core.chemical",
        {
            "_all_bonds": "all_bonds",
            "_bond_orders": "bond_orders",
            "_constants": "constants",
            "_ideal_coords": "ideal_coords",
        },
    ),
    (
        "tmol.database",
        "tmol_core",
        {
            "chemical": "tmol_core.chemical",
            "_patched_chemdb": "tmol_core.chemical.patching",
        },
    ),
    (
        "tmol.database.scoring",
        "tmol_core.database",
        {
            "_cartbonded": "cartbonded",
            "_disulfide": "disulfide",
            "_elec": "elec",
            "_genbonded": "genbonded",
            "_hbond": "hbond",
            "_ljlk": "ljlk",
            "_metal_coordination": "metal_coordination",
            "_na_torsion": "na_torsion",
            "_ref": "ref",
        },
    ),
    (
        "tmol.io",
        "tmol_core.io",
        {
            "_alternates": "alternates",
            "_assemble": "assemble",
            "_atomworks_reader": "atomworks_reader",
            "_build_context": "build_context",
            "_ccd_compat": "ccd_compat",
            "_cif": "cif",
            "_input_termini": "input_termini",
            "_protonation": "protonation_input",
            "_visualize": "visualize",
        },
    ),
    (
        "tmol.io",
        "tmol.io",
        {
            "_canonical_form": "_canonical",
            "_canonical_ordering": "_canonical",
            "_chain_deduction": "_canonical",
            "_metal_coordination": "_pose_stack_construction",
            "_pdb_parsing": "_canonical",
            "_pose_stack_deconstruction": "_canonical",
            "_pose_stack_from_atom37": "_pose_stack_from_biotite",
            "_pose_stack_from_atomworks": "_pose_stack_from_biotite",
            "_pose_stack_from_sequence": "_pose_stack_from_biotite",
            "_structure_io": "_pose_stack_from_biotite",
            "_write_pose_stack_pdb": "_canonical",
        },
    ),
    (
        "tmol.io.details",
        "tmol.io.details",
        {
            "_build_missing_context": "_missing_atoms",
            "_build_missing_leaf_atoms": "_missing_atoms",
            "_cyclic_search": "_canonical_details",
            "_disulfide_search": "_canonical_details",
            "_his_taut_resolution": "_canonical_details",
            "_left_justify_canonical_form": "_canonical_details",
            "_metal_detection": "_canonical_details",
            "_metal_geometry": "tmol_core.io.metal_geometry",
            "_methyl_branch_construction": "_canonical_details",
            "_optimize_hydrogens": "_missing_atoms",
            "_protonation_variants": "_canonical_details",
            "_select_from_canonical": "_canonical_details",
        },
    ),
    (
        "tmol.kinematics",
        "tmol.kinematics",
        {
            "_check_fold_forest": "tmol_core.kinematics.check_fold_forest",
            "_datatypes": "_kinematics",
            "_fold_forest": "tmol_core.kinematics.fold_forest",
            "_move_map": "_kinematics",
            "_scan_ordering": "_kinematics",
        },
    ),
    (
        "tmol.ligand",
        "tmol_core.ligand",
        (
            "_atom_typing",
            "_block_type_smiles",
            "_chemistry_tables",
            "_chi_topology",
            "_conjugate_model",
            "_conjugation_patches",
            "_connection_params",
            "_generated_geometry",
            "_icoor_tree",
            "_input_repair",
            "_local_conjugate_params",
            "_metal_deprotonation",
            "_mol2_names",
            "_mol2_reader",
            "_mol3d",
            "_parameter_replacements",
            "_params_file",
            "_polymer_profile",
            "_rdkit_mol",
            "_residue_builder",
            "_rotamer_reference",
            "_structure_to_smiles",
            "_terminus_patches",
        ),
    ),
    (
        "tmol.optimization",
        "tmol.optimization",
        {
            "_armijo_compiled": "_lbfgs_armijo",
            "_sfxn_modules": "_minimizers",
        },
    ),
    (
        "tmol.pack",
        "tmol.pack",
        {
            "_build_missing_sidechains": "_pack_rotamers",
            "_datatypes": "_pack_rotamers",
            "_impose_rotamers": "_pack_rotamers",
            "_packer_task": "tmol_core.pack.task",
            "_simulated_annealing": "_pack_rotamers",
        },
    ),
    (
        "tmol.pack.rotamer",
        "tmol.pack.rotamer",
        {
            "_bfs_sidechain": "_samplers",
            "_chi_budget": "_samplers",
            "_chi_sampler": "_samplers",
            "_conjugated_chi_sampler": "_samplers",
            "_conjugated_groups": "_samplers",
            "_include_current_sampler": "_samplers",
            "_mainchain_fingerprint": "_samplers",
            "_na_chi_sampler": "_samplers",
            "_opth_sampler": "_samplers",
            "_rotamer_set": "tmol_core.pack.rotamer_set",
            "_single_residue_kinforest": "_samplers",
        },
    ),
    (
        "tmol.pack.rotamer.dunbrack",
        "tmol.pack.rotamer",
        {"_dunbrack_chi_sampler": "_samplers"},
    ),
    (
        "tmol.pose",
        "tmol_core",
        {
            "_conjugated_groups": "tmol_core.pose.builder",
            "_connections": "tmol_core.pose.builder",
            "_inter_block_bondsep": "tmol_core.pose.bond_separation",
            "_pdb_info": "tmol_core.io.pdb_info",
            "_pose_stack": "tmol_core.pose.pose_stack",
            "_pose_stack_builder": "tmol_core.pose.builder",
            "_sequence": "tmol_core.pose.sequence",
            "_split_block_mapping": "tmol_core.io.split_block_mapping",
            "_util": "tmol_core.pose.query",
        },
    ),
    (
        "tmol.score.cartbonded",
        "tmol_core.scoring",
        {"_connection_parameters": "cartbonded_connections"},
    ),
    (
        "tmol.score.backbone_torsion",
        "tmol.score",
        {"_bb_torsion_energy_term": "_standard_terms"},
    ),
    (
        "tmol.score.cartbonded",
        "tmol.score",
        {"_cartbonded_energy_term": "_standard_terms"},
    ),
    (
        "tmol.score.constraint",
        "tmol.score",
        {"_constraint_energy_term": "_standard_terms"},
    ),
    (
        "tmol.score.disulfide",
        "tmol.score",
        {"_disulfide_energy_term": "_standard_terms"},
    ),
    ("tmol.score.dunbrack", "tmol.score", {"_dunbrack_energy_term": "_standard_terms"}),
    ("tmol.score.elec", "tmol.score", {"_elec_energy_term": "_standard_terms"}),
    (
        "tmol.score.genbonded",
        "tmol.score",
        {"_genbonded_energy_term": "_standard_terms"},
    ),
    ("tmol.score.hbond", "tmol.score", {"_hbond_energy_term": "_standard_terms"}),
    ("tmol.score.ljlk", "tmol.score", {"_ljlk_energy_term": "_standard_terms"}),
    ("tmol.score.lk_ball", "tmol.score", {"_lk_ball_energy_term": "_standard_terms"}),
    ("tmol.score.metal", "tmol.score", {"_metal_coordination_term": "_standard_terms"}),
    ("tmol.score.ref", "tmol.score", {"_ref_energy_term": "_standard_terms"}),
    ("tmol.score.common", "tmol_core.scoring", {"_hash_util": "hash_util"}),
    ("tmol.utility", "tmol_core", {"_units": "units"}),
):
    _register_lazy_aliases(_pkg, _src, _names)
del _pkg, _src, _names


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
    ("tmol.database._patched_chemdb", ("PatchedChemicalDatabase",)),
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
    ("tmol.pose._pdb_info", ("PDBInfo",)),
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
