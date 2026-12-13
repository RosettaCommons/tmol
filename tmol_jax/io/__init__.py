"""Molecular structure loading and writing."""

from importlib import import_module as _import_module

from tmol_core._compat import register_lazy_aliases as _register_lazy_aliases

_register_lazy_aliases(
    "tmol_jax.io",
    "tmol_jax.io",
    {
        "canonical_ordering": "structure",
        "pose_stack_from_biotite": "structure",
    },
)

from .pose_stack_construction import pose_stack_from_canonical_form  # noqa: E402
from .structure import (  # noqa: E402
    CanonicalOrdering,
    PoseBuildContext,
    ResidueBlock,
    atom_records_from_pose_stack,
    canonical_form_from_pdb,
    default_canonical_ordering,
    default_packed_block_types,
    parse_pdb,
    pose_stack_from_biotite,
    pose_stack_from_pdb,
    pose_stack_from_residue_blocks,
    write_pose_stack_pdb,
)

_LAZY = {}
for _mod, _names in (
    (
        ".structure",
        (
            "atom_array_from_file",
            "atom_array_from_pose_stack",
            "build_context_from_atom_array",
            "extended_pose_stack_from_sequences",
            "file_from_atom_array",
            "file_from_pose_stack",
            "overlay_view",
            "pose_stack_from_atom_array",
            "pose_stack_from_file",
            "redetect_metal_coordination",
            "selection_gallery",
            "switchable_view",
            "view",
        ),
    ),
    (
        ".atom37",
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
    ),
):
    _LAZY.update(dict.fromkeys(_names, _mod))
del _mod, _names

__all__ = [
    "CanonicalOrdering",
    "PoseBuildContext",
    "ResidueBlock",
    "atom_records_from_pose_stack",
    "canonical_form_from_pdb",
    "default_canonical_ordering",
    "default_packed_block_types",
    "parse_pdb",
    "pose_stack_from_biotite",
    "pose_stack_from_canonical_form",
    "pose_stack_from_pdb",
    "pose_stack_from_residue_blocks",
    "write_pose_stack_pdb",
    *sorted(_LAZY),
]


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(_import_module(module, __name__), name)
    globals()[name] = value
    return value
