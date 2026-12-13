"""``tmol_jax.pose`` -- PoseStack, PackedBlockTypes, and builders (JAX port)."""

from __future__ import annotations

import importlib

from tmol_core._compat import register_lazy_aliases
import tmol_jax._backend  # noqa: F401

register_lazy_aliases(
    "tmol_jax.pose",
    "tmol_core.pose",
    {"pose_stack_builder": "builder"},
)

_EXPORTS = {
    "select_blocks": "tmol_core.pose.block_selection",
    "repeat_pose_stack": "tmol_core.pose.block_selection",
    "replace_poses": "tmol_core.pose.block_selection",
    "select_poses": "tmol_core.pose.block_selection",
    "ConstraintSet": "tmol_jax.pose.constraint_set",
    "PoseStack": "tmol_core.pose.pose_stack",
    "PackedBlockTypes": "tmol_jax.pose.packed_block_types",
    "PoseStackBuilder": "tmol_core.pose.builder",
    "PDBInfo": "tmol_core.io.pdb_info",
    **dict.fromkeys(
        (
            "get_named_torsions",
            "get_torsion_names",
            "get_sequence",
            "get_ligand_mask",
            "get_polymer_type_mask",
            "metal_blocks",
            "residue_label",
            "atom_label",
            "block_for_residue_label",
            "blocks_for_residue_labels",
            "atom_for_residue_label",
            "constraint_atoms_for_labels",
        ),
        "tmol_core.pose.query",
    ),
}


def __getattr__(name: str):
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module 'tmol_jax.pose' has no attribute {name!r}")
    return getattr(importlib.import_module(module_path), name)


__all__ = list(_EXPORTS)
