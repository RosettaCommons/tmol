"""``tmol_jax.pose`` -- PoseStack, PackedBlockTypes, and builders (JAX port)."""

from __future__ import annotations

from tmol_core._compat import lazy_exports as _lazy_exports, register_lazy_aliases
import tmol_jax._backend  # noqa: F401

register_lazy_aliases({"tmol_jax.pose.pose_stack_builder": "tmol_core.pose.builder"})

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
            "select_blocks_from_pose_stack",
            "atom_label",
            "block_for_residue_label",
            "blocks_for_residue_labels",
            "atom_for_residue_label",
            "constraint_atoms_for_labels",
        ),
        "tmol_core.pose.query",
    ),
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
