"""Shared chemistry and native conformer assembly, scoring and packing."""

from tmol_core._compat import register_lazy_aliases as _register_lazy_aliases

_register_lazy_aliases(
    "tmol_jax.pack",
    "tmol_jax.pack",
    {
        "annealing": "packing",
        "batching": "packing",
        "conjugated": "samplers",
        "imposition": "packing",
        "interaction_graph": "graph",
        "rotamer_set": "tmol_core.pack.rotamer_set",
        "score_function": "scoring",
    },
)

from tmol_core.pack.mutation import mutate_residue, mutate_to_sequence  # noqa: E402
from tmol_core.pack.rotamer_set import RotamerSet  # noqa: E402
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask  # noqa: E402
from .packing import (  # noqa: E402
    impose_top_rotamer_assignments,
    pack_rotamers,
    prepare_pose_imposition,
)
from .rotamers import build_rotamers  # noqa: E402
from .samplers import (  # noqa: E402
    ConjugatedChiSampler,
    ConjugatedSCSampler,
    DunbrackChiSampler,
    FallbackSampler,
    FixedAAChiSampler,
    IncludeCurrentSampler,
    NaChiRotamerSampler,
    OptHSampler,
    SidechainSampler,
    add_conjugated_group_sampler,
    prepare_atom_copy_plan,
    prepare_block_group_kinematics,
    prepare_rotamer_kinematics,
)

__all__ = [
    "mutate_residue",
    "mutate_to_sequence",
    "PackerPalette",
    "ConjugatedChiSampler",
    "ConjugatedSCSampler",
    "SidechainSampler",
    "add_conjugated_group_sampler",
    "pack_rotamers",
    "prepare_pose_imposition",
    "impose_top_rotamer_assignments",
    "build_rotamers",
    "RotamerSet",
    "PackerTask",
    "SetPackerTask",
    "IncludeCurrentSampler",
    "FallbackSampler",
    "prepare_rotamer_kinematics",
    "prepare_block_group_kinematics",
    "DunbrackChiSampler",
    "NaChiRotamerSampler",
    "FixedAAChiSampler",
    "OptHSampler",
    "prepare_atom_copy_plan",
]
