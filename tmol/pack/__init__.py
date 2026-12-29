"""Side-chain packing tasks, energy tables, and annealing."""

from tmol_core._exports import lazy_exports as _lazy_exports
from tmol_core.pack.task import SetPackerTask  # noqa: F401
from . import _pack_rotamers  # noqa: F401

__all__ = [
    "mutate_to_sequence",
    "mutate_residue",
    "pack_rotamers",
    "PackerPalette",
    "PackerTask",
    "ChiSampler",
    "ConjugatedSCSampler",
    "DunbrackChiSampler",
    "FallbackSampler",
    "FixedAAChiSampler",
    "IncludeCurrentSampler",
    "NaChiRotamerSampler",
    "OptHSampler",
    "PreparedOptHTask",
    "RotamerSet",
    "SetPackerTask",
    "SidechainSampler",
    "build_rotamers",
    "create_dunbrack_sampler_from_database",
    "default_dunbrack_chi_sampler",
]

_LAZY_ATTRS = {
    "mutate_to_sequence": "tmol_core.pack.mutation",
    "mutate_residue": "tmol_core.pack.mutation",
    "pack_rotamers": "tmol.pack._pack_rotamers",
    "PackerPalette": "tmol_core.pack.task",
    "PackerTask": "tmol_core.pack.task",
    "ChiSampler": "tmol_core.pack.samplers",
    "ConjugatedSCSampler": "tmol_core.pack.samplers",
    "DunbrackChiSampler": "tmol.pack.rotamer._samplers",
    "FallbackSampler": "tmol_core.pack.samplers",
    "FixedAAChiSampler": "tmol_core.pack.samplers",
    "IncludeCurrentSampler": "tmol_core.pack.samplers",
    "NaChiRotamerSampler": "tmol.pack.rotamer._samplers",
    "OptHSampler": "tmol.pack.rotamer._samplers",
    "PreparedOptHTask": "tmol.pack._prepared_opth",
    "RotamerSet": "tmol_core.pack.rotamer_set",
    "SidechainSampler": "tmol_core.pack.samplers",
    "build_rotamers": "tmol.pack.rotamer._build_rotamers",
    "create_dunbrack_sampler_from_database": "tmol.pack.rotamer._samplers",
    "default_dunbrack_chi_sampler": "tmol.pack.rotamer._samplers",
}

__getattr__, __dir__ = _lazy_exports(globals(), _LAZY_ATTRS)
