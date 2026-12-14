"""Side-chain packing tasks, energy tables, and annealing."""

from tmol_core.pack.task import SetPackerTask  # noqa: F401
from . import _pack_rotamers  # noqa: F401

__all__ = [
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
    "add_conjugated_group_sampler",
    "build_rotamers",
    "create_dunbrack_sampler_from_database",
]

_LAZY_ATTRS = {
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
    "add_conjugated_group_sampler": "tmol.pack.rotamer._samplers",
    "build_rotamers": "tmol.pack.rotamer._build_rotamers",
    "create_dunbrack_sampler_from_database": "tmol.pack.rotamer._samplers",
}


def __getattr__(name):
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
