"""Rotamer generation, sampling, and conformer assembly."""

from tmol_core._exports import lazy_exports as _lazy_exports

__all__ = ["default_dunbrack_chi_sampler"]

__getattr__, __dir__ = _lazy_exports(
    globals(), {"default_dunbrack_chi_sampler": "tmol.pack.rotamer._samplers"}
)
