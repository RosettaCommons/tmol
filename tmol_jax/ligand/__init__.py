"""Shared ligand preparation with JAX refinement and parameter context.

CIF entry points use the common framework-free atom-array reader.
Preparation is host orchestration; its numerical refinement executes through JAX.
"""

import inspect

from tmol_core._compat import register_lazy_aliases
from tmol_core import ligand as _core

register_lazy_aliases(
    {"tmol_jax.ligand.fragment_imposition": "tmol_core.ligand.fragment_imposition"}
)

__all__ = [
    name
    for name in _core.__all__
    if name not in ("ConformerExecution", "LigandPreparation")
] + ["recombine_fragmented_ligands"]


def __getattr__(name):
    if name == "recombine_fragmented_ligands":
        from tmol_core.ligand.fragment_imposition import (
            recombine_fragmented_ligands_for_pose,
        )

        globals()[name] = recombine_fragmented_ligands_for_pose
        return recombine_fragmented_ligands_for_pose
    if name not in _core.__all__:
        raise AttributeError(name)
    value = getattr(_core, name)
    if inspect.isfunction(value):
        from ._execution import with_jax_execution

        value = with_jax_execution(value)
    globals()[name] = value
    return value
