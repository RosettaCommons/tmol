"""Compatibility imports for the shared docking conformer library."""

from tmol_core.dock_conformers import (  # noqa: F401
    DEFAULT_CONFORMER_RANDOM_SEED,
    MAX_LIBRARY_SIZE,
    ConformerLibrary,
    _block_atom_mapping,
    _mapping_is_valid,
    generate_conformer_library,
)

__all__ = [
    "ConformerLibrary",
    "DEFAULT_CONFORMER_RANDOM_SEED",
    "MAX_LIBRARY_SIZE",
    "generate_conformer_library",
]
