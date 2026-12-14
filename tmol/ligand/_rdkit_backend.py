"""Torch compatibility API over shared RDKit ligand preparation."""

from tmol_core.ligand import _rdkit_backend as _core
from ._execution import _install_core_proxy

_install_core_proxy(
    __name__,
    _core,
    (
        "_conformer",
        "_generate_coordinates",
        "_seeded_coordinates",
        "smiles_to_charged_mol2",
    ),
)
