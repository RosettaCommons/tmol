"""Torch compatibility proxy over shared RDKit ligand preparation."""

from tmol_core._compat import install_frontend_proxy
from tmol_core.ligand import _rdkit_backend as _core
from ._execution import _with_torch_execution

install_frontend_proxy(
    __name__,
    _core,
    decorator=_with_torch_execution,
    wrapped=(
        "_conformer",
        "_generate_coordinates",
        "_seeded_coordinates",
        "smiles_to_charged_mol2",
    ),
)
