"""Torch compatibility proxy over shared ligand detection."""

from tmol_core._compat import install_frontend_proxy
from tmol_core.ligand import _detect as _core
from ._execution import _with_torch_execution

install_frontend_proxy(
    __name__,
    _core,
    decorator=_with_torch_execution,
    wrapped=("nonstandard_residue_info_from_smiles_via_mol2",),
)
