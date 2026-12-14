"""Torch compatibility API over shared ligand preparation."""

from tmol_core.ligand import _detect as _core
from ._execution import _install_core_proxy

_install_core_proxy(__name__, _core, ("nonstandard_residue_info_from_smiles_via_mol2",))
