"""Torch execution defaults for RDKit ligand preparation."""

from tmol_core.ligand import _rdkit_backend as _core
from ._execution import _with_torch_execution

_conformer = _with_torch_execution(_core._conformer)
smiles_to_charged_mol2 = _with_torch_execution(_core.smiles_to_charged_mol2)
