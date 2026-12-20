"""Torch execution defaults for ligand preparation."""

from tmol_core.ligand import _params_io as _core
from ._execution import _with_torch_execution

write_params_from_mol2 = _with_torch_execution(_core.write_params_from_mol2)
