"""Torch compatibility API over shared ligand preparation."""

from tmol_core.ligand import _params_io as _core
from ._execution import _install_core_proxy

_install_core_proxy(__name__, _core, ("write_params_from_mol2",))
