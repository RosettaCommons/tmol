"""Torch compatibility proxy over shared ligand params I/O."""

from tmol_core._compat import install_frontend_proxy
from tmol_core.ligand import _params_io as _core
from ._execution import _with_torch_execution

install_frontend_proxy(
    __name__,
    _core,
    decorator=_with_torch_execution,
    wrapped=("write_params_from_mol2",),
)
