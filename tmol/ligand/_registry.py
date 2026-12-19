"""Torch compatibility proxy over shared ligand registration."""

from tmol_core._compat import install_frontend_proxy
from tmol_core.ligand import _registry as _core
from ._execution import _with_torch_execution

install_frontend_proxy(
    __name__,
    _core,
    decorator=_with_torch_execution,
    wrapped=("_rebuild_canonical_ordering",),
)
