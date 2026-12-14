"""Torch compatibility for shared ligand registration."""

from tmol_core.ligand import _registry as _core
from ._execution import _install_core_proxy

_install_core_proxy(__name__, _core, ("_rebuild_canonical_ordering",))
