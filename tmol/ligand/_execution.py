"""Torch defaults and result conversion for the shared ligand pipeline."""

from tmol.database import ParameterDatabase
from tmol.io._canonical import CanonicalOrdering
from tmol_core.ligand import _numpy_conformer
from tmol_core.ligand.execution import make_frontend_execution_decorator

_with_torch_execution = make_frontend_execution_decorator(
    ParameterDatabase.get_default,
    _numpy_conformer,
    CanonicalOrdering,
)
