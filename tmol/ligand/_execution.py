"""Torch defaults and result conversion for the shared ligand pipeline."""

from tmol.database import ParameterDatabase
from tmol.io._canonical_ordering import CanonicalOrdering
from tmol_core.ligand.execution import make_frontend_execution_decorator


def _conformer_executor():
    from . import _conformer_generation

    return _conformer_generation


_with_torch_execution = make_frontend_execution_decorator(
    ParameterDatabase.get_default,
    _conformer_executor,
    lambda: CanonicalOrdering,
)
