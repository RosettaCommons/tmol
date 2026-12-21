"""Frontend parameter and execution services for common ligand preparation."""

from tmol_core.ligand.execution import make_frontend_execution_decorator
from tmol_jax.database import ParameterDatabase
from tmol_jax.io.structure import CanonicalOrdering
from . import _conformer_generation

with_jax_execution = make_frontend_execution_decorator(
    ParameterDatabase.get_default,
    _conformer_generation,
    CanonicalOrdering,
)
