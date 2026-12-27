"""Frontend parameter and execution services for common ligand preparation."""

from tmol_core.ligand import _numpy_conformer
from tmol_core.ligand.execution import make_frontend_execution_decorator
from tmol_jax.database import ParameterDatabase
from tmol_jax.io.structure import CanonicalOrdering

with_jax_execution = make_frontend_execution_decorator(
    ParameterDatabase.get_default,
    _numpy_conformer,
    CanonicalOrdering,
)
