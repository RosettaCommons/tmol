"""Numerical boundary of ligand distance-geometry preparation.

Chemistry, distance bounds, random seeds and restart selection remain shared.
Executors return owned NumPy coordinates and retain the mature refinement
objectives, precision and optimization settings. Execution objects are hashable
identities because seeded conformers are cached separately for each executor.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import ContextManager, Protocol

import numpy as np

_ACTIVE_CONFORMER_EXECUTION: ContextVar["ConformerExecution | None"] = ContextVar(
    "tmol_conformer_execution", default=None
)


@contextmanager
def use_conformer_execution(execution: "ConformerExecution | None"):
    """Bind a default conformer executor for nested calls without changing call arity."""
    if execution is None:
        yield
        return
    token = _ACTIVE_CONFORMER_EXECUTION.set(execution)
    try:
        yield
    finally:
        _ACTIVE_CONFORMER_EXECUTION.reset(token)


def current_conformer_execution() -> "ConformerExecution | None":
    """Return the active conformer executor from enclosing frontend execution, if any."""
    return _ACTIVE_CONFORMER_EXECUTION.get()


class ConformerExecution(Protocol):
    def flush_denormals(self) -> ContextManager[None]:
        """Scope the executor's denormal policy to conformer refinement."""
        ...

    def planar_refine(self, coordinates, pair_targets, max_iters: int) -> np.ndarray:
        """Refine float64 planar coordinates against exact pair distances."""
        ...

    def chiral_anneal(
        self,
        coordinates,
        initial_lower,
        initial_upper,
        lower,
        upper,
        components,
        chirals,
        rng_seed: int,
    ) -> np.ndarray:
        """Run the float32 four-dimensional chiral annealing stages."""
        ...

    def stress_refine(
        self,
        coordinates,
        initial_lower,
        initial_upper,
        lower,
        upper,
        components,
        chirals,
    ) -> np.ndarray:
        """Run the float32 final three-dimensional stress refinement."""
        ...


def make_frontend_execution_decorator(
    get_default_param_db, get_conformer_execution, get_ordering_cls
):
    """Build a frontend decorator supplying param_db, conformer executor, and ordering."""
    from functools import wraps
    from inspect import signature
    import attr
    from tmol_core.io.canonical_ordering import (
        CanonicalOrdering as CoreCanonicalOrdering,
    )

    def _convert_ordering(result):
        ordering_cls = get_ordering_cls()
        if isinstance(result, CoreCanonicalOrdering) and not isinstance(
            result, ordering_cls
        ):
            return ordering_cls(
                **{
                    field.name: getattr(result, field.name)
                    for field in attr.fields(CoreCanonicalOrdering)
                    if field.init
                }
            )
        if isinstance(result, tuple):
            return tuple(_convert_ordering(value) for value in result)
        return result

    def decorate(function):
        sig = signature(function)

        @wraps(function)
        def call(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            if "param_db" in sig.parameters and bound.arguments.get("param_db") is None:
                bound.arguments["param_db"] = get_default_param_db()
            exec_obj = bound.arguments.get("conformer_execution")
            if exec_obj is None:
                exec_obj = get_conformer_execution()
            if (
                "conformer_execution" in sig.parameters
                and bound.arguments.get("conformer_execution") is None
            ):
                bound.arguments["conformer_execution"] = exec_obj
            if (
                "atom_array_reader" in sig.parameters
                and bound.arguments.get("atom_array_reader") is None
            ):
                from tmol_core.io import atom_array_from_file

                bound.arguments["atom_array_reader"] = atom_array_from_file
            with use_conformer_execution(exec_obj):
                return _convert_ordering(function(*bound.args, **bound.kwargs))

        for cache_attr in ("cache_clear", "cache_info", "cache_parameters"):
            if hasattr(function, cache_attr):
                setattr(call, cache_attr, getattr(function, cache_attr))
        return call

    return decorate
