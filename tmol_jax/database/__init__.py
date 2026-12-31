"""Immutable shared chemistry/parameter context with NumPy scoring tables."""

from __future__ import annotations

import os
from pathlib import Path

from tmol_core.data import default_directory as _core_directory
from tmol_core.database.context import (  # noqa: F401
    ParameterDatabase as _ParameterDatabase,
    _inject_residue_params,
)
from tmol_jax.database.chemical import ChemicalDatabase
from tmol_jax.database.scoring import ScoringDatabase


def default_directory():
    return Path(os.environ.get("TMOL_JAX_DATABASE", _core_directory()))


class ParameterDatabase(_ParameterDatabase):
    """Shared context operations with Torch-free table loading and storage."""

    _backend = "jax"
    _load_scoring = staticmethod(ScoringDatabase.from_file)

    @classmethod
    def _load_default(cls):
        if "TMOL_JAX_DATABASE" in os.environ:
            return cls.from_file(str(default_directory()))
        return super()._load_default()


__all__ = [
    "ParameterDatabase",
    "ChemicalDatabase",
    "ScoringDatabase",
]
