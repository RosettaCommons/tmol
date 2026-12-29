"""Chemical and scoring parameter databases used by TMol."""

from __future__ import annotations

import importlib
import os

import torch

from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.database._disk_cache import load_or_build_snapshot
from tmol_core.database.context import ParameterDatabase as _ParameterDatabase
from tmol_core.database.context import _inject_residue_params  # noqa: F401

from .scoring import ScoringDatabase
from .scoring._mirrored_dunbrack import _with_mirrored_libraries

_COMPAT_EXPORTS = {
    "_l_base_name": ("tmol_core.chemical", "_l_base_name"),
    "AtomType": ("tmol.database.chemical", "AtomType"),
    "ChemicalDatabase": ("tmol.database.chemical", "ChemicalDatabase"),
    "RawResidueType": ("tmol.database.chemical", "RawResidueType"),
    "PatchedChemicalDatabase": (
        "tmol_core.chemical.patching",
        "PatchedChemicalDatabase",
    ),
    "PartialCharges": ("tmol_core.database.elec", "PartialCharges"),
    "CartRes": ("tmol_core.database.cartbonded", "CartRes"),
    "ConnectionCartRes": ("tmol_core.database.cartbonded", "ConnectionCartRes"),
}


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def __getattr__(name: str):
    target = _COMPAT_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def _load_default_scoring(scoring_path: str) -> ScoringDatabase:
    return load_or_build_snapshot(
        "scoring-torch",
        (scoring_path,),
        lambda: ScoringDatabase.from_file(scoring_path),
        extra_versions=(f"torch{torch.__version__}",),
    )


class ParameterDatabase(_ParameterDatabase):
    """Immutable parameter context with Torch scoring-table storage."""

    _backend = "torch"
    _load_scoring = staticmethod(ScoringDatabase.from_file)
    _with_mirrored_libraries = staticmethod(_with_mirrored_libraries)

    @classmethod
    def _load_default(cls):
        default_root = os.path.join(os.path.dirname(__file__), "default")
        patched_chemdb = default_patched_chemical_database()
        scoring = _load_default_scoring(os.path.join(default_root, "scoring"))
        return cls._from_scoring_and_chemical(scoring, patched_chemdb)


__all__ = ["ChemicalDatabase", "ParameterDatabase", "ScoringDatabase"]
