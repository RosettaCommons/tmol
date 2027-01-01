"""Chemical and scoring parameter databases used by TMol."""

from __future__ import annotations

import importlib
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


class ParameterDatabase(_ParameterDatabase):
    """Immutable parameter context with Torch scoring-table storage."""

    _backend = "torch"
    _dunbrack_attribute = "dun"
    _load_scoring = staticmethod(ScoringDatabase.from_file)
    _with_mirrored_libraries = staticmethod(_with_mirrored_libraries)


__all__ = ["ChemicalDatabase", "ParameterDatabase", "ScoringDatabase"]
