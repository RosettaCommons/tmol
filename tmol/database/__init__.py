"""Chemical and scoring parameter databases used by TMol."""

from __future__ import annotations

import os

import torch

from tmol_core.chemical import _l_base_name  # noqa: F401
from .chemical import (  # noqa: F401
    AtomType,
    ChemicalDatabase,
    RawResidueType,
)
from tmol_core.chemical.patching import PatchedChemicalDatabase  # noqa: F401
from .scoring import ScoringDatabase  # noqa: F401
from tmol_core.database._disk_cache import load_or_build_snapshot
from tmol_core.database.elec import PartialCharges  # noqa: F401
from tmol_core.database.cartbonded import CartRes, ConnectionCartRes  # noqa: F401
from .scoring._mirrored_dunbrack import _with_mirrored_libraries


from tmol_core.database.context import (  # noqa: F401
    ParameterDatabase as _ParameterDatabase,
    _inject_residue_params,  # noqa: F401
)
from tmol_core.chemical.default import default_patched_chemical_database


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


__all__ = []
