"""Score functions, energy terms, and standard weight sets."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch

from tmol.database import ParameterDatabase
from tmol.utility import resolve_device
from tmol_core._exports import lazy_exports as _lazy_exports
from tmol_core.data import default_directory
from tmol_core.scoring.channels import TERM_CLASSES

from ._score_function import ScoreFunction  # noqa: F401

_BETA2016_SFXN = default_directory() / "score_functions" / "beta2016.sfxn"


def _non_memoized_beta2016(
    device: torch.device, param_db: Optional[ParameterDatabase] = None, offload=None
) -> "ScoreFunction":
    """Build a beta_nov2016 score function without memoization."""
    return ScoreFunction.from_sfxn_file(
        _BETA2016_SFXN, param_db, device=device, offload=offload
    )


@lru_cache(maxsize=None, typed=True)
def _memoized_beta2016(device: torch.device, offload=None) -> "ScoreFunction":
    """Build and cache a score function keyed by device."""
    sfxn = _non_memoized_beta2016(device, None, offload)
    sfxn.weights_tensor()
    return sfxn


def beta2016_score_function(
    param_db: Optional[ParameterDatabase] = None,
    *,
    offload: bool | None = None,
    device: torch.device | None = None,
) -> "ScoreFunction":
    """Return a ScoreFunction implementing Rosetta3's ``beta_nov2016_cart``.

    Args:
        param_db: Optional parameter database. When omitted, uses the default
            parameter database and clones a cached score function per device.
        offload: Set to ``False`` for strict CPU execution on Apple silicon.
        device: Target torch device. ``None`` uses PyTorch's default device.

    Returns:
        Configured ``ScoreFunction``.
    """
    device = resolve_device(device)
    if param_db is not None:
        return _non_memoized_beta2016(device, param_db, offload)
    return _memoized_beta2016(device, offload).clone()


__all__ = [
    "EnergyTerm",
    "calculate_fragment_interactions",
    "ScoreType",
    *sorted(TERM_CLASSES.values()),
    "BoundEnergyTensors",
    "EnergyTensorPlan",
    "EnergyTensorStore",
    "ScoreFunction",
    "ScoreTermFactory",
    "ScoringTensorParameters",
    "TensorModule",
    "beta2016_score_function",
    "constrain_all_ca",
    "constrain_closest_interchain_ca_pair",
    "create_mainchain_coordinate_constraints",
    "render_leaf_atom_module",
    "render_opt_h_module",
    "render_scoring_module",
]


# API names defined in modules this package does not otherwise import; they
# load on first access so importing the package stays cheap and acyclic.
_LAZY_ATTRS = {
    "EnergyTerm": "tmol.score._energy_term",
    "calculate_fragment_interactions": "tmol.score._fragment_interactions",
    "ScoreType": "tmol.score._score_types",
    **dict.fromkeys(TERM_CLASSES.values(), "tmol.score._standard_terms"),
    **dict.fromkeys(
        (
            "BoundEnergyTensors",
            "EnergyTensorPlan",
            "ScoringTensorParameters",
            "TensorModule",
            "render_leaf_atom_module",
            "render_opt_h_module",
            "render_scoring_module",
        ),
        "tmol.score._energy_tensor_plan",
    ),
    "EnergyTensorStore": "tmol.score._energy_tensor_store",
    "NaTorsionEnergyTerm": "tmol.score.na_torsion._na_torsion_energy_term",
    "ScoreTermFactory": "tmol.score.terms",
    "constrain_all_ca": "tmol.score.constraint._utility",
    "constrain_closest_interchain_ca_pair": "tmol.score.constraint._utility",
    "create_mainchain_coordinate_constraints": "tmol.score.constraint._utility",
}

__getattr__, __dir__ = _lazy_exports(globals(), _LAZY_ATTRS)
