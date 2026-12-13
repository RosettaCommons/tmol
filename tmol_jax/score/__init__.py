"""JAX scoring with the complete declared beta2016 preset composition."""

from .energy_term import EnergyTerm
from .fragment_interactions import (
    calculate_fragment_interactions,
    render_fragment_interactions,
)
from .score_function import ScoreFunction
from .score_types import ScoreType


def beta2016_score_function(param_db=None, *, device=None):
    """Load every shared beta2016 weight using the supplied parameter context."""
    from tmol_jax.database import ParameterDatabase, default_directory

    param_db = ParameterDatabase.get_default() if param_db is None else param_db
    return ScoreFunction.from_sfxn_file(
        default_directory() / "score_functions/beta2016.sfxn", param_db, device=device
    )


__all__ = [
    "calculate_fragment_interactions",
    "render_fragment_interactions",
    "ScoreFunction",
    "ScoreType",
    "EnergyTerm",
    "beta2016_score_function",
]
