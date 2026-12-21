"""Factories for constructing standard score terms."""

import torch

from tmol_core.scoring.channels import TERM_CLASSES, TERM_FOR_CHANNEL
from tmol.database import ParameterDatabase
from tmol.score._energy_term import EnergyTerm
from tmol.score._score_types import ScoreType


class TermCreator:
    """Resolve a registered term lazily so importing the factory stays acyclic."""

    def __init__(self, key: str):
        self.key = key

    def score_types(self):
        return EnergyTerm._registered_term_class(self.key).score_types()

    def create_term(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ) -> EnergyTerm:
        return EnergyTerm._registered_term_class(self.key)(param_db, device=device)


def _stock_creators():
    # Preserve the public creator map and one creator per multichannel term.
    creators = {key: TermCreator(key) for key in TERM_CLASSES}
    return {ScoreType[name]: creators[key] for name, key in TERM_FOR_CHANNEL.items()}


class ScoreTermFactory:
    """Factory mapping ScoreType channels to term creators."""

    creator_map: dict[ScoreType, TermCreator] = _stock_creators()

    @classmethod
    def factory_register(cls, creator: TermCreator) -> None:
        for st in creator.score_types():
            assert st not in cls.creator_map
            cls.creator_map[st] = creator

    @classmethod
    def create_term_for_score_type(
        cls,
        score_type: ScoreType,
        param_db: ParameterDatabase,
        *,
        device: torch.device | None = None,
    ) -> EnergyTerm:
        return cls.creator_map[score_type].create_term(param_db, device=device)


__all__ = []
